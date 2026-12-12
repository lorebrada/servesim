//! A paged KV cache with prefix caching.
//!
//! Memory is a pool of fixed-size blocks, each holding the keys and values of
//! `block_size` consecutive tokens of one sequence. A request owns a block table,
//! the list of its blocks in token order. This is the layout of PagedAttention
//! (Kwon et al., SOSP 2023).
//!
//! With prefix caching, a block that has been completely filled gets a key that
//! names its contents. Two requests whose prompts start with the same tokens can
//! then share those blocks instead of computing them twice. When nobody uses a
//! keyed block any more it is not freed but parked in an LRU list, where a later
//! request can still find it, until the memory is needed for something else.
//! vLLM's automatic prefix caching works the same way, with a hash of the token
//! ids as the key; here the key says which tokens a block holds directly.

use std::collections::{BTreeMap, HashMap};

pub type BlockId = u32;

/// What a full block holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BlockKey {
    /// Block `index` of shared prefix `group`: the same for every request in the group.
    Shared { group: u32, index: u32 },
    /// Block `index` of one request's own tokens. Only that request can reuse it,
    /// for example when it comes back after being preempted.
    Own { request: u32, index: u32 },
}

#[derive(Clone, Debug)]
struct Block {
    refcount: u32,
    key: Option<BlockKey>,
    /// Position in the LRU list while the block is unreferenced but cached.
    lru_tick: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Full prompt blocks looked up in the prefix cache, and how many were found.
    pub queried_blocks: u64,
    pub hit_blocks: u64,
    /// Cached blocks whose contents were dropped to make room.
    pub evicted_blocks: u64,
}

impl CacheStats {
    pub fn since(&self, earlier: &CacheStats) -> CacheStats {
        CacheStats {
            queried_blocks: self.queried_blocks - earlier.queried_blocks,
            hit_blocks: self.hit_blocks - earlier.hit_blocks,
            evicted_blocks: self.evicted_blocks - earlier.evicted_blocks,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlockManager {
    block_size: u32,
    prefix_caching: bool,
    blocks: Vec<Block>,
    /// Unreferenced blocks with no cached contents.
    free: Vec<BlockId>,
    /// Unreferenced blocks that still hold cached contents, oldest first.
    evictable: BTreeMap<u64, BlockId>,
    cached: HashMap<BlockKey, BlockId>,
    tick: u64,
    pub stats: CacheStats,
}

impl BlockManager {
    pub fn new(num_blocks: u32, block_size: u32, prefix_caching: bool) -> BlockManager {
        assert!(block_size > 0, "block size must be positive");
        let blocks = (0..num_blocks)
            .map(|_| Block {
                refcount: 0,
                key: None,
                lru_tick: 0,
            })
            .collect();
        // Hand out low block ids first, which makes traces easier to read.
        let free = (0..num_blocks).rev().collect();
        BlockManager {
            block_size,
            prefix_caching,
            blocks,
            free,
            evictable: BTreeMap::new(),
            cached: HashMap::new(),
            tick: 0,
            stats: CacheStats::default(),
        }
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn num_blocks(&self) -> u32 {
        self.blocks.len() as u32
    }

    pub fn prefix_caching(&self) -> bool {
        self.prefix_caching
    }

    /// Blocks that can be handed out now: free ones and cached ones nobody uses.
    pub fn available(&self) -> usize {
        self.free.len() + self.evictable.len()
    }

    /// Blocks referenced by at least one request.
    pub fn in_use(&self) -> usize {
        self.blocks.len() - self.available()
    }

    pub fn refcount(&self, b: BlockId) -> u32 {
        self.blocks[b as usize].refcount
    }

    /// Number of blocks needed to hold `tokens` tokens.
    pub fn blocks_for(&self, tokens: u32) -> usize {
        tokens.div_ceil(self.block_size) as usize
    }

    /// The longest run of leading blocks that are in the cache. Looking does not
    /// count as using: call `note_lookup` once the result is acted on.
    pub fn lookup(&self, keys: impl Iterator<Item = BlockKey>) -> Vec<BlockId> {
        let mut hits = Vec::new();
        if !self.prefix_caching {
            return hits;
        }
        for key in keys {
            match self.cached.get(&key) {
                Some(&b) => hits.push(b),
                None => break,
            }
        }
        hits
    }

    pub fn note_lookup(&mut self, queried: u64, hits: u64) {
        self.stats.queried_blocks += queried;
        self.stats.hit_blocks += hits;
    }

    /// Stop caching the contents of a block that only one finished request could
    /// ever reuse, so that it does not push shared prefixes out of the LRU list.
    pub fn forget(&mut self, b: BlockId) {
        let blk = &mut self.blocks[b as usize];
        if let Some(k) = blk.key {
            if blk.refcount == 0 {
                return; // already parked; it will age out
            }
            if self.cached.get(&k) == Some(&b) {
                self.cached.remove(&k);
            }
            blk.key = None;
        }
    }

    /// Take a reference to a cached block found by `lookup`.
    pub fn acquire(&mut self, b: BlockId) {
        let blk = &mut self.blocks[b as usize];
        if blk.refcount == 0 {
            let removed = self.evictable.remove(&blk.lru_tick);
            debug_assert_eq!(
                removed,
                Some(b),
                "unreferenced cached block missing from the LRU list"
            );
        }
        blk.refcount += 1;
    }

    /// Allocate `n` blocks, all or nothing.
    pub fn allocate(&mut self, n: usize) -> Option<Vec<BlockId>> {
        if n > self.available() {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let b = self.take_block().expect("available() counted this block");
            self.blocks[b as usize].refcount = 1;
            out.push(b);
        }
        Some(out)
    }

    fn take_block(&mut self) -> Option<BlockId> {
        if let Some(b) = self.free.pop() {
            return Some(b);
        }
        let (&tick, &b) = self.evictable.iter().next()?;
        self.evictable.remove(&tick);
        let key = self.blocks[b as usize]
            .key
            .take()
            .expect("evictable blocks hold a key");
        self.cached.remove(&key);
        self.stats.evicted_blocks += 1;
        Some(b)
    }

    /// Drop a request's references, last block first, so that the end of a
    /// sequence is evicted before its beginning, which other requests are more
    /// likely to share.
    pub fn release(&mut self, table: &mut Vec<BlockId>) {
        for &b in table.iter().rev() {
            let blk = &mut self.blocks[b as usize];
            assert!(blk.refcount > 0, "releasing block {b} that nobody holds");
            blk.refcount -= 1;
            if blk.refcount == 0 {
                if blk.key.is_some() {
                    self.tick += 1;
                    blk.lru_tick = self.tick;
                    self.evictable.insert(self.tick, b);
                } else {
                    self.free.push(b);
                }
            }
        }
        table.clear();
    }

    /// A block has just been filled: remember what it holds, unless another
    /// block already holds the same tokens.
    pub fn register(&mut self, b: BlockId, key: BlockKey) {
        if !self.prefix_caching {
            return;
        }
        let blk = &mut self.blocks[b as usize];
        if blk.key.is_some() {
            return;
        }
        if let std::collections::hash_map::Entry::Vacant(e) = self.cached.entry(key) {
            e.insert(b);
            blk.key = Some(key);
        }
    }

    /// Checks the bookkeeping against the block tables of every request that
    /// holds blocks. Every block must be exactly one of: referenced, free, or
    /// cached and unreferenced; reference counts must match the tables.
    pub fn check<'a>(&self, tables: impl Iterator<Item = &'a [BlockId]>) -> Result<(), String> {
        let n = self.blocks.len();
        let mut refs = vec![0u32; n];
        for t in tables {
            for &b in t {
                if b as usize >= n {
                    return Err(format!("block id {b} out of range"));
                }
                refs[b as usize] += 1;
            }
        }
        let mut seen = vec![0u8; n];
        for &b in &self.free {
            seen[b as usize] += 1;
            let blk = &self.blocks[b as usize];
            if blk.refcount != 0 || blk.key.is_some() {
                return Err(format!(
                    "free block {b} has refcount {} and key {:?}",
                    blk.refcount, blk.key
                ));
            }
        }
        for (&tick, &b) in &self.evictable {
            seen[b as usize] += 1;
            let blk = &self.blocks[b as usize];
            if blk.refcount != 0 || blk.lru_tick != tick {
                return Err(format!("evictable block {b} has refcount {}", blk.refcount));
            }
            match blk.key {
                Some(k) if self.cached.get(&k) == Some(&b) => {}
                _ => return Err(format!("evictable block {b} is not in the cache map")),
            }
        }
        for (i, blk) in self.blocks.iter().enumerate() {
            if blk.refcount != refs[i] {
                return Err(format!(
                    "block {i} has refcount {} but {} tables hold it",
                    blk.refcount, refs[i]
                ));
            }
            let expected = if blk.refcount > 0 { 0 } else { 1 };
            if seen[i] != expected {
                return Err(format!(
                    "block {i} (refcount {}) appears {} times in the free lists",
                    blk.refcount, seen[i]
                ));
            }
        }
        for (k, &b) in &self.cached {
            if self.blocks[b as usize].key != Some(*k) {
                return Err(format!(
                    "cache maps {k:?} to block {b}, which holds {:?}",
                    self.blocks[b as usize].key
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(i: u32) -> BlockKey {
        BlockKey::Shared { group: 0, index: i }
    }

    #[test]
    fn allocate_is_all_or_nothing() {
        let mut bm = BlockManager::new(4, 16, false);
        let a = bm.allocate(3).unwrap();
        assert!(bm.allocate(2).is_none());
        assert_eq!(bm.available(), 1);
        let mut t = a;
        bm.release(&mut t);
        assert_eq!(bm.available(), 4);
        bm.check(std::iter::empty()).unwrap();
    }

    #[test]
    fn released_full_blocks_stay_cached_until_needed() {
        let mut bm = BlockManager::new(4, 16, true);
        let mut t = bm.allocate(3).unwrap();
        bm.register(t[0], key(0));
        bm.register(t[1], key(1));
        let first = t.clone();
        bm.release(&mut t);
        assert_eq!(bm.available(), 4);
        // The two keyed blocks are found again, and only those.
        let hits = bm.lookup([key(0), key(1), key(2)].into_iter());
        assert_eq!(hits, vec![first[0], first[1]]);
        for &b in &hits {
            bm.acquire(b);
        }
        assert_eq!(bm.available(), 2);
        let tables = [hits.clone()];
        bm.check(tables.iter().map(|t| t.as_slice())).unwrap();
        // Allocating everything else evicts nothing yet: two blocks are free.
        let more = bm.allocate(2).unwrap();
        assert_eq!(bm.stats.evicted_blocks, 0);
        let tables = [hits, more];
        bm.check(tables.iter().map(|t| t.as_slice())).unwrap();
    }

    #[test]
    fn lru_evicts_the_oldest_cached_block_first() {
        let mut bm = BlockManager::new(3, 4, true);
        let mut a = bm.allocate(1).unwrap();
        bm.register(a[0], key(0));
        let mut b = bm.allocate(1).unwrap();
        bm.register(b[0], key(1));
        let (a0, b0) = (a[0], b[0]);
        bm.release(&mut a);
        bm.release(&mut b);
        // One free block, two cached ones; allocate two: the free one, then the oldest cached.
        let got = bm.allocate(2).unwrap();
        assert!(got.contains(&a0));
        assert!(!got.contains(&b0));
        assert_eq!(bm.stats.evicted_blocks, 1);
        assert_eq!(bm.lookup([key(0)].into_iter()), vec![]);
        assert_eq!(bm.lookup([key(1)].into_iter()), vec![b0]);
    }

    #[test]
    fn duplicate_contents_are_not_cached_twice() {
        let mut bm = BlockManager::new(2, 4, true);
        let mut t = bm.allocate(2).unwrap();
        bm.register(t[0], key(0));
        bm.register(t[1], key(0));
        bm.release(&mut t);
        // Only one of them is kept as cached; the other went back to the free list.
        bm.check(std::iter::empty()).unwrap();
        assert_eq!(bm.lookup([key(0)].into_iter()).len(), 1);
    }
}
