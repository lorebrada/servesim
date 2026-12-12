//! Scheduling policies.
//!
//! Every iteration the engine asks the scheduler which requests run and how many
//! new tokens each one processes; the scheduler owns the waiting queue, the
//! running set and the KV memory, and decides admissions and preemptions.
//!
//! - `Paged` with `Mode::Chunked` is continuous batching with chunked prefill
//!   under a per-iteration token budget, as in Sarathi-Serve (Agrawal et al.,
//!   OSDI 2024) and the vLLM V1 scheduler: running requests go first, decodes
//!   take one token each, long prompts are cut into chunks, and when a running
//!   request needs a block and none is free, the most recently admitted request
//!   is preempted and its KV cache dropped (recompute preemption).
//! - `Paged` with `Mode::PrefillFirst` is the older vLLM V0 default: an iteration
//!   is either all prefills or all decodes, and waiting prompts go first.
//! - `Paged` with `Mode::Static` is request-level batching (the baseline in
//!   Orca, Yu et al., OSDI 2022): a batch is formed when the previous one has
//!   completely finished, with memory reserved for the longest possible output.
//! - `GreedyLpf` is the model of Ao, Dong, Luo and Simchi-Levi: admit requests
//!   while the KV cache has room, and on overflow evict the least-progressed one.

use crate::kv::{BlockId, BlockKey, BlockManager, CacheStats};
use crate::request::{Batch, Item, Request};
use std::cmp::Reverse;
use std::collections::{BTreeSet, VecDeque};

/// Where a scheduler gets more requests when its queue is empty. Only a
/// saturated workload has one; arrivals of a finite workload are pushed by the engine.
pub trait Source {
    fn pull(&mut self, reqs: &mut Vec<Request>, now: f64) -> Option<usize>;
}

pub struct NoSource;

impl Source for NoSource {
    fn pull(&mut self, _: &mut Vec<Request>, _: f64) -> Option<usize> {
        None
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub admissions: u64,
    pub preemptions: u64,
    /// KV tokens computed a second time because a preemption dropped them.
    pub recomputed_tokens: u64,
    /// Output tokens thrown away by restart evictions.
    pub lost_tokens: u64,
}

impl Counters {
    /// The events since an earlier snapshot.
    pub fn since(&self, earlier: &Counters) -> Counters {
        Counters {
            admissions: self.admissions - earlier.admissions,
            preemptions: self.preemptions - earlier.preemptions,
            recomputed_tokens: self.recomputed_tokens - earlier.recomputed_tokens,
            lost_tokens: self.lost_tokens - earlier.lost_tokens,
        }
    }
}

pub trait Scheduler {
    fn name(&self) -> String;
    /// Whether the request could ever run under this scheduler's limits.
    fn admissible(&self, r: &Request) -> bool;
    fn enqueue(&mut self, idx: usize);
    fn schedule(&mut self, reqs: &mut Vec<Request>, now: f64, source: &mut dyn Source) -> Batch;
    /// Called after the engine has applied the iteration to every request in it.
    fn finish_step(&mut self, batch: &Batch, reqs: &mut [Request], finished: &[usize]);
    fn waiting(&self) -> usize;
    fn running(&self) -> usize;
    /// KV memory in use and available, in tokens.
    fn kv_used(&self) -> u64;
    fn kv_capacity(&self) -> u64;
    fn counters(&self) -> Counters;
    fn cache_stats(&self) -> CacheStats {
        CacheStats::default()
    }
    /// Checks internal invariants; used by the tests after every iteration.
    fn check(&self, reqs: &[Request]) -> Result<(), String>;
}

/// The cache key of block `i` of a request: shared if it lies entirely inside the
/// request's shared prefix, otherwise private to the request.
pub fn block_key(r: &Request, i: u32, block_size: u32) -> BlockKey {
    match r.group {
        Some(group) if (i + 1) * block_size <= r.shared => BlockKey::Shared { group, index: i },
        _ => BlockKey::Own {
            request: r.id,
            index: i,
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Chunked,
    PrefillFirst,
    Static,
}

#[derive(Clone, Debug)]
pub struct PagedConfig {
    pub mode: Mode,
    pub block_size: u32,
    pub num_blocks: u32,
    pub max_seqs: usize,
    /// Token budget of one iteration (ignored by static batching).
    pub max_batched_tokens: u32,
    pub prefix_caching: bool,
    /// Fraction of blocks kept free when admitting a request, so that admitting
    /// it does not force a preemption at the next decode. vLLM V0 keeps 1%.
    pub watermark: f64,
}

pub struct Paged {
    cfg: PagedConfig,
    bm: BlockManager,
    waiting: VecDeque<usize>,
    running: Vec<usize>,
    watermark_blocks: usize,
    seq: u64,
    iter: u64,
    counters: Counters,
}

struct Plan {
    hits: Vec<BlockId>,
    fresh: usize,
    tokens: u32,
    queried: u32,
}

impl Paged {
    pub fn new(cfg: PagedConfig) -> Paged {
        assert!(cfg.num_blocks > 0 && cfg.max_seqs > 0 && cfg.max_batched_tokens > 0);
        let prefix = cfg.prefix_caching && cfg.mode != Mode::Static;
        let bm = BlockManager::new(cfg.num_blocks, cfg.block_size, prefix);
        let watermark_blocks = match cfg.mode {
            Mode::Chunked | Mode::PrefillFirst => {
                (cfg.watermark * cfg.num_blocks as f64).floor() as usize
            }
            Mode::Static => 0,
        };
        Paged {
            cfg,
            bm,
            waiting: VecDeque::new(),
            running: Vec::new(),
            watermark_blocks,
            seq: 0,
            iter: 0,
            counters: Counters::default(),
        }
    }

    fn peek_waiting(
        &mut self,
        reqs: &mut Vec<Request>,
        now: f64,
        source: &mut dyn Source,
    ) -> Option<usize> {
        if let Some(&idx) = self.waiting.front() {
            return Some(idx);
        }
        let idx = source.pull(reqs, now)?;
        self.waiting.push_back(idx);
        Some(idx)
    }

    /// How to admit the request at the head of the queue within `budget` tokens:
    /// a chunk of it, or (`chunked` false) all of it. A whole prompt longer than
    /// the budget may still run if it is alone in the iteration (`alone`).
    fn plan(
        &self,
        r: &Request,
        budget: u32,
        chunked: bool,
        alone: bool,
        reserve: usize,
    ) -> Option<Plan> {
        let bs = self.bm.block_size();
        let known = r.known();
        debug_assert_eq!(r.computed, 0, "waiting requests hold no KV cache");
        // Leave at least one token to compute: the model must run to emit a token.
        let queried = if self.bm.prefix_caching() {
            (known - 1) / bs
        } else {
            0
        };
        let hits = self.bm.lookup((0..queried).map(|i| block_key(r, i, bs)));
        let cached = hits.len() as u32 * bs;
        let want = known - cached;
        let tokens = if chunked {
            want.min(budget)
        } else if want <= budget || alone {
            want
        } else {
            return None;
        };
        if tokens == 0 {
            return None;
        }
        let fresh = self.bm.blocks_for(cached + tokens) - hits.len();
        let revived = hits.iter().filter(|&&b| self.bm.refcount(b) == 0).count();
        if fresh + revived + reserve > self.bm.available() {
            return None;
        }
        Some(Plan {
            hits,
            fresh,
            tokens,
            queried,
        })
    }

    fn admit(&mut self, idx: usize, plan: Plan, reqs: &mut [Request], now: f64) -> Item {
        let bs = self.bm.block_size();
        self.bm
            .note_lookup(plan.queried as u64, plan.hits.len() as u64);
        for &b in &plan.hits {
            self.bm.acquire(b);
        }
        let fresh = self
            .bm
            .allocate(plan.fresh)
            .expect("plan checked the free blocks");
        let r = &mut reqs[idx];
        let cached = plan.hits.len() as u32 * bs;
        r.blocks = plan.hits;
        r.blocks.extend(fresh);
        r.computed = cached;
        r.cached += cached as u64;
        if r.dropped > 0 {
            self.counters.recomputed_tokens += r.dropped.saturating_sub(cached) as u64;
            r.recomputed += r.dropped.saturating_sub(cached) as u64;
            r.dropped = 0;
        }
        r.admitted_seq = self.seq;
        r.admitted_iter = self.iter;
        self.seq += 1;
        r.first_scheduled.get_or_insert(now);
        self.counters.admissions += 1;
        let front = self.waiting.pop_front();
        debug_assert_eq!(front, Some(idx));
        self.running.push(idx);
        Item::new(idx, plan.tokens, r)
    }

    /// Drop the KV cache of the most recently admitted running request and put
    /// it back at the head of the queue. It keeps its output so far and will
    /// recompute the prompt and those tokens when it is admitted again.
    fn preempt_last(&mut self, reqs: &mut [Request]) -> usize {
        let victim = self.running.pop().expect("preempting with nothing running");
        let r = &mut reqs[victim];
        // Its private blocks will never be found again under this request's
        // current layout unless they stay cached, so keep their keys.
        self.bm.release(&mut r.blocks);
        r.dropped = r.computed;
        r.computed = 0;
        r.preemptions += 1;
        self.counters.preemptions += 1;
        self.waiting.push_front(victim);
        victim
    }

    /// Give every running request in `self.running[from..]` the blocks for `n(r)`
    /// more tokens, preempting from the back when memory runs out. Returns the
    /// items, and whether anything was preempted.
    fn grow_running(
        &mut self,
        reqs: &mut [Request],
        mut budget: u32,
        chunk: bool,
    ) -> (Vec<Item>, u32, bool) {
        let mut items = Vec::new();
        let mut preempted = false;
        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let idx = self.running[i];
            let n = if chunk {
                reqs[idx].pending().min(budget)
            } else {
                1
            };
            let need = self
                .bm
                .blocks_for(reqs[idx].computed + n)
                .saturating_sub(reqs[idx].blocks.len());
            let mut evicted_self = false;
            while need > self.bm.available() {
                preempted = true;
                if self.preempt_last(reqs) == idx {
                    evicted_self = true;
                    break;
                }
            }
            if evicted_self {
                break;
            }
            let new = self.bm.allocate(need).expect("checked available blocks");
            reqs[idx].blocks.extend(new);
            items.push(Item::new(idx, n, &reqs[idx]));
            budget -= n;
            i += 1;
        }
        (items, budget, preempted)
    }

    fn schedule_chunked(
        &mut self,
        reqs: &mut Vec<Request>,
        now: f64,
        source: &mut dyn Source,
    ) -> Batch {
        let (mut items, mut budget, preempted) =
            self.grow_running(reqs, self.cfg.max_batched_tokens, true);
        // After a preemption, admitting new work would only preempt again.
        if !preempted {
            while budget > 0 && self.running.len() < self.cfg.max_seqs {
                let Some(idx) = self.peek_waiting(reqs, now, source) else {
                    break;
                };
                let Some(plan) = self.plan(&reqs[idx], budget, true, false, self.watermark_blocks)
                else {
                    break;
                };
                let item = self.admit(idx, plan, reqs, now);
                budget -= item.tokens;
                items.push(item);
            }
        }
        Batch { items }
    }

    fn schedule_prefill_first(
        &mut self,
        reqs: &mut Vec<Request>,
        now: f64,
        source: &mut dyn Source,
    ) -> Batch {
        let mut items = Vec::new();
        let mut budget = self.cfg.max_batched_tokens;
        while self.running.len() < self.cfg.max_seqs {
            let Some(idx) = self.peek_waiting(reqs, now, source) else {
                break;
            };
            // As in vLLM V0, whose budget is at least the longest sequence, a
            // prompt longer than the budget runs, but on its own.
            let alone = items.is_empty();
            let Some(plan) = self.plan(&reqs[idx], budget, false, alone, self.watermark_blocks)
            else {
                break;
            };
            let item = self.admit(idx, plan, reqs, now);
            budget = budget.saturating_sub(item.tokens);
            items.push(item);
            if budget == 0 {
                break;
            }
        }
        if !items.is_empty() {
            return Batch { items };
        }
        let (items, _, _) = self.grow_running(reqs, u32::MAX, false);
        Batch { items }
    }

    fn schedule_static(
        &mut self,
        reqs: &mut Vec<Request>,
        now: f64,
        source: &mut dyn Source,
    ) -> Batch {
        if self.running.is_empty() {
            while self.running.len() < self.cfg.max_seqs {
                let Some(idx) = self.peek_waiting(reqs, now, source) else {
                    break;
                };
                // Reserve memory for the whole life of the request up front.
                let need = self.bm.blocks_for(reqs[idx].peak_tokens());
                if need > self.bm.available() {
                    break;
                }
                let plan = Plan {
                    hits: Vec::new(),
                    fresh: need,
                    tokens: reqs[idx].pending(),
                    queried: 0,
                };
                self.admit(idx, plan, reqs, now);
            }
        }
        let items = self
            .running
            .iter()
            .map(|&idx| Item::new(idx, reqs[idx].pending(), &reqs[idx]))
            .collect();
        Batch { items }
    }
}

impl Scheduler for Paged {
    fn name(&self) -> String {
        match self.cfg.mode {
            Mode::Chunked => "chunked".into(),
            Mode::PrefillFirst => "prefill-first".into(),
            Mode::Static => "static".into(),
        }
    }

    fn admissible(&self, r: &Request) -> bool {
        // It must fit in memory on its own, with the admission watermark to spare.
        self.bm.blocks_for(r.peak_tokens()) + self.watermark_blocks <= self.bm.num_blocks() as usize
    }

    fn enqueue(&mut self, idx: usize) {
        self.waiting.push_back(idx);
    }

    fn schedule(&mut self, reqs: &mut Vec<Request>, now: f64, source: &mut dyn Source) -> Batch {
        let batch = match self.cfg.mode {
            Mode::Chunked => self.schedule_chunked(reqs, now, source),
            Mode::PrefillFirst => self.schedule_prefill_first(reqs, now, source),
            Mode::Static => self.schedule_static(reqs, now, source),
        };
        self.iter += 1;
        batch
    }

    fn finish_step(&mut self, batch: &Batch, reqs: &mut [Request], finished: &[usize]) {
        let bs = self.bm.block_size();
        if self.bm.prefix_caching() {
            for item in &batch.items {
                let r = &reqs[item.req];
                // Blocks that became full during this iteration.
                for i in item.context / bs..r.computed / bs {
                    self.bm.register(r.blocks[i as usize], block_key(r, i, bs));
                }
            }
        }
        for &idx in finished {
            let r = &mut reqs[idx];
            for (i, &b) in r.blocks.iter().enumerate() {
                if matches!(block_key(r, i as u32, bs), BlockKey::Own { .. }) {
                    self.bm.forget(b);
                }
            }
            self.bm.release(&mut r.blocks);
        }
        if !finished.is_empty() {
            self.running.retain(|&idx| !reqs[idx].is_finished());
        }
    }

    fn waiting(&self) -> usize {
        self.waiting.len()
    }

    fn running(&self) -> usize {
        self.running.len()
    }

    fn kv_used(&self) -> u64 {
        self.bm.in_use() as u64 * self.bm.block_size() as u64
    }

    fn kv_capacity(&self) -> u64 {
        self.bm.num_blocks() as u64 * self.bm.block_size() as u64
    }

    fn counters(&self) -> Counters {
        self.counters.clone()
    }

    fn cache_stats(&self) -> CacheStats {
        self.bm.stats.clone()
    }

    fn check(&self, reqs: &[Request]) -> Result<(), String> {
        self.bm
            .check(self.running.iter().map(|&i| reqs[i].blocks.as_slice()))?;
        for &i in &self.waiting {
            let r = &reqs[i];
            if !r.blocks.is_empty() || r.computed != 0 || r.is_finished() {
                return Err(format!(
                    "waiting request {} holds {} blocks, {} tokens",
                    r.id,
                    r.blocks.len(),
                    r.computed
                ));
            }
        }
        if self.running.len() > self.cfg.max_seqs {
            return Err(format!(
                "{} running requests, limit {}",
                self.running.len(),
                self.cfg.max_seqs
            ));
        }
        for &i in &self.running {
            let r = &reqs[i];
            if r.is_finished() || r.blocks.len() < self.bm.blocks_for(r.computed) {
                return Err(format!(
                    "running request {} has {} blocks for {} tokens",
                    r.id,
                    r.blocks.len(),
                    r.computed
                ));
            }
            if r.computed > r.known() || r.generated >= r.output {
                return Err(format!(
                    "request {} computed {} of {} known, generated {} of {}",
                    r.id,
                    r.computed,
                    r.known(),
                    r.generated,
                    r.output
                ));
            }
        }
        Ok(())
    }
}

/// Eviction semantics of `GreedyLpf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eviction {
    /// The evicted request loses its output and starts over, as in Ao et al.
    Restart,
    /// It keeps its output and recomputes its KV cache when readmitted, as in vLLM.
    Resume,
}

/// Greedy admission with least-progressed-first eviction, in the token model of
/// Ao, Dong, Luo and Simchi-Levi (arXiv:2606.15555): a request with prompt P
/// holds P + 1 + j tokens at decoding stage j, memory may overflow after an
/// iteration, and the scheduler then evicts the requests with the least progress
/// (the latest admitted among equals) until it fits, and admits from the head of
/// the queue while the next request fits. Evicted requests go to the front of the queue.
pub struct GreedyLpf {
    capacity: u64,
    used: u64,
    eviction: Eviction,
    waiting: VecDeque<usize>,
    /// Active requests ordered by progress. All of them advance one stage per
    /// iteration, so the order is fixed by (stage - iteration) at admission.
    active: BTreeSet<(i64, Reverse<u64>, usize)>,
    seq: u64,
    /// Iterations executed so far.
    iter: u64,
    counters: Counters,
}

impl GreedyLpf {
    pub fn new(capacity: u64, eviction: Eviction) -> GreedyLpf {
        GreedyLpf {
            capacity,
            used: 0,
            eviction,
            waiting: VecDeque::new(),
            active: BTreeSet::new(),
            seq: 0,
            iter: 0,
            counters: Counters::default(),
        }
    }

    fn footprint(r: &Request) -> u64 {
        (r.prompt + 1 + r.generated) as u64
    }

    fn order_key(&self, r: &Request, idx: usize) -> (i64, Reverse<u64>, usize) {
        (
            r.generated as i64 - self.iter as i64,
            Reverse(r.admitted_seq),
            idx,
        )
    }
}

impl Scheduler for GreedyLpf {
    fn name(&self) -> String {
        match self.eviction {
            Eviction::Restart => "greedy-lpf".into(),
            Eviction::Resume => "greedy-lpf-resume".into(),
        }
    }

    fn admissible(&self, r: &Request) -> bool {
        // Its largest footprint, P + 1 + (L - 1), must fit on its own.
        (r.prompt + r.output) as u64 <= self.capacity
    }

    fn enqueue(&mut self, idx: usize) {
        self.waiting.push_back(idx);
    }

    fn schedule(&mut self, reqs: &mut Vec<Request>, now: f64, source: &mut dyn Source) -> Batch {
        while self.used > self.capacity {
            let entry = *self
                .active
                .iter()
                .next()
                .expect("memory overflows with nothing active");
            self.active.remove(&entry);
            let idx = entry.2;
            let r = &mut reqs[idx];
            self.used -= Self::footprint(r);
            r.preemptions += 1;
            self.counters.preemptions += 1;
            self.counters.recomputed_tokens += r.prompt as u64;
            match self.eviction {
                Eviction::Restart => {
                    self.counters.lost_tokens += r.generated as u64;
                    r.generated = 0;
                }
                Eviction::Resume => self.counters.recomputed_tokens += r.generated as u64,
            }
            r.computed = 0;
            self.waiting.push_front(idx);
        }
        loop {
            let idx = match self.waiting.front() {
                Some(&idx) => idx,
                None => match source.pull(reqs, now) {
                    Some(idx) => {
                        self.waiting.push_back(idx);
                        idx
                    }
                    None => break,
                },
            };
            let need = Self::footprint(&reqs[idx]);
            if self.used + need > self.capacity {
                break;
            }
            self.waiting.pop_front();
            self.used += need;
            let r = &mut reqs[idx];
            r.admitted_seq = self.seq;
            r.admitted_iter = self.iter;
            self.seq += 1;
            r.first_scheduled.get_or_insert(now);
            self.counters.admissions += 1;
            let key = self.order_key(&reqs[idx], idx);
            self.active.insert(key);
        }
        let items = self
            .active
            .iter()
            .map(|&(_, _, idx)| Item::new(idx, reqs[idx].pending(), &reqs[idx]))
            .collect();
        self.iter += 1;
        Batch { items }
    }

    fn finish_step(&mut self, batch: &Batch, reqs: &mut [Request], _finished: &[usize]) {
        for item in &batch.items {
            let r = &reqs[item.req];
            if r.is_finished() {
                // It held P + 1 + (L - 1) before this last iteration.
                self.used -= (r.prompt + r.generated) as u64;
                let key = self.order_key(r, item.req);
                let removed = self.active.remove(&key);
                debug_assert!(removed, "finished request missing from the active set");
            } else {
                self.used += 1;
            }
        }
    }

    fn waiting(&self) -> usize {
        self.waiting.len()
    }

    fn running(&self) -> usize {
        self.active.len()
    }

    fn kv_used(&self) -> u64 {
        self.used
    }

    fn kv_capacity(&self) -> u64 {
        self.capacity
    }

    fn counters(&self) -> Counters {
        self.counters.clone()
    }

    fn check(&self, reqs: &[Request]) -> Result<(), String> {
        let mut total = 0;
        for &(k, Reverse(seq), idx) in &self.active {
            let r = &reqs[idx];
            if r.admitted_seq != seq || k != r.generated as i64 - self.iter as i64 {
                return Err(format!(
                    "request {} is out of place in the progress order",
                    r.id
                ));
            }
            total += Self::footprint(r);
        }
        if total != self.used {
            return Err(format!(
                "memory accounting says {} but active requests hold {}",
                self.used, total
            ));
        }
        Ok(())
    }
}
