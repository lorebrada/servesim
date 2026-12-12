//! The prefix cache.

use servesim::cost::Affine;
use servesim::dist::LengthDist;
use servesim::sched::{Mode, Paged, PagedConfig};
use servesim::workload::{Arrivals, SharedPrefix, Workload};
use servesim::{run, Options};

fn server(prefix_caching: bool, num_blocks: u32) -> Paged {
    Paged::new(PagedConfig {
        mode: Mode::Chunked,
        block_size: 16,
        num_blocks,
        max_seqs: 64,
        max_batched_tokens: 4096,
        prefix_caching,
        watermark: 0.0,
    })
}

fn workload(groups: u32, requests: usize) -> Workload {
    Workload {
        // Slow enough that each prefix is computed before the next request arrives.
        arrivals: Arrivals::Poisson { rate: 2.0 },
        prompt: LengthDist::Fixed(70),
        output: LengthDist::Fixed(20),
        shared_prefix: Some(SharedPrefix { groups, len: 1000 }),
        requests,
    }
}

#[test]
fn a_warm_prefix_is_never_computed_twice() {
    let cost = Affine {
        base: 0.01,
        per_token: 1e-5,
        per_seq: 0.0,
    };
    let out = run(
        &mut server(true, 2_000),
        &cost,
        &workload(1, 300),
        &Options::default(),
    )
    .unwrap();
    // 1000 shared tokens fill 62 blocks (992 tokens); the rest is computed.
    let cached: Vec<u64> = out.requests.iter().map(|r| r.cached).collect();
    assert_eq!(cached[0], 0);
    assert!(cached[1..].iter().all(|&c| c == 992), "{:?}", &cached[..10]);
    // Every prompt block after the first request is a hit, up to the block that
    // straddles the end of the prefix.
    let hit_rate = out.report.cache_hit_rate;
    let expected = 299.0 * 62.0 / (300.0 * 66.0);
    assert!(
        (hit_rate - expected).abs() < 1e-12,
        "{hit_rate} vs {expected}"
    );
}

#[test]
fn caching_cuts_time_to_first_token() {
    let cost = Affine {
        base: 0.005,
        per_token: 2e-5,
        per_seq: 0.0,
    };
    let with = run(
        &mut server(true, 2_000),
        &cost,
        &workload(4, 400),
        &Options::default(),
    )
    .unwrap();
    let without = run(
        &mut server(false, 2_000),
        &cost,
        &workload(4, 400),
        &Options::default(),
    )
    .unwrap();
    // A cold prompt costs 1070 tokens; a warm one 78.
    assert!(
        with.report.ttft.p50 < 0.5 * without.report.ttft.p50,
        "{} vs {}",
        with.report.ttft.p50,
        without.report.ttft.p50
    );
}

#[test]
fn groups_do_not_share_blocks() {
    let cost = Affine {
        base: 0.01,
        per_token: 1e-5,
        per_seq: 0.0,
    };
    let out = run(
        &mut server(true, 4_000),
        &cost,
        &workload(3, 300),
        &Options::default(),
    )
    .unwrap();
    // The first request of each group is a miss, every later one a full hit.
    let mut seen = [false; 3];
    for r in &out.requests {
        let g = r.group.unwrap() as usize;
        assert_eq!(
            r.cached,
            if seen[g] { 992 } else { 0 },
            "request {} of group {g}",
            r.id
        );
        seen[g] = true;
    }
}

#[test]
fn a_small_cache_evicts_least_recently_used_prefixes() {
    // Room for the running requests and about one cached prefix, with three
    // prefixes in rotation: some hits, some evictions.
    let cost = Affine {
        base: 0.01,
        per_token: 1e-5,
        per_seq: 0.0,
    };
    let out = run(
        &mut server(true, 140),
        &cost,
        &workload(3, 300),
        &Options {
            check: true,
            ..Options::default()
        },
    )
    .unwrap();
    let r = &out.report;
    assert!(r.cache_evicted_blocks > 0);
    assert!(
        r.cache_hit_rate > 0.05 && r.cache_hit_rate < 0.9,
        "{}",
        r.cache_hit_rate
    );
}
