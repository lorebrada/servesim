//! Random configurations and workloads, with the scheduler's invariants checked
//! after every iteration: block reference counts match the block tables, every
//! block is in exactly one of the used, free and cached states, waiting requests
//! hold no memory, and the token accounting of the greedy model adds up.

use servesim::cost::{Affine, Unit};
use servesim::dist::LengthDist;
use servesim::rng::Rng;
use servesim::sched::{Eviction, GreedyLpf, Mode, Paged, PagedConfig, Scheduler};
use servesim::workload::{Arrivals, SharedPrefix, Workload};
use servesim::{run, Options};

fn random_workload(rng: &mut Rng) -> Workload {
    let arrivals = match rng.below(4) {
        0 => Arrivals::Poisson {
            rate: 5.0 + 60.0 * rng.f64(),
        },
        1 => Arrivals::Gamma {
            rate: 5.0 + 60.0 * rng.f64(),
            cv: 0.5 + 3.0 * rng.f64(),
        },
        _ => Arrivals::AllAtOnce,
    };
    let prompt = match rng.below(3) {
        0 => LengthDist::Fixed(1 + rng.below(300) as u32),
        1 => LengthDist::Uniform {
            lo: 1,
            hi: 1 + rng.below(600) as u32,
        },
        _ => LengthDist::LogNormal {
            median: 50.0 + 300.0 * rng.f64(),
            sigma: rng.f64(),
        },
    };
    let output = match rng.below(3) {
        0 => LengthDist::Fixed(1 + rng.below(100) as u32),
        1 => LengthDist::Geometric {
            mean: 1.0 + 80.0 * rng.f64(),
        },
        _ => LengthDist::Uniform {
            lo: 1,
            hi: 1 + rng.below(150) as u32,
        },
    };
    let shared_prefix = if rng.below(2) == 0 {
        Some(SharedPrefix {
            groups: 1 + rng.below(4) as u32,
            len: rng.below(200) as u32,
        })
    } else {
        None
    };
    Workload {
        arrivals,
        prompt,
        output,
        shared_prefix,
        requests: 100 + rng.below(250) as usize,
    }
}

fn random_paged(rng: &mut Rng) -> Paged {
    let mode = [Mode::Chunked, Mode::PrefillFirst, Mode::Static][rng.below(3) as usize];
    Paged::new(PagedConfig {
        mode,
        block_size: [1, 4, 16, 32][rng.below(4) as usize],
        // Small memories force preemptions; the largest requests are rejected.
        num_blocks: 20 + rng.below(400) as u32,
        max_seqs: 1 + rng.below(64) as usize,
        max_batched_tokens: [64, 256, 2048, 100_000][rng.below(4) as usize],
        prefix_caching: rng.below(2) == 0,
        watermark: if rng.below(2) == 0 { 0.0 } else { 0.05 },
    })
}

fn check_requests(out: &servesim::Outcome, requests: usize) {
    let r = &out.report;
    assert_eq!(
        r.finished + r.rejected,
        requests,
        "every request finishes or is rejected"
    );
    for q in &out.requests {
        if q.rejected {
            assert!(q.finished.is_none());
            continue;
        }
        assert_eq!(
            q.generated, q.output,
            "request {} produced {} of {} tokens",
            q.id, q.generated, q.output
        );
        let (s, f, e) = (
            q.first_scheduled.unwrap(),
            q.first_token.unwrap(),
            q.finished.unwrap(),
        );
        assert!(
            q.arrival <= s && s < f && f <= e,
            "request {}: arrival {} scheduled {s} first token {f} finished {e}",
            q.id,
            q.arrival
        );
        assert!(
            q.blocks.is_empty(),
            "finished request {} still holds blocks",
            q.id
        );
    }
    let rel = (r.little_area - r.little_sojourn_sum).abs() / r.little_sojourn_sum.max(1e-12);
    assert!(
        rel < 1e-9,
        "Little's law: {} vs {}",
        r.little_area,
        r.little_sojourn_sum
    );
}

#[test]
fn paged_schedulers_keep_their_invariants() {
    let mut rng = Rng::new(2024);
    let (mut preemptions, mut hits) = (0, 0);
    let mut modes_seen = [false; 3];
    for case in 0..120 {
        let w = random_workload(&mut rng);
        let mut s = random_paged(&mut rng);
        let cost = Affine {
            base: 0.002 + 0.01 * rng.f64(),
            per_token: 1e-5 * rng.f64(),
            per_seq: 1e-4 * rng.f64(),
        };
        let opts = Options {
            seed: rng.next_u64(),
            check: true,
            ..Options::default()
        };
        let name = s.name();
        let out =
            run(&mut s, &cost, &w, &opts).unwrap_or_else(|e| panic!("case {case} ({name}): {e}"));
        check_requests(&out, w.requests);
        preemptions += out.report.preemptions;
        hits += (out.report.cache_hit_rate.is_finite() && out.report.cache_hit_rate > 0.0) as u32;
        modes_seen[["chunked", "prefill-first", "static"]
            .iter()
            .position(|m| *m == name)
            .unwrap()] = true;
    }
    // The random cases must actually exercise preemption and the prefix cache.
    assert!(preemptions > 1_000, "only {preemptions} preemptions");
    assert!(hits > 10, "prefix cache hit in only {hits} cases");
    assert_eq!(modes_seen, [true; 3]);
}

#[test]
fn greedy_model_keeps_its_invariants() {
    let mut rng = Rng::new(77);
    for case in 0..60 {
        let w = random_workload(&mut rng);
        let eviction = if rng.below(2) == 0 {
            Eviction::Restart
        } else {
            Eviction::Resume
        };
        let mut s = GreedyLpf::new(300 + rng.below(3000), eviction);
        let opts = Options {
            seed: rng.next_u64(),
            check: true,
            ..Options::default()
        };
        let out = run(&mut s, &Unit, &w, &opts).unwrap_or_else(|e| panic!("case {case}: {e}"));
        check_requests(&out, w.requests);
    }
}

#[test]
fn same_seed_same_run() {
    let w = Workload {
        arrivals: Arrivals::Gamma {
            rate: 20.0,
            cv: 2.0,
        },
        prompt: LengthDist::LogNormal {
            median: 300.0,
            sigma: 0.9,
        },
        output: LengthDist::Geometric { mean: 80.0 },
        shared_prefix: Some(SharedPrefix {
            groups: 3,
            len: 128,
        }),
        requests: 800,
    };
    let cfg = PagedConfig {
        mode: Mode::Chunked,
        block_size: 16,
        num_blocks: 600,
        max_seqs: 32,
        max_batched_tokens: 1024,
        prefix_caching: true,
        watermark: 0.0,
    };
    let cost = Affine {
        base: 0.005,
        per_token: 1e-5,
        per_seq: 0.0,
    };
    let a = run(
        &mut Paged::new(cfg.clone()),
        &cost,
        &w,
        &Options {
            seed: 9,
            ..Options::default()
        },
    )
    .unwrap();
    let b = run(
        &mut Paged::new(cfg.clone()),
        &cost,
        &w,
        &Options {
            seed: 9,
            ..Options::default()
        },
    )
    .unwrap();
    let c = run(
        &mut Paged::new(cfg),
        &cost,
        &w,
        &Options {
            seed: 10,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(a.report.to_json().render(), b.report.to_json().render());
    assert_ne!(a.report.to_json().render(), c.report.to_json().render());
}
