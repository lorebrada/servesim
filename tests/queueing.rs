//! Checks of the event loop against queueing theory.

use servesim::cost::Affine;
use servesim::dist::LengthDist;
use servesim::sched::{Mode, Paged, PagedConfig};
use servesim::workload::{Arrivals, Workload};
use servesim::{run, Options};

fn one_at_a_time() -> Paged {
    Paged::new(PagedConfig {
        mode: Mode::Chunked,
        block_size: 16,
        num_blocks: 10_000,
        max_seqs: 1,
        max_batched_tokens: 1_000_000,
        prefix_caching: false,
        watermark: 0.0,
    })
}

/// With one request at a time, a prompt prefilled in one iteration and L - 1
/// decode iterations of fixed length, the server is an M/D/1 queue with service
/// time D = L * base. Its mean wait is the Pollaczek-Khinchine value
/// lambda D^2 / (2 (1 - rho)).
#[test]
fn single_request_batches_are_an_md1_queue() {
    let (base, l) = (0.001, 10u32);
    let d = base * l as f64;
    for rho in [0.5, 0.8] {
        let lambda = rho / d;
        let w = Workload {
            arrivals: Arrivals::Poisson { rate: lambda },
            prompt: LengthDist::Fixed(32),
            output: LengthDist::Fixed(l),
            shared_prefix: None,
            requests: 200_000,
        };
        let cost = Affine {
            base,
            per_token: 0.0,
            per_seq: 0.0,
        };
        let out = run(&mut one_at_a_time(), &cost, &w, &Options::default()).unwrap();
        let wq = out.report.queueing.mean;
        let pk = lambda * d * d / (2.0 * (1.0 - rho));
        assert!(
            (wq - pk).abs() / pk < 0.03,
            "rho {rho}: mean wait {wq}, Pollaczek-Khinchine {pk}"
        );
        // Service is exactly D, so time in system is wait + D for every request.
        for r in out.requests.iter().take(1000) {
            let sojourn = r.finished.unwrap() - r.arrival;
            let wait = r.first_scheduled.unwrap() - r.arrival;
            assert!((sojourn - wait - d).abs() < 1e-9);
        }
    }
}

/// Little's law on the sample path: when the system starts and ends empty, the
/// integral of the number of requests present equals the sum of their times in
/// the system. The engine counts the first from the scheduler's queues and the
/// second from timestamps, so a request lost or counted twice breaks it.
#[test]
fn littles_law_holds_exactly() {
    for (policy, rate) in [
        (Mode::Chunked, 30.0),
        (Mode::PrefillFirst, 30.0),
        (Mode::Static, 6.0),
    ] {
        let w = Workload {
            arrivals: Arrivals::Gamma { rate, cv: 2.0 },
            prompt: LengthDist::LogNormal {
                median: 400.0,
                sigma: 0.7,
            },
            output: LengthDist::Geometric { mean: 60.0 },
            shared_prefix: None,
            requests: 3_000,
        };
        let mut s = Paged::new(PagedConfig {
            mode: policy,
            block_size: 16,
            num_blocks: 4_000,
            max_seqs: 64,
            max_batched_tokens: 8192,
            prefix_caching: false,
            watermark: 0.01,
        });
        let cost = Affine {
            base: 0.004,
            per_token: 2e-6,
            per_seq: 1e-5,
        };
        let r = run(&mut s, &cost, &w, &Options::default()).unwrap().report;
        assert_eq!(r.finished + r.rejected, 3_000);
        let rel = (r.little_area - r.little_sojourn_sum).abs() / r.little_sojourn_sum;
        assert!(
            rel < 1e-9,
            "{policy:?}: area {} vs sojourn {}",
            r.little_area,
            r.little_sojourn_sum
        );
    }
}
