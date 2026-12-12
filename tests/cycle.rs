//! The model of Ao, Dong, Luo and Simchi-Levi: greedy admission and
//! least-progressed-first eviction on a saturated server, measured in iterations.
//!
//! With fixed lengths the server falls into an eviction cycle whose throughput
//! is (2P + L + 1) / (2 (P + L)) of the fluid rate M / E[g]. The expected numbers
//! below also come from the C simulator that accompanies "Random Output Lengths
//! and the Stability of Greedy KV-Cache Admission" (github.com/lorebrada/research,
//! code/random-output-lengths/sim/kvsim.c), run on the same inputs. With fixed
//! lengths both simulators are deterministic. kvsim.c starts each iteration by
//! executing and servesim by scheduling, so their measured windows are offset by
//! one iteration and counts can differ by an event or two out of 200,000.

use servesim::cost::Unit;
use servesim::dist::{mean_lifetime_memory, LengthDist};
use servesim::metrics::Report;
use servesim::sched::{Eviction, GreedyLpf};
use servesim::workload::{Arrivals, Workload};
use servesim::{run, Options};

fn saturated(
    prompt: LengthDist,
    output: LengthDist,
    memory: u64,
    eviction: Eviction,
    iters: u64,
) -> Report {
    let w = Workload {
        arrivals: Arrivals::Saturated,
        prompt,
        output,
        shared_prefix: None,
        requests: 0,
    };
    let mut s = GreedyLpf::new(memory, eviction);
    let opts = Options {
        seed: 1,
        max_iterations: iters,
        warmup_iterations: iters / 5,
        slo: None,
        check: false,
    };
    run(&mut s, &Unit, &w, &opts).unwrap().report
}

#[test]
fn fixed_lengths_fall_into_the_predicted_cycle() {
    // (prompt, output, completions per iteration and evictions per iteration from kvsim.c)
    let cases = [
        (100u32, 400u32, 1.0, 4.96),
        (400, 100, 4.0, 1.07),
        (1000, 1000, 0.1, 0.184),
    ];
    for (p, l, kv_completions, kv_evictions) in cases {
        let r = saturated(
            LengthDist::Fixed(p),
            LengthDist::Fixed(l),
            200_000,
            Eviction::Restart,
            250_000,
        );
        let eg = mean_lifetime_memory(&LengthDist::Fixed(p), &LengthDist::Fixed(l));
        let ratio = r.completions_per_iteration / (200_000.0 / eg);
        let predicted = (2.0 * p as f64 + l as f64 + 1.0) / (2.0 * (p + l) as f64);
        assert!(
            (ratio - predicted).abs() < 1e-9,
            "P={p} L={l}: ratio {ratio}, cycle predicts {predicted}"
        );
        assert_eq!(r.completions_per_iteration, kv_completions, "P={p} L={l}");
        let evictions = r.preemptions as f64 / r.measured_iterations as f64;
        assert!(
            (evictions - kv_evictions).abs() < 1e-9,
            "P={p} L={l}: {evictions} evictions per iteration"
        );
    }
}

#[test]
fn resuming_evicted_requests_keeps_the_fluid_rate() {
    // kvsim.c with resume semantics: 1.663505 completions and 1.90616 evictions per iteration.
    let r = saturated(
        LengthDist::Fixed(100),
        LengthDist::Fixed(400),
        200_000,
        Eviction::Resume,
        250_000,
    );
    assert!(
        (r.completions_per_iteration - 1.663505).abs() < 2e-5,
        "{}",
        r.completions_per_iteration
    );
    let evictions = r.preemptions as f64 / r.measured_iterations as f64;
    assert!((evictions - 1.90616).abs() < 2e-5, "{evictions}");
    assert_eq!(r.lost_tokens, 0);
}

#[test]
fn geometric_output_lengths_are_stable() {
    // A completely monotone survival function: the eviction-free equilibrium is
    // stable, so throughput is the fluid rate up to finite-size noise.
    let prompt = LengthDist::Fixed(100);
    let output = LengthDist::Geometric { mean: 200.0 };
    let r = saturated(
        prompt.clone(),
        output.clone(),
        100_000,
        Eviction::Restart,
        200_000,
    );
    let fluid = 100_000.0 / mean_lifetime_memory(&prompt, &output);
    let ratio = r.completions_per_iteration / fluid;
    assert!((ratio - 1.0).abs() < 0.02, "ratio {ratio}");
}

#[test]
fn memory_is_full_but_never_over_after_eviction() {
    let w = Workload {
        arrivals: Arrivals::Saturated,
        prompt: LengthDist::Uniform { lo: 50, hi: 150 },
        output: LengthDist::Uniform { lo: 100, hi: 300 },
        shared_prefix: None,
        requests: 0,
    };
    let mut s = GreedyLpf::new(20_000, Eviction::Restart);
    let opts = Options {
        seed: 3,
        max_iterations: 5_000,
        warmup_iterations: 1_000,
        slo: None,
        check: true,
    };
    let r = run(&mut s, &Unit, &w, &opts).unwrap().report;
    assert!(
        r.mean_kv_utilization > 0.97 && r.mean_kv_utilization <= 1.0,
        "{}",
        r.mean_kv_utilization
    );
}
