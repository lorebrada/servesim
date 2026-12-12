//! Prints every table in the README: `cargo run --release --example tables`.
//!
//! The runs use the roofline model of Llama 3.1 8B on one H100 SXM at 60% of
//! peak compute and 80% of peak bandwidth, plus 2 ms per iteration, so the
//! absolute times are those of a made-up but plausible server. The comparisons
//! are the point, not the milliseconds.

use servesim::cost::{self, CostModel, Roofline, Unit};
use servesim::dist::{mean_lifetime_memory, LengthDist};
use servesim::metrics::{Report, Slo};
use servesim::sched::{Eviction, GreedyLpf, Mode, Paged, PagedConfig};
use servesim::workload::{Arrivals, SharedPrefix, Workload};
use servesim::{run, Options};

fn server() -> Roofline {
    let mut r = Roofline::new(
        cost::gpu("h100-sxm").unwrap(),
        cost::model("llama-3.1-8b").unwrap(),
        1,
    );
    r.compute_efficiency = 0.6;
    r.memory_efficiency = 0.8;
    r.overhead = 0.002;
    r
}

fn paged(mode: Mode, kv_tokens: u64, budget: u32, prefix: bool, watermark: f64) -> Paged {
    Paged::new(PagedConfig {
        mode,
        block_size: 16,
        num_blocks: (kv_tokens / 16) as u32,
        max_seqs: 256,
        max_batched_tokens: budget,
        prefix_caching: prefix,
        watermark,
    })
}

fn go(
    s: &mut dyn servesim::sched::Scheduler,
    cost: &dyn CostModel,
    w: &Workload,
    slo: Option<Slo>,
) -> Report {
    run(
        s,
        cost,
        w,
        &Options {
            seed: 1,
            slo,
            ..Options::default()
        },
    )
    .unwrap()
    .report
}

fn ms(x: f64) -> String {
    if x >= 10_000.0 {
        format!("{:.0} s", x / 1000.0)
    } else {
        format!("{:.0}", x)
    }
}

fn main() {
    let cost = server();
    let kv = cost.kv_capacity_tokens(0.9);
    println!("KV cache that fits next to the weights: {kv} tokens\n");

    println!("## Batching policies, long prompts at 6 requests/s\n");
    let w = Workload {
        arrivals: Arrivals::Poisson { rate: 6.0 },
        prompt: LengthDist::LogNormal {
            median: 2000.0,
            sigma: 0.8,
        },
        output: LengthDist::Geometric { mean: 200.0 },
        shared_prefix: None,
        requests: 3000,
    };
    let slo = Some(Slo {
        ttft: 2.0,
        tpot: 0.05,
    });
    println!("| policy | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | SLO met |");
    println!("|---|---:|---:|---:|---:|---:|");
    let rows: Vec<(&str, Paged)> = vec![
        ("static batching", paged(Mode::Static, kv, 8192, false, 0.0)),
        (
            "prefill-first",
            paged(Mode::PrefillFirst, kv, 8192, false, 0.01),
        ),
        (
            "chunked, 8192-token budget",
            paged(Mode::Chunked, kv, 8192, false, 0.0),
        ),
        (
            "chunked, 512-token budget",
            paged(Mode::Chunked, kv, 512, false, 0.0),
        ),
    ];
    for (name, mut s) in rows {
        let r = go(&mut s, &cost, &w, slo);
        println!(
            "| {name} | {} | {} | {:.1} | {:.1} | {:.1}% |",
            ms(r.ttft.p50 * 1e3),
            ms(r.ttft.p99 * 1e3),
            r.tpot.p50 * 1e3,
            r.tpot.p99 * 1e3,
            100.0 * r.slo_attainment
        );
    }

    println!("\n## Load sweep, chunked prefill\n");
    println!("| offered req/s | served req/s | TTFT p50 | TTFT p99 | TPOT p99 | running | KV cache used |");
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for rate in [5.0, 10.0, 15.0, 20.0, 22.0, 24.0, 26.0] {
        let w = Workload {
            arrivals: Arrivals::Poisson { rate },
            prompt: LengthDist::LogNormal {
                median: 800.0,
                sigma: 0.8,
            },
            output: LengthDist::Geometric { mean: 250.0 },
            shared_prefix: None,
            requests: 4000,
        };
        let r = go(
            &mut paged(Mode::Chunked, kv, 8192, false, 0.0),
            &cost,
            &w,
            None,
        );
        println!(
            "| {rate} | {:.2} | {} | {} | {:.1} | {:.0} | {:.0}% |",
            r.requests_per_s,
            ms(r.ttft.p50 * 1e3),
            ms(r.ttft.p99 * 1e3),
            r.tpot.p99 * 1e3,
            r.mean_running,
            100.0 * r.mean_kv_utilization
        );
    }

    println!("\n## Prefix caching: four system prompts of 2,000 tokens, 10 requests/s\n");
    let w = Workload {
        arrivals: Arrivals::Poisson { rate: 10.0 },
        prompt: LengthDist::LogNormal {
            median: 300.0,
            sigma: 0.8,
        },
        output: LengthDist::Geometric { mean: 200.0 },
        shared_prefix: Some(SharedPrefix {
            groups: 4,
            len: 2000,
        }),
        requests: 4000,
    };
    println!("| prefix caching | TTFT p50 | TTFT p99 | TPOT p50 | tokens per iteration | blocks found in cache |");
    println!("|---|---:|---:|---:|---:|---:|");
    for prefix in [false, true] {
        let r = go(
            &mut paged(Mode::Chunked, kv, 2048, prefix, 0.0),
            &cost,
            &w,
            None,
        );
        println!(
            "| {} | {} | {} | {:.1} | {:.0} | {} |",
            if prefix { "on" } else { "off" },
            ms(r.ttft.p50 * 1e3),
            ms(r.ttft.p99 * 1e3),
            r.tpot.p50 * 1e3,
            r.mean_batch_tokens,
            if prefix {
                format!("{:.1}%", 100.0 * r.cache_hit_rate)
            } else {
                "-".into()
            }
        );
    }

    println!("\n## Memory pressure: a 40,000-token KV cache, 8 requests/s offered\n");
    let w = Workload {
        arrivals: Arrivals::Poisson { rate: 8.0 },
        prompt: LengthDist::LogNormal {
            median: 800.0,
            sigma: 0.8,
        },
        output: LengthDist::Geometric { mean: 400.0 },
        shared_prefix: None,
        requests: 3000,
    };
    println!("| policy | served req/s | preemptions | most preemptions of one request | tokens recomputed |");
    println!("|---|---:|---:|---:|---:|");
    let rows: Vec<(&str, Paged)> = vec![
        (
            "prefill-first, 1% watermark",
            paged(Mode::PrefillFirst, 40_000, 2048, false, 0.01),
        ),
        ("chunked", paged(Mode::Chunked, 40_000, 2048, false, 0.0)),
        (
            "chunked, 3% watermark",
            paged(Mode::Chunked, 40_000, 2048, false, 0.03),
        ),
        (
            "chunked, prefix caching",
            paged(Mode::Chunked, 40_000, 2048, true, 0.0),
        ),
    ];
    for (name, mut s) in rows {
        let r = go(&mut s, &cost, &w, None);
        println!(
            "| {name} | {:.2} | {} | {} | {:.2} M |",
            r.requests_per_s,
            r.preemptions,
            r.max_preemptions,
            r.recomputed_tokens as f64 / 1e6
        );
    }

    println!("\n## The eviction cycle of greedy admission (Ao et al.), 200,000 tokens\n");
    println!("| prompt | output | predicted | simulated | evictions per iteration |");
    println!("|---:|---:|---:|---:|---:|");
    for (p, l) in [(100u32, 400u32), (400, 100), (1000, 1000), (50, 2000)] {
        let memory = if p + l < 4000 { 200_000 } else { 400_000 };
        let w = Workload {
            arrivals: Arrivals::Saturated,
            prompt: LengthDist::Fixed(p),
            output: LengthDist::Fixed(l),
            shared_prefix: None,
            requests: 0,
        };
        let mut s = GreedyLpf::new(memory, Eviction::Restart);
        let opts = Options {
            seed: 1,
            max_iterations: 250_000,
            warmup_iterations: 50_000,
            ..Options::default()
        };
        let r = run(&mut s, &Unit, &w, &opts).unwrap().report;
        let fluid = memory as f64 / mean_lifetime_memory(&w.prompt, &w.output);
        let predicted = (2.0 * p as f64 + l as f64 + 1.0) / (2.0 * (p + l) as f64);
        println!(
            "| {p} | {l} | {predicted:.5} | {:.5} | {:.3} |",
            r.completions_per_iteration / fluid,
            r.preemptions as f64 / r.measured_iterations as f64
        );
    }
}
