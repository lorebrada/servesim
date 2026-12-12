use servesim::cost::{self, Affine, CostModel, Roofline, Unit};
use servesim::dist::{mean_lifetime_memory, LengthDist};
use servesim::metrics::Slo;
use servesim::sched::{Eviction, GreedyLpf, Mode, Paged, PagedConfig, Scheduler};
use servesim::workload::{Arrivals, SharedPrefix, Workload};
use servesim::{run, Options};
use std::collections::BTreeMap;
use std::process::ExitCode;

const USAGE: &str = "\
servesim: a discrete-event simulator of an LLM inference server

usage:
  servesim run     [options]               simulate one workload and print a summary
  servesim sweep   --rates R1,R2,... [options]   one run per Poisson rate, as CSV
  servesim cycle   --prompt P --output L --memory M [--eviction restart|resume]
                   greedy admission with least-progressed eviction (Ao et al.),
                   saturated, in iterations; compares throughput with the fluid rate
  servesim presets list the GPUs and models

workload
  --arrivals SPEC        poisson:RATE, gamma:RATE:CV, all-at-once, saturated  [poisson:4]
  --rate R               shorthand for --arrivals poisson:R
  --requests N           number of requests                                    [2000]
  --prompt DIST          fixed:N, uniform:LO:HI, geometric:MEAN, lognormal:MEDIAN:SIGMA,
                         gamma:MEAN:CV, file:PATH                         [lognormal:800:0.8]
  --output DIST          same forms                                        [geometric:250]
  --shared-prefix G:LEN  prompts start with one of G shared prefixes of LEN tokens

server
  --policy NAME          chunked, prefill-first, static, greedy-lpf, greedy-lpf-resume  [chunked]
  --gpu KEY --model KEY --tp N                       [h100-sxm, llama-3.1-8b, 1]
  --memory-fraction F    share of GPU memory for weights and KV cache          [0.9]
  --kv-tokens N          KV cache size in tokens (default: what fits in memory)
  --block-size N         tokens per KV block                                   [16]
  --max-seqs N           requests per iteration                                [256]
  --max-batched-tokens N token budget per iteration                            [8192]
  --prefix-caching       share KV blocks of identical prompt prefixes
  --watermark F          share of blocks kept free when admitting  [0.01 prefill-first, else 0]

cost
  --cost MODEL           roofline, unit, affine:BASE:PER_TOKEN:PER_REQUEST     [roofline]
  --compute-efficiency F --memory-efficiency F   fractions of datasheet peak   [1, 1]
  --overhead SECONDS     fixed time per iteration                              [0]

run
  --slo-ttft S --slo-tpot S   latency targets in seconds, for goodput
  --seed N  --iterations N  --warmup N  --json  --check
";

struct Args {
    values: BTreeMap<String, String>,
    flags: Vec<String>,
}

const VALUE_OPTIONS: &[&str] = &[
    "arrivals",
    "rate",
    "requests",
    "prompt",
    "output",
    "shared-prefix",
    "policy",
    "gpu",
    "model",
    "tp",
    "memory-fraction",
    "kv-tokens",
    "block-size",
    "max-seqs",
    "max-batched-tokens",
    "watermark",
    "cost",
    "compute-efficiency",
    "memory-efficiency",
    "overhead",
    "slo-ttft",
    "slo-tpot",
    "seed",
    "iterations",
    "warmup",
    "rates",
    "memory",
    "eviction",
];
const FLAG_OPTIONS: &[&str] = &["prefix-caching", "json", "check"];

impl Args {
    fn parse(args: &[String]) -> Result<Args, String> {
        let mut values = BTreeMap::new();
        let mut flags = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            let Some(name) = a.strip_prefix("--") else {
                return Err(format!("unexpected argument {a:?}"));
            };
            let (name, inline) = match name.split_once('=') {
                Some((n, v)) => (n, Some(v.to_string())),
                None => (name, None),
            };
            if FLAG_OPTIONS.contains(&name) {
                flags.push(name.to_string());
            } else if VALUE_OPTIONS.contains(&name) {
                let v = match inline {
                    Some(v) => v,
                    None => {
                        i += 1;
                        args.get(i)
                            .cloned()
                            .ok_or_else(|| format!("--{name} needs a value"))?
                    }
                };
                values.insert(name.to_string(), v);
            } else {
                return Err(format!("unknown option --{name}"));
            }
            i += 1;
        }
        Ok(Args { values, flags })
    }

    fn has(&self, flag: &str) -> bool {
        self.flags.iter().any(|f| f == flag)
    }

    fn str_or<'a>(&'a self, key: &str, default: &'a str) -> &'a str {
        self.values.get(key).map(String::as_str).unwrap_or(default)
    }

    fn num<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.values.get(key) {
            Some(v) => v
                .parse::<T>()
                .map_err(|_| format!("--{key}: cannot parse {v:?}")),
            None => Ok(default),
        }
    }

    fn opt_num<T: std::str::FromStr>(&self, key: &str) -> Result<Option<T>, String> {
        match self.values.get(key) {
            Some(v) => v
                .parse::<T>()
                .map(Some)
                .map_err(|_| format!("--{key}: cannot parse {v:?}")),
            None => Ok(None),
        }
    }
}

struct Setup {
    workload: Workload,
    cost: Box<dyn CostModel>,
    kv_tokens: u64,
    options: Options,
    unit: (&'static str, f64),
}

fn setup(args: &Args) -> Result<Setup, String> {
    let arrivals = match (args.values.get("rate"), args.values.get("arrivals")) {
        (Some(_), Some(_)) => return Err("give --rate or --arrivals, not both".into()),
        (Some(r), None) => Arrivals::parse(&format!("poisson:{r}"))?,
        (None, Some(a)) => Arrivals::parse(a)?,
        (None, None) => Arrivals::Poisson { rate: 4.0 },
    };
    let shared_prefix = match args.values.get("shared-prefix") {
        Some(s) => {
            let (g, l) = s
                .split_once(':')
                .ok_or("--shared-prefix wants GROUPS:LENGTH")?;
            let groups = g
                .parse::<u32>()
                .map_err(|_| "--shared-prefix: bad group count")?;
            let len = l
                .parse::<u32>()
                .map_err(|_| "--shared-prefix: bad length")?;
            Some(SharedPrefix { groups, len })
        }
        None => None,
    };
    let workload = Workload {
        arrivals,
        prompt: LengthDist::parse(args.str_or("prompt", "lognormal:800:0.8"))?,
        output: LengthDist::parse(args.str_or("output", "geometric:250"))?,
        shared_prefix,
        requests: args.num("requests", 2000usize)?,
    };

    let gpu = cost::gpu(args.str_or("gpu", "h100-sxm"))?;
    let model = cost::model(args.str_or("model", "llama-3.1-8b"))?;
    let tp: u32 = args.num("tp", 1)?;
    let mut roofline = Roofline::new(gpu, model, tp.max(1));
    roofline.compute_efficiency = args.num("compute-efficiency", 1.0)?;
    roofline.memory_efficiency = args.num("memory-efficiency", 1.0)?;
    roofline.overhead = args.num("overhead", 0.0)?;
    let memory_fraction: f64 = args.num("memory-fraction", 0.9)?;
    let kv_tokens = match args.opt_num::<u64>("kv-tokens")? {
        Some(k) => k,
        None => roofline.kv_capacity_tokens(memory_fraction),
    };
    if kv_tokens == 0 {
        return Err(format!(
            "{} does not fit in {} x {} at {memory_fraction} of memory",
            model.name, tp, gpu.name
        ));
    }
    let cost_spec = args.str_or("cost", "roofline");
    let (cost, unit): (Box<dyn CostModel>, (&'static str, f64)) = match cost_spec {
        "roofline" => (Box::new(roofline), ("ms", 1e3)),
        "unit" => (Box::new(Unit), ("iterations", 1.0)),
        s if s.starts_with("affine:") => {
            let parts: Vec<f64> = s[7..]
                .split(':')
                .map(|x| {
                    x.parse::<f64>()
                        .map_err(|_| format!("--cost: bad number {x:?}"))
                })
                .collect::<Result<_, _>>()?;
            let [base, per_token, per_seq] = parts[..] else {
                return Err("--cost affine:BASE:PER_TOKEN:PER_REQUEST".into());
            };
            (
                Box::new(Affine {
                    base,
                    per_token,
                    per_seq,
                }),
                ("ms", 1e3),
            )
        }
        other => return Err(format!("unknown cost model {other:?}")),
    };
    let slo = match (
        args.opt_num::<f64>("slo-ttft")?,
        args.opt_num::<f64>("slo-tpot")?,
    ) {
        (Some(ttft), Some(tpot)) => Some(Slo { ttft, tpot }),
        (None, None) => None,
        _ => return Err("give both --slo-ttft and --slo-tpot".into()),
    };
    let options = Options {
        seed: args.num("seed", 1u64)?,
        max_iterations: args.num("iterations", u64::MAX)?,
        warmup_iterations: args.num("warmup", 0u64)?,
        slo,
        check: args.has("check"),
    };
    Ok(Setup {
        workload,
        cost,
        kv_tokens,
        options,
        unit,
    })
}

fn scheduler(args: &Args, kv_tokens: u64) -> Result<Box<dyn Scheduler>, String> {
    let policy = args.str_or("policy", "chunked");
    let block_size: u32 = args.num("block-size", 16)?;
    if block_size == 0 {
        return Err("--block-size must be positive".into());
    }
    let mode = match policy {
        "chunked" => Mode::Chunked,
        "prefill-first" => Mode::PrefillFirst,
        "static" => Mode::Static,
        "greedy-lpf" => return Ok(Box::new(GreedyLpf::new(kv_tokens, Eviction::Restart))),
        "greedy-lpf-resume" => return Ok(Box::new(GreedyLpf::new(kv_tokens, Eviction::Resume))),
        other => return Err(format!("unknown policy {other:?}")),
    };
    let num_blocks =
        u32::try_from(kv_tokens / block_size as u64).map_err(|_| "KV cache too large")?;
    Ok(Box::new(Paged::new(PagedConfig {
        mode,
        block_size,
        num_blocks,
        max_seqs: args.num("max-seqs", 256usize)?,
        max_batched_tokens: args.num("max-batched-tokens", 8192u32)?,
        prefix_caching: args.has("prefix-caching"),
        watermark: args.num(
            "watermark",
            if mode == Mode::PrefillFirst {
                0.01
            } else {
                0.0
            },
        )?,
    })))
}

fn cmd_run(raw: &[String]) -> Result<(), String> {
    let args = Args::parse(raw)?;
    let s = setup(&args)?;
    let mut sched = scheduler(&args, s.kv_tokens)?;
    let out = run(sched.as_mut(), s.cost.as_ref(), &s.workload, &s.options)?;
    if args.has("json") {
        println!(
            "{}",
            out.report
                .to_json()
                .field("kv_tokens", s.kv_tokens as f64)
                .render()
        );
    } else {
        print!("{}", out.report.render(s.unit.0, s.unit.1));
        println!("KV cache    {} tokens", group_digits(s.kv_tokens));
    }
    Ok(())
}

fn cmd_sweep(raw: &[String]) -> Result<(), String> {
    let mut args = Args::parse(raw)?;
    let rates: Vec<f64> = args
        .values
        .remove("rates")
        .ok_or("sweep needs --rates R1,R2,...")?
        .split(',')
        .map(|r| {
            r.trim()
                .parse::<f64>()
                .map_err(|_| format!("bad rate {r:?}"))
        })
        .collect::<Result<_, _>>()?;
    if args.values.contains_key("arrivals") {
        return Err("sweep sets Poisson arrivals itself; drop --arrivals".into());
    }
    println!("rate,requests_per_s,output_tokens_per_s,ttft_p50,ttft_p99,tpot_p50,tpot_p99,e2e_p50,e2e_p99,slo_attainment,preemptions,mean_running,kv_utilization");
    for rate in rates {
        args.values.insert("rate".into(), rate.to_string());
        let s = setup(&args)?;
        let mut sched = scheduler(&args, s.kv_tokens)?;
        let r = run(sched.as_mut(), s.cost.as_ref(), &s.workload, &s.options)?.report;
        println!(
            "{rate},{:.4},{:.1},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{},{:.2},{:.4}",
            r.requests_per_s,
            r.output_tokens_per_s,
            r.ttft.p50,
            r.ttft.p99,
            r.tpot.p50,
            r.tpot.p99,
            r.e2e.p50,
            r.e2e.p99,
            r.slo_attainment,
            r.preemptions,
            r.mean_running,
            r.mean_kv_utilization
        );
    }
    Ok(())
}

fn cmd_cycle(raw: &[String]) -> Result<(), String> {
    let args = Args::parse(raw)?;
    let prompt = LengthDist::parse(args.values.get("prompt").ok_or("cycle needs --prompt")?)?;
    let output = LengthDist::parse(args.values.get("output").ok_or("cycle needs --output")?)?;
    let memory: u64 = args.num("memory", 200_000)?;
    let eviction = match args.str_or("eviction", "restart") {
        "restart" => Eviction::Restart,
        "resume" => Eviction::Resume,
        other => return Err(format!("--eviction restart or resume, not {other:?}")),
    };
    let iterations: u64 = args.num("iterations", 250_000)?;
    let warmup: u64 = args.num("warmup", iterations / 5)?;
    let workload = Workload {
        arrivals: Arrivals::Saturated,
        prompt: prompt.clone(),
        output: output.clone(),
        shared_prefix: None,
        requests: 0,
    };
    let mut sched = GreedyLpf::new(memory, eviction);
    let options = Options {
        seed: args.num("seed", 1u64)?,
        max_iterations: iterations,
        warmup_iterations: warmup,
        slo: None,
        check: args.has("check"),
    };
    let r = run(&mut sched, &Unit, &workload, &options)?.report;
    let eg = mean_lifetime_memory(&prompt, &output);
    let fluid = memory as f64 / eg;
    let ratio = r.completions_per_iteration / fluid;
    if args.has("json") {
        let j = r
            .to_json()
            .field("memory", memory as f64)
            .field("mean_lifetime_memory", eg)
            .field("fluid_rate", fluid)
            .field("throughput_ratio", ratio);
        println!("{}", j.render());
        return Ok(());
    }
    println!(
        "greedy admission, least-progressed eviction ({}), memory {} tokens",
        sched.name(),
        group_digits(memory)
    );
    println!(
        "prompt {prompt}, output {output}; {} iterations measured after {warmup}",
        r.measured_iterations
    );
    println!(
        "completions per iteration   {:.5}",
        r.completions_per_iteration
    );
    println!(
        "fluid rate M / E[g]         {:.5}   (E[g] = {:.1})",
        fluid, eg
    );
    println!("ratio                       {ratio:.5}");
    if let (LengthDist::Fixed(p), LengthDist::Fixed(l)) = (&prompt, &output) {
        let (p, l) = (*p as f64, *l as f64);
        println!(
            "eviction cycle predicts     {:.5}   (2P + L + 1) / (2 (P + L))",
            (2.0 * p + l + 1.0) / (2.0 * (p + l))
        );
    }
    println!(
        "evictions per iteration     {:.4}   ({} output tokens thrown away)",
        r.preemptions as f64 / r.measured_iterations as f64,
        r.lost_tokens
    );
    println!("mean active requests        {:.2}", r.mean_running);
    println!(
        "mean memory in use          {:.2}%",
        100.0 * r.mean_kv_utilization
    );
    Ok(())
}

fn cmd_presets() -> Result<(), String> {
    println!(
        "{:<15}{:<24}{:>16}{:>14}{:>10}",
        "GPU", "", "BF16 dense", "bandwidth", "memory"
    );
    for g in cost::GPUS {
        println!(
            "{:<15}{:<24}{:>10.1} TF/s{:>9.2} TB/s{:>7.0} GB",
            g.key,
            g.name,
            g.flops / 1e12,
            g.bandwidth / 1e12,
            g.memory / 1e9
        );
    }
    println!();
    println!(
        "{:<15}{:<18}{:>8}{:>8}{:>10}{:>14}",
        "model", "", "layers", "heads", "KV heads", "KV per token"
    );
    for m in cost::MODELS {
        println!(
            "{:<15}{:<18}{:>8}{:>8}{:>10}{:>11} KiB",
            m.key,
            m.name,
            m.layers,
            m.heads,
            m.kv_heads,
            m.kv_bytes_per_token() / 1024.0
        );
    }
    Ok(())
}

fn group_digits(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("run") => cmd_run(&args[1..]),
        Some("sweep") => cmd_sweep(&args[1..]),
        Some("cycle") => cmd_cycle(&args[1..]),
        Some("presets") => cmd_presets(),
        Some("help") | Some("-h") | Some("--help") | None => {
            print!("{USAGE}");
            Ok(())
        }
        Some(other) => Err(format!("unknown command {other:?}; try servesim --help")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("servesim: {e}");
            ExitCode::FAILURE
        }
    }
}
