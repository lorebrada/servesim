//! The simulation loop.
//!
//! Time advances one iteration at a time. Each iteration the scheduler picks a
//! batch, the cost model says how long it takes, and at the end of it every
//! request in the batch has processed its new tokens; a request whose known
//! tokens are all computed emits its next output token. Requests that arrive
//! while an iteration runs wait for the next one, as they do in a real server.

use crate::cost::CostModel;
use crate::kv::CacheStats;
use crate::metrics::{Report, Slo, Summary};
use crate::request::Request;
use crate::sched::{Counters, Scheduler, Source};
use crate::workload::{Arrivals, Generator, RequestSpec, Workload};

#[derive(Clone, Debug)]
pub struct Options {
    pub seed: u64,
    /// Stop after this many iterations. A saturated workload needs a limit.
    pub max_iterations: u64,
    /// Iterations left out of the throughput and utilization statistics.
    pub warmup_iterations: u64,
    pub slo: Option<Slo>,
    /// Check the scheduler's invariants after every iteration (slow; for tests).
    pub check: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            seed: 1,
            max_iterations: u64::MAX,
            warmup_iterations: 0,
            slo: None,
            check: false,
        }
    }
}

pub struct Outcome {
    pub report: Report,
    pub requests: Vec<Request>,
}

struct Backlog<'a> {
    generator: &'a mut Generator,
}

impl Source for Backlog<'_> {
    fn pull(&mut self, reqs: &mut Vec<Request>, now: f64) -> Option<usize> {
        let spec = self.generator.next(now)?;
        let idx = reqs.len();
        reqs.push(Request::new(idx as u32, &spec));
        Some(idx)
    }
}

struct Empty;

impl Source for Empty {
    fn pull(&mut self, _: &mut Vec<Request>, _: f64) -> Option<usize> {
        None
    }
}

pub fn run(
    sched: &mut dyn Scheduler,
    cost: &dyn CostModel,
    workload: &Workload,
    opts: &Options,
) -> Result<Outcome, String> {
    let saturated = workload.arrivals == Arrivals::Saturated;
    if saturated && opts.max_iterations == u64::MAX {
        return Err("a saturated workload needs an iteration limit".into());
    }
    let mut generator = Generator::new(workload.clone(), opts.seed);
    let mut reqs: Vec<Request> = Vec::new();
    let mut next: Option<RequestSpec> = if saturated { None } else { generator.next(0.0) };
    let mut now = next.map_or(0.0, |s| s.arrival);
    let mut iteration = 0u64;
    let mut rejected = 0usize;
    let mut in_system = 0usize;

    let mut area = 0.0;
    // Counters at the start of the measured window.
    let mut baseline: Option<(Counters, CacheStats)> = None;
    let (mut measured, mut window_start) = (0u64, f64::NAN);
    let (mut kv_time, mut running_time, mut waiting_time, mut tokens) = (0.0, 0.0, 0.0, 0.0);

    loop {
        while let Some(spec) = next {
            if spec.arrival > now {
                break;
            }
            let idx = reqs.len();
            let mut r = Request::new(idx as u32, &spec);
            if sched.admissible(&r) {
                sched.enqueue(idx);
                in_system += 1;
                // It has been in the system since it arrived, even if that was mid-iteration.
                area += now - spec.arrival;
            } else {
                r.rejected = true;
                rejected += 1;
            }
            reqs.push(r);
            next = generator.next(now);
        }
        if iteration >= opts.max_iterations {
            break;
        }

        if iteration == opts.warmup_iterations && baseline.is_none() {
            baseline = Some((sched.counters(), sched.cache_stats()));
        }
        let batch = if saturated {
            sched.schedule(
                &mut reqs,
                now,
                &mut Backlog {
                    generator: &mut generator,
                },
            )
        } else {
            sched.schedule(&mut reqs, now, &mut Empty)
        };
        if batch.is_empty() {
            if sched.running() > 0 {
                return Err(format!(
                    "iteration {iteration}: requests are running but none was scheduled"
                ));
            }
            match next {
                Some(spec) if sched.waiting() == 0 => {
                    now = now.max(spec.arrival);
                    continue;
                }
                None if sched.waiting() == 0 => break,
                _ => {
                    return Err(format!(
                        "iteration {iteration}: {} requests wait and nothing can run; is a request larger than memory?",
                        sched.waiting()
                    ))
                }
            }
        }

        let n_system = sched.waiting() + sched.running();
        if !saturated && n_system != in_system {
            return Err(format!("iteration {iteration}: scheduler holds {n_system} requests, {in_system} arrived and unfinished"));
        }
        let kv_used = sched.kv_used() as f64;
        let dt = cost.step_time(&batch);
        if dt.is_nan() || dt <= 0.0 {
            return Err(format!("iteration {iteration}: step time {dt}"));
        }
        let end = now + dt;
        area += n_system as f64 * dt;

        let mut finished = Vec::new();
        for item in &batch.items {
            let r = &mut reqs[item.req];
            r.computed += item.tokens;
            if r.computed == r.known() {
                r.generated += 1;
                r.first_token.get_or_insert(end);
                if r.generated == r.output {
                    r.finished = Some(end);
                    r.finished_iter = iteration;
                    finished.push(item.req);
                }
            }
        }
        sched.finish_step(&batch, &mut reqs, &finished);
        in_system -= finished.len().min(in_system);

        if iteration >= opts.warmup_iterations {
            if measured == 0 {
                window_start = now;
            }
            measured += 1;
            kv_time += dt * kv_used / sched.kv_capacity() as f64;
            running_time += dt * batch.len() as f64;
            waiting_time += dt * sched.waiting() as f64;
            tokens += batch.tokens() as f64;
        }
        now = end;
        iteration += 1;
        if opts.check {
            sched
                .check(&reqs)
                .map_err(|e| format!("after iteration {iteration}: {e}"))?;
        }
    }

    let duration = if measured > 0 {
        now - window_start
    } else {
        0.0
    };
    let done: Vec<&Request> = reqs
        .iter()
        .filter(|r| r.is_finished() && r.finished_iter >= opts.warmup_iterations)
        .collect();
    let (base_counters, base_cache) =
        baseline.unwrap_or_else(|| (sched.counters(), sched.cache_stats()));
    let counters = sched.counters().since(&base_counters);
    let cache = sched.cache_stats().since(&base_cache);
    let per_s = |x: f64| {
        if duration > 0.0 {
            x / duration
        } else {
            f64::NAN
        }
    };
    let ttft: Vec<f64> = done
        .iter()
        .map(|r| r.first_token.unwrap() - r.arrival)
        .collect();
    let tpot: Vec<f64> = done
        .iter()
        .filter(|r| r.output >= 2)
        .map(|r| (r.finished.unwrap() - r.first_token.unwrap()) / (r.output - 1) as f64)
        .collect();
    let e2e: Vec<f64> = done
        .iter()
        .map(|r| r.finished.unwrap() - r.arrival)
        .collect();
    let queueing: Vec<f64> = done
        .iter()
        .map(|r| r.first_scheduled.unwrap() - r.arrival)
        .collect();
    let met = match opts.slo {
        Some(slo) => done
            .iter()
            .filter(|r| {
                let ttft = r.first_token.unwrap() - r.arrival;
                let tpot = if r.output >= 2 {
                    (r.finished.unwrap() - r.first_token.unwrap()) / (r.output - 1) as f64
                } else {
                    0.0
                };
                ttft <= slo.ttft && tpot <= slo.tpot
            })
            .count(),
        None => 0,
    };
    let sojourn: f64 = reqs
        .iter()
        .filter(|r| r.is_finished())
        .map(|r| r.finished.unwrap() - r.arrival)
        .sum();
    let report = Report {
        policy: sched.name(),
        cost: cost.describe(),
        workload: format!(
            "{} arrivals, prompt {}, output {}{}",
            workload.arrivals,
            workload.prompt,
            workload.output,
            match workload.shared_prefix {
                Some(sp) => format!(
                    ", shared prefix of {} tokens in {} groups",
                    sp.len, sp.groups
                ),
                None => String::new(),
            }
        ),
        duration,
        iterations: iteration,
        measured_iterations: measured,
        finished: done.len(),
        rejected,
        requests_per_s: per_s(done.len() as f64),
        input_tokens_per_s: per_s(done.iter().map(|r| r.prompt as f64).sum()),
        output_tokens_per_s: per_s(done.iter().map(|r| r.output as f64).sum()),
        ttft: Summary::of(ttft),
        tpot: Summary::of(tpot),
        e2e: Summary::of(e2e),
        queueing: Summary::of(queueing),
        slo: opts.slo,
        slo_attainment: if done.is_empty() {
            f64::NAN
        } else {
            met as f64 / done.len() as f64
        },
        goodput_rps: per_s(met as f64),
        admissions: counters.admissions,
        preemptions: counters.preemptions,
        preempted_requests: done.iter().filter(|r| r.preemptions > 0).count(),
        max_preemptions: done.iter().map(|r| r.preemptions).max().unwrap_or(0),
        recomputed_tokens: counters.recomputed_tokens,
        lost_tokens: counters.lost_tokens,
        cache_hit_rate: if cache.queried_blocks > 0 {
            cache.hit_blocks as f64 / cache.queried_blocks as f64
        } else {
            f64::NAN
        },
        cache_evicted_blocks: cache.evicted_blocks,
        mean_kv_utilization: kv_time / duration,
        mean_running: running_time / duration,
        mean_waiting: waiting_time / duration,
        mean_batch_tokens: if measured > 0 {
            tokens / measured as f64
        } else {
            f64::NAN
        },
        completions_per_iteration: if measured > 0 {
            done.len() as f64 / measured as f64
        } else {
            f64::NAN
        },
        little_area: area,
        little_sojourn_sum: sojourn,
    };
    Ok(Outcome {
        report,
        requests: reqs,
    })
}
