//! Summary statistics of a run.

use crate::json::Json;

/// Mean and percentiles of a sample. Percentiles interpolate linearly between
/// order statistics (the default of numpy.percentile).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub n: usize,
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
}

impl Summary {
    pub fn of(mut xs: Vec<f64>) -> Summary {
        if xs.is_empty() {
            return Summary {
                n: 0,
                mean: f64::NAN,
                p50: f64::NAN,
                p90: f64::NAN,
                p99: f64::NAN,
                max: f64::NAN,
            };
        }
        xs.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in samples"));
        let n = xs.len();
        Summary {
            n,
            mean: xs.iter().sum::<f64>() / n as f64,
            p50: percentile_sorted(&xs, 50.0),
            p90: percentile_sorted(&xs, 90.0),
            p99: percentile_sorted(&xs, 99.0),
            max: xs[n - 1],
        }
    }

    pub fn to_json(&self) -> Json {
        Json::object()
            .field("n", self.n as f64)
            .field("mean", self.mean)
            .field("p50", self.p50)
            .field("p90", self.p90)
            .field("p99", self.p99)
            .field("max", self.max)
    }
}

pub fn percentile_sorted(xs: &[f64], q: f64) -> f64 {
    assert!(!xs.is_empty());
    let pos = q / 100.0 * (xs.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    xs[lo] + (xs[hi] - xs[lo]) * frac
}

/// Latency targets. A request meets them when its time to first token and its
/// mean time per output token are both within bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slo {
    pub ttft: f64,
    pub tpot: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub policy: String,
    pub cost: String,
    pub workload: String,
    /// Simulated time from the start of the measured window to the last event.
    pub duration: f64,
    pub iterations: u64,
    pub measured_iterations: u64,
    pub finished: usize,
    pub rejected: usize,
    pub requests_per_s: f64,
    pub input_tokens_per_s: f64,
    pub output_tokens_per_s: f64,
    pub ttft: Summary,
    pub tpot: Summary,
    pub e2e: Summary,
    pub queueing: Summary,
    pub slo: Option<Slo>,
    /// Fraction of finished requests that met the SLO, and their rate.
    pub slo_attainment: f64,
    pub goodput_rps: f64,
    pub admissions: u64,
    pub preemptions: u64,
    /// Finished requests preempted at least once, and the most times any one was.
    pub preempted_requests: usize,
    pub max_preemptions: u32,
    pub recomputed_tokens: u64,
    pub lost_tokens: u64,
    pub cache_hit_rate: f64,
    pub cache_evicted_blocks: u64,
    /// Time averages over the measured window.
    pub mean_kv_utilization: f64,
    pub mean_running: f64,
    pub mean_waiting: f64,
    pub mean_batch_tokens: f64,
    /// Requests finished per iteration in the measured window.
    pub completions_per_iteration: f64,
    /// Integral of the number of requests in the system over time, and the sum
    /// of their times in the system. Little's law says these are equal when the
    /// system starts and ends empty.
    pub little_area: f64,
    pub little_sojourn_sum: f64,
}

impl Report {
    pub fn to_json(&self) -> Json {
        let mut j = Json::object()
            .field("policy", self.policy.as_str())
            .field("cost_model", self.cost.as_str())
            .field("workload", self.workload.as_str())
            .field("duration", self.duration)
            .field("iterations", self.iterations as f64)
            .field("measured_iterations", self.measured_iterations as f64)
            .field("finished", self.finished as f64)
            .field("rejected", self.rejected as f64)
            .field("requests_per_s", self.requests_per_s)
            .field("input_tokens_per_s", self.input_tokens_per_s)
            .field("output_tokens_per_s", self.output_tokens_per_s)
            .field("ttft", self.ttft.to_json())
            .field("tpot", self.tpot.to_json())
            .field("e2e", self.e2e.to_json())
            .field("queueing", self.queueing.to_json());
        if let Some(slo) = self.slo {
            j = j
                .field(
                    "slo",
                    Json::object()
                        .field("ttft", slo.ttft)
                        .field("tpot", slo.tpot),
                )
                .field("slo_attainment", self.slo_attainment)
                .field("goodput_rps", self.goodput_rps);
        }
        j.field("admissions", self.admissions as f64)
            .field("preemptions", self.preemptions as f64)
            .field("preempted_requests", self.preempted_requests as f64)
            .field("max_preemptions", self.max_preemptions as f64)
            .field("recomputed_tokens", self.recomputed_tokens as f64)
            .field("lost_tokens", self.lost_tokens as f64)
            .field("cache_hit_rate", self.cache_hit_rate)
            .field("cache_evicted_blocks", self.cache_evicted_blocks as f64)
            .field("mean_kv_utilization", self.mean_kv_utilization)
            .field("mean_running", self.mean_running)
            .field("mean_waiting", self.mean_waiting)
            .field("mean_batch_tokens", self.mean_batch_tokens)
            .field("completions_per_iteration", self.completions_per_iteration)
    }

    /// A short human-readable summary.
    pub fn render(&self, time_unit: &str, scale: f64) -> String {
        let mut s = String::new();
        let t = |x: f64| -> String {
            if x.is_nan() {
                "-".into()
            } else {
                format!("{:.1}", x * scale)
            }
        };
        s += &format!("policy      {}\n", self.policy);
        s += &format!("cost        {}\n", self.cost);
        s += &format!("workload    {}\n", self.workload);
        s += &format!(
            "finished    {} requests in {:.2} s ({} rejected), {} iterations\n",
            self.finished, self.duration, self.rejected, self.iterations
        );
        s += &format!(
            "throughput  {:.2} req/s, {:.0} input tok/s, {:.0} output tok/s\n",
            self.requests_per_s, self.input_tokens_per_s, self.output_tokens_per_s
        );
        s += &format!(
            "\n{:<12}{:>10}{:>10}{:>10}{:>10}{:>10}   ({time_unit})\n",
            "", "mean", "p50", "p90", "p99", "max"
        );
        for (name, m) in [
            ("TTFT", &self.ttft),
            ("TPOT", &self.tpot),
            ("end to end", &self.e2e),
            ("queueing", &self.queueing),
        ] {
            s += &format!(
                "{:<12}{:>10}{:>10}{:>10}{:>10}{:>10}\n",
                name,
                t(m.mean),
                t(m.p50),
                t(m.p90),
                t(m.p99),
                t(m.max)
            );
        }
        s += "\n";
        if let Some(slo) = self.slo {
            s += &format!(
                "SLO         TTFT <= {} {time_unit}, TPOT <= {} {time_unit}: {:.1}% met, goodput {:.2} req/s\n",
                slo.ttft * scale,
                slo.tpot * scale,
                100.0 * self.slo_attainment,
                self.goodput_rps
            );
        }
        s += &format!(
            "batch       {:.1} running, {:.1} waiting, {:.0} tokens per iteration, KV cache {:.1}% full\n",
            self.mean_running,
            self.mean_waiting,
            self.mean_batch_tokens,
            100.0 * self.mean_kv_utilization
        );
        if self.preemptions == 0 {
            s += "preemption  none";
        } else {
            s += &format!(
                "preemption  {} preemptions of {} requests (at most {} of one), {} tokens recomputed",
                self.preemptions, self.preempted_requests, self.max_preemptions, self.recomputed_tokens
            );
        }
        if self.lost_tokens > 0 {
            s += &format!(", {} output tokens thrown away", self.lost_tokens);
        }
        s += "\n";
        if self.cache_hit_rate.is_finite() {
            s += &format!(
                "prefix      {:.1}% of prompt blocks found in the cache, {} cached blocks evicted\n",
                100.0 * self.cache_hit_rate,
                self.cache_evicted_blocks
            );
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate_like_numpy() {
        let xs: Vec<f64> = (1..=10).map(|x| x as f64).collect();
        assert_eq!(percentile_sorted(&xs, 50.0), 5.5);
        assert!((percentile_sorted(&xs, 90.0) - 9.1).abs() < 1e-12);
        assert_eq!(percentile_sorted(&xs, 0.0), 1.0);
        assert_eq!(percentile_sorted(&xs, 100.0), 10.0);
        let s = Summary::of(vec![3.0, 1.0, 2.0]);
        assert_eq!((s.n, s.mean, s.p50, s.max), (3, 2.0, 2.0, 3.0));
    }
}
