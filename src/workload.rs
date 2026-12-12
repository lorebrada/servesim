//! Workloads: when requests arrive and how long they are.

use crate::dist::LengthDist;
use crate::rng::Rng;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Arrivals {
    /// An infinite backlog: there is always a request waiting. Latencies are
    /// meaningless here; it measures the throughput a policy sustains.
    Saturated,
    /// A Poisson process with the given rate in requests per second.
    Poisson { rate: f64 },
    /// A renewal process with gamma interarrival times: the given rate, and the
    /// given coefficient of variation of the gaps (1 is Poisson, above 1 is bursty).
    Gamma { rate: f64, cv: f64 },
    /// Every request arrives at time zero.
    AllAtOnce,
}

impl fmt::Display for Arrivals {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Arrivals::Saturated => write!(f, "saturated"),
            Arrivals::Poisson { rate } => write!(f, "poisson:{rate}"),
            Arrivals::Gamma { rate, cv } => write!(f, "gamma:{rate}:{cv}"),
            Arrivals::AllAtOnce => write!(f, "all-at-once"),
        }
    }
}

impl Arrivals {
    pub fn parse(spec: &str) -> Result<Arrivals, String> {
        let parts: Vec<&str> = spec.split(':').collect();
        let num = |s: &str| -> Result<f64, String> {
            let x = s
                .parse::<f64>()
                .map_err(|_| format!("bad number {s:?} in {spec:?}"))?;
            if x > 0.0 && x.is_finite() {
                Ok(x)
            } else {
                Err(format!("{s} must be positive in {spec:?}"))
            }
        };
        match parts.as_slice() {
            ["saturated"] => Ok(Arrivals::Saturated),
            ["all-at-once"] | ["batch"] => Ok(Arrivals::AllAtOnce),
            ["poisson", r] => Ok(Arrivals::Poisson { rate: num(r)? }),
            ["gamma", r, cv] => Ok(Arrivals::Gamma {
                rate: num(r)?,
                cv: num(cv)?,
            }),
            _ => Err(format!("cannot parse arrivals {spec:?}")),
        }
    }
}

/// A system prompt shared by requests: each request picks one of `groups`
/// prefixes uniformly at random, and its prompt starts with that prefix's `len`
/// tokens. The prompt length drawn from the workload is the part after it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedPrefix {
    pub groups: u32,
    pub len: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Workload {
    pub arrivals: Arrivals,
    pub prompt: LengthDist,
    pub output: LengthDist,
    pub shared_prefix: Option<SharedPrefix>,
    /// Number of requests for finite workloads. Ignored when saturated.
    pub requests: usize,
}

/// One request as the workload produces it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequestSpec {
    pub arrival: f64,
    /// Prompt tokens, including the shared prefix.
    pub prompt: u32,
    pub output: u32,
    /// Which shared prefix the prompt starts with, and how long it is.
    pub group: Option<u32>,
    pub shared: u32,
}

/// Draws requests one at a time, in arrival order.
pub struct Generator {
    workload: Workload,
    rng: Rng,
    clock: f64,
    produced: usize,
}

impl Generator {
    pub fn new(workload: Workload, seed: u64) -> Generator {
        Generator {
            workload,
            rng: Rng::new(seed),
            clock: 0.0,
            produced: 0,
        }
    }

    pub fn is_saturated(&self) -> bool {
        self.workload.arrivals == Arrivals::Saturated
    }

    /// The next request, or None when a finite workload is exhausted. For a
    /// saturated workload the arrival time is `now`, the moment it is needed.
    pub fn next(&mut self, now: f64) -> Option<RequestSpec> {
        let arrival = match self.workload.arrivals {
            Arrivals::Saturated => now,
            _ if self.produced >= self.workload.requests => return None,
            Arrivals::AllAtOnce => 0.0,
            Arrivals::Poisson { rate } => {
                self.clock += self.rng.exponential(rate);
                self.clock
            }
            Arrivals::Gamma { rate, cv } => {
                let shape = 1.0 / (cv * cv);
                self.clock += self.rng.gamma(shape, 1.0 / (rate * shape));
                self.clock
            }
        };
        self.produced += 1;
        let (group, shared) = match self.workload.shared_prefix {
            Some(sp) if sp.groups > 0 && sp.len > 0 => {
                (Some(self.rng.below(sp.groups as u64) as u32), sp.len)
            }
            _ => (None, 0),
        };
        let prompt = shared + self.workload.prompt.sample(&mut self.rng);
        let output = self.workload.output.sample(&mut self.rng);
        Some(RequestSpec {
            arrival,
            prompt,
            output,
            group,
            shared,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wl(arrivals: Arrivals) -> Workload {
        Workload {
            arrivals,
            prompt: LengthDist::Fixed(10),
            output: LengthDist::Fixed(5),
            shared_prefix: None,
            requests: 50_000,
        }
    }

    #[test]
    fn poisson_rate_is_right() {
        let mut g = Generator::new(wl(Arrivals::Poisson { rate: 8.0 }), 1);
        let mut last = 0.0;
        let mut n = 0;
        while let Some(r) = g.next(0.0) {
            assert!(r.arrival >= last);
            last = r.arrival;
            n += 1;
        }
        assert_eq!(n, 50_000);
        let rate = n as f64 / last;
        assert!((rate - 8.0).abs() < 0.15, "{rate}");
    }

    #[test]
    fn bursty_gaps_have_the_requested_spread() {
        let mut g = Generator::new(wl(Arrivals::Gamma { rate: 2.0, cv: 3.0 }), 5);
        let mut gaps = Vec::new();
        let mut last = 0.0;
        while let Some(r) = g.next(0.0) {
            gaps.push(r.arrival - last);
            last = r.arrival;
        }
        let n = gaps.len() as f64;
        let m = gaps.iter().sum::<f64>() / n;
        let sd = (gaps.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n).sqrt();
        assert!((m - 0.5).abs() < 0.03, "mean gap {m}");
        assert!((sd / m - 3.0).abs() < 0.25, "cv {}", sd / m);
    }

    #[test]
    fn shared_prefix_is_added_to_the_prompt() {
        let mut w = wl(Arrivals::AllAtOnce);
        w.shared_prefix = Some(SharedPrefix { groups: 3, len: 64 });
        let mut g = Generator::new(w, 2);
        let mut seen = [false; 3];
        while let Some(r) = g.next(0.0) {
            assert_eq!(r.prompt, 74);
            assert_eq!(r.shared, 64);
            seen[r.group.unwrap() as usize] = true;
        }
        assert_eq!(seen, [true; 3]);
    }

    #[test]
    fn parse_arrivals() {
        assert_eq!(
            Arrivals::parse("poisson:2.5").unwrap(),
            Arrivals::Poisson { rate: 2.5 }
        );
        assert_eq!(Arrivals::parse("saturated").unwrap(), Arrivals::Saturated);
        assert!(Arrivals::parse("poisson:-1").is_err());
        assert!(Arrivals::parse("uniform:3").is_err());
    }
}
