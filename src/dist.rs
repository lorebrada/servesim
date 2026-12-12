//! Distributions of prompt and output lengths.
//!
//! Lengths are positive integers. Continuous laws (lognormal, gamma) are rounded
//! to the nearest integer and clamped to at least 1, which is how a trace of
//! token counts looks; their reported moments are those of the rounded law,
//! estimated once by sampling.

use crate::rng::Rng;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum LengthDist {
    /// Always the same length.
    Fixed(u32),
    /// Uniform on `lo..=hi`.
    Uniform { lo: u32, hi: u32 },
    /// Geometric on 1, 2, 3, ... with the given mean: P(L > s) = (1 - 1/mean)^s.
    Geometric { mean: f64 },
    /// exp(N(ln median, sigma^2)), rounded.
    LogNormal { median: f64, sigma: f64 },
    /// Gamma with the given mean and coefficient of variation, rounded.
    Gamma { mean: f64, cv: f64 },
    /// Draws uniformly from a list of observed lengths.
    Empirical(Vec<u32>),
}

impl LengthDist {
    pub fn sample(&self, rng: &mut Rng) -> u32 {
        match self {
            LengthDist::Fixed(n) => *n,
            LengthDist::Uniform { lo, hi } => lo + rng.below((hi - lo + 1) as u64) as u32,
            LengthDist::Geometric { mean } => {
                if *mean <= 1.0 {
                    return 1;
                }
                let q = 1.0 - 1.0 / mean;
                // Number of failures before the first success, plus one.
                let k = (rng.f64_nonzero().ln() / q.ln()).floor();
                (1.0 + k).min(u32::MAX as f64) as u32
            }
            LengthDist::LogNormal { median, sigma } => {
                let x = median * (sigma * rng.normal()).exp();
                round_len(x)
            }
            LengthDist::Gamma { mean, cv } => {
                if *cv <= 0.0 {
                    return round_len(*mean);
                }
                let shape = 1.0 / (cv * cv);
                round_len(rng.gamma(shape, mean / shape))
            }
            LengthDist::Empirical(v) => v[rng.below(v.len() as u64) as usize],
        }
    }

    /// E[L] and E[L^2]: exact where a closed form exists, otherwise estimated
    /// from 400,000 draws of a fixed stream.
    pub fn moments(&self) -> (f64, f64) {
        match self {
            LengthDist::Fixed(n) => (*n as f64, (*n as f64).powi(2)),
            LengthDist::Uniform { lo, hi } => {
                let (a, b) = (*lo as f64, *hi as f64);
                let n = b - a + 1.0;
                let m1 = (a + b) / 2.0;
                // Var of a discrete uniform on n points is (n^2 - 1)/12.
                (m1, m1 * m1 + (n * n - 1.0) / 12.0)
            }
            LengthDist::Geometric { mean } => {
                if *mean <= 1.0 {
                    return (1.0, 1.0);
                }
                let p = 1.0 / mean;
                (*mean, (2.0 - p) / (p * p))
            }
            LengthDist::Empirical(v) => {
                let n = v.len() as f64;
                let m1 = v.iter().map(|&x| x as f64).sum::<f64>() / n;
                let m2 = v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / n;
                (m1, m2)
            }
            _ => {
                let mut rng = Rng::new(0x5eed);
                let n = 400_000;
                let (mut s1, mut s2) = (0.0, 0.0);
                for _ in 0..n {
                    let x = self.sample(&mut rng) as f64;
                    s1 += x;
                    s2 += x * x;
                }
                (s1 / n as f64, s2 / n as f64)
            }
        }
    }

    pub fn mean(&self) -> f64 {
        self.moments().0
    }

    /// The largest value the law can produce, if it is bounded.
    pub fn max(&self) -> Option<u32> {
        match self {
            LengthDist::Fixed(n) => Some(*n),
            LengthDist::Uniform { hi, .. } => Some(*hi),
            LengthDist::Empirical(v) => v.iter().copied().max(),
            _ => None,
        }
    }

    /// Parses `fixed:N`, `uniform:LO:HI`, `geometric:MEAN`, `lognormal:MEDIAN:SIGMA`,
    /// `gamma:MEAN:CV`, a bare integer (fixed), or `file:PATH` with one length per line.
    pub fn parse(spec: &str) -> Result<LengthDist, String> {
        let parts: Vec<&str> = spec.split(':').collect();
        let num = |s: &str| -> Result<f64, String> {
            s.trim()
                .parse::<f64>()
                .map_err(|_| format!("bad number {s:?} in {spec:?}"))
        };
        let int = |s: &str| -> Result<u32, String> {
            s.trim()
                .parse::<u32>()
                .map_err(|_| format!("bad integer {s:?} in {spec:?}"))
        };
        let d = match parts.as_slice() {
            [n] => LengthDist::Fixed(int(n)?),
            ["fixed", n] => LengthDist::Fixed(int(n)?),
            ["uniform", lo, hi] => LengthDist::Uniform {
                lo: int(lo)?,
                hi: int(hi)?,
            },
            ["geometric", m] => LengthDist::Geometric { mean: num(m)? },
            ["lognormal", m, s] => LengthDist::LogNormal {
                median: num(m)?,
                sigma: num(s)?,
            },
            ["gamma", m, cv] => LengthDist::Gamma {
                mean: num(m)?,
                cv: num(cv)?,
            },
            ["file", path] => {
                let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                let mut v = Vec::new();
                for (i, line) in text.lines().enumerate() {
                    let line = line.trim();
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    v.push(
                        line.parse::<u32>()
                            .map_err(|_| format!("{path}:{}: not a length", i + 1))?,
                    );
                }
                if v.is_empty() {
                    return Err(format!("{path}: no lengths"));
                }
                LengthDist::Empirical(v)
            }
            _ => return Err(format!("cannot parse length distribution {spec:?}")),
        };
        d.validate()?;
        Ok(d)
    }

    pub fn validate(&self) -> Result<(), String> {
        let ok = match self {
            LengthDist::Fixed(n) => *n >= 1,
            LengthDist::Uniform { lo, hi } => *lo >= 1 && lo <= hi,
            LengthDist::Geometric { mean } => *mean >= 1.0 && mean.is_finite(),
            LengthDist::LogNormal { median, sigma } => *median > 0.0 && *sigma >= 0.0,
            LengthDist::Gamma { mean, cv } => *mean > 0.0 && *cv >= 0.0,
            LengthDist::Empirical(v) => !v.is_empty() && v.iter().all(|&x| x >= 1),
        };
        if ok {
            Ok(())
        } else {
            Err(format!("invalid length distribution {self}"))
        }
    }
}

fn round_len(x: f64) -> u32 {
    if x.is_nan() || x < 1.5 {
        1
    } else if x >= u32::MAX as f64 {
        u32::MAX
    } else {
        x.round() as u32
    }
}

impl fmt::Display for LengthDist {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LengthDist::Fixed(n) => write!(f, "fixed:{n}"),
            LengthDist::Uniform { lo, hi } => write!(f, "uniform:{lo}:{hi}"),
            LengthDist::Geometric { mean } => write!(f, "geometric:{mean}"),
            LengthDist::LogNormal { median, sigma } => write!(f, "lognormal:{median}:{sigma}"),
            LengthDist::Gamma { mean, cv } => write!(f, "gamma:{mean}:{cv}"),
            LengthDist::Empirical(v) => write!(f, "empirical({} lengths)", v.len()),
        }
    }
}

/// E[g] for g = L (P + 1) + L (L - 1) / 2, the memory-iterations a request uses
/// in the model of Ao, Dong, Luo and Simchi-Levi when P and L are independent.
pub fn mean_lifetime_memory(prompt: &LengthDist, output: &LengthDist) -> f64 {
    let (p1, _) = prompt.moments();
    let (l1, l2) = output.moments();
    l1 * (p1 + 1.0) + (l2 - l1) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_print_round_trip() {
        for s in [
            "fixed:7",
            "uniform:3:9",
            "geometric:200",
            "lognormal:1000:0.8",
            "gamma:300:0.5",
        ] {
            let d = LengthDist::parse(s).unwrap();
            assert_eq!(LengthDist::parse(&d.to_string()).unwrap(), d);
        }
        assert_eq!(LengthDist::parse("42").unwrap(), LengthDist::Fixed(42));
        assert!(LengthDist::parse("uniform:9:3").is_err());
        assert!(LengthDist::parse("fixed:0").is_err());
        assert!(LengthDist::parse("zipf:2").is_err());
    }

    #[test]
    fn sample_moments_match_closed_forms() {
        let mut rng = Rng::new(11);
        for d in [
            LengthDist::Uniform { lo: 5, hi: 17 },
            LengthDist::Geometric { mean: 40.0 },
            LengthDist::Fixed(9),
        ] {
            let (m1, m2) = d.moments();
            let n = 300_000;
            let (mut s1, mut s2) = (0.0, 0.0);
            for _ in 0..n {
                let x = d.sample(&mut rng) as f64;
                s1 += x;
                s2 += x * x;
            }
            let (e1, e2) = (s1 / n as f64, s2 / n as f64);
            assert!((e1 - m1).abs() / m1 < 0.01, "{d}: mean {e1} vs {m1}");
            assert!(
                (e2 - m2).abs() / m2 < 0.03,
                "{d}: second moment {e2} vs {m2}"
            );
        }
    }

    #[test]
    fn geometric_lifetime_memory_closed_form() {
        // With P fixed and L geometric with mean m, E[g] = m (P + m).
        let p = LengthDist::Fixed(100);
        let l = LengthDist::Geometric { mean: 50.0 };
        let eg = mean_lifetime_memory(&p, &l);
        assert!((eg - 50.0 * 150.0).abs() < 1e-9, "{eg}");
    }
}
