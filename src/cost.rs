//! How long an iteration takes.
//!
//! The roofline model charges an iteration the larger of its compute time and
//! its memory time at datasheet peaks, plus a fixed overhead. Its times are
//! lower bounds for real hardware; scale them with the efficiency factors.

use crate::request::Batch;

pub trait CostModel {
    fn step_time(&self, batch: &Batch) -> f64;
    fn describe(&self) -> String;
}

/// Every iteration takes one unit of time. Time then counts iterations, which
/// is the clock of the fluid models in the scheduling literature.
pub struct Unit;

impl CostModel for Unit {
    fn step_time(&self, _: &Batch) -> f64 {
        1.0
    }
    fn describe(&self) -> String {
        "one time unit per iteration".into()
    }
}

/// t = base + per_token * (tokens processed) + per_seq * (requests in the batch).
#[derive(Clone, Debug)]
pub struct Affine {
    pub base: f64,
    pub per_token: f64,
    pub per_seq: f64,
}

impl CostModel for Affine {
    fn step_time(&self, batch: &Batch) -> f64 {
        self.base + self.per_token * batch.tokens() as f64 + self.per_seq * batch.len() as f64
    }
    fn describe(&self) -> String {
        format!(
            "affine: {} s + {} s/token + {} s/request",
            self.base, self.per_token, self.per_seq
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Gpu {
    pub key: &'static str,
    pub name: &'static str,
    /// Dense BF16 tensor throughput, FLOP/s, from the datasheet.
    pub flops: f64,
    /// Memory bandwidth, bytes/s.
    pub bandwidth: f64,
    /// Memory capacity, bytes.
    pub memory: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub key: &'static str,
    pub name: &'static str,
    pub layers: u32,
    pub d_model: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub d_ff: u32,
    pub vocab: u32,
    /// Total parameters of the published checkpoint.
    pub params: f64,
}

impl Model {
    /// Weights that take part in a matrix multiply for every token: the
    /// transformer blocks and the output projection, not the embedding lookup.
    pub fn matmul_params(&self) -> f64 {
        let (d, l) = (self.d_model as f64, self.layers as f64);
        let attn = d * (self.heads * self.head_dim) as f64 * 2.0
            + 2.0 * d * (self.kv_heads * self.head_dim) as f64;
        let mlp = 3.0 * d * self.d_ff as f64;
        l * (attn + mlp) + self.vocab as f64 * d
    }

    /// Keys and values of one token in all layers, in BF16.
    pub fn kv_bytes_per_token(&self) -> f64 {
        2.0 * (self.layers * self.kv_heads * self.head_dim) as f64 * 2.0
    }

    pub fn weight_bytes(&self) -> f64 {
        self.params * 2.0
    }
}

/// The same datasheet numbers as infermath (github.com/lorebrada/infermath).
pub const GPUS: &[Gpu] = &[
    Gpu {
        key: "a100-sxm-80gb",
        name: "NVIDIA A100 SXM 80GB",
        flops: 312e12,
        bandwidth: 2.039e12,
        memory: 80e9,
    },
    Gpu {
        key: "h100-sxm",
        name: "NVIDIA H100 SXM",
        flops: 989.5e12,
        bandwidth: 3.35e12,
        memory: 80e9,
    },
    Gpu {
        key: "h200-sxm",
        name: "NVIDIA H200 SXM",
        flops: 989.5e12,
        bandwidth: 4.8e12,
        memory: 141e9,
    },
    Gpu {
        key: "mi300x",
        name: "AMD Instinct MI300X",
        flops: 1307.4e12,
        bandwidth: 5.3e12,
        memory: 192e9,
    },
];

/// Shapes from each model's config.json on Hugging Face.
pub const MODELS: &[Model] = &[
    Model {
        key: "llama-3.1-8b",
        name: "Llama 3.1 8B",
        layers: 32,
        d_model: 4096,
        heads: 32,
        kv_heads: 8,
        head_dim: 128,
        d_ff: 14336,
        vocab: 128256,
        params: 8_030_261_248.0,
    },
    Model {
        key: "llama-3.1-70b",
        name: "Llama 3.1 70B",
        layers: 80,
        d_model: 8192,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        d_ff: 28672,
        vocab: 128256,
        params: 70_553_706_496.0,
    },
    Model {
        key: "mistral-7b",
        name: "Mistral 7B v0.1",
        layers: 32,
        d_model: 4096,
        heads: 32,
        kv_heads: 8,
        head_dim: 128,
        d_ff: 14336,
        vocab: 32000,
        params: 7_241_732_096.0,
    },
];

pub fn gpu(key: &str) -> Result<&'static Gpu, String> {
    GPUS.iter().find(|g| g.key == key).ok_or_else(|| {
        format!(
            "unknown GPU {key:?}; known: {}",
            GPUS.iter().map(|g| g.key).collect::<Vec<_>>().join(", ")
        )
    })
}

pub fn model(key: &str) -> Result<&'static Model, String> {
    MODELS.iter().find(|m| m.key == key).ok_or_else(|| {
        format!(
            "unknown model {key:?}; known: {}",
            MODELS.iter().map(|m| m.key).collect::<Vec<_>>().join(", ")
        )
    })
}

/// Roofline time of an iteration on `tp` GPUs with tensor parallelism, ignoring
/// the cost of the collectives.
#[derive(Clone, Debug)]
pub struct Roofline {
    pub gpu: Gpu,
    pub model: Model,
    pub tp: u32,
    /// Fractions of peak compute and peak bandwidth actually reached.
    pub compute_efficiency: f64,
    pub memory_efficiency: f64,
    /// Fixed time per iteration: kernel launches, scheduling, sampling.
    pub overhead: f64,
}

impl Roofline {
    pub fn new(gpu: &Gpu, model: &Model, tp: u32) -> Roofline {
        Roofline {
            gpu: gpu.clone(),
            model: model.clone(),
            tp,
            compute_efficiency: 1.0,
            memory_efficiency: 1.0,
            overhead: 0.0,
        }
    }

    /// FLOPs and bytes moved by one iteration.
    pub fn work(&self, batch: &Batch) -> (f64, f64) {
        let m = &self.model;
        let per_pair = 4.0 * (m.layers * m.heads * m.head_dim) as f64;
        let kv = m.kv_bytes_per_token();
        let mut flops = 2.0 * m.matmul_params() * batch.tokens() as f64;
        let mut bytes = m.weight_bytes();
        for it in &batch.items {
            let (n, c) = (it.tokens as f64, it.context as f64);
            // Causal attention: new token t attends to c + t positions.
            flops += per_pair * (n * c + n * (n + 1.0) / 2.0);
            // Read the cached keys and values once, write the new ones.
            bytes += kv * (c + n);
        }
        (flops, bytes)
    }

    /// Tokens of KV cache that fit next to the weights in a fraction of memory.
    pub fn kv_capacity_tokens(&self, memory_fraction: f64) -> u64 {
        let total = self.gpu.memory * self.tp as f64 * memory_fraction;
        let free = total - self.model.weight_bytes();
        if free <= 0.0 {
            return 0;
        }
        (free / self.model.kv_bytes_per_token()).floor() as u64
    }
}

impl CostModel for Roofline {
    fn step_time(&self, batch: &Batch) -> f64 {
        let (flops, bytes) = self.work(batch);
        let tp = self.tp as f64;
        let compute = flops / (self.gpu.flops * tp * self.compute_efficiency);
        let memory = bytes / (self.gpu.bandwidth * tp * self.memory_efficiency);
        compute.max(memory) + self.overhead
    }

    fn describe(&self) -> String {
        format!(
            "roofline: {} on {} x {} (compute {:.0}%, bandwidth {:.0}%, +{} ms per iteration)",
            self.model.name,
            self.tp,
            self.gpu.name,
            100.0 * self.compute_efficiency,
            100.0 * self.memory_efficiency,
            self.overhead * 1e3
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Item;

    #[test]
    fn kv_bytes_match_the_published_shapes() {
        assert_eq!(
            model("llama-3.1-8b").unwrap().kv_bytes_per_token(),
            131_072.0
        );
        assert_eq!(
            model("llama-3.1-70b").unwrap().kv_bytes_per_token(),
            327_680.0
        );
    }

    #[test]
    fn decode_of_one_token_is_memory_bound_and_reads_the_weights() {
        let r = Roofline::new(gpu("h100-sxm").unwrap(), model("llama-3.1-8b").unwrap(), 1);
        let batch = Batch {
            items: vec![Item {
                req: 0,
                tokens: 1,
                context: 0,
                decode: true,
            }],
        };
        let t = r.step_time(&batch);
        let weights = 8_030_261_248.0 * 2.0 / 3.35e12;
        assert!(t >= weights && t < weights * 1.01, "{t} vs {weights}");
    }

    #[test]
    fn a_long_prefill_is_compute_bound() {
        let r = Roofline::new(gpu("h100-sxm").unwrap(), model("llama-3.1-8b").unwrap(), 1);
        let batch = Batch {
            items: vec![Item {
                req: 0,
                tokens: 8192,
                context: 0,
                decode: false,
            }],
        };
        let (flops, bytes) = r.work(&batch);
        assert!(flops / 989.5e12 > bytes / 3.35e12);
    }

    #[test]
    fn matmul_params_are_close_to_the_checkpoint() {
        for m in MODELS {
            let embed = m.vocab as f64 * m.d_model as f64;
            let rel = (m.matmul_params() + embed - m.params).abs() / m.params;
            assert!(rel < 0.001, "{}: {rel}", m.key);
        }
    }
}
