//! servesim: a discrete-event simulator of an LLM inference server.
//!
//! The pieces, in the order a request meets them:
//!
//! - [`workload`]: when requests arrive and how long their prompts and outputs are;
//! - [`sched`]: who runs in each iteration, with admission and preemption;
//! - [`kv`]: the paged KV cache and the prefix cache;
//! - [`cost`]: how long an iteration takes;
//! - [`engine`]: the loop that ties them together;
//! - [`metrics`]: what comes out.

pub mod cost;
pub mod dist;
pub mod engine;
pub mod json;
pub mod kv;
pub mod metrics;
pub mod request;
pub mod rng;
pub mod sched;
pub mod workload;

pub use engine::{run, Options, Outcome};
