//! Requests and batches.

use crate::kv::BlockId;
use crate::workload::RequestSpec;

#[derive(Clone, Debug)]
pub struct Request {
    pub id: u32,
    pub arrival: f64,
    /// Prompt tokens, including any shared prefix.
    pub prompt: u32,
    /// Output tokens the request will produce before it stops.
    pub output: u32,
    pub group: Option<u32>,
    pub shared: u32,

    /// Tokens whose keys and values are computed and held in memory.
    pub computed: u32,
    /// Output tokens produced so far.
    pub generated: u32,
    pub blocks: Vec<BlockId>,
    /// Order of the latest admission, and the iteration it happened in.
    pub admitted_seq: u64,
    pub admitted_iter: u64,

    pub first_scheduled: Option<f64>,
    pub first_token: Option<f64>,
    pub finished: Option<f64>,
    pub finished_iter: u64,
    pub preemptions: u32,
    /// Tokens whose keys and values were computed again after a preemption.
    pub recomputed: u64,
    /// Prompt tokens found in the prefix cache instead of being computed.
    pub cached: u64,
    /// Tokens the request held when it was last preempted.
    pub dropped: u32,
    pub rejected: bool,
}

impl Request {
    pub fn new(id: u32, spec: &RequestSpec) -> Request {
        Request {
            id,
            arrival: spec.arrival,
            prompt: spec.prompt,
            output: spec.output,
            group: spec.group,
            shared: spec.shared,
            computed: 0,
            generated: 0,
            blocks: Vec::new(),
            admitted_seq: 0,
            admitted_iter: 0,
            first_scheduled: None,
            first_token: None,
            finished: None,
            finished_iter: 0,
            preemptions: 0,
            recomputed: 0,
            cached: 0,
            dropped: 0,
            rejected: false,
        }
    }

    /// Tokens the model has seen or produced: the prompt and the outputs so far.
    /// Each iteration processes some of the ones not yet computed; when all of
    /// them are computed, the model emits the next output token.
    pub fn known(&self) -> u32 {
        self.prompt + self.generated
    }

    pub fn pending(&self) -> u32 {
        self.known() - self.computed
    }

    pub fn is_finished(&self) -> bool {
        self.finished.is_some()
    }

    /// The largest number of tokens the request ever holds in the KV cache:
    /// the prompt plus every output token except the last, which is never fed back.
    pub fn peak_tokens(&self) -> u32 {
        self.prompt + self.output - 1
    }
}

/// One request's share of an iteration: `tokens` new tokens processed on top of
/// `context` tokens already in the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub req: usize,
    pub tokens: u32,
    pub context: u32,
    /// True when this is a decode step: the request feeds back its last output token.
    pub decode: bool,
}

impl Item {
    pub fn new(req: usize, tokens: u32, r: &Request) -> Item {
        debug_assert!(tokens >= 1 && tokens <= r.pending());
        let decode = r.generated >= 1 && tokens == 1 && r.computed + 1 == r.known();
        Item {
            req,
            tokens,
            context: r.computed,
            decode,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Batch {
    pub items: Vec<Item>,
}

impl Batch {
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn tokens(&self) -> u64 {
        self.items.iter().map(|i| i.tokens as u64).sum()
    }

    pub fn prefill_tokens(&self) -> u64 {
        self.items
            .iter()
            .filter(|i| !i.decode)
            .map(|i| i.tokens as u64)
            .sum()
    }

    pub fn decodes(&self) -> usize {
        self.items.iter().filter(|i| i.decode).count()
    }
}
