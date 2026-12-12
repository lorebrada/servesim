# servesim

[![CI](https://github.com/lorebrada/servesim/actions/workflows/ci.yml/badge.svg)](https://github.com/lorebrada/servesim/actions/workflows/ci.yml)

A discrete-event simulator of an LLM inference server, written in Rust with no dependencies. It models what a serving engine decides every iteration: which requests run, how many tokens each one processes, where their keys and values go in a paged KV cache, which prompt blocks can be reused from a prefix cache, and whom to preempt when memory runs out. A cost model turns each iteration into time, and out come TTFT, time per output token, throughput, goodput and the cost of preemption.

I wrote it to have a place where the scheduling questions from the [papers](https://github.com/lorebrada/research) I've worked on can be run instead of only proved. The simulator is checked against things that are known exactly: a published eviction cycle, the M/D/1 queue and Little's law.

## Example

```
$ cargo run --release -- run --rate 10 --compute-efficiency 0.6 --memory-efficiency 0.8 \
      --overhead 0.002 --slo-ttft 0.5 --slo-tpot 0.05
policy      chunked
cost        roofline: Llama 3.1 8B on 1 x NVIDIA H100 SXM (compute 60%, bandwidth 80%, +2 ms per iteration)
workload    poisson:10 arrivals, prompt lognormal:800:0.8, output geometric:250
finished    2000 requests in 213.75 s (0 rejected), 16950 iterations
throughput  9.36 req/s, 10500 input tok/s, 2320 output tok/s

                  mean       p50       p90       p99       max   (ms)
TTFT              54.2      38.4     111.3     243.7     498.6
TPOT              13.3      12.9      15.4      22.3      78.4
end to end      3294.1    2255.9    7490.4   14080.3   34865.7
queueing          13.8       6.4      35.9     120.1     200.8

SLO         TTFT <= 500 ms, TPOT <= 50 ms: 99.8% met, goodput 9.34 req/s
batch       30.7 running, 0.0 waiting, 162 tokens per iteration, KV cache 9.7% full
preemption  none
KV cache    426,784 tokens
```

`servesim sweep --rates 5,10,20` prints one CSV row per arrival rate, `servesim cycle` runs the saturated model of Ao et al. described below, and `servesim --help` lists every option. Runs are deterministic: the same seed gives the same numbers on every machine.

## What is modeled

**Requests.** A request has a prompt of P tokens and stops after L output tokens. Each iteration processes some of its tokens that are not yet in the KV cache; when all of them are, the model emits the next output token. A prefill is one big step or several chunks, a decode step processes one token, and a request preempted with its cache dropped recomputes its prompt and its output so far when it comes back. Lengths and arrival times are drawn from fixed, uniform, geometric, lognormal or gamma laws, or read from a file. Prompts can start with one of several shared system prompts.

**The KV cache** ([`src/kv.rs`](src/kv.rs)) is a pool of blocks of 16 tokens, as in PagedAttention. With prefix caching, a block that is full gets a key that names its contents, and a later request whose prompt starts the same way takes a reference to it instead of computing it again. Blocks nobody uses stay in an LRU list until the memory is needed, and a request's blocks are released from the last to the first, so the shared beginning of a prompt is the last to go. This is how vLLM's automatic prefix caching works, except that the key here says which tokens a block holds instead of hashing them.

**Schedulers** ([`src/sched.rs`](src/sched.rs)):

| policy | what it does | after |
|---|---|---|
| `chunked` | Continuous batching under a per-iteration token budget. Running requests go first, one token per decode; prompts are cut into chunks to fill the budget. When a running request needs a block and none is free, the most recently admitted request is preempted and its cache dropped. | Sarathi-Serve; the vLLM V1 scheduler |
| `prefill-first` | An iteration is either all prefills or all decodes, and waiting prompts go first; 1% of the blocks are kept free when admitting. | vLLM V0 |
| `static` | A new batch starts only when the previous one has completely finished, with memory reserved for the whole output up front. | the baseline in Orca |
| `greedy-lpf` | Admit while the cache has room; on overflow evict the least-progressed request, which starts over. `greedy-lpf-resume` keeps its output instead. | Ao, Dong, Luo and Simchi-Levi |

**Cost** ([`src/cost.rs`](src/cost.rs)). The roofline model charges an iteration the larger of its compute time and its memory time: two FLOPs per weight per token plus causal attention, against the bytes of the weights plus the cached keys and values the batch reads. Peaks come from datasheets (the same numbers as [infermath](https://github.com/lorebrada/infermath)), and efficiency factors and a fixed overhead per iteration scale them down. There is also an affine model, `base + per_token × tokens + per_request × requests`, and a unit model in which time counts iterations, which is the clock of the fluid models in the scheduling papers.

## What it shows

Everything below comes from [`examples/tables.rs`](examples/tables.rs) (`cargo run --release --example tables`, a few seconds). The server is Llama 3.1 8B on one H100 SXM at 60% of peak compute and 80% of peak bandwidth with 2 ms of overhead per iteration. That is a made-up but plausible server, so the comparisons matter more than the milliseconds.

**Chunk size trades time to first token for time per token.** Long prompts (lognormal, median 2,000 tokens) arrive at 6 per second. Times are in milliseconds, and the SLO is 2 s to the first token and 50 ms per token.

| policy | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | SLO met |
|---|---:|---:|---:|---:|---:|
| static batching | 30 s | 51 s | 21.0 | 27.3 | 0.2% |
| prefill-first | 104 | 822 | 21.9 | 125.3 | 95.1% |
| chunked, 8192-token budget | 106 | 870 | 18.8 | 91.3 | 96.8% |
| chunked, 512-token budget | 137 | 1024 | 12.6 | 17.0 | 100.0% |

Under prefill-first, every new prompt stalls every running decode for a whole prefill, and that is the 125 ms tail. A small token budget bounds how much prefill work can sit in any one iteration, so decodes stay fast at the cost of a slower first token. This is the trade-off Sarathi-Serve is built on.

**The knee.** Chunked prefill with an 8192-token budget and up to 256 requests per iteration, prompts with median 800 tokens, outputs with mean 250:

| offered req/s | served req/s | TTFT p50 | TTFT p99 | TPOT p99 | running | KV cache used |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 5.03 | 31 | 204 | 15.3 | 13 | 4% |
| 10 | 9.97 | 38 | 327 | 26.6 | 34 | 11% |
| 15 | 14.65 | 50 | 479 | 45.2 | 73 | 23% |
| 20 | 18.99 | 78 | 711 | 87.0 | 160 | 50% |
| 22 | 20.54 | 147 | 2304 | 86.3 | 214 | 67% |
| 24 | 21.20 | 3351 | 11 s | 80.9 | 232 | 73% |
| 26 | 21.25 | 8945 | 23 s | 77.6 | 234 | 73% |

Throughput stops at about 21 requests per second, and the cache is never more than three quarters full. Memory is not what runs out here. With more requests in the batch each decode step reads more KV cache, so the steps get longer, and the 256-request limit binds first.

**Prefix caching.** Four system prompts of 2,000 tokens, each request adding a lognormal suffix with median 300, at 10 requests per second:

| prefix caching | TTFT p50 | TTFT p99 | TPOT p50 | tokens per iteration | blocks found in cache |
|---|---:|---:|---:|---:|---:|
| off | 140 | 492 | 29.8 | 704 | - |
| on | 20 | 76 | 11.7 | 69 | 83.0% |

**Memory pressure.** The same chat-like workload with outputs of mean 400, but a KV cache cut to 40,000 tokens and 8 requests per second offered, more than the cache can sustain:

| policy | served req/s | preemptions | most preemptions of one request | tokens recomputed |
|---|---:|---:|---:|---:|
| prefill-first, 1% watermark | 5.27 | 400 | 3 | 0.43 M |
| chunked | 4.09 | 4400 | 98 | 8.54 M |
| chunked, 3% watermark | 4.78 | 1290 | 96 | 3.70 M |
| chunked, prefix caching | 5.51 | 1514 | 6 | 0.41 M |

This one surprised me. A preempted request goes back to the head of the queue. When it is readmitted it becomes the most recently admitted request, which is exactly the one the next preemption picks. If memory is still tight it loses its partial recompute again, and in this run one request lost it 98 times. Keeping blocks free at admission helps, but only partly. What really fixes it is prefix caching: the dropped blocks stay findable, so a readmitted request gets most of its cache back in one iteration. vLLM V1 has prefix caching on by default. Whether a real engine thrashes like this depends on details this model leaves out, so read it as a question to measure, not a finding.

**The eviction cycle of greedy admission.** Ao, Dong, Luo and Simchi-Levi showed that a server that admits requests while its cache has room, and evicts the least-progressed request on overflow, falls into a cycle when all requests have the same lengths. Its throughput is (2P + L + 1) / (2(P + L)) of the eviction-free rate M / E[g]. With a saturated queue and 200,000 tokens of memory:

| prompt | output | predicted | simulated | evictions per iteration |
|---:|---:|---:|---:|---:|
| 100 | 400 | 0.60100 | 0.60100 | 4.960 |
| 400 | 100 | 0.90100 | 0.90100 | 1.070 |
| 1000 | 1000 | 0.75025 | 0.75025 | 0.184 |
| 50 | 2000 | 0.51244 | 0.50949 | 4.724 |

On the last row the cycle has not settled after 250,000 iterations; with a million the ratio reaches 0.51077. The C simulator that accompanies [our paper on random output lengths](https://github.com/lorebrada/research) gives the same 0.50949 at this length, and the same counts on every row, so this is how the system behaves, not a bug.

## How it is tested

- **Against another implementation** ([`tests/cycle.rs`](tests/cycle.rs)). In the saturated model, servesim and the C simulator `kvsim.c` from the research repository agree on completions and evictions per iteration. With restart semantics they agree exactly. With resume semantics they agree to within one event in 200,000 iterations, because their measured windows start one iteration apart. The fixed-length runs match the predicted cycle to nine digits. With geometric output lengths, whose equilibrium is stable, the throughput is within 2% of the fluid rate.
- **Against queueing theory** ([`tests/queueing.rs`](tests/queueing.rs)). With one request at a time and fixed lengths the server is an M/D/1 queue, and the mean wait over 200,000 requests is within 3% of the Pollaczek–Khinchine formula at loads 0.5 and 0.8. Little's law is checked on the sample path: the integral of the number of requests present, counted from the scheduler's queues, equals the sum of their times in the system, counted from timestamps, to nine digits. A request lost or counted twice would break it.
- **Invariants on random configurations** ([`tests/invariants.rs`](tests/invariants.rs)). 180 random combinations of policy, block size, memory size, token budget, watermark, prefix sharing and bursty arrivals run with every invariant checked after every iteration. Every block is exactly one of used, free or cached, reference counts match the block tables, waiting requests hold no memory, and every request ends with exactly its output length. The test also asserts that these runs actually preempt and hit the cache, so the hard paths are exercised.
- **The prefix cache exactly** ([`tests/prefix.rs`](tests/prefix.rs)). A warm 1,000-token prefix is never computed twice (62 full blocks, 992 tokens, for every request after the first), prefixes of different groups never mix, and a small cache evicts.
- Unit tests for the random number generators and distributions, the block manager, the cost model, the percentiles and the command line. CI runs `cargo fmt --check`, `cargo clippy -D warnings` and all of the above.

## Where this could be wrong

- The roofline model gives lower bounds on time. Real kernels get a fraction of peak, and that fraction depends on the batch. The efficiency factors are one number for all batches. Tensor parallelism divides the work but charges nothing for the all-reduces.
- The schedulers are simplified, not reproductions of vLLM. There is no swapping to CPU memory, no speculative decoding, no priority classes and no lookahead slots, and the costs of scheduling, sampling and detokenization are folded into the fixed overhead.
- Prefix keys name the tokens of a block exactly, so there are no hash collisions and no partial-block matches. Shared prefixes are all-or-nothing per group.
- The KV capacity is what fits next to the weights in 90% of memory. Activations, CUDA graphs and fragmentation are ignored.
- In the saturated model time counts iterations, as in Ao et al. Under resume semantics recomputation is counted but not charged.

## References

- W. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
- G.-I. Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022.
- A. Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024.
- Z. Ao, J. Dong, Y. Luo and D. Simchi-Levi, on greedy KV-cache admission and its eviction cycles, arXiv:2606.15555.
- G. Marsaglia and W. W. Tsang, *A Simple Method for Generating Gamma Variables*, ACM TOMS 2000; D. Blackman and S. Vigna, *Scrambled Linear Pseudorandom Number Generators*, ACM TOMS 2021.

## License

MIT
