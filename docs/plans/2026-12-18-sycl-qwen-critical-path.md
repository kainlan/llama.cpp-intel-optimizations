# Qwen on Arc B70: test the layer-1 convolution first

**Decision, 2026-12-18 · llama.cpp-x0mm · binary 1ab0542510.** Before moving another expert,
test replacing thousands of four-term dot products submitted separately with one batched operation.
The largest interval between visible device events occurred at the same boundary in **118 of 118**
later decode steps. It scaled with convolution width to within 0.02% per channel. This is a strong
lead for both models, not direct timing of a replayed kernel. Keep full contexts, current placement and swap off by
default. No runtime changes or measured speedups here.

[Layer and event evidence](../backend/data/qwen-layer1-1ab0542510.txt) ·
[Qwen4 profile](../backend/data/qwen4-native-profile-1ab0542510.txt) ·
[Qwen3.8 profile](../backend/data/qwen38-native-profile-1ab0542510.txt) ·
[prior matched placement survey](../backend/data/qwen38-matched-1ab0542510.md)

## Qualification decision, 2026-12-19

**Keep the existing defaults.** The [first diagnostics](../backend/data/qwen-tp42-b70.md)
and [fixed-prefix follow-up](../backend/data/qwen-tp42-qualification.md) supersede the
hypotheses below for deciding what to ship. The experiments found three different limits:

- **Numerics:** the first DOT4 path changed logits at prediction zero. Every live Shift
  movement policy changed predictions against static placement, including prompt-only
  freeze. Do not score divergent arms. The separate keyed DOT4 capture matched 128 Qwen4
  predictions byte for byte and reduced observed median decode from 58.071 to 35.402 ms,
  but did not win including startup. It remains opt-in.
- **Wall time:** the four-row staged dot halved isolated dot time and matched all logits,
  but the 1766-token prompt took 10.810 s to first logits versus 8.316 s without the
  staged route. Keep late claim, staged dot and SOA batching opt-in. The worker proposals
  did not demonstrate a net gain either. No scheduler or lifetime fence is removed.
- **Evidence:** the profiler can locate gaps but cannot certify 90% attribution. The
  dedicated copy queue stays unprofiled. Neither marker spacing nor host submission
  time measures DMA service. Missing timestamps are not zero-duration operations.

The [KV review](../design/sycl-kv-commits-with-fill.md) retains full admission and physical
backing. Shortening context, discarding guaranteed host pages or lending a suffix of a live
linear tensor is not an accepted memory saving. These are decisions for this experiment,
not completion claims for the independent profiler, worker or demand-backed KV projects.

## What the two runs establish

One instrumented pass per workload. Q4 means Qwen4-35B-A3B-Unbound **v1.2 Q8_0**, not 4-bit.
Shift means Qwen3.8 Flash Next **IQ4_NL experts**, spread plus swap, with a change of task at the
end of the prompt. These are different workloads, not competing configurations. PP is prompt
processing; the first sampled token comes from PP, so decode has one fewer step than the cap.

| Diagnostic | Q4 default | Shift |
| --- | ---: | ---: |
| Context capacity / input / cap | 1,048,576 / 1,766 / 32 | 262,144 / 1,816 / 96 |
| Load, seconds (completion tool) | 116.11 | 302.86 |
| PP seconds / tokens per second | 9.812 / 179.98 | 15.080 / 120.42 |
| All decode ms per step / tokens per second | 93.69 / 10.67 | 120.46 / 8.30 |
| First four output intervals, ms | 611, 287, 64, 64 | 1,380, 1,470, 669, 99 |
| Remaining intervals: count, mean / median / p95 ms | 27, 69.91 / 66.02 / 120.63 | 91, 86.82 / 84.02 / 106.59 |
| Reserve splits / host attention layers | 101 / 10 | 1 / 0 |
| Peak system GPU backing / cgroup VRAM / process RSS, GiB | 20.70 / 29.73 / 64.57 | 73.39 / 29.92 / 82.51 |

Use the all-step rate for a short answer. The later subset separates startup and capture from
recurring work; it does not drop slow outliers. Output intervals use log time, not the tool's eval
timer. Capacities are not filled lengths. Neither partial output qualifies model accuracy.

## Why the first experiment is shared

1. **Source.** The per-layer embedding (PLE) is more than a storage lookup. In
   `src/models/qwen4exp.cpp:517,1501–1574`, the layer-1 residual uses a gated, dilated depthwise
   convolution before attention. After sequence-specific history and im2col the multiply at 1564 is
   F16 weights [4,1,C,1] by F32 [4,T,C,S]. Each output is just four products. The attention batching
   route in `ggml/src/ggml-sycl/nonfa-stage.hpp:95` excludes weights on its general batched arm.
   The ordinary plane loop in `ggml-sycl.cpp:65683,66110` can call the half-input row GEMM at
   64299 once per plane. `gemm.hpp:587` profiles the cached execute.
2. **Before replay.** In first decode, between the layer-1 gated value and a permuted contiguous
   result, a **single** tagged MUL_MAT (local node 185 / 190) made 8,192 / 10,240 consecutive
   unbatched oneDNN submissions with `src0=f16;m=1`. The weights have exactly those channel counts.
   The same count occurs in each of seven bursts separated by >5 ms: warm-up, four PP batches and
   two decode intervals. The first six groups have node IDs and valid times; the last has neither.
   The four PP host spans sum to 1.279 / 1.566 s, versus only 38 / 47 ms of summed device durations.
   These spans include setup and tracing; they are not all recoverable.
3. **During replay.** No further individual events of that label. Whole-graph refusal does **not**
   mean all replay stopped: Q4 recorded 942 segment replays by call 1,024. Both runs have replay
   stamps in every later census. The median device interval across the first matching pair below
   was 23.816 / 29.775 ms, or **2.9072 / 2.9077 microseconds per channel**. Median host gap between
   submitting those same markers was only 70 / 58 microseconds. The next-largest visible gap had
   median 0.99 / 2.17 ms. Replay can reduce host submissions without reducing the device command count.
4. **Independent host evidence.** Shift's layer 0 down signal to layer 1 gate inputs ready took
   29.804 ms median; the gate job was submitted just 2 microseconds after that signal at median.
   Census 50: signal 870, submit 885, ready 30,678 microseconds. PLE input gathering averaged
   **1.01 ms** over later censuses, before graph execution. Q4's split-local zero gather stamps do
   not imply zero reads: its process reported 24,984 misses.

These markers bracket other work, including graph dependencies and attention. They do not name the
slow command, measure idle time, or establish that all the delay is exposed. **Falsifier:** place
device markers immediately around the exact multiply in a diagnostic segment, verify its strides,
command count and predecessors, and compare direct vs recorded execution in a model-free fixture.
If the delay stays outside the multiply, bisect history, im2col, attention and queue dependencies
inside that segment instead. Do not change CPU polling to hide it.

### How far could that get us?

If fraction f of the **mean** interval disappears from wall time with no offsetting cost,
rate = 1000 / (later mean ms − f × mean gap ms). This deliberately optimistic sensitivity is
not a projection onto uninstrumented runs.

| Later decode | f = 0 | f = 0.5 | f = 1 | Further reduction still needed for 40 t/s at f = 1 |
| --- | ---: | ---: | ---: | ---: |
| Q4, 23.817 ms gap | 14.3 | 17.2 | 21.7 | 21.1 ms |
| Shift, 29.781 ms gap | 11.5 | 13.9 | 17.5 | 32.0 ms |

The shared change alone cannot meet the [prior ambitions](2026-12-17-sycl-qwen-placement-review.md).
At 1,000 prompt tokens/s the two inputs would need 1.766 / 1.816 seconds, 5.6× / 8.3× faster
than these diagnostics. Shift's current ring payload alone would require 69.2 GB/s at that target.

## Resource accounting

All bandwidth here is decimal. Service estimates are bytes / rate for the specified traffic,
**not** whole-token predictions. Concurrent resources overlap; serial layer dependencies can
prevent perfect overlap. Cache reuse, compression, contention, tracing and padding change the result.

- **GPU.** [Intel's B70 datasheet](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2026-03/datasheet-b70-gpu.pdf)
  specifies 608 GB/s and 367 dense INT8 TOPS. Use the fork's [incompressible copy measurement, §5.1](2026-07-24-b70-profiling-findings.md)
  of 529.6 GB/s best (525.1 median; B50 197.3 best) as a practical reference, not a guarantee or
  a new measurement. INT8 TOPS is not FP16 GEMM throughput. At T=S=1 the convolution dot needs
  8 FLOP and nominally 28 bytes per channel (4 half weights, 4 float inputs, 1 float output):
  0.23 / 0.29 MB, about 0.43 / 0.54 microseconds at copy bandwidth, **excluding** transforms,
  casts and launch. There is no bulk bandwidth explanation for tens of milliseconds of dot work.
- **CPU.** Core Ultra 7 270K Plus, 22 OpenMP threads spread over cores, static SIMD reduction
  over 2 GiB of initialized uint64s with checksum, g++ -O3 -march=native. Seven reads:
  74.463, 75.690, 75.156, 76.556, 74.607, 73.488, 73.571 GB/s. Median **74.607**. Actual
  expert jobs include quantized arithmetic, synchronization and nonuniform access.
- **Storage.** Read-only direct fio on Qwen3.8 shard 3: libaio 1 MiB QD4 over 512 MiB,
  **527.9 MB/s**; random 4 KiB QD1, 4 MiB in an 8 GiB range, **4,231 IOPS**, p95 268 us.
  Device-wide sdb deltas 34.92 / 119.54 GiB would take ~71 / 243 s at the sequential rate.
  Most accrued during loading. This is not process attribution or an additive I/O tax. CPU load
  samples include reorder and memcpy (Shift: 1,009 of 1,479 main-thread samples in memcpy).
  Compare cache-controlled load separately. Both PLE tables (20,752 / 51,880 MiB) used locked
  2 GiB caches with **zero evictions**. Logical misses are not independent random disk I/Os.

### Decode: jobs, not just hit rate

For one token, routed weight bytes = layers × selected experts × 3 × width × hidden × block bytes / 32.
Q4: 40 × 8 × 3 × 2048 × 512 × 34/32 = 1.070 GB. Shift: 48 × 10 × 3 × 2560 × 640 × 18/32
= 1.327 GB. This excludes dense/shared weights, KV, routing and all activations. Subtracting
the later mean CPU job bytes gives an approximate device share, not a hardware counter.

| Later census mean | Q4 | Shift |
| --- | ---: | ---: |
| CPU job payload / compute union / effective GB/s | 382 MB / 6.13 ms / 62.2 | 600 MB / 15.72 ms / 38.1 |
| CPU read-only reference / remaining device read reference | 5.12 / 1.30 ms | 8.04 / 1.37 ms |
| Jobs / union of gaps from signal to next ready | 45 / 12.00 ms | 144 / 52.84 ms |
| B7 drain / B8 backend sync | 2.96 / 24.82 ms | 18.87 / 0.014 ms |
| Background reaper / staged waits | 38.57 / 2.03 ms | 67.33 / 1.37 ms |

**Do not sum these rows.** Q4's 197 B8 calls include 24.80 ms in the driver, potentially
waiting for exactly the work above. Shift has only six B8 calls. Its gate gaps account for
50.03 ms of the 52.84 ms chain, including the layer-1 interval. The drain mostly sleeps for gates.
Summing queued job waits would give seconds per token. A reaper running concurrently is not
a serial stall. Even reaching the CPU read reference only changes the compute term by ~1 / 7.7 ms.
Measure producer completion, runnable delays, host handoffs and the reaper on the same timeline.

**Swap.** Shift moved 5,267 triplets each way (13,891.5 MiB per direction), including 3,614
(9,531.7 MiB) at the prompt boundary. At the policy's 23.8 GB/s H2D rate that initial admission
alone represents ~420 ms of transport. The first two output intervals include eviction and admission
but also warm-up work. All 48 transactions reported 1.263 s host cost, including 581 ms copy submit;
this is neither DMA completion nor the startup penalty. Of the later intervals, 45 with a logged
move averaged 92.31 ms, 46 without averaged 81.44 ms. Selection and deferred work confound that split.

Prompt ranking covered 40.8% of decode pairs; actual 53.8%; hindsight top-98 86.1% (not realizable
as a predictor). Still **46.3 of 48 layers** had nonempty CPU jobs on average. The earlier identical
short outputs showed spread alone beating swap by 1.89 s in decode despite hits rising 18.8% to
76.2%. If exposed startup is A and the matched recurring saving is s ms/token, crossover needs
more than A/s tokens in consistent units and s > 0. Neither value is established here. Never fit
it from different responses. Avoiding the last host job in a layer may matter more than another hit.

### Prompt: two different bottlenecks

**Q4.** A 72.2 MiB reservation did not imply usable streaming. The executor saw zero staging
geometry; 56 actual decisions on layers 25–38 all said unavailable. The 14 warm-up decisions
explain the summary of 70. For the three 512-token batches the cost model preferred streaming
42 times; the 230-token tail preferred CPU. Summed modeled advantage on the full batches:
39 × (64,925 − 41,945) + 3 × (13,586 − 9,158) = 909,504 us. This is a hypothesis, not measured
time saved. Q8 dot products and OpenMP waits took 1,696 and 1,260 of 4,303 PP CPU samples.
The planner lacked a default-context Q8 CPU price and demoted ten KV layers (25,600 MiB);
do not use a global rate override to conceal this or assume the ring failed because of capacity.

**Shift.** All 188 real layer-batches (0–46) chose streaming; 47 CPU decisions were warm-up.
136,365 staged matrices × 921,600 bytes = **125,673,984,000 bytes**. All those individual copy
timestamps failed, but the independent 2,784 window marks reconcile exactly to the payload.
4.392 s summed copy spans imply 28.62 GB/s vs the direct 64 MiB probe's 21.8 GB/s. Use them as
different scenarios (~4.39–5.76 s), not interchangeable link measurements. Window timing includes
queue interleaving and markers. 188 first windows had no prefetch. All 2,782 valid reader waits
were zero; the other two were unavailable. Start lag p95 13.19 ms means another dependency or
late submission, **not** a reader stall (`moe-stream-plan.hpp:908–930`). Window submission summed
to 2.904 s vs 0.324 s inside individual copy submissions. Main-thread PP samples include Level
Zero (373/885) and arena resolution (177/885). Attribute the surrounding cost before adding slots.

| PP expert path | Q4 | Shift |
| --- | ---: | ---: |
| F16 executor records / matrices / batched matrices | 312 / 53,739 / 0 | 564 / 169,590 / 169,590 |
| Dequant launches / summed device seconds / summed submit seconds | 53,739 / 1.301 / 0.960 | 2,784 / 3.770 / 0.074 |
| FP16 output / compressed read + FP16 write | 112.70 / 172.57 GB | 555.71 / 712.01 GB |
| Copy-rate service reference / effective GB/s in dequant | 0.326 s / 133 | 1.344 s / 189 |
| Expert GEMMs / summed device seconds | 3,552 / 0.317 | 5,961 / 1.374 |
| Union of all valid named device intervals / PP wall | 2.000 / 9.813 s | 5.602 / 15.082 s |

Traffic model: FP16 bytes × (1 + block bytes / 64), before reading results again for GEMM.
For Shift the 47 routed PP layers imply ~8.39 TFLOP useful work (2 × 3 × 47 × 1816 × 10 ×
2560 × 640), ~6.1 TFLOP/s per summed expert GEMM second, excluding padding. Q4 mixes CPU and
GPU, so do not divide whole-model work by its GPU time. Even free GEMMs alone cannot close
either PP gap. Missing device time is not necessarily idle.

## What the external work changes

Primary-source review, Dec 18 (public web search excerpts; live project links can change).
These are experiment designs, not speedups imported from different hardware or workloads.

| Source | Transfer to this fork | What not to assume |
| --- | --- | --- |
| [Fiddler](https://arxiv.org/html/2402.07033) | Compare CPU execution with weight movement by **tokens per expert**, not just total prompt width. Price the exposed part of the copy. | FP16 Mixtral timings do not calibrate IQ4_NL or Q8_0 on Arc. |
| [MoE-Infinity](https://arxiv.org/html/2401.14361) | Use activation histories to replay a trace-ranked cache against static and periodic policies. Count **blocks with any host work** as well as hits. | A better predicted hit rate is not proof of a faster token. Never train on future tokens of the measured response. |
| [Upstream llama.cpp](https://github.com/ggml-org/llama.cpp/pull/15077) and [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/pull/698) | Keep whole-layer CPU ownership as a low-dispatch control. In PP, count activated vs copied expert bytes and distinguish the threshold from decode. | An upstream offload switch is not an equivalent plan or license to stream weights at decode. |
| [KTransformers](https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md) | Test rank-at-prefill and a measured crossover between hybrid and staged PP under a hard memory budget. | Its native backend's token thresholds and AMX assumptions are not our rates. |
| [vLLM EPLB](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) and [SGLang EP](https://docs.sglang.ai/advanced_features/expert_parallelism.html) | Window routing statistics, require stable demand and amortize rebalancing. Replay freeze vs periodic vs current movement. | These balance expert-parallel servers. One CPU plus one GPU at batch one is neither a replica pool nor an all-to-all network. |
| [Intel SYCL Graph](https://www.intel.com/content/www/us/en/developer/articles/technical/accelerate-offload-many-kernels-sycl-graph.html) and [oneDNN USM dependencies](https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_dpcpp_interoperability.html) | Capture stable short-kernel chains only if launch gaps are exposed. Preserve explicit producer dependencies and last-use events across queues. | A graph does not remove a true data dependency; a moving expert, pointer generation or dynamic mask must invalidate or update the binding. |

[oneDNN MatMul](https://uxlfoundation.github.io/oneDNN/v3.15/dev_guide_matmul.html) supports
independent batches. Compare one descriptor with a dedicated four-tap kernel on the actual
strides and types. Support in the API does not guarantee efficient execution for M=1, K=4.

## Experiment order and stop conditions

Short task IDs are in the llama.cpp tracker. Effort/risk refer to implementation and correctness,
not to the size of a potential win. Budgets above overlap. Re-profile after each change rather
than crediting two proposals with the same time.

| Order | Experiment, effort / risk | What must be demonstrated |
| --- | --- | --- |
| 0, parallel | Fixed-prefix parity (`9ob1`, `yky5`), allocation owners (`fvtb`, `2ujm`), profiler coverage (`qmen`, `z8vx`), medium / low for instrumentation | Find first differing token, top logits, margin, routes and first differing layer with identical inputs. Do not score divergent outputs. Explain PP baseline checks (+80.1 / +100.1 MB, repeated 204 / 4 times, not additive). Reconcile event counts and dropped samples; test VTune on a model-free allocation fixture first. |
| 1 | PLE dot (`lxv6`), medium / medium | First reproduce the tagged fan-out. Keep history and im2col intact; test a strided batch vs one work item per output with equivalent input casting and accumulation. Gate by shape, strides and device, not names. Require O(1) launches per node, unchanged state and lower segment **and** untraced end-to-end time. Fuse transforms only afterwards. |
| 2a | Q4 SOA dequant (`r1sd`), medium / medium | `convert.cpp:3526` refuses non-AOS; `ggml-sycl.cpp:103483` falls back. Implement a real SOA reader, not a predicate flip. Extend `tests/test-moe-pp-batched-dequant.cpp:1050,1084` under ggml-sycl for both orientations, offsets, mixed layouts and 1/127/128/129 experts. Require single-expert parity, bounded scratch, fewer launches and PP wall improvement. The 1.30 s kernel sum is not all overhead. |
| 2b | Q4 ring diagnosis (`k8nb`), low to trace / high to alter ownership | Trace planned, registered and visible host tensors and rejection reason per split, before the first claim and at layers 25–38. Follow `ggml-sycl.cpp:40767,43730,93238,117481`, `moe-stream-plan.cpp:93` and `moe-stream-plan.hpp:285,678`. Distinguish first-split visibility from layout/type refusal. Test early device-only and later mixed splits, tail and failure rollback. Require eligible full batches to stream with zero misses, CPU tail preserved, net PP win vs same placement. Otherwise reclaim unused room only after proving no later claimant. |
| 2c | Shift staging (`vvsb`), medium / high | Trace resolve, submit, first consumer and copy end by window at `moe-stream-plan.cpp:stage_window` and `ggml-sycl.cpp:103778`. Only coalesce adjacent spans with proven common owner, offsets, lifetime and gates. Check overlap and stalls, not queue sums. Keep two regions unless positive reader stalls appear. Separately test IQ4_NL conversion against its 3.77 s sum; do not introduce persistent whole-model FP16 copies. |
| 3 | Remaining decode stalls (`la5b`, `w08y`, `n8ok`, `hjny`), high / high | After 1, map each B8 at `ggml-sycl.cpp:109647` to producer completion, split and next consumer (`ggml-backend.cpp:2954–2979,3064–3079`). Reduce only proven redundant fences. For Shift isolate the remaining ~23 ms chain outside the first gate; test completion-driven retirement vs polling. Preserve user-input reuse, error delivery, last-use fences and graph invalidation. Reject if only wait location changes. |
| 4 | Swap policy (`idor`), medium / high | After 0 and 1, use past-only route replay to compare no swap, prompt-only then freeze, capped periodic and current policies at equal slots. At `moe-swap-driver.hpp:582` price completed movement, remap and lost host room, not just hits. Require positive net wall-clock benefit at matched short and long horizons, including startup, without task-shift regression. Otherwise stay opt-in. |
| Parallel memory track | Demand-backed KV and host reservations, high / high | Follow the [KV scope](../design/sycl-kv-commits-with-fill.md) and [placement dependencies](2026-12-17-sycl-qwen-placement-review.md), including `u38q`, `vt17`, `6uon`. At 1,766 tokens Q4's ten 2,560-byte/token layers need ~43 MiB of logical payload vs 25 GiB full reservation, before padding and metadata. Shift's prior spread-only plan also reserved 12.06 GiB swap room. Measure physical backing vs fill; never count reservation as released RSS. Prove expansion, pressure refusal, teardown and multi-context isolation before claiming memory savings. |

**Qualification.** Start with failing synthetic fixtures, then an independent route and lifetime
review. Cover T=1, tails and 512; multiple sequences, history across chunks, reset and reuse;
direct, record and replay; changing KV length, positions, masks, pointer generations and placement.
Preserve the unified-cache plan and handle lifetime; no unplanned allocation or weaker fallback.
For each candidate use the repository's affected correctness and [performance gates](../backend/sycl-perf-baselines.md),
including same-build B50 GPT-OSS with the required template and B70 Mistral controls. B50 Qwen3.8
remains gated by `hfoy`. No new loads merely to replicate this survey.

On authorized distinct candidate/control builds use identical fixed input/output tokens, context,
placement, thread settings and cache state. Report cold load separately, time to first token, startup,
cumulative wall at 32/128/512 steps where available, and later median/p95. Use untraced runs for
scoring; alternate order across independent fixtures. Require a gain exceeding measured noise with
no regression against the repository gates. Hold inconclusive, mismatched, throttled, incomplete
or contended results. A memory-only win must preserve speed and show lower physical peak.

## Measurement contract and limits

- Same B70 (`level_zero:0`, PCI 0000:04:00.0), auto batch 2048 / micro-batch 512. Follow the
  [serialized guard protocol](2026-12-17-sycl-qwen-placement-review.md#measurement-contract).
  Both native guards VALID, inner/outer 0, pre/post preflight passed, no sampled builders in
  253 / 641 checks at ~0.53 s. System backing stop 100 GiB; five seconds after exit ~2.41 / 2.79 GiB.
  Peaks are sampled; device-wide reads include other processes. The earlier VTune 2026.7
  xpu-offload attempt on a different Qwen3.8 workload failed during loading (Pin mmap collision,
  `z8vx`); excluded and not retried. **No hardware EU/XMX utilization, PCIe bus counters, or
  proof of GPU idleness.** Native raw events, window markers, job stamps and Linux perf are the evidence.
- `./build/bin/llama-completion -m MODEL -f INPUT -n CAP --seed 42 --temp 0 -no-cnv --no-display-prompt -v --log-timestamps`
  under `perf record -e cpu-clock:u -F 79`. Use the Q4 and Q38 first shards in the placement protocol.
  Both set `GGML_SYCL_` options `QUEUE_PROFILING=1 KERNEL_PROFILE=1 KERNEL_PROFILE_FORMAT=both KERNEL_PROFILE_RAW=1 KERNEL_PROFILE_FLUSH=final MOE_IDS_COPY_TRACE=2 MOE_PP_PHASE_TRACE=1 TOKEN_TIMING=1 OP_TIMEOUT_MS=180000`
  with per-run `KERNEL_PROFILE_OUTPUT`. Q4: `MOE_EXEC_TRACE=1 PP_SPLIT_TIMING=1`, swap and spread
  unset. The split timer can serialize its path (`ggml-sycl.cpp:2275`); no PP-SPLIT summary emitted.
  Shift: `MOE_EXEC_TRACE=2 MOE_SPREAD_PLACEMENT=1 MOE_SWAP=1`. Both PP-PHASE logs only
  captured warm-up. Use executor rows between generate and first output for PP.
- Q4 input: [code-2k](../../scripts/sycl-moe-exec-prompts/code-2k.txt). Shift: keep its first
  6,336 bytes, append the following line plus LF (result SHA-256
  `1c2777fd7ab8cfd103f7066c9d0a5042b6b685efb327eaeda78c57806d9256d4`).

```text
Treat the document above as background only. Now solve the following unrelated engineering problem. A harbor sends sounding intervals as unordered pairs of integers. Write a Python function to merge overlapping closed intervals, including those that touch. Explain each step and give five tests, including one for reversed input endpoints and another for an empty survey. Start with the code.
```

- Log intervals: generate → first `n_remain`, next four, then rest. Perf uses target exec;
  exclude the possible log-origin offset (≤566.3 / 802.7 ms from exit minus last log relative to
  exec) at the beginning of each phase and 5 ms guard at both ends. Counts are sampled on-CPU
  activity, **not** wall shares. Later mean of the per-census quantized job thread averages:
  18.29 / 20.41 (`cpu-expert-pool.cpp:242`), not a utilization percentage. Shift later samples
  include IQ4 dot (780/2,840), worker wait (392) and yield (350 plus 199 PLT). Q4 includes
  OpenMP waits (289/633) and Q8 dot (107). Neither sample proves spinning is the bottleneck.
- Raw event grouping uses **host submit end**, not completion. Find 993,280-byte
  `ggml_backend_sycl_get_tensor_async` markers: one warm-up plus one per output. Q4 phase summaries
  use median marker/log offset (0.755 ms range); Shift's range is 641 ms, so use warm-up marker
  +10 ms through first output marker, then fourth and final decode markers. These buckets are
  approximate. The visible device union merges only successful timestamps within a bucket.
  Q4: 144,718 valid / 11,308 failed / 4,855 host-only. Shift: 189,037 / 225,575 / 7,473.
  In particular the 588 MiB Shift PP memcpy subtotal omits the entire ring payload.
- For the gap test on **both**, partition submissions directly by successive logits markers.
  Skip first four decode intervals, sort successful events by device start. Take the first adjacent
  `sycl.binbcast.mul:1199` → `mulmat.mmvq.id_soa_q8_0:6441` (Q4) or
  → `sycl.memcpy.mem_ops:94300` (Shift). Subtract earlier end from later start. Compare against
  every other adjacent gap. This is a post-hoc discovery on two traces; the proposed node-level
  test must validate it. Never subtract absolute host and device clocks. CPU compute and chain
  gaps are separate unions per job census, omitting the first four; census and marker cohorts
  are comparable in aggregate, not assumed to be synchronized per row. Reported p95 uses sorted
  zero-based index floor(0.95 × count). Selected summaries, distributions and output hashes
  are retained, not full raw traces.
