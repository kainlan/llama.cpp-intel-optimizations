# Qwen4 Q8_0 on Arc Pro B70: what would 80% take?

`llama.cpp-exbv` · [Q4R control](../../plans/2026-12-19-qwen4-b70-residency.md) · graph at `9c7702e836`.
**Analytical targets, not benchmark results.**

**80% of dense INT8 compute is out of reach for this prompt under the single-card streaming model.** Even
reading each touched expert just once would exceed the available bandwidth. Decode is different: its useful
weight stream needs **134.73 tokens/s** to reach 80% of card bandwidth. Keep both hardware goals visible even
when the placement cannot deliver them.

| Useful work on one ideal B70 | Compute peak, t/s | Memory peak, t/s | 80% compute, t/s | 80% memory, t/s | Time at 80% of limiting peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| PP1766, one read per distinct weight | 66,908.18 | 34,683.22 | **53,526.55** | 27,746.58 | 63.647 ms |
| Decode, active weights only | 55,816.68 | 168.41 | 44,653.34 | **134.73** | 942.645 ms |
| Decode, also streaming logical state and KV | 55,816.68 | 160.79 | 44,653.34 | 128.64 | 987.286 ms |

The first prediction is from PP. Through prediction 128 there are **127** further forwards, prior fills 1,766
through 1,892 inclusive. The two decode rows are alternatives (7.422 vs 7.774 ms/input), not additive. For
**128 actual decode inputs** after PP, include prior fill 1,893: 950.067 or 995.062 ms respectively, through
prediction 129. Exclude startup; score phases separately. Use elapsed wall, not the sum of profiler durations.

## Hardware and scoring contract

- [Intel B70 datasheet, specifications and footnote 1](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2026-03/datasheet-b70-gpu.pdf):
  32 GB VRAM, 256-bit bus, **608 GB/s** (equivalent to 19 Gb/s per pin), 32 Xe2 cores, 256 XMX engines, **367
  dense INT8 TOPS**. Decimal GB, TOP and TFLOP throughout; MiB/GiB binary. Hence **486.4 GB/s** and **293.6
  TOPS**. [Local maximum `rp0_freq`](inkling2/m21-reprofile-b70-06e1c3858.md) is 2.8 GHz, not an observed
  sustained clock. Cross-check: 32 × 4,096 INT8 ops/core/cycle × 2.8 GHz ≈ 367 TOPS; half the issue rate gives
  about 183.5 TFLOP/s for dense FP16/BF16 XMX. The latter's 80% is about 26,763 PP t/s on the same dots,
  **not** a replacement target when kernels dequantize.
- Follow the [INT8 ruling, §0.1](../../plans/2026-09-01-sycl-utilization-plan.md). Count two ops per useful Q8
  projection MAC, independent of implementation. For N inputs, O ops, B bytes: `compute = N*367e12/O`,
  `memory = N*608e9/B`, `joint = min(compute,memory)` in t/s. The joint target is `0.8*joint`, **not** a claim
  of 80% on both engines. The literal PP compute budget is only **32.993 ms**. At observed wall T seconds
  report `O/(367e12*T)` and `B/(608e9*T)` as useful-work equivalents, not counters. CPU-served work is not GPU
  utilization; also separate the device numerator by actual executor when available.
- Assume perfect reuse within a phase (within a single step for decode), no cross-step cache hits, compression
  or speculation, perfect overlap of independent resources, zero setup and enough memory for the idealized
  stream. No credit for dequant buffers, repeated weight reads, padded rows, packing, reordered replicas, extra
  copies or allocating empty context. These assumptions define a comparison, not a physical bound on all
  algorithms.

## Work behind the numbers

Qwen4-35B-A3B-Unbound-GGUF-v1.2/Q8_0, two shards; `code-2k.txt`, batch 2048, micro-batches 512/512/512/230,
plain single sequence, implicit 1,048,576 capacity. No MTP: 41 blocks stored, **40** executed.
[Tensor construction, graph and PLE](../../../src/models/qwen4exp.cpp) (`load_arch_tensors`, trunk loop,
`build_layer_ffn`, `make_indices`), [crop rule](../../../src/llama-graph.h) and
[Q8_0 layout](../../../ggml/src/ggml-common.h) determine the following ledger. `D=2048`, `q(n)=34*n/32` bytes
for n aligned Q8_0 values (32 signed bytes plus FP16 scale).

| Q8_0 matrix elements | Formula | PP uses | Per decode |
| --- | --- | ---: | ---: |
| H: hyper-connection down/inject + up | `8192*(260+256)` | `40*N+F` | 80 |
| R: all 30 recurrent QKV, gate, beta/alpha, output | `30*D*(8192+4096+64+4096)` | N | 1 |
| A: every fourth layer, gated Q, K/V, output | `10*D*(8192+2*512+4096)` | N | 1 |
| P: PLE key and value at layer 1 | `D*(8192+D)` | N | 1 |
| E: expert gate, up, down | `3*D*512` | `9*F` | 360 |
| L: final HC and untied output | `2*8192*256+D*248320` | 1 | 1 |

`N=1766`, `F=39*N+1=68,875`: layer 39 crops **after** attention, before its FFN mixer. Every FFN uses 8 of 256
routed experts and one shared expert. PP has 551,000 routed rows, not 1,766 × 40 × 8. Double the sum of
elements times uses: **9,686,737,420,288 ops** for PP (5.48513 GOP/input), **6,575,095,808** per decode. The
output matrix alone reads 540,344,320 B once per logits row. Embedding gathers are not matrix multiplies.

This is not a total instruction count. FP32 routing and shared gates `D*(256+1)` per FFN and BF16 index
projections `10*D*(512+128)` per input add 118,797,414,400 PP ops. Including them as if INT8 would give 52,878
t/s at 80%. Causal QK and AV add `4*10*16*256*N*(N+1)/2` = 255.63 GFLOP at this fill. Index scoring, recurrent
updates, convolutions, nonlinearities, selection and activation traffic also cost time; none earns INT8 MAC
credit.

**Bytes.** Fixed active weights B0 = `q(80*H+R+A+P+40*E+L)` plus the router and index matrices at 4 and 2
bytes/element respectively, plus 6,803,968 B of norms, biases, SSM coefficients and convolution weights
(including the FP16 PLE convolution): **2,540,704,256 B**. One routed triplet `q(E)` = **3,342,336 B**; 320 per
decode, not all 10,240. `B0+10240*q(E)+q(D*248320)` = 37,306,569,216 B for the trunk with full input
embeddings. Adding the skipped 915,168,256 B of NextN reproduces the logged non-lazy inventory of 36,451.1 MiB.

The separate PLE table is 160,003,584 × `q(128)` = **21,760,487,424 B**. Look up eight bigram and eight trigram
rows, **2,176 B/input**, plus a separate 2,176 B token embedding. PP's 603 distinct token IDs and 1,243/1,447
distinct n-grams give 1,312,128 + 2,926,720 B under one-read reuse, ignoring rare hash collisions. This is not
disk traffic: the
[2 GiB locked STORAGE cache, repeats and overlap](qwen-tp42-qualification.md#what-could-ram-still-save-on-ple-7d45-h6-design-only)
matter. Current F32 PLE publication is 8,192 B/input, 14,467,072 B for PP, not useful compressed bytes. No
storage latency floor follows from row count alone.

## Why PP misses the compute target even before placement

Count distinct **(layer, expert)** pairs in the [archived `fayu` probe](qwen-tp42-qualification.md) using the
[capture layout](../../../ggml/src/ggml-sycl/tests/moe-pp-mixed-replay.hpp). Across batches: 6,723 / 6,955 /
7,342 / 5,784, **union 8,501**. Its prompt IDs match `ra16`; plain logits do **not** establish identical
routes. Recount on any different route capture. PP bytes = `B0 + 8501*q(E) + gathers` = **30,958,141,440**.
That's 312.9 useful ops/B, at most **51.84%** of INT8 peak at 608 GB/s. The literal compute target requires
**938.33 GB/s**. Even the routed weights alone (28.413 GB) exceed the 20.060 GB transferable in 32.993 ms.
Reading a triplet once per micro-batch instead would stream 89.588 GB of experts alone; that is not the goal
denominator.

### Would perfect host/device overlap be enough?

No, under the same cold, one-read Q8 model. Even granting free interconnect, unlimited CPU compute and
arbitrary byte-level splitting across both memories, `floor(9,686,737,420,288 * (608 + 89.6) / 293600)`
is **23,015,899,265 B**, short by **7,942,242,175 B**. After 2,544,943,104 B of fixed weights and gathers,
that buys 6,124 of 8,501 triplets (5,240 on the device bus alone). Keeping every route would require at
most **6.12402 bits per routed element** including scales, versus 8.5 now, without charging a single byte
for activations. This is a necessary traffic bound, not evidence that a lossless representation exists.
Requantization is not an exact-logit control.

The `--routes` census separates reuse of weights from reuse of results. With the static split below,
3,149 resident and 1,544 host identities occur in all four micro-batches. Of 12,258 repeated resident
touches, 11,812 also appear in the immediately preceding batch; for host weights it is 5,814 of 6,045.
These are **logical** rereads (40.970 and 20.204 GB if streamed once per batch), not measured H2D.
The data favor testing adjacent batches of the same layer together, not keeping a few last-used matrices
in the ring across a whole model traversal. The inputs differ: only weights or their conversions could
be shared. Any such schedule must still respect recurrent state, KV order and the reserved memory budget.
Even eliminating every reread only gets back to the one-read bound above.

## Capacity and conditional service limits

[Grouped placement](qwen-tp42-qualification.md#reuse-host-q8-row-tiles-ra16): 6,604 device and 3,636 pinned
host triplets (22,072,786,944 and 12,152,733,696 B), 68 ring slots, 2,754.6 MiB compute, 63.1 MiB state, 85.9
MiB KV headroom. All ten attention KV layers are host-backed with CPU attention. `10*1048576*2560` = **25 GiB**
guaranteed, not traffic. Even 1,792 cells need 43.75 MiB raw; this proves no device fit without pitch, growth,
scratch and handback accounting. Do not shrink context to meet a rate.

[Host](../sycl-cpu-expert-bandwidth.md): two DDR5-5600 channels × 8 B = **89.6 GB/s**, shared by CPU and DMA.
The card supports native PCIe Gen5 ×16. Per direction, `32 GT/s * lanes * 128/130 / 8` gives **63.015 GB/s**
before packet overhead, **31.508** for ×8 or Gen4 ×16. The B70's upstream port `02:00.0` reported **32 GT/s ×8**
throughout all three diagnostics below. The internal `04:00.0` endpoint reports 2.5 GT/s ×1 even as its
maximum; do not use that for the host link. Neither is the measured 23.8 GB/s staging probe a line rate.

| PP constraint, one read per distinct off-device triplet | Host bytes | DDR minimum ms | If all staged, ×16 ms | If all staged, ×8 ms |
| --- | ---: | ---: | ---: | ---: |
| Oracle initial 6,604 from this union, 1,897 missing | 6,340,411,392 | 70.764 | 100.617 | 201.234 |
| Static layers 0–24 and IDs 0–203 in 25, 2,846 missing | 9,512,288,256 | 106.164 | 150.952 | 301.904 |

For example the static DDR-only cap is **16,635 PP t/s**, 13,308 at 80%; all-staged ×16 caps it at 11,699,
9,359 at 80%. Neither changes the card goal. Static per-batch host touches sum to 8,891; `(26804-8891)*3=53739`
resident matrices. The hybrid CPU suffix does **not** ship its weights. For the historical 5,268 MiB staged
payload alone, service is ≥87.66 ms at ×16 or ~232 ms at 23.8 GB/s. Do not add this to a different trace or
assume all of it exposed.

For any split, lower-bound time by the **maximum** of device bytes/608, host bytes/89.6, directional PCIe
bytes/link, device ops/peak and host compute time, in consistent units. Count CPU-served and DMA source reads
together on DDR; charge actual activation/control crossings by direction. Serial dependencies can raise this
bound. No measured CPU kernel rate is used as a hardware peak.

### Why overlap alone cannot reach the prompt target

Hold the [ple-replay](#guarded-diagnostics-not-speed-results) demand transfers fixed. The four prompt
micro-batches staged 1,140 + 1,251 + 1,485 + 1,083 matrices of 1,114,112 B each. At the observed Gen5 ×8
link rate, **5,524,881,408 B / 31.508 GB/s ≈ 175.350 ms minimum**. Even perfect overlap caps this path at
**10,071 PP t/s**, below both the compute goal and the joint roof. This is a payload bound, not a
measured wait or a claim that PCIe dominates the current wall.

| PP budget | Time | Total H2D allowed | Whole matrices if only weights cross | Minimum staging cut |
|---|---:|---:|---:|---:|
| **80% INT8 compute** | **32.993 ms** | 1.040 GB | 933 | 81.18% |
| 80% of the lower joint roof | 63.647 ms | 2.005 GB | 1,799 | 63.70% |

Even removing **all** ring staging leaves 1,140,456,040 B of other H2D in this trace. At ×8 that alone
needs **36.196 ms**, exceeding the compute budget by 100,923,540 B. A different split must address
activation traffic as well as weight traffic, and pay for its CPU work and DDR reads. These budgets use
the archived `fayu` work count; the separate staging census does not establish equal routes. Moving
traffic into startup is not elimination.

### Can smaller staged expert sets meet either prompt budget?

**No, not by changing the prefix alone.** Hold the `ple-replay` routes, placement and transport fixed.
Across 52 hybrid layer-batches (layers 26–38), staging one more expert costs 3,342,336 B. Returning
one more CPU row costs `(512 + 512 + 2048) × 4 = 12,288 B` for gate, up and down. The two costs
break even at **272 rows per expert** on H2D alone. This is not a latency threshold: it ignores
compute, DDR, D2H, joins and overlap. The 734,724,096 B of existing replies are already in non-ring H2D.

| Cap on each existing GPU prefix | Remaining staged B | Additional CPU rows, bounds | Minimum total H2D, B |
|---|---:|---:|---:|
| 54 (unchanged) | 5,524,881,408 | 0 | 6,665,337,448 |
| 8 | 1,390,411,776 | 19,729–90,656 | 2,773,297,768 |
| 7 | 1,216,610,304 | 20,601–94,803 | 2,610,211,432 |
| 4 | 695,205,888 | 34,528–107,252 | 2,259,941,992 |
| 0 (accounting only) | 0 | 123,872 | 2,662,595,176 |

The [prefix calculator](qwen4-b70-prefix.py) bounds displaced rows using the sorted frequencies,
the 67% crossing, the maximum of one hit per token per expert and an upper bound on the number of
CPU experts. Cap 4 minimizes the **lower bound**, not necessarily traffic or time. Even choosing a
different cap for every layer-batch leaves at least **2,189,519,464 B**, above the 2.005 GB joint
budget. Weights and CPU replies alone cost at least **1,783,787,520 B**, above the 1.040 GB compute
budget even if all other H2D vanished. A different transport, placement or executor needs a new bound.

### Decode sensitivity

The weight-only stream is `B0+320*q(E)+4352` = **3,610,256,128 B**. For the second model count one read and
write of [logical FP32 state](../../../src/llama-hparams.cpp) `4*(30*(128*4096+3*8192)+9*8192)` = 66,158,592 B
each. A rolling history or cache can avoid traffic; this is not a requirement to shift whole buffers.

At prior fill p, `(g,r)=divmod(p+1,4)`. [QSA pools](../../../src/llama-memory-hybrid-idx.cpp) select up to 512
complete groups plus tail. Per layer model `2048*(4*min(g,512)+r)` B (two FP16 K/V heads of 256, current write
included), and `256*(floor(p/4)+1+4*[r=0])` B for old pooled keys, one raw key write and, on completion, three
raw reads and a pooled write. Assume the new key stays local; if the latest complete group is unselected at
deep fill, add one KV write. Average over the 127 actual inputs: **38,653,138 B** across ten layers, not the
padded allocation. At the last capacity step this model gives ~713 MB (including a scan of 262,143 prior pooled
keys/layer), not 25 GiB. Full-depth rates cannot be inferred from shallow timing.

[Separate later decode census](../../plans/2026-12-18-sycl-qwen-critical-path.md#resource-accounting) suggests
~382 MB of CPU expert jobs per step. **Sensitivity only:** with those weights and logical KV on host and all
other bytes on device, full overlap gives `max(5.527,4.695)` ms, **144.74 t/s at 80%**. Parallel DDR can beat a
single-stream estimate; disjoint service would instead yield ~78.3 t/s at 80%. Moving those weights over PCIe
each step would alone take ≥6.06/12.12 ms at ×16/×8. Do not infer actual layer overlap, crossings, backing
safety or host compute from the payload. The
[4.893 s / 9.912 s grouped diagnostic](qwen-tp42-qualification.md#q4r-a2-archive-check-historical-control-only)
is neither a peak nor a matched timing control.

## Guarded diagnostics, not speed results

**No performance arm admitted.** B70, [grouped settings](../fixed-prefix.md#historical-b70-grouped-control-ra16),
full capacity, plain mode, 1,766 input tokens, 128-prediction cap. All three exits 0/0, guard VALID,
no throttle. Level-5 IDs, site census, executor trace, `GGML_SYCL_Q4R_PLACEMENT=1`, S1 expert and event
tracing, queue profiling and raw kernel JSON were on. These timings include observation and file I/O.
No callback means no ordered model routes. Do not compare the three walls as speedups.

| Diagnostic | Graph / history | Device triplets | Startup / first / through 32 / 128 (s) | Greedy vs historical |
| --- | --- | ---: | --- | --- |
| `1e3e26a04e` a2 | K/V lists, CPU PLE, free | 6,610 | 120.284 / 6.206 / 8.358 / unavailable | EOG at 36; first flip step 1 |
| `1e3e26a04e` mask-replay | Dense mask, CPU PLE, forced | 6,604 | 113.513 / 5.537 / 7.742 / 13.082 | 119/128 |
| `8d264ae8b0` ple-replay | Dense mask, im2col PLE, forced | 6,604 | 104.068 / 5.342 / 7.534 / 12.827 | 128/128 |

`a2` used grouped flags but `kv_rows` excludes the F16 row kernel (`ggml/src/ggml-cpu/ops.cpp:9928`).
Its compute term fell by 20 MiB, placing six more triplets on device. Both replay arms set
`LLAMA_KV_ROWS_DISABLE=1` and fed the archived `ra16` targets, even after a different prediction.
Only the last added `LLAMA_QWEN4_PLE_IM2COL=1`; profiler metadata includes `src0=f16_dot4;m=1;variant=cached`.
This restores the reference, not a proof of the first divergent op. The first row already differed for
both other arms (max absolute delta 1.392883 and 1.247470). At step 1, 5236 became 11861 in both.

`ple-replay` matched all 127,139,840 bytes of `tp42-capture/logs/wallref/rows.bin` (tb4, SHA-256
`7c63ba94f80744b3905b90f065caac117389527b7d4b8068a09f4818a0b01fdf`). `ra16` supplies the tb16
manifest, not another logit file. This is not same-build A0 evidence. Local archive:
`.codescout/measurements/q4r-ple-8d264ae8b0/` (stderr SHA-256 prefixes `77ca85ef23d6`, `7bc91ef7e5a9`,
`20d932080310` respectively). The following figures refer only to `ple-replay`.

- **Placement:** layers 0–24 fully resident, layer 25 IDs 0–203 on device, remaining triplets host.
  Ten host attention layers; 68 ring slots. Compute term 2,888,385,280 B; first chunk 128 B larger than
  mask-replay on each reserve. F16 src1 grew from 8 to 32 MiB (two allocations, zero in-op growth;
  `stderr:377061–64`). This blocks memory qualification, not evidence of a leak. Peak sampled VRAM
  30,694 MiB, host backing 27,554,300 KiB, recovered to 5,656,920 KiB. Arena release `:377074`.
- **Prompt:** 52 ring and 4 CPU layer-batches (the log's 18 CPU decisions include 14 from the one-token
  warmup), 216 windows, zero misses. Of 6,665,337,448 B H2D, 5,524,881,408 B
  staged weights (`moe-stream-plan.cpp:685`). All 4,959 staging timestamps failed on the unprofiled
  copy queue. Hybrid input D2H 752,287,744 B and output H2D 734,724,096 B. PLE input H2D 14,467,072 B.
  There were 156 ID refreshes, 312 reuses and three chained requests. The 100 resident gate-to-next
  windows (layers 0–24) covered 2,312.682 ms; their 1,689 batched dequants occupied 774.462 ms of
  device event unions. 3,429 GEMM completions do not price GEMM service. No kernel choice follows.
- **Decode:** 127 inputs after prefill; median 54.083 ms, p95 62.656 ms excluding the first four.
  Each had 75 device ID consumers and 45 chained requests. Indexer K H2D alone accounted for
  324,730,880 of 548,520,860 B H2D. Check indexer reuse and invalidation before optimizing ID copies.
  The CPU splits taking QSA masks accounted for 668.043 ms host compute intervals (PP: 476.817 ms).
- **Unresolved:** 934.761 ms host wait union across phases; 9,419.537 ms outside observed host spans,
  waits and submissions is not idle time. The join reconciles 326 duplicate event labels and separates
  42 unplaced recording labels. Device copy service is unknown. Retain static KV, no indexed-lease
  promotion, no inferred overlap win. Fix scratch accounting and obtain route evidence before scoring.

### What crosses for QSA pool scoring

The [indexer](../../../src/models/qwen4exp.cpp) gathers pooled keys on CPU, then uploads 128 FP32
values per padded pool per layer for scoring on SYCL. The [layout](../../../src/llama-memory-hybrid-idx.cpp)
reserves a sentinel: for this contiguous append, round `floor(fill/4) + 1` up to 64. Count each actual
`indexer_k` H2D leg once, not once for the scheduler edge and again for the copy.

| Phase | H2D edges | Padded pools per layer | H2D bytes | Of which padding | Host edge wall |
|---|---:|---|---:|---:|---:|
| PP | 40 | 192, 320, 448, 448 | 7,208,960 | 1,018,880 | 3.613 ms |
| TG | 1,270 | 25 steps at 448, 102 at 512 | 324,730,880 | 27,489,280 | 131.328 ms |

Decode uploads 58,055 complete pool rows per layer over 127 inputs. In an append-only model 441
pools already exist and 32 complete during decode. Counting each of the 473 once across ten layers
costs 2,421,760 B; **294,819,840 B** represent repeated logical rows. This is not evidence of stable
allocation identity, or measured savings. Sequence edits can change representatives and require
re-pooling. Retain raw-key writes and pooled-key scatters even when scoring looks redundant: later
steps may need them. Any reuse needs generation, stream, sequence and cache invalidation checks.

An unindexed D2H submission after each split's inputs and **before** compute matches the next CPU
split's prefetched query in size (144,670,720 B PP, 10,403,840 B TG). The separate mask D2H costs
39,700,480 B PP and 5,068,800 B TG. Neither is counted as avoided. Edge wall includes synchronization;
it is neither DMA time nor a prediction of speedup.

**Offline mask experiment, not a dispatch change.** With ungrouped fused `TOP_K_MASK`, four cells
per pool and 2,048 selected cells, at most 512 padded pools guarantees top-k picks every pool. For
finite pre-mask scores, visible pools pass the `> -inf` test and hidden pools fail it. Order cannot
change the union of disjoint valid cells and the tail. This argument does not cover ordered row lists,
nonfinite scores, aliases or invalid indices. The sufficient shape condition ends at fill 2,047, not
because the next token must diverge but because 512 real pools pad to 576.

A CPU graph compared `LIGHTNING_INDEXER → TOP_K → TOP_K_MASK` against identity picks with the
visibility mask, and an independent F16 cell union. At one and 512 tokens the masks matched byte for
byte through 512 padded pools and also with 512 real pools padded to 576. At **513 visible pools**
the shortcut kept four extra cells in one decode row. An injected NaN failed the mask-only score gate;
no NaN was sorted. These are synthetic cases, not evidence of device execution or model parity.
Local fixture and results: `.codescout/measurements/q4r-n3ih-5a908e2029/` (`SHA256SUMS` SHA-256
prefix `d275a9b58dc5`). Link `mask.cpp` against the CPU and base libraries only; `--unguarded` must
fail the 513-pool equality check and the normal invocation must pass.

### Why the PLE replay fails the scratch gate

At `8d264ae8b0`, [im2col](../../../src/models/qwen4exp.cpp#L1937) produces an F32 activation of shape
`[4, tokens, 8192, 1]`. The [batched DOT4 path](../../../ggml/src/ggml-sycl/ggml-sycl.cpp#L70154)
checks the full buffer before converting all planes to half. That is 65,536 B/token, **32 MiB** at 512
tokens. A one-plane estimate (4 KiB) describes the legacy serial loop, not this GEMM. Forcing
`GGML_SYCL_F16_SRC1_PLANE=1` could make DOT4 decline; it is not an equivalent fix.

The [inventory](../../../ggml/src/ggml-sycl/unified-cache.cpp#L37659) sizes dense quantized copies and
eligible BF16 rows, not this native F16 operand. The [RUNTIME sum](../../../ggml/src/ggml-sycl/unified-cache.cpp#L4314)
charges **970 MiB src0 + 8 MiB src1**. The teardown record shows **0 + 32 MiB** held, not 1,002 MiB
allocated. The [graph walk](../../../ggml/src/ggml-sycl/zone-sizing.hpp#L904) ensures the larger of plan
and demand. Thus zero in-op growth is compatible with two allocations. Neither a spill nor permanent
slack follows from these observations. The unused src0 reservation is not permission to borrow it.

Preserving the src0 guarantee and charging the whole activation would increase the pair by **24 MiB**.
That is not a measured expert loss. A candidate must account for the selected graph before placement,
retain the direct-convolution control, and prove the same 6,604 triplets, capacity and ordered routes.
The archived `group-plan.py --audit ple-replay/stderr` exits 2 on `above-plan scratch: mul-mat-dequant-f16-src1`.
Keep that refusal until the independent owner limits reconcile (`llama.cpp-woon`).

### Bounded PLE diagnostic

The `ple-replay` triplet pack reported just 1.2 MiB remaining. Instead of adding a 24 MiB claim,
`GGML_SYCL_F16_DOT4=tiled` changes the amount the operation needs. For 8,192 channels and 129–512
tokens, convert and multiply 2,048 channels at a time on the same in-order stream. Each batch writes
distinct output rows and reads all four terms of each dot. The last event covers all four batches.
At 512 tokens the activation is 8,388,608 B; at 230 it is 3,768,320 B. The graph still reserves at
least the plan. Other widths and decode keep the `capture` geometry. Roll back by selecting `capture`;
unset the variable to return to the default. The original archive remains unqualified.

`python3 -B tests/test-sycl-f16-src1-plane.py` exercises the graph walk and refusals before and after
submission. The model-free device gate uses two separate guarded B70 processes with the same binary,
`GGML_SYCL_GRAPH_MIN_NODES=1`, kernel and queue profiling, `GGML_SYCL_Q4R_PLACEMENT=1` and
`GGML_SYCL_ZERO_ALLOC_TRACE=1`. Leave `GGML_SYCL_F16_SRC1_PLANE` unset. First use `capture` with
`test-sycl-f16-dot4 --write-ple FILE`, then `tiled` with `--check-ple FILE`. Require byte equality,
33 vs 63 batched submissions, 85 explicit-precision control submissions in each and successful decode
replays on both bindings. Check the actual src1 capacity and `op_growths` in stderr. This fixture has
no model publication and cannot prove expert placement, ordered routes or a latency improvement.

### B70 device results, 2026-12-20 (diagnostics only)

On the recovered B70, `80ca062471` passed both model-free processes above. The guard was VALID before
accepting each output, with the same fixture and library hashes. The tiled arm matched all 124,210,600
bytes of capture output across 50 passes including both decode widths and replacement bindings. Each
of the four decode bindings replayed three times. Batched submissions increased from 33 to 63, with
85 explicit-precision controls in each arm.

| F16 src1 | capture | tiled |
|---|---:|---:|
| 8,192 channels, 230 tokens (bytes) | 15,073,280 | 3,768,320 |
| 8,192 channels, 512 tokens (bytes) | 33,554,432 | 8,388,608 |
| Peak demand and held capacity (MiB) | 32 | 8 |
| In-op growths | 0 | 0 |

The **24 MiB reduction is in activation scratch**, not total device memory. Both processes reported
`planned=0` and the same sampled 30,030 MiB peak VRAM. Recheck the 8 MiB published plan, 6,604 triplets,
1,048,576-token capacity, ordered expert IDs and exact logits with a model before promotion. No defaults
changed. This is not a clean-boot timing comparison.

`edf67ca827` adds `test-sycl-dnnl-decline-fallthrough --dot4` (CTest `test-sycl-f16-dot4-decline`),
with `GGML_SYCL_DISABLE_GRAPH=1` and `GGML_SYCL_F16_DOT4=tiled`. At 129 tokens the first execute
refusal fell through to 8,192 per-channel GEMMs and exact output. Refusals on executes 2, 3 and 4
returned `GGML_STATUS_FAILED` after 1, 2 and 3 submissions, respectively. The fixture checked no failed
output; the next graph on the same backend returned exact output. Peak src1 demand was 2,113,536 B.

Local evidence: `.codescout/measurements/woon-80ca062471/` (`SHA256SUMS` SHA-256 prefix `a8354ced9414`).
Run `sha256sum -c SHA256SUMS` and `python3 -B audit.py` there. The launch scripts record the original
scratch paths; do not run them from the archive.

At `36ddcb0cf6`, a guarded **model-free** `--check-ple` run with `GGML_SYCL_Q4R_PLACEMENT=1`
logged 40 direct submissions: five graphs each at 230 and 512 tokens, with four 2,048-channel tiles
per graph at offsets 0, 2048, 4096 and 6144. All 50 outputs matched and four decode bindings each
replayed three times. A returned event witnesses submission, not completion or graph replay. The
output comparison is separate evidence. Check `sha256sum -c SHA256SUMS` and `python3 -B verify.py tiled`
in `.codescout/measurements/q4r-dot4-36ddcb0cf6/` (`SHA256SUMS` SHA-256 prefix `91c57e87fbd9`).

### Tiled full-model check, not a speed comparison

At `cc46f6db33`, one guarded plain `test-fixed-prefix` replay with `GGML_SYCL_F16_DOT4=tiled`
kept the `ple-replay` graph controls and 1,048,576-token capacity. Both placement publications matched
all 30,720 role records: 6,604 device triplets, 68 ring slots and ten host KV layers. F16 src1 plan,
peak demand and capacity were all **8 MiB**, with one allocation and zero in-op growths. The prompt
still streamed 5,268 MiB (52 ring / 18 CPU decisions, 14 of the CPU ones from warmup). Peak sampled VRAM was 30,696 MiB.

All 128 greedy IDs and 31,784,960 FP32 logits matched the saved reference byte for byte. Diagnostic
rates were 336.97 PP t/s and 21.57 TG t/s (127 decode inputs). Plain replay did **not** record ordered
expert routes or per-tile events. Do not score this as a matched baseline, speedup or default change.
Local evidence: `.codescout/measurements/woon-model-cc46f6db33/` (`SHA256SUMS` SHA-256 prefix
`be9fbbcd89c1`); run `sha256sum -c SHA256SUMS` and `python3 -B audit.py` there with the reference
archives present.

### Bounded serial versus tiled DOT4: exact pair accepted

**Accepted 2026-12-22 (`llama.cpp-woon`).** At `8a4954236b`, one guarded `layers` run per arm gave a
serial reference and a tiled replay with identical bytes: `rows.bin` `d70bc14a0235` and ordered
`prompt-routes.bin` `8a74aeaeabdb` (SHA-256 prefixes). Projected to logits, all 128 predictions match
the archived plain control `7c63ba94f807`. The receipt checker first refused the evidence and was
corrected **after** both runs (`0c50efd2fc`, `d8c65011c1`): it now reads a record that landed inside a
log line and allows one UCX inotify notice on stdout. A separate review accepted those corrections.
The pair proves arithmetic and route parity for the private split policy. It is not a timing comparison
and changes no default. Local evidence: `.codescout/measurements/442z-layers-8a4954236b/`
(`SHA256SUMS.pair` prefix `9d9709d80f36`).

#### Earlier attempt at `1c122b28a7`: model-free pass, live reference failed

At `1c122b28a7`, the private model-free B70 pair matched all 219,152,384 output bytes (28 complete
outputs over 30 graphs per process). The 131,074 serial versus 66 tiled prompt submissions include
two deliberately interrupted prefixes. Each process held 8 MiB once without in-op growth. These
counts are not latency measurements. Local evidence: `.codescout/measurements/x5ms-1c122b28a7/`
(`SHA256SUMS` prefix `42f57e0dc48e`).

The new **serial** `layers` reference failed on prediction 3 against the historical plain logits.
Predictions 1 and 2 matched all 248,320 logits each and selected IDs 198 and 5236. The archive's
third argmax is 524. Both sides take the first maximum, so identical logits could not have produced
this rejection. The failed row was not written; its actual ID and differing bits are unknown.

Both placement frames matched at 1,048,576-token capacity, with 6,604 device expert triplets and ten
host KV layers. After warmup, the four prompt calls submitted 8,192 one-channel GEMMs each. The
8 MiB scratch allocation did not grow. These checks do not identify the source of the logit drift.
This attempt produced no accepted reference, tiled replay, route comparison or speed result.
Local failed evidence: `.codescout/measurements/woon-layers-1c122b28a7/` (`SHA256SUMS` prefix
`b57977670495`). Do not reuse the partial rows as a reference.

#### Prediction 3: the arithmetic changes in the passing control

Run `python3 -B docs/backend/data/qwen4-b70-drift.py .codescout/measurements` against the local archives.
The [offline audit](qwen4-b70-drift.py) checks input digests, not just file sizes. The rejected prompt
routes agree with `q4r-ple-8d264ae8b0/ple-replay` on 312 resident projection counts and 156 staged row
totals. These are aggregates, not ordered IDs or evidence for the cropped last layer.

The passing plain run switches from [direct warmup](../../../ggml/src/ggml-sycl/ggml-sycl.cpp#L136483)
to [per-node recording](../../../ggml/src/ggml-sycl/ggml-sycl.cpp#L124764). The latter bypasses the
adjacent-node fusions. Counts below are host submissions, **not** timed kernels or replay counts.

| Plain prediction | Newly recorded splits | MUL+ADD | RMS+MUL | ADD+RMS | Standalone RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 (input 198) | 0 | 40 | 153 | 1 | 60 |
| 3 (input 5236) | 41 | 0 | 0 | 0 | 214 |

After excluding copies/fills and expanding these three fusions, the two sequences match on all 2,609
profiler names and RMS shapes. This does not compare tensor values or unprofiled work. Ten 128x4
RMS+MUL calls appear again on prediction 28, immediately before [indexer query RoPE](../../../src/models/qwen4exp.cpp#L1129)
in splits 6, 16, …, 96 (layers 3, 7, …, 39). Ten more splits record on 29. The rejected `layers`
process never records. Its lifetime check totals exceed plain by 40, 143 and 1 respectively, consistent
with another direct decode minus those ten late warmups. A global fusion mask or a fixed step cutoff
would not reproduce this history. The audit also feeds this profile to the capture's
[split policy](../fixed-prefix.md#private-q4r-carrier-and-offline-review), with each key's life read from
its records: it predicts the counts above for predictions 2 and 3, the ten 128x4 RMS+MUL on 28 and ten
128x4 RMS on 29. The last two come from prediction 2's per-split inventories, not from those steps.

**Model-free B70 checks.** Build `test-q4r-shared-gate` explicitly. Under the normal lead-only GPU
protocol use `ONEAPI_DEVICE_SELECTOR=level_zero:0`, `GGML_SYCL_DISABLE_GRAPH=1`,
`GGML_SYCL_KERNEL_PROFILE=1`, `GGML_SYCL_QUEUE_PROFILING=1` and `ZES_ENABLE_SYSMAN=1`. The
[diagnostic](../../../tests/test-q4r-shared-gate.cpp) compares one graph with two separate submissions,
not actual graph replay. Both runs returned **1** for unequal bits; `VALID` describes host health only.

- No arguments (`lrfn-306433dbf6`, checksum-list prefix `e29f4b10f405`): the [shared gate](../../../src/models/qwen4exp.cpp#L1592)
  gave `a8000000` fused vs `00000000` separate on 1,024 cancellation lanes. All 1,024 controls matched.
  One fused, one multiply and one add were submitted. The extracted `k_mul_add_fused` compiled to `mad`
  with icpx 2026.2.1 and offline `ocloc -device bmg`, versus `mul` then `add` with `#pragma clang fp contract(off)`.
  Sources, flags and assembly: `nla0-ef4d793043` (`e630dba0be23`); use fresh scratch, not the archived paths.
- `--rms` (`2szo-7fd5d7bb1c`, `05922817b0ef`): [scalar fused reduction](../../../ggml/src/ggml-sycl/norm.cpp#L595)
  versus [aligned float4](../../../ggml/src/ggml-sycl/norm.cpp#L217) changed all four nonzero test lanes by
  two ULPs in each of RMS+MUL 2048x4, 128x4, 256x16 and ADD+RMS 2048x4. All one-hot rows matched.
  The profiler confirmed all four fusions and four separate RMS submissions.

**The first changed dispatch need not change the numbers.** Pass `--shard` with the first v1.2 Q8_0
GGUF to check just the 2,176-byte embedding row for token 5236. PLE begins at layer 1. Assuming the
[coalesced F32 gather](../../../ggml/src/ggml-sycl/getrows.cpp#L2082), [four repeated streams](../../../src/models/qwen4exp.cpp#L546),
1,024 work-items and the 32-lane XOR tree, both lower and upper bounds on the first RMS sum of squares
are `3e92dd6a` for both paths. This allows grouping and optional FP32 rounding inside each work-item;
it does not check `rsqrt`, gamma multiplication or the rejected device buffers. The next changed RMS
is 128x32 before `linear_attn_out-0` and depends on recurrent state. Neither synthetic counterexample
identifies the first live mismatch. The later accepted pair passed the exact history gate by keying each
callback-sliced split to the plain run's arithmetic, not by relaxing the gate.

The reduction difference is possible on **real retained inputs** too. The audit uses exact integer
squares and bounds every grouping within a lane, then applies the same FP32 XOR tree. On prediction
1's `l_last-17` channel 0, the scalar and float4 sums are `409bb457` and `409bb456`; on prediction
2's `l_last-12` channel 1 they are `40995f5a` and `40995f5b`. Each bound collapses to one value.
This compares two possible reductions of the same saved row, not observed divergences on those steps.

### Raw indexer pools: offline scheduler experiment only

**The switch `LLAMA_QWEN4_PACK_KPOOL` (both modes) was removed on 2026-12-23 (`llama.cpp-afvr`);
`LLAMA_QWEN4_KPOOL_CPU=1` replaces it: the same 30 copies removed, bit exact, no re-plan, the same step time. This
section and the packing rows below are history.**

`LLAMA_QWEN4_PACK_KPOOL=1` selected a single-sequence Qwen4Exp experiment with KQV offload. For up to 129 four-member pools of width 128, materialize the gathered FP32
keys before taking four strided views. Keep the original left-to-right additions and scale. Larger
regroups still reshape without copying. This experiment was **not** active in the model runs above.

`test-qwen4-kpool` pins the gather and reduction to opposite dummy backends. The real scheduler
replaces four input views with one dense input. At 129 pools the four views span 1,050,624 B in total
versus 264,192 B dense; at 58 pools, 468,992 versus 118,784 B. Applied to the 30 large and ten tail
crossings in the prompt trace, that projects **36,208,640 → 9,113,600 B**. At one pool the four inputs
still become one but both paths transfer 2,048 B. None of this changes expert staging.

The extra CONT can cost a device read and write even when no transfer is saved. At one pool the
isolated cold destination reservation grew from 2,560 to 4,096 B. After reserving 512 pools, the
129 → 1 → 130 → 58 sequence caused three scheduler replans versus zero with packing off, both with
and without a backend crossing, but no new buffer requests in this fixture. This does not prove the
full model fits. Check both graph shapes against planned chunk limits, actual placement, route and
logit equality, and measured PP and TG costs before considering promotion.

**Model check, 2026-12-23 (`llama.cpp-afvr`): packed logits differ from the accepted run; the packing is not the cause.** One Qwen4 load per arm
on the B70 at `31dae81e77`. With packing off the logits are byte-identical to the accepted run. With packing on they are
identical for predictions 0-25 and differ from 26 on, where the sequence reaches 1,792 tokens and the padded pool count
grows from 448 to 512. The cause is graph replay (`llama.cpp-vmox`, below). Packed decode was faster: 2.42 ms per step (paired median of
127 steps, 36.65 against 34.28 ms), and 2.88 ms on the 25 bit-identical decode steps. That is one pair, packing off first.
About 30 of 132 scheduler copies per step fall away, so a copy costs up to 80-96 us of wall whatever its size. Data:
`qwen4-b70-merged-31dae81e77.tsv`.

**Why the packed run differs (`llama.cpp-vmox`, 2026-12-23).** One B70 load per arm (`llama.cpp-afvr`): with packing the
logits are byte-identical to the plain run for 26 predictions and differ from the one with 1,792 tokens on (max abs 0.21
at that prediction, mean 0.03, growing to about 1.1 and 0.13). Host evidence, `test-qwen4-kpool`
(`check_decode_growth`: the real scheduler and allocator, a stand-in device, a worst-case reserve, the rebuild rule of
`llm_graph_input_kpool::can_reuse`, 40 decode steps after 1,766 tokens):

- Packing on and off give identical bytes at every step: scores, row lists, attention output and K caches, also with the
  compute buffers filled with noise before each step, with a device that runs only when synchronized, and with a device
  that reads the host buffer in place. The pooling arithmetic, the split order and the allocator lifetimes are not the
  cause.
- The plain graph never re-plans. The packed graph re-plans at its first decode graph and at the two rebuilds, 26 (pool
  count 448 to 512) and 27 (`n_kv` 1,792 to 2,048). The device log agrees: the packed run restarts its segment
  record and replay at tokens 25 to 28 (ready-event queries 391, 608, 958, 420), the plain run barely (0, 6, 16, 8).
- Below 2,048 tokens `indexer_top_k` keeps every complete pool (512 pools), so each step attends to every cell, and the
  value of a pooled key decides nothing: a NaN key scores 0 (the ReLU of the indexer), only the mask drops a pool. No
  pooled key, however wrong, can change the logits of these steps on the host tier layers. The logits changed through
  something the re-plan moved, not through the packed data.
- `LLAMA_QWEN4_KPOOL_CPU` (`llama.cpp-26ub`; on by default since 2026-12-24, `llama.cpp-9gah`, `=0` turns it off): on a
  layer whose key cache is host data, the cont, the three adds and the scale of the k-pool mean run on the CPU backend, so the scheduler copies
  one mean (128 x pools floats) instead of four strided views. Same nodes at every pool count: no decode re-plan.
  A device-KV layer ignores it. The default flip is for the compute buffer, not the step time. The host test pins the nine
  copies a layer against twelve and the bytes of the chain against the plain one. On the B70 its logits are byte-identical
  to the default with replay on and with replay off, and a step is 0.48 ms shorter (one quiet pair). Packing ends at the
  same step time: the 2.42 ms above came from a slow default load. See `qwen4-decode-edges.md`.
- `LLAMA_QWEN4_PACK_KPOOL=2` was the probe (removed with the rest): the plain reduction plus the dense copy that nothing reads. It re-planned like
  the packed graph (the host test pinned this) and had the plain bytes on the host.

Device result, three more B70 loads at `691572b2da`, 128 predictions each, same settings:

| packing | graph replay | logits |
|---|---|---|
| probe (`=2`) | on | identical to the packed run in all 128 rows; differ from the accepted run from 26 on |
| off | off (`GGML_SYCL_DISABLE_GRAPH=1`) | identical to the accepted run for 0 and 1, differ from 2 on (max abs 2.32) |
| on | off | identical to packing off with replay off in all 128 rows |

Packing is therefore bit-exact in these 128 rows. What moves the logits is which steps run direct and which run a
recorded graph: a split runs direct the first time and is replayed later, and the two do not round alike
(`llama.cpp-442z`: the direct run fuses MUL+ADD and RMS_NORM+MUL, the recording does not; the same effect on GPT-OSS is
`llama.cpp-wz1v`). A re-plan sends its steps through the direct run again. That the fusions are the whole difference on
this model is inferred, not measured here. Replay off moves the accepted run's logits further (2.32) than packing does
(1.58), so "byte-identical to the accepted run" also pins the replay history. Compare a change that re-plans against
its control with `GGML_SYCL_DISABLE_GRAPH=1` on both arms.

With replay off packing saved 1.79 ms per step (paired median, 79% of 127 steps; the last quarter 0.35), against 2.42
with replay on. One pair each, packing off first both times. Data: `qwen4-b70-vmox-691572b2da.tsv`.

**Prompt time follows host CPU load, not graph replay (`llama.cpp-e7kj`, 2026-12-23).** The two replay-off loads above ran
the prompt in 4,340 and 4,304 ms, five replay-on loads in 4,876 to 5,380. A second set at `6b47c83032`, one load per arm
and replay off first, does not repeat that:

| arm | prompt ms | host-tier splits ms | other splits ms | CPU expert compute ms | median decode step ms |
|---|---|---|---|---|---|
| replay off | 4,812 | 2,335 | 2,185 | 1,257 | 59.6 |
| default | 4,500 | 2,159 | 2,064 | 1,157 | 35.9 |
| `GGML_SYCL_NO_SEG_GRAPH=1` | 4,287 | 1,957 | 2,053 | 1,005 | 45.2 |

The prompt records no graph in any arm. The difference sits mostly in the four host-tier splits of each micro-batch and
moves with the CPU expert compute, while other processes used 1 to 7 cores. The replay-off arm alone took 4,340
ms at `691572b2da` and 4,812 ms at `6b47c83032`; the only product change between them removes an opt-in that was off. So
one prompt time on this host carries at least 470 ms of noise. Decode does need replay:
35.9 ms per step against 45 to 60 without it. The default arm's logits are byte-identical to the accepted run.

## Matched baseline and ranked ceilings (A2, `llama.cpp-31oy`)

One traced process, `ple-replay`, supplies every figure here. Its logits match the plain control and its
per-layer counts agree with the accepted pair's ordered routes (`qwen4-b70-drift.py`; aggregates, with
no proof for the cropped layer 39). The plain `cc46f6db33` rates above come from another process and are
**not** combined with it. Level-5 logging, queue profiling and event tracing were on, so host shares are
inflated by an unknown amount. Use the ranking to choose the next experiment, not to predict a speedup.

Cold startup 104.068 s. Peak sampled VRAM 30,694 MiB, host backing 27,554,300 KiB. The prompt spans
5,157.7 ms from its first split to its last. The table leaves out 183.7 ms before it and 59.7 ms between
the phases. The 127 decode graphs span 7,424.4 ms; the first two took 304.0 and 149.7 ms, the median of
the rest is 51.5 ms.

| Submitting thread, disjoint, ms | Prompt | Decode |
| --- | ---: | ---: |
| SYCL split compute: recorded waits | 538.7 | 48.8 |
| SYCL split compute: inside a submission | 851.8 | 1,020.7 |
| SYCL split compute: neither | 2,760.3 | 3,790.0 |
| CPU split compute (attention and indexer) | 492.3 | 715.6 |
| Split inputs, SYCL + CPU | 146.9 | 1,338.4 |
| Between splits | 1.8 | 65.4 |
| Between graphs (decode: 119.0 is waiting, mostly for logits) | 365.9 | 445.7 |
| **Wall** | **5,157.7** | **7,424.4** |

Concurrently, host expert jobs ran for 1,071.9 ms of the prompt and 914.8 ms of decode, all of the latter
inside SYCL split compute. Stamped device events cover 2,207.8 and 328.2 ms. **Those device figures are
lower bounds:** 4,959 staging copies and 1,626 decode events have no stamp, a oneDNN event marks completion
and not the primitive's whole service, and kernels in replayed graph segments (at least 5,018 replays) record
nothing. **Unresolved:** for about 2.0 s of the prompt and 4.7 s of decode the trace records no wait,
submission, device event or expert job. The clock join uses one offset per graph; the offsets drift by
0.6 ms over the run, and a 20 us shift moves the decode figure by about 0.1 s.

| Layers | KV attention | Experts on device | Prompt executor | Decode experts |
| --- | --- | ---: | --- | --- |
| 0–24 | 3, 7, 11, 15, 19, 23 only: host KV, CPU | 256 each | Device, resident | Device |
| 25 | None | 204 | Device + CPU, 4 batches | Device + CPU |
| 26–38 | 27, 31, 35 only: host KV, CPU | 0 | Staged prefix + CPU suffix, 52 batches | CPU |
| 39 | Host KV, CPU | 0 | One row after the crop, CPU | CPU |

The other layers are recurrent. The placement log and the executor agree: 6,604 resident triplets, and
5,268 MiB staged only in layers 26–38. PLE runs at layer 1; its 14,467,072 B of input are in the
transfer census.

**Candidate ceilings.** Each is wall during which the activity could have run, as if it became free and
nothing replaced it. **Do not add them.** Where stamps are missing, the ceiling is the SYCL split compute of
the layers that contain the work, measured between ID refreshes. The three prompt layer groups are disjoint.
These region figures omit up to ~27 ms (H) and ~19 ms (G2) of waits and staging submissions that fall
outside SYCL split compute or outside the region.

| Candidate | Prompt, ms (share) | Decode, ms (share) | Next step |
| --- | ---: | ---: | --- |
| D1/D2: SYCL split compute outside recorded waits | n/a | 4,810.6 (64.8%) | First for decode. Includes the expert jobs, so not dispatch alone. D1 must split it without this tracing |
| G2: layers 0–24, resident experts | 1,932.2 (37.5%) | Not separable; stamped id-GEMV 220.2 | Batched dequant is the only priced stage, 774.5 in these layers. G1 left GEMM service unknown and admitted no kernel, so price GEMM first. Layer 25's resident experts are in its own row |
| H1–H5: layers 26–38, host experts | 1,823.6 (35.4%) | Out of scope | Proceed. At least 1,504.2 of the prompt has jobs, staged dots, stage kernels and submissions or joins, layer 25 included |
| Layer 25, mixed experts | 297.0 (5.8%) | Inside D | Split between G2 (204 resident experts; stamped dequant 19.2, GEMM 8.4) and host-expert work (jobs 34.3). No unit prices the whole layer: 74 ms per batch, against 35 for a hybrid layer and 19 for a resident one (`llama.cpp-zdj5`) |
| K1/K2: CPU splits, split inputs and gaps | 641.0 (12.4%) | 2,119.3 (28.5%) | Proceed to the bound. The prompt clears K1's 10% bar only before charging GPU attention and displaced experts |
| C1/C2: split inputs, contained in K | 146.9 (2.8%) | 1,338.4 (18.0%) | Decode only. Last reader and completion proof per input: [qwen4-split-input-last-reader.md](qwen4-split-input-last-reader.md) |
| H6 and other work between graphs | 365.9 (7.1%) | 445.7 (6.0%) | Design only. PLE gathering is not separated from graph setup or output handling |
| R2/R3: expert-ID snapshot waits | 293.3 (5.7%) | 0 recorded | Closed negative, see [below](#why-the-resident-route-stays-on-the-host-r2-llamacpp-0kjv) |
| R4: ID reuse | One refresh per layer-batch already | No recorded wait | Expect no change |

- **Decode waits are small; whether decode blocks is not settled.** The submitting thread recorded 607.8 ms
  of waits. Work it never waits for cannot shorten the wall by becoming faster, but this trace cannot exclude
  blocking inside long submissions (about 0.1 s end together with their own kernel) or behind the 593.1 ms
  in which only an expert job was recorded. The [D1 census](qwen4-b70-split-sweep.md#the-decode-census-d1) did not
  settle it: the thread slept 345.4 ms on expert jobs, and 5,500 of 5,721 jobs were unfinished when it queued their
  join, but it runs ahead of the device, so that is an upper bound. Settle it before any decode kernel work.
- **Layers with host experts take twice as long in decode.** SYCL split compute is 71.0 ms per layer over
  layers 0–22 and 153 ms over the all-host layers 27–38, across the 127 steps. That includes the expert jobs.
- **No better CPU/GPU split than 67% was found for layers 26–38.** The trace could not tell, because every archived layer-batch
  sits at that boundary ([split oracle](qwen4-b70-split-oracle.md)). `llama.cpp-csxv` varied it inside one prompt:
  50% and 80% are both slower, and no modelled boundary gains more than the fit's error
  ([split sweep](qwen4-b70-split-sweep.md)). H2, H3 and H5 are not admitted.
- No candidate is a measured gain, and none changes a default.

### What device KV would displace (K2, `llama.cpp-llci`)

[`qwen4-kv-triplet-loss.py`](qwen4-kv-triplet-loss.py) replays this in whole 3,342,336 B triplets, with
[its output](qwen4-kv-triplet-loss.txt). It charges displacement only. GPU attention time is **not** in it, so
none of these rows is a win.

| Device KV, ten attention layers unless stated | Triplets lost | CPU expert rate that repays the loss |
| --- | ---: | --- |
| Fills 512–1,792, the KV itself taking the 85.9 MiB shown free for KV | 0 | None needed (see the limit below) |
| The same fills with no free room at all | 6–18 | About 0.27 GB/s in the prompt, 0.13 in decode |
| The same, plus 64 MiB of graph reserve per layer | up to 219 | About 3.0 GB/s in the prompt, 1.4 in decode |
| All 1,048,576 cells | About 8,000, of 6,604 resident | Does not fit |
| All cells on 1, 2 or 5 layers | 777–4,016 | About 106–110 GB/s in the prompt, above DDR peak; 49–50 in decode |

- **The 85.9 MiB is live free zone, not spare room.** Both logs of the 6,604-triplet placement print 85.9 MB free
  for KV. It is 72.25 MiB of window ring room (allocated at every prompt), 12.5 MiB of device KV charged at the
  planning `n_ctx` of 512 (not allocated at the full context), and the 1.2 MB triplet packing left
  (`llama.cpp-67su`, [memory design](../sycl-memory-design.md)). At 2,560 B per cell and layer, 85.9 MiB holds
  3,328 cells on all ten layers, which is the planner's own `-c 3328`.
- **The limit of the 0 rows.** They hold only when the KV itself takes that room at run time. KV has priority over
  the ring, so a KV above the 13.7 MiB that is not ring room takes ring slots: the prompt's ring reserve is then
  refused and only a loan can fund it. That cost is not in the table. A room the planner takes before it places
  experts (the decode KV room) gets none of this free figure: the pack pays for it, 62 triplets for 200 MiB in the
  `f69e79844f` run.
- **So displacement does not decide K4 for shallow fills.** GPU attention cost, any extra graph reserve, and a
  safe way back to host KV as the fill grows do. The Q8_0 rate stays unmeasured (`llama.cpp-073y`).
- Each layer is credited an equal share of the K1/K2 ceiling above, which is itself an upper bound.

### Why the resident route stays on the host (R2, `llama.cpp-0kjv`)

A route built on the device can reproduce the host's groups, padding, row map and scatter. `test-moe-pp-pack`
shows it on 157 layer-batches of the captured prompt (`MOE_PP_PACK_ROUTES=<prompt-routes.bin>`). It still does not
remove the wait, so R3 (`llama.cpp-0dip`) is **not admitted** and the host route stays.

- **oneDNN needs the group shapes on the host.** The 100 layer-batches of layers 0–24 have 100 different sets of
  shapes. One shape that fits any routing would compute 32.5 times the routed rows, against 3.7 times today.
- **Reading back counts instead of IDs saves bytes, not the wait.** It would copy 102,400 B instead of
  1,412,800 B over the prompt. Of the 293.3 ms, 234.2 ms fall in layers 0–24, over 100 refreshes. Layers 3, 7, 11,
  15, 19 and 23 follow host attention, which has already emptied the queue: their four refreshes take 0.3–0.7 ms
  in total. Most other layers take 8–16 ms for a copy of the same size. So the wait is mostly earlier device work
  finishing, and a smaller copy could save at most about 17 ms, 0.3% of the prompt.
- Experts with equal row counts can land in different slots than the host's `std::sort` gives them. Nothing on
  this path was run on a GPU, and nothing in production changed.

## Reproduce offline

Run [the calculator](qwen4-b70-roofline.py) from the repository root, with assertions enabled. The first
command requires only Python 3. The second independently checks the recorded route digest, crop sentinels,
per-row uniqueness, batch and placement counts and adjacent manifest n-grams. The third checks the separate
staging ledger digest, phase sizes, ring legs and QSA crossings if the private captures are available. The fourth
checks 15,310 small histogram cases, then joins the archived hybrid decisions, role counts and replies.
The fifth prints the A2 partition, ceilings and all 40 layers; it refuses any other archive.

```sh
python3 docs/backend/data/qwen4-b70-roofline.py
python3 docs/backend/data/qwen4-b70-roofline.py --routes /Apps/llama.cpp/.codescout/measurements/tp42-fayu/probe/prompt-routes.bin
python3 docs/backend/data/qwen4-b70-roofline.py --transfers /Apps/llama.cpp/.codescout/measurements/q4r-ple-8d264ae8b0/ple-replay/transfers.json
python3 docs/backend/data/qwen4-b70-prefix.py /Apps/llama.cpp/.codescout/measurements/q4r-ple-8d264ae8b0/ple-replay
python3 docs/backend/data/qwen4-b70-baseline.py /Apps/llama.cpp/.codescout/measurements/q4r-ple-8d264ae8b0/ple-replay
```

Local sources under `.codescout/measurements/` (SHA-256 prefixes): `tp42-a16n/logs/ple.err` (`18f44feb7f3a`,
GGUF fields 7–45, vocabulary, 912 tensors: 554 Q8_0, 335 F32, 22 BF16, one F16); `tp42-ra16/logs/grouped.err`
(`c140a649163d`, skipped tensor sizes, shape/type diagnostics, placement lines 332–345 and cache shapes);
`tp42-fayu/probe/manifest.json` (`5d80c4e1789f`) and `tp42-ra16/logs/grouped/manifest.json` (`9695f282b0cb`).
The calculator does not execute a model or measure throughput.
