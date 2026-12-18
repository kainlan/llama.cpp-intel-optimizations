# Qwen B70 qualification, 2026-12-18 (tp42)

**Hold both fast paths off.** The counts below are single diagnostic observations, not release baselines.
See the [plan](../../plans/2026-12-18-sycl-qwen-critical-path.md) and its serialized guard protocol.
The candidate was built in the integration tree before commit (binary banner e8a418d841, not a clean build of that ref).
Runtime sources match 9665c0bb25 except the trace-only local `line` renamed `index_line` for a mutation test.
IntelLLVM 2026.2, driver 26.44.40734.11. B70 0000:04:00.0, B50 0000:09:00.0.

## Single operation and replay (lxv6)

B70, `test-sycl-f16-dot4`, graph minimum one node, queue profiling and raw kernel profiler enabled.
At 8192 and 10240 channels the legacy path took 22.92 and 28.64 ms on pass 5. The first candidate
collapsed 38,154 channel GEMMs to 14 recorded or direct submissions plus 85 explicit-precision control
GEMMs. It passed the original input-change fixture, **but failed** a subsequent same-shape rebind:
pass 1 replayed once, output 0 rather than -3.61584216. The corrected whole-graph key mixes the three
addresses, backing identities and available handle generations. The final replacement fixture kept the old
buffers alive and changed the weight signs. Both widths and both bindings replayed three times each;
35 numerical rows passed. Four of 18 dot submissions lacked valid timestamps; do not count them as zero.
Final pass 5 on fresh bindings: 38.7 / 38.6 microseconds, host clock around graph compute only.
The experimental switch adds a graph key walk; this is not a free optimization on unrelated graphs.

B70 `test-moe-pp-batched-dequant --types q8_0` passed unset and with
`GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1` (r1sd). Executor changed from 0 to 32 batched matrices;
no unplanned scratch reported. Zero mismatches at 1/127/128/129 experts for 160x96, 96x160 and 32x9,
plus mixed-layout fallback. These are not prompt wall-time results.

## Qwen4 v1.2 Q8_0 (u38q and lxv6)

`llama-completion` with the placement plan's Q4 shard and `scripts/sycl-moe-exec-prompts/code-2k.txt`,
`-n 64 --seed 42 --temp 0 -no-cnv --no-display-prompt`. 1766 input tokens, ubatch 512. No SOA switch.
The first two arms are the pre-integration dot prototype **disabled**. Last arm is the integrated build with
`GGML_SYCL_F16_DOT4=1`, including the KV inventory fix. Each guard VALID, inner and outer 0.

| Arm | Device triplets | Compute MiB | Ring / CPU layer-batches | PP t/s | Timed steps | TG t/s | Peak sampled host backing GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default 1048576 | 6604 | 2754.6 | 0 / 70 | 192.85 | 63 | 14.49 | 24.53 |
| Side control `-c 3328` | 7539 | 528.6 | 30 / 20 | 291.35 | 36 | 14.22 | 23.82 |
| Integrated default + dot | 6604 | 2754.6 | 0 / 70 | 211.31 | 63 | 24.61 | 22.57 |

The small context changed the very first visible byte, reached EOG, and streamed 15982 MiB in 504 windows
with no misses. It cannot price device attention independently. The default-context outputs first differed
at byte 105 (1-based), despite equal length in steps. Neither comparison earns a speedup claim. The first
control also overlapped a host test compilation during load. Respectively, exact stdout SHA-256:

```
f952b0b1483c61d93af71cbe7411a190ea230b71453892816ea77f25efe560dc
052604d9d63ecabc6dadd3745faa9941eba02d437f4cc8199286bb7310c0b443
0689c3ff59b7ce6bd1612c13a10e0d80208469ac1d970fce9502724773abaec2
```

Both full contexts demoted 10 layers, 25600 MiB KV plus 60 MiB planner margin. Incremental context-room
estimates previously changed from 27634.5 to 25587.5 MiB and now agree at 25587.5. The integrated
verbose Q4 placement reported 25660.0 MiB of host-tier KV in both passes. This corrects a phantom slot,
not a measured RAM saving. Do not switch host KV to on-fault locking: see the
[mixed-owner counterexample](../../design/sycl-kv-commits-with-fill.md).

## Matched B70 fixed prefix (lxv6, r1sd)

`test-fixed-prefix` in [plain mode](../fixed-prefix.md), same binary, shard, code-2k input and flags
as above except `-n 48 -v`. Raw greedy reference then two independent replays. `GGML_SYCL_ZERO_ALLOC_TRACE=1`
and `GGML_SYCL_MOE_EXEC_TRACE=1` throughout. No callback, spread or swap. Context 1048576, 4/4 threads,
batch 2048, ubatch 512, warmup on. Each arm had 6604 device triplets, 10 demotions, 0 ring / 70 CPU,
no EOG, guard VALID and both exits 0. Sampled backing peaks 23.33 / 22.67 / 22.79 GiB.

| Only switch | First logit delta | Greedy disagreements (zero-based) | PP expert matrices / batched |
| --- | --- | --- | ---: |
| Neither | reference | reference | 53739 / 0 |
| `GGML_SYCL_F16_DOT4=1` | prediction 0, max 1.178390, RMS 0.229357 | 26, 37 | 53778 / 0 |
| `GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1` | none, all 48 x 248320 FP32 values byte-identical | none | 53739 / 53739 |

DOT4: at input position 1791 the reference ranks 7734 then 5236 (19.98147 vs 19.85666); the replay
ranks 5236 then 7734 (20.09908 vs 19.92766). Max/RMS logit delta 0.749175 / 0.137838. The first
observable PP executor count difference is already at block 17 gate in the first full micro-batch
(181 vs 183 experts). This does not identify the first changed route or the first divergent layer.
SOA: all 312 post-warmup executor rows matched by tensor, expert counts, staging, arm, misses and
GEMM groups (2163 total groups). No staged traffic or misses. These are matrix counts, not measured
launch counts. No untraced comparison or staged full-model proof. Keep both opt-in.

SHA-256 for reproducing the comparison:

```
30a9430524da628c979d9a8d2b03d18625e420901af116ea89e630e040b606c6  code-2k.txt
dbc656b7427c9c65ecbf3795840752a23a1a5be1ce31e96b3d174e384da526be  test-fixed-prefix
a4df912582fb1b3c3776be158d7d7a851ae6d6b356a5f653b4331383520f2886  libggml-sycl.so
bebdf8045d18792cb746aba97bcb151feb6964a64e29288ffb12de2b6d6e2f9f  reference and SOA rows.bin
6d773433b55e50afda44d33e7358eb45f9140a614045ec6baba78d3683d7ed42  DOT4 rows.bin
```

### Prompt ring (k8nb)

The first graph sees no host weights, not an unsupported layout. On the reference, warmup is ubatch 1.
For the first T=512 batch (ubatch 2), graph 52 prepares at layer 0 with 9 registered roles from layers
0..2, none of the 45 host roles (25..39) visible, despite 75759616 bytes planned. Graph 82 accepts all
6 visible host roles (25..26), then 87/92/97 each accept 12, but `prepare=0` at layer 25 and thereafter.
Layer 25 is priced at 13586 us CPU vs 9158 us ring, yet reports `ring-unavailable`. The tail at T=230
prefers CPU (6379 vs 8581 us). A safe late claim is separate work (gtjq); do not cache graph pointers
or reclaim this room based solely on the initial split.

### PP allocation checks (fvtb)

Each arm logged 153 observations at +80.0 MiB then 51 at +80.1, not 204 allocations. First two
snapshots: baseline 3287927808 bytes. RUNTIME `mul-mat-dequant-f16-src1` replaces ID 138680 (8 MiB)
with 139484 (32 MiB), **+24 MiB**. ONEDNN **+56 MiB** unregistered residual, equal in size to the
planned 48+8 MiB scratch pair, not proof of ownership. KV and SCRATCH deltas zero. The final 0.1 MiB
increment is outside the two samples. Zero reported SCRATCH misses do not clear the allocation gate.

## Qwen3.8 Shift, B70 (vvsb, 2ujm)

New staging diagnostic, **not** a performance comparison. Same Shift prompt hash and Q38 IQ4_NL
shards as in the plan, `llama-completion -n 16 --seed 42 --temp 0 -no-cnv --no-display-prompt -v`.
`GGML_SYCL_` options `MOE_SPREAD_PLACEMENT=1 MOE_SWAP=1 QUEUE_PROFILING=1 MOE_EXEC_TRACE=2
ZERO_ALLOC_TRACE=1 OP_TIMEOUT_MS=180000`. Neither fast path. Default context, 1816 inputs, 15 decode
steps, 4682 initial device triplets, all 12 KV layers on device. Guard VALID, both exits 0, peak sampled
backing 74.13 GiB, 3.58 GiB five seconds after exit. No B50 Qwen3.8 run.

188 ring / 47 CPU layer-batches, 2784 windows, 136365 copies (125673984000 bytes), zero misses.
All 2784 copy-end marks preceded their pre-barrier compute marks by at least 1.76 ms. No positive
exposure at the measured barrier; no positive reader waits among 2782 valid measurements. The 188
`exposed` first windows identify scheduling position, not measured delay. Host resolve summed to 283 ms,
enqueue to 2074 ms, window submission to 2736 ms. These overlap; do not sum or infer a wall saving.
The barrier is after window setup and deferred resolution, so the measurement cannot rule out a late
host submission. No evidence for more regions. No coalescing without owner and lifetime proof.

Four +100.1 MiB checks. First two agree: 104927488 bytes = RUNTIME 10 to 40 MiB for
`mul-mat-dequant-f16-src1` (+30 MiB), ONEDNN registered `onednn_scratchpad` (+69760 bytes)
and ONEDNN residual (+70 MiB, matching the planned 60+10 MiB pair in size). Direct arena allocations
in `unified-cache.cpp` bypass the handle registry for this pair. This does not identify the residual
by address, explain the separate short-prompt +87.3 MiB or authorize disabling the check.

## Controls and limits

B50 Mistral counted to ten and GPT-OSS returned one exact answer line using embedded template, medium effort,
budget zero. Both switches enabled. Single `llama-bench -p 512 -n 128 -fa 1 -r 1 -v` observations:
B50 GPT-OSS 896.46 / 40.94; B70 Mistral 3366.48 / 111.20, **post-throttle 1, excluded**.
Reported free memory 14241 / 29888 MiB. Not a paired release gate. No repeated benchmark loads.

VTune 2026.7 synthetic B70 xpu-offload: explicit 64 MiB mapping, one transfer per direction and two
`VtuneSmokeIncrement` instances verified by the offline checker. No retry of the failed Qwen Pin mapping.
