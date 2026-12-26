# Qwen qualification after the first B70 experiments

Follow-up to [the first diagnostics](qwen-tp42-b70.md) under the
[Dec 18 experiment contract](../../plans/2026-12-18-sycl-qwen-critical-path.md). A numerical
mismatch excludes the pair from latency scoring. Opt-in switches are not production defaults.

## Cross-card Qwen4 (yky5): different predictions

Same 44fac3038b binary, model and greedy input on B70 then B50, with one load per card.
Used the [plain fixed-prefix protocol](../fixed-prefix.md) with neither optimization, spread nor swap
enabled. 4065 tokens of `lazy-reclaim/deep-prompt.txt`, 64 predictions (no EOG), context 1048576,
batch 2048, ubatch 512. Both guards VALID, inner and outer exits zero. Both demoted 10 KV layers,
but placement differed:

| Card | Device triplets | Ring / CPU layer-batches | Peak sampled host backing GiB |
| --- | ---: | ---: | ---: |
| B70 | 6604 | 0 / 126 | 23.71 |
| B50 | 1695 | 0 / 297 | 40.50 |

The B50 was fed the B70's token IDs even after a disagreement. Logits first differed on prediction 0
(max absolute delta 3.157647, RMS 0.880716). The top token changed at zero-based steps 2, 4, 7, 16,
21, 36, 37 and 58. At the first flip (last input position 4066) B70 ranked 2497 over 22098,
15.10805 vs 14.59737; B50 ranked 1835 over 2497, 14.64533 vs 14.58080. This is not a matched
placement and plain mode does not localize a layer. Do not infer a card defect or score speed.

SHA-256:

```
2a541a51c4e4884e5975f690583bb5f66e23d8f6de7da4620c0f881097eaaa44  deep-prompt.txt
dbc656b7427c9c65ecbf3795840752a23a1a5be1ce31e96b3d174e384da526be  test-fixed-prefix
a4df912582fb1b3c3776be158d7d7a851ae6d6b356a5f653b4331383520f2886  libggml-sycl.so
7c0570bebfe53bdd130a2b1fd13ac6357c6e0c47c4af061f4ca3ed36e74826c6  B70 rows.bin
1792f14326883ba9adb1a26db0276d46c78bba9b76dccefd4fe207b3f1b8c84a  B50 rows.bin
```

## Qwen3.8 IQ4_NL: first divergence (9ob1)

B70, same deep input and 44fac3038b backend, f67459e2b6 probe, `layers` on both arms.
Default context 262144, batch 2048, ubatch 512, four threads, warmup on, 4065 input tokens,
296 predictions to reference EOG (cap 640). No swap. Both VALID, exits zero; comparison exit 1.

| Placement | Device triplets | Ring / CPU layer-batches | Peak sampled backing GiB | Startup s | First logits s | 32 / 128 predictions s | Later median / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 4661 | 0 / 342 | 66.25 | 295.713 | 34.929 | 39.133 / 49.153 | 100.823 / 115.446 |
| Spread | 4682 | 8 / 415 | 76.63 | 298.924 | 38.777 | 43.299 / 54.787 | 119.777 / 141.308 |

These are instrumented diagnostics, not speed evidence. Spread reported failed segmented
recording and per-op fallback. No 512 sample. The prompt's first rank change in token-major
order swaps 339 and 252 at position 0, layer 14. The first set change is layer 40 at the
same position: 4 becomes 270. On the last input (4064), residuals first differ at layer 1
(max 2.42e-5, RMS 4.66e-6), ranking at layer 8 and set at layer 16 (28 becomes 272).
The first logit row differs by max 1.06246, RMS 0.20639, yet both predict 271. Only steps
140 and 201 disagree on argmax. At 140 (input 4204), default chooses 1037 over 28999
(19.61251 vs 19.55232); spread reverses them (19.69135 vs 19.40966). A first observed
residual is not proof of the responsible kernel. Both runs retained all 7665 MiB of device
KV room; the 12352 MiB host headroom on spread is reserved even with swap disabled.

## Past-only swap simulation (idor)

`python3 scripts/replay-sycl-moe-swap.py HIST38 --spread-slots 4682 --triplet-bytes 2764800
--prompt-gate 1.85 --period 16 --cap 16 --startup-cap 96` on the **default reference** routes,
not the divergent candidate. Use the final spread plan's 26 x 98 and 22 x 97 slots for all
policies, and the earlier Shift K as a model input. Each triplet carries 2764800 payload
bytes; pinned capacity charges 2766336. Skip 4063 cropped final-layer rows. Prediction 0
is prefill, not a decode; 295 actual decode steps. Host jobs count layer-steps with a miss.

| Policy | Hits at 32 / 128 / 295 | Host jobs at 32 / 128 / 295 | Startup evictions | Final evictions / admits | Peak transient payload MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| No moves | 3129 / 12818 / 29357 | 1536 / 6144 / 14160 | 0 | 0 / 0 | 0 |
| Prompt then freeze | 6309 / 35613 / 86841 | 1491 / 5744 / 13058 | 3655 | 3655 / 3655 | 9637.2 |
| Capped | 3724 / 17887 / 48429 | 1536 / 6144 / 14146 | 96 | 384 / 384 | 253.1 |
| Current | 6437 / 40551 / 104127 | 1487 / 5233 / 11168 | 3634 | 7263 / 7263 | 9581.8 |

The cap eliminates only 14 of 14160 host jobs despite 19072 extra hits. Current eliminates
2992 at the expense of 7263 transfers each way. No migration completion, remap time, physical
peak or end-to-end benefit can be inferred from route replay. Keep swap off.

The driver now accepts `GGML_SYCL_MOE_SWAP_POLICY=current`, `freeze` or `capped` **only with**
`GGML_SYCL_MOE_SWAP=1`. Feeding these same counts and slot assignments to the C++ host driver
fixture reproduced all three rows at all three horizons, including startup and final moves,
with no pending admits. That test supplied one graph per decode step and successful fake
transactions with ample host room. Live periods count decode graphs, not tokens; splits,
room refusals, in-flight loans and placement eligibility can all change the outcome.
`freeze` and `capped` use cumulative prompt-route counters, re-armed by a prompt boundary,
not per-request state. Their startup pass does not retry room-trimmed pairs.

Sensitivity only: add `--pinned-triplet-bytes 2766336 --host-room-bytes 12952010752
--cost-us 116.17 116.17 394.08 0`. Assume both directions expose the full payload at
23.8 GB/s, and each remap costs the earlier [Shift](qwen38-native-profile-1ab0542510.txt)
18916 us / 48 transactions. These are not measured completion times on this prefix.
Charge trailing evictions but no future admissions. At 32 / 128 / 295 steps, break-even
microseconds saved per net eliminated host layer-job are 18889 / 2125 / 771 (freeze),
undefined / undefined / 7442 (cap), 17766 / 1323 / 583 (current). The cap removes no
net jobs through 128. The peak transient pinned claims are 10110958080 / 265568256 /
10052865024 bytes respectively. A smaller budget may invalidate these scenarios; the
simulator does not predict partial admissions or retries.

## Live Shift swap qualification (idor)

**Reject all three movement policies.** B70, Qwen3.8 IQ4_NL, [Shift input](../../plans/2026-12-18-sycl-qwen-critical-path.md#measurement-contract-and-limits),
1816 + 512, no EOG, `test-fixed-prefix` plain, `--seed 42 --temp 0 -no-cnv --no-display-prompt`.
One load per arm in table order, `MOE_SPREAD_PLACEMENT=1` throughout, `MOE_SWAP=1` only
on replay with the named `MOE_SWAP_POLICY` (all `GGML_SYCL_`). Each replay consumes the
static reference's next token, never its own guess. All used the same b0caf8de30 binaries:
probe SHA-256 `4c6c04dc75015f1a84ac42d7160e14bd77623287420c0a513a1915fb71a9e087`,
SYCL `e68c9d6f44d8a3c630724b72b1623803ed4e3a8a78f88ceaa117371d17f81e37`.
The source checkout advanced during the runs, not the executables. The same SYCL library
passed B70 Mistral through 10 and B50 GPT-OSS with exactly one matching answer line
(embedded template, medium reasoning effort, budget zero), both VALID with exits zero.

Default 262144 context, 2048 / 512 batch, four threads, warmup, 4682 initial device
triplets, 7665 MiB device KV room, 12352 MiB pinned headroom. All reported 188 ring / 47 CPU,
2784 windows and zero misses. All model exits zero and bench-guard VALID. The *outer*
wrapper exited zero except for current: editing the live wrapper broke its postflight
(exit 2). A separate locked preflight passed afterwards. No rerun, no timing score.

| Arm | First logit delta / first flip (zero based) | Flips | Peak backing GiB | Startup / first logits s | 32 / 128 / 512 s from prefill | Later median / p95 ms |
| --- | --- | ---: | ---: | --- | --- | --- |
| Static | reference | 0 | 75.24 | 191.172 / 10.160 | 13.262 / 20.295 / 49.667 | 71.918 / 86.255 |
| Capped | 3 / 72 | 9 | 73.45 | 194.555 / 9.977 | 13.051 / 19.973 / 48.146 | 69.487 / 81.939 |
| Freeze | 2 / 78 | 5 | 73.97 | 194.078 / 9.994 | 14.900 / 21.488 / 49.861 | 69.328 / 76.298 |
| Current | 2 / 72 | 5 | 74.10 | excluded | excluded | excluded |

Timings are diagnostic only, not speed comparisons. At prediction 72 capped chose 11069
instead of 466 (static margin 0.03057). At 78 freeze chose 15495 instead of 65794
(static margin 0.04149). Matching prompt logits do not establish post-migration parity.

| Policy | Prompt admits | Total evictions = admissions | Accepted transactions | Host copy submit / remap / whole transaction calls, ms |
| --- | ---: | ---: | ---: | --- |
| Capped | 96 | 592 | 64 | 80.593 / 2.182 / 201.683 |
| Freeze | 3624 | 3624 | 2 | 326.956 / 12.796 / 734.293 |
| Current (diagnostic only) | 3614 | 12852 | 256 | excluded |

Each moving arm reported 511 decode graphs, no busy or refused moves, zero open slots
and zero unsettled moves. These are published transactions, **not** device copy end
timestamps. The live cap admitted 96 + 31 x 16. Freeze made no periodic moves. Neither
policy fixes drift; do not infer a break-even horizon or host jobs saved from these runs.

### IQ4_NL migration versus arithmetic (`kcal`)

B70 private `test-moe-mixed-residency-q1-nvfp4 --iq4-migration`, `ae3731a181`,
VALID, both exits zero. The first fixture's admission correctly refused a slice of a
bulk allocation. The corrected fixture evicts expert 3 first to obtain a whole pinned
zone slice. It then reads 3/2 and 7/4 as identical weight and activation pairs on
opposite tiers, swaps 3 onto the device and 7 onto the host, and checks against the
**stationary destination twin's pre-swap output**. No diagnostic read drains the
queue between the swap and the first decode. Both named moves succeeded. The worker
used device-written input markers; 18 device and 18 host rows, none missing.

| Projection (K × M) | Unequal static CPU/card values | Max absolute difference | First / repeat residuals |
| --- | ---: | ---: | ---: |
| Gate (2560 × 640) | 1024 / 1280 | 3.815e-6 | 0 / 0 |
| Up (2560 × 640) | 1020 / 1280 | 4.768e-6 | 0 / 0 |
| Down (640 × 2560) | 3691 / 5120 | 1.907e-6 | 0 / 0 |

All results finite; published placement, consumed slots and AOS payload bytes matched.
Arithmetic can change the answer without a migration fault. This one-layer fixture
neither identifies every cause of full-model drift nor qualifies any moving policy.

## Isolated numerical and conversion tests

B70, integrated SYCL library SHA-256 `51e34041dba8e64d7fb93b768f03955bcdc1d12867c8f3e7752d0ff3b29afe94`.
`test-sycl-f16-dot4` with profiling, direct legacy `--write-reference`, direct `batched`
and graph-enabled `1` with `--check-reference`. All guards VALID. Only batched matched
legacy bit for bit across both bindings, both decode widths, T=7/230/512 and the explicit
precision control. 35 strided calls and 85 control calls vs 186330 legacy calls. Fifth pass
on replacement buffers took 105 / 114 us at 8192 / 10240 channels. Profiling skews the loop;
these are not application speedups. Mode `1` failed (exit 1) despite three replays per
binding: on the fifth pass with replacement buffers, 558 of 8192 and 718 of 10240
results differed bitwise. At index 0
it returned 1 instead of `0x1.000004p+0` on the first binding.

`test-moe-pp-batched-dequant --iq4-nl-bench` VALID, both exits zero. The existing grouped
converter passed CPU parity with guards, reversed pointer tables and offsets. Two observations
per route, ABBA, five groups each. For 68 experts and 222822400 scratch bytes, gate/up
2560x640 took 1.61–1.81 ms grouped vs 2.21–2.36 ms singly; down 640x2560 took 1.61–1.69
vs 2.21–2.24 ms. One launch instead of 68. The 96x3 tail took two launches for 129 experts.
No staging, GEMM or prompt wall time is included. Keep grouping enabled.

B70 Mistral counted through 10 and B50 GPT-OSS gave exactly one answer line with the embedded
template, medium effort and zero budget. Both guards VALID, all exits zero, DOT4 `batched`,
late claim and SOA enabled. Controls do not establish Qwen parity.

## Qwen4 B70, 1766 + 128, one untraced observation per arm

`test-fixed-prefix DIR REF plain` (`-` for the initial reference), same Q8_0 shard and
`-f scripts/sycl-moe-exec-prompts/code-2k.txt -n 128 --seed 42 --temp 0 -no-cnv --no-display-prompt`.
Default 1048576 context, ubatch 512. No spread or swap. Guard VALID, both exits 0 for each
process. Timings are host observations to logits, including capture I/O between predictions;
startup precedes the prompt and includes warmup, not a separately measured cold disk load.

| Only switch | Startup s | First logits s | Through 32 / 128 s, excluding startup | Later median / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| reference | 118.528 | 8.316 | 10.635 / 16.217 | 58.071 / 59.577 |
| `F16_DOT4=batched` | 122.828 | 8.337 | 10.629 / 16.243 | 58.579 / 59.982 |
| `MOE_PP_Q8_0_SOA_BATCHED=1` | 123.862 | 7.799 | 10.114 / 15.682 | 57.891 / 60.382 |
| `F16_DOT4=capture` (subsequent build) | 126.272 | 8.547 | 10.027 / 13.437 | 35.402 / 37.689 |

Switches have the `GGML_SYCL_` prefix. All four `rows.bin` files (128 x 248320 floats)
hash to `7c63ba94f80744b3905b90f065caac117389527b7d4b8068a09f4818a0b01fdf`.
SOA's one prompt observation is insufficient to separate drift. Direct batching alone did
not improve decode. Capture's 22.67 ms smaller later median is consistent with eliminating
the per-channel fan-out, but the startup-inclusive observation was 139.709 vs 134.745 s.
These are not interleaved release gates. No 512-step observation or default change.

`MOE_EXEC_LATE_CLAIM=1` alone streamed 42 layer-batches, 699 windows and 22079 MiB,
28 CPU, no misses. **Excluded:** logits differed from row 0. At step 98 (position 1863)
12771 over 884 (20.91437 vs 20.86098) reversed to 884 over 12771 (20.85840 vs
20.82972). This was the only argmax disagreement. Streaming coverage is not parity.

### Late claim: first streamed layer (oa1k)

B70, same prompt and placement, `test-fixed-prefix` at f0680d2608 in `prefill` mode,
`-n 2`, `GGML_SYCL_MOE_EXEC_TRACE=1` on both arms. Only the replay enabled late claim.
Both guards VALID, exits zero, full context, 6604 planned device triplets, ten host KV
layers, sampled backing peaks 21.26 / 21.77 GiB. The reference reported 0 ring / 70 CPU;
the replay reproduced 42 / 28, 699 windows, 22079 MiB streamed and zero misses. Neither
callback timing nor two matching greedy predictions qualify this route.

Of the first 512 rows, every residual through layer 24 matched. Ranked IDs matched through
layer 25. At layer 25, the first streamed layer, position 0 changed (max 0.00085449,
RMS 0.00010909). The default unranked layer-first pack (`unified-cache.cpp`,
`moe_spread_order_groups`) gives 6604 = 25 x 256 + 204 slots. Comparing each row's eight
IDs with that cut, **all 431 rows touching IDs 204–255 changed, and all 81 other rows
matched**. The first rank difference in layer order was layer 26 position 39, first set
change layer 26 position 90. The shorter CPU tail alone first showed residual drift at
layer 26. Initial logit delta max 0.20399, RMS 0.03236; comparison exit 1.

This localizes the change to the host-expert path, not the incoming router. Those paths
are not numerically equivalent: `cpu_expert_mul_mat_batched_run` quantizes activation rows
using the Q8_0 dot trait, while `try_pp_onednn_f16_batched` packs activations and dequantizes
weights to half. The split does not rule out a staging bug or prove which rounding operation
caused a particular difference. The common-arithmetic control below tests the copy hypothesis.

### Late claim: exchanged layer-25 triplets (fayu)

**Changing which experts took the ring did not change a single byte of first-batch
residuals.** Changing the host experts from CPU dot products to the GPU F16 executor did.
This distinguishes the two paths for this workload, not every possible placement or race.

B70, `dddc9fd004` with an isolated test patch (not a runtime option). In
`build_moe_triplet_groups`, immediately after the unranked layer-first sort and before
placement or materialization, exchange the 52 equal-charge triplets at ranks 0–51 and
204–255 of layer 25. Do not renumber experts, change weights or alter the router. Replay
`oa1k`'s 1766 + 2 reference manifest in `prefill` mode with trace and late claim enabled.
The final plan still had 6604 device triplets and 68 ring slots. Guard VALID, both exits 0,
peak sampled backing 21.44 GiB, 42 ring / 28 CPU, 699 windows, 22047 MiB, zero misses.

For each complete 512-row batch, compare the layer-25 route IDs against the deferred IDs
logged after dispatch in `try_pp_onednn_f16_batched`. Gate, up and down each reported the
exact active subset of 0–51, `arm=f16`, five windows and zero misses. Old counts below
apply the original 204–255 cut to **this replay's** routes, not to a second trace.

| Batch | Active IDs | Old / new staged IDs | Rows touching old / new IDs |
| --- | ---: | ---: | ---: |
| 0 | 147 | 33 / 27 | 431 / 493 |
| 1 | 152 | 33 / 33 | 431 / 500 |
| 2 | 164 | 40 / 36 | 418 / 504 |

`prefill.bin` covers batch 0 only: 39 layers × 512 rows × 8192 floats, 624 MiB. Its
SHA-256 matched the archived ring capture, not the CPU-split reference:
`bc6f59da70a16b4360ff60f5d625f504c6bece4873e054a4e418f4340912feaa`.
That includes all 431 rows previously different from the CPU split. No new synchronization
was added. `resolve_deferred_expert` takes the slot lease and ready event, the phase waits
on the device before dequant, `window_done` gates reuse behind those readers, and
`retain_expert_leases_until(done)` covers the dispatch through scatter.

The 230-row tail still selected CPU at layer 25, now with different placement. Whole-prompt
route and prediction files **did not** match the old ring capture, despite both greedy IDs
matching (198, 5236). Do not score this run or enable late claim. The outstanding parity
requirement is unchanged: match the CPU-split reference through 1766 + 128 without losing
actual staging. Testing only the transfers, or matching only greedy tokens, cannot do that.

### Staged Q8_0 dot: fixture parity did not predict model parity (fayu)

In an isolated diagnostic build on `dddc9fd004`, replace the deferred experts' FP16
path with a direct AOS dot before `window_done`. Quantize the original FP32 rows and
match the x86 Q8_0 eight-lane FMA and reduction order. Leave resident experts on oneDNN.
The non-DL build's `ggml_sycl_get_type_traits_cpu` calls `ggml_get_type_traits_cpu`,
not the portable baseline. The fixture used that same CPU table. Both B70 and B50
matched all 13,445 outputs at K/N 32/129, 512/2048 and 2048/512, including duplicate
row mappings, stride padding, zeros and rounding ties.

**Reject this build.** B70, same 1766 + 128 plain reference as above, late claim and the
experimental dot enabled, SYCL library SHA-256
`97b627dea44c5628181ad3319c6480fbe1a0ac2ef41f497761742340a63dada2`.
Guard VALID and both process exits zero; layer 25 gate reported 33 staged experts of 147,
42 ring layer-batches, 699 windows, zero misses. The comparator exited 1. Prediction 0
already differed (max 0.167195, RMS 0.034668), with greedy changes at 91, 98 and 99.
No speed claim. The fixture checks a small sample, not the packed outputs on the prompt.

**Paired readback.** A separate B70 `prefill` replay of `oa1k`'s 1766 + 2 manifest
(SYCL library `003e5d2968aa15f3a17bc4b141da1486d1a9d0de0893017482484fa1346df3f1`)
checked the first full batch before ring reuse. For every deferred expert, read the AOS slot
and packed output, quantize the original FP32 activation at the requested token and rank,
and compare each column against the CPU dot. These synchronous reads are diagnostic only.
Guard VALID, exits zero, peak sampled backing 22.10 GiB, 42 ring / 28 CPU, 699 windows,
zero misses. Both full-vocabulary logit rows matched the **rejected** plain dot run.

| Layer | Staged IDs per projection | Routed rows | Gate / up / down values checked | Mismatches |
| --- | ---: | ---: | ---: | ---: |
| 25 | 33 | 713 | 365056 / 365056 / 1460224 | 0 |
| 26 | 182 | 4096 | 2097152 / 2097152 / 8388608 | 0 |

The direct dots matched on those inputs, not necessarily on every layer. Against the
exchange capture, residuals through layer 24 and layer-25 ranked IDs still matched.
At layer 25, **19 of 81 resident-only rows now changed** (max 1.460314e-6), besides all
431 rows touching staged experts. The original ring and CPU split agreed on all 81.
The first dot version split oneDNN batches wherever a staged slot interrupted them.
Reconstructing layer 25 from the captured IDs with `moe_pp_pack_gemm_groups` and 34-expert
phases gives 32 resident GEMM submissions instead of 10 in batch 0. Of 114 active resident
experts, 111 changed padded row count or batch size. This identifies a second variable,
not proof of a particular oneDNN kernel's rounding behavior.

### Preserve the resident batches (fayu)

**B70 numerical pass, no prompt speed win.** Keep resident experts in their original
ID order before sorting by row count, pack them alone as in the CPU split, then append
one unpadded output range per staged expert. The scatter table covers both parts, but
only the resident groups go to oneDNN. For the three full 512-token batches, replaying
the captured layer-25 IDs through the host packer reproduced the split's padded row count
and batch size for all 114 / 119 / 124 active resident experts. The first gate reported
114 resident experts in seven row groups plus 33 staged. The paired readbacks were removed.

`GGML_SYCL_MOE_EXEC_LATE_CLAIM=1 GGML_SYCL_MOE_PP_Q8_0_STAGED_DOT=1`, otherwise the
same plain 1766 + 128 replay. SYCL library SHA-256
`6f4b6ba7debcc4210de9e121bb55c8ffc3137d767157f0cee2e5780c97931d52`. Guard VALID,
exits and comparator zero, peak sampled backing 22.11 GiB, context 1048576, 6604 device
triplets, 42 ring / 28 CPU, 699 windows, 22060 MiB, zero misses. All 31,784,960 floats
matched the reference byte for byte (`rows.bin` SHA-256 `7c63ba94` above). Plain mode
does not capture intermediate layers. This does not establish parity on other placements,
CPU dot implementations, devices or prompts.

First logits took 10.329 s versus the reference's 8.316 s; through 128 predictions,
18.766 s versus 16.217 s, excluding startup. These are separate observations, not an
interleaved benchmark. Keep both switches off by default. The direct dot recomputes
activation quantization for each output tile and submits one kernel per staged expert.
With neither switch set on the same library, Mistral B70 counted through 10 and GPT-OSS
B50 gave one exact `1, 2, 3, 4, 5` answer line (embedded template, medium effort, zero
budget). Both controls had VALID guards and zero exits.

### Four-row staged Q8_0 dot (4gjd)

**Model-free B70 isolation.** Replay the captured expert row counts, not the model:
6927 staged triplets over 42 layer-batches, 161966 rows per projection. Reuse 68 AOS
slots with generated weights and mapped activations. Time submission through queue
drain. Check each orientation against the x86 CPU traits on 453 rows before timing;
the timed loop reuses the output and does not check every routed value.

| Component | Gate + up (13854 calls) | Down (6927 calls) | Total seconds |
| --- | ---: | ---: | ---: |
| Original dot A | 2.135663 | 0.908864 | 3.044527 |
| Four-row B | 0.998317 | 0.526039 | 1.524356 |
| Four-row B | 0.998775 | 0.525905 | 1.524680 |
| Original dot A | 2.124316 | 0.910226 | 3.034542 |

The paired test cut dot time by 49.8%. A separate BCS copy control moved 23152361472
bytes in 0.923 s (0.071 s to submit), with zero staged H2D copies and a matching
readback. A pinned allocation **before** host-zone configuration took 2.193 s; it
is not a proxy for the ring's direct path. Neither component time can be added to
or subtracted from model wall time: copies can overlap compute.

The new tile shares a weight load across four rows and uses four subgroup lanes per
column. Each lane accumulates two CPU lanes in block order, then reduces at distances
4, 2 and 1. It still quantizes per column tile and launches once per staged expert.
No new global scratch or change to resident batches, readiness, region reuse or scatter.
`test-moe-pp-batched-dequant --q8-dot` matched 40335 CPU outputs on **each** of B70
and B50 (1 through 5 rows, three shapes, untouched output tails). The device guard
rejects missing subgroup 32, fewer than 256 work-items or insufficient local memory
(9 KiB at K=2048). Both fixtures and the component tests had VALID guards and zero exits.

**B70 replay: exact, no net prompt win.** `0b9b18656c`, SYCL library SHA-256
`6cb62327ed422482512543ac7cfea805260b46dec8fa8db0cb407de5293a90ea`, same late claim,
staged dot and plain 1766 + 128 settings. Context 1048576, 6604 device triplets, layer 25
first gate 33 staged / 114 resident in seven resident groups. 42 ring / 28 CPU layer-batches,
699 windows, 22060 MiB streamed, zero misses. Guard VALID, exits and comparator zero,
peak sampled backing 21.86 GiB. All 31784960 floats matched byte for byte (`7c63ba94` above).

Excluding startup, first logits took 10.810 s vs the archived reference's 8.316 s;
through 128 predictions, 22.366 vs 16.217 s. Later decode median was also higher
(78.111 vs 58.071 ms). These separate observations do not isolate the cause. Do not
promote either switch. With both off on this library, Mistral B70 counted through 10
and GPT-OSS B50 returned one exact `1, 2, 3, 4, 5` answer line (embedded template,
medium effort, zero budget). Both controls had VALID guards and zero exits.

### Prompt attribution on the exact staged path (xx5d)

`ea624d23d9`, library `244e0ff835afc937ee247ef9f6e5add60b5a7a394045e6f98a52ee73784a1a91`.
Both model-free cards matched all 40335 outputs with 15 timed dot events each. Same B70
plain replay as 4gjd plus queue profiling, raw kernel profile (final flush), `MOE_EXEC_TRACE=2`.
VALID guard, exits zero, peak backing 22.10 GiB. Same 42 ring / 28 CPU, 699 windows,
zero misses, byte-identical predictions and logits (`7c63ba94`). This is **not** a speed arm.
Startup 133.842 s, first logits 10.782 s, cumulative 32/128 13.847/20.510 s, later median/p95
69.150/74.838 ms. `--fixed-prefix` ledger: all 243434 raw records reconcile with aggregates;
368 graph-safe copies lack host anchors across the file. No interval crossed the prompt boundary.

| Prompt interval | Count | Seconds |
| --- | ---: | ---: |
| Device union, valid labels only | 120089 | 3.461 |
| Staged dot | 20763 | 1.568 |
| Resident Q8 dequant | 53739 | 1.295 |
| Resident GEMM | 3552 | 0.317 |
| FP16 gather / output scatter | 429 each | 0.012 / 0.023 |
| Host submit union, including failed device queries | 140852 | 2.449 |
| CPU island gather / setup / compute / scatter, including waits | 42 each | 0.012 / 0.015 / 0.283 / 0.037 |

Do not add rows. The staged reader takes the original FP32 input, not gathered halves;
removing even **all** gathers cannot recover seconds of measured gather time. The phase loop
submits readers, `window_done`, then resident GEMMs on the ordered stream; it does not run
independent resident and staged compute queues. Retain resident grouping for parity.

All 20763 failed prompt timestamps were `stage_window` copies (23132307456 bytes) on the
unprofiled copy queue. The separate 672 producer marker pairs span 920 ms in sum, not DMA
service times. No positive reader wait in 670 timed reuse checks. Each current copy end mark
preceded its consumer; the 672 consumer-to-ready intervals total 3.47 ms. **Zero reported
exposure does not exclude a delay before the consumer marker.**

Sort valid `moe.pp.*` device events by start. Place each ready marker in the gap before the
next event (672 distinct gaps, no reversed brackets). Of 685.055 ms between adjacent dots,
682.506 ms sits at 537 window boundaries, 679.492 ms before the consumer mark. Only 2.549 ms
is inside windows. At all 498 such boundaries with a next prefetch (same ubatch/layer, phase+1
or next role phase 0), its end marker precedes the **current** consumer by 208–1250 ns
(median 625 ns). The timing and compute queues can share hardware. Test the observer effect
before changing the prefetch schedule. Do not credit batching with these gaps.

The named device union covers only 32.1% of prompt wall. Other gaps include 2.510 s between
copies without node context and 1.231 s between unbatched `node_*` GEMMs. These are gaps in
labels, not proof of idleness. Neither switch qualifies for promotion.

### Two-region scheduling control (`1ivi`)

**Superseded by `d412` below.** These timings used a pinned runtime chunk before
host zones existed. That is not a production ring source. Neither the apparent
order benefit nor the negligible observer cost carried over to direct copies.

`test-moe-pp-batched-dequant --q8-windows` uses generated Q8_0 gate weights, not
model files. Each pass submits 32 windows of 32 copies (1,114,112 bytes each) and
32 dots per window, K=2048, N=512, 24 mapped rows. Three source sets rotate through
two device regions. Every refill waits for the previous readers of **its own** region.
Each pass poisons the output, drains the queues and checks all 12,582,912 floats
against the CPU traits. Timed wall excludes poison and readback. All checks passed,
all four guards VALID, inner and outer exits zero. No BCS queue profiling.

| Submission order | B70 profiled ms | B50 profiled ms | B70 unprofiled ms | B50 unprofiled ms |
| --- | ---: | ---: | ---: | ---: |
| Serial (also wait for current readers on device) | 181.993 / 188.549 | 217.166 / 222.900 | 180.245 / 181.337 | 209.245 / 210.427 |
| Early, no marks | 180.103 / 186.175 | 217.363 / 215.445 | 181.356 / 177.608 | 207.667 / 204.555 |
| Early, consumer marks | 180.378 / 183.490 | 215.026 / 218.209 | – | – |
| Early, consumer and producer marks | 180.682 / 184.378 | 216.472 / 217.417 | – | – |
| Late, no dependency on current readers | 132.204 / 128.464 | 140.678 / 138.468 | 117.763 / 115.404 | 114.056 / 112.066 |

One warmup then table order and its reverse. `GGML_SYCL_QUEUE_PROFILING=1` adds
consumer marks to serial and late too. On both cards the next copy end mark preceded
the current consumer in all 31 boundaries of both observed passes. Removing both sets
of marks did not rescue early submission. With `=0` there is no observer queue,
consumer mark or profiling read. Issuing the next copy **after submitting** the
current readers instead of before them reduced mean unprofiled wall versus early by
35.0% on B70 and 45.1% on B50. No host wait was added between windows.

This measures submission order with the old allocation, not the production ring.

### Direct-copy controls and mixed replay (`d412`)

On B70 both fixtures now require a pinned WEIGHT-zone owner and **zero** increase in
`staged_h2d` inside each timed pass. The old pinned allocation preceded zone setup;
`mem-ops.cpp::host_endpoint_owner_in_scope` rejects an owner without a host zone.
The uncorrected mixed run also had multi-second submission times. Exclude it.

`--q8-windows`, unprofiled, early 68.697 / 68.508 ms, late 68.886 / 68.638 ms,
serial 115.370 / 113.293 ms. With compute profiling, early with consumer marks
alone took 68.354 / 68.368 ms; adding the observer queue's producer marks raised
that to 112.898 / 112.942 ms. The sum of inter-window dot gaps went from
0.299 / 0.302 to 43.276 / 43.359 ms. Do not attribute `xx5d`'s marked gaps to
unobserved execution. BCS was never profiled. This does not invalidate `o8wr`'s
untraced observations, but it removes the fixture evidence for a causal order win.

`test-moe-pp-batched-dequant --q8-mixed PROMPT_ROUTES` uses the archived `fayu`
probe's `prompt-routes.bin` (SHA-256 `89c153b80d986b2c9269de10a4a5a74ff2313d430bc00f3bd2787283ce81493a`),
not the plain model replay. Three full 512-token batches, layers 25–38, layer 25
resident IDs 0–203. The capture gives 6927 staged experts and 161966 staged rows
per projection. Synthetic weights and exactly representable activations allow an
exact check of every routed result against the CPU batched kernel, including
resident SOA dequant and grouped FP16 GEMMs. Per layer-batch, run CPU, early,
late, late, early, CPU. Warm each mixed shape and the first all-host layer first.

| Unprofiled wall ms, sums of layer-batches | CPU split | Early | Late |
| --- | ---: | ---: | ---: |
| 39 all-host | 1199.106 / 1277.463 | 1564.527 / 1563.979 | 1563.472 / 1564.525 |
| 3 mixed | 30.690 / 34.573 | 52.957 / 53.027 | 53.119 / 53.066 |
| Total | 1229.796 / 1312.036 | 1617.484 / 1617.006 | 1616.591 / 1617.591 |

Each arm checked 528,482,304 floats, 699 windows including 27 without copies,
96 resident GEMM calls and 20,781 copies (zero copies in the CPU arm). Early
submission took 111.315 / 107.908 ms and late 107.330 / 105.369 ms, included in
wall. In a separate compute-profiled run without producer marks, staged dots
occupied 1473.2–1473.5 ms per arm. The 630 inter-window dot gaps within layer-batches
totalled 61.3–61.5 ms, including intervening resident work. All four direct controls
passed guards and exited zero, peak sampled backing below 10 GiB.

This is a compute and copy comparison, not model wall. CPU split runs host rows on
`CpuRowWorkers` with host inputs and outputs; the resident GPU work is common.
The replay excludes activation transport, gather/scatter, placement and graph work.
Each layer-batch drains before verification. No default change.

### Q8 activation packing control (`3umq`)

Same B70 mixed replay, early submission. Quantize each input block once per
projection, then read the packed blocks through work-group local memory or directly
in the four-lane dot. Include the pack kernel in wall. Inline 1616.554 / 1615.616 ms,
local 2337.115 / 2336.184 ms, direct 3086.615 / 3085.450 ms. A separate profiled
run put the dots alone at ~1473, ~2206 and ~2960 ms respectively. All arms passed
parity. Reject both variants; the extra launch alone does not explain the loss.

### Concurrent high-reuse experts (`ezg6`)

`test-moe-pp-batched-dequant --q8-split PROMPT_ROUTES` uses the same capture and
CPU oracle as `d412`, with queue profiling **off**. Resident groups stay on the
GPU. Sort only nonresident experts by descending routed rows, breaking ties by
expert ID. Stage whole experts up to the first prefix covering the target fraction
of nonresident rows in each layer-batch. Run the rest on CPU row workers. For the
serial control, join the same CPU job before submitting the GPU portion. Each
projection drains before the next. Run the table top to bottom then in reverse
within each layer-batch. The CPU and GPU labels refer only to nonresident work.

| B70 arm | GPU rows per projection | Weight copies, all projections | Wall ms |
| --- | ---: | ---: | ---: |
| CPU | 0 | 0 | 1386.305 / 1423.669 |
| Serial 67% | 109307 | 3936 | 1609.092 / 1629.961 |
| Concurrent 67% | 109307 | 3936 | 892.677 / 890.582 |
| Concurrent 72% | 117400 | 4599 | 947.266 / 943.406 |
| Concurrent 77% | 125335 | 5391 | 1012.678 / 1012.902 |
| Concurrent 82% | 133329 | 6375 | 1078.669 / 1077.746 |
| GPU | 161966 | 20781 | 1722.221 / 1719.992 |

The 67% arm reduced mean wall by 36.5% versus CPU and 44.9% versus identical
serial placement. It used 18.9% of the full GPU weight copies. The gain came
from the 39 all-host layer-batches (851.366 / 849.570 ms vs CPU 1353.809 /
1390.729); **the three mixed ones regressed** (41.311 / 41.012 vs CPU 32.496 /
32.940). The target is a measured candidate, not an optimum or a dispatch rule.

Unlike `--q8-mixed`, this includes a host job launch, full input D2H and one packed
output H2D per projection with CPU work. STAGING and WEIGHT are pinned zone owners;
no staged copies in either direction. All arms checked 528,482,304 device outputs,
96 resident GEMMs and the full row census. The original profiled `--q8-mixed`
regression check also passed (699 windows, 27 empty, ~1474 ms dots). Both B70
guards VALID, both exits zero, sampled backing below 12 GiB. Split executable
SHA-256 `8ac326df73bee7f7abf57a7afe729bbc842b49e08ee3e1fabd2dbaf0ddd07699`.

The inputs are synthetic, and sorting, task construction, resident input packing,
lease lookup and final scatter to token/rank order are outside wall. The production
CPU island joins after device submission and transfers runs, not this contiguous
suffix. This is not a model throughput result. No runtime policy changed.

### Charge the token/rank scatter (`6ev2`)

A separate B70 probe takes `ezg6` through token-major, rank-minor device output.
Keep layer 25's host rows on the CPU with the ordinary island plan in **every**
arm. On the other 39 layer-batches compare `moe_island_plan_build` runs with a
full input copy and contiguous CPU output suffix. The packed path scatters all
rows on device; the runs path scatters only GPU rows on device and returns CPU
rows directly to final offsets. Wall includes building the island plan where used,
rebinding CPU rows, uploading the inverse map and draining the device scatter.
Expert sorting, initial task construction and building the inverse map on host
remain outside wall. All arms used the same BCS queue, not the production stream.

| Nonresident assignment | Gather / return copies | Staged weights | Wall ms |
| --- | ---: | ---: | ---: |
| CPU runs | 2352 / 5754 | 0 | 1547.328 / 1560.933 |
| CPU packed | 2352 / 5754 | 0 | 1605.803 / 1556.312 |
| Concurrent 67% runs | 35018 / 95334 | 3876 | 1471.205 / 1468.148 |
| Concurrent 67% packed | 2352 / 5754 | 3876 | 990.613 / 994.934 |
| Concurrent 64% packed | 2352 / 5754 | 3537 | 996.875 / 978.095 |
| Concurrent 70% packed | 2352 / 5754 | 4257 | 1002.552 / 994.729 |

The all-host layers account for 117 gathers and 117 returns in the packed arms.
The plans for the mixed layers account for the rest. At 67%, both variants put
107766 rows per projection on the GPU. Packed transfers reduced mean wall 32.4%
versus runs at the same placement and 36.1% versus CPU runs. The 64–70% results
are too close to set a threshold. A production candidate needs packed output,
not just a change to `moe-exec-cost.hpp`.

The first scratch verifier used an absolute packed index modulo N for the column;
the padded down projection did not start at a multiple of N. Discard that run.
The corrected verifier indexes relative to the expert base and checks 528,482,304
floats in final token/rank order per arm. Guard VALID, exits zero, no staged
bounce, peak sampled backing below 12 GiB. Probe SHA-256
`add1c24cc1cfa8355354b45e6b3748d00ec9e6a684a352314759fe4f5e616bca`;
local archive `.codescout/measurements/tp42-6ev2/`. No model execution.

### Concurrent Q8 prompt execution (`8hrs`)

At `03f80b2294`, `GGML_SYCL_MOE_PP_Q8_0_HYBRID=1` ran the `6ev2` candidate
with single-device AUTO, 512 tokens, top 8 of 256, and Q8_0 projections
2048 × 512 or 512 × 2048. Only all-host gate/up/down layers chosen for the ring
qualify. The mixed layer keeps its resident groups and CPU island. The final
230-token batch and decode did not take this path in `8hrs`.

Sort by routed rows, breaking ties by expert ID. Send whole experts through the
first 67% of rows to the device. Queue one full input copy for the CPU workers
and run direct dots on the device prefix. Join the job before copying the packed
CPU suffix back to the same output slot, then scatter both parts together. A split
refused before submission leaves the full staged path intact. Across projections,
check the predicted first window against the actual expert IDs: a changed CPU
split is not a lost ring entry. The two regions keep their reader dependencies.

B70 Qwen4-35B-A3B-Unbound Q8_0, `test-fixed-prefix` plain `code-2k.txt`, 1766
prompt tokens, 128 predictions, `-t 4 -tb 4`, default context 1048576 with 10 KV
layers on host. Each arm loaded once. Times after startup are cumulative from
prefill; the last column is the median of the 127 later prediction intervals.

| Arm | Startup s | First logits s | Through 32 / 128 s | Later median ms |
| --- | ---: | ---: | ---: | ---: |
| Default CPU split (`5158975956`) | 133.753 | 8.949 | 11.386 / 17.102 | 59.660 |
| Hybrid, no cross-role prefetch (prototype) | 131.065 | 7.660 | 10.112 / 15.867 | 59.870 |
| Hybrid, checked prefetch | 127.177 | 8.289 | 10.786 / 16.743 | 61.977 |
| Same, `GGML_SYCL_MOE_EXEC_DECLINE_LAYER=26` | 108.375 | 8.131 | 10.554 / 16.338 | 60.009 |

Both hybrid variants streamed 4118 MiB across 39 ring / 31 CPU layer-batches,
171 windows and 39 exposed. Checked prefetch removed all 2312 misses but did
**not** improve measured wall time over the prototype. At layer 26's first gate,
49 GPU experts handled 2746 rows, the CPU 1350. Forcing layer 26 to CPU reduced
the ring count by three, to 36 ring / 34 CPU, 3624 MiB, 153 windows, zero misses.
This tests a layer decline, not a mid-job failure. The default streamed nothing.

All four matched all 31,784,960 reference logits byte for byte (`rows.bin`
SHA-256 `7c63ba94f80744b3905b90f065caac117389527b7d4b8068a09f4818a0b01fdf`).
Peak sampled backing was 23.10 / 23.66 / 25.07 / 27.90 GiB. Final SYCL library
`50ddcd7a2fa01e31584de02fd0907882774686614caddf65862fe8b2ac11bba5` also passed
B50 Mistral through 10 and GPT-OSS with one exact `1, 2, 3, 4, 5` answer line
(embedded template, medium effort, zero reasoning budget). All six guards VALID,
inner and outer exits zero. Local evidence: `.codescout/measurements/tp42-8hrs/`.

**Keep opt-in.** The checked version reached first logits 0.660 s earlier (7.4%)
and prediction 128 0.359 s earlier (2.1%) than the default in these runs. Startup
and later intervals varied too. These are single observations, not a throughput
baseline or evidence that a particular prefetch order or split is optimal.

### Price the packed prompt tail (`ceu4`)

The same opt-in now considers 128–511 tokens using the existing host ID snapshot.
The 512-token decision is unchanged on B70. Estimate CPU time from touched
weights and routed work. Compare it with the slower of CPU suffix and device
prefix, plus the input downloads and packed result uploads. Charge prefix
weights at the probed link rate and cap direct-dot compute at the per-row seed.
This is an admission estimate, not a measurement of concurrent device time.
Missing, malformed or duplicate routes within a token cannot authorize a split.

In the `fayu` capture, the final 230 tokens touched 117–171 experts per all-host
layer (26–38). The smallest whole-expert prefix covering 67% took 20–40 experts,
362 of 1927 touched expert triplets overall. It covered 16138 of 23920 routes.
Layer 26's gate, up and down each reported 37 GPU experts, 1241 GPU rows, 599 CPU
rows in the actual replay. Across the prompt: 52 ring / 18 CPU layer-batches,
5268 MiB, 216 windows, 52 exposed, zero misses. The extra 1150 MiB matches
the **live** `yfrd` trace below (361 × 3 × 1.0625 MiB), not the earlier
callback capture. Use live IDs for admission, not a replay of cached counts.

Same B70 plain replay as `8hrs`, hybrid alone, 10 host KV layers. Startup 100.323 s,
first logits **7.804 s**, cumulative 32 / 128 **10.237 / 15.976 s**, later median
59.730 ms. All 31,784,960 logits byte-identical to the reference. Peak sampled
backing 24.44 GiB. Compared with checked prefetch above, first logits arrived
0.485 s earlier, but the observations were not interleaved and do not isolate
the tail's effect. Keep opt-in.

SYCL library `18094e868b51b54f506bb70bbea6849740d05ecf35fd662d422f463589cb090c`
also passed B70 Mistral through 10 and B50 GPT-OSS (embedded template, medium
effort, zero budget, one exact answer line). All three guards VALID, inner and
outer exits zero. Local evidence: `.codescout/measurements/tp42-ceu4/`.

### Resident batching alongside packed prompt execution (`yfrd`)

Same library, settings and plain replay as `ceu4`. Both arms enabled the hybrid
and `GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1`. The first used `-v` and
`GGML_SYCL_MOE_EXEC_TRACE=1`; the second used `GGML_SYCL_F16_DOT4=capture`
instead of tracing. Each matched all 31,784,960 reference logits byte for byte.
Both retained 10 host KV layers, 52 ring / 18 CPU layer-batches, 5268 MiB,
216 windows and zero misses. Guards VALID, both exits zero, backing peaks
25.10 / 26.13 GiB. Local evidence and `audit.py`: `.codescout/measurements/tp42-ceu4/`.

| Arm | Startup s | First logits s | Through 32 / 128 s | Later median ms |
| --- | ---: | ---: | ---: | ---: |
| Hybrid + SOA, traced | 98.690 | 7.127 | 9.668 / 15.674 | 62.107 |
| Hybrid + SOA + capture, untraced | 102.149 | 7.073 | 8.612 / 12.177 | 37.142 |

After the 78 warmup executor lines, 312 resident dispatches batched all 53739
resident matrices in 2163 GEMM groups. The other 156 dispatches staged 4959
matrices and batched none. On the 230-token tail, 361 GPU expert triplets
covered 16124 routes, including 29 experts at layer 29 vs 30 in `fayu`.
The untraced observation does not establish a graph replay count or isolate
any individual switch. Neither observation qualifies a default change.

From each down executor log line to the next layer's gate line for layers
3, 7, …, 35, the per-micro-batch medians were 35.179 / 73.062 / 107.143 /
65.517 ms. These 36 intervals totaled 2.588 s, vs 0.428 s for 2, 6, …, 34.
Layer 39 is cropped and absent. These are host log intervals around the
attention layers, not attention kernel timings.

### Prompt threads on the combined path (`lcmv`)

On the 24-core Core Ultra 7 270K Plus, keep `-t 4` for decode and raise only
`-tb` from 4 to 16. Use the same B70 build, Qwen4 Q8_0 shards, input and
untraced `yfrd` flags. The effective batch thread count is part of the replay
contract, so this was a **fresh greedy generation**, not a replay with edited
settings. For the same `test-fixed-prefix` diagnostic, with `OUT` a new path
and `MODEL` the first shard, the arguments inside the guarded run were:

```bash
GGML_SYCL_MOE_PP_Q8_0_HYBRID=1 GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1 \
GGML_SYCL_F16_DOT4=capture test-fixed-prefix "$OUT" - plain -m "$MODEL" \
    -f scripts/sycl-moe-exec-prompts/code-2k.txt -n 128 --seed 42 --temp 0 \
    -no-cnv --no-display-prompt -t 4 -tb 16
```

Only `threads_batch` differed in the recorded settings. All 128 greedy IDs
and all 31,784,960 FP32 values matched both the replay and original reference.
Same 10 host KV layers, 52 ring / 18 CPU, 5268 MiB, zero misses. Guard VALID,
inner and outer exits zero, peak backing 24.55 GiB. Startup 99.093 s, first
logits **6.103 s**, cumulative 32 / 128 **7.667 / 11.319 s**, later median
37.463 ms. First logits arrived 0.970 s earlier than with four batch threads.
This changes CPU parallelism beyond attention, not just one kernel. Different
capture modes, host load and one observation per setting preclude a speedup
claim. Do not generalize the thread count to other hosts or change defaults.

### Host attention vs scheduler waits (`k5kc`)

B70, `9e71507dd5` plus temporary host timestamps, same plain generation as
`lcmv`. All 128 IDs and all reference logits matched; same placement, 52 ring /
18 CPU and zero misses. Guard VALID, exits zero, peak backing 24.35 GiB. This
is an attribution run, not a speed comparison. Local patch, logs and analysis:
`.codescout/measurements/tp42-k5kc/`. No new synchronization or device clocks.

From prefill start through first logits (6236.728 ms), the 404 non-overlapping
scheduler splits account for 5376.837 ms. The following rows partition the wall:

| Host interval | Count | Total ms |
| --- | ---: | ---: |
| SYCL graph calls, including host waits inside the backend | 204 | 4074.089 |
| CPU graph calls | 200 | 1159.141 |
| Split entry to graph call, including input copies | 404 | 143.607 |
| Before split 0 of each micro-batch, from start or previous graph return | 4 | 857.927 |
| All other gaps | | 1.964 |

Inside CPU calls, leader spans through the existing node barriers measured
1137.025 ms for 40 `FLASH_ATTN_EXT` calls. The four micro-batches accounted for
106.874 / 294.599 / 464.001 / 271.551 ms. All used 16 threads, 16 query heads,
D=256, F16 Q/K/V, no KV row indirection, and 512 / 1024 / 1536 / 1792 KV columns.
F16 Q selects `ggml_compute_forward_flash_attn_ext_f16_one_chunk` in
`ggml/src/ggml-cpu/ops.cpp`. The tiled path reads F32 queries and changes the
softmax reduction order; do not just relax its gate. K/V `SET_ROWS` took
0.893 ms combined, indexer `SET_ROWS` another 3.363 ms.

The 448 synchronous fallback copy calls took 117.289 ms inside split preparation,
including 71.752 ms for `attn_pregate`. This is call time, not DMA service. All
1490 explicit `ggml_backend_sync_at` calls took 1.934 ms, including 0.005 ms
outside split preparation. These are nested costs, **not** additional wall time.
In contrast, across the 123 decode intervals after dropping the first four,
SYCL `copy_src` waits took 784.165 ms and CPU attention 610.971 ms. Keep the
producer and buffer-reuse fences; the prompt and decode have different costs.

### Before the first split (`3luw`)

A separate diagnostic added nested timestamps to `k5kc` at graph build,
input setup, Qwen4 PLE lookup and `llama_lazy_storage::gather_f32`. Same
16-thread plain generation, all IDs and logits exact, same placement and ring
summary. Guard VALID, exits zero, peak backing 26.66 GiB. This run reached
first logits in 6400.096 ms. Its four pre-split gaps totaled 864.729 ms:

| Host interval | ms |
| --- | ---: |
| Until `process_ubatch` entry | 0.863 |
| From entry to graph build | 0.996 |
| `model.build_graph` | 2.712 |
| Build return to input setup, including `sched_alloc_graph` | 240.251 |
| `set_inputs` | 619.869 |
| Input return to split 0 | 0.038 |

Inside `set_inputs`, `gather_f32` took 616.175 ms, including 609.765 ms in
`gather` and just 0.811 ms in `to_float`. The four raw gathers took 206.759,
177.122, 174.296 and 51.588 ms for 8192 / 8192 / 8192 / 3680 requested rows
of 136 bytes each. These are requested rows, **not** distinct file reads.
The call includes locking, cache lookups, request submission and completion;
it does not measure disk service. Separate those costs before optimizing the
I/O path. Local timestamps and containment checks: `logs/ctx.patch` and
`pre.py` under `.codescout/measurements/tp42-k5kc/`. Neither probe is compiled
into the production backend.

### Read only blocks containing a STORAGE row (`7qa5`)

B70, same plain generation and settings as `lcmv`. The ring reserves the
worst-case aligned span for each of 64 slots. Before `0f41dece01`, the gather
also requested that maximum for **every** miss, even when the full 136-byte
row lay in a single block. Use the actual file offset for the request, not
for the reservation. No change to queue order, ticket lifetime or cache policy.

Temporary timestamps at `945e3e74b9` and with the offset-aware window, excluding
warmup and decode. The loop includes lookup and submission. Drain starts after
the final submit; the workers can already be reading during the loop.

| Four prompt batches, 28256 rows | Maximum span | Actual span |
| --- | ---: | ---: |
| Hits / submitted waiters | 3632 / 24624 | 3615 / 24641 |
| One-block / straddling misses | 23869 / 755 | 23886 / 755 |
| Dispatched reads / waiters joined to another read | 21503 / 3121 | 21506 / 3135 |
| Requested MiB across dispatched reads | 167.992 | 86.559 |
| Lookup / submit, ms | 4.523 / 25.654 | 4.666 / 28.553 |
| Loop / ticket drain, ms | 30.986 / 580.406 | 34.016 / 489.111 |
| Gather wall, ms | 611.392 | 523.127 |
| Worker read / complete / cache insert, summed ms | 38572.561 / 49.167 / 5.073 | 33061.116 / 57.175 / 5.302 |

Workers overlap. These are timed read calls, not device service time, and
requested bytes, not physical media traffic. Only 653 dispatched reads now
need a second block. Cache hits and in-flight joins depend on timing; dedup
matches file, offset **and length**. The model-free engine test catches the old
overread and checks an aligned start, an exact end and both sides of the boundary.

| Run order | Startup s | First logits s | Through 128 s | Peak backing GiB |
| --- | ---: | ---: | ---: | ---: |
| Maximum, traced | 99.368 | 5.954 | 11.028 | 24.25 |
| Actual, production | 132.317 | 6.950 | 13.103 | 28.35 |
| Actual, traced | 136.507 | 6.398 | 12.003 | 30.31 |

All guards VALID, exits zero, 128 IDs and all 31784960 logits byte-identical
to the reference. Same ten host KV layers, 52 ring / 18 CPU, 5268 MiB, 216 windows,
zero misses. The traced gather was 88 ms shorter but first logits came later;
these single observations do **not** establish an end-to-end speedup. Local
logs, patches and checks: `.codescout/measurements/tp42-7qa5/`.

### Interleave F16 queries on the host (`20uy`)

`d4ab4daebb`, `GGML_CPU_FA_F16_ROWS=1`, off by default. For a single stream of
at least 64 queries with D=256, F16 Q/K/V and a shared mask, process up to four
queries of a head per K/V traversal. Each query sees columns in the same order
as `one_chunk`, including the online maximum updates. Smaller work chunks help
distribute causal rows. No change to KV placement or decode. The general path
still handles sinks, bias, softcap, row indirection and reference mode.

CPU-only synthetic graph, permuted F16 inputs, 16 query / 2 KV heads, 16 threads,
causal mask with holes, finite penalties and a fully masked row. One warm reference,
then reference / normal / normal / reference twice per shape; all outputs matched
byte for byte. Production CPU library SHA-256
`8d8601bd7cf0d8e2e3aa6dca6ff5e48eba45122067c64006caa001ee57db0c81`.

| Query rows / KV columns | Reference median ms | Opt-in median ms |
| --- | ---: | ---: |
| 512 / 512 | 12.183 | 4.806 |
| 512 / 1024 | 33.893 | 16.186 |
| 512 / 1536 | 59.184 | 23.806 |
| 230 / 1792 | 43.703 | 17.624 |
| Sum of unrounded medians | 148.962 | 62.421 |

The separate disabled control summed to 181.533 / 180.741 ms. Compare within a
process only. A 17-query control took the fallback. `test-flash-attn-rel-bias`
passed including the 131-query grouped-head tail and fallback cases; a debugger
stop at the specialized dot call confirmed engagement in that host test.

Same plain B70 generation as `7qa5` plus the opt-in: 157.484 s startup, **6.916 s**
to first logits, 8.488 / 12.147 s through 32 / 128 predictions, peak backing
29.38 GiB. All 128 IDs and 31784960 logits matched the archived reference.
Same ten host KV layers, 52 ring / 18 CPU, 5268 MiB, 216 windows and zero misses.
Same-build Mistral B70 counted through 10 and GPT-OSS B50 returned the exact line.
All guards VALID and exits zero. This model run did not trace kernel selection;
the 34 ms difference from `7qa5` production is not evidence of a model speedup.
Keep opt-in. Local evidence: `.codescout/measurements/tp42-20uy/`.

### Four-row dispatch in the B70 model (`4l2q`)

At `98d7d182b4`, same settings as `20uy`, instrument the eligibility check,
then force alternating attention layers to the original kernel, reversing
assignment each micro-batch. All 40 prompt calls qualified (F16 Q/K/V, 16:2
heads, shared QSA mask). The four-row kernel won all 20 adjacent-layer pairs.
These are different layers, not repeated evaluations of identical tensors.

| KV columns | Original median ms (5) | Four-row median ms (5) |
| ---: | ---: | ---: |
| 512 | 12.180 | 5.256 |
| 1024 | 30.255 | 13.019 |
| 1536 | 62.446 | 25.858 |
| 1792 | 33.211 | 18.569 |

Total leader time through the existing barriers: 694.311 vs 319.363 ms.
First logits took 6709.954 ms: SYCL graph calls 4594.750, CPU graph calls
1163.433 (including both attention arms), split preparation 149.580 and
outside splits 802.191. SYCL splits 60/70/80/90 alone totaled 2658.637 ms.
These are host intervals, not kernel service times. Before split 0, graph
build return to input setup took 252.628 ms and PLE gather took 536.848 ms.
The mixed diagnostic is not an end-to-end speed comparison.

Guard VALID, exit zero, peak backing 26.73 GiB, 128 IDs and all 31784960
logits byte-identical. Same ten host KV layers, 52 ring / 18 CPU, 5268 MiB,
216 windows and zero misses. Temporary patch, logs and analysis:
`.codescout/measurements/tp42-4l2q/`. No diagnostic or control override ships.

### Overlap PLE reads and graph allocation (`a16n`)

`af73846e55`, `LLAMA_QWEN4_PLE_OVERLAP=1` (off by default then, on since llama.cpp-u1qn). After the KV update
and graph build, prepare the STORAGE rows in the input's host scratch while
the scheduler allocates the graph on the calling thread. Join even on allocation
failure. Only the caller publishes the tensor, and a failed read is consumed
once without a retry. Reserve, reuse, resident tables and batches below 128
tokens do not launch the worker.

B70 plain replay as in `20uy`, four-row kernel enabled throughout, plus
`-v` and `LLAMA_GRAPH_RESULT_DEBUG=3`. Times in ms, excluding tensor publication:

| Tokens | Host preparation | Allocation | Intersection | Wall including launch and join |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 180.247 | 85.916 | 85.905 | 180.413 |
| 512 | 154.965 | 54.130 | 54.123 | 155.131 |
| 512 | 149.644 | 55.291 | 55.282 | 149.802 |
| 230 | 43.175 | 74.221 | 43.175 | 74.351 |
| Total | 528.031 | 269.558 | 238.485 | 559.697 |

Wall was 237.892 ms less than the sum of the two concurrent intervals.
That is not a separate serial timing. Startup 124.999 s, first logits **5.484 s**,
through 32 / 128 predictions **7.042 / 10.564 s**, peak backing 25.71 GiB.
Do not attribute the entire difference from `20uy` to overlap. All 128 IDs and
31784960 logits byte-identical; ten host KV layers, 52 ring / 18 CPU, 5268 MiB,
216 windows and zero misses. Same build passed B70 Mistral and B50 GPT-OSS.
All guards VALID, exits zero; B50 post-throttle was set, correctness only.
Local evidence: `.codescout/measurements/tp42-a16n/`.

### What could RAM still save on PLE? (`7d45`, H6, design only)

**Counterexample:** the 230-token tail above spent 43.175 ms preparing rows,
all inside allocation. Instant reads would save none of that interval. And
in [rq4e](qwen-placement-1ab0542510.md#what-the-counters-establish), 57257
misses / 8823 hits / **zero evictions** on USB SSD do not imply 57257 reads
avoidable by a larger cache. That separate 4065-token run includes 32 extra
lookups and is not a timing control.

B70 Qwen4-35B-A3B-Unbound v1.2 Q8_0, implicit 1048576 context, plain
`code-2k.txt`, 1766 prompt tokens then 127 decode inputs. Separate captures
under `.codescout/measurements/tp42-<id>/logs/` (abbreviated `<id>/`
below); do not sum across runs.

| `7qa5/candidate.err` | Lookups | Hits | Miss submissions | Distinct new rows, upper bound |
| --- | ---: | ---: | ---: | ---: |
| Warmup | 32 | 0 | 32 | 32 |
| Prompt | 28256 | 3615 | 24641 | 21520 |
| Decode | 2032 | 664 | 1368 | 1368 |

Subtract warmup and prompt `SPAN7` from `LAZY-STORAGE` for decode. Count
new bigrams/trigrams in `candidate.manifest.json` (EOS 248044 left padding,
carry history across batches, append first 127 targets): 1243/1447 then
73/98, eight heads each (`qwen4exp.cpp::make_indices`). Hash collisions
can reduce first touches. At least 3121 prompt submissions were repeats;
3135 joined outstanding spans, not necessarily the same row. Neither a
hit nor an in-flight repeat needs extra retention. No evictions.

- **Prompt:** `a16n/ple.err` preparation outside allocation was 528.031 minus
  238.485 = **289.546 ms**. Wall less allocation was 290.139 ms including
  launch/join overhead, not a disk timer or promised gain. Starting after KV
  apply but before graph build buys little: even entry through build return
  totaled only 3.661 ms (`4l2q/paired.err`, four prompt `K5CTX` records).
- **Decode:** no worker at one token. In `j9g8/hybrid.err`, sum each split 0
  `K5SPLIT` start minus the preceding logits timestamp (`hybrid/manifest.json`,
  `prefill_steady_us + elapsed_us[i]`, i=0..126): **320.813 ms ceiling**,
  260.652 after dropping four. Includes output handling, setup and all inputs;
  storage alone is unknown. The next gather needs the selected token.

**Backing at fixed placement** (`a16n/ple.err:1847–1863,2205–2210,2236`).
Keep 6604 device / 3636 pinned host expert triplets (22072786944 / 12152733696 B),
68 expert ring slots and ten host KV layers (25600 MiB, budget 25660 with
rounding). Replacing the locked 2048 MiB cache and sole 2 MiB I/O ring with
an eager HOST body costs **18704 MiB more** (21760487424 B at offset 192,
20754 MiB mapped). Subtract KV and that delta from the final 130813074944 B
leftover: 78.50 GiB slack; applying the same charges to pre-load MemAvailable
less plan and 29 GiB P3 margin leaves 80.50 GiB. Paper fit only: verify locks,
RSS and GPU backing separately; the sampled 25.71 GiB peak is not spare RAM.
Against 124.999 s startup, even eliminating the whole prompt envelope pays
for at most 0.290 s extra startup per such prompt. HOST must read the whole
table up front (`lazy-table.cpp`); no matched startup measurement exists here.

**Keep A12 and the cap.** `unified-cache.cpp` skips HOST for `storage_only`.
Lowering the 16384-slot floor alone here still funds 2 GiB and retains one
256 MiB chunk plus the 184 MiB index. A hypothetical 160 MiB cap already
holds either trace even at worst skew: 1110256 slots, 144 MiB slab + 16 MiB
index, at least 69390 per shard (`lazy-io-pool.hpp`, `lazy-row-cache.cpp`;
16 shards, 75% bucket limit, 2 MiB rounding). This saves 1888 MiB, not first
reads; the smaller cache has no yieldable chunks (1608 MiB now). Long sessions
could evict useful rows.
No `--lazy-mode off` proxy, second allocator or policy change. Reconsider only
with owner approval and matched startup, phase waits, placement and safety.
Preserve `allocate_with_inputs` joining even on allocation failure, caller-only
publication and no retry or graph execution on failed input (`llama-graph.cpp`,
`llama-context.cpp`, `test-llama-graph-input-failed.cpp`; source review only).

### Packed hybrid projection timing (`j9g8`)

Same B70 settings as `a16n`, instrumented at `a40cfc83d0`. Of 3947.646 ms
inside SYCL scheduler calls, splits 60/70/80/90 occupied 2123.102 ms. All
156 hybrid projections started and joined within those splits. From input
copy submission until both host submission and the queue join finished, their
non-overlapping intervals covered 1359.854 ms. Times below are nested, not
additive; these are host timestamps, not GPU kernel times.

| Interval | Total ms |
| --- | ---: |
| Worker pickup | 34.948 |
| Worker waiting for input | 37.194 |
| CPU batch after inputs ready (gate / up / down) | 417.872 / 400.218 / 446.044 |
| Device prefix submission | 235.508 |
| Queue host task waiting on the job | 1060.876 |

The join began before CPU completion on 152/156 jobs. Target the CPU row
loop, not the input fence. The join time overlaps worker execution and is
not a prediction of savings. First logits 5.091 s, through 128 predictions
10.311 s; all IDs and logits identical, guard VALID, ten host KV layers,
52 ring / 18 CPU, 5268 MiB, 216 windows and zero misses. Local timestamps,
temporary patch and interval checks: `.codescout/measurements/tp42-j9g8/`.

### Reuse host Q8 row tiles (`ra16`)

`93083524e5`, `GGML_SYCL_CPU_Q8_ROW_GROUPS=1`, default off. A row worker
runs the same row interval for up to eight adjacent activations of the same
expert. The generic dot, bias, logical row and byte counts, and per-task
pointers are unchanged. No change to placement or the 67% device target.

Model-free: generated data, `fayu` routes, layers 26–38, all four batches.
A preliminary row-loop sweep on layers 26/31/38 favored 64 rows over 16 or
32 in aggregate for each shape. Then run the actual CPU dispatcher with
22 row threads in off/on/on/off order. Each arm checks every result byte
against the arena, including the activation quantization step. Of 59760
suffix tasks per shape, 57964 shared an interval when enabled. This older
capture is not the live `j9g8` route set (59792 tasks per projection).

| K × N | Mean wall per 52 calls off / on, ms | Faster paired calls |
| --- | ---: | ---: |
| 2048 × 512 (gate or up) | 279.319 / 230.500 | 90/104 |
| 512 × 2048 (down) | 382.802 / 255.397 | 102/104 |

Same library, B70 plain generation as `j9g8`, no temporary probes. Startup
125.771 s, first logits **4.893 s**, through 32 / 128 predictions **6.447 /
9.912 s**. All 128 IDs and 31784960 logits byte-identical. Ten host KV
layers, 52 ring / 18 CPU, 5268 MiB, 216 windows, zero misses. Peak sampled
backing 27.15 GiB. Same build passed B70 Mistral and B50 GPT-OSS; all guards
VALID, exits zero. Concurrent compilation and differing instrumentation
preclude attributing the model wall change to grouping. Local evidence:
`.codescout/measurements/tp42-ra16/`.

#### Q4R A2 archive check: historical control only

The `ra16` grouped run cannot serve as the matched level-5 baseline. It has
no copy-site join, raw kernel profile or A0 evidence file. The archived
`grouped/` contains the manifest but not `rows.bin`; the earlier byte check
above is a historical result, not a comparison we can repeat from this arm.
`grouped.run` records shard sizes and dates, not ordered content hashes.
Do not splice in `xx5d/dot128trace`: it measured single dequants in a
different invocation. None of the 50 manifests under the local
`.codescout/measurements/` archive at this check had an `evidence.json`.

Recomputed from `tp42-ra16/logs/grouped/manifest.json`: 1,766 prompt tokens,
128 predictions, implicit 1,048,576 context. First logits took 4,892,749 us;
the next 127 intervals totaled 5,019,354 us. Excluding four early decode
intervals leaves 123 samples, median **35,722 us**, p95 **39,270 us**
(sorted index 116). `grouped.guard` was VALID on 04:00.0, exits 0/0;
`grouped.bk` peaked at 28,473,964 KiB of host backing, not device VRAM.

| Evidence in `grouped.err` | What it establishes | Still unknown |
| --- | --- | --- |
| 332-335 | Planned 6,604 expert triplets, 68 ring slots, 181.88 MiB batched scratch bound, 2 GiB PLE cap | Peak device residency and overlap by layer |
| 338-345 | Late compute/state checks 2,754.6/63.1 MiB; 10 host KV layers, 85.9 MiB KV headroom | Actual graph transfer bytes and waits per attention consumer |
| 3986, 3991 | 52 ring and 18 CPU layer-batches, 216 windows, zero misses; 4,282 PLE hits, 26,038 misses, zero evictions | Per-layer executor and copy completion through the next gate |

The [A1 trace](../fixed-prefix.md#qwen4-transfer-and-resident-projection-diagnostics)
parser rejects `grouped.err` with `copy-site coverage mismatch` (exit 2).
For a **single qualified diagnostic invocation**, join its files with:

```sh
python3 scripts/parse-sycl-profile-ledger.py --fixed-prefix --transfer-log RUN.stderr \
    --placement baseline OUT/manifest.json RAW.json
```

Use the returned placement digest instead of `baseline` on a matched arm.
The A3 report checks path/size populations and submission bounds, not the
identity of individual device events. `observed_only` is not proof of full
coverage. Never add host and device unions. Unmatched copies, absent
completion bounds and failed timestamps preclude scoring. Retain the
existing placement, fences and prestaging. No candidate is ranked by
net savings until matched evidence includes graph copies, actual layer
assignments, peak VRAM, and the downstream consumer. Do not repeat `ra16`.

Archive SHA-256, relative to `tp42-ra16/logs/`:

```text
9695f282b0cb0774f351e1c712e20fc40a4ad8af24bfcae20c281d79925af5ec  grouped/manifest.json
c140a649163d3dcd29297dcf92027f492eca48277a15284e026c97aa28389c63  grouped.err
6fbbd57a17b533455ad50f15e977d54892ea59e3410901e94852f6f0234b2f50  grouped.bk
b1ca0cf20d6eae5749c29600e26d34e94d3f61a95dc779f33d2924215ffb78d7  grouped.guard
```

### Four-activation Q8 dot (`m329`, `akqp`)

In the generated row-loop sweep, two-way dots lost to grouped single dots
for both shapes. Four-way dots using the CPU half lookup table won 102/104
gate/up and 101/104 down comparisons. Eight-way gave no further aggregate
win for down. At `5af0662f33`, add `GGML_SYCL_CPU_Q8_DOT4=1` to `ra16`.
The linked CPU implementation shares each weight block across four independent
accumulators. An absent procedure leaves the grouped schedule intact.

Same model-free dispatcher replay as `ra16`, grouping on throughout. Of 59760
tasks per shape, 49028 used the four-way procedure when enabled. All 416
calls matched the arena byte for byte. The 98 direct edge tiles (19936 dots)
also matched, including guard bytes. The test with CPU registration and x86
quants rebuilt for x86-64-v3 retained grouping and took zero four-way dots.

| K × N | Mean wall per 52 calls off / on, ms | Faster paired calls |
| --- | ---: | ---: |
| 2048 × 512 | 193.388 / 167.723 | 89/104 |
| 512 × 2048 | 223.223 / 199.247 | 83/104 |

The **model** did not show a speedup: 123.925 s startup, first logits
**5.268 s**, through 32 / 128 predictions **6.944 / 10.585 s**, peak backing
24.93 GiB. One run per build. All IDs, logits, KV placement and execution
counts matched `ra16`. B70 Mistral and B50 GPT-OSS passed on the same
build, all guards VALID, exits zero. Keep opt-in. Local evidence:
`.codescout/measurements/tp42-{m329,akqp}/`.

### Outside the hybrid intervals (`n5hq`)

Repartitioning the original `j9g8` trace, splits 0/10/20/30/40/50 alone took
1750.698 ms of 3947.646 ms SYCL call wall. Other splits without hybrid
jobs took 73.846 ms. Of the 2123.102 ms in hybrid splits, 1359.854 ms lay
inside projection intervals, 345.392 ms before each first gate (293.212 ms
in split 60 alone), 255.829 ms between successive layers, 121.928 ms between
projections of one layer and 40.099 ms after each last down. These intervals
are disjoint. They do not distinguish kernel execution from synchronization.
Local accounting: `.codescout/measurements/tp42-n5hq/`.

### Early SYCL split attribution (`ehq9`)

Same settings as `akqp`. Time the scheduler call, node scopes of at least
20 us (including fused work), existing queue waits and prompt ID refresh.
Partition at every boundary, charging nested refresh and waits only once.
The 24 early SYCL calls in `n5hq`'s split set took **1795.973 ms** here:

| Disjoint host interval | ms |
| --- | ---: |
| 276 MUL_MAT_ID scopes excluding ID refresh | 1071.395 |
| ID copy helper / subsequent event waits / cache hits | 379.152 / 0.215 / 0.002 |
| MUL_MAT | 151.982 |
| Graph exit / periodic drain / BCS + DMA drains | 91.915 / 27.256 / 0.089 |
| Other timed operations / outside measured scopes | 10.028 / 63.939 |

Layer 0 accounts for 89.624 ms of MUL_MAT. In split 60, from entry to the
start of layer 26's gate **node** (earlier than `n5hq`'s job stamp), 211.284
of 274.997 ms was also MUL_MAT_ID excluding refresh; layer 25 contributed
133.509 ms of that. The copy helper can block on earlier commands. Neither
its wall nor the remaining dispatch time measures device kernel duration.

First logits 5.166 s, through 128 predictions 10.822 s. Guard VALID, exits
zero, peak backing 27.15 GiB. All 128 IDs and 31784960 logits matched exactly;
ten host KV layers, 52 ring / 18 CPU, 5268 MiB, 216 windows and zero misses.
Local patch, logs and interval checks: `.codescout/measurements/tp42-ehq9/`.

### Resident projection phases (`s376`)

Same settings, replace the node probes with successive timestamps inside
MUL_MAT_ID. All 468 prompt calls were disjoint; each set of intervals summed
to its call wall. For the 276 projections in layers 0–22, 1440.240 ms total:

| Host interval | Gate / up / down, ms |
| --- | ---: |
| ID admission through refresh | 390.099 / 0.145 / 0.112 |
| Three-role batch resolution | 147.107 / 0 / 0 |
| Pointer table ready to host row map built | 45.632 / 43.265 / 41.895 |
| Scratch setup including slot claim | 1.025 / 215.569 / 229.100 |
| GEMM submission loop | 55.953 / 11.006 / 45.158 |

These are selected intervals. The row-map interval includes routing and
prestage. Scratch setup includes the single-slot reuse wait, not just
allocation. Gate follows ID admission; up and down can encounter an
unfinished predecessor. Moving a wait can shift time to the next ID read
without saving any wall. Do not add the `ehq9` or `j9g8` timings to these.

Guard VALID, exits zero, first logits 4.798 s, through 128 predictions
10.009 s, peak backing 27.28 GiB. Exact logits, IDs, host KV placement and
execution counts as `ehq9`. Diagnostic patch removed; local evidence:
`.codescout/measurements/tp42-s376/`.

### Single-slot handoff (`yjsh`, not retained)

Keep the slot claimed and all three owners live. Order up and down after
the preceding projection's done event on the same in-order queue, then
publish the new done event. Compare layers 4/5, 8/9, 12/13, 16/17 and
20/21, reversing the assignment between pairs and between micro-batches.
All 40 experimental reuses engaged. Compare from just after gate ID refresh
to the same point in the next layer, not just to the end of down.

| Disjoint intervals, 20 layers per arm | Control ms | Handoff ms |
| --- | ---: | ---: |
| After gate refresh to down return | 215.280 | 107.697 |
| Down return to next gate entry | 17.786 | 17.628 |
| Next gate entry through ID refresh | 120.222 | 225.985 |
| Total | 353.288 | 351.310 |

The first interval won 20/20 pairs; the last lost 20/20. Total won only
10/20 (median handoff minus control +69 us). Applying the same labels to
`s376` with no handoff gives 353.378 / 354.542 ms. These are different
layers, not identical inputs. The wait moved; don't ship the extra state.
Separately, in layers 0–22, lookup-only prestaging took 106.175 ms and
the subsequent interval through host row-map construction only 4.619 ms.

Mixed diagnostic: first logits 4.731 s, through 128 predictions 9.711 s;
not a speed arm. Guard VALID, exits zero, peak backing 27.72 GiB. Exact
logits, IDs, host KV placement and execution counts as `ehq9`. Local patch,
logs and paired analysis: `.codescout/measurements/tp42-yjsh/`.

### Stable lease lookup replay (`vt8t`, host only)

Replay `fayu` IDs for layers 0–22, four micro-batches, one projection per
layer-batch. Use synthetic primary SOA weight handles from the resolved-batch
fixture, not the live resolver. Compare the existing linear scan of copied
leases against scanning indices of first operands and bucketing those indices
by stable identity hash. Every bucket hit still requires stable identity
equality. Rotate the starting arm, then reverse order for each route set.

| Builder | Mean ms per 92 builds |
| --- | ---: |
| Original | 13.096 |
| Linear, indices only | 10.498 |
| Hash buckets, indices only | 8.475 |

Hash beat both alternatives in 184/184 comparisons each. Checked occurrence
order, lease identity, pointer, layouts and recipe signatures outside timing.
Separate hash checks covered forced collisions, equal and distinct weight
slices, aliases across expert IDs and first rejection. This does not cover
all handle kinds or predict model wall; no production change. Local fixture,
commands and results: `.codescout/measurements/tp42-vt8t/`.

Decision (`kw3u`, 2026-12-23): not admitted, and the opt-in `GGML_SYCL_MOE_INDEXED_LEASES`
path is removed; the linear scan with full stable identity equality is the only path.
The 4.6 ms saved per 92 builds is about 15 ms over three projections and 25 layers, 0.3% of a
5,158 ms prompt, below the 198 ms that two prompt times of one build differed by.

### Qwen4 B70: issue prefetch after queuing staged readers (`o8wr`)

Plain fixed-prefix replay, `code-2k.txt` (1766 tokens) + 128 predictions. One load
per arm, early then late, same test executable and SYCL library SHA-256
`6c7c8a6b2742a5d6ed977c653031520225bf6dc9b3b1f301adbb048b3fd52363`.
Both set `GGML_SYCL_MOE_EXEC_LATE_CLAIM=1 GGML_SYCL_MOE_PP_Q8_0_STAGED_DOT=1`;
only `GGML_SYCL_MOE_PP_Q8_0_LATE_PREFETCH` changed (0 to 1). No tracing.

| Order | Startup s | First logits s | Through 32 / 128 s | Later median / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Early | 115.888 | 9.596 | 12.502 / 18.803 | 65.509 / 71.151 |
| Late | 105.973 | 8.726 | 11.338 / 17.473 | 63.898 / 68.438 |
| Archived CPU-split reference (different build) | 118.528 | 8.316 | 10.635 / 16.217 | 58.071 / 59.577 |

Both replays matched all 31,784,960 reference logits byte for byte (`rows.bin`
SHA-256 `7c63ba94f80744b3905b90f065caac117389527b7d4b8068a09f4818a0b01fdf`).
Both kept context 1048576, 10 KV layers on host, 42 ring / 28 CPU layer-batches,
22060 MiB streamed, 699 windows, 42 exposed and zero misses. Peak sampled backing
25.30 / 25.58 GiB. Default-path B50 Mistral counted through 10 and GPT-OSS returned
one exact answer line. All four guards VALID, inner and outer exits zero.

**Keep opt-in.** Excluding startup, late reached first logits 0.870 s earlier (9.1%)
and prediction 128 1.329 s earlier (7.1%) than early. This single pair does not
isolate the effect: startup and later decode moved too, outside the prompt-only
change. Late still trailed the archived reference by 0.410 s at first logits and
1.256 s at 128. This does not establish a speedup over the default.

### Capture and profiler controls

The capture build's SYCL library SHA-256 is
`321bdcee6ae66400a1891f3e6ac249e3b4d2977dee88901e81f359b7bf1f8269`.
B70 `test-sycl-f16-dot4 --check-reference` with `F16_DOT4=capture`, `GRAPH_MIN_NODES=1`,
queue and raw kernel profiling: exact direct-legacy output at every pass, three replays
on each of four decode bindings, 23 strided submissions (19 timed, four missing timestamps)
and 85 explicit-precision controls. Fifth pass on fresh 8192 / 10240 bindings: 49.8 / 54.6 us.
No in-op growth or scratch misses. This fixture establishes the route, not model throughput.

Recounting the archived CSVs with `parse-sycl-profile-ledger.py`'s `kernel_samples`:
`dotcapture.profile.csv` has 192 successful device timings (831980 ns), 4 failures and 28 host
markers; `dotbatch.profile.csv` has 208 successful device timings (1264319 ns), no failures
and 40 host markers. The four capture failures are all on the strided primitive. Do not
compare these sums as complete GPU time or infer wall speedup from them.

## Where the time and arena bytes went after capture

B70, same capture build. One `llama-completion` per model, same code-2k and Shift inputs as the
[first diagnostics](qwen-tp42-b70.md), `-n 32 --seed 42 --temp 0 -no-cnv --no-display-prompt -v`,
`F16_DOT4=capture ZERO_ALLOC_TRACE=1 MOE_IDS_COPY_TRACE=3`. Only Shift uses spread and swap.
Both guards VALID, both exits zero. `scripts/sycl-decode-edges.py LOG --rank-edges` after four
warmup censuses: 27 complete samples per model, no missing job pairs. Means below are host
intervals; wait end bounds completion, not a device timestamp. Overlapping costs are not additive.

- Qwen4: 197 B8 calls per census. 30 `copy_src` event waits average 6.272 ms total. All feed
  CPU `SET_ROWS` views. Six inputs from splits 0, 10, 20, 30, 40 and 50 to indexer layers
  3, 7, 11, 15, 19 and 23 account for 5.710 ms. All have distinct source/destination buffers;
  that says nothing about producer completion. Preserve the fences. The 45 pool jobs begin at
  layer 25, so there is **no** layer 0 to 1 host-job interval to score. Their 10.088 ms gap
  union overlaps B8 by 0.368 ms. At call 1024 the keyed segment cache reported 942 replays.
- Shift: 144 jobs, 12.920 ms compute union. Ready to compute-start covered 1.118 ms
  (0.405 ms for gates); compute-end to signal covered 0.035 ms. These are separate from
  waiting for inputs. First gate gap 0.607 ms. Of 20.720 ms residual,
  19.442 ms is before gates, 20.564 ms is after job submission, none intersects B8. Six B8
  scheduler calls cost 0.013 ms. Removing scheduler fences cannot explain this chain. The
  driver reported 3818 evictions and admissions each, 16 transactions, 354484 us copy submit,
  13029 us remap and 800635 us total. The submit counter is **not** DMA completion.

`--gate-controls` on the same `edges38.err` finds a small control group that counting
jobs alone misses. A job can run the prologue and signal with **zero** CPU rows. The
batched kernel resets its trace before the empty-task return (`cpu-dispatch.cpp:1199`);
`cpu-expert-pool.cpp:283` records that job with zero compute duration. Require exactly
gate, up and down per layer, all empty or all nonempty, and adjacent layers. Exclude
the 0 to 1 transition. These are host signal-to-ready intervals, not kernel times.

| Previous / current CPU rows | Gaps | Mean / median us |
| --- | ---: | ---: |
| Nonzero / nonzero | 1224 | 422.29 / 401 |
| Nonzero / zero | 9 | 435.89 / 450 |
| Zero / nonzero | 9 | 460.00 / 452 |

Subtracting the ordinary median for each matching destination layer before taking the
median gives 0 and +52 us for the two small groups. The gap does not disappear with
zero CPU rows. This is not a device-only dispatch: IDs, activations and marker handoff
still run. It does not justify dropping a wait. New `pickup=` timestamps separate time
before worker entry from the input prologue. Older logs have no such split.

### Decode proposals not carried forward

`n8ok` (tracker c-xipa, branch `task/n8ok`): the worker made 158 waits instead of 493,
but still spent 77–81% of token wall awaiting completion. Waiting on the newest event
mostly combined the same blocked time. The untraced lane/master rates went in opposite
directions at 4096 and default context (9.43/9.25 and 9.43/9.84 tokens/s). The owner
rejected this lane for `tp42`; retain the branch as evidence, not a production change.

`hjny` (c-u1f4, c-61gs): the row-worker hold scheme missed its participation and compute
gates (+1.02 workers vs +1.5 required; −0.55 ms vs −1.5 ms required). The 4096-context
decode ratio was 0.933, not the required 1.05. Polling consumes CPU, but these runs do
not show that changing it shortens the critical path. Leave the scheme frozen. Both sets
of numbers are from the earlier lane gates, not measurements of the current binary.

### Worker pickup and input wait (w08y)

B70, d3d2943ac0, Shift, 64 predictions, same settings as `edges38` except no
`ZERO_ALLOC_TRACE`. `MOE_IDS_COPY_TRACE=3`, `F16_DOT4=capture`, spread and current swap.
Default 262144 context. Guard VALID, exits zero, peak sampled backing 73.61 GiB. The log
confirmed device-written input markers, 63 decode graphs, 4501 pairs, 188 ring batches
and no staging misses. This is an attribution run, **not** a speed or parity result.

`python3 scripts/sycl-decode-edges.py pickup.err --gate-controls --rank-edges`: 59 closed
censuses after skipping four, each with 144 jobs, no missing stamps or pairs. Removing
the first gate left 22.177 ms mean residual per census. In this run the following three
unions partitioned it exactly in every census; this need not hold with overlapping jobs.

| Exposed interval after previous signal | Mean / median / p95 ms |
| --- | --- |
| Until submit | 1.468 / 0 / 14.785 |
| Submit to worker pickup | 0.654 / 0.507 / 1.616 |
| Pickup to inputs ready | 20.056 / 19.941 / 21.268 |

The gate subset alone contributed 19.173 ms of the last row. Neither CPU compute nor B8
intersected the residual. For ordinary, current-empty, previous-empty and both-empty
triplets respectively, median gaps were 405 / 437.5 / 454 / 509 us (2593 / 60 / 57 / 4
samples). Compare within destination layer: median deviations from that layer's ordinary
median were +7.25 / +49.5 / +50 us for the last three groups. Even when the worker does
no expert math, the producer chain, activation and ID copies and marker observation remain.

The pickup stamp reuses `t_start` in `CpuExpertPool::submit_batch`; `inputs_ready` follows
`cpu_job_input_marker_wait` or the native event wait. A signal stamp is just **before** the
native signal call. None is a device completion clock. Next isolate producer, copy and
marker delay with external dependent markers, not a new submitter wait. Preserve last-use
and failure propagation. Compare only matched, numerically exact pairs before changing
scheduling.

`--submit-tail-us 1000` on that same `pickup.err` isolates the time **before** job
submission, excluding all intervals covered by the first gate. Nine of 59 censuses
account for 85.776 of 86.598 ms (99.1%); 45 have zero. The nine split by destination
into 40.216 ms down, 29.479 ms up and 16.081 ms gate. These unions do not overlap
in this trace, but may in others. Census 46 alone accounts for 24.961 ms. This is
not worker pickup latency or time waiting for a device marker. The timestamps do
not tell us whether the submitter was running or descheduled.

### Matched Shift gate observations (`uao4`)

B70, build `52f80ecb41`, same Shift input and 64-step settings as pickup. Force
`GGML_SYCL_QUEUE_PROFILING=1` on **both** arms. Record `MOE_IDS_COPY_TRACE=3` then
replay its targets with `=4`. Both guards VALID, both pairs of exits zero, sampled
backing peaks 75.35 / 77.95 GiB. All 64 × 248320 logits matched byte for byte
(SHA-256 `74ceee71ea5e43699845fc7e3b31f846d2e587df69d105a8fa30aee2b04f0298`).
Both reported 4501 evictions and admissions each, 188 ring / 47 CPU layer-batches,
2784 windows and zero misses. `sycl-decode-edges.py --skip 4 --details FILE` with
`--require-gate-probes` on replay: all 59 × 144 job row counts matched. All 2832
gates joined by exact host submit stamp and layer; one activation staging run and
one lease dependency each. No dropped probes.

| In-order observer interval | Median / p95 µs |
| --- | ---: |
| First observer submit to compute-tail mark | 376.823 / 4202.240 |
| Tail to activation mark | 8.854 / 10.104 |
| Activation to ID mark | 1.146 / 1.875 |
| ID to lease mark | 0.937 / 1.042 |
| Lease to input-marker mark | 0.729 / 0.833 |

The largest interval comes **before** the copy marks, even excluding layer 1
(375 µs median), including gates with zero CPU rows (374.635 µs, 65 gates outside
layer 1). The first interval includes queue backlog and observer scheduling. These
are gaps between completion bounds, not component runtimes. Do not subtract them
from host times. On the host, mean exposed gate input time fell from 19.155 to
11.842 ms but pre-submit time rose from 12.687 to 22.857 ms; residual wall gaps
were 37.881 / 39.355 ms. Host contention and the observer perturb the comparison.
No speed claim or evidence for removing the marker, lease or scheduler fences.
The private fixture rebuild overlapped part of the control load, not its decode.

Same SYCL library `ed88e5ad92d803616416c6332f70342e6f34af81b1b8c91738a034cd70ac655b`,
default switches: B70 Mistral counted through 10; B50 GPT-OSS returned one exact
`1, 2, 3, 4, 5` answer line with its embedded template, medium effort and zero budget.
Both guards VALID, inner and outer exits zero. These are correctness controls only.

### Conversion and allocation checks

The rebuilt `test-moe-pp-batched-dequant --iq4-nl-bench` also passed on B70 (guard VALID,
exits zero): all 12 parity checks including both 68-expert shapes and 129-expert tail.
Grouped conversions took 1.611–1.631 ms vs 2.209–2.211 ms for single launches on the
large shapes, with stale-output poisoning enabled. This does not measure model speed.

Allocation snapshots identify the published oneDNN pair by arena allocation ID, offset and
extent. Q4: 153 observations of +80.0 MiB = 8 to 32 MiB activation replacement plus 48 and
8 MiB at offsets 25243918848 and 25294250496. The next 51 (+80.1) include a 69760-byte
scratchpad. Shift: four +100.1 observations = 10 to 40 MiB plus 60 and 10 MiB at offsets
26595106048 and 26658020608 plus the same scratchpad charge. In both cases the 128-byte
residual is exactly the difference between the registered extent and `tlsf_allocator::round_request`
(69888 bytes at 256-byte grain). Neither activation slot grew inside an op. The batched path
actually uses the full 32 / 40 MiB; do not apply the legacy one-plane estimate to that route.
These are repeated baseline comparisons, not leaks per observation. The zero-allocation
warnings remain active.

The final B70 Qwen3.8 default-placement probe used `lazy-reclaim/attrib-prompt.txt`, 349 tokens,
`-n 2`, `F16_DOT4=capture ZERO_ALLOC_TRACE=1`, no swap. Guard VALID, exits zero. The +87.3 MiB
observation matches the host fixture exactly: 28590080 bytes for 349 x 10240 x 4 halves minus
10485760 replaced bytes, plus 73400320 bytes for the pair and 69888 for the scratchpad =
91574528 bytes. Published offsets 26537346816 and 26600261376; no KV or SCRATCH delta.

## Final binding and control checks

Review identified block graphlets without DOT4 binding identities. `e503ef3154` excludes
those nodes at record and match, and bypasses legacy unkeyed segments containing DOT4.
The host fixture tests the actual recordability predicates on mixed MoE/dot graphs with
replacement tensors. It does not run a mixed graph on a GPU. The B70 whole-graph rebind
fixture still matched every direct result, with 23 strided and 85 control calls. The oneDNN
source gate rejected all 237 mutants, including foreign engine, scratch growth and cold capture.

Final library `90d620ef75f680ec0d2ba8b1dd219319388c8cd476798c11318425f0c8f41bc0`,
`GGML_SYCL_F16_DOT4=capture` alone: Mistral B70 counted through 10; GPT-OSS B50 returned
one exact answer line using the embedded template, medium effort and zero budget. Both guards
VALID, exits zero. The long Qwen timings above predate this additional restriction.
