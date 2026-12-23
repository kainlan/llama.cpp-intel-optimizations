# Muse Glimmer 1.5 30B: Intel SYCL profile and optimization plan

## Goal and scope

Improve **text** prefill and single-stream decode on Arc Pro B70, with B50 as the capacity control. Keep the existing chat template, logits and memory ownership. This is an experiment plan, not a dispatch change. No projector, video, drafter, speculative decoding, iGPU, or cross-card copies. Do not extrapolate short-context results to the 1,048,576-token training limit.

The integration build is `14b4f5be49` (fork `98d7d182b4`, ggml-org `f863e43135`). This merge carries the fork's SYCL implementation, not a wholesale replacement with upstream SYCL. Sparse quantization IDs required wider placement masks and new BF16 op forms need explicit admission checks. Remaining upstream SYCL port review: `llama.cpp-avr3`.

## Inputs and architecture

[Unsloth GGUFs](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/2f2d818a542e31d00203291df69713c8fbbf11bf), in `/models/` with prefix `Muse-Glimmer-1.5-30B-`:

| Suffix | Bytes | SHA-256 |
|---|---:|---|
| UD-Q4_K_XL.gguf | 15,686,273,120 | `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` |
| Q8_0.gguf | 29,612,982,336 | `3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f` |

UD-Q4_K_XL is 672,473,024 bytes smaller than the published NVFP4 and has existing Q4_K matvec and oneDNN prompt routes. Prefer that headroom before KV, compute and driver reservations, particularly on the B50. This is **not** a measured win over NVFP4. File size alone cannot establish residency.

GGUF inspection: 418 Q4_K or 418 Q8_0 tensors plus 313 F32 tensors in each file. Dense, not MoE. In `src/models/muse-glimmer.cpp:74-157` the 52 blocks alternate three 2,048-token sliding layers with one global layer (39/13), 32 query heads, 2 KV heads, D=128. The sigmoid attention gate precedes O; preserve the last-token gather, post-norm, output scale and softcap. The 156 SwiGLU matrices alone account for ~11,122 / 21,009 MiB. That byte count motivates testing FFN bandwidth, not a runtime attribution.

In the route trace, M is tokens, K is input width, N is output rows. In `test_mul_mat` use **m=N, n=M, k=K**. Per layer: gate and up (K,N)=(6656,19968), down=(19968,6656), query and attention gate=(6656,4096), key and value=(6656,256), output projection=(4096,6656).

## Findings (2026-12-19)

**Use Q4 on B70 for interactive text. Q8 now opens at 4096 with default headroom (59ea76697b), but still runs part of the model on CPU.** The initial measurements below predate the placement fix; see the capacity and prompt results in steps 2 and 4. Both B70 chat arms produced a final `to=user` payload of `42` for 17 + 25. With `--reasoning-format none`, the output also contained the self channel and delimiters: not a bare-number pass. The verbose Q8 run selects the Muse Spark parser (the embedded template includes commentary; see `common/chat.cpp:1499`, `common/parsers/muse-spark.cpp:46-61`). Check the final recipient, not a substring in the analysis or echoed prompt. This is a smoke test, not perplexity, long-context, multimodal or logit equivalence. On this build the B50 Mistral continuation stopped at 10 and GPT-OSS returned the exact line 1 through 5.

### Short-context throughput

Core Ultra 7 270K Plus (24 cores), oneAPI 2026.2, Level Zero driver 1.18.40734+11, SYCL F16 on, one process per configuration, normal warmup, FA on. PP512 and TG128 are **separate** benchmark cases sharing a load, not decode after a 512-token prompt. Requested batch/ubatch 512/512; resolved ubatch 512 and 128. Numbers in tokens/s, memory in MiB. Host means both CPU-owned and SYCL-managed host weights.

| Card / model | Threads | External reserve | Device / host weights | GPU blocks | PP512 | TG128 |
|---|---:|---:|---:|---:|---:|---:|
| B70 Q4 | 4 | 2048 (default) | 14947 / 0 | 52 | 960.66 | 16.84 |
| B70 Q8 (provisional) | 4 | 3072 | 24796 / 3433 | 45 | 76.52 | 8.24 |
| B70 Q8 | 16 | 3072 | 24796 / 3433 | 45 | 130.87 | 9.67 |
| B50 Q4 (capacity control) | 4 | 3072 | 11052 / 3895 | 37 | 70.67 | 4.56 |

All four guard logs stamped VALID. B70 Q4 ended with post_throttle=1 (pre=0); don't use it as a ceiling. The Q8 four-thread benchmark produced both JSON samples and model-release logs, but I edited the running scratch wrapper and it failed parsing after the benchmark; its recorded wrapper status is 2, not a verified process exit. Treat that row as diagnostic only. The separate Q8 trace completed successfully. With identical observed placement, the 16-thread run was substantially faster than the provisional four-thread result. That makes CPU thread count a useful control, not a proven optimum. The cards and quants did not run under identical placement, so these rows do not isolate arithmetic precision.

B70 (04:00.0) started at ~31948 free; B50 (09:00.0) ~15923. Arena budgets were 29888, 28864 and 12800 respectively. One-minute host load at benchmark start was 4.25 / 6.76 / 5.52 / 5.75 in table order. Peak sampled host backing was 16.2 / 17.9 / 17.0 / 17.4 GiB, respectively. The 3072 control is deliberately conservative on B50, not an estimate of best possible fit. Don't trust “offloaded 53/53” for residency: Q8 initially moved 2942.7 MiB (six blocks) to CPU, then another 490.4 MiB to the SYCL host tier. B50 Q4 moved 3635.7 + 259.7 MiB. The bulk preload alone took 19.46 s on B70 Q4 and about 64 s on B70 Q8, outside PP/TG. No claim that file I/O, layout conversion or DMA alone caused that gap.

### Q8 capacity cliff

The default B70 4096-context chat **failed** after loading: result 19, no fit at micro-batches 512, 256, 128 or 64. Available outside the arena: 2053.8; projected spill: 2300.0 down to 2264.6, before 256 driver headroom. With `GGML_SYCL_VRAM_ARENA_EXTERNAL_HEADROOM_MB=3072` and explicit `-b 512 -ub 512` it answered correctly at 4096, with **eight** host blocks. This changed both reserve and batch policy; it is a working configuration, not an isolated proof or a proposed default.

The Q8 benchmark reserved 2565.1 for FP16 weight dequant, exactly 6656 × 202048 × 2 bytes rounded to one decimal MiB. Q4 reserved 253.5 (largest FFN matrix). The trace shows the Q8 output head taking one-token MMVQ, not a batched FP16 conversion. The reservation is intentional: `unified-cache.cpp:37681` says the load cannot rule out all-logit use. This is the first sizing question to investigate, **not** permission to delete that term.

### Attribution on B70

- **Prefill:** Q4 completed 411 oneDNN AOS matmuls at M=512 (last layer gathers after Q/K/V), 240.8 ms in labelled GEMM events. Q8 completed 315 SOA and 45 coalesced GPU matmuls, 215.0 ms in GEMM events. All 360 Q8 witnesses say FP16 dequant, not native WOQ. In the no-warmup diagnostic the PP walls were 718 and 10062 ms respectively. Similar GPU GEMM totals do not explain that gap; isolate CPU work, boundaries, first-use costs and conversion before optimizing GEMM. Do not assign the residual to the CPU by subtraction.
- **Q8 decode:** 11553 GPU matvec events in all (45 × 8 × 32 + 33 head calls including the prompt tail). Gate/up: 2880 calls, 755.1 ms, 261/263 us p50/p95, 539 GB/s of quantized weights. Down: 1440 calls, 424.7 ms, 294/298 us, 479 GB/s. Together **36.87 ms/token** or 517 GB/s, versus ~124.5 ms/token diagnostic wall. The down projection is slower per equal-byte matrix. Q, gate, K/V and FFN use SOA; O uses coalesced. The 1440 partitioned decode attention events total only 12.4 ms. Not a case for attention-first tuning at short context.
- **Q4 decode:** the 44 sampled M=1 dispatches selected AOS MMVQ. The CSV has 13350 MMVQ entries but no Q4_K AOS device row: the submit at `mmvq.cpp:5398` is not wrapped. The 1664 partitioned attention events total 16.2 ms. In a separate synchronized PP256/TG8 diagnostic, discard the first 417 matmuls (prompt including six single-row tail operations). Of 3336 TG matmuls, the 1248 FFN calls took **319.3 of 430.7 ms** in compute brackets (74%, not a share of normal wall time). Median gate/up/down: 236/235/272 us. PP's 153 full-row FFN calls took 305.1 of 403.9 ms across 411 full-row matmuls, including cold starts. Queue waits perturb execution; no separate conversion split was emitted for this route.
- **Limits:** graph-off diagnostics do not represent normal replay. The normal benches reported replay eligibility after 52/45/37 ESIMD attention nodes on B70 Q4/B70 Q8/B50 Q4; this is not replay coverage for an entire split graph. The Q4/Q8 CSVs have 909/633 failed memcpy and 104/90 failed fill timestamps. Don't use their copy totals for a bandwidth conclusion.

## Protocol and decision rules

Use one isolated worktree per independent experiment, e.g. `codescout scratch new worktree --task llama.cpp-in8o --owner decode --branch glimmer/decode`. Use `codescout scratch new build` and `codescout scratch new logs` for B and L; remove via `codescout scratch remove <path>` after committing results. For shared builds take BUILD.lock using `scripts/sycl-lock.sh`; an isolated build needs no shared build lock. Build with `./scripts/sycl-build.sh -B "$B" llama-cli llama-completion llama-bench test-backend-ops`. Before running: source oneAPI; verify GGML_SYCL and linkage. All GPU work by the lead only, serialized under /Apps/llama.cpp/GPU.lock via sycl_lock_take/release. Follow CLAUDE.md: no repeated model loads for the same test, host backing below 30 GiB after lock, monitor and abort above 100 GiB, sample five seconds after exit. Check competing load, driver, free VRAM and kernel faults. Never bypass a guard refusal. No layer-count override.

For each distinct arm set `ONEAPI_DEVICE_SELECTOR=level_zero:0` (B70) or `level_zero:1` (B50), **export** it; F is the full model path and A a unique arm name. Use the guarded Mistral and GPT-OSS checks in CLAUDE.md:117-130 before accepting timings. These are separate workloads, not multiple samples of a benchmark.

```bash
source /opt/intel/oneapi/setvars.sh --force
guard() { bash scripts/bench-guard.sh --max-wait 30 --budget 480 --log "$L/$A.guard" -- "$@"; }
# Choose one workload per invocation; use a new A for each.
# Q4 B70: unset GGML_SYCL_VRAM_ARENA_EXTERNAL_HEADROOM_MB
# Q8 B70 or Q4 B50: export GGML_SYCL_VRAM_ARENA_EXTERNAL_HEADROOM_MB=3072
# Q8 adjusted CLI: insert -b 512 -ub 512 -v after -c 4096.
# Q8 thread control: add -t 16 to the throughput command only.
guard "$B/bin/llama-cli" -m "$F" -c 4096 -st --simple-io --no-display-prompt \
  --chat-template-kwargs '{"reasoning_effort":"low"}' --reasoning-format none \
  -p 'What is 17 plus 25? Reply with just the decimal number.' -n 128 --seed 42 --temp 0
guard "$B/bin/llama-bench" -m "$F" -p 512 -n 128 -b 512 -ub 512 -fa on -r 1 -o json -v
# Diagnostic only, in a fresh shell/subshell:
(
  export GGML_SYCL_QUEUE_PROFILING=1 GGML_SYCL_KERNEL_PROFILE=1
  export GGML_SYCL_KERNEL_PROFILE_FORMAT=csv GGML_SYCL_KERNEL_PROFILE_OUTPUT="$L/$A"
  export GGML_SYCL_MUL_MAT_ROUTE_TRACE=1 GGML_SYCL_MUL_MAT_ROUTE_TRACE_LIMIT=455
  export GGML_SYCL_DISABLE_GRAPH=1
  guard "$B/bin/llama-bench" -m "$F" -p 512 -n 32 -b 512 -ub 512 -fa on -r 1 --no-warmup -o json -v
)
# Separate synchronized diagnostic (Q4 B70 only):
(
  export GGML_SYCL_DISABLE_GRAPH=1 GGML_SYCL_MMVQ_STAGE_TIMING=1 GGML_SYCL_PP_SPLIT_TIMING=1
  guard "$B/bin/llama-bench" -m "$F" -p 256 -n 8 -b 256 -ub 256 -fa on -r 1 --no-warmup -o json -v
)
```

Require exit 0, VALID, correct device, expected output and nonempty measurements. Compare to the same quant, placement, batch, context, driver and power state. Graph-off queue events attribute work; they are not wall time or proof of graph-on behavior. Do not add overlapping spans, count failed timestamps as zero, or infer complete coverage from named kernels. The trace samples the first 455 matmul decisions, not the entire decode. CLI rates include different prompt lengths and are not bench results. No across-process variance estimate: these are single observations, **not** a new performance baseline. Validate any proposed win independently before promotion under the repository's safety and baseline policies.

## Experiments, in dependency order

All IDs below have prefix `llama.cpp-`. None of these optimizations has been enabled. Start from the integration branch, not a dirty master. Each experiment should leave a small, reviewable commit with its RED evidence, GREEN check and a stop/continue decision. Rebase evidence if the selected route or host placement changes.

### 1. py0y — correctness fixtures (mechanical; after yinf)

Owner: tests only, `tests/test-backend-ops.cpp:6628,14744`. Before timing candidates, add the five distinct (K,N) pairs above × both weight types × token counts 1 and 512, F32 activation, plain non-transposed batch one. Include the output head (6656,202048) at one token for each type. RED: the existing tiny filtered tests do not prove these dimensions. GREEN: exactly 22 distinct matching passing cases per GPU, no skips, against the CPU reference at the existing NMSE bound (5e-4); check individual tuples, not just suite exit. Run by hand, serialized and monitored, with each selector:

```bash
P='type_a=(q4_K|q8_0),type_b=f32,(m=(19968|4096|256),n=(1|512),k=6656|m=6656,n=(1|512),k=(19968|4096)|m=202048,n=1,k=6656),'
# Run one card at a time. The 202048-row case initializes >5 GB of floats.
GGML_TEST_GLIMMER_MATMUL=1 GGML_TEST_SEED=42 guard "$B/bin/test-backend-ops" test -b SYCL0 -o MUL_MAT -p "$P" -j 1
```

Result (6881ea7bdf plus these fixtures, 2026-12-19): the original suite had no 6656 or 19968 matrix cases. Both B70 and B50 passed **22/22**, seed 42, guard VALID, exact tuple sets checked, no skips. The standalone op harness has no model inventory and reported two Q8_1 scratch growths against a zero plan. This is not a model residency or steady-state allocation check.

Keep plain-buffer correctness separate from a proof that the model's resident layout is exercised. Freeze the per-quant reference logits on a fixed token vector before changing dispatch; include prefill, last-row gather and incremental positions 2047/2048/2049 in the model gate. Compare against the **same** quant, not Q4 versus Q8. No new math on the strength of one arithmetic answer.

### 2. en6e — make placement and runtime agreement the first capacity gate (hardest; after py0y)

Owner: planning in `ggml/src/ggml-sycl/{ggml-sycl.cpp:16321,19853,19977,unified-cache.cpp:2262,37681,zone-sizing.cpp:209}` and `tests/test-zone-sizing.cpp:2691` under that backend. RED: feed the measured Q8 load, KV slack, compute credit, dense scratch and free space into a host-side regression: admission followed by refusal on every rung. At the smallest rung 2264.6 + 256 - 2053.8 = **466.8 MiB missing**. Vary free space one byte across the driver margin, test a second live owner, and ensure no double credit of compute. Coordinate with fkpg before changing the unconditional head reservation. Require an enforceable output-count bound across contexts and graph reuse; include all-logits, tied heads and unknown output counts as conservative controls. If no bound can be guaranteed, keep the full term.

Reuse the hold-fit calculation before committing placement. If necessary reserve enough external space or move complete dense layers through the existing planner, then re-evaluate. Do not hardcode a model, replace the driver safety floor, synthesize a new budget authority or allocate raw buffers. GREEN: automatic 4K Q8 yields the correct answer without an override on a free B70; no regression in Q4 residency, no silent CPU fallback, no steady-state growth. If genuinely infeasible, refuse early with measured terms, not after materialization. Record host weight bytes and any sustained transfer/CPU cost separately.

#### Capacity result (59ea76697b, 2026-12-19)

The **4096-context Q8 failure is fixed on B70** without a headroom override. Use the chat command above with `GGML_SYCL_VRAM_ARENA_EXTERNAL_HEADROOM_MB` unset and no batch flags. This supersedes the Q8 workaround above, not the historical measurements.

At `-b 512 -ub 64 -t 16`, the original placement still failed with result 19: plan 2568.9 MiB, measured compute 51.0 MiB already credited, 10.8 MiB shared room and 2053.8 MiB free. The 2558.1 MiB spill could not leave 256 MiB for the driver. The load now excludes from shared weight/KV capacity the portion of the merged dense hold not covered outside the arena after persistent raw allocations and the driver floor. This is not an allocation. It persists through KV refits; actual largest extent and free memory still gate the transaction. No change to MoE packing, the 2565.1 MiB FP16 head or the all-logit contract.

| B70, 4096 ctx | Shared room held (MiB) | Device / host weights (MiB) | Selected ub | Peak backing (GiB) | Final recipient |
|---|---:|---:|---:|---:|---|
| Q8 pinned 64, 16 threads | 776.9 | 25285.9 / 2942.7 | 64 | 20.6 | 42 |
| Q8 auto, 4 threads | 803.5 | 24795.5 / 3433.1 | 512 | 18.2 | 42 |
| Q4 auto, 4 threads | 0 | 14947.1 / 0 | 2048 | 15.8 | 42 |

In auto Q8 the early inventory left six blocks on CPU; the late inventory moved one more (490.4 MiB). Four additional full-attention layers ran on CPU after the explicit 16 MiB KV demotion. The 1024 trial was refused, not the selected 512. These are hybrid costs, not full offload. The scratch counters reported zero op growth; load and context allocations are not steady-state growth. All three guards VALID, throttle 0/0. B50 Mistral continued through 10 (post-throttle 1, correctness only); GPT-OSS returned exactly 1 through 5. The host sizing test passed, as did 779 source checks; the four expert-rate failures also reproduce on clean 2d4f92529c (n8fd).

### 3. in8o — isolate decode matvec time (bounded; after py0y)

Owner: `ggml/src/ggml-sycl/mmvq.cpp:5398,23424` and profiler tests. RED: a profiler test exercises Q4_K AOS, sees the dispatch counter, but has no event for the actual submit. Mirror the existing Q8 AOS wrapper at :5278 on the existing event; collect K, N, bytes and layout only with profiling enabled. No extra waits, copies, lookups in the disabled path or graph capture changes. GREEN: match counts and bytes against dispatch by shape, exclude PP's last-row tail, zero failed compute timestamps, pass shape and replay checks. Separate CPU layers from device totals.

Report median/p95 and effective weight GB/s = sum of actual quantized bytes / sum of device nanoseconds, not the mean of per-row rates. Prioritize the down projection: it reads the same weight bytes as up but runs slower on both diagnostic paths. Compare the two large FFN shapes with the projections and single-token output head. If FFN dominates, try a diagnostic-only workgroup packing change on the same layout versus the existing AOS path. Check occupancy, row tails and fused-add indexing. SOA is a **different load**, not a reinterpretation of AOS bytes; test it only if both PP and TG support the resident layout. Do not start by tuning column splits: `mmvq-launch-geometry.hpp:125` returns one chunk for rows >= CU, and even K/V has 256 rows on a 256-CU B70. Drop a candidate unless the weighted time falls at least 10% and the end-to-end gate below confirms it.

#### in8o result: reject simple workgroup packing (2026-12-19)

With `217f3f658e`'s Q4_K AOS submit (binary built on `a84ce3f5cf` with the profiler patch), the event is from the original kernel, not a marker. With profiling off the submit bypasses shape strings, device lookup and event recording. No dispatch, graph or arithmetic change. The source checks failed before the wrap; all 64 MMVQ and launch census checks now pass. Exact shape gates: B70 profile on, graph off 22/22 (six one-row Q4_K events, zero failures); B50 defaults 22/22. B50 completion and GPT-OSS checks passed. With normal graph policy and `GGML_SYCL_GRAPH_DIAG=1`, verbose Q4 B70 chat returned final recipient `42`, one full record, 40 full replays, no recording failures.

Reproduce the diagnostic above on B70 Q4 with **TG16** instead of TG32, format `json`, `GGML_SYCL_KERNEL_PROFILE_RAW=1`, trace limit **7200**. Guard VALID, 0/0 throttling, one-minute load 6.90, peak backing 17.2 GiB, free/budget 31948/29888 MiB; device/host weights 14947.1/0 MiB. There were 411 batched calls, then 6678 `dispatched-tg-fast` MMVQ_AOS rows (indices 411–7088). In dispatch order every `mulmat.mmvq.q4_k_aos` raw event matched the destination tensor, K, N and K × N × 144 / 256 bytes, and all six aggregate counts, durations and byte totals matched the raw events (239,588,444,160 bytes). No failed compute timestamps. Copy/fill failures persist; do not infer bus traffic from this.

Remove indices 411–416 (prompt tail). Device time below is **not wall time**. Median and nearest-rank p95 are microseconds per call; GB/s is summed logical weight bytes divided by summed device ns.

| TG projection | Calls | Total ms | Median | p95 | GB/s |
|---|---:|---:|---:|---:|---:|
| Query + attention gate | 1664 | 90.94 | 54.69 | 55.73 | 280.59 |
| Key + value | 1664 | 19.38 | 11.67 | 11.98 | 82.29 |
| Attention output | 832 | 50.74 | 61.15 | 62.29 | 251.48 |
| FFN gate + up | 1664 | 407.16 | 245.83 | 262.81 | 305.53 |
| FFN down | 832 | 235.46 | 284.90 | 302.08 | 264.17 |
| Output head | 16 | 37.63 | 2356.56 | 2416.35 | 321.62 |

FFN: 642.62 of 841.32 ms (76.4%). The down projection has fewer rows and a longer reduction, but the same weight bytes per launch as gate or up. A separate synthetic B70 probe used the unchanged `mul_mat_vec_q` and Q4_K dot helper with subgroup size 32, four rotating device-resident weight buffers, seed 42, two warm-up rounds and 64 measured rounds alternating 1/2/4/8 and 8/4/2/1 rows per workgroup. Full rows and N−3 rows with strided fused add (base 3, stride 8 bytes) matched one-row packing bitwise, including the untouched tail. All sizes expose at least 832 workgroups for 256 CUs; this is not a hardware occupancy measurement. Guard VALID, 0/0 throttling. Weighted mean per layer (2 × gate/up + down) was **749.34 / 748.09 / 746.45 / 749.68 µs** in 1/2/4/8 order. Best change: 0.39%, far below 10%. **Stop**: no packing knob or default change; no end-to-end gain claimed.

### 4. f5ru — separate conversion, GEMM and host execution (after py0y)

Owner: measurement first (mechanical), then **only if coverage is incomplete** a bounded instrumentation change in `ggml/src/ggml-sycl/ggml-sycl.cpp:63963` and `gemm.hpp:446`. Coordinate edits to the same translation unit with en6e; use independent worktrees. RED: existing GEMM metadata groups O and down by output size 6656, and does not give separate weight/activation conversion time. GREEN: tag the existing events with M/K/N, type, loaded layout and placement; reconcile each conversion or cache hit with the GEMM that consumed it. For WOQ expect no standalone full-weight conversion. Account for CPU-owned dense layers and graph boundaries on hybrid runs. Keep synchronized diagnostic timings distinct from device events.

Start on hybrid Q8: compare the time spent on the seven host blocks and the transfer boundary with four versus sixteen threads using a host profiler. Control for CPU affinity and placement; A/B separately from any device changes. On fully resident Q4, compare the resident-layout default against an already supported alternate, witnessing a real route change; a flag that leaves dispatch unchanged is not an A/B. Only pursue conversion overlap if conversion consumes >=15% of measured PP wall time on the critical path. Otherwise target the largest measured GEMM shapes or the CPU boundary. Budget any extra storage through unified-cache handles, charge the simultaneous peak and disallow a replicated FP16 model. Reject if a faster local path evicts more weights or hurts TG.

#### Hybrid PP512 CPU samples (59ea76697b, 2026-12-19)

B70, no override, default graphs. One model load, `-p 512 -n 0 -b 512 -ub 512 -t 4,16 -C 0xffff --cpu-strict 1 -fa on -r 1 --progress -o json -v`, normal warmup per arm. Both contexts report nine scheduler splits and the same seven host blocks (24795.5 / 3433.1 MiB device / host weights); unlike 4K chat there was no extra KV demotion. Wrapped in `perf record -k mono -e cpu-clock:u -F 199 -- taskset -c 0-15`. Slice `perf script --ns` at monotonic receipt of each timed prompt progress line for its JSON sample duration, excluding warmup. Receipt of samples_ns was within 0.4 ms of each estimated end.

| Threads | Seconds | t/s | User samples | CPU tinyBLAS Q8 | libiomp5 | Level Zero driver |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8.816 | 58.08 | 6182 | 4555 | 1309 | 132 |
| 16 | 3.977 | 128.75 | 10353 | 7265 | 2627 | 130 |

The CPU Q8 matmul accounts for 74% / 70% of sampled user execution across threads, **not** of wall time. OpenMP samples were almost entirely waits. Driver samples do not isolate transfer latency. Guard VALID, throttle 0/0, peak backing 20.4 GiB. Host load 6.47 with a concurrent build, fixed test order, no per-core sample IDs: a diagnostic, not a baseline or a reason to change the default thread count.

#### PP device split and route comparison (6c4365ae50, 2026-12-19)

B70, driver and binaries as above, default 2048 MiB external headroom. Use the guarded diagnostic setup above with `GGML_SYCL_KERNEL_PROFILE_FORMAT=json`, `GGML_SYCL_KERNEL_PROFILE_RAW=1`, route limit 950, graph disabled and a fresh output prefix per arm. Run `llama-bench -m "$F" -p 512 -n 0 -b 512 -ub 512 -t "$T" -fa on -r 1 --progress -o json -v` with normal warmup. Set `GGML_SYCL_ONEDNN_PP_MMQ_TYPES=1` except for MMQ (0). No split-timing waits. All three guards VALID, throttle 0/0, free 31947.9–31948.0 MiB, budget 29888 MiB, no scratch op growth. The two Q4 arms had one scheduler split, 14947.1 MiB resident and no host weights. Q8 had nine splits and the same seven host blocks as the CPU sample.

| Route | T | Host load / peak backing GiB | PP wall ms | t/s | Activation / weight / GEMM device ms | First to last profiled matmul ms |
|---|---:|---:|---:|---:|---:|---:|
| Q4 oneDNN AOS | 4 | 10.16 / 15.7 | 533.012 | 960.58 | 24.919 / 208.788 / 240.490 | 526.492 |
| Q4 MMQ AOS | 4 | 8.96 / 15.6 | 4867.521 | 105.19 | MMQ 4788.857 | 4861.066 |
| Q8 oneDNN SOA + coalesced | 16 | 6.56 / 17.6 | 3910.727 | 130.92 | 22.203 / 449.946 / 216.085 | 732.912 |

Match each `dispatched-legacy` M=512 trace in order to the raw activation, weight and unbatched GEMM triple. Check destination, type, M/K/N, actual layout, device placement, FP16 bytes (2MK and 2NK), non-overlapping device times and timestamp status. Both warmup and timed passes matched: 822 Q4 AOS and 720 Q8 (630 SOA, 90 coalesced), **4626/4626 events OK**, no cache hits. Drop the warmup half for the table. All 822 alternate MMQ events matched their nodes and there were no dense conversion/GEMM rows. B70 alternate shape gate: 22/22 CPU-reference cases; the standalone harness again grew its unplanned Q8_1 scratch twice. B50 profiler-off Mistral continued through 10 and GPT-OSS returned the requested 1–5 line; both VALID, 0/0.

Q4 gate/up and down weight conversions took 115.293 and 56.909 ms, versus 118.860 and 77.703 ms for their GEMMs. Weight conversion alone was 39.2% of prompt wall on the in-order queue. This merits testing bounded overlap (ek9y), **not** enabling the existing opt-in PP pipeline, whose consumption path differs and whose GPT-OSS correctness is unresolved. Q8 activation plus weight conversion was only 12.1% of hybrid wall. The first-to-last interval does not include CPU work after the last GPU matmul. Copy/fill queries failed 909/52 times on each Q4 arm and 633/45 on Q8; no transfer latency is inferred (8xh4).

### 5. b47o and fiy6 — qualify or stop

**Decision: stop without a default dispatch change.** MMQ took over nine times the prompt wall time, and workgroup packing missed the decode gate. These are single-process diagnostics with no candidate to promote. No baseline update or model-logit equivalence claim.

**b47o** (bounded; after en6e, in8o, f5ru): the dispatch owner may integrate only a measured winner in the selector, layout policy and matching support predicate. Key by capability, type, shape and residency, never model name. Cover unsupported layouts, misalignment, tail rows, last-token output and fallback. Preserve all existing non-Glimmer paths. Run both selectors, compare graph on/off for correctness, verify the actual kernel and planner summary, and use the default graph policy for throughput. Require a reproducible >=10% B70 gain on the targeted phase outside the observed spread, no repeatable loss in the other phase or B50 control and no change to reference greedy answers. A change claiming a purely mechanical speedup should be logit-identical; qualify any arithmetic change separately against a CPU reference with predeclared tolerances. Recheck Mistral and GPT-OSS against [the fork guardrails](../backend/sycl-perf-baselines.md); stop on regression, new allocation growth, unexpected fallback or driver fault. No default change on inconclusive evidence.

**fiy6** (mechanical; after b47o): record exact revisions, selectors, flags, backing, free VRAM, driver, placement per tier, answers, event coverage and paired results. Use interleaved control/candidate comparisons under comparable load. The performance document requires at least five independent processes with mean, SD and range for a published baseline. The local single-load safety rule takes priority: collect independent eligible observations over time, never script repeated model loads to fill the table. Leave baselines untouched until evidence is sufficient.

### 6. Post-merge profile: all four placements (yqhs, 8xh4)

**Use different thread counts for the two Q8 phases as the first experiment.** On both cards the 16-thread arm more than doubled prompt throughput but lost decode speed. Q4 on B70 is the only fully resident case. Units below are tokens/s; CPU graph and GPU event columns are milliseconds per 512-token prompt or per generated token, respectively. A dash means no CPU graph timing, not a measured zero.

| GPU / GGUF | Threads | PP512 | TG128 | CPU graph PP / TG | GPU PP activation / weight / GEMM | GPU TG matvec / FFN subset |
|---|---:|---:|---:|---:|---:|---:|
| B70 Q4 | 4 | 960.74 | 16.10 | — | 24.8 / 208.7 / 240.9 | 53.38 / 40.77 |
| B70 Q8 | 4 | 59.47 | 7.70 | 7863 / 74.36 | 22.1 / 445.6 / 215.7 | 47.69 / 36.75 |
| B70 Q8 | 16 | 128.28 | 6.45 | 3236 / 97.45 | 22.3 / 454.9 / 214.7 | 49.04 / 37.79 |
| B50 Q4 | 4 | 85.73 | 4.91 | 4845 / 89.27 | 56.0 / 477.0 / 455.0 | 105.49 / 79.10 |
| B50 Q4 | 16 | 185.21 | 5.14 | 1636 / 81.98 | 56.1 / 476.8 / 457.6 | 103.80 / 78.20 |
| B50 Q8 | 4 | 10.50 | 2.10 | 48325 / 428.20 | 17.3 / 233.6 / 138.6 | 44.25 / 30.14 |
| B50 Q8 | 16 | 24.85 | 1.88 | 20119 / 481.12 | 19.2 / 259.9 / 149.3 | 44.96 / 30.76 |

| GPU / GGUF | GPU blocks / scheduler splits | Device / host weights MiB | Load average at start | Peak backing GiB | Bulk preload s |
|---|---:|---:|---:|---:|---:|
| B70 Q4 | 52 / 1 | 14947.1 / 0 | 19.62 | 14.3 | 20.73 |
| B70 Q8 | 45 / 9 | 24795.5 / 3433.1 | 8.16 | 17.9 | 64.68 |
| B50 Q4 | 43 / 9 | 12609.8 / 2337.3 | 5.95 | 17.4 | 17.29 |
| B50 Q8 | 13 / 3 | 9101.2 / 19127.4 | 8.33 | 18.3 | 23.71 |

**Method and limits.** Isolated Release build of `e8bc4b5a6c`, 2026-12-19, same GGUFs, CPU, oneAPI and driver as above. Selectors 0/1, default headroom, B70 free/budget 31947.9/29888 MiB, B50 15923.1/14241.6 MiB. One guarded process per pair, all VALID, throttle 0/0; one model load each. The same revision passed 22 B70 shape checks and B50 Mistral/GPT-OSS before profiling. No fresh model-answer check here. No dispatch changes. These are **graph-off diagnostics, not new throughput baselines**. B50 Q4 now uses 1630.4 rather than 3072 MiB headroom; placement, affinity and instrumentation differ from the earlier table.

Use the guarded setup above with queue profiling, raw JSON kernel events and graphs disabled, without route tracing or timing waits. Wrap `taskset -c 0-15 llama-bench -m "$F" -p 512 -n 128 -b 512 -ub 512 -t 4,16 -C 0xffff --cpu-strict 1 -fa on -r 1 --progress -o jsonl -v` in `perf record -k mono -e cpu-clock:u -F 199`; B70 Q4 uses just `-t 4`. Normal warmup per case. PP and TG are separate contexts (resolved ubatch 512/128), 4 before 16, so load drift and order effects are possible. Slice host submits and perf samples at monotonic receipt of timed progress lines for JSON sample durations. Check against result receipt (within 0.24 ms here). Exclude warmup and PP's one-row tail from TG. Match conversions by raw event order, metadata and tensor to their timed GEMM, not by zero host-submit fields. Including warmups, all 4054 GEMMs, 8108 conversions and 263055 matvec events had positive device timings. Query failures were confined to memory operations and fills.

For hybrid cases a scratch-only copy of `ggml-backend.cpp` in the otherwise identical base library recorded steady-clock ns at split entry and immediately before and after `ggml_backend_graph_compute_async` in `ggml_backend_sched_compute_splits`. CPU calls execute synchronously; SYCL returns after submission. Preparation includes input handling, copies **and waits for prior work**, not pure DMA. Do not add GPU times to host spans. The initial external probe did not capture internal graph calls on B70 Q4 and was discarded. No additional synchronization. At 16 threads hybrid PP preparation summed to 12.3 / 13.1 / 4.0 ms on B70 Q8 / B50 Q4 / B50 Q8, versus seconds of CPU graph time. B50 Q4 TG preparation took 39.4 ms/token even though the prompt was cheap at the boundary; do not call this recoverable transfer time.

**Next experiments, in priority order:**

1. **Hybrid thread policy (f2a1).** Test graph-on CLI `-t 4 -tb 16` for Q8 against fixed widths and an eight-P-core control. This combination was not itself benchmarked. Median CPU graph time per token rose from 74 to 93 ms on B70 Q8 and 404 to 473 ms on B50 Q8. B70 had a 536 ms CPU outlier at 16 threads, but the median also worsened. Inside CPU graph windows OpenMP flag waits rose from 6.7% to 46.4% of sampled user execution on B70 Q8 and 6.3% to 40.0% on B50 Q8. These are sample shares, not elapsed stalls. B50 Q4 only gained 4.6% TG at 16; check variance before choosing a decode default.
2. **Q8 placement (rpr5) and CPU kernels (zqwo).** The largest observed FP16 weight conversion was 253.5 MiB, yet all-logits support requires 2565.1 MiB for the untiled head. Prototype a bounded full-logits head tile and recompute both the runtime charge and shared spill protection (803.5/1221.1 MiB B70/B50). Do not remove the existing reservation without a safe path for every caller. B50 Q8 still has 39 CPU blocks: at 16 threads CPU graphs consumed 97.7% of PP wall. Q8 tinyBLAS accounted for 75–76% of CPU-window PP samples on both cards. At four threads Q8 dot products took about 93% of CPU-window TG samples. Compare real FFN shapes and packing before tuning GPU attention.
3. **Resident Q4 (ek9y).** Conversion of weights cost 39.2% of B70 prompt wall; 172.2 ms of it was gate/up/down. Test bounded conversion overlap. FFN matvecs cost 65.7% of decode wall; down read the same bytes per call at 260 vs 301 GB/s for gate/up. Target the long reduction, not the rejected workgroup-packing change. Attention's measured decode event was only 0.51 ms/token.

### 7. Execution: B70 Q4 feasibility (2026-12-19)

**Stop both proposed Q4 changes at the spike.** The second queue did not hide conversion. Splitting the reduction did help the kernel but did not clear the 10% end-to-end screen. These are guarded diagnostics, not new baselines. B70 G31, driver 1.18.40734+11, source `fa5790dd74`, Release oneAPI 2026.2.1. All three guard logs VALID, throttle 0/0. No production switch or extra memory reservation.

#### P0 (p90b): next-weight conversion

Model-free replay of two PP512 FFNs per wave, shapes as in §4. Distinct in-order queues in one context, oneDNN deterministic FP16 inputs and FP32 output, one 253.5 MiB extra weight slot. Prefetch up during gate GEMM, or down during up GEMM. Start the side conversion after the current weight conversion, source readiness and the previous slot reader. Make its GEMM depend on it. Compare against ordinary serial and side-queue serial controls. Rotate four modes for eight measured rounds after warmup. Check scalar dequantization (797,442,048 half values), all 47,710,208 output floats per trial against serial, and producer, consumer and slot reuse ordering. All passed.

| Per FFN (ms) | Median device span | Median conversion/GEMM intersection | Paired device saving | Paired wall saving |
|---|---:|---:|---:|---:|
| Serial | 7.6083 | 0 | 0 | 0 |
| Side serial | 7.6829 | 0 | −0.0657 | −0.0656 |
| Prefetch up | 7.6915 | 0 | −0.0634 | −0.0631 |
| Prefetch down | 7.6588 | 0 | −0.0477 | −0.0473 |

Savings are medians of paired differences, not differences of medians. Even the best down pair saved only 0.0613 ms; §4 would need ~0.95 ms per full FFN (533.012 / 11 / 51). This tests these shapes and queue ordering, not a universal claim about the device. No reason to add P1–P4 or enable the old opt-in pipeline.

#### D0 (bgao): long reduction

Scratch probe from the production AOS Q4_K × Q8_1 dot and fused-add body. Change one subgroup per row to two alternating the 39 lane steps (20 + 19), share one partial via local memory, synchronize and add the residual once. Seed 42, four rotating weight buffers, two warm rounds, 64 alternating pairs per mode. All 32 checks passed including strided residual on N−3 rows, alias, odd block count and sentinels; worst absolute error 3.83e−6.

| Down only | Stock p50/p95 µs | Split p50/p95 µs | Ratio of summed times |
|---|---:|---:|---:|
| Plain | 261.35 / 1067.50 | 203.75 / 852.81 | 1.400× |
| Fused | 265.78 / 285.73 | 206.09 / 224.79 | 1.291× |

The plain tail was noisy. Establish the fraction separately in **one** guarded graph-off Q4 PP512/TG32 profile with §6 flags, no warmup, four workers, raw JSON and route limit 14500. Remove six PP tail matvecs: 13,344 remaining, 1,664 down (470.651 ms, 264.32 GB/s) and 3,328 gate/up (814.038 ms, 305.64 GB/s). All matvec timestamps valid, not all copy/fill timestamps. TG wall 3,226.565 ms includes diagnostic overhead. Down alone was 14.59% of that wall, giving only 3.4–4.3% projected TG improvement using 1 / (1 − f + f / speedup). Even using only 1,683.095 ms of non-overlapping matvec time as the denominator gives 27.96%, requiring 1.482× down for 10% TG, above both trials. These projections are not graph-on speedups. Retire D1–D3 without changing dispatch.

### 8. Hybrid CLI thread controls (T1, f2a1)

**No default change.** In these single trials 4/16 had the shortest combined time in all three hybrid cells. B70 Q8 had faster decode at 8/8 and faster first token at 16/16. On B50 Q8, 4/16 and 16/16 use the same PP team but differ by 17 s in PP alone. The controls are not load-matched enough for causal attribution. Treat 4/16 as a follow-up candidate, not a qualified setting.

Diagnostic CLI (`fa5790dd74` with scheduler timestamps and team observation), `-c 4096 -b 512 -ub 512 -fa on -st --simple-io --no-display-prompt --chat-template-kwargs '{"reasoning_effort":"low"}' --reasoning-format none -n 128 --seed 42 --temp 0 -v`. `taskset -c 0-15`, strict for both pools, `-t/-tb` as shown, `-C/-Cb` respectively 0xf, 0xff or 0xffff for 4, 8 or 16 workers. Linux cpu_core reported CPUs 0–7. Same 577-token chat: “Read the following neutral context silently.” then 31 lines of “The garden has trees near the river. The paths are clear.” then “What is 17 plus 25? Reply with just the decimal number.” All ended with `assistant to=user<|message|>42<|eot|>`. Graphs allowed, **zero** full or segment replays. Final placement device weights 24795.5 / 12350.1 / 8610.8 MiB respectively, constant within cell.

| Cell | TG/PP workers | PP t/s | TG t/s | TTFT s | PP+TG s | PP split ms | TG split ms | TG CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B70 Q8 | 16/16 | 92.34 | 6.35 | 6.249 | 12.389 | 2.33/323.29 | 0.90/84.15 | 100.24/117.41 |
| B70 Q8 | 4/16 | 88.03 | 6.99 | 6.555 | 12.135 | 1.68/329.40 | 0.19/78.93 | 84.68/102.5 |
| B70 Q8 | 4/4 | 48.39 | 5.24 | 11.924 | 19.363 | 1.00/741.77 | 0.36/95.37 | 106.02/244.74 |
| B70 Q8 | 8/8 | 76.56 | 7.38 | 7.537 | 12.824 | 2.21/448.50 | 0.35/71.52 | 79.38/90.07 |
| B50 Q4 | 16/16 | 100.23 | 4.21 | 5.756 | 15.012 | 1.27/12.64 | 0.69/2.73 | 129.48/154.08 |
| B50 Q4 | 4/16 | 100.74 | 4.49 | 5.728 | 14.422 | 1.31/13.49 | 0.13/0.78 | 109.16/117.66 |
| B50 Q4 | 4/4 | 61.33 | 4.51 | 9.408 | 18.052 | 0.44/31.03 | 0.14/0.78 | 107.46/119.09 |
| B50 Q4 | 8/8 | 75.48 | 4.29 | 7.645 | 16.727 | 2.61/20.98 | 0.11/2.72 | 123.29/152.76 |
| B50 Q8 | 16/16 | 13.39 | 1.55 | 43.097 | 68.232 | 41.53/12727.25 | 2.57/611.75 | 567.18/715.82 |
| B50 Q8 | 4/16 | 22.22 | 2.13 | 25.962 | 44.229 | 8.89/7007.89 | 1.28/426.69 | 420.89/449.67 |
| B50 Q8 | 4/4 | 9.81 | 2.13 | 58.838 | 77.118 | 17.79/16602.00 | 1.26/425.99 | 422.1/440.53 |
| B50 Q8 | 8/8 | 15.90 | 1.97 | 36.28 | 56.036 | 15.13/10101.09 | 1.24/474.82 | 457.49/492.36 |

TTFT is slot new prompt to first generated token, not process launch or first user-facing answer. TTFT and combined times use slot timings, 39 decode intervals. Last three columns: linear p50/p95 of individual CPU split submission-to-return spans or their sum per decode graph. Skip two warmups, count four PP graphs (65+81+427+4) and 39 single-token graphs; requested and observed teams matched for both. Guard VALID for all; post-throttle set on B50 Q4 4/4. Peak host backing ≤18.2 GiB. The worker counts do not attest each worker’s live CPU affinity. One-minute load at launch ranged from 7.03 to at least 17.69. These are not PP512/TG128 benchmarks.

### 9. CPU Q8 prompt trial (C1–C3, zqwo/l3ul/zkmp)

**Do not ship the bypass.** With 16 workers the chunked dot path beat tinyBLAS on the isolated FFNs, but the target B50 Q8 CPU prompt graph did not get faster. At eight workers even the isolated result went the other way.

C0's five Q8_0/F32 `test-backend-ops perf` cases, 512 columns, seed 42, one case at a time on CPU (`-j 1`). Pin the process to 0–7 or 0–15, set `GGML_TEST_GLIMMER_MATMUL=1` and `GGML_TEST_GLIMMER_CPU_THREADS=8` or `16`. All requested teams observed. Stock CPU library from `fa5790dd74`; rebuild without LLAMAFILE for the control. Both quantize the RHS to Q8_0; the post-conversion path changes. No Q8_0 repack kernel selected on this x86 host. Times in ms per call. The last column sums the preceding five with multiplicities **2,1,2,2,1** from the model graph (gate/up, down, query/attention gate, K/V, output); not a measured layer time.

| Workers / LLAMAFILE | Gate or up | Down | Q or gate | K or V | O | Weighted ms |
|---|---:|---:|---:|---:|---:|---:|
| 16 on | 220.21 | 200.61 | 35.10 | 2.46 | 44.00 | 760.16 |
| 16 off | 128.58 | 133.20 | 25.36 | 1.76 | 25.02 | 469.62 |
| 8 off | 228.78 | 234.20 | 46.12 | 3.19 | 44.21 | 834.61 |
| 8 on | 189.35 | 188.04 | 38.96 | 2.90 | 38.62 | 689.08 |
| 16 trial | 132.48 | 159.00 | 53.40 | 3.26 | 52.05 | 589.33 |

At 16 workers `perf record -e cpu-clock:u -F 299` attributed 50.00% of stock samples to tinyBLAS and 45.61% to OpenMP flag waits, vs 83.05% vec-dot and 12.57% waits with LLAMAFILE off. RHS quantization was 0.80/1.04%. These are process samples, not additive latencies. Peak RSS 1,104,724–1,119,260 KiB across the five perf runs.

The scratch trial kept LLAMAFILE on but skipped the **second** sgemm attempt only for 16 workers, contiguous unbatched Q8_0 × F32 → F32, 512 columns, K/N 6656/19968 or 19968/6656, AVX2 + AVX-VNNI + AVX-VNNI-INT8 without AVX512F. No new packing or persistent allocation. Stock, off and trial passed 5/5 backend cases at 16 workers. A separate seed-42 graph harness compared all 29,604,352 floats of these five plus 511-column up, 17-column down and one-column up against stock and CPU `use_ref`: bitwise equal. This checks dispatch parity, not an independent high-precision arithmetic implementation.

B50 Q8, selector 1, same §6 bench command but 16 workers only, graphs allowed, §8 scheduler probe, no kernel profiling. Each had 13 GPU and 39 CPU blocks, 9101.2/19127.4 MiB device/host, three splits, throttle 0/0, VALID. Skip the first 512-row graph and first decode warmup. CPU TG values are per-graph p50/p95.

| Arm | Launch load | PP512 t/s | CPU PP s | TG128 t/s | CPU TG ms | Preload s | Peak RSS KiB | Peak backing GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock | 3.88 | 25.10 | 19.964 | 1.923 | 469/504 | 23.764 | 29763276 | 16.92 |
| Trial | 17.54 | 21.89 | 22.964 | 1.496 | 510/1118 | 23.294 | 29763828 | 18.00 |

Different host load and the large swing even at unchanged TG rule out attributing the difference to the patch. The required reduction in CPU prompt time was absent. Stop before further model controls or greedy qualification; no model parity claim for the trial.

### 10. Q8 output head (H0–H5)

**Keep the 2565.1 MiB reservation.** The isolated row conversion and the padded product passed; an exact-sized output allocation did not pass descriptor preflight. No live route uses the new helper. No extra resident block or performance improvement is claimed.

| Caller / owner | Witness or constraint | Placement decision |
|---|---|---|
| B70 hybrid, whole SOA head on GPU, one output | `output.weight`, M=1, MMVQ_SOA | Keep decode unchanged; says nothing about other outputs |
| Same model, scored logits | Two M=32 legacy ONEDNN_SOA FP16 dequants, K=6656, N=202048 | Full; actual weight scratch peak 2,626,624 KiB, no growth |
| CPU or head bypass | No GPU head product for that call | No inference about other graphs sharing the plan |
| Split, tied, strided, unknown or different layout; precision override; capture or rebind | Not certified by the observed route | Existing plan and fallback only |

H0 used the guarded B70 64-token logit oracle, two chunks, 62 scored rows, 4/16 workers on `fa5790dd74`. The load inventory in `unified-cache.cpp` does not establish the resolved pointer, batch or graph dispatch decision. The graph-entry walk in `ggml-sycl.cpp` still counts the full dequantization. Shrinking only one estimate could force a refusal or unplanned growth.

H1/H2: 12 × 16,384 rows plus 5,440. The isolated weight tile needs 208 MiB, **not** the maximum across all owners. `46017d1fc4` checks dimensions, range and capacity. `cb2eb5cda1` takes the full SOA base, starts quant bytes at `first*K` and scales at byte `N*K + 2*first*(K/32)`. A tile-relative scale base failed even for row zero. On B70, build `tests/test-sycl-q8-scale-plane-index.cpp` with `GGML_SYCL_TEST_Q8_WINDOW_DEVICE` and link the SYCL converter, sizing and backend libraries. The fixture checked rejection, event metadata, odd starts, guards, unused tail capacity and **all 1,344,831,488 halves** of the real shape against an independent host conversion. A different signed-byte/scale generator and host `_Float16` oracle checked the same count on B50. Both exact, both guarded VALID. Without the define the test remains host-only.

H3: B70, deterministic oneDNN 3.13.2, in-order queue, FP16 inputs and FP32 output. Compared every raw float from full and tiled products with full leading dimension 202048 and a **padded** destination. Standalone FP16 M=17/32/64: all bits and guards matched, 42 valid execution intervals, injected final-element corruption detected. A second M=32 probe used synthetic Q8_0 SOA, the production full converter and H2 converter, one activation matrix and a reused weight slot under full reservation. Every one of 6,465,536 outputs (174,080 tail) matched both the untiled product and an exact integer CPU oracle for dyadic inputs. Fourteen valid GEMM intervals. No graph capture or production dispatch in either probe.

**Why stop:** for M=32 the tail descriptor has shape [1,5440,32], strides [6465536,1,202048]. Its logical span is 25,075,712 bytes. The oneDNN memory descriptor contract (`oneapi/dnnl/dnnl.hpp`, memory documentation) requires sizing by `get_size()`. It reports **25,862,144 bytes** starting at output + 196608 floats: 786,432 bytes more than remain. The same excess occurs at M=17 and 64. Clean canaries in a larger allocation do not establish a storage contract for an ordinary tensor. No partial-product fallback. No bounded placement or H5 model tests until a supported destination binding, scratch refusal and capture/rebind are proven across all eligible callers (xv82).

### 11. Integration decision (b7km)

| Selector / model | Evidence | Decision |
|---|---|---|
| 0 B70 Q4 | §7: no median PP overlap; down reduction below TG gate | Keep serial conversion and stock matvec |
| 0 B70 Q8 | §8: no stable worker winner; §10: exact-size head not certified | Keep thread policy, full head and placement |
| 1 B50 Q4 | §8: mixed widths work but load and throttle confound timings | No default change |
| 1 B50 Q8 | §§8–10: CPU trial failed the end-to-end screen; full head required | Keep LLAMAFILE and current placement |

Release build `48f05fb6c1` passed all five non-head Q8 PP512 backend cases on B70 and the host sizing, owner, scale, GEMM and MMVQ geometry gates. The earlier B50 Mistral and GPT-OSS checks were controls on the unchanged inference path, not qualification of an optimized executor.

No combined candidate survived. The checked window API, sizing helpers and tests do not change inference dispatch. The benchmark worker override is test-only; unset `GGML_TEST_GLIMMER_CPU_THREADS` and `GGML_TEST_GLIMMER_MATMUL` for normal tests. No runtime flag or rollback is needed. No baseline changes. Recheck §10 before using the helper to justify **any** memory reduction.

### 12. Hardware targets and rejected shortcuts (5umx)

Run `python3 -B scripts/glimmer-roofline.py /models/Muse-Glimmer-1.5-30B-{UD-Q4_K_XL,Q8_0}.gguf`
for the metadata checks, useful bytes and MAC counts. The script includes sources and a synthetic
`--self-test`. These are **ideal GPU references**, not predictions for hybrid execution. Compare
whole PP512 and TG128 separately. Do not lower the bar for host-placed layers, use measured copy
bandwidth as peak, or report a device kernel as end-to-end throughput.

| Card | Rated GB/s | Derived dense XMX FP16 TFLOP/s | PP512 80%, either quant | TG128 80%, Q4 | TG128 80%, Q8 |
|---|---:|---:|---:|---:|---:|
| B70 | 608 | 183.5008 | 2956.92 | 32.61 | 17.27 |
| B50 | 224 | 85.1968 | 1372.85 | 12.01 | 6.36 |

The last three columns are tokens/s. See §6 for the four measured placements. TG uses 14,916,685,472 / 28,170,967,968 useful bytes per
token, including one embedding row. PP uses 25,419,014,799,360 useful operations for one 512-token
microbatch with causal attention, last-row gather and one output. INT8 TOPS do not price an FP16 GEMM.
For PP, even a hypothetical conversion-free sequence of the 153 batched FFN GEMMs took an estimated
197.7 ms (102 × 1.184063 + 51 × 1.508750 ms from synthetic median hits), already over the **173.15 ms**
B70 whole-prompt budget. Nine paired rounds per shape with the deterministic route in §7: avoiding
conversion saved 1.141/1.091 ms per gate-up/down call, but directly unpacking without the barrier
cost 0.116/0.061 ms more than stock. An all-hit copy would not fit. These are not model timings.

**Decode arithmetic gate.** B70 Q4, Release based on `dd5f661b41`, driver 26.44.40734.11,
default graphs, guarded as above, `-p 512 -n 128 -b 512 -ub 512 -t 4 -fa on -r 1 --progress -o jsonl -v`,
one normal warmup per phase. All 52 layers on device; decode replay engaged. The control measured
958.23 PP / 16.75 TG. Two FFN rows per 16-lane subgroup sharing 16-byte RHS loads measured
961.53 / 25.46, but **failed**. All 28 synthetic add and guard cases passed; the different
floating-point grouping still changed greedy output at position 2047 (3938 to 744).

The public-API replay check used a 4096 context, batch and microbatch 512, flash attention,
one sequence, standard SWA, and the first 2067 tokens of `docs/development/HOWTO-add-model.md`
at the control commit (add special tokens, do not parse special strings). Use identical inputs
without feeding back predictions. Capture all 202048 FP32 logits after each batch: 512, sixteen
singletons, 512, 512, 494, twenty singletons. The last input ID is a held-out label. Compare the 40
rows, including positions 2046–2049. Peaks for the rejected candidate were 0.36138 absolute,
0.002396 forward KL and 0.00010269 normalized squared error, failing the predeclared 0.001,
0.000001 and 0.0000001 gates respectively. No tolerance change.

**Head binding gate.** On B70 oneDNN 3.13.2, an unshifted parent destination plus a submemory
descriptor passed all 13 M=32 descriptor checks, including resolved offsets and capacities.
Nevertheless the second tile changed column 0 row 0 from −1 to −16385. Reject this route.
In the same synthetic test, writing a compact FP32 product followed by explicit scatter passed
M=17/32/64 with both exact and guarded output, checking every element after every tile and
the unused tail. Budget another `16384 × M × 4` bytes for this buffer in addition to conversion,
output and any primitive scratch. This does not prove production graph lifetime or allow a
reservation reduction (§10).

### 13. Dense Q4_K lane dot (1706d72eb6)

The replacement changes only the AOS dense MMVQ dot. Each lane still handles eight low and
eight high nibbles; pairing words 16 bytes apart preserves the FP32 grouping. Keep the four
accumulators, leftover blocks in accumulator zero, subgroup-32 reduction, and final add. No
layout change, new allocation, environment switch, or change to the expert or SOA launchers.

Under the §12 protocol, PP512 was **962.90** vs 958.23 and TG128 **26.25** vs 16.75 t/s.
The candidate reached 26.1% and 64.4% of the ideal rates, **not** the 80% goal.
Both guards VALID, start load 5.69 vs 13.92, candidate post-throttle 1 vs control 0.
This is a single comparison, not a new baseline. The 40-row capture matched the control
byte for byte (SHA256 `ccac730b7dc72db0f55e01980ab2b1e0ee9aa8b05492abc08999ea5753e1711e`).
This is an observed match on G31, not a promise about FP contraction on every compiler.

With the §1 test filter restricted to Q4_K, n=1: B70 passed all six shapes, B50 and
CPU the five non-head shapes. Four additional B70 cases at 257 rows with 7/9/15/17 blocks
passed. The isolated dot with production Q8_1 quantization matched the previous kernel
bitwise in 84 cases per card, including strided, masked and in-place adds. B50 Mistral
stopped at 10 and GPT-OSS returned the exact count line. B70 Glimmer's final recipient
answered 42. These checks do not certify Q8 or hybrid throughput.

Repeat the §3 TG16 diagnostic with §12's model and the raw event settings in §3 (no warmup,
graphs disabled). In the measured run all 6678 Q4_K events had valid timestamps and the
six aggregate count, byte and duration totals matched. Exclude six PP-tail events. The
remaining 417 matvecs per token read 14,911,064,064 logical bytes.

| Projection | ms/token | Useful GB/s |
|---|---:|---:|
| Q and attention gate | 3.335 | 478.22 |
| K and V | 1.093 | 91.23 |
| O | 1.810 | 440.55 |
| FFN gate and up | 14.953 | 519.96 |
| FFN down | 8.205 | 473.78 |
| Head | 1.363 | 555.15 |

The **30.759 ms** matvec sum alone exceeds the entire **30.67 ms** target. The fused
norm/multiply and norm/multiply/add kernels added 1.631 ms, partitioned attention 0.484 ms,
and SET_ROWS 0.346 ms. Do not subtract graph-off profiler timings from graph-on wall time;
some operations lack timestamps. Reaching the target needs more than reducing launch overhead.

**B50 Q4 hybrid control (9xue).** With selector 1, 16 threads and otherwise the same §12
benchmark, PP512 was 190.24 → 190.31 and TG128 was 6.65 → 9.07 t/s. Both guards VALID,
throttle 0/0, launch loads 8.21 and 10.15, peak host backing 17.30 and 16.82 GiB. These
are single observations, not baselines. Both final plans placed blocks 0–42 in VRAM, 43
in the host tier and 44–51 on CPU. The late runtime reserve rose from 512 to 691.6 MB;
the earlier 44/8 count misses the host-tier block. The fragmented-split diagnostic disabled
SYCL command-graph replay despite the graph reuse counter. Neither that counter nor the
loader's 53/53 offload message establishes fully resident replay.

### 14. Four rotating accumulators (lm1y)

On the dense Q4_K AOS path with one 32-lane subgroup per workgroup, keep the §13 lane dot
but spell the four updates as one unrolled loop. The accumulator names rotate back after
four steps. Each lane rounds down **its own** trip count: at seven blocks the low half of
the subgroup runs a full group of four, while the high half takes three remainder steps.
All remainder steps accumulate into the first sum. Other launch shapes retain the original
template. No weight, scratch or graph lifetime changes.

B70 Q4, §12 protocol: **963.59 PP512 / 29.72 TG128** versus §13's 962.90 / 26.25.
The 13.2% decode improvement still leaves **2.98 ms/token** to remove for 80%. Launch load
7.12, peak backing 18.36 GiB, guard VALID, post-throttle 1 in both comparisons. These are
single observations. The 40-row capture again had the §13 SHA256. Disabling outer loop
unrolling or just changing the bound in the original template did not give the same gain.
A single-step alternative changed bits and was rejected.

The production Q8_1 quantizer plus isolated row arithmetic passed all 126 synthetic cases
on each card: nine shapes including odd block counts, each with 14 add/guard variants.
B50 Mistral stopped at 10, GPT-OSS printed the requested exact line and the B70 Glimmer
final answer was 42. The filtered backend tests passed 10/10 cases on B70 and 9/9
on B50 (omit the head), including four odd-block shapes on both. B50 at 16 threads with
the §13 hybrid placement measured **191.43 PP512 / 9.32 TG128**, guard VALID 0/0,
peak backing 17.16 GiB, launch load 6.90.

The §13 B70 graph-off diagnostic at `b46fbb9e5a` again passed the 6678-event checks.
The 417 matvecs now took **28.086 ms/token**, 87.3% of rated bandwidth for their useful
weight bytes. Gate/up and down reached 565.05 and 533.82 GB/s respectively. This is
**not** 87.3% end-to-end: the graph-on TG128 result was 72.9% of peak. No baseline change.

### 15. Isolated follow-ups, not enabled

- **Decode norms (sm29).** Of the two norm chains per block, only 102 per token had the
  five consecutive nodes and matching recorded kernels. Joining the original bodies in
  one 1024-thread workgroup matched 48 synthetic cases with disjoint buffers, including
  the real pre/post epsilons of 1e-5 and 1e-8. All six register variants changed bits.
  The joined kernel saved 2.47 µs of device time per pair, or 1.88 µs when also producing
  Q8_1. Do not project host launch savings into graph replay. In-place aliases and graph
  observers still need separate validation.
- **Prefill (oyqo).** A fused Q4_K unpack and XMX product matched all 132,907,008 half
  operands per FFN shape and a dense control using the same reduction order. It did not
  match deterministic oneDNN: 1,700,977 gate/up and 1,830,783 down FP32 results differed
  in bits. Best synthetic medians over 12 rounds were 1.529 and 2.064 ms, versus 2.519
  and 2.611 ms for conversion plus oneDNN. Both missed the 0.927 ms per-product screen.
  Retain the existing GEMM and test conversion separately.

### 16. Xe2 Q4_K AOS to half (48oq, cbe781d90f)

One ESIMD thread unpacks a complete 144-byte block into 256 consecutive halves. The four
threads in a workgroup do not share scales or need a barrier. Keep the FP32 affine transform,
round once to half, and return the actual conversion event to the dense profiler. No change
to oneDNN, weight storage or scratch. This applies to all Battlemage callers of the AOS
FP16 converter with 16-byte aligned input and output, at least 65,536 blocks and no
partial workgroup. The other paths, including the SOA converter, are unchanged.

| Q4 model, §12 flags | PP512 before → after | TG128 before → after | Launch load | Peak backing | Throttle |
|---|---:|---:|---:|---:|---:|
| B70, 4 threads | 963.59 → 1171.48 | 29.72 → 29.79 | 4.87 | 16.92 GiB | 0/0 |
| B50, 16 threads | 191.43 → 204.69 | 9.32 → 9.57 | 4.96 | 16.91 GiB | 0/1 |

After-run telemetry above. Both guards VALID, same placements as §14, single comparisons,
not baselines. B70 PP time fell from 531.35 to 437.06 ms. The small TG differences are
inconclusive. The B70 result represents **31.7% PP and 73.1% TG**, not the 80% target.

The separate §13 diagnostic recorded all 411 activation conversions, weight conversions
and GEMMs at M=512. Weight conversion fell from 208.67 to 116.65 ms, including 172.16
to 96.12 ms across 153 FFN matrices. Total GEMM time was 241.30 versus 239.60 ms. Even
without any conversion, this GEMM time alone exceeds the 173.15 ms whole-prompt budget.

Run `test-sycl-q4-k-f16` for output bits, guards and event identity across the size and
alignment boundaries. It passed on B50. The extended isolated check passed on both cards,
including the 106,496-block projection. Both passed the five §1 Q4_K PP512 shapes and the
§12 B70 capture matched §13 byte for byte. Mistral, GPT-OSS and Glimmer answers were
unchanged. No Q8 improvement is claimed.

### 17. Testing the remaining budget (47dv, j5jn)

**PP512.** For the five batched (K,N) shapes in §1, compare the deterministic oneDNN
primitive with and without the leading size-one dimension, both operand orders, and
rank-two M tiles of 256 and 128. Same FP16 inputs and FP32 destination, no conversion.
One warm-up, 16 balanced rounds; check every float and guards on the first and last
iterations. Weight the medians by 102 gate/up, 51 down, 103 query/gate, 51 output and
104 key/value calls. B70, guard VALID 0/0. The original descriptors cost 239.93 ms.
Taking the fastest exact result per shape gives **232.50 ms**, including 191.88 ms for
FFN alone. Even ignoring parity gives 223.48 ms. The faster M=256 down product changed
1,834,849 floats. Reject these descriptor and tiling changes; these are estimates from
synthetic GEMMs, not a limit on other algorithms.

**TG.** Replay an eight-layer synthetic graph on B70 with Q, K, V, attention gate and
FFN gate/up projections only. Change the two inputs per layer each round. Compare all
389,120 output floats with separate quantization and matvecs; four warm-up and 48 balanced
measured rounds, three replays per sample. The first probe attributed 6.70 µs/layer to
reusing the Q8_1 input alone. With separate guarded output slices, grouping QKV and FFN
gate/up saved a paired median 18.79 µs/layer (48/48 wins), about **0.98 ms/token** if
all 52 layers qualify. Both guards VALID, post-throttle 1. Grouping the attention gate
too gave 24.89 µs/layer but would move work across attention and the last-layer gather.
Leave it separate. These projections exclude interleaved operators and recording costs.

### 18. Grouped Q4_K decode (j5jn, 87be20f40a)

For one-token Glimmer decode, schedule independent Q, K and V products before their
consumers, before allocation. Packed weights and transformed branches keep the original
schedule. During whole-graph recording on one Xe2 GPU, adjacent QKV or FFN gate/up products
can share one quantization into the existing planned Q8_1 slot. Keep the ordinary AOS dot,
separate output slices, and the graph's leases on device weights, compute and scratch.
A mapped file is not evidence of residency. Reject missing, host, reordered or unready
weights and overlapping outputs. No activation reuse across groups or replays.

**Route check.** The first capture matched §13 but never grouped: the mapped source buffer
failed the device-buffer check. With the resident weight lookup, the §12 B70 capture with
`GGML_SYCL_GRAPH_DIAG=1` recorded 156 triples and 156 pairs across three recordings and
30 full replays. All 40 rows matched §13 byte for byte. Run `test-sycl-q4-projections`
to check both sizes on changed activations and output guards; passed on both devices.
`GGML_SYCL_FUSION_MASK=0xff` disables grouped dispatch, not the builder's ordering.

| §12 Q4 benchmark | PP512 before → after | TG128 before → after | Launch load | Peak backing |
|---|---:|---:|---:|---:|
| B70, 4 threads | 1171.48 → 1170.52 | 29.79 → 30.49 | 5.40 | 16.23 GiB |
| B50, 16 threads | 204.69 → 202.38 | 9.57 → 9.44 | 5.75 | 15.57 GiB |

Both after-runs VALID, throttle 0/0. B70 timed run: 104 projection alias checks, none
declined. Decode saved **0.77 ms/token** in this comparison, reaching **74.8%** of peak,
still 2.13 ms/token over budget. B50: fragmented split, no projection checks. No hybrid,
prefill or Q8 gain claimed. Single observations, not baselines. Mistral stopped at 10,
GPT-OSS gave the exact count line and Glimmer answered 42.

**Joined norms (d9mt), not enabled.** Replay the §15 joined SLM body without quantization
against two disjoint reference launches. Both outputs and guards matched in 336 cases:
16 inputs × three pre-norm epsilons × seven placements (either output may reuse the
activation or residual input, but outputs cannot overlap). B70, guard VALID 0/0. On 102
pairs reusing disjoint buffers, four warm-ups, 48 balanced rounds and four replays per
sample, median time fell from 877 to 620 µs (48/48 wins). This isolated result does not
establish live-range eligibility or end-to-end savings.

**Exact activation sums (eqja), not enabled.** Store four signed 16-bit sums per Q8_1
block alongside the quantized input. Each sums the same eight signed bytes as a lane's
two dot products against ones. Never substitute the rounded FP16 block sum. Using §17's
replay protocol with the grouped §18 schedule, this saved a paired median 3.72 µs/layer
(0.19 ms over 52 layers). A second mix of five down products plus one head saved 31.55 µs
per mix; that is **not** the model's layer ratio. Both comparisons won 48/48 with exact
outputs and guards, VALID 0/1. Neither establishes a 2.13 ms saving or justifies increasing
the scratch plan. No production change.

### 19. What must change for PP512 (47dv, acqj)

The §12 command now reports a `prompt_budget` under each PP512 card. Neither the targets
nor the useful work changed. Count only the 411 M=512 products before the last-row gather:
24,710,479,872 weights. Ignore six one-row products, attention, activation conversion and
all other work for this screen.

| Ideal GPU | Whole prompt budget | Batched products at FP16 peak | Write expanded weights at rated bandwidth |
|---|---:|---:|---:|
| B70 | 173.15 ms | 137.89 ms | 81.28 ms |
| B50 | 372.95 ms | 297.00 ms | 220.63 ms |

**Serial expansion.** If all 49,420,959,744 bytes of FP16 weights must be written to VRAM
once without overlapping compute, even ideal B70 products plus writes take 219.18 ms.
This is conditional, not a measurement of DRAM traffic or a bound on cache-resident,
fused or overlapping work. With peak compute, B70 has at most 35.26 ms for everything
else. An expansion-only improvement cannot close the gap with the measured GEMMs.

**Physical transpose.** Repeat §17 on B70 with M=512, rank three, both operand orders
and all four combinations of physical FP16 transposes. Exclude transpose costs. Guard
VALID 0/0. Original descriptors: 232.73 ms. Fastest exact choices: 210.92 ms. Ignoring
parity: 207.58 ms. Weight-first with transposed weights and ordinary activations was
exact for both FFN shapes (1.099063 and 1.218333 ms), but the 153 FFN products alone
cost 174.24 ms. That same layout changed 109,726 K/V output floats in the 256-row case.
Do not transpose the production weights.

**Hybrid Q8.** The §6 B50 placement leaves 39 blocks on CPU. Even excluding the entire
last block, 38 full FFNs require 38 × 3 × 6656 × 19968 × 512 × 2 operations. Giving them
all 372.95 ms requires **41.60 TOPS**. The §6 CPU set (0–15) sums to 81 GHz using each
core's individual maximum from `lscpu -e=cpu,maxmhz` (six at 5.4, two at 5.5, eight at
4.7). Even at those clocks the AVX2/VNNI dot path would need 8.02 full 256-bit byte dot
instructions per core per cycle, at 32 MACs each, before scales, loads and reductions.
See `tinyBLAS_Q0_AVX::updot` in `ggml/src/ggml-cpu/llamafile/sgemm.cpp`. This is a
required rate for that placement and algorithm, not a new CPU benchmark. GPU kernel
tuning alone cannot address the measured 20.12 seconds in CPU graphs.

**CPU issue-rate check (hb76).** The Release library's Q8_0 × Q8_0 tinyBLAS uses VEX
`vpdpbusd` on YMM registers. In a register-only loop, use 14 independent destinations
and two fixed sources. Unroll 12 times and execute four million iterations. Force
`{vex}` in Intel syntax and verify all 168 dot encodings start with C4: the assembler's
default EVEX encoding does not run here. With `taskset -c 0` and then `-c 8`, measure
`perf stat -e cycles:u,instructions:u`. The 672 million dot instructions took
343,876,259 P-core and 336,358,852 E-core cycles (1.95 and 2.00 dots/cycle).
This is not a formal issue limit. Even extrapolating two dots per cycle at individual
maxima gives 10.37 TOPS for cores 0–15 and 15.18 TOPS for all 24. Neither suffices
for the B50 Q8 host FFNs. A register-only dot loop omits the scale work, conversion,
reduction and data movement of the actual kernel.

**Decode layout check (xpog).** On the §18 grouped projection mix, split each 144-byte
block into 16-byte header and 128-byte payload planes. Test unmodified payloads and a
permutation placing each subgroup's 32 lane words together across two adjacent blocks.
Both produced identical outputs in the §17 synthetic replay protocol. B70 VALID 0/1:
351.48 µs/layer baseline, 393.67 and 353.45 µs respectively (0 and 17 wins in 48).
Reject before changing the stored layout or converter.

### 20. Attention gate scheduling (vp8t)

The §17 fourth projection need not cross a gather. For direct, separate one-token
Q4_K projections, expand the gate from the same normalized input with QKV before
allocation. This keeps the gate result live across attention. Leave the last gather
and transformed branches alone. Record the four products under the same §18 checks,
including the fourth weight, output, leases and alias spans.

**Correctness.** On B70 the §12 capture against `ad38e09c7f` went from 156 triples to
153 quadruples and three triples (layer 51), with 156 FFN pairs in both. Both passed
three recordings, 30 replays and the §13 SHA256. The unchanged 312 alias checks alone
would not distinguish these schedules. The extended projection test passed on both
cards: swapping K/V weights or moving the V or gate output must invalidate replay. After
poisoning earlier uploads, same-name pinned products ran directly. Glimmer answered
42 and the Mistral and GPT-OSS controls passed.

**Performance.** Single guarded §12 B70 runs, control then candidate. PP512
1170.65 → 1169.56 t/s, TG128 30.20 → 30.49 t/s. Launch load 7.22 / 7.12, peak
backing 16.83 / 16.90 GiB, throttle 0/0 and 0/1, both VALID. Observed decode saving
0.320 ms/token, consistent with §17's 51 × 6.10 µs estimate. This is still only
74.8% of rated bandwidth (2.126 ms/token over budget), not an improvement over the
historical §18 point or evidence of a prefill gain. No Q8 or hybrid rate claim.

### 21. Contiguous activation staging (lcg6)

For aligned contiguous F32 → F16 on Battlemage, each ESIMD work-item converts
128 elements. Use eight per workgroup, ≥ 2²¹ elements and no partial groups.
Keep the destination, queue and activation event; strided calls are unchanged.
B70 synthetic, 512 rows, eight rotating buffers, 64 balanced rounds: paired savings
16.93 / 49.38 / 10.94 µs for widths 6656 / 19968 / 4096, all 64 wins per width.
On both cards `test-sycl-q4-k-f16` compared device bits (including arbitrary FP32
patterns), guards and event classification against an unaligned scalar reference.
With `SYCL_UR_TRACE=2` on B70, the 2²¹ and 6656 × 512 aligned cases launched
16384 and 26624 work-items in groups of eight; all other activation cases used 256.

Single §12 runs before → after on B70 Q4: PP512 **1169.56 → 1197.68** (+2.40%),
TG128 30.49 → 30.34 (−0.51%). After: VALID 0/0, load 6.34, peak backing 16.93 GiB.
No decode gain expected or claimed. §20 route and logits unchanged. Mistral,
GPT-OSS and Glimmer controls passed.

**Remaining gap.** On the §20 build a separate TG-only host trace bracketed
`llama_process`, graph compute, graph submit and synchronization. After warmup,
one direct call (34.235 ms), then first submit (48.924 ms), then 126 calls
averaging 32.642 ms. The direct and recording excess over that mean cost just
0.140 ms/token. From graph submission start to sync completion averaged 31.912 ms
on those 126 calls, already over the 30.668 ms budget. These are elapsed spans,
not kernel times. Trace residual 0.246 ms of 4196.274 ms. No extra waits.

The §15 prefill follow-up (47dv) reached 183.42 TFLOP/s with four independent
register-only FP16 DPAS chains, but at best 89.78 / 78.70 TFLOP/s with actual
fused gate/up and down arithmetic. Changing grid order or sharing activations
across two weight tiles did not pass either the speed or oneDNN bitwise gate.
With repeated input tiles, splitting K at a tile-dependent boundary and adding
two FP32 partials reproduced the non-linear oneDNN classes (srtn). This is a
diagnostic fingerprint for these shapes and driver, not a portable schedule.

### 22. Register-resident decode RMS (khwn)

For a single 6656-wide row on Battlemage with full-width operands, SG32 and 1024
work-items, keep six or seven values per thread and use local memory only for
32 partial sums. Keep the reduction order, the two existing launches, both live
outputs and their alias checks. A synthetic replay of 102 pairs saved a median
399 µs (48/48 wins). Joining the launches saved 568 µs but would also change
fusion eligibility and buffer lifetimes. Only the separate kernels shipped.

`test-rms-norm-mul-add-broadcast` passed 22 checks on both cards, comparing both
outputs bitwise to duplicated SLM rows. B70 UR tracing confirmed both new launches.
The §12 capture matched all 40 rows, with three recordings, 30 replays, no alias
refusals and no copies outside materialization. All three model controls passed.

Single §12 B70 Q4 observations from §21 to this change: TG128 **30.34 → 30.86**
(+1.71%), PP512 1197.68 → 1195.06 (−0.22%). After: VALID 0/0, load 6.92, peak
backing 15.58 GiB. At 75.71% of peak, decode still needs 1.74 ms/token to reach
80%. Prefill is at 32.33%; no prefill gain is claimed.

### 23. Negative results after the register change (B70 Q4)

- **Host policy (fo6r).** On the §21 trace, scheduler entry to submission averaged
  0.699 ms on the 126 steady calls. Skipping the host-input walk when no opt-out
  or diagnostic consumed it preserved all 40 logit rows and the model controls.
  One §12 comparison to §22 gave 1196.64 PP512 and 30.74 TG128 (VALID 0/0).
  No decode improvement demonstrated; restored the original policy.
- **Row order (g28h).** Interleave output rows across 4, 8, 16, 32 or 64 stripes.
  With the §17 replay protocol on grouped projections, all results and guards
  matched. Best paired median savings: 0.799 µs/layer for gate/up and 0.434
  for Q/K/V/attention gate (VALID 0/1). Not enough to change dispatch.
- **Prefill reduction (htse).** Apply the §21 fingerprint to non-repeated inputs.
  The fused in-loop restart failed even with exact unpack-only half bits.
  Separate accumulation phases followed by one FP32 add matched deterministic
  oneDNN for all 10,223,616 gate/up and 3,407,872 down floats. Unsplit controls
  differed only in the 31 split tiles per shape. Four balanced rounds, VALID 0/0:
  54.02 / 45.27 TFLOP/s fused versus 95.41 / 90.40 for oneDNN without conversion.
  This is a shape- and driver-specific diagnostic, not a production split map.

### 24. B70 correctness diagnostics (2026-12-20)

These are synthetic checks on driver 1.18.40734+11 after verified B70 recovery,
not clean-boot timings, model results or changes to the §22 baseline.

- **Replay identity (nmey).** With the same test executable (f97798b3f8), change
  only the normalization scale binding, keeping the shape and projection input
  slice fixed. The original library reused the key and returned +25.9984 where
  the sign should have reversed. Including the single-row RMS, MUL and ADD
  bindings in the decode key passed both device replay and pinned-host fallback
  checks. This candidate still needs the model gates before integration.
- **Combined decode (rsan, qxqf).** Residual ADD, normalized MUL and Q8_1 bytes
  matched the separate kernels in 8,192 cases (eight alias layouts, four epsilon
  pairs, 256 inputs). All 384 missing-write and guard controls were detected.
  A separate 52-layer synthetic graph with eight rotating weight slots matched
  across six inputs, including distinct K/V indices. Compare the joined path
  against separate launches; the matvec-only control consumes reference
  activations and must leave the initial KV cache unchanged. This does not
  establish how many joins the production allocator and graph permit.
- **Half conversion oracle.** At layer 2, column 469, the device converted
  `0x1.f7ead4p-17` to `0x1.f8p-17`, while oneAPI 2026.2 host `sycl::half`
  returned `0x1.f6p-17`. Use independent nearest-even half bits for Q/K/V.
  Across 317,430 signed endpoints, midpoints and adjacent floats, host
  `_Float16` matched the oracle; the SYCL host conversion differed 6,144 times.
  No GPU arithmetic was changed to make the comparison pass.
- **Shared-memory prefill (fksd).** With the §21 split map, the cooperative
  unpack matched all 132,907,008 half operands per FFN shape. Both executions
  matched deterministic oneDNN on all 10,223,616 gate/up and 3,407,872 down
  floats. The unsplit control differed on 1,700,977 and 1,830,783 floats,
  respectively, confined to split regions. This does not prove a portable map
  or that either shape meets the 146.80064 TFLOP/s threshold.

### 25. Joined-prefix diagnostic branch (not qualified)

**Decode.** On `glimmer/rsan-diagnostic`, b208c754da keys the single-row bindings
from §24. efc726cf1d also keys pointwise use counts. A scheduler view borrows
these counts from its parent: adding a consumer *outside* the split can make
the first RMS, its MUL or the second RMS observable. All three changes collided
before the fix in a host test of the extracted key with synthetic storage IDs.
The fixed key distinguished all three, with identical local structure and bindings.
The view test in `test-sycl-q4-projections` checks key invalidation, not execution
of a second split.

5aa087fce7 combines the two norms, residual addition and Q8_1 packing only
when the following grouped projections qualify. Both the residual and the
normalized row must be written. Count checks alone accept four bad wirings:
the skip reads the first RMS, or the second scale reads one of the first three
nodes. Require all four external inputs to come from outside the prefix.
Host admission passed 142 checks. The isolated kernel built from the new
header passed the §24 B70 bit and guard tests, not an end-to-end speed gate.

**Do not count fallback as fusion.** With only a device buffer marked WEIGHTS,
the reference backend passed five poisoned-input calls, including three
replays, but had zero grouped launches. For the resident-weight test verify
each device AoS lease and require the grouped marker for both libraries.
Require the joined marker only for the candidate, absent with either norm
site masked or a matching skip filter. Check all projection rows, both prefix
outputs and a later residual consumer. This test and the §12 model gates are
still outstanding. A recovery preflight refused the resident test before launch.

**Prefill.** A separate offline schedule (47dv) shares each decoded weight
tile across 512 tokens. Retain both 256-row reduction cuts even when they
differ. The host layout check matched 1,048,576 half values and rejected
nibble, split and activation-load mutations. The G31 parity and timing builds
had identical candidate machine code, 256 registers and 32 KiB shared local
memory. These are compile and layout results, not device parity or throughput.
Keep the §24 half and float comparisons and the 146.80064 TFLOP/s per-shape
screen before considering any integration.

### 26. Clean-boot retest of §25 (diagnostic branch only)

**Decode.** With the resident AoS fixture, the reference and all five
candidate controls grouped, but only the unmasked three- and four-projection
candidates joined. Each ran five calls with three replays. Retire direct-stage
mirror leases before retiring the fixture's weight buffer; otherwise even
the reference leaked leases. All six controls finished with zero dense entries.

The first B70 §12 capture (5aa087fce7) grouped 312 times but joined only
153 FFN prefixes. The other 153 attempted joins declined and retried the
projection gate: 465 checks are not 465 launches. The allocator can place
the final normalized row partway across the previous skip row. In e5854d1a8c
only this pair can overlap at an offset. One workgroup reads the entire skip
before the second reduction's barrier, then stores the normalized row. The
residual store precedes that barrier and gets no such exemption. Do not apply
this to a multi-workgroup kernel. On each card, 24 placements × four epsilon
pairs × 64 inputs matched bytewise, including guards and shifted skip edges.
Both signs of 4, 128, 8192 and 26620 bytes were tested.

The second capture recorded all 306 joins (Qcur 1–51 and FFN 0–50, three
recordings), 312 grouped projections and no declines. Both captures matched
the §13 SHA256 across all 40 rows with 30 replays. The projection regression
passed on both GPUs. Mistral stopped at 10, GPT-OSS printed the exact count
line and Glimmer answered 42 for each build.

| Single B70 Q4 §12 observation | PP512 | TG128 | Load | Peak backing | Throttle |
|---|---:|---:|---:|---:|---:|
| FFN joins only | 1195.80 | 30.89 | 1.98 | 10.69 GiB | 0/0 |
| Both sets of joins | 1198.55 | 30.99 | 2.50 | 10.41 GiB | 0/1 |

Both guards VALID. The latter checked 104 groups and 102 prefixes with zero
declines, a single Q8 scratch allocation and no growth. The difference is
only 0.107 ms/token in single observations, not a demonstrated speedup.
At **32.43% PP and 76.03% TG**, the gaps are still 254.03 ms/prompt and
1.60 ms/token. No baseline change or inference about hybrid or Q8 rates.

**Synthetic screens, not additive savings.** B70 driver 1.18.40734+11:

- qxqf (§24), 24 balanced rounds, VALID 0/1. Separate launches, combined
  launches and products alone took median 30.076, 29.189 and 27.593 ms.
  The combination also joins Q/K transforms, cache stores, attention gating
  and SwiGLU packing. It saved a paired median 0.889 ms (24/24 wins) over
  separate launches, including work already joined above. All observables
  matched, including updated KV and the unchanged products-only KV control.
- 8dyj, same 52-layer projection mix, eight rotating slots and changed
  inputs. Check every output and every byte of Q8_1, including scales.
  The ordinary path won all 24 comparisons against every variant, VALID
  0/0. Median ms: ordinary 27.729, explicit default loads 28.288, uncached
  L1 with cached L3 31.258, streaming with cached L3 28.579, uncached at
  both levels 408.926, streaming with uncached L3 111.092. Reject all.
- 47dv (§25), 12 balanced rounds, VALID 0/0. All half operands, FP32 output
  bits and guards matched; the linear negative controls reproduced §24.
  Gate/up and down median TFLOP/s respectively: cooperative unpack (fksd)
  73.20 and 59.73, shared across 512 tokens (XMX2) 102.74 and 74.34.
  The oneDNN event alone measured 119.79 and 92.53, excluding conversion.
  Neither candidate met 146.80064 on either shape. No production dispatch.
- oga1, same protocol as 8dyj, VALID 0/1. Prefetch one aligned cache line
  per active lane, at most 18 complete lines within a row, starting 2, 4,
  6, 8 or 16 Q4 blocks ahead of each eight-block group. Verify the prefetch
  in the linked ISA. Every variant was exact but lost all 24 comparisons.
  The best (four blocks ahead) took 30.146 ms versus 28.141 without hints.
- 90w4, same protocol as 47dv, VALID 0/0. Replace each 2D activation load
  with four linear 512-byte loads from a prepacked pair of 32-row K16
  panels. All activation readbacks, weight bits, outputs and guards matched.
  Even excluding packing, the medians fell from 102.65/72.60 to 88.57/68.71
  TFLOP/s for gate/up and down. Reject before changing activation storage.

### 27. Gate packing before O and down (3qsa, diagnostic branch)

**Decode.** While recording with bit 8 enabled, match the adjacent sigmoid,
multiply and output projection, or split SwiGLU and down projection. Write
the same intermediate floats and pack the product into the existing Q8_1
slot. Keep the sigmoid division and SiLU division distinct. Load both inputs
before same-lane stores; never allow sigmoid to overwrite the attention input.
The matvec remains a separate launch. Key sigmoid and GLU bindings even on
fallback. No stored weight, quantization or planner change.

- B70 52-layer synthetic replay, already joining 102 norm pairs. All four
  arms matched on six inputs before timing, including all intermediate
  floats, Q8_1 bytes, KV rows and logits. Eight mutations detected. In 24
  balanced rounds the separate median was 29.862 ms. Paired median savings
  for SwiGLU only, attention only and both: 0.060, 0.182 and 0.286 ms,
  respectively. Each won 24/24, VALID 0/1. Do not add these savings.
- On both cards the isolated production packer matched separate device
  kernels for 160 inputs/layouts including in-place cases (180 corruption
  checks per card). The projection replay test passed both new widths,
  output guards, nonzero minima and same-shape producer rebindings.
- The B70 §12 capture recorded each of the 52 O and 52 down gates three
  times, in addition to the 306 norm joins and 312 sibling groups. All 40
  logit rows matched §13 byte for byte, three recordings and 30 replays.
  Mistral stopped at 10, GPT-OSS gave the exact count and Glimmer answered 42.

One B70 Q4 §12 observation: PP512 **1198.83**, TG128 **31.32** t/s. VALID
0/0, load 3.06, peak backing 10.43 GiB. The timed run checked 104 gates,
102 norm prefixes and 208 projections with zero declines. The Q8 slot had
one allocation and no growth. Relative to §26 the observed difference was
0.345 ms/token (1.08% higher TG); a single comparison is not a baseline.
Still **32.43% PP and 76.85% TG**, 253.93 ms/prompt and 1.258 ms/token over
budget. No B50 or Q8 throughput measurement.

**Rejected synthetic alternatives, B70.** All passed the untimed device
bit and guard checks. No dispatch changes for these probes.

- f48q: §26 projection mix, constant loop lengths for 16, 26 and 78 blocks.
  Preserve each lane's tail and accumulator order. All five variants lost
  all 24 rounds. Best (unroll four) 28.476 vs 28.273 ms, VALID 0/1.
- nm5k: 48 linear and 30 split gate/up stripes in separate launches,
  counting the gap. All 26 down stripes require splitting; keep XMX2 there.
  Twelve balanced rounds, VALID 0/0. Gate/up and down medians 97.59/72.93
  vs original 98.89/73.24 TFLOP/s.
- p7uh: seven dense DPAS schedules with both inputs prepacked for free,
  no SLM, same §21 cuts. The linear controls reproduced the §24 mismatches.
  Eight balanced rounds, VALID 0/0. Best exact gate/up and down medians
  91.03/75.53 vs oneDNN event alone 98.47/89.99 TFLOP/s. Both prefill
  screens missed 146.80064 TFLOP/s even before other prompt work.
- ddqm: repeat §18's signed sums in the 52-layer replay, now with both
  §27 gate joins. Keep the head and unjoined producers unchanged. Check
  each sum independently from the eight signed codes; 14 mutations caught.
  In 24 balanced rounds (VALID 0/1), paired median savings were −0.040 ms
  for the 102 joined norms, 0.096 ms for the 104 gates and 0.086 ms for
  both (4, 24 and 24 wins). None reached the 0.15 ms screen. Do not
  extrapolate the five-down-to-one-head mix or extend production scratch.

### 28. Head normalization and KV writes (8n7s, 2s8g, diagnostic branch)

Combine adjacent Q and K head norms, scales and optional RoPE during
recording (fusion bits 4 and 8). Keep both float products. Include the
two row writes only for supported tiered KV bindings, using independent
indices. Include the Q cast only if its destination is safe. Keep the
existing attention kernel and mask. Cache buffer owner and base only
within a key walk, never tensor offsets or weight keys across tokens.

- B70 synthetic 52-layer replay against §27: in 24 balanced rounds, paired
  median savings were 0.188 ms for Q/K, 0.278 with stores and 0.330 with
  stores and cast. Each won 24/24, VALID 0/1. All intermediates, packed
  activations, KV and logits matched on 28 inputs.
- B70 §12 capture: 156 joins, all with KV, 153 with cast (not layer 51).
  Three recordings and 30 replays; all 40 rows matched §13 byte for byte.
  Mistral stopped at 10, GPT-OSS printed the count, Glimmer answered 42.
- One §12 B70 Q4 observation before the staged-input review fix below:
  **1197.53 PP512 / 31.96 TG128**, 53/53 layers, VALID 0/0, load 4.28,
  peak backing 11.72 GiB. 52 head checks, 104 gate packs, 102 norm
  prefixes and 208 projection groups, no alias declines or Q8 slot growth.
  **32.40% PP / 78.41% TG**, 254.39 ms/prompt and 0.623 ms/token over
  budget. Not a baseline or an isolated timing of either change.
- A host position or row index can get a different staging owner with the
  same shape. Include that owner in the key and publish the post-stage
  key when recording. Device and plain CPU rebind tests passed on both
  cards, including refresh without rebind. Repeated the B70 capture after
  this fix: identical rows, joins and replay counts.

**PP (47dv).** With free packed inputs, compare 2 KiB transfers, L1
prefetch, K64 pipelining and a 64×32 tile reusing weights. B70 VALID 0/0,
12 balanced rounds per shape, all bits and guards matched and both linear
controls reproduced the §15 failures. Best new gate/up and down medians
61.34/62.47 TFLOP/s vs XMX2 94.69/75.19 and the oneDNN event 98.68/92.62.
All miss the 146.80064 screen. No prefill dispatch change.

### 29. Split down projection (9kjd, G31 diagnostic branch)

For a single grouped projection with 78 Q4_K blocks and 6656 rows, two
SG32 subgroups process each row. Keep (a,b) and (c,d) separate for nine
iterations. SG1 publishes c+d and its last dot, **not** their sum. SG0
adds all three remaining dots to a in original order, then forms
(a+b)+(c+d) before the usual subgroup reduction. This divides 39 lane
dots 20:19, with 256 bytes of local storage and one workgroup barrier.
Other widths, devices and ordinary matvecs retain their previous path.

- B70 52-layer projection replay including the head, eight rotating
  weight slots. Untimed parity first, then 24 balanced rounds, VALID
  0/1. All 3,423,552 outputs and 60,944 Q8_1 blocks matched on 32 inputs.
  Paired median savings vs 28.281 ms control: two interleaved subgroups
  0.153 ms, adjacent 0.357, balanced interleaved 0.308 and balanced
  adjacent **0.416** (24/24 wins each). Four subgroups lost 0.511 ms;
  two and four interleaved subgroups at K=6656 also lost.
- The production replay test compared one full down call with two
  half-height reference calls on two irregular inputs, including guards.
  Both cards passed. B70 §12 capture: all 156 splits, 156 head joins,
  153 casts, three recordings, 30 replays and all 40 logit rows bit
  identical to §13. Mistral stopped at 10, GPT-OSS printed the exact
  count and Glimmer answered 42.
- B70 Q4 §12 observation: **1197.63 PP512 / 32.3646 TG128**, VALID
  0/0, load 2.77, peak backing 12.07 GiB, 53/53 layers on device.
  The Q8 slot did not grow. This is 0.393 ms/token below §28 in single
  runs, not an isolated speedup. **32.40% PP / 79.40% TG**, still
  254.36 ms/prompt and 0.2304 ms/token over budget. No baseline change.

**Attention (zwwj), rejected.** At D=128, 32 heads, two KV heads and
256 padded positions, keep winning partials in registers and publish
only the losing halves to local memory. The 52-launch graph matched all
212,992 outputs and guards across 30 inputs. In 24 balanced rounds,
VALID 0/0, the median was 0.4263 vs 0.4251 ms, just five wins. Keep
the existing partitioned kernel.

**Other screens.** A host-only 2225-node key fixture (4ktj) saved
about 29 microseconds by folding runs of zeroes, without changing the
hash. No production shortcut. On G31 (a28n), grouping independent
SG32 rows lost at all three group sizes. With the balanced down path
fixed, a separate eight-way replay tested adjacent splits for QKVG,
gate/up and O. The best split (QKVG only) saved 0.077 ms over 28.008
ms, 22/24 wins; gate/up and O alone lost 0.197 and 0.081 ms. All bits
and guards matched, VALID 0/1. None reached the 0.15 ms screen.

### 30. Packed activation lanes (mafv, G31 diagnostic branch)

In the 6656-column norm prefix, use SG32 shuffles to collect the
same eight signed bytes per lane as the two dots against ones. Store
four payload words and two scale/sum words per lane in six contiguous
planes per K256 block. Keep the original Q8_1, including its floating
sum. The companion uses 9,984 bytes immediately after the 7,488-byte
activation, only when both the plan and existing slot cover the full
17,472 bytes. No new allocation, launch or retained source. Ordinary
Q8_1 still serves O, down, the output head and unjoined projections.

- Synthetic §29 mix with ordinary activation quantization, not fused
  norms. Compared eight layouts/schedules in 24 balanced rounds, VALID
  0/0. All 3,423,552 output floats, 60,944 Q8_1 blocks and guards
  matched over 32 inputs. Paired median savings over 27.616 ms:
  six planes 0.557 ms, paired words 0.450, padded four-word records
  0.529. Packing just gate/up saved 0.300 ms with six planes. All
  won 24/24. This does not isolate model time.
- Production projection tests on both cards compared every companion
  word to the host, output bits to ordinary Q8_1 and guards on two
  input changes per group size. B70 §12 capture: 306 packed prefixes,
  156 balanced down launches, three recordings and 30 replays. All
  40 logit rows matched §13 byte for byte. No Q8 slot growth.
  Mistral stopped at 10, GPT-OSS returned the exact count and Glimmer
  answered 42.
- B70 Q4 §12: **1197.30 PP512 / 33.4502 TG128**, VALID 0/0, load 1.97,
  peak backing 10.42 GiB, 53/53 layers on device, FA replay engaged.
  At 29.895 ms/token this is **82.07%** of rated bandwidth, 0.772 ms
  inside budget. First qualifying decode observation, not a sustained
  result or a new baseline. The difference from §29 was 1.003 ms/token
  in single runs, not an isolated speedup. Prompt processing is still
  **32.39%**, 254.47 ms over budget. No hybrid or Q8 rate inference.

**Prefill service experiment (0sei, not a dispatch).** Keep XMX2's
512×32 groups, 256 registers, K cuts, outputs and FP32 arithmetic.
For each operand compare the ordinary reads against preloaded register
fragments on identical uniform inputs. The register variants are not
valid for arbitrary inputs. Check random full parity and §24 negatives,
tagged periodic operands against matching dense references, row/column
swaps, seed poisoning, expanded halves, every timed output and guards.
B70 parity and timing VALID 0/0. Medians in TFLOP/s, 12 balanced rounds:

| K | Full | Register A | Register B | Both registers, still unpack | Prime B once, ordinary A | A only, no unpack | Neither, no unpack |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6656 | 125.09 | 153.20 | 132.83 | 134.19 | 144.58 | 156.73 | 175.92 |
| 19968 | 83.45 | 139.01 | 99.95 | 128.83 | 74.04 | 124.95 | 167.69 |

Removing activation reads alone saved a paired median 200/661 µs,
12/12 wins per shape. Removing SLM reads alone saved 62/275 µs.
Removing repeated unpack while keeping both feeds saved 149 µs on
gate/up but **lost** 236 µs on down. These effects are not additive.
Without either feed or unpack, dropping the 32 KiB SLM reservation
changed the median by under 1 µs per shape. At 4.253 GB requested
per operand per product (not DRAM traffic), the screen requires
4.588 TB/s per operand. Address activation service and its interaction
with the down shape before further tuning conversion.

### 31. Does a smaller activation working set suffice? (mnhn, mvz6)

No. Both B70 experiments ran unprofiled parity before 12 balanced
timing rounds per shape, VALID 0/0 throughout. Keep §30's XMX2 map,
compare all FP32 bits and guards, audit both expanded weight matrices
and reproduce the §24 linear failures. Figures are gate/up then down
in TFLOP/s, not model throughput.

- **Pitch (mnhn).** On random Q4_K and random activations repeated
  every 256 columns, the best of ordinary, runtime stride and four
  padded strides (32, 64, 128, 256 extra halves) reached 104.62/78.36.
  Even reusing just 256 columns at compact stride reached only
  108.82/92.30. This saved a paired 69/247 µs vs runtime stride, winning
  9/12 and 11/12. All six full variants passed on non-periodic inputs;
  all six truncated variants (256, 1024 or 4096 columns, compact or
  full pitch) correctly failed that comparison.
- **Operand values (mvz6).** Same machine code as §30, but repeat
  a 32×16 indexed activation tile against random Q4_K. Full vs
  register A: 88.73/73.79 vs 131.71/123.51, saving 506/764 µs
  (12/12 each). Even free activation reads missed both screens.
  Separately, with register B and no unpack, ordinary A reached
  120.94/108.77 vs 165.80/155.20 with register A. Primed B, register B
  and random Q4_K used three distinct deterministic references. Do not
  add their savings or rely on the uniform-input rates for dispatch.

Neither experiment enables a model path. Reducing activation traffic
alone or eliminating conversion alone is insufficient on this schedule.

**Two more random-input screens.** Same §31 gates and timing protocol,
no dispatch change. No spills in any measured G31 kernel.

- 8nqy: a K32 activation lookahead in every segment required 2,560
  bytes of scratch per thread (2,048 with stagger), rejected offline.
  Instead look ahead only before the first cut. Compare writing the
  next panel into the other SLM bank just after the current barrier,
  before consuming the current panel. TFLOP/s: control 102.30/74.95,
  lookahead 101.34/63.71, stagger 98.57/68.93, both 101.27/59.82.
- nd6f: convert nibbles by inserting them into the low bits of FP32
  2^23 and subtracting 2^23, or convert two adjacent K values for
  16 columns together. Audit all 132,907,008 half values per variant
  and shape. Control 104.75/73.18, bit insertion 105.11/70.85,
  paired conversion 106.24/80.68, both 104.73/66.58. Pairing saved
  152 µs on down (12/12) but lost 6 µs on gate/up (4/12 wins).

### 32. Wider prefill tiles and the combined FFN budget

For serial B70 FP16 products, reserve **25.047 ms** of the 173.153 ms
target for all other counted MACs at theoretical peak. This includes
causal attention and the last, single-row FFN. No allowance for launches,
nonlinearities or bandwidth stalls. That leaves at most **2.904 ms**
on average for gate + up + down across the 51 full FFNs (140.594 TFLOP/s
combined). See `scripts/glimmer-roofline.py`, `prompt_budget`. The earlier
146.80064 screen asks every shape to reach 80%; a slow shape could in
principle be offset by a faster one. Neither screen qualifies the model.

Random Q4_K, B70, §31 protocol. Both experiments passed the half audits,
FP32 bit comparisons, guards and negative controls. Parity and timing
VALID 0/0, identical G31 ISA, no spills. Doubling width to 64 halves
logical activation loads to 2,028 MiB per product, not measured DRAM
traffic. Two 32-column producers use 64 KiB of double-buffered SLM.

- vxro: 16×64 accumulators double SLM reads. For 512 and 256 rows per
  group respectively, gate/up and down reached 94.80/81.20 and
  95.39/82.26 TFLOP/s against 103.45/74.07 for XMX2. Both lost gate/up
  11/12 rounds. The smaller group also repeats weight expansion.
- lxej: 32×64 accumulators, 16 work-items, 512 rows, K16 activation
  loads. Each work-item splits its own K256 panel at its reduction cut,
  writes the first partial to its own output cells and clears the
  accumulators by bit mask. No barrier inside the variable-length
  segments. This removed the 5,120 bytes/thread of scratch seen with
  three explicit K32 segments. 102.69/82.28 vs XMX2 100.22/73.95,
  paired savings 6/171 µs (6/12 and 11/12 wins). Projecting those medians
  gives 51 × (2 × 1.325312 + 1.654011) = **219.54 ms** for full FFNs
  alone. No production change.

### 33. Where the wider tile still loses time

Same synthetic B70 protocol, 12 balanced timing rounds per shape after
unprofiled parity, VALID 0/0. No spills in measured kernels.

- **K32 (xe58).** Keep §32's per-work-item cut. Each cut is a multiple
  of 32. Load two K16 activation blocks with one 2D send. Each feeds
  four SLM reads and 16 DPAS, with the same 16 FP32 accumulator fragments
  updated twice. The K32 loop contains no stores or barriers. Gate/up
  and down: 114.93/98.04 vs K16 101.26/85.14 TFLOP/s, 9/12 and 12/12
  paired wins. Projected full FFNs: 191.58 ms.
- **Reset and unpack (nhqf).** G31 emitted 64 predicated zero moves
  even on the uncut K256 path. Branching around them required 4,096
  bytes/thread scratch; reject offline. Pairing adjacent nibbles as
  in §31 won only 4/12 and 5/12 vs unchanged K32 (identical ISA to
  xe58), 186.48 vs 185.93 ms projected.
- **Group count (s9ir).** Keep the exact xe58 binary kernel. For down,
  launch 64/80/96/104/128 groups with an 8,192-column output pitch.
  Check every column against its oneDNN reference, including duplicated
  leading columns and untouched gaps. Medians 697/1247/1334/1366/1374 µs;
  the ordinary 104 groups at native pitch took 1368 µs. Consistent with
  a partially filled second wave, not a pitch problem. Even at saturated
  group counts (320 gate/up and 128 down), only 121.80/121.90 TFLOP/s
  counting all synthetic work. Duplicating work cannot improve useful rate.
- **Recurring conversion (hzoc).** Repeat one random Q4_K block per
  output row across K, keeping random activations. Ordinary K32
  117.95/97.85, priming both SLM banks once but retaining barriers
  133.03/115.14, priming one bank without recurring barriers
  143.95/121.28 TFLOP/s. The last case still projects to 153.66 ms,
  above 148.11 ms. Both primed controls failed on nonperiodic weights
  as required. Neither implements general Q4_K.
- **Joint control (8pc2).** On the same periodic inputs and padded
  pitches, use the exact xe58 and hzoc kernels. Compare 256/312/320
  gate/up groups and 64/104/128 down groups. At 312/104, ordinary vs
  primed gave 119.55/99.67 vs 144.40/124.78 TFLOP/s. At 320/128,
  122.07/121.24 vs 147.77/153.20. Apply those rates to just the
  model's useful operations to isolate the two costs:

  | Projected ms, 51 full FFNs | Ordinary | Primed |
  |---|---:|---:|
  | Model group counts | 185.75 | 151.76 |
  | Full-wave rates, normalized | 170.97 | 139.25 |

  Only the last cell fits §32's optimistic 148.11 ms allowance. It
  assumes both full utilization of the last wave and no repeated
  conversion, leaving just 8.85 ms for their combined cost and any
  shortfall from peak elsewhere. It is not a measured model time.
  No dispatch change.

**Overlap with real, nonperiodic Q4_K.** Return to the original group
counts and pitches. Prime only panel zero. After each workgroup barrier
write the following K256 panel into the opposite bank, never overwriting
the current panel. Keep the K32 loop, reduction cuts and output checks.

- 0hly: add 16 work-items to the 16 doing DPAS. If idle, this drops
  111.80/99.24 to 86.57/69.05 TFLOP/s. Using them for expansion instead
  recovered some of the loss (98.16/76.42) but lost every round on both
  shapes to the original 16 workers.
- futc: keep just the 16 workers. Work-items 0–7 write their part of
  the next panel before consuming the current one; 8–15 write theirs
  afterwards. The same barrier publishes both halves. Fixed roles
  124.80/103.04, swapping roles every panel 123.98/101.99, ordinary
  K32 118.98/97.35 TFLOP/s. Fixed roles saved a paired median 44/76 µs
  (8/12 and 12/12 wins). This projects to **178.60 ms** vs 187.98 ms
  for full FFNs, still 30.49 ms over their optimistic allowance. The
  driver-specific split map remains diagnostic only.

**Layout control (lzys).** With fixed roles, compare original AOS with
a lossless 16-column word transpose and with packed nibbles plus exact
FP32 scale and minimum products. Verify all half operands and compare
each FP32 result to the deterministic reference. Both the three-layout
run and the six-arm group-count test passed, VALID 0/0. Kernel ISA
unchanged between tests. Projected ms for 51 full FFNs, **excluding**
all packing, from the group-count test:

| Group counts | AOS | Transposed | FP32 metadata |
|---|---:|---:|---:|
| 312/104 | 177.79 | 177.89 | 174.81 |
| 320/128 rates, normalized | 163.62 | 163.72 | 160.84 |

Even the optimistic 160.84 ms misses 148.11 ms. The 153 products use
79,432,704 blocks. Retaining a second image would cost 10.65 GiB at
144 bytes/block or 18.94 GiB at 256. A per-prompt pass reading AOS and
writing those images at 608 GB/s would cost 37.63 or 52.26 ms if all
traffic reached DRAM. These are scenarios, not measurements. Reject
both before changing the planner, stored layout or decode path.

### 34. Head guard verification and prefill scheduling (z4ud, pk3y)

After rejecting nonzero RoPE offsets in the Q4 head matcher (d0ffbb64ee),
the Release projection replay test passed on B70 and B50. B70 §12
capture matched every bit of 40 logit rows. All 156 Q/K joins (117 RoPE,
39 global), 306 packed prefixes and 156 split downs still engaged. All
three guards VALID 0/0. The offset rejection itself is a host matcher
test; the ordinary model uses zero offset.

B70 Q4 §12, 53/53 offloaded, load 2.15, peak backing 10.38 GiB:
**1197.70 PP512 / 33.4591 TG128** (32.40% / 82.09%). VALID 0/1:
post-run throttling flagged. A second observation over the decode
target, not sustained qualification or evidence of a speedup.

**Within-panel scheduling.** A 512×64 group does 16,777,216 useful
ops per K256 panel (4096 DPAS). One Xe core at peak would need 8192
cycles, compared with 10692 core cycles at the §32 combined rate and
max clock. For §33 K32, 16 workers each read eight 512-byte SLM
fragments and one 2048-byte activation tile eight times. With the
32 KiB SLM write, that requires 52.10 SLM bytes and 24.52 activation
bytes per core cycle on average. These are logical requests, not bus
traffic. Conversion, barriers and any idle time share the same budget.

On random inputs move one of each worker's two next-panel expansions
inside the K256 compute loop. Split at K128 or stagger at K64/K192 by
worker parity. Keep partial sums live across this boundary; reset only
at the original arithmetic cut. Same exact half audit, FP32 reference,
negative controls and guards as §33; identical parity/timed ISA, no
spills. B70 VALID 0/0, 12 balanced rounds per shape:

| Expansion schedule | Gate/up TFLOP/s | Down TFLOP/s | 51 full FFNs, projected ms |
|---|---:|---:|---:|
| Fixed roles | 123.62 | 103.86 | 179.13 |
| K128 | 123.02 | 100.62 | 181.83 |
| K64/K192 | 122.12 | 100.94 | 182.43 |

The new schedules won only 2/12 and 3/12 down rounds, respectively.
Neither reduces the partially occupied final wave. Reject both; no
production dispatch change.

### 35. Repartitioning the last 2560 down columns (tr3g)

B70 synthetic K19968, N6656, M512. Keep §34's 64-column fixed-role
groups for the first 4096 columns. Use a second launch for the rest,
preserving every 256-column cut boundary without padding. Time from
the first kernel start through the last kernel end, including the gap.
Compare against both the original single launch and a two-launch
control with the original width. Same §34 checks, 12 balanced rounds
per comparison, VALID 0/0 for both parity and timing, no spills.

- 32 groups of 48 columns plus 32 of 32, 256 registers and 64 KiB
  shared local memory per group (register count per thread). With
  48-column groups first or last, medians were 1375/1378 µs vs
  1309 µs single and 1338 µs two-launch control. The gap was just
  0.42 µs. The mixed tail itself took 700/703 vs 662 µs.
- 80 groups of 32 columns, 128 registers and 32 KiB shared local
  memory. Median 1722 µs vs 1357 µs single and 1369 µs two-launch
  control, only 1/12 wins against single. Using 32 columns for the
  entire product in one launch took 1753 µs. Neither change qualifies.

**Down alone cannot close the gap.** Keeping §34's 1.100938 ms gate
and up median, even 136,096,776,192 down ops at 183.5008 TFLOP/s
would take 0.741669 ms. That gives 150.12 ms across 51 FFNs vs the
148.11 ms allowance. Under that same optimistic assumption, gate and
up must average at most 1.08119 ms each (125.88 TFLOP/s); any down
shortfall tightens the requirement.

**Specialize the uncut gate/up groups (8mvu).** In the diagnostic
oneDNN map, 48 of 78 column regions have no split in either half of
the 512 rows. Order those 192 workgroups before the other 120.
Specialize the first set to remove partial stores, resets and reloads.
The separate kernel shrank from 28416 to 18240 bytes of G31 ISA.
Keep the ordinary kernel for every group with a split. Same B70
protocol, 12 balanced rounds, guards VALID 0/0 and bitwise exact.

| Gate/up schedule | Total median µs | Wins vs native |
|---|---:|---:|
| Native order, generic | 1093.02 | — |
| Reordered, two generic launches | 1094.11 | 5/12 |
| Reordered, one launch branching by group | 1091.77 | 6/12 |
| Reordered, two launches, specialized first | 1087.81 | 7/12 |

Even the lowest median with hypothetical peak down projects to
148.78 ms for full FFNs, above 148.11 ms. No convincing win, no
production dependence on a driver-specific cut map.

### 36. Shared work, overlap and the cost of balancing (B70)

Guarded synthetic comparisons, random inputs, 12 balanced rounds,
VALID 0/0, identical parity and timed device code, no spills. As in
§33, require bitwise agreement with deterministic oneDNN, half audits,
negative controls and output guards. These are not new model results.

- **ld7j:** transpose the accumulator shape, not the weights. Each worker
  computes 64 rows × 32 columns, halving SLM reads but doubling logical
  activation traffic. Eight workers, K32, projected 231.36 ms vs 191.14
  for 32×64. At K16, eight and four workers projected 412.73 and
  373.94 ms. Four workers repeat expansion across the two row groups.
- **te7i:** cache a 2 KiB K32 activation block one, three or eight steps
  ahead. Check the null-destination 2D send in each binary. Projected
  201.13, 206.86 and 227.76 ms vs 184.80 without prefetch.
- **axk8:** two independent gate/up weights, shared activation. The
  linear controls changed 1,700,977 and 1,700,424 floats. Alternating
  full 64-column gate and up groups in one launch took 2187.50 µs vs
  2323.80 for separate launches (10/12 wins). The median gap between
  the two kernels was just 0.42 µs. Computing 32 columns of each in
  the same group took 2455.00 µs. Even 2187.50 misses the optimistic
  2162.38 µs from §35. No epilogue included.
- **czse:** fence local memory and signal a split barrier after all
  reads of the old bank. Issue the next global weight reads between
  signal and wait; no local access in this interval. The ISA contained
  four transposed sends there for two 32-column panels. Gate/up improved
  in 9/12 comparisons but down only 3/12; projected 176.94 ms vs
  193.93 for fixed roles. Single launches had widely separated timings.
- **0m3v:** repeat with unchanged kernel text and eight consecutive
  calls per shape per sample, distinct addresses holding the same
  random inputs. Check all eight outputs and guards after the last
  event. Include all inter-launch gaps. First call vs mean of the
  following seven, medians in µs: 1418/1069 gate, 1578/1278 down for
  the four-send variant. Whole trains project to 180.53 ms vs 183.16
  for fixed roles. Even ignoring each first call gives 174.17 ms.
- **ju19:** split only at the existing reduction boundaries. Give
  each job 256 rows × 64 columns and sort by decreasing K length.
  For down, greedily assign 332 jobs to the least-loaded of 128 groups
  (32352–32480 K steps per group). Merge FP32 partials in order, check
  that no unsplit cell in the second buffer was written. End-to-end
  down median 1726.88 vs 1556.67 µs for fixed roles, including 25.57 µs
  of gap and merge. 64 groups or one per job took 3221.67/1892.34 µs.
  The balanced variant expands weights again for the other 256 rows.
  Balancing K alone did not recover the cost.

**Reduction check (k6qn).** For M512, let T = 2N/256, P = K/32 + 1.
For T > 32 with a nonempty tail, set R = 32 + (T mod 32) and
C = ceil(RP/32). For i = 1…31 set x = RP − iC. In tile order
(column region first, two row halves per region), the predicted split
tile is T − R + floor(x/P), at 32 × ((x mod P) − 1). Keep only
interior cuts. Otherwise predict linear. This fit reproduces the
two FFN maps without storing coordinates. On B70 driver 1.18.40734+11
it matched all random outputs for seven of eight (K,N) shapes:
both FFNs, (4096,6656), (6656,4096), (6656,6912), (6144,12288) and
(8192,8192). It failed on (6656,256): 120410 of 131072 floats.

An independent witness starts with +2²⁴, adds a unit at each later
K32 boundary and ends with −2²⁴ in the last K16. For a single split,
prefix additions round away, and cancellation reveals the suffix
length in K32 units. This matched the same seven shapes on new data.
For K/V it gave 182 everywhere, but splitting at K832 still missed
118045 floats. Neither a uniform witness nor zero primitive scratch
certifies the summation order. Do not dispatch from either test.

### 37. Feeding the 32×64 tile (B70 Q4, synthetic only)

Use §36's eight consecutive launches at distinct addresses. Twelve
balanced samples per arm and shape, guard VALID 0/0 for parity and
timing, no scratch, identical G31 device text. Check the expanded
operands, repeated oneDNN reference, linear negative control, output
bits and guards. Project from the median whole-train span divided by
eight, including device gaps. Interleave each trial’s control and
candidate samples; kernels execute in order.

| Trial | Control ms | Alternative ms for 51 full FFNs |
|---|---:|---:|
| jh6a: delayed expansion | 180.63 | 181.38 / 180.27 / 182.35 |
| jp4f: earlier SLM reads | 180.85 | 178.76 / 178.25 / 176.96 |
| 4p1i: nibble conversion | 177.16 | 184.03 / 177.91 / **175.09** |
| 7yr8: preexpanded FP16 | 181.30 | 182.12 / 253.53 |
| 3wpr: activation lookahead | 175.15 | 177.06 / 208.59 / 182.26 |

- **jh6a:** start with the split barrier and four sends from §36.
  Late workers also load one or both compressed 32-column panels
  before the wait, holding the data in registers through the compute
  loop. Third variant expands both panels early on all workers. No
  clear win; competing host load rose after the run.
- **jp4f:** control ISA issues four SLM reads, waits, runs 16 DPAS,
  then repeats. Request operands in sets of one, two or four 16-column
  strips across both K16 halves. In all three binaries the compiler
  issued **all eight reads before the first DPAS**, retaining two
  waits. The four-strip version won 12/12 gate and 9/12 down rounds.
- **4p1i:** start with the four-strip version. First interpret a
  nibble as a half subnormal and compensate in the FP32 scale by
  2²⁴. Then mask whole words with 0x0f0f0f0f or 0xf0f0f0f0, extract
  bytes, compensate high nibbles by 2²⁰ instead. Last, keep the
  byte masks but convert unsigned bytes numerically, using the original
  scale or one sixteenth of it. All passed the full half audit; only
  the last won both shapes, 12/12 each. Gate/down 1078.33/1276.53 µs.
  Even ignoring each first call gives 168.15 ms vs 148.11 allowed.
- **7yr8:** return to §33 fixed roles. Replace Q4 expansion with
  copying prepacked FP16 from global memory through SLM, or bypass
  SLM altogether. Verify every packed copy, all three readback paths
  and negative controls substituting columns 16–31 for 0–15. Direct
  access requests 16× as many logical weight bytes as staging. Neither
  wins even with free preparation. Changed load traffic makes this
  a comparison of complete operand paths, not pure conversion cost.
  A second FP16 image for the 153 products would cost 37.88 GiB.
- **3wpr:** with byte conversion and all eight SLM loads up front,
  carrying either K16 or K32 activations to the next iteration needed
  2048 bytes of scratch per thread. Reject offline. With four loads
  per K16 half, no spills. Compare no lookahead, K16 and K32 lookahead
  to the eight-load control. All three projections are slower.

No planner, layout or model dispatch change.

**Can balancing close the gap now?** (smkl) Use byte-identical 4p1i
device code for native dimensions, the same work with extra column
pitch, and whole waves with the same extra pitch. Repeat leading
columns and their original cuts for the larger cases; check all
computed cells and untouched gaps. Same §37 protocol. Apply each
measured rate to *only* the model's useful MACs. The last column
additionally ignores the first kernel and every inter-launch gap
(median of each sample's mean of seven durations).

| Groups gate/down | Pitch gate/down | Projected ms | Excluding first and gaps, ms |
|---|---|---:|---:|
| 312/104 | 19968/6656 | 174.96 | 168.18 |
| 312/104 | 20480/8192 | 175.42 | 168.53 |
| 320/128 | 20480/8192 | 161.16 | 154.17 |
| 256/64 | 20480/8192 | 163.88 | 154.72 |

Even the optimistic **154.17 ms** misses 148.11 ms. This is not a
hardware limit. It rules out relying on full-wave rates alone for
this implementation. No credit for redundant work.

**K32 loop unrolling** (gk93): keep the byte kernel's exact arithmetic
cuts. Unroll by two, four and eight. Static DPAS counts grew from 32
to 96/160/288 including the remainder. Same §37 checks; the original
control binary kernel was unchanged. The three projections were
177.75/177.95/180.20 ms vs 174.75 ms. Reject all three.

### 38. K/V order and a wider gate prefix (B70)

**h6yk:** the §36 K/V witness identifies the first boundary, not
the number of partials. Test eight leaves. Use one nonzero signed
power-of-two product per K16, all 135135 binary FP32 add trees on
eight labeled leaves modulo commutativity, and four ways to distribute
the K16 fragments. Only contiguous K832 chunks followed by a left
fold in increasing K order survived. Round-robin K16/K32/K64 stripes
had no survivors. On independent random data the device DPAS partials
with that host fold matched **all 131072** oneDNN output floats.
Linear and single-split controls missed 120471 and 118045 respectively.
Half audit, input/output guards, repeated references and guard VALID
0/0 passed. This explains the eighth shape for this implementation,
not a contract for another driver or even a different descriptor.

**4pt7 and 89pc:** the first 12288 columns of gate/up have no split
on either row half. Compare 192 groups of 512×64 vs 128 of 512×96
on that prefix. Same §37 train protocol. The wider worker has 192
accumulator registers, reads a third fewer activation bytes and uses
48 KiB of SLM per group. Each K128 panel needs 24 expansions across
16 workers. With eight or four early workers and K16 loads the medians
were 682.66/718.70 µs. With eight and K32 loads: 682.77 vs 666.33 µs
control. A single K256 bank took 720.92 µs. Moving the early K128
global reads between signal and wait gave 684.45/692.54 µs with
K16/K32 loads vs 664.89 µs control. Neither experiment supports
switching to wider groups.

### 39. A conditional clock requirement and continuous FFNs

**dfay:** see `serial_ffn_512x64_k256` in §12's metadata report.
Assume gate, up and down are serial, each workgroup owns its output
tile for the entire K reduction, and a group runs on one Xe core.
With 32 cores and 312, 312 and 104 groups, the busiest core in each
launch must process at least 10, 10 and 4 groups respectively. These
need not be the same core. At 26/26/78 panels per group this costs at
least 832 core-panels per layer. A panel requires 2 × 512 × 64 × 256
ops, or 8192 cycles at 2048 ops/core/cycle. Resident groups sharing
a core also share this peak.

The §32 allowance therefore requires at least **2346.99 MHz** mean
active clock at perfect matrix utilization. At 2800 MHz the average
budget is 9773 cycles per panel. A 128×256 group has the same counts
and arithmetic floor. This calculation does not lower the target or
cover split groups, overlapping projections or a different algorithm.

**vz06:** launch 51 gate/up/down triples in order with no intermediate
host waits. Use §37's exact byte kernel, eight rotating address sets
per shape and 153 separately guarded outputs checked after each train.
Synthetic inputs are independent of prior results. No activation
functions, conversion of activations, attention or other model work.
Compare native and padded widths (§37 smkl) with and without read-only
monitoring, four balanced rounds. Parity and timing VALID 0/0.

| Widths | Median device span ms | With sampling ms | Mean MHz | Throttle samples |
|---|---:|---:|---:|---:|
| Native | 169.90 | 169.13 | 2305 | 15/286 |
| Padded | 171.49 | 171.45 | 2296 | 46/291 |

Read the derived card's act_freq and throttle/status approximately
every 2 ms; omit the first and last 10 ms of each host interval from
the samples, not the timings. Native unmonitored inter-launch gaps
totaled only 0.066 ms (median). Even applying the unmonitored padded
rates to useful work alone and dropping gaps gives 156.58 ms. The
sample mean is below the necessary clock for the native schedule;
at 2305 MHz even ideal DPAS would take 150.8 ms. The readings are not
cycle counters or proof of a fixed frequency cap. Endpoint throttle
flags alone missed in-run throttling. No clock or power settings changed.

### 40. Reverse the operand path or hide the load dependencies?

Two independent reviews agreed to test sharing activations first,
then isolate operand readiness on the faster schedule. B70, §37
protocol, guarded parity and timing VALID 0/0, no scratch.

**w194:** keep 32768 outputs per workgroup but assign 128 rows × 256
columns. Sixteen workers each unpack 16 columns into registers for
128 rows, and share the activations via two K128 banks in 64 KiB.
This quarters logical global activation reads but quadruples weight
expansion. Per group per K256, logical SLM bytes including writes
double from 557056 to 1114112. Both operand audits and every oneDNN
output comparison passed. Staging the next panel early on half,
all or none of the workers gave **235.59, 234.40 and 222.38 ms**
projected vs 175.21 ms for the §37 byte kernel. Reject.

**okrb:** return to the §37 byte schedule. Use 64 down groups at
native pitch (first 4096 columns). Each K256 step across those groups
has a proportional budget of 2 × 9773.21 / 2800 = **6.981 µs** if all
832 panels in §39 cost the same per core. Divide the eight-call mean
by 78 panels and take medians over 12 rounds.

| DPAS operands | Measured work | µs per K256 |
|---|---|---:|
| Real | Original | 8.458 |
| Real | Also checksum one word from each activation and SLM load | 9.673 |
| Register constants | Retain reads and same checksum | 8.031 |
| Register constants | Omit activation and SLM reads and checksum | 6.797 |

Only the first two rows compute the actual matrix product. Check
those against oneDNN; for the last two seed 16 distinct accumulator
chains and check exact sums for constant 0.5 × 0.125 operands.
Compare all 1024 worker checksums between the middle two arms and
check output holes and guards. Disassembly confirms 32 DPAS, eight
512-byte SLM reads and one K32 activation load in the mixed loop,
with a single repeated register operand pair. Even the last row
retains global Q4 reads, expansion, SLM writes and barriers.

Only dropping reads passed this proportional screen. The checksum
has a material cost and the independent operands change scheduling.
Do not subtract the overhead as if it were constant or interpret
these controls as an architectural minimum. Neither review found
a basis for lowering the peak target or promoting a prefill route.

### 41. Operand values, observed clocks and power flags (B70)

**hzix:** keep the 153-launch train and sampling window from §39.
Read the derived card's frequency limits and throttle reasons; do not
change them. Both max_freq and rp0_freq read 2800 MHz. For the byte
kernel, median unmonitored/monitored spans were 169.40/169.03 ms. Of
283 interior samples, 15 flagged throttling, each reporting only
reason_pl2. The mean sampled clock was 2319 MHz. The §40 constant
register control took 139.12/138.52 ms; all 224 readings were 2800 MHz.
These paths differ in both loads and values.

**yhez:** keep exactly those two binary kernels. With the real load
path, random inputs took 169.59 ms at 2294 MHz vs 142.63 ms at
2731 MHz for constant operands. With the load-bypassing kernel, a
fixed pair of register fragments filled with two constants took
138.79 ms at 2800 MHz. Using 17 possible values in those same fragments
took 140.58 ms at 2769 MHz. Both latter tests reuse the same fragments
across K and check sums independently; they are not model arithmetic.

**f6t8:** use *only* the real load path and change the input buffers.
Cross random Q4_K and activations with Q4_K expanding exactly to 0.5
and activations of 0.125. Require both half audits and all four
deterministic oneDNN references. Same G31 text and dimensions, four
balanced rounds, 153 outputs checked per train including all guards.

| Weights | Activations | Median ms | Mean MHz | Flagged samples |
|---|---|---:|---:|---:|
| Random | Random | 170.12 | 2291 | 10/282 |
| Constant | Random | 154.63 | 2516 | 90/253 |
| Random | Constant | 148.59 | 2641 | 197/234 |
| Constant | Constant | 142.68 | 2730 | 190/221 |

Every flagged sample reported only PL2. Flag counts do not measure the
clock deficit. Median duration times pooled mean frequency was about
389–393 million cycles in all four cases. This is a proxy, not a
counter. Holding that cycle cost fixed would require about 2.63 GHz
to reach 148.11 ms. The real-path constant fixture passing that screen
does not establish feasibility for varying inputs.

**uo4c:** change only the order of independent DPAS updates. In the
32-instruction K32 loop, disassembly showed 24/0 adjacent repetitions
of the weight/activation operand registers, then 0/24 with reversed
nesting. Reversing every other inner traversal gave 24/6 and 6/24.
All four matched the random reference. Median spans were 170.76,
173.41, 172.04 and 172.84 ms at mean 2286, 2272, 2287 and 2278 MHz.
No improvement. All §41 guards VALID 0/0; no production change.
The observations do not imply a fixed power cap for other kernels.

### 42. Real PP512 operands and the cost of uneven groups (B70 Q4)

**whr4.** Run the first batch of §13 once with an evaluation callback.
Save the 512-row FP32 tensors ffn_norm, ffn_up, ffn_gate, ffn_swiglu
and ffn_out on layers 0–50. Check GPU placement, contiguous shapes,
finiteness and one copy per tensor. All 202048 logits at position 511
matched the control byte for byte. The callback synchronizes the graph:
this is a fixture, not a throughput measurement.

Replay the 153 products from distinct raw GGUF Q4_K tensors and the
captured norm and SwiGLU inputs rounded to half via the §24 oracle.
Up and gate share the norm input. Use §37's byte kernel, unchanged
G31 device text, and the original FFN cuts. Audit every expanded half
of the first up and down weights. Removing the cuts changed 1,702,547
and 1,816,960 output floats respectively. With the cuts, compare every
one of **1,216,610,304 FP32 results** and all guard words after each
train. All exact. The first unconditioned train took 206.51 ms; the
first 11 of 90 interior frequency samples were only 400–600 MHz.

**5j6r.** Before each measurement run the first 24 layers' products,
then fill all destinations and guards with the sentinel again. Time
one complete train per schedule, serial first. The second schedule
issues one dispatch per layer with 104 down groups first, then 312 up
and 312 gate groups. This deliberately **breaks the dependency**:
only a replay can read the correct down input before computing gate
and up. Both parity and timed binaries passed the same exact checks,
identical device code between builds, no spills. Capture, parity and
timing guards VALID 0/0. No clock or power changes.

| Schedule | Span ms | Gaps ms | Useful TFLOP/s | Mean MHz | Flagged samples |
|---|---:|---:|---:|---:|---:|
| Serial, 153 launches | 178.97 | 0.069 | 116.35 | 2226 | 16/76 |
| Independent, 51 launches | 169.76 | 0.022 | 122.66 | 2183 | 36/70 |

Serial up plus gate took 109.76 ms and down took 69.14 ms. One mixed
sample flagged throttling without a reason bit; all other flagged
samples reported PL2 alone. Single observations, not paired medians.
Neither duration includes generating the activations or other model
work. Even the independent schedule missed the FFN budget by 21.65 ms.

**w151.** Extend §39's screen without changing either hardware peak.
In the independent case each core still processes an integer multiple
of gcd(26, 78) = 26 panels. There are 312 + 312 + 3 × 104 = 936 such
units per layer. At least one of 32 cores must process 30 units.
If work were perfectly divisible, the average would be 29.25 units.

| Work assigned per layer | Core-panels | Necessary MHz at perfect DPAS issue |
|---|---:|---:|
| Serial whole groups | 832 | 2346.99 |
| Independent whole groups, lower bound | 780 | 2200.30 |
| Perfectly divisible, lower bound | 760.5 | 2145.29 |

At the serial sample mean even perfect distribution would need about
96.4% of dense FP16 peak at that clock for the FFNs alone. This is
a conditional screen, not a measured utilization or a proof that other
algorithms cannot meet the goal. No model dispatch or target change.

### 43. Can exact zeros or repeated operands close the gap? (mi53)

On §42's inputs, group 16 consecutive half values at fixed layer,
projection and K offset. Compare across rows of each operand. Treat
signed zeros alike and normalize nonzero signs and exponents relative
to the first nonzero element. This admits any common sign flip and
power-of-two scaling, even if reusing the dot would change rounding.
Check subnormal, sign, scale, zero and nonmatching controls.

- No zero or repeated vectors among 10,862,592 norm and 32,587,776
  SwiGLU vectors. Individual half zeros: 8,198 and 896 respectively.
- Decode 20,334,772,224 Q4_K weights with the scalar §24 half oracle.
  Of 1,270,923,264 vectors, 14 had a zero fingerprint and 559 more
  repeated a nonzero fingerprint. Count every collision as skippable
  (fingerprint details in tracker mi53, c-3ptc). Individual half
  zeros: 16,381,114.

Even free scalar zero skipping plus free reuse of every candidate
saves **at most 0.084% of MACs** here. Sum the zero weight fraction,
the zero activation fractions weighted 2:1 for up/gate vs down, and
573 / 1,270,923,264. Double counting only increases this bound.
Serial time must fall by 17.24%; proportional savings cannot suffice.
This rules out relying on these two shortcuts for this fixture, not
other sparsity patterns or prompts.

### 44. Can vector FP32 take the short split leaves? (lehp)

Keep the §42 DPAS prefix and replace only a short suffix. From layer
zero take the first eight activation rows and 16 columns starting at
14080 for up (cut 6560 of 6656) and 512 for down (cut 17120 of 19968).
The G31 DPAS loop on both leaves followed by one FP32 add reproduced
all 128 captured floats per tile. Omitting the suffix changed all 128
in each case. B70 guard VALID 0/0. Both direct and rounded-range
kernels had one static DPAS in the loop and no scratch.

With exact half products, emulate alternative suffix sums in FP32.
Within a group accumulate left to right or use adjacent balanced
pairs. Accumulate group sums left to right and add to the device
prefix. Entries count outputs with different bits, out of 128.

| Suffix | Serial | K2 | K4 left/pairs | K8 left/pairs | K16 left/pairs |
|---|---:|---:|---:|---:|---:|
| Up | 43 | 34 | 22/20 | 27/26 | 17/15 |
| Down | 108 | 100 | 90/96 | 83/75 | 52/54 |

The shorter leaves contain 5.12% of up/gate and 15.36% of down MACs.
Even subtracting these fractions of §42's respective durations and
ignoring gaps gives 162.66 ms. That estimate assumes proportional
cost, not a hard lower bound. Each 512-row group still needs every
weight panel: only 1 of 78 up/gate and 5 of 26 down column regions
split both row halves, and their short leaves lie at opposite ends
without overlap. Reject these arithmetic substitutions on correctness
alone. No model reload or performance claim.

### 45. Full model with fused FFN weight conversion (r0nk, i780)

The §42 time screen rejects the current kernel as a complete solution,
not as an improvement over separate conversion and GEMM. Measure the
actual model before choosing the next bottleneck. Use a scratch-only
backend on d0ffbb64ee, B70 driver 1.18.40734+11, §12 Q4 protocol.

After the existing activation conversion in ggml_sycl_op_mul_mat_sycl,
submit §37's byte kernel instead of expanding weights and calling
oneDNN. Restrict to the full 512-row FFN shapes, contiguous resolved
AOS Q4_K weights at their base address, F32 input/output, aligned
pointers, deterministic mode, planned half activation scratch and the
context's in-order queue. Keep the memory plan and all other paths.
Compute the §36 cuts from the reverse tile index rather than loading
a table. All 208 entries matched the empirical maps; exchanging row
halves failed 60/156 and 52/52 entries. G31 AOT: 256 GRF, 64 KiB SLM,
32 DPAS in the inner loop, no spills. These cuts are not a public
oneDNN contract. **No production dispatch change.**

- Three 512-row batches in the §13 capture submitted 306 up/gate and
  153 down products. All 40 × 202048 logits matched byte for byte,
  including the SWA crossing. Three graph recordings, 30 replays,
  no alias declines. B50 Mistral stopped at 10, GPT-OSS counted to 5,
  and B70 Glimmer answered 42. Those short prompts did not exercise
  the new kernel.
- Reject the initial benchmark: it aborted at process exit. A separate
  TG8 diagnostic stopped in a global worker destructor. A model-free
  check found two backend constructors for the same global object.
  See docs/backend/sycl-verification-traps.md §13. Corrected deployment
  loaded one backend and exited normally.
- With the single backend, **1651.78 PP512 / 33.23 TG128** (44.69% /
  81.53% of ideal), VALID 0/0, launch load 1.16, peak host backing
  10.58 GiB. Warm-up plus measured prompt submitted 204 up/gate and
  102 down products. Weight conversions fell from 822 to 516; activation
  conversions stayed at 822. No scratch growth or alias refusals.
- PP took 309.97 ms vs §34's 427.48 ms, a 37.9% throughput difference
  between single observations. Still **136.82 ms over budget**.
  Neither a sustained result nor a new baseline. No decode change.

### 46. Include Q, attention gate and O (u5wr, B70 Q4)

Extend §45's diagnostic to the two attention shapes in §36, not K/V.
Q and gate have 32 tiles with no cuts. The 52 output-projection cuts
match §36; swapping halves fails all 52. Retain the same oneDNN,
driver, hardware and full-batch restrictions. Use the single-library
layout for every executable. §13 capture matched all 40 rows exactly
with 306 up/gate, 153 down, 309 Q/gate and 153 O launches. Graph,
alias and join checks passed. The three short §45 controls passed
with zero experimental launches.

| Scope | PP512 ms | PP tokens/s | TG128 tokens/s | Separate weight conversions¹ |
|---|---:|---:|---:|---:|
| §34 stock | 427.48 | 1197.70 | 33.46 | 822 |
| §45 FFN | 309.97 | 1651.78 | 33.23 | 516 |
| FFN + Q/gate/O | 293.37 | 1745.26 | 33.39 | 208 |

¹ Prompt warm-up plus measured prompt. The remaining 208 are consistent
with K/V on 52 layers twice. Activation conversions still number 822.
Peak demand for expanded weights fell to 3328 KiB, not a change to
reserved capacity. Launch load 2.52, free VRAM 31947.9 MiB, VALID
0/0, peak host backing 10.59 GiB. The last row reaches **47.22% /
81.92%** of ideal. Still **120.21 ms** over the prompt budget. These
are individual observations, not paired estimates or evidence of
a decode speedup. No change to production selection.

### 47. Where the fused prompt spends time (5zd9, jolj)

Use the §46 binary's backend object with a timing wrapper. Enable
queue profiling. Retain all 307 returned events per full prompt batch.
Read them **after** the ordinary last-row logits readback, with no
intermediate waits. Require the four exact shape counts, ordered
non-overlapping event intervals, and the §13 capture. All 40 rows
exact, 921 events, VALID 0/0. Times in ms:

| Start token | Q + gate | O | Up + gate | Down | Event sum | Between events | Outside span | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 24.57 | 15.15 | 113.58 | 66.70 | 220.01 | 136.16 | 64.52 | 420.69 |
| 528 | 24.69 | 14.55 | 110.48 | 66.31 | 216.03 | 90.17 | 25.37 | 331.57 |
| 1040 | 24.22 | 14.38 | 111.47 | 66.99 | 217.07 | 101.46 | 24.91 | 343.44 |

Wall runs from llama_process through logits. Outside span is wall
minus first-start to last-end. Between events includes **real work**,
not just idle time. The gap from the second FFN input product to down
totals 18.77/18.69/18.81 ms, including SwiGLU and the down input cast.
The Q-to-attention-gate interval includes K/V and attention. Only
the first row starts with an empty cache; it includes cold costs.
Do not subtract these instrumented times from §46. Even free gaps
would not put this trace under the 173.15 ms budget.

**Serial schedule screen.** See `serial_fused_512x64_k256` in the §12
report. At ideal B70 rates, 12,561,034,510,336 MACs take 136.90 ms.
With whole groups (§39), charge 51 × 832 core-panels for FFN, 103 ×
52 for Q/gate and 51 × 64 for O. At 2800 MHz the 51,052 panels need
149.36 ms, leaving only 23.79 ms. Even ideal execution of this
schedule requires a mean active clock of at least 2415 MHz if all
other work is free.

If every separate F32-to-half activation conversion for these 307
products and every standalone F32 SwiGLU streams off chip at peak,
they cost 13.10 + 10.29 ms. The casts include the down input: do not
add it twice. These passes alone still fit by 0.40 ms, but adding
even ideal K/V GEMMs (0.99 ms) exceeds the remainder before SDPA,
normalization or the head. This is conditional on serial execution
and off-chip traffic, not a lower bound for cache hits, fused passes
or differently tiled kernels. Both group scheduling and intermediate
traffic matter.

The [offline fixture](../../tools/sycl-kernel-bench/kernels/glimmer-pp/README.md)
preserves §46's G31 device code. Compare the kernel section, not the
host DSO: cleaning up an unused pointer changed 209 instruction bytes by
shifting argument registers. Keeping its slot restored byte identity.

### 48. Combine SwiGLU and the down input cast (62ko, B70 Q4)

Read the §42 FFN up and gate outputs. Evaluate the ordinary F32
`(gate / (1 + native::exp(-gate))) * up` on a 256-thread launch.
Compare separate SwiGLU and F32-to-half conversion against writing both
representations in one pass, or only the half input to down. The first
two matched the captured F32 SwiGLU bitwise. All three matched its host
half conversion on **521,404,416 values**, including sign bits. Check
both ends of each output and that the half-only trial leaves the entire
F32 destination poisoned.

Use the last eight resident sets in a rotating pool, measuring first
start through last end with queue profiling. One warm-up per arm, then
12 balanced rounds, VALID 0/0. Median span divided by eight and scaled
to 51 blocks: **19.56 ms separate, 15.46 ms dual, 11.49 ms half-only**.
Both fused variants won 12/12 against separate. The control reproduces
the scalar operations, not the backend's conversion launch geometry.
No model throughput claim. Keep both outputs in the graph trial:
the half-only result does not prove the F32 graph value is disposable.

### 49. Could independent row strips fill the O and down tails? (ju9a)

The mixed FFN experiment in §42 violated data dependencies. Instead
finish causal attention for all rows, then split rows of O and the
FFN into equal strips. Use each original row's K walk. After O and
gate/up for strip zero, down for that strip can run alongside O for
the next. Repeat, then drain the last down before the next layer.
Keep Q and the attention gate full-width. Charge no time for other
work or strip boundaries. The comparison schedule keeps products
separate but launches all strips together for each product.

Each mixed stage has 104 O groups at 16 K256 panels and 104 down
groups at 78. At least one core must take four down, hence 312
panels. That packing fits: 20 cores each take four down, the other
12 take two down and up to nine O each (108 slots). This is a
balanced assignment, not a promise about the hardware scheduler.

| Rows per strip | Separate products, ms | Mixed O/down pipeline, ms |
|---:|---:|---:|
| 512 | 149.36 | 149.36 |
| 256 | 142.35 | 144.59 |
| 128 | 136.90 | 142.20 |

See `token_strips_64_k256` in the B70 report. These are ideal
arithmetic costs at 2800 MHz, not timings. Four strips already make
each separate group count divisible by 32. The pipeline loses that
advantage on gate/up and pays for two edge stages. Do not implement
this pipeline for balancing alone. Separate strips still duplicate
weight expansion; §36 found a large penalty from doing so.

### 50. Integrated dual-output SwiGLU (um9l, B70 Q4)

For adjacent SwiGLU and down nodes in the §46 scratch route, keep the
F32 graph output and write half values directly to the existing planned
activation slot. Require single-device eager execution, computed nodes,
ordinary two-source SwiGLU, full contiguous unscaled shapes, resident
AOS bindings, alias checks and the context's in-order queue. Retain
the bound owners through the down event. No new device storage.

**A passing isolated kernel can fail when moved to another translation
unit.** The first integration admitted all 153 pairs but changed 202044
of 202048 logits in the first captured row, and the top token in two
of 40 rows. Reject before timing. On §48's standalone probe, adding
only the experimental GEMM's `-fp-model=precise` changed 185,798,574
F32 SwiGLU results and 22,767 half values, including in the unfused
control. Removing the flag from the entire library changed the GEMM
device text from 31,168 to 31,104 bytes; reject that build offline.

Compile SwiGLU separately with the ordinary element-wise math options
and retain precise math for GEMM. The measured G31 GEMM section again
matched byte for byte. All 40 logit rows, 153 pair admissions, graph
and alias checks passed, as did the §45 short controls.

One unprofiled run: 102 pairs across warm-up and prompt,
**1753.68 PP512 / 33.41 TG128**, 291.96 ms prompt. VALID with throttle
0 to 1, launch load 3.14. Only 1.41 ms below §46 in separate runs;
not a confirmed incremental win. Still 118.80 ms over budget.
No production change or sustained claim.

### 51. Split only the final eight down groups (15a6, synthetic)

Keep 96 groups of 512 × 64 using §46's exact kernel text. In a second
launch cover columns 6144–6655 with eight more such groups, 16 groups
of 256 × 64 or 32 groups of 128 × 64. Use 16, eight or four workers
respectively. The smaller groups refill all weight fragments after
the compute loop rather than using the eight early producers. Keep
each original K32 split. No spills. Parity and timed binaries have
identical device code. All 132,907,008 expanded halves and 3,407,872
output floats matched, with guards; removing cuts changed 1,830,783
outputs.

Use §37's eight-call trains. Include the internal gap between launches
in every split sample. Both guards VALID 0/0. Median µs per product:
**1277.32 single**, 1747.42 two launches at original height, 1778.65
with the half-height tail, 1944.26 with the quarter-height tail. Zero
wins out of 12 against single for each alternative. Even the unchanged
height lost; do not attribute the whole loss to repeated expansion.
Reject the two-launch tail.

**One launch (csxc).** Keep 16 workers throughout. On the last eight
column groups all workers still produce and join the split barrier;
only the selected 16, eight or four compute and store rows. Compare
the original kernel against the remapped one with one, two or four
strips per tail group. Same §51 checks, all exact, no spills,
both guards VALID 0/0. Median µs: 1277.39 vs 1283.43, 1278.52 and
1276.57 respectively (3/12, 5/12 and 9/12 wins). The smallest median
difference in favor of a candidate scales to just 0.042 ms across 51
products. Keep the original. These are isolated screens, not changes
to §50's model time.

### 52. Activation cache hints for the fused K32 loop (y91f)

Keep §46's AOS expansion and change the 2 KiB activation block load.
On B70, §37 synthetic protocol, both guards VALID 0/0, exact operands,
outputs and guards, both reduction negative controls detected. No spills.
Projections from 12 balanced samples per shape, not model timings:

| Load message | 51 FFNs, ms | Wins vs default, up/down |
|---|---:|---:|
| Default | 174.90 | — |
| ca.ca | 195.95 | 0/0 |
| st.ca | 174.68 | 9/8 |
| uc.ca | 174.93 | 5/6 |

Parity and timed device code matched per variant. Streaming and uncached
each changed only one byte of the reference kernel. Explicit caching
changed 146 bytes, including DPAS ordering; it is not an isolated test
of cache behavior. No material improvement. Keep the default.

**Blocked activation layout (swf8).** Keep the default cache policy
and exact 2 KiB loads. Replace the row-major half matrix with a series
of 512-row panels at widths 32, 64 or 256, without dropping any K
values. Exclude packing time entirely. Same checks, both guards VALID
0/0. Projected 51 FFNs: 174.87 ms ordinary, 180.88/177.26/174.82 ms
blocked. All three lost every gate/up round. K256 won 10/12 on down
(1266.15 vs 1276.76 µs), only 0.54 ms across the 51 down products
even before packing. Do not change the activation layout.

### 53. Share K32 activation reads across two output tiles (lze0)

Combine two adjacent 512×64 tiles into one group of 32 workers, not
two groups communicating through SLM. Keep each worker's 32×64
accumulators. Stage 128 columns × K64 of weights and 512 rows × K32
of inputs in separate 32 KiB regions. Either let one worker of each
pair read both K16 halves and pass them to its peer, or have the
two exchange one half each. Both halve logical global activation
requests, saving 256 KiB per group per K256 but adding 512 KiB of
SLM reads and writes to 1088 KiB. These are not DRAM counters.

B70, §37 protocol. The initial conditional accumulator reset spilled
7680 bytes per worker. Masking instead restored spill-free code.
Each new kernel reported a 64-worker limit. Parity and timed ISA
matched, §46 control unchanged. Both shapes passed exact oneDNN
output comparisons, negative controls and guards. VALID 0/0 twice.

| Group and activation path | Gate/up µs | Down µs | Projected 51 FFNs ms |
|---|---:|---:|---:|
| Original 512×64 | 1076.77 | 1275.51 | 174.88 |
| 512×128, private reads | 1641.61 | 1988.80 | 268.87 |
| 512×128, one reader per pair | 1761.14 | 2107.19 | 287.10 |
| 512×128, exchange halves | 1797.96 | 2176.67 | 294.40 |

The new group's K32 barriers and K64 expansion schedule already lost
all 12 rounds on both products with private reads. Sharing added cost
on top. Reject this design; the test does not isolate barrier cost.

### 54. Parallel K832 leaves for K and V (jloe)

Use the §38 ordering, **not** the four-shape cut formula. For each
512×256 output, launch four 64-column groups per leaf. Each group
owns all 512 rows, expands the four intersecting K256 panels and
consumes only the 26 K32 steps inside its leaf. The next kernel folds
eight FP32 partials left to right. One output needs 4 MiB of partials;
a simultaneous pair needs 8 MiB. All submissions use one in-order
queue. No atomics or cross-group synchronization inside a kernel.

B70 synthetic, independent Q4_K matrices sharing an activation. Two
full expansion audits, repeated oneDNN reference, guard words, host
refold and all 2,097,152 output floats per eight-pair train passed.
Reversing the fold changed 1,278,736 results. Identical parity/timed
device code, no spills. Both guards VALID 0/0. Medians of 12 balanced
rounds, from first start through last end, divided by eight:

| Per K/V pair | µs | Wins vs oneDNN |
|---|---:|---:|
| Two deterministic oneDNN products, already expanded | 68.89 | — |
| Separate K and V, including expansion and merges | 62.38 | 11/12 |
| Joint launch and joint merge | 50.63 | 12/12 |

All arms start with half activations. The faster joint launch does
not prove graph adjacency. First test separate submissions: preserve
the original consumer order and reuse one scratch slot.

**Full model (zgaf, §12 B70 UD-Q4_K_XL).** Extend §50's scratch
backend at the same point after activation conversion. For the two
6656×256 AOS projections, require 4 MiB in the existing planned src0
dequantization slot before submitting the leaves and merge. No new
allocation, layout, queue or graph reorder. G31 code for the new
kernels matched the single-matrix probe, and the other products and
dual-output math were unchanged. The §13 differential capture admitted
312 K/V products, with all 40 logit rows identical, 30 graph replays
and no alias refusals. B50 Mistral and GPT-OSS and B70 Glimmer short
answers passed without experimental launches. All guards VALID 0/0.

One unprofiled run: **1773.76 PP512 / 33.42 TG128** (47.99% / 81.99%).
288.65 ms per prompt, **115.50 ms over budget**. Load 2.17 at launch,
peak host backing 10.81 GiB, 53/53 layers on device, graph replay
engaged. Warm-up and prompt together used 208 K/V, 204 up/gate, 102
down, 206 Q/attention gate and 102 O products. All 822 now expand
weights in the kernel. The 208 src0 scratch uses are **partial sums**,
not weight conversions. Peak demand 4096 KiB, capacity still 259584
KiB; src1 used 822 times, no growth in either slot. The difference of
3.31 ms from §50 is between single observations, not a paired estimate
or sustained qualification. No production change.

### 55. Repeated activation conversion (f8p0, B70 Q4)

See `q4_activation_reuse_scenario` in the §12 report. For each
512-row prompt there are 411 src1 uses, **not 411 independent casts**.
The 51 down inputs already come from dual-output SwiGLU. The other
360 are 52 × Q/K/V plus 51 each of attention gate, O, up and FFN gate.
Casting each normalized input once would leave 52 attention inputs,
51 FFN inputs and 51 O inputs. The final gather precludes a 52nd
batched gate. Sharing requires a lifetime proof, not a pointer cache.

At 608 GB/s the 206 duplicates represent 4,212,129,792 bytes or
6.93 ms if fully streamed. Charge the §47 whole-group arithmetic
floor plus ideal K/V, and price only the following additional traffic:
standalone casts, dual-output SwiGLU (14 bytes per element), and the
write/read of eight FP32 K/V leaves. With serial off-chip passes at
peak this leaves **−2.09 ms** today or **4.84 ms** with reuse, before
attention, head, normalization, the final single-row products and
other unpriced work. These are conditional costs, not measured bus
traffic or an upper bound on cast latency. Reuse may help, but does
not address the full 115.50 ms shortfall.

**Graph trial (8msi, scratch only).** At graph construction, extend
the existing direct Q4_K decode projection ordering to exactly 512
rows. Expand Q/K/V and the independent attention gate before the
first consumer, not after assigning storage. Leave the last gate
after the gather. In the eager backend, group only adjacent products
of one F32 input. Check active nodes, dense shapes, default precision,
resident AOS bindings, disjoint outputs and inputs, queue and planned
capacity. Write every output and retain the owners through the last
event. Submit K and V separately using the same 4 MiB region in order.
No retained activation pointer or extra allocation.

The three §54 G31 sections matched exactly. B70 §13 capture passed
40 rows byte for byte with 153 four-product groups, three final
Q/K/V groups and 153 FFN pairs. Src1 uses fell by 618 across three
full batches (1644 to 1026 including the short batch). All 30 graph
replays and the alias checks passed, VALID 0/0.

B50 Mistral and GPT-OSS and B70 Glimmer short controls passed with
zero experimental groups, VALID 0/1, 0/0 and 0/0 respectively. B70
Q4 §12: **1809.24 PP512 / 33.36 TG128** (48.95% / 81.85%). VALID 0/1,
launch load 1.89, peak backing 10.72 GiB, 53/53 layers offloaded, FA
replay engaged. Across warm-up and measured prompt, src1 used 410
times (2 × (154 casts + 51 dual outputs)), src0 used 104 times. No
slot growth or alias declines. Prompt time 282.99 ms, 5.66 ms below
§54 in separate runs, still **109.84 ms over budget**. The post-run
throttle flag and single observations preclude a sustained claim.
No production dispatch or hardware settings changed.

### 56. Fuse SwiGLU into the FFN gate projection (oaxf, B70 Q4)

**Numerical contract.** Run up first. Complete the gate's original
K32 prefix/suffix sum before applying SwiGLU. Match the ordinary
G31 dual-output kernel's instructions, not just its source formula:
multiply gate by −log2(e) rounded to F32, use hardware exp2, add one,
take the hardware reciprocal, then multiply that by the separately
rounded product of gate and up. Round to half only at the store.
The precise TU uses ESIMD operations explicitly. This is an empirical
match for this installation, not a general rewrite of SiLU.

**Replay.** Use the §42 inputs and all 153 distinct GGUF matrices.
Unlike the independent train, each down reads the half just produced
by the gate or dual-output kernel. Compare all produced F32 outputs,
all 521,404,416 halves and both guard regions per output. The half-only
variant leaves the F32 SwiGLU buffer poisoned; the gate buffer holds
only split prefixes, not a valid result. All three arms matched exactly.
Rotate the last eight resident sets in queue order. Time first up start
to last down end, excluding the common norm cast. Three warm-ups per
arm, then 12 balanced rounds, VALID 0/1. Scale each span by 51/8:

| FFN schedule | Median ms | Median paired saving vs §55, ms | Wins |
|---|---:|---:|---:|
| §55 up, gate, dual output, down | 221.75 | — | — |
| Gate epilogue retaining both F32 results | 218.47 | 3.08 | 11/12 |
| Gate epilogue emitting only half | 212.33 | 9.54 | 12/12 |

Even the best projection exceeds the **entire** 173.15 ms budget.
These spans are neither a profile of the model nor interchangeable
with §42's differently conditioned single samples.

**Graph trial, scratch only.** Require adjacent up/gate siblings,
ordinary two-input SwiGLU and down. Identify the gate via SwiGLU src0,
not sibling order. Require `ggml_can_fuse_subgraph` with only down
listed as output: an observed intermediate ends the scheduler's graph
view, and extra uses or output flags must decline. Check device access,
bindings, disjoint up and gate storage, aliases, shapes and precision
before submission. Keep §55's retained owners through down. Gate reads
the half norm in src1 while writing the new half input to down, so
queue order alone cannot make src1 safe for both. Use the separate
planned src0 slot (19.5 MiB), also used for K/V at disjoint times.

All four measured device sections matched the offline fixture. All
153 epilogues admitted in the §13 capture; all 40 logit rows exact,
replay and alias checks passed. B50 Mistral and GPT-OSS and B70 Glimmer
short controls passed without admitting an epilogue. Capture and all
three controls VALID 0/0.

B70 §12 **1861.50 PP512 / 33.40 TG128** (50.36% / 81.95%), VALID 0/0,
launch load 3.23, peak backing 10.49 GiB, 53/53 layers on device,
FA replay engaged. Warm-up plus measured prompt: 102 epilogues, 308
src1 and 206 src0 uses, no slot growth. **275.05 ms**, 7.94 ms below
§55 in separate observations and **101.89 ms over budget**. Not paired
model runs or sustained qualification. No production dispatch change.

### 57. Joint gate and up projection (3euw, B70 Q4)

Revisit §36 with the byte unpacker and §56 epilogue. Each of 624
groups accumulates the same 32 columns of gate and up, not 64 columns
of a single matrix. The two row halves still have their original
independent cuts. Store partials in the two original F32 regions.
Finish both sums before applying the same reciprocal and multiplication
sequence. No separate up launch, no full up readback and no change to
the planned half slots or graph admission. This is not half the GEMM
work: 624 groups replace two sets of 312.

Use §56's dependent train and checks. The control uses the same
measured device text as §56. Check the joint variant writing both F32
projections against all captured gate/up values. For the half-only
variant those buffers are only prefix scratch. Both matched every half
and down float and passed guards across all 51 layers. No spills.
Guard VALID 0/1. Median time scaled to 51 FFNs and median of the
12 paired differences, in ms:

| Schedule | Median | Saving | Wins |
|---|---:|---:|---:|
| §56 separate up then gate epilogue | 213.67 | — | — |
| Joint retaining F32 gate and up | 210.01 | 3.63 | 11/12 |
| Joint half-only | 208.76 | 4.86 | 11/12 |

The half-only schedule saves 51 launches. At perfect issue it still
requires 20 whole groups on a busiest core for the two projections
combined, the same as 10 + 10 in §39. It does not solve the matrix
throughput shortfall.

The scratch caller replaced only §56's two input launches. The device
sections for the joint projection, down, K/V and merge matched the
isolated trials. All 153 joint groups admitted in the §13 capture,
40 logit rows bit-identical, replay and alias checks passed. Short
B50 Mistral and GPT-OSS and B70 Glimmer controls passed with zero
joint launches. Capture and all three controls VALID 0/0.

B70 §12 **1893.93 PP512 / 33.40 TG128** (51.24% / 81.95%), VALID 0/1,
launch load 1.87, peak backing 10.61 GiB, 53/53 layers on device,
FA replay engaged. Warm-up plus timed prompt: 102 joint launches,
308 src1 and 206 src0 uses without growth. Prompt **270.34 ms**,
4.71 ms below §56 in separate runs but **97.18 ms over budget**.
One observation with post-run throttling, not sustained qualification.
No production dispatch change.

### 58. Required prompt clock after joint fusion (jhmo)

See `q4_joint_prompt_scenario` in the §12 report. Keep the original
173.153 ms target and price the §57 schedule, not the observed
throughput. With separate launches and one core owning each output
group, the busiest cores still need 51,052 K256 panels for the large
products. K/V each have 32 equal K832 leaf groups. At perfect issue
and 2800 MHz these products need 149.36 + 0.99 = **150.35 ms**. At
2226 MHz, the §42 serial FFN sample mean, that would be **189.12 ms**
before any other work. This is a sensitivity check, not a clock
measurement of §57.

| Assumptions | Required mean active MHz at perfect issue |
|---|---:|
| All prompt MACs perfectly divisible | 2240.00 |
| §57 batched projections only, all other work free | 2431.30 |
| Same plus ideal attention and single-row MACs | 2441.47 |
| Also stream 154 casts and K/V leaf write/read at 608 GB/s | 2528.42 |

The third row requires 87.20% of peak issue even at maximum clock
and leaves 22.17 ms at perfect issue. The last row charges 5.95 ms
of serial passes and requires 90.30% at maximum clock. Neither
prices the rest of the graph. The last row is conditional on traffic,
not a floor if reuse or overlap removes passes. Neither eliminating
more elementwise kernels alone nor perfectly balancing the same
groups at the §42 clock would suffice under these assumptions.
The next matrix schedule needs both a cycle count and observed clocks;
no change to hardware limits or acceptance targets.

### 59. One continuous dependent train (gl8s, B70 Q4)

Use §42's 51 distinct real inputs and 153 matrices with the measured
§57 Joint and Reuse device sections. Run the first 24 FFNs, poison
all outputs again, then submit the complete train on one in-order
queue. Each down consumes the preceding joint result; the next FFN
starts from its captured norm. Check all half inputs, down outputs,
untouched F32 SwiGLU storage and guards after the last event. All
exact. The 102 event intervals were ordered and did not overlap.

| Device span | Joint | Down | Gaps | Host span | Useful TFLOP/s |
|---:|---:|---:|---:|---:|---:|
| 178.314 ms | 108.904 ms | 69.366 ms | 0.044 ms | 178.364 ms | 116.78 |

Read frequency and throttle status as in §39. VALID 0/0, yet 17/75
interior samples flagged throttling, mean 2258 MHz. Neither frequency
nor power settings changed. This is **not** §57's eight-set rotating
experiment; do not treat the difference as a speedup or subtract the
train from model wall time.

At that sampled mean the 832-panel schedule would need **153.92 ms**
at perfect issue against §32's optimistic 148.11 ms allowance. With
perfect division, 140.70 ms. Conversely, keeping the estimated cycle
cost (178.314 ms × 2258.27 MHz ≈ 402.68 million cycles) at 2800 MHz
would take **143.81 ms**. Even with all other counted work at §58's
whole-group peak (26.84 ms), that leaves only **2.50 ms**, less than
the 5.95 ms serial traffic scenario. These are sensitivity estimates,
not cycle counters, clock limits, or proof of impossibility. The gaps
between these launches are not the missing 97 ms.

### 60. Eliminating the per-panel accumulator reset (pnpi)

The §57 joint and down loops still have §33's 64 predicated SIMD32
clears after an uncut K256 panel (60 on the no-store path plus four
at the join). Simply branching around the reset required 9728/10816
bytes of per-thread scratch on joint/down. Reject offline.

Instead save the prefix without clearing. Begin the suffix with a
zero-accumulator DPAS at the first K16 of the cut. Handle a cut at the
start of a new K256 panel too: four of 31 gate/up and six of 31 down
cuts. G31 emitted no predicated clears or spills but 64 static DPAS
instead of 32. Run §59 once per arm, control first. Both trains passed
the full half, down, event and guard checks, VALID 0/0.

| Schedule | Joint ms | Down ms | Span ms | Mean MHz | Flagged samples | Estimated Mcycles |
|---|---:|---:|---:|---:|---:|---:|
| §57 | 109.70 | 69.34 | 179.08 | 2232 | 18/77 | 399.65 |
| First suffix DPAS from zero | 125.89 | 75.92 | 201.85 | 2301 | 46/87 | 464.46 |

Reject. Despite a higher sampled mean clock, both products missed
the control. Single trains do not isolate the extra branch cost.
No additional model load or dispatch change.

### 61. Smaller down groups with K128 staging (zgsh)

Keep §57 Joint unchanged. Give each down worker 64 rows by 32
columns and retain K32 activation reads. Stage 128 of the 256
weights per column at a time, alternating halves of a 16 KiB SLM
reservation. Four workers cover half the rows and must expand each
weight twice across groups; eight cover all rows. Both double
logical activation reads vs the 64-column control. Neither spilled.
The smaller SLM reservation is verified, actual occupancy is not.

| Down group | Groups | Joint ms | Down ms | Span ms | Mean MHz | Flagged samples | Estimated Mcycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| §57 512×64 | 104 | 109.36 | 69.68 | 179.08 | 2231 | 17/77 | 399.49 |
| 256×32 | 416 | 110.06 | 93.94 | 204.04 | 2242 | 36/88 | 457.40 |
| 512×32 | 208 | 108.90 | 103.90 | 212.84 | 2255 | 18/93 | 479.89 |

§59 checks passed in order, VALID 0/0. A concurrent ffmpeg process
targeted renderD128 (iGPU, not B70). Treat as a diagnostic, not a
clean baseline. The unchanged joint times were within 1 ms of the
control, but even perfect group division (416/32) lost over 24 ms
on down. Reject both before integration.

### 62. Split activation messages in Joint (qqln)

Use the §59 train with unchanged down. Issue two 1 KiB activation
loads instead of one 2 KiB load. The row split retains each K32
fragment across all four column strips. The K split uses each K16
fragment for all 32 rows. Inspect the G31 loop: the control loads
activations before the eight SLM reads. Both alternatives issue
all eight SLM reads first. The row split issues both activation
loads before the first DPAS. The K split delays the second load
until after eight DPAS. All three have 32 DPAS and no scratch.

| Activation per message | Joint ms | Down ms | Span ms | Mean MHz | Flagged samples | Estimated Mcycles |
|---|---:|---:|---:|---:|---:|---:|
| §57 32×K32 | 109.58 | 69.72 | 179.34 | 2242 | 19/77 | 402.05 |
| 16×K32 | 111.78 | 69.91 | 181.74 | 2218 | 14/76 | 403.13 |
| 32×K16 | 128.18 | 70.73 | 198.96 | 2192 | 43/86 | 436.13 |

All exact, VALID 0/0. No evidence of a gain for the row split;
delaying the second K16 load lost over 18 ms on Joint. Single
observations. Retain §57, no model timing or production change.

### 63. Reconstruct the integrated caller (2z3e, B70 Q4)

The kernels alone do not reproduce §57. See the isolated
[graph overlay and public-API capture](../../tools/sycl-kernel-bench/kernels/glimmer-pp/README.md).
No ordinary build applies the patch. Use the measured §57 device
sections and §55 ordering before allocation. Reject partial FFN
chains, keep the planned norm and down inputs distinct, and retain
all grouped owners through the last event on the main queue.

The first reconstruction tried to dispatch O only in the eager
group matcher. The §13 hash, decode graph and alias checks all
passed, but **0 of 153** O products used the experiment. Reject.
Restore the O hook after the ordinary matrix activation cast. The
changed build then passed all 40 rows, 153 joint, 153 down, 309 Q
and attention gate, 312 K/V and 153 O calls, three decode recordings,
30 replays and no scratch growth. The two dequantization slots had
720 src0 and 873 src1 uses including the short prompt. Capture and
three short controls VALID 0/0. No experimental projection on the
short B50 Mistral, B50 GPT-OSS or B70 Glimmer controls.

The offline checker rejects the first reconstruction even with
correct logits. Also tested damaged capture bytes, a duplicate
report, incorrect replay count, missing experiment library, wrong
alias denominator and scratch growth. Checked patch application
and CMake link generation separately; the tested binaries relinked
the two changed translation units against the existing isolated
Release objects. Host changes preserved all five G31 text hashes.

### 64. Clocks inside the two timed phases (p952, B70 Q4)

One §12 benchmark with §63's verified binaries, 53/53 GPU, FA replay,
no alias declines, 102 joint calls and 308/206 src1/src0 uses with
no growth. Guard VALID 0/0, launch load 2.73, peak host backing
10.48 GiB. Read-only sampling; no settings changed.

| Phase | Time ms | Tokens/s | Peak fraction | Interior mean MHz | Range MHz | PL2 samples |
|---|---:|---:|---:|---:|---:|---:|
| PP512 | 271.647 | 1884.80 | 50.99% | 2138.18 | 2033–2267 | 89/114 |
| TG128 | 3840.519 | 33.33 | 81.77% | 2295.99 | 2283–2450 | 1748/1748 |

An external reader timestamps each measured `--progress` line
(not warmup) and the flushed JSON result on the same pipe. The
intervals were 38 and 111 µs shorter than the reported times.
Use the reported duration from each start marker, excluding the
outer 10 ms at each end for sampling only. Maximum sample gaps
2.32/2.74 ms. Read act_freq, throttle/status and throttle/reason_pl2
in sequence. Status counts equaled PL2 counts. The two clean
endpoints missed in-run throttling. Marker delivery and sampling
can perturb timings. No sustained claim or speedup over §57.

Decode represents 497.16 GB/s of useful traffic, not a bus counter.
Prompt represents 93.57 useful TFLOP/s and misses by 98.49 ms.
If all MACs ran at perfect issue at that prompt mean, even perfect
division would take 181.40 ms; §58's whole groups, 197.71 ms.
Conversely, scaling the observed time inversely with frequency
to 2800 MHz would still take 207.44 ms. This optimistic scenario
scales even host work. The sampled phase mean is not the clock
of any particular kernel or a ceiling on a different schedule.

### 65. Can the real half activations use a lossless byte dot? (105w)

Extend 9rl6's general counterexample to §42's actual data. Give
each K16 activation vector its own offset and scale, and permit
arbitrary individual exceptions computed for free. Ignore weight
coding, packing, group alignment and accumulation order. For a
retained subset, multiply the halves by 2²⁴ to obtain integers.
Subtract the smallest. Let g be the GCD of these differences.
The subset fits exactly iff the largest difference is at most
255g, including the constant case. Dividing by g gives the codes;
any other affine integer coding needs at least that span.

Sort, then extend each candidate subset in order. Its span cannot
decrease and its positive GCD cannot increase. Prune failed subsets
and those too small to improve the best count. Compare against all
65535 nonempty subsets for 24 controls. A separate scan with up
to two deletions also found no fits. Both reproduced §43's zero
counts. No GPU run.

| Input | K16 vectors | Fewest exceptions | Mean exceptions | Fit with ≤8 |
|---|---:|---:|---:|---:|
| FFN norm | 10,862,592 | 4 | 12.191 | 541 |
| Down | 32,587,776 | 7 | 12.399 | 209 |

Even giving away half the entries admits only **0.00354%** of
FFN MACs (weight the fractions 2:1 for up/gate vs down). At the
§64 PP clock, even starting from perfectly divisible peak FP16
would require speeding up **11.10%** of FFN MACs by 2× to reach
the target: 2 × (1 − 2138.18/2240) × 25.419/20.823. Reject this
affine-byte shortcut. This is not a bound on nonlinear coding,
other prompts, or a schedule with different clocks.

### 66. Can reciprocal binary shifts reduce switching? (zvoo)

Try X/2 and 2W, or 2X and W/2, **after** half rounding. Require
exact halves across all 512 rows and all columns sharing a scale,
including both matrices for joint. Halving fails for odd unsigned
magnitudes below 0x0800 (including the lowest normal binade).
Doubling fails from 0x7800. Check boundary witnesses including zero,
the two smallest subnormals, the lowest normal plus one ULP and
32768. On §42's operands no doubling overflowed. All three §43
zero counts matched. Host-only eligibility, not device parity.

| Input | Channels permitting X/2 | K16 permitting X/2 | K256 permitting X/2 |
|---|---:|---:|---:|
| Joint | 328441/339456 | 12704/21216 | 2/1326 |
| Down | 481979/1018368 | 95/63648 | 0/3978 |

No K16 permits W/2, even restricting to just its even or odd
channels. A fixed nonzero shift over an entire projection fails
in either direction. Larger shifts cannot repair lost bits.

For the remaining K16 choices, count differing activation bits
between successive DPAS operands **within** each K16 in §57's
source order. Per worker, four eight-row fragments repeat four
times. Count 12 within-traversal and three wrap transitions;
omit the K16 boundary. Count each input tile once, not once per
output group. Independently check X/2 by a half round trip.

| Input | Original flips | Shift every eligible K16 | Best per K16 | Best per channel |
|---|---:|---:|---:|---:|
| Joint | 4454660669 | 4421195288 | 4402964257 | 4368882961 |
| Down | 13771444245 | 13771308980 | 13771297884 | 13729370629 |

Even choosing X/2 or identity per channel with free hindsight
saves only 1.93% and 0.31% on this proxy. It excludes weight
switching, decisions, scaling and the cost of checking live
inputs. It is not a power or frequency model. At unchanged
§59 cycle cost even 2800 MHz projects to 143.81 ms for FFNs
alone; §64 already rejects a clock-only solution for the full
graph. Do not add data-dependent scaling or run a GPU trial.

### 67. Ordered down checkpoints without repeating expansion (8hmg)

Keep all 512 rows of each 64-column tile together. Divide some
tiles across two in-order launches. Write the FP32 accumulator
to its own output and load it **as the accumulator** in the next
launch. Choose tiles where both row halves have their §36 cut
strictly after the checkpoint, so neither needs output to hold a
live prefix yet. Never add a separately summed tail. No new weight
expansions, arithmetic cuts, host waits or additional storage.

Two ideal assignments, measured in K256 panels. A slot processes
one group at a time. These are packings, not claims about SYCL
group placement, occupancy or attainable bandwidth.

- **32 full-rate slots:** run 32 prefixes of 20 panels. Then eight
  slots run four continuations of 58 each, and 24 slots run three
  untouched tiles of 78 each. Cost 20 + 234 = **254**, attaining
  ceil(104 × 78 / 32). Compare 312 without checkpoints.
- **64 half-rate slots:** 20 slots run three 26-panel prefixes
  each, 44 run one untouched tile each. Then 60 slots finish the
  remaining 52 panels. Cost 2 × (78 + 52) = **260** vs 312.
  Both assignments have 72 eligible tiles. The §33 timings suggest
  considering this second case rather than assuming one group/core.

For two phases with a uniform checkpoint and all untouched tiles in
the mixed phase, each migration costs 256 KiB of logical traffic.
With 32 slots, to beat 312, a slot taking four tiles must have at
least two migrated: one merely saves the length of the other phase.
More generally a slot taking 3 + r tiles for positive r needs at
least r + 1 migrated (each piece saves less than 78 panels, and
one saving is cancelled by the other phase). Thus at least nine
migrations, not necessarily sufficient. With 64 slots at least 41
must migrate: 64 untouched tiles occupy every slot for 78 panels
and adding even one fragment then costs at least the original total
across both phases. The witnesses above cost 8 and 15 MiB per layer.

The offline `check-split.cpp` checks phase coverage, slot capacity,
both row cuts and a rounding counterexample. Dropping the second
row check, restarting instead of continuing, and shortening the
20-panel prefix by one each failed. No device test. Across 51 layers
at 2800 MHz and perfect issue these packings reduce §58 by 8.65
and 7.76 ms before checkpoint costs (0.70 and 1.32 ms if streamed
serially at 608 GB/s). Even the first still requires 2302 MHz
for all prompt MACs at perfect issue. Scaling only §59 down by
254/312 leaves **165.38 ms** for the FFN kernels vs 148.11 ms.
Balancing alone fails the screen; retain the assignments for a
different compute path rather than timing a standalone migration.

### 68. Decode stability across the prefill experiments (0kdt)

Recheck all ten B70 Q4 benchmark logs from §§34–64. Exclude the
initial §45 deployment (r0nk, SUSPECT signal 134) even though it
printed JSON. The nine VALID processes span 2026-12-20 21:20 to
2026-12-21 03:28 UTC. No new GPU run.

| Section | TG128 t/s | Post throttle | Log SHA256 prefix |
|---|---:|---:|---|
| 34 | 33.459141 | 1 | 86aa56717c9a |
| 45 corrected | 33.229752 | 0 | 4c3f5412c1b3 |
| 46 | 33.391591 | 0 | 984203a98ba6 |
| 50 | 33.406360 | 1 | 55e11298bedc |
| 54 | 33.422661 | 0 | 7dd881f2aff0 |
| 55 | 33.363059 | 1 | 050e9f27d2cb |
| 56 | 33.401658 | 0 | 0ba572ce88d1 |
| 57 | 33.400991 | 1 | 52f1b2f06067 |
| 64 | 33.328831 | 0 | 41b54dac3e0e |

All nine rates agree with 128 divided by the single recorded
duration to within 0.0000005 t/s. Same §12 arguments and TG JSON
configuration (effective TG ubatch 128), 53/53 offloaded, raw
32002.9 MB and 29888 MiB reported free. Each logged 52 ESIMD
attention nodes on replay admission, 128 graph reuses, 0/1723
alias declines and 1044 Q8 scratch uses with no growth. The
benchmark reports base commit d0ffbb64ee even when loading
different prefill libraries. Do **not** pool as one binary.

Across experiments: **33.378 ± 0.066 t/s** (sample SD), range
33.230–33.459, mean **81.89%** and minimum **81.53%** of the
§12 ideal. All nine exceed 32.61 t/s. The five with both endpoint
flags clear averaged 33.355 ± 0.078 (33.230–33.423). This subset
is not throttle-free (§64). Neither set establishes a sustained
single-build baseline, an A/B gain, or PP512 qualification.

### 69. Projection time in the actual joint graph (v1of)

The §47 breakdown predates the joint, shared casts and parallel
K/V leaves. Use the optional event capture in the §63 fixture.
Both builds matched all five device text hashes. B70 Q4, VALID
0/0, peak backing 10.73 GiB. All 40 logit rows exact. Projection
counts, replay, scratch and alias gates passed. Read events only
after ordinary logits readback. All 1392 intervals were positive,
ordered and non-overlapping. Reject missing, extra, misplaced,
relabelled, reversed or overlapping events and a too-short wall.

Milliseconds per full batch. Sum includes all 464 events, including
the K/V folds. Wall covers llama_process through logits readback.
Outside excludes the span from first event start to last event end.

| Start | Q + gate | K/V + folds | O | Joint | Down | Sum | Gaps | Outside | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 23.98 | 2.96 | 14.67 | 113.89 | 66.81 | 222.30 | 137.49 | 42.17 | 401.96 |
| 528 | 23.85 | 2.89 | 14.55 | 111.28 | 66.78 | 219.35 | 60.54 | 26.32 | 306.21 |
| 1040 | 24.51 | 2.96 | 14.79 | 114.12 | 68.33 | 224.72 | 71.29 | 25.15 | 321.15 |

The attention gate to O gaps include attention, gating and the O
input cast. They totalled 121.65/44.73/55.12 ms. The first layer
alone accounted for 95.48/3.59/3.22 ms; the respective medians
over 51 layers were 0.529/0.830/1.035 ms. Do not charge the cold
outlier to steady attention or call these intervals idle. O to
Joint and Down to the next Q together took 15.56/15.52/15.87 ms,
including residuals, norms and casts. All other gaps combined
were below 0.30 ms per batch.

Only the first row starts empty. None is an unprofiled benchmark.
Even deleting everything outside the projection events leaves
**222.30 ms** there. Joint plus down alone cost **180.69 ms**.
These numbers confirm the FFN problem inside the graph, not just
in §59's replay. Do not subtract them from §57's model wall.

### 70. Register-only issue with real operand fragments (hwhr)

§40's register control reused **one** constant operand pair. Instead
give each of 4096 workers one K32 slice of a 32×64 product. For worker
t, take rows starting at 32 × (t mod 16), K32 block 37t mod (K/32),
and 64-column block (19t + floor(t/(K/32))) mod (N/64). All 4096
(K, column) pairs distinct per matrix. Use §42 layer zero norm and
gate weights or SwiGLU and down weights rounded to half. Compare
with 0.125 × 0.5 constants in the **same** kernel.

Load once into registers. Repeat the two K16 updates 4096 times,
store 16 FP32 fragments per worker. G31 256 GRF, no spills. The
loop has 32 DPAS, 16 accumulator chains, eight distinct activation
and eight distinct weight register fragments and no sends. Device
text SHA256 d2812ed7d428ddf7da8afcc2a34c608629c492035b2aede6512c173f62130bf1.
Check constants exactly, all outputs finite, real values nonuniform,
nine cells per worker after one K32 against a double dot (absolute
error ≤ 1e−5 × sum of absolute products + 1e−9). Compare all outputs
and guards after each train against an untimed long-loop run.

Four samples per case in order 012, 210, 120, 021. Four warmups
then ten launches per sample. Include gaps (at most 5.11 µs total
per sample), 21,990,232,555,520 repeated ops. Use §39 sampling.
VALID 0/1. No model load onto GPU, no changes to card settings.

| Inputs | Median ms | Issued TFLOP/s | Mean MHz | Flagged samples |
|---|---:|---:|---:|---:|
| 0 constants | 120.62 | 182.31 | 2790 | 29/189 |
| 1 gate | 137.28 | 160.18 | 2456 | 224/224 |
| 2 down | 140.57 | 156.44 | 2422 | 225/225 |

These are **not useful model ops**. Repetition eliminates almost
all operand movement and changes switching across K. The sampled
clock still fell on real fragments. Conversely, those rates exceed
§32's 140.59 TFLOP/s screen, so the issue loop alone does not
explain the miss.

If the two real-fragment rates applied to the three FFN products
(use gate for up), the arithmetic would take 131.03 ms with perfect
division. Charge 640/624 for joint and 128/104 for down: **143.49 ms**,
leaving just 2.82 ms after §59's ideal 26.84 ms for other work.
Replacing the down factor with §67's 254/253.5 gives **133.34 ms**,
leaving 12.97 ms before checkpoint traffic, feeding the DPAS,
elementwise kernels and any losses outside the FFN. In §69 even the
two residual/norm intervals totalled over 15 ms. A viable experiment
must address operand supply, group balance and non-GEMM cost together.
No change to the target or production dispatch.

### 71. Warm empty-prefix time outside the projections (xyms, B70 Q4)

One guarded model load, 2026-12-22, VALID, throttle flag 0 before and 1 after,
peak backing 11.14 GiB, no kernel faults. The section 57 overlay plus `trace.patch`,
all five device text hashes unchanged. The 40-row file has the section 13 digest.
Then three PP512 repeats, each after `llama_memory_clear`, in the same process:
all three output rows match the first row bit for bit.

Read the in-order queue's last event at every graph node. Charge the time from one
mark to the next to that node, so the charges add up to the device span exactly.
Reading the event is **not** free: oneAPI 2026.2 submits a marker when the last
command has no event. View-only nodes measure it: median 3.02 us, p10 to p90 2.81
to 3.33 us, 1872 samples. Subtract one per mark, 4.9 ms per batch. That spread is
about 0.5 ms per batch if it were all one-sided. Do not read these walls (294.67,
283.11, 286.14 ms) as a benchmark; section 57's PP512 is still 270.34 ms.

Milliseconds in layers 1 to 50, middle batch (warm2), archived in
[the warm profile](2026-12-22-glimmer-b70-warm-profile.txt):

| Work outside the projection kernels | ms | us per layer |
|---|---:|---:|
| oneDNN attention | 9.71 | 194 |
| Post norms with residual, two per layer | 8.57 | 171 |
| Attention gate sigmoid | 6.89 | 138 |
| Pre norms and the Q and K norms | 6.81 | 136 |
| Q permute to half | 2.42 | 48 |
| Gate product | 1.90 | 38 |
| Casts before Q group, FFN and O, with gaps | 2.93 | 59 |
| Q and K rope | 1.65 | 33 |
| K and V cache writes | 1.27 | 25 |
| Mask staging, one copy per layer | 1.11 | 22 |
| Layer 0 and input / layer 51 and head | 1.08 / 2.66 | — |
| **Total** | **47.03** | |

The three warm totals are 45.32, 47.03 and 47.29 ms. The cold first batch has
310.84 ms: section 69's 26.69 ms gate-to-O figure left out its first layer, and
its 42.17 ms outside the device span was host work on a new graph. Host time
before the first node is 2.2 to 2.4 ms when the graph is reused and 22.8 to
24.9 ms when the previous batch had another shape. A benchmark does not see the
latter; a prompt after a decode does.

**Consequence for 80%.** The section 57 schedule leaves 22.80 ms at perfect issue
and 2800 MHz, or 31.45 ms with section 67's ideal checkpoints. The measured
remainder is 47.0 + 2.4 ms. Matrix work alone cannot close the gap: section 67's
floor would need 3206 MHz. Suppose instead that every batched product ran at
section 70's register-only rates with free loads: 159.0 ms, which leaves 14.2 ms.
Attention as it is now, both residual paths streamed at 608 GB/s and the host
take 10.1 + 8.0 + 2.4 = 20.5 ms. So 80% needs an exact attention kernel several
times faster than oneDNN's **and** matrix loads that cost nothing. Neither exists.
This is a conditional result from measured rates, not a hardware limit.

**What can be recovered.** The sigmoid, gate product and O cast take 183 us per
layer; one pass over the same bytes takes 35 us at peak bandwidth. The generic
unary kernel (`element_wise.cpp`, `ggml_sycl_op_unary`) derives four 64-bit indices
per element, also for contiguous tensors. Norm, residual and cast fusion can save
up to about 8 ms, the gate path about 7.5 ms, Q norm, rope and permute about 3.5 ms
and mask staging about 1 ms. These are streaming estimates, not measured savings.

### 72. Whole-prompt screen of the exact candidates (5q69, B70 Q4)

Question: do the exact candidates reach 173.153 ms for the 512-token prompt?
Answer: no. The numbers below come from the logs named in each row. The
copied lines are in [the screen inputs](2026-12-22-glimmer-b70-screen-inputs.txt).
The warm trace is [the warm profile](2026-12-22-glimmer-b70-warm-profile.txt).
The ledger is `python3 -B scripts/glimmer-roofline.py --screen`. Its gate is
`--self-test`, which refuses a section 69 interval as a warm part, padded work,
a ledger without head, tail, transfers or host, overlapping rows, first and
settled in one sum, and any total between 173.000 and 173.154 as a pass.

**What the five units measured.** All guards VALID, rc 0, no kernel faults.
Negative results are in the table.

| Unit | Change | Exact | Per kernel | Whole prompt, first / settled | Result |
|---|---|---|---|---|---|
| fvwu | Replay of the 51 dependent FFNs | 51 of 51, no-cuts control differs (165603 half, 166942286 down) | 179.996 ms span, one round | not in the model | A vehicle, not a saving. The first timing was a marker, not the kernel, and was rejected. |
| f04t | Contiguous unary fast path (sigmoid) | 748 cases, 0 failed | 458.1 to 45.0 us isolated | 5.86 ms faster, one repeat per run, first clock only, other build | In the base since f04t. The model trace shows 138 us per sigmoid, not 458: not explained. |
| 9io2 | Fused norm with residual and cast | 10 operand sets and 2 in-place forms | 158.1 to 101.2 us per site, 101 sites = 5.79 ms | 5.92 / 7.10 ms faster | Gain seen in the prompt. |
| cue2 | 128-row attention tiles | 6 operand sets, start 0 only | 166.8 to 115.3 us per layer = 2.68 ms | 2.42 / 3.24 ms faster | 32 and 64 rows and K bounding change bits or add nothing. Start 528, 1040 and local 4096 stay declined. |
| cue2 | Mask staged once | exact | 10045.7 to 8689.4 us = 1.36 ms | 0.43 / 1.87 ms faster | Small. |
| p1vl | Hint and checkpoint arms in the FFNs | 14 of 14 arms, restart control differs | hint6 +0.75 ms, ckpt4 +4.18 ms against 179.02 ms | not in the model | Slower in 4 of 4 rounds. The control stays best: 0 ms. |
| p1vl | 6-panel hint, other shapes | all bits equal | q 244.9 to 227.2 us (ratio 0.928, faster in 3 of 3 rounds) | not in the model | o, kv, up and down: no gain. Q hint is conditional. |

All three hooks together in the model: 267.70 to 258.63 ms first, 285.13 to
274.98 ms settled. That is 9.06 and 10.15 ms. The three hooks alone sum to
8.77 and 12.20 ms, so they are not additive on the settled clock. Only the
joint figure is a credit. The per-kernel savings above are the same work seen
earlier, never a second credit.

**Direct whole prompt (measured, in the model, complete).** Two runs per arm,
five repeats each. The first repeat runs on a cool card. Repeats 3 to 5 are
settled. The two clocks are never mixed in one sum.

| Arm | First, ms | Settled, ms |
|---|---:|---:|
| base | 267.70 | 285.13 |
| tiles | 265.28 | 281.90 |
| norm | 261.78 | 278.03 |
| mask once | 267.26 | 283.26 |
| all three | 258.63 | 274.98 |
| over 173.153 (all three) | **85.48** | **101.83** |

**Ledger, settled clock, model vehicle.** Measured in the warm trace
(`warm2`, with the event marks in place, before f04t and the three hooks).
The rows add up to the host wall of that batch, 283.11 ms.

| Part | Kind | ms | Source |
|---|---|---:|---|
| J, joint gate and up (51) | measured | 116.46 | warm trace |
| D, down (51) | measured | 69.41 | warm trace |
| Q and gate (103) | measured | 25.04 | warm trace |
| K and V (104) | measured | 2.64 | warm trace |
| O (51) | measured | 15.09 | warm trace |
| Folds (104) | measured | 0.35 | warm trace |
| Gap Q to O (attention, norms, gate, mask) | measured | 31.41 | warm trace |
| Gap O to J | measured | 8.50 | warm trace |
| Gap D to Q | measured | 8.65 | warm trace |
| Five small gaps | measured | 0.31 | warm trace |
| Head, before the first projection | measured | 0.31 | warm trace |
| Tail, last event to graph end | measured | 2.71 | warm trace |
| Host, wall minus device end | measured | 2.24 | warm trace, PP_HOST 2.22 |
| Transfers | **unknown** | none | not timed apart |
| **Measured total** | | **283.11** | over by 109.96 |
| Event marks, 1607 x 3.02 us | conditional | -4.85 | section 71 |
| Three hooks in the model | conditional | -10.15 | bench arms, other vehicle |
| Q hint, 103 launches | conditional | -1.35 | time-shapes.log, replay |
| **With the conditional credits** | | **266.76** | over by 93.61 |

The first clock has no component profile. Every part is unknown there, so
that ledger decides nothing. Its verdict is the direct row above.

**Verdict.** The target is not met, by a wide margin.
1. In the model with all exact hooks: 85.48 ms over on the first clock and
   101.83 ms over on the settled clock.
2. The FFN replay alone is over. Its best arm, the joint control, takes 179.02
   ms for 51 FFNs (joint 109.23, down 69.62, 2231 MHz). That is 5.87 ms above
   the budget before any projection of Q, O or K and V (43.18 ms in the replay
   shapes), attention, norm or host work. In the model the same 51 FFNs take
   185.87 ms, 12.72 ms above.
3. **The largest measured interval is J**, 116.46 ms in the model and 109.23 ms
   in the replay. Then D with 69.41 ms, then the attention gap Q to O with
   31.41 ms.
4. No exact candidate removes more than a few milliseconds. All three hooks
   together take 10.15 ms, the Q hint saves 1.35 ms if it carries over.

ur0k still integrates every variant that is exact and faster: 128-row tiles,
mask once, the fused norm and the 6-panel Q hint. It does not integrate the
FFN hint or checkpoint arms: both are slower. This section moves no number
into a pass.

**Vehicles.** The replay (settled clock, FFNs back to back, no other work) and
the model are different vehicles. The model's J is 7.23 ms longer than the
replay's for the same 51 FFNs. D agrees within 0.21 ms. Replay figures are
used only for the lower bound and the Q hint. The ledger total uses model
rows only.

**Still unknown.**
- Time of the transfers (token, mask and logits copies) apart from head, tail,
  gaps and host.
- Component times on the first clock.
- Why J is 7.23 ms slower in the model than in the replay. The trace has no
  clock samples.
- 8.22 ms between the ledger with all credits (266.76) and the direct bench
  (274.98). The direct figure is the larger one, so the credits are not too
  small. Applying the f04t gain on top (5.86 ms, first clock, other build) is
  refused as a mix of clocks and would widen the gap to 14.08 ms.
- Whether the Q hint saves anything in the model, and whether the marks cost
  exactly 3.02 us each (the spread is about 0.5 ms per batch).

### 73. One overlay with every exact, faster hook (ur0k, B70 Q4)

Question: run every exact, faster prompt variant in one build, prove it exact and time it over
several windows of one model load. Section 72 already shows the prompt target is not met; this
section builds and qualifies anyway and claims no more than it measures.

**In the overlay.** 128-row attention tiles (`GLIMMER_FA_TILE=128`), mask staged once
(`GLIMMER_MASK_ONCE=1`), the fused norm (`GLIMMER_NORM=1`) and, new, the 6-panel weight hint for
the q shape (`GLIMMER_QHINT=1`: Q and the attention gate, k 6656, n 4096; 0.928 of the control in
the replay, bits equal). `GLIMMER_BEST=1` turns on all four; a single switch that is set wins, so
`GLIMMER_BEST=1 GLIMMER_QHINT=0` is BEST without the Q hint. Not in: FFN hints and checkpoints
(slower, §72), 32 and 64-row tiles and K bounding (bits change or no gain). One parser
(`switches.hpp`) serves the backend patch, the caller and the library.

**Counters.** The library prints the switches and one counter per hook at exit (`9IO2 norm`,
`QHINT q`, `FATILE ops`, `MASKONCE staged reused`). The hint replaces a launch, so the logical
counts stay 102 up/gate, 51 down, 103 Q/gate and 51 O per batch. `check-capture.py` now refuses a
hook that is on with a zero or short counter and a hook that is off with a nonzero one: an earlier
capture passed with a hook that never ran. The mask counter is checked for its ratio (25 reuses per staged
mask) and a minimum of two staged per batch, not for an exact count. `--self-test` covers 20 refusals.

**Qualification driver.** `qualify.cpp`: one model load, one context as llama-bench builds pp512
for `-p 512 -n 128 -b 512 -ub 512 -t 4 -fa on`; at least 8 windows of PP512 and TG128 from an
empty memory, timed apart, with a logits hash per window. Thresholds unrounded: PP 512 / 173.153296875
ms = 2956.92 t/s, TG 0.8 x 608 GB/s / 14,916,685,472 B = 32.6078 t/s (§12). A differing hash exits 3,
a speed miss exits 0 and is named.

**Build measured.** The overlay with glimmer/2jim merged in (c4db83e03c plus `graph.patch`), one
library for capture and timing, one SYCL library loaded per tool. The integration branch at 59c69471a7
differs from it only in this document. Every run: rc 0, no kernel faults; guard VALID on every timed run.

**Exactness.** The capture with `GLIMMER_BEST=1` passes the check: 40 exact rows, every hook counter as
expected. The library with the K cuts off is refused (`capture does not match section 13`), and so are
five edited counter logs, each naming its hook. B50 Mistral counts to 10 and stops, B50 GPT-OSS gives the
exact answer line, B70 Glimmer answers 42. The mask hook is not specific to Glimmer or to 512 rows: it
also ran in the short controls (124 reuses on Mistral, 350 on Glimmer). The other hooks stayed at 0 there.

**Bench, B70 Q4** (`-p 512 -n 128 -b 512 -ub 512 -t 4 -fa on -r 5`, one load per run, order base, no hint,
BEST, BEST, no hint, base; load 1.5 to 4.4, no build running). PP512 and TG128 are the llama-bench means;
settled is the mean of repeats 3 to 5.

| Arm | PP512, t/s | Settled, ms | TG128, t/s |
|---|---|---:|---|
| base | 1824.14, 1824.16 | 284.24 | 33.45, 33.08 |
| BEST without the Q hint | 1887.04, 1880.19 (+3.3%) | 276.23 | 33.38, 33.10 |
| BEST | 1892.40, 1894.16 (+3.8%) | 275.42 | 33.24, 33.19 |

The Q hint adds 0.5% (0.8 ms settled, against 1.35 ms from the replay). TG does not change beyond the
difference between two runs of one arm.

**Qualification.** `qualify --windows 10` with `GLIMMER_BEST=1`, one model load:

| | PP512 | TG128 |
|---|---|---|
| Threshold (80% of the hardware peak) | 2956.92 t/s, 173.153 ms | 32.6078 t/s |
| Minimum of the settled windows 3 to 10 | 1914.13 t/s, 267.484 ms | 32.9278 t/s |
| Minimum of all ten windows | 1259.92 t/s (window 1) | 32.7354 t/s |
| Share of the hardware peak, settled minimum | 51.8% | 80.8% |

Logits hashes are equal in all ten windows. **TG meets the 80% target in every window. PP does not: it is
94.331 ms over.** Window 1 carries first-use work (406 ms) and is reported, not dropped. The hooks remain
a diagnostic overlay; no production dispatch uses them.

**Shape change (2jim), merged before this build.** Production code. When the graph changes between prompt
and decode, the compute buffer now reuses its per-tensor extras. Reset plus set-up falls from 17.6 to 4.5
ms (prompt after decode) and from 17.5 to 4.8 ms (decode after prompt), medians of 7, logits hash
unchanged. A plain PP512 bench does not alternate, so it does not show this. Logs: `llama.cpp-2jim-logs`.

**Review of the combined change** (f034261e1e, one tester, one reviewer). No wrong result reproduced. Two
things changed afterwards:
- By reading, a recycled extra could keep a copy that the earlier graph had published on another device, and a
  consumer there would read it. Since 827c9f14c7 an extra is reused only while it names no storage outside its
  own buffer. No run reached this case: placement keeps a model that fits on one card, so reuse in a model split
  over two cards is untested.
- `check-capture.py` accepted a short tile or mask counter. The tile count is exact now and the mask count must
  keep its ratio; the recorded capture passes.

With the fix, the Glimmer logits hash is unchanged with 1913 extras reused per switch, and Mistral with both cards
visible gives the same logits as a fresh context in 24 of 24 sequences, strict lease checks on. The bench and
qualification figures above were taken before the fix and not repeated.

The same check on GPT-OSS (B50) gives equal output with and without extra reuse, but 14 of 24 sequences differ from
a fresh context in both: replayed command graphs give other bits than direct runs. A build of 2026-12-17 does the
same, so it is not from this plan (llama.cpp-wz1v).

**Q8 converter (hz8c), merged before this build.** Four-lane-wide Q8 SoA to FP16 converter in
production dispatch. Device test 74 checks, 0 failed, on B70 and B50; isolated B70 2306.1 to 758.1
us per gate/up matrix. In the model, B70 Q8 (`-p 512 -n 16 -b 512 -ub 512 -fa on -r 3`, order base
new new base, complete arm folders, all rc 0, no kernel faults): PP512 76.78 to 80.31 t/s (+4.6%, no
overlap, 6669 to 6376 ms per 512 tokens); TG not slower (base 8.17 and 7.76, new 8.44 and 8.28; no
gain claimed, the base runs differ by 5%); long-prompt greedy text identical with both converters.
Details: comments on llama.cpp-hz8c, logs in `llama.cpp-hz8c-logs/q8-ab2-*.log`.

### 74. Moving the exact prompt path into production (rmfe)

**Correction to §73.** Every arm of §73 ran the diagnostic overlay, base included: its base already used
the overlay's joint gate/up SwiGLU, down, K/V and Q/gate/O kernels (§45 to §57). The +3.8% is the gain of the four
hooks over that base. It is not a gain over a normal build, and 1914 t/s is not the speed of a normal build. The
last measurement of a normal build before this section is §34 (1197.70 PP512, 427.48 ms).

**Rulings for the move.**
1. *Kernels.* The projection kernels move into their own translation unit in `ggml/src/ggml-sycl/`, compiled with
   `-fp-model=precise`, and are reached from the ordinary graph walk. No separate library, no `GLIMMER_*` variable,
   no include from `tools/`. The files under `tools/sycl-kernel-bench/kernels/glimmer-pp/` stay the measurement
   harness.
   *Amended 2026-12-23:* the unit is a separate shared library, `ggml-sycl-prompt`. In an AOT build
   `grf_size<256>` does not reach an ESIMD kernel, so these kernels need the device link option
   `-ze-opt-enable-auto-large-GRF-mode`. On the main link that option also changed 718 of the 2741 other G31 kernels,
   69 of them with more scratch (one from 8704 to 131072 bytes per thread). A link of its own keeps it to the prompt
   kernels.
2. *Gate.* Dispatch checks the G31 architecture (`ggml_sycl_q4_g31`), deterministic oneDNN, the shapes, the layout and
   the buffers. It does not check the driver version or the device name. The cut map only reproduces the order in which
   oneDNN adds partial sums; with another order the product is still correct and only its rounding differs. A device
   test compares the bits with oneDNN and names the driver when they part.
3. *Off switch.* New bits in the existing `GGML_SYCL_FUSION_MASK`: 9 for the prompt projections, 10 for the fused norm.
   No new environment variable.
4. *Memory.* No new allocation: the planned src0 and src1 dequantization slots and dead graph buffers, as in §54 to
   §57. Owners are held until the last event. Anything that does not fit declines before the first submission.
5. *Other models.* The 128-row attention tiles and the mask staged once are not specific to Glimmer. They stay on for
   another model only where a run on that card shows the same tokens and no loss of speed.
   *Amended 2026-12-23:* the tiles are taken only at head dimension 128, the one whose output was measured equal; see
   the review round at the end of this section.
6. *Exactness.* The §13 capture must give the same 40 rows, and the run must show that each path was used.
   *Amended 2026-12-23 (llama.cpp-dw8e):* the 8-bit FFN of section 79 is on by default, so the section 13 capture is
   byte-exact only with `GGML_SYCL_PP_FFN_INT8=0`. Byte-exact captures and bit comparisons against the ordinary path are
   taken with the switch at 0; `scripts/check-q4-prompt-paths.py --exact-ffn` checks such a run.

**Packages.** A: attention tiles and mask staged once (`fattn*`). B: projection kernels with the 6-panel Q hint. C:
fused norm, after B.

**Measured: normal build against overlay** (B70 Q4, `-p 512 -n 128 -b 512 -ub 512 -t 4 -fa on -r 5`, one load per
run, order normal, base, BEST, BEST, base, normal; load 10 to 16, no build running; every guard VALID, rc 0, no kernel
faults). Normal is ee8cc14410 without `graph.patch`; the overlay is the build of §73 with the review fix. Means of
llama-bench; settled is the mean of repeats 3 to 5.

| Arm | PP512, t/s | Settled, ms | TG128, t/s |
|---|---|---|---|
| normal build | 1209.75, 1215.29 | 422.61, 420.63 | 31.93, 33.31 |
| overlay base (projection kernels) | 1826.11, 1822.82 (+50%) | 284.08, 285.31 | 32.76, 33.00 |
| overlay BEST (kernels and four hooks) | 1893.17, 1887.73 (+56%) | 275.11, 276.04 | 33.01, 33.12 |

The move is worth about 146 ms per 512-token prompt, and 137 ms of that is the projection kernels. TG does not
differ: the 31.93 contains one slow first repeat (28.39), its other four are 32.8.

**Package A is in production code (xmvi).** Old is the normal build, new adds 128-row causal tiles and the mask staged
once. `-p 512 -n 64 -b 512 -ub 512 -t 4 -fa on -r 5`, order old new new old, load 8 to 15, no build running, all guards
VALID, no kernel faults. PP512 in t/s:

| Model, card | Old | New | Change |
|---|---|---|---:|
| Glimmer Q4, B70 | 1212.25, 1210.80 | 1230.52, 1231.31 | +1.6% (8.1 ms settled) |
| Mistral 7B Q4_0, B70 | 3394.24, 3409.06 | 3433.00, 3461.02 | +1.3% |
| Mistral 7B Q4_0, B50 | 1372.69, 1371.96 | 1400.30, 1399.77 | +2.0% |

TG does not change beyond the difference between two runs of one build. Output: `llama-perplexity --save-all-logits` on
16 chunks of 512 tokens gives byte-identical files (16-bit log-probabilities) for the same three cases, with every
attention op tiled (832, 512 and 512) and none declined. Ruling 5 of this section is met for Mistral on both cards.

**Package B is in production code (3m0d).** Old is package A's build, new adds the projection kernels in their own
library. B70, `-p 512 -n 64 -b 512 -ub 512 -t 4 -fa on -r 5`, order old new new old, no build running, host CPU 3 to
4% busy, all 12 guards VALID, no kernel faults:

| Model | PP512 old, t/s | PP512 new, t/s | Change | TG64 old / new, t/s |
|---|---|---|---:|---|
| Glimmer Q4 | 1233.01, 1231.14 | 1850.34, 1856.47 | +50.4% (settled 414.3 to 280.8 ms) | 33.4 / 33.4 |
| Mistral 7B Q4_0 | 3470.81, 3474.92 | 3472.91, 3470.73 | 0.0% | 111.2 / 111.2 |
| GPT-OSS 20B MXFP4 | 1912.26, 1908.12 | 1909.00, 1909.55 | 0.0% | 70.4 / 70.5 |

Output: saved logits of 8 windows of 1300 tokens (full batches, a 276-row tail, growing KV) are byte-identical for
Glimmer (2,098,149,588 bytes) and Mistral. The Mistral pair was taken one commit before the last fix, which only touches
the Glimmer planners. The device test gives 0 differing elements in all five shapes, and its uncut control differs.

*A path that never ran.* In the first version the O projection was declined in every layer, with all tests green and
equal output. Its input carries the ready event of a kernel that is submitted but not finished on the same in-order
queue, and the binding check wanted it finished. `scripts/check-q4-prompt-paths.py` now reads a run log and fails
unless all five paths ran and none was declined: ffn 816, q 832, kv 1664, gate 816, out 816, declined 0.

**Package C is in production code (2anq).** Old is package B's build, new adds the fused post norm, residual, pre norm
and half cast. Same command, order and card as package B, no build running, load 1.5 to 2.1, all 12 guards VALID, no
kernel faults:

| Model | PP512 old, t/s | PP512 new, t/s | Change | TG64 old / new, t/s |
|---|---|---|---:|---|
| Glimmer Q4 | 1852.88, 1853.39 | 1891.36, 1896.98 | +2.2% (settled 280.9 to 274.9 ms) | 33.4 / 33.4 |
| Mistral 7B Q4_0 | 3474.11, 3474.50 | 3471.97, 3473.68 | 0.0% | 111.3 / 111.2 |
| GPT-OSS 20B MXFP4 | 1912.07, 1910.39 | 1906.81, 1912.47 | -0.1% (within the runs) | 70.5 / 70.7 |

Output: the saved Glimmer logits (8 windows of 1300 tokens) are byte-identical to those of package A's build. The
device test gives 0 differing bits in every case and both controls with swapped epsilons differ. The norm ran 1616
times in 16 batches, 101 per batch. Four declines per batch are the shape of the graph: the norm of the embeddings, the
first layer's attention norm, and two for the last layer, whose attention input the gather of the output rows also
reads. `scripts/check-q4-prompt-paths.py` accepts these up to that rate and nothing else.

With C the normal build runs at the speed of the overlay's best arm (1887.73 to 1893.17 t/s, another day): the exact
prompt path of sections 45 to 73 is fully in production code. From the normal build before package A it is 1232 to
1894 t/s against a target of 2957 (173.15 ms).

**Gates on the merged tip (A, B and C, 55e35c11b9).** Ruling 6 is met: the section 13 capture gives the same 40 rows
(SHA256 `ccac730b7dc7...`), and its log shows every path: ffn 153, q 156, kv 312, gate 153, out 153, norm 303, only the
expected declines. Mistral stops at 10 and GPT-OSS returns the exact count line on the B70 and on the B50. The B70
Glimmer chat answers 42 to its final recipient. No kernel faults. A first set of B70 runs was thrown away: it had
started before the build was linked and used the library of 20 December. The path check found it, not the output, which
was equal.

**Review round (45gg).** Package A as merged changed one model it was never measured on. Gemma 4 E4B (head dimension
256, 8 query heads over 2 K/V heads) gave other logits with the tiles: 1015 of 2040 scored rows differ, all in the last
tile of a batch (query rows 384 to 511), mean KL 1.8e-6, the same top token in every row. At head dimension 128 the
logits are byte-identical for Glimmer, Mistral 7B and Qwen1.5-MoE. The cause is not established, so the tiles now
require head dimension 128, and Gemma's logits are again byte-identical to those of the build before package A.

Two switches did not do what their description said, and both are fixed. With fusion bit 1 off the fused norm still
reproduced the bit 1 kernels; it now needs bits 1 and 4 on as well as bit 9. `GGML_SYCL_ONEDNN_PP_MIN_BATCH=1024` sent
the ordinary path away from oneDNN but not the prompt projections; every projection group now asks the same admission as
the ordinary path. Checked on the B70 by capture: bit 1 off equals bits 1 and 10 off, and `GGML_SYCL_ONEDNN_PP=0`,
`GGML_SYCL_ONEDNN_PP_MMQ_TYPES=0` and the batch floor of 1024 each equal the runs with bits 9 and 10 off. The default
capture did not change.

### 75. A new FFN product: Q4_K with 8-bit activations (47dv, design)

**Why the FP16 product cannot get there.** The three FFN products cost 51 x 832 core-panels (§39). At 8192 cycles per
panel (FP16, 2048 operations per core and cycle) that is 155.8 ms at the 2231 MHz of the §72 replay and 124.1 ms at
2800 MHz, with perfect division and nothing else in the prompt. The card does not hold 2800 MHz with real operands: it
reaches its power limit (§41), and even a loop without operand movement fell to about 2440 MHz (§70). §40 to §67 changed
order, sharing, hints and checkpoints of the same FP16 product; the best exact arm is still 179.02 ms.

**The change.** Quantize the activation to 8 bits and use the integer systolic step. It does twice the operations per
cycle (4096), so the same count costs 77.9 ms at 2231 MHz and 62.1 ms at 2800 MHz. These are floors, not predictions.
One integer step covers K 32, which is exactly one Q4_K scale group; the FP16 step covers K 16.
For one 256 block, with 4-bit q, 6-bit scale s and min m, and activation a = d_a x int8:

    sum = d_a * ( d * Σ_g s_g * (Σ_{k in g} q_k a_k)  -  dmin * Σ_g m_g * (Σ_{k in g} a_k) )

- The inner Σ is one systolic step per group with a 32-bit result, at most 60960 in size for a in -127..127. The sum
  over the 8 groups times s stays below 2^25, so it is exact in int32. One conversion to float per 256 block is enough.
- The min part is a separate product with inner size K / 32 over the group sums of a.
- With one d_a per 256 columns this is the arithmetic of `ggml_vec_dot_q4_K_q8_K`, the CPU reference.
- The scale step costs one integer multiply-add per output and group. Whether that fits beside the systolic pipe is the
  main speed risk: at one SIMD16 instruction per cycle it needs the same 8 cycles as the systolic step it follows.

**This changes the bits.** The plan so far asked for unchanged logits. That rule was right while the arithmetic stayed
the same, and it cannot hold for this change. It is not a new class of arithmetic here: decode already quantizes its
activations to 8 bits for every generated token (Q8_1, one scale per 32), and the GPT-OSS prompt path already runs
int8 x int8 systolic products. The rule for this path is therefore a measured quality limit against the FP16 path.

**Order of work, cheapest answer first.**
1. *Quality, no new kernel (tic4).* In a diagnostic build, round the activation to 8 bits and back before the FP16 cast
   of the ordinary path. Arms: one scale per 256 columns, one scale per 32. Measure KL divergence and top-1 agreement
   against the unrounded path on long text at 512-row batches, separately for up/gate, down, and the attention products.
   The floor is the same comparison with the deterministic attribute off. Down reads the SwiGLU output, whose outliers
   are the largest risk.
2. *Speed, no model (2sde).* An isolated kernel for the 512 x 64 x K tile on real operands: J and D trains as in §59,
   against the exact control in the same process. A screen of 110 ms for the 51 FFNs is needed to be worth integrating.
3. Only if both hold: a production package behind an opt-in switch, then the decision on the default.

**Step 1 measured: answer quality (tic4, B70 Q4).** `llama-perplexity --kl-divergence`, 64 chunks of 512 tokens (16384
scored positions) of documentation prose from this repository, 512-row batches, flash attention, reference = the
ordinary path. The rounding counters of every arm equal the number of products (6656 up/gate, 3328 down, 16640
attention). Branch glimmer/tic4-quality, parser `scripts/glimmer-act-fq/parse-arms.py`.

| Arm | Mean KL | Same top token |
|---|---:|---:|
| reference repeated | 0.000000 | 100.000% |
| deterministic attribute off, no rounding | 0.000021 | 99.877% |
| scale per 256: up and gate | 0.000466 | 98.891% |
| scale per 256: down | 0.000740 | 98.719% |
| scale per 256: whole FFN | 0.001112 | 98.229% |
| scale per 256: FFN and attention | 0.002431 | 97.531% |
| scale per 32: up and gate | 0.000171 | 99.363% |
| scale per 32: down | 0.000220 | 99.412% |
| scale per 32: whole FFN | 0.000314 | 99.173% |
| scale per 32: FFN and attention | 0.000570 | 98.848% |
| control, 6 bits per 256: whole FFN | 0.013717 | 93.805% |

- The perplexity ratios are no use at this size: the reference repeated already gives 1.00089, because the stored
  reference is rounded to 16 bits. Against that, the whole FFN is +0.07% (per 256) and -0.02% (per 32), within the error.
- The control is 12 times worse than the 8-bit arm, so the test sees damage.
- One scale per 256 is the rule of the CPU backend, one per 32 is the rule decode uses on this card. Per 32 is 3.5 times
  closer to the reference but needs one float scale per group and row in the kernel.
- One text, one model, start position 0. A production switch needs a second text with long context as well.

**Weights rounded too (9h7m).** The same test with each Q4_K block of 256 weights rounded to int8 with one scale,
taken from the ends of the 8 group ranges (the product of §77). Text 1 is the one above, 64 windows of 512 tokens.
Text 2 is 6 windows of 8192 tokens, `ggml.c` and then documentation; the model finds it easy (perplexity 1.59).

| Rounded | Text 1: mean KL, same top token | Text 2: mean KL, same top token |
|---|---|---|
| FFN weights | 0.00024, 99.28% | |
| FFN activations | 0.00111, 98.23% | |
| FFN weights and activations | 0.00130, 98.11% | 0.00058, 99.54% |
| FFN and attention, weights and activations | 0.00260, 97.39% | 0.00113, 99.32% |
| 6-bit control | 0.00289 (weights), 97.27% | 0.00516 (activations), 98.51% |

The true block maximum is no better than the cheap bound (0.00025). Attention doubles the error, so it stays exact. The
error does not grow with the length of the context. This product changes answers, so it needs the user's yes before it
becomes a default.

### 76. Int8 FFN kernel trial (2sde, design and screen)

The isolated kernel pair, its instruction budget, the predicted time at 2231 and 2800 MHz (87 and 69 ms with full
overlap, 126 and 100 ms with a half-rate integer multiply-add, 169 and 135 ms without co-issue) and the reason the
one-scale-per-32 arm is left out (about 31 ALU per int8 dpas, about 160 ms at 2231 MHz even with perfect overlap) are in
`tools/sycl-kernel-bench/kernels/glimmer-pp/README.md`, section "Int8 trial". The measured result goes below when the
lead has run the arms.

**Measured (B70, one process, three interleaved rounds, guard VALID, no kernel faults; log int8-r1.log).** The
kernel is right and it is not faster.
- *Correct.* Quantizer, joint and down stay inside the per-element budget on layers 0, 25 and 50 (110,568 samples, none
  over). The wrong-scale control is caught in every detectable sample. Over all 51 FFNs the down output differs from the
  FP16 product by 1.15e-2 relative L2.
- *Time for the 51 FFNs, ms:*

| Arm | Round 1 | Round 2 | Round 3 | Mean clock, MHz |
|---|---:|---:|---:|---|
| FP16 control | 179.54 | 179.94 | 179.37 | 2225 to 2233 |
| int8, one scale step per group | 175.69 | 192.37 | 175.26 | 2080 to 2342 |
| the same without the loop's memory loads (upper bound) | 127.22 | 135.70 | 127.31 | 2118 to 2282 |

- *Why.* The arm without loads already misses the 110 ms screen, so operand supply is not the first limit. The hot loop
  has 68 systolic steps and 1009 ordinary instructions (742 without loads). The systolic work halved and the scale step
  took its place. The scenario "half-rate multiply-add" (126 ms) is the one the control arm matches.

### 77. Fold the group scales into the weights (47dv, next variant)

Expand each Q4_K block of 256 weights to int8 with **one** scale per block and output column, instead of applying 8
group scales and 8 minima to partial sums. Then

    sum over K 256 = d_a * d_w * Σ_k (w8_k * a8_k)

is a chain of 8 systolic steps in int32 with nothing between them (at most 256 x 127 x 127, below 2^23), one conversion
and one multiply-add per block, and no minimum part. The instructions that filled the loop of §76 are gone. The expanded
weights are half the size of today's FP16 ones, so the shared-memory traffic halves too. The expansion itself must also
find each block's largest weight: from the 8 scales and minima alone (the ends of each group's range), a bound that does
not need the 256 weights.

*Cost in accuracy, on the real weights* (512 rows each of gate, up and down in layers 0, 25 and 50): the extra rounding
is 0.71 to 0.77% of the weights' rms. Q4_K's own rounding, taken from its step size, is 11.1 to 12.0%. These use the
true largest weight of each block; the bound from the group ends is a little coarser.

*Order of work.* The same two questions as in §75: the answers with rounded weights added to the rounded activations
(fake quantization, no kernel), and the isolated train against the exact control, screen 110 ms.

### 78. Int8 chain kernels for section 77 (kmr2, rounds 1 to 4 measured)

The kernels of section 77 are in `tools/sycl-kernel-bench/kernels/glimmer-pp/int8-ffn.cpp`: eight chained int8 dpas per
K256 block, one conversion and one scaled add, no minimum term, the Q4_K block expanded to int8 with one scale from the
ends of each group's range, shared through double-buffered SLM.

Round 1 measured 161 to 173 ms (joint control 179.9 ms, the no-loop-loads arm 96.5 to 98.3 ms; floor 77.9 ms at
2231 MHz). Its prediction of 109 to 117 ms was wrong: it used 2.4 to 2.6 clocks per hidden instruction from the
section 76 calibration, but the measured slope between the 217-instruction arm and the 585-instruction kernel is
0.19 ms per hot-loop instruction (about 2.8 clocks), and the instructions do not hide under the dpas.

Round 2 (d4h3) expands in 16-bit fixed point, no float: per group `a = rne(ds * s)`, `b = rne(128 - dm * s)` with
`s = 32512 / amax`, and `n = int16(q * a + b) >> 8` (word instructions, three per 32 lanes). The threads with `hi = 0`
decode the header, the threads with `hi = 1` take the block extreme and make the pair (the spare stage), every thread
expands one nibble half of a payload quad, and the stage code runs between the last dpas issue and the first
chain-result read. Host checks: worst `|n * d_w - w|` 0.5311 steps (rule 0.55) on 309,072 blocks and 0.5273 on the
real blocks of layers 0, 25 and 50; the dot against ggml's Q4_K x Q8_K 0.546 of its tolerance; the emulation 0.090 of
its bound; the wrong-scale control caught in 391 of 400 trials.

Round 2 measured 158.6 to 171.7 ms (2202 to 2238 cycles per hot loop in the lead's unit, floor 1024); the prediction
above, 130 to 140 ms from a slope of 0.19 ms per hot-loop ALU instruction, was wrong a second time. The slope was a
line through two points and the round 2 kernel moved off it: two different expansion codes (585 and 621 static ALU)
cost the same cycles. The measured points, in cycles per hot loop (ms for the 51 FFNs): exact joint 2352 to 2362
(178.9 to 180.1), int8 round 1 2193 to 2229, int8 round 2 2202 to 2238, `int8-feed` 1609 to 1620 (114.0 to 129.8),
`int8-reg` 1155 (93.8 to 99.9). The expansion ALU is not what limits the loop. Two gaps: about 455 cycles between
feed and reg (shared-memory reads and barriers) and about 610 between full and feed (the producer side: stage code,
weight and header loads). The slope model is retired.

Round 3 (ftxq) measured, in cycles per 64 dpas (floor 1024; the lead's `chain-r3.log`): `reg` 1155, `feed-nobar` 1245,
`feed-32r-nobar` 1346, `feed-32r` 1562, `feed` 1614, `32r-early` 1737, `32r` 1877, `noload` 1913, `feed-256` 1977,
`nostage` 1982, `early` 2088, `noexp` 2169, `int8` 2220. In milliseconds for the 51 FFNs (quantisers about 3.5 ms
included, about 2375 MHz): exact 179, `int8` 159 to 172, `32r` 135, `32r-early` 127.7 to 128.1. The reading: the
256-GRF file halves the thread count (+363 cycles at 16 rows); a barrier pair per block costs 370 at 16 rows and 216 at
32 rows; early weight loads save about 140; the expansion arithmetic costs about 50. The round 3 predictions (written
before the measurement) were mostly too low for the full kernels (`32r-early` 1450 to 1700 against 1737) and are not
repeated here; the 110 ms screen (about 1450 cycles) is not reached.

Round 4 (4krj) keeps the 32-row shape and cuts the barriers: `32r-x2` and `32r-x4` use one split barrier pair per 2 or
4 K256 blocks, with an SLM ring of two banks of that many blocks (54272 and 108544 B per work-group, against 27136),
the stage work of the next bank spread over the blocks of the current one and the loads at least one phase ahead;
`16r-x2` is the same ring in the 16-row shape. All three are exact arms, checked by the replay against the host
reference and the control. The unused arms (`feed`, `feed-nobar`, `feed-256`, `noload`, `noexp`, `nostage`, `early`,
`32r`, `int8`) were removed. Device text (no GPU): the library builds for bmg-g31, no scratch message in any variant;
`32r-x2` 128 dpas and 805 to 875 static ALU in the loop with one barrier signal per two blocks, `32r-x4` 256 dpas and
1624 to 1680 ALU, one signal per four, `16r-x2` 64 dpas and 628 to 657 ALU; the compiler gave `16r-x2` 256 GRF (a
128-register variant was not obtained). Predictions, written before the lead measures, in cycles per 64 dpas
(milliseconds for the 51 FFNs at 2375 and at 2250 MHz, quantisers 3.5 ms): `32r-x2` 1630 (1560 to 1720; 120.2 and 126.7
ms); `32r-x4` 1750 (1550 to 1950; 128.8 and 135.8 ms; with 128 KiB of SLM per core one group per core halves the
occupancy and may cancel the saved barriers); `16r-x2` 2050 (1900 to 2200; 150.3 and 158.5 ms). The `32r-early`
reference at 1737 is 127.9 and 134.8 ms by the same conversion. No arm is predicted to reach the target of about 1500;
the best point is `32r-x2`. The device run is the lead's: `replay --int8` with `GLIMMER_I8_ARMS=int8-32r-x2,int8-32r-x4,int8-16r-x2,int8-reg,int8-feed-32r,int8-feed-32r-nobar`;
the README of the experiment directory has the full line.

**Round 4 measured (B70, three interleaved rounds, guard VALID, no kernel faults; log chain-r4.log).** The three new
arms are right (54 PASS, 0 FAIL; the wrong-scale control caught in every detectable sample on layers 0, 25 and 50) and
none is faster than `32r-early`. Cycles per 64 dpas and milliseconds for the 51 FFNs, by round:

| Arm | Cycles | ms | Clock, MHz | Predicted cycles |
|---|---|---|---|---|
| exact FP16 control | 2349, 2352, 2355 | 180.4, 179.7, 179.2 | 2211 to 2230 | |
| `32r-early` | 1769, 1743, 1771 | 130.2, 145.6, 129.5 | 2371, 2083, 2388 | reference |
| `32r-x2` | 1778, 1796, 1776 | 148.8, 133.7, 148.7 | 2078, 2344, 2078 | 1630 |
| `16r-x2` | 2281, 2277, 2276 | 163.2, 163.3, 163.5 | 2416 to 2425 | 2050 |
| `32r-x4` | 2682, 2682, 2677 | 183.7, 183.7, 184.2 | 2515 to 2526 | 1750 |
| `feed-32r` | 1611, 1612, 1611 | 120.3, 122.7, 119.8 | 2319 to 2377 | |
| `feed-32r-nobar` | 1342, 1356, 1344 | 111.4, 106.6, 111.2 | 2136 to 2259 | |
| `reg` | 1181, 1157, 1169 | 97.2, 97.1, 96.2 | 2127 to 2172 | |

Compare the cycles, not the milliseconds: the card's clock moved between 2078 and 2388 MHz from one round to the next,
for `32r-early` and `32r-x2` alike. Half as many barrier pairs saved nothing, so the number of barriers is not what
separates the full kernel from `feed-32r-nobar`. A likely reading, not tested: the time at a barrier is waiting for the
producer, and a larger bank moves that wait without shortening it. `32r-x4` also loses the second work-group per core.
The 110 ms screen is not reached. `32r-early` stays the best exact arm: 128 to 130 ms at about 2380 MHz against 179 to
180 for the exact FFN, about 50 ms of the prompt.

### 79. Arm 32r-early in the library (s9j7, on by default since 2026-12-23)

The arm of section 78 now lives in `ggml-sycl-prompt` (`q4-int8-prompt.{hpp,cpp}`, planner `q4-int8-plan.hpp`) and is
chosen for the FFN group of the 512-row Q4_K prompt path when `GGML_SYCL_PP_FFN_INT8=1`. The default is off because it
changes tokens; the switch is read once and the first use prints one WARN. Attention stays exact (section 75).

- Order inside the group: quantise the F16 half, joint gate and up with SwiGLU, quantise the SwiGLU output, down. All
  four go to the group's in-order queue, so the later kernels wait for the earlier ones without a host wait.
- Quantising from the F16 half, not from the norm step: the half is what the exact path already reads, so no norm
  kernel changes. It adds one F16 rounding in front of the int8 rounding; section 75 rounded the F32 value straight to
  int8 with one scale per 256 columns. The F16 step is far finer than an int8 step (11 bits against 7), so it is
  expected to be small next to the 8-bit error. The quality runs below went through it and match the simulation of
  section 75 (KL 0.00125 against 0.00130 on text 1). A norm that emitted int8 and scales itself would drop the round
  trip, and needs a change to the norm kernel.
- Memory: no new allocation. The int8 data and the scales sit in the group's dead gate/up output slots. Every refusal
  (shape, layout, buffer, alias, size) comes before the first submission, and the exact group runs instead.
- Measured on the B70 with Glimmer 30B (`-p 512 -n 64 -ub 512 -r 5`, order off, on, on, off; logs `llama.cpp-s9j7-logs/d-t-*`):
  PP512 1901.7, 2401.3, 2399.9 and 1894.1 t/s, so 270 ms became 213 ms per 512-row batch (+26.5 %). TG64 33.38, 33.37,
  33.36 and 33.34 t/s, unchanged. Quality against the ordinary path (`llama-perplexity --kl-divergence`): text 1 KL
  0.00125 with the same top token in 98.22 %; text 2 KL 0.00054 and 99.54 %. The device test passed and its controls were
  caught.
- It was off by default at first: it changes the numbers, and turning it on was the user's decision.

**Decision 2026-12-23 (llama.cpp-dw8e): on by default.** `GGML_SYCL_PP_FFN_INT8` unset, empty or `1` is on; `0` is the
exact FP16 path; any other value is the default (on) with one WARN that names the value and says that `0` turns it off.
Reason: the CPU backend rounds activations the same way (one scale per 256 values), and decode on this card also
multiplies 8-bit activations, so prompt processing now matches how the rest of the engine already treats activations.
Limit: the CPU keeps the stored Q4_K weights as they are, while this kernel also re-rounds the weights to 16-bit fixed
point per 256 block, which adds a KL of about 0.0002 (0.00130 against 0.00111 in section 75). The first use prints one INFO
line that says how to get the exact path. Byte-exact captures are taken with the switch at 0 (section 74, ruling 6).

**Gates on the merged tip (ed3c1c033e, switch unset).** The section 13 capture is unchanged and its log shows every
path. Mistral stops at 10 and GPT-OSS returns the exact count line on the B70 and on the B50; the B70 Glimmer chat
answers 42. No kernel faults. With `GGML_SYCL_PP_FFN_INT8=1` the capture is byte-identical before and after the review
fixes.

**What is left to 173.15 ms with the switch on.** The bench gives about 213 ms, 40 ms over. A rough split, from the
replays of sections 72 and 78 and not from a trace of this path: FFN about 128 ms, the Q, K, V, gate and O products
about 43 ms, everything else (attention, norms, host) about 42 ms by difference. Two estimates, not measurements: the
attention products in the 8-bit form at the FFN's ratio (128 to 179) save about 12 ms, and an FFN kernel at the
register-only rate of section 78 (96 to 97 ms, no weight expansion or shared-memory feed at all) saves about 31 ms.
Together they would just reach the target, with the second at a rate no real kernel here has come near.
