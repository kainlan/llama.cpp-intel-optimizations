# Qwen4 Q8_0 on B70: keep useful work on device

2026-12-19 | Delivery: `llama.cpp-9n44` | Planning: `llama.cpp-1t7d` | Source anchors: `e8bc4b5a6c`

## Goal and recommendation

Reduce time to first logits and through 128 predictions at **unchanged 1,048,576-token capacity**. Keep weights, intermediates and consumers together. Count a transfer as avoided only when the bytes actually disappear. For necessary transfers, reduce the time that the next dependent operation waits. Maximize useful residency, not the percentage of occupied VRAM.

**Start with A0 (`llama.cpp-h0zx`) and the six existing investigations.** Establish the same-input, same-build control before scoring changes. In parallel investigate the two highest-value uncertainties: can attention move without numerical drift, and can the resident expert executor consume device routes without reading them back? Neither blocks improvements to host-backed layers. No change to defaults, supported context, cache guarantees or public ABI is authorized by this plan.

| Approach | Advantage | Decision |
| --- | --- | --- |
| Keep current placement, remove redundant transfers, overlap the rest | Lowest risk; immediately testable against the grouped path | First implementation track. Preserve CPU attention beside host KV until a better placement is proven. |
| Plan a bounded device copy of the active KV with guaranteed return to the host | Could remove entire CPU islands at shallow fill; costs VRAM, extra backing and transitions | Conditional track. Require independent proof of exact attention, net value and safe handback before changing static placement. |
| Reserve whole layers' full-context KV on device at load | Simpler ownership, no runtime migration | Cost control only. At 2,560 MiB per layer it can displace many active experts. A smaller context is not an equivalent control. |

### What we know, and what we do not

- [Grouped B70 observation](../backend/data/qwen-tp42-qualification.md#reuse-host-q8-row-tiles-ra16): 4.893 s to first logits, 9.912 s through 128, excluding startup. The diagnostic is **not** a throughput baseline. The final plan held 6,604 expert triplets (~20.56 GiB), 68 ring slots and only 85.9 MiB of KV headroom. Ten attention layers used host KV. The 25 GiB is guaranteed capacity, **not** bytes transferred per step. Evidence: local `.codescout/measurements/tp42-ra16/logs/grouped.err:332-345`; archive hashes and the relevant excerpts in A2, not private captures.
- At 2,560 B/cell/layer the ten layers' raw 1,792-cell footprint is 43.75 MiB. This does **not** prove a fit: the planner must charge actual pitches, indexer, padding, next writes, graph reserve, fragmentation, scratch and recovery. At implicit context Q8_0 is unpriced, not known expensive. [Short-context control](../backend/data/qwen-tp42-b70.md) changed the expert pack, computation and results. Do not use it as a win.
- The [projection diagnostics](../backend/data/qwen-tp42-qualification.md) locate work, not additive savings. The 107.583 ms scratch gain shifted 105.763 ms to the next gate. A CPU job and a GPU join overlap. The existing hybrid already prefetches and the gate snapshot is normally reused by up/down. Do not add duplicate pipelines.
- The [Dec 18 decision](2026-12-18-sycl-qwen-critical-path.md#qualification-decision-2026-12-19) remains in force. This is a new plan, not a reopening of `tp42`. No multi-GPU spreading, online expert swapping, PLE tier change, precision relaxation or guessed bandwidth. Do not replace CPU-local attention with GPU scans of host KV.
- **Amended 2026-12-23 (owner ruling):** decode attention on the ten host-KV layers may differ from the CPU by no more than the CPU paths differ from each other, with identical tokens. This is the only exception to "no precision relaxation". Prompt attention stays on the CPU. Scope and conditions: [K1, section 6](../design/sycl-kv-commits-with-fill.md#gpu-result-b70-one-run-2026-12-23).

## Architecture and decision gates

**A — evidence.** Join scheduler splits, cache owners and real transfer records by context/generation, phase, micro-batch, layer, role and producer. Record logical and physical bytes separately for H2D, D2H and D2D. Distinguish requested, budgeted, reserved and actually resident bytes; include scratch, compute, KV, expert pack, pinned staging and ring. Count unique transfers, host blocks, exposed join intervals, queue capability, failed samples and unknowns. Use disjoint host wall and device event unions per clock; never sum overlapping spans or infer DMA from queue markers. Measure gate-to-next-gate, CPU suffix through scatter and final consumer, not just enqueue. Stop if probes changed the path being scored.

**K — placement.** Follow [the KV decision](../design/sycl-kv-commits-with-fill.md#device-loan-boundary-6uon-model-only) and [canonical memory contract](../design/sycl-canonical-memory-architecture.md). The planner owns every byte and chooses the executor. Keep the full eager host reservation and fail-at-open guarantee. `073y` owns cross-quant calibration, `idar` marginal displacement, `vqvg` the parent memory design. K2 can report bounds without waiting on unrelated quant types. No promotion from bounds alone.

1. K1 compares identical attention inputs off the live path, then seeks a distinct, approved shadow diagnostic at full logical capacity. A shadow may discard results; it cannot publish KV. Identify the first differing bits before optimizing. Price the whole CPU island removed minus remaining copies, transition amortization and measured displaced-expert cost. The prior B0 threshold is a **greater than 10%** net improvement outside noise, not a license to score unlike arms. No matched evidence means static KV.
2. K4 is a design review, not a production switch. Require a signed decision on addressability for **every** reader, including replay, and a funded byte-restoration path. No suffix lending on linear tensors, reliance on fault-time allocation, treating an estimated fill as liveness or new allocator. Reject when a limit, contiguous layout or incompatible API cannot be proved safe. Record the reviewed transaction and concrete interfaces before K5. K5–K7 are conditional on this review and K1/K2 evidence.
3. (Changed 2026-12-23 by `llama.cpp-5n7k`, [design](../design/sycl-kv-commits-with-fill.md) section 8.) Use one bounded device room for the whole decode KV of all host-KV layers, with one authority at a time. A mirror of K and V per layer keeps the graph cut around every layer. Preflight the full next write/read set, not a token counter. Preserve host capacity even when device contents are newer. Near the limit, prefer a single demotion before the next batch; grow only from pre-reserved room. Avoid ping-pong with the stay rule of section 8.6: after a stay shorter than 32 steps, the next move in waits for 32 one-token batches in a row. State reads, edits, clear, restore and destroy require coherent contents, including indexer and recurrent state. Preserve the old authoritative bytes until last readers and the replacement copy have completed. Publish handles, execution tier, tables, graph invalidation and generation together. No memory credit for a mirror.

**R/C — routing and copies.** The opt-in `GGML_SYCL_MOE_ROUTING_DEVICE` changes eligible producer placement (`S/ggml-sycl.cpp:107280`), not prompt admission (`:95968`). Prove actual execution, not just a flag. Fully resident, validated triplets may use a generation-keyed device row map if the host oneDNN contract can be satisfied without changing groups. Otherwise compare a compact dependency or keep the existing path. Mixed/staged layers still need checked demand and CPU inputs. Preserve token/rank scatter, cache touches, ownership and rejection order. CPU and GPU must never independently reroute the same token. Apply event-scoped copies only where the backend supports them; no broad removal of scheduler fences.

**H — hybrid and streaming.** For eligible Q8_0 prompts only, compare the existing whole-expert prefix covering 67% of rows with feasible boundaries in descending reuse order. Estimate finish time as serial preparation + max(device path including exposed staging, host path including required input) + unhidden return/scatter. Serialize costs that share a queue; fit to completed jobs, not nominal bandwidth. Use current routes only. Prefer the existing policy on ties, insufficient evidence or unsupported tails. Freeze one decision for admission and execution. Preserve the 68-slot control budget; use the existing two regions, not a third pool. Never hold a worker waiting for a queue that itself depends on that worker. Keep the PLE read/allocation overlap and its join on failure.

**G — GPU kernels.** Collect events first; optimize one limiting stage only after attribution. Coordinate with `qmen` on profiler coverage. A new kernel cannot earn credit by changing group shape, arithmetic, placement or scratch size. Keep the old path on unproven shapes.

**Across all tracks:** no new submission-thread waits. Use cache smart handles and event dependencies through the last reader, including error and cancellation paths. No speculative dispatch after partial submission. Decline before enqueue to the proven path; after enqueue latch failure, retain owners through cleanup and propagate the error once. A device or protocol failure is never a successful fallback. No shipping a diagnostic override.

## Dependency graph and file ownership

The tracker is authoritative. Short issue IDs in prose have the prefix `llama.cpp-`. Each row names its direct prerequisites; the delivery umbrella waits for V2. A closed prerequisite is **not** automatic approval: on a negative decision attach evidence, mark affected descendants “not admitted” without executing them, and continue independent tracks. V0/V1 audit every disposition; an unavailable required proof is blocked, not green. Existing work retains its own scope and original gates.

| Unit | Issue | Work | Depends on | Tier |
| --- | --- | --- | --- | --- |
| A0 | `llama.cpp-h0zx` | Freeze the ra16 contract and adversarial comparison gate | None | mechanical |
| A1 | `llama.cpp-xm7u` | Account for CPU islands, transfers and exposed waits by consumer | A0 | mechanical |
| A3 | `llama.cpp-cpd3` | Report host, device and unknown time without double counting | A1 | mechanical |
| A2 | `llama.cpp-31oy` | Capture the matched B70 baseline and rank net bottlenecks | A3 | mechanical |
| K1 | `llama.cpp-xtyg` | Isolate GPU attention numerics and shallow-fill economics | A2 | bounded |
| K2 | `llama.cpp-llci` | Bound Qwen4 whole-triplet losses for shallow fills using 073y evidence | A2 | mechanical |
| K3 | `llama.cpp-idar` (existing) | Charge only marginal expert displacement after genuine slack | None | mechanical |
| K4 | `llama.cpp-tlsj` | Prove addressability and a funded active-KV return path | K1 K2 K3 | hardest |
| K4b | `llama.cpp-5n7k` | Design the device room for the whole decode KV, one authority at a time | K4 | hardest |
| K5 | `llama.cpp-0f3w` | Reserve the bounded device room without touching host admission | K4b | mechanical |
| K5b | `llama.cpp-rs5a` | Bind K, V and QSA views to the same approved generation | K5 | mechanical |
| K6 | `llama.cpp-ov7m` | Move all ten layers to the room and back, byte-safe | K5 K5b | hardest |
| K7 | `llama.cpp-mcgv` | Exercise context growth, state roundtrips and static fallback | K6 | mechanical |
| R1 | `llama.cpp-lfvo` | Check router placement and exact Qwen4 top-eight decisions | A1 | mechanical |
| R2 | `llama.cpp-0kjv` | Prove a resident device route can preserve oneDNN groups | R1 A2 | bounded |
| R3 | `llama.cpp-0dip` | Consume resident routing once across all three projections | R2 | hardest |
| R4 | `llama.cpp-0tli` | Protect mixed and host-backed ID reuse and decode boundaries | R1 A2 | mechanical |
| R5 | `llama.cpp-kw3u` (existing) | Preserve first-owner semantics with indexed stable leases | None | mechanical |
| R6 | `llama.cpp-xb1i` (existing) | Skip redundant prestaging only with equivalent lease coverage | None | mechanical |
| D1 | `llama.cpp-idae` | Census the actual decode fast path and fallback reasons | A2 | mechanical |
| D2 | `llama.cpp-9lo7` | Remove only proven redundant decode host work | D1 R4 | mechanical |
| C1 | `llama.cpp-9u0w` (existing) | Separate producer readiness from copy and reuse fences | None | mechanical |
| C2 | `llama.cpp-h2gj` | Keep intermediates with their consumers or use scoped transfer events | C1 A2 | hardest |
| H1 | `llama.cpp-d361` | Build a CPU/GPU split oracle with actual copy and join costs | A2 | mechanical |
| H2 | `llama.cpp-fpqc` | Share a deterministic prefix decision across admission and execution | H1 | mechanical |
| H3 | `llama.cpp-o5mi` | Bound the CPU island input and return payloads | H2 | hardest |
| H4 | `llama.cpp-qgjy` | Prove ring overlap and exact reader handoff before retiming | A2 | mechanical |
| H5 | `llama.cpp-vj8w` | Overlap validated next-window refill and host work across queues | H4 H2 | hardest |
| H6 | `llama.cpp-7d45` (existing) | Price remaining PLE misses and allocation overlap, design only | None | mechanical |
| G1 | `llama.cpp-8fd5` (existing) | Attribute resident SOA dequantization and GEMM device service | None | mechanical |
| G2 | `llama.cpp-66tw` | Optimize only the measured limiting resident GPU stage | G1 A2 | bounded |
| V0 | `llama.cpp-d14h` | Audit defaults and interaction cases offline before GPU selection | K7 R3 R4 R5 R6 C2 H3 H5 G2 D2 | mechanical |
| V1 | `llama.cpp-f20b` | Stage opt-ins, integrate positive arms and verify rollback | V0 H6 | mechanical |
| V2 | `llama.cpp-pbn6` | Independent guarded qualification and decision record | V1 | mechanical |

33 work units: 24 mechanical, 3 bounded and 6 hardest. The six existing issues have scoped comments; the other units are new.

### Scheduling and handoff

- Parallel starts: A0 plus the independent existing K3, R5, R6, C1, H6 and G1. Reuse their original acceptance criteria. No existing issue waits on this new epic. Do not duplicate `073y`, `vqvg`, `qmen`, `n8ok` or `hjny`. Reconcile changes with their owners. No global release blocker or deadline is implied.
- A0 → A1 → A3 (accounting) → A2 (baseline). R1 may start after A1. Then run the K, R, D, C, H and G tracks independently. D1/D2 specifically audit one-token decode: the event-chained route at `S/ggml-sycl.cpp:97854` may return before `:98931`. Never infer that it fell back from the later counter alone. Check stale-record invalidation before reuse. Do not apply the prompt split to decode.
- The table gives **logical** edges. Only K1/K2/K3 gate the decision on device KV. Do not wait for unrelated placement surveys before measuring the current path. Serialize physical writes: one integrator for `S/ggml-sycl.cpp`, one for the planner/registry and one for the scheduler. Merge census first, then producer and fallback contracts, then consumption, retiming and kernels; rebase each lane at handoff. Give parallel workers separate fixtures, not concurrent ownership of a shared source or results file. Preserve unrelated changes. Each unit lists edit scope, not permission to widen it. Resolve line drift by symbol on the execution SHA.
- Claim the same ID for RED, implementation, repair and review. For build lanes use `codescout scratch new worktree --task <id> --owner <name> --branch <branch>`; use `codescout scratch new tmp` for temporary inputs and the managed logs/measure areas for results. Review bounded base-to-head diff, commit concise reproducible evidence, then remove owned paths with `codescout scratch remove <path>`. Never push without instruction.
- Implementer first demonstrates the stated RED with a planted bad case, then GREEN with the gate below. REDs are planned challenges, not claims of reproduced failures. A tester independently verifies observable behavior, adversarial cases, control engagement and test integrity. A separate reviewer must sign off on changed lifetime, cross-queue or layout boundaries. Only the lead operates GPU/model tests. No silent substitution of a source check for runtime evidence.

## Verification and release contract

1. **Environment.** At execution, follow [CLAUDE.md](../../CLAUDE.md), [safety](../backend/sycl-host-safety.md) and [fixed-prefix protocol](../backend/fixed-prefix.md). Source `/opt/intel/oneapi/setvars.sh --force` in Bash, build each target with `./scripts/sycl-build.sh TARGET` in its worktree. Shared build takes BUILD.lock. Gates below are **payloads**, not permission to run outside the guard. Separate any chained device payloads into individual guarded invocations. For GPU, model or potentially device-touching SYCL fixtures: lead only, foreground, one at a time, take global GPU.lock with `sycl_lock_take`, pin B70 `level_zero:0` or documented B50 controls, use preflight and `scripts/bench-guard.sh`. Check load, PCI, free VRAM and disk. Under lock require GPU backing below 30 GiB; release and escalate after ten minutes. Monitor throughout, stop above ~100 GiB or stricter refusal, verify recovery about 5 s after exit. Both exits zero, VALID, no fault/reset/throttle, no SKIP/77, missing, empty or unengaged arm. Never repeat a GPU model-loading test. No unfiltered ctest, no parallel GPU runs. Check fixture-specific selector and model prerequisites, including B50 controls in `S/CMakeLists.txt:6831`.
2. **Control.** Use the approved Qwen4-35B-A3B Q8_0 shard set, `scripts/sycl-moe-exec-prompts/code-2k.txt` (1,766 tokens), seed 42, greedy, 128 steps, plain, no conversation, `-t 4 -tb 16`, default context (no `-c`), batch 2048, actual ubatches 512/512/512/230. No forced layer count, spread or swap. The grouped control sets `GGML_SYCL_MOE_PP_Q8_0_HYBRID=1`, `GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1`, `GGML_SYCL_F16_DOT4=capture`, `GGML_CPU_FA_F16_ROWS=1`, `LLAMA_QWEN4_PLE_OVERLAP=1`, `GGML_SYCL_CPU_Q8_ROW_GROUPS=1` and `LLAMA_GRAPH_RESULT_DEBUG=0`; leave `GGML_SYCL_CPU_Q8_DOT4` unset. Confirm the actual paths. Also check stock-off behavior. The previous 52 ring / 18 CPU batches, 5,268 MiB and zero misses are witnesses, not compulsory outcomes of a deliberate split change.
3. **Correctness before timing.** Pre-register each distinct arm, expected placement changes and rollback. Compare like modes, same build, shards, prompt, settings and capture state. Reuse qualified evidence where compatible. If incompatible, request a new distinct diagnostic, never rerun the old load. Inside the documented guard substitute the exact control prompt, thread and prediction arguments above. Use `python3 scripts/compare-fixed-prefix.py "$REF" "$OUT"` and `cmp "$REF/rows.bin" "$OUT/rows.bin"`; require all 31,784,960 FP32 values and 128 greedy IDs identical. A plain capture does **not** prove route parity. Use matched `layers` or `prefill` evidence for ordered prompt and decode routes, compare `prompt-routes.bin` and validate crop sentinels. Distinguish callbacks from live execution. On drift localize the first rank, residual or logit and stop that arm. No relaxed tolerances. Also cover the separate 4,065 + 64 framing from the fixed-prefix guide on B70 and synthetic capacity crossings; do not score B50/B70 cross-card drift.
4. **Scoring.** Require single-factor on/off, adverse shapes and uninvolved controls for each survivor before combining. Use interleaved paired comparisons only in model-free replays where allowed. Hybrid check: guarded `./build/bin/test-moe-pp-batched-dequant --q8-split "$PROMPT_ROUTES"` with a validated 1,766 × 40 × 8 capture; include packing, transfer and scatter separately where replay omits them. Require a reduction in the targeted exposed wait, bytes or device service **and** lower downstream wall, not a displaced cost. Report PP, startup, first logits, cumulative 32/128, steady decode median and p95, producer-to-consumer waits, queue overlap, failures, memory and per-layer assignments. Score each phase independently. Missing evidence, a regression outside the repo guardrails or a result within noise is not a speed win. Fixed-prefix capture timings alone are not a throughput claim. Retain no speculative change on a negative result.
5. **Release.** Same-build B70 Mistral and B50 GPT-OSS correctness gates per CLAUDE.md, embedded template and exact answer line. For ggml changes, run relevant CPU/SYCL backend-op checks by hand under the same rules. Apply [current performance guardrails](../backend/sycl-perf-baselines.md), not historical observations. Monitor host KV mapping RSS/Locked separately from GPU backing. Record exact binary/shard hashes, settings, exits, evidence location, decisions and tested rollback. Defaults require a separate decision; no automatic rollout. If no candidate survives, publish negative findings and skip needless model work.

## Executable work units

`S/` means `ggml/src/ggml-sycl/`. Paths and lines point to the planning snapshot. Run gates after adding their RED cases, from the repo root under the rules above. These narrow commands are necessary, not sufficient: the acceptance evidence and V gates still apply. No new flags or APIs are assumed.

### Measurement contract

#### A0 — Freeze the ra16 contract and adversarial comparison gate

`llama.cpp-h0zx` · Tier: mechanical · Depends on: none

- **Files:** `tests/test-fixed-prefix.py:121`; `scripts/compare-fixed-prefix.py:173`; `docs/backend/fixed-prefix.md:12`.
- **RED:** An equal greedy sequence can hide a one-byte logit change; unobserved routes are not equality. Plant signed zero, missing capture, altered prompt, settings, crop and trace mismatches.
- **Acceptance:** Preserve comparator compatibility. Require separate byte comparison, identity of input, ordered routes, replay mode and placement manifest for scoring; distinguish absent from mismatched. Record the exact ra16 opt-ins and baseline hashes.
- **Gate:** `python3 -m pytest -q tests/test-fixed-prefix.py`

#### A1 — Account for CPU islands, transfers and exposed waits by consumer

`llama.cpp-xm7u` · Tier: mechanical · Depends on: A0

- **Files:** `ggml/src/ggml-backend.cpp:3096`; `scripts/parse-sycl-sched-census.py:133`; `tests/test-sycl-sched-census.py:330`; `S/ggml-sycl.cpp:77171`.
- **RED:** Plant CPU islands, repeated IDs, an alias, missing copies, delayed producers and overlapping intervals; current census alone cannot price them.
- **Acceptance:** Opt-in trace only. Record phase, context, layer, ubatch, tensor, owner, generation, producer/consumer, direction, bytes and completion. Separate logical requests, actual copies, host blocks and device time. Fail closed on absent coverage, double charging or changed placement; no extra fences. Join to the actual copy-site census; do not count memory views as transfers.
- **Gate:** `python3 -B tests/test-sycl-sched-census.py`

#### A3 — Report host, device and unknown time without double counting

`llama.cpp-cpd3` · Tier: mechanical · Depends on: A1

- **Files:** `scripts/parse-sycl-profile-ledger.py:180`; `tests/test-sycl-profile-ledger-parser.py:81`; `S/tests/test-mem-copy-site-census.cpp:131`.
- **RED:** Plant two simultaneous transfers, shifted completion into next gate, asynchronous CPU tail, clock mismatch, duplicate and absent events.
- **Acceptance:** Require a coverage report for bytes by direction, interval unions per clock, critical wall through next dependent consumer and explicit unknowns. No synthetic DMA service from submission time. Tie scheduler labels to census records.
- **Gate:** `python3 -m pytest -q tests/test-sycl-profile-ledger-parser.py`

#### A2 — Capture the matched B70 baseline and rank net bottlenecks

`llama.cpp-31oy` · Tier: mechanical · Depends on: A3

- **Files:** `docs/backend/data/qwen-tp42-qualification.md:947`; `tests/test-fixed-prefix.cpp:323`; `scripts/parse-sycl-profile-ledger.py:180`.
- **RED:** Historical traces used different builds or flags. Reject a mixed trace/plain comparison or missing phase.
- **Acceptance:** Use archived compatible captures first. Otherwise lead authorizes distinct baseline evidence only. Reconcile plan versus actual allocation and CPU/GPU executor per layer, including graph copies and PLE. Publish PP and decode separately, cold startup, peak VRAM/backing, unresolved time and a signed-off candidate matrix. No fresh model run solely to fill a chart.
- **Gate:** `python3 -m pytest -q tests/test-sycl-profile-ledger-parser.py tests/test-fixed-prefix.py`

### KV residency and attention

#### K1 — Isolate GPU attention numerics and shallow-fill economics

`llama.cpp-xtyg` · Tier: bounded · Depends on: A2

- **Files:** `tests/test-sycl-fattn-masked-nonfinite.cpp:1172`; `S/fattn.cpp:3723`; `ggml/src/ggml-cpu/ops.cpp:9123`; `docs/design/sycl-kv-commits-with-fill.md:120`.
- **RED:** u38q changed outputs, placement and context. Reproduce F16 D256, 16:2 heads, causal QSA holes, 512/1024/1536/1792 columns, tail and decode, identical masks and inputs.
- **Acceptance:** Compare K/V writes, indexer selection, masked columns, attention and downstream bits; identify first drift, not just top token. Price transfers plus displaced expert wall at unchanged logical context. Record NO-GO if parity or isolated net benefit cannot be established; a shorter context is not a control. A synthetic exact result alone cannot lift the static policy; a distinct authorized same-context shadow comparison is required.
- **Gate:** `./build/bin/test-sycl-fattn-masked-nonfinite`

#### K2 — Bound Qwen4 whole-triplet losses for shallow fills using 073y evidence

`llama.cpp-llci` · Tier: mechanical · Depends on: A2

- **Files:** `S/tests/test-kv-room-cost.cpp:444`; `docs/backend/data/qwen-tp42-qualification.md:947`; `S/kv-room-cost.hpp:39`.
- **RED:** Zero unmeasured Q8_0 rate currently refuses default room. Exercise sparse type sets, unknown types, override and mixed measured rates. Reject evidence with no worker count or incomplete copies.
- **Acceptance:** Replay Qwen4 per-layer triplet losses for 512/1024/1536/1792 and full fill. Consume only validated 073y data (completed-job wall, actual threads, load, hit probability, transfers); otherwise publish break-even ranges, not a guessed rate. PP and TG separate. 073y alone owns generic calibration and rate table. No default change.
- **Gate:** `./build/bin/test-kv-room-cost`

#### K3 — Charge only marginal expert displacement after genuine slack

`llama.cpp-idar` · Tier: mechanical · Depends on: none

- **Files:** `S/kv-room-cost.hpp:248`; `S/unified-cache.cpp:40340`; `S/tests/test-kv-room-cost.cpp:444`; `tests/test-sycl-kv-room-cost-source.py:1`.
- **RED:** Zero displacement still has a cost. Cover zero, partial and full slack, multiple layers sharing slack, rounding, fit holes and the unmeasured guard.
- **Acceptance:** Preserve the existing idar contract and ordering. Bound priced bytes by requested room and marginal pack loss, consume slack once. Compare to actual no-room pack, flag granularity error, preserve default-context controls.
- **Gate:** `./build/bin/test-kv-room-cost && python3 -B tests/test-sycl-kv-room-cost-source.py`

#### K4 — Prove addressability and a funded active-KV return path

`llama.cpp-tlsj` · Tier: hardest · Depends on: K1 K2 K3

- **Files:** `docs/design/sycl-kv-commits-with-fill.md:123`; `S/tests/kv-loan-preflight.hpp:1`; `S/tests/test-kv-runtime-demotion.cpp:3421`; `src/llama-kv-cache.cpp:984`.
- **RED:** Inject noncontiguous edits, a padded read beyond the frontier, index re-pool, cross-chunk write, restore, missing durable copy, busy reader and insufficient rollback capacity.
- **Acceptance:** Document reader-by-reader addressability including replay. Whole-layer bounded device mirror first; retain full eager host backing. Only immutable independently bounded regions may change ownership. Preflight all next writes before binding. Reject if copies, aliases, new allocations, quiescence or guarantee cannot be proven. Record explicit review decision before any live prototype.
- **Gate:** `./build/bin/test-kv-runtime-demotion`

#### K4b — Design the device room for the whole decode KV

`llama.cpp-5n7k` · Tier: hardest · Depends on: K4

Done 2026-12-23: GO with conditions. Section 8 of the design replaces the K4 mirror. Its table 8.9 gives the files, the
first failing test and the stop rule of K5, K5b, K6 and K7, and wins over the text below where they differ.

#### K5 — Reserve the bounded device room without touching host admission

`llama.cpp-0f3w` · Tier: mechanical · Depends on: K4b

- **Files:** `S/kv-runtime-demotion.cpp:148`; `S/kv-region-registry.hpp:773`; `S/tests/test-kv-region-registry.cpp:1561`; `S/tests/test-kv-runtime-demotion.cpp:3421`.
- **RED:** Simulate tight budget, same-layer sibling contexts, differing K/V/index pitches, margin exhaustion and refusal mid-reserve.
- **Acceptance:** Only after condition 1 of design 8.10 is measured. Reserve independent cache handles and full staging/rollback headroom under one plan; account dense, scratch, ring and whole expert displacement exactly once. Never sublet a live suffix. Failure leaves original plan, backing and free-byte ledger intact.
- **Gate:** `./build/bin/test-kv-region-registry && ./build/bin/test-kv-runtime-demotion`

#### K5b — Bind K, V and QSA views to the same approved generation

`llama.cpp-rs5a` · Tier: mechanical · Depends on: K5

- **Files:** `src/llama-kv-cache.cpp:1699,1771`; `src/llama-memory-hybrid-idx.cpp:155`; `src/models/qwen4exp.cpp:1029`; `tests/test-sycl-kv-view-resolution.cpp:116`.
- **RED:** Cross the room limit with nontrivial strides, re-pool after seq_rm and use a stale root. Fail on a mixed-generation write, padded read outside the bound or indexer selected from a different fill.
- **Acceptance:** Implement only the approved K4 binding contract, behind disabled-by-default eligibility. Associate reads, writes, pool and mask with one generation and device. No live publication in this task. Decline incompatible shapes before writes. Verify host-only, device and view aliases plus edited tail.
- **Gate:** `GGML_SYCL_TEST_KV_VIEW_RUNTIME=1 ./build/bin/test-sycl-kv-view-resolution`

#### K6 — Move all ten layers to the room and back, byte-safe

`llama.cpp-ov7m` · Tier: hardest · Depends on: K5 K5b

- **Files:** `S/ggml-sycl.cpp:128154`; `S/kv-region-registry.hpp:773`; `src/llama-context.cpp:5226`; `tests/test-sycl-replan-hooks.cpp:47`.
- **RED:** Delay a writer and graph reader; inject failure after a partial copy and before publish. A token or metadata rollback alone cannot prove recovery.
- **Acceptance:** Opt-in prototype, quiescent boundary only. Chain dirty K/V and index writes to completed readers; prove contents before atomically publishing generation, plan, executor, tables and graph invalidation. Restore bytes and old epoch or abort safely without exposing partial data. No hot-path wait or concurrent alias. Scope: all ten layers together (design 8.7); charge migration and invalidate replay before reuse.
- **Gate:** `GGML_SYCL_TEST_REPLAN_DEVICE=1 ./build/bin/test-sycl-replan-hooks`

#### K7 — Exercise context growth, state roundtrips and static fallback

`llama.cpp-mcgv` · Tier: mechanical · Depends on: K6

- **Files:** `src/llama-kv-cache.cpp:2681`; `src/llama-context.cpp:6583`; `tests/test-sycl-kv-view-resolution.cpp:795`; `S/tests/test-kv-runtime-demotion.cpp:3421`.
- **RED:** Force tiny room limits, sparse sequence moves/removal, snapshots, refill, jump to full capacity, stale graph, two contexts and teardown in both orders.
- **Acceptance:** Verify bytes before and after every boundary, sibling isolation and exact release. Decline unsupported operations before mutation. Demonstrate synthetic complete growth through host handback and no per-token full-cache copy. Score only with full-context eligibility unchanged. Include state write/read (2681/2760), sequence edits (683) and indexer/recurrent rollback. Exercise each role in a boundary with a fault after the first copy.
- **Gate:** `GGML_SYCL_TEST_KV_VIEW_RUNTIME=1 ./build/bin/test-sycl-kv-view-resolution`

### Routing and expert ownership

#### R1 — Check router placement and exact Qwen4 top-eight decisions

`llama.cpp-lfvo` · Tier: mechanical · Depends on: A1

- **Files:** `tests/test-sycl-moe-routing-device-oracle.cpp:494`; `S/ggml-sycl.cpp:107280`; `tests/test-fixed-prefix-routes.cpp:1`.
- **RED:** Existing oracle alone does not prove the Qwen4 path or ID consumption. Add 256 experts, eight ordered slots, ties, close ranks, tail, changed IDs at same address, and prompt/decode controls.
- **Acceptance:** Prove which operations execute where with the existing switch on and off. Compare ordered IDs and scores, route repeats and downstream rows exactly; separate router math from the host snapshot. Refuse unsupported or divergent shapes.
- **Gate:** `./build/bin/test-sycl-moe-routing-device-oracle`

#### R2 — Prove a resident device route can preserve oneDNN groups

`llama.cpp-0kjv` · Tier: bounded · Depends on: R1 A2

- **Files:** `S/moe-pp-pack.hpp:55`; `S/tests/test-moe-pp-pack.cpp:391`; `S/ggml-sycl.cpp:95968,103389`.
- **RED:** Device IDs still meet a host snapshot and host-shaped oneDNN submissions. Include equal counts, padded groups, absent experts, last-token crop, invalid IDs and the mixed layer.
- **Acceptance:** For fully resident, generation-stable SOA only, compare offsets, ordered occurrences, group dimensions, padding, gate/up/down and scatter to current host output. Prove whether oneDNN can avoid host counts. If not, bound a compact descriptor transfer versus the original ID copy, or retain current path. Never equate moving the producer with eliminating D2H.
- **Gate:** `./build/bin/test-moe-pp-pack`

#### R3 — Consume resident routing once across all three projections

`llama.cpp-0dip` · Tier: hardest · Depends on: R2

- **Files:** `S/ggml-sycl.cpp:77171`; `S/moe-pp-pack.hpp:114`; `S/moe-resolved-batch.hpp:1012`; `S/tests/test-moe-pp-batched-dequant.cpp:1703`.
- **RED:** Fail on stale descriptor after storage change, wrong context, same-pointer new graph, delayed event, partial triplet, invalid range or wrong scatter.
- **Acceptance:** Use prevalidated full coverage, retained owners and one producer event per route epoch. Device-only arm has zero host ID reads and readbacks of counts; compact arm reports actual bytes and waits separately. Increment generation on invalidation, bounded planned scratch, no host callback submitting to its own queue. Before enqueue decline safely; later errors propagate.
- **Gate:** `./build/bin/test-moe-pp-batched-dequant --types q8_0 --arm woq`

#### R4 — Protect mixed and host-backed ID reuse and decode boundaries

`llama.cpp-0tli` · Tier: mechanical · Depends on: R1 A2

- **Files:** `S/ggml-sycl.cpp:76993`; `S/ggml-sycl.cpp:95968`; `tests/test-sycl-moe-resolved-batch.cpp:540`; `tests/test-sycl-moe-hybrid-record.cpp:197`.
- **RED:** An already shared snapshot must not be fetched three times. Exercise role reuse, changed shape, stride, ID contents, plan epoch, queue, replay and PP-to-TG switch.
- **Acceptance:** Count actual copies, not calls. Where host needs IDs, event-chain one validated snapshot per producer generation into existing work; reuse existing prefetch if present. No new D2H on resident decode, no stale hit or repeated wait, and no change if already optimal.
- **Gate:** `./build/bin/test-sycl-moe-hybrid-record && ./build/bin/test-sycl-moe-resolved-batch`

#### R5 — Preserve first-owner semantics with indexed stable leases

`llama.cpp-kw3u` · Tier: mechanical · Depends on: none

- **Files:** `S/moe-resolved-batch.hpp:1110`; `tests/test-sycl-moe-resolved-batch.cpp:237`; `S/mem-handle.cpp:1602`.
- **RED:** Force hash collisions, same underlying allocation with different slices, aliases, generation changes, readiness, invalid records, arena, owned direct and chunk leases.
- **Acceptance:** Use first operand index, full stable equality and existing validation order. Compare every route, first reject and retained owner; tiny batches do not regress. Preserve original controls, no raw-pointer keys and no production credit from CPU replay alone.
- **Gate:** `./build/bin/test-sycl-moe-resolved-batch`

#### R6 — Skip redundant prestaging only with equivalent lease coverage

`llama.cpp-xb1i` · Tier: mechanical · Depends on: none

- **Files:** `S/ggml-sycl.cpp:96263,99755`; `tests/test-sycl-moe-resolved-batch.cpp:540`; `tests/test-sycl-pp-moe-scratch-source.py:1`.
- **RED:** Drop one pin, owner generation, recipe or ready edge. Build an eviction-order witness and a partially resident layer.
- **Acceptance:** Only bypass lookup with equivalent pin lifetime, accounting, touch order and rollback. Missing proof runs original prestage. Demonstrate lower exposed through-next-gate wall rather than a shifted wait; otherwise no-go.
- **Gate:** `./build/bin/test-sycl-moe-resolved-batch && python3 -B tests/test-sycl-pp-moe-scratch-source.py`

### Decode fast path

#### D1 — Census the actual decode fast path and fallback reasons

`llama.cpp-idae` · Tier: mechanical · Depends on: A2

- **Files:** `S/ggml-sycl.cpp:4641,97854`; `tests/test-sycl-moe-hybrid-record.cpp:197`; `tests/test-sycl-moe-hybrid-record-source.py:1`.
- **RED:** A late admission counter can miss early returns. Simulate a short run below the periodic print threshold, a replan, host-only routes and a fallback after prompt execution.
- **Acceptance:** Account every TG entry exactly once by path, graph eligibility, device-ID hit, actual D2H, host job and exposed join. Emit residual counts without a new wait. Separate decode from PP. Do not assume the old unpj diagnosis is live or duplicate n8ok/hjny.
- **Gate:** `./build/bin/test-sycl-moe-hybrid-record && python3 -B tests/test-sycl-moe-hybrid-record-source.py --self-test`

#### D2 — Remove only proven redundant decode host work

`llama.cpp-9lo7` · Tier: mechanical · Depends on: D1 R4

- **Files:** `S/ggml-sycl.cpp:94425,94616,97854`; `tests/test-sycl-moe-hybrid-record.cpp:197`; `S/tests/test-moe-decode-q8-0-soa.cpp:1`.
- **RED:** Force identical, changed and wrapped storage stamps, mixed CPU rows, stale table, replay and fallback; fail on a redundant snapshot or changed byte.
- **Acceptance:** Prefer existing device-ID and event-chained hybrid routes only where D1 proves a redundant host lookup and complete stable ownership. Preserve replay invalidation and queue ordering. Limit to reuse under the existing protocol. If a new lifetime protocol is required, stop for review. Add byte comparator to the tolerance fixture; require exact TG IDs and logit rows with no PP regression.
- **Gate:** `./build/bin/test-sycl-moe-hybrid-record && ./build/bin/test-moe-decode-q8-0-soa`

### Scheduler copies and intermediates

#### C1 — Separate producer readiness from copy and reuse fences

`llama.cpp-9u0w` · Tier: mechanical · Depends on: none

- **Files:** `ggml/src/ggml-backend.cpp:3152`; `tests/test-sycl-set-rows-owner-routing.cpp:323`; `scripts/parse-sycl-sched-census.py:133`; `tests/test-sycl-sched-census.py:330`.
- **RED:** Delay a producer and the prior reader independently; include view alias, backing reuse, wrong backend and late error.
- **Acceptance:** Classify the six SET_ROWS copy sites from 9u0w, plus PP intermediates if exposed. Identify source, destination, last use, bytes, completion and per-consumer wall. No fence removal or DMA inference from host time.
- **Gate:** `python3 -B tests/test-sycl-sched-census.py && ./build/bin/test-sycl-set-rows-owner-routing`

#### C2 — Keep intermediates with their consumers or use scoped transfer events

`llama.cpp-h2gj` · Tier: hardest · Depends on: C1 A2

- **Files:** `ggml/src/ggml-backend.cpp:3096`; `S/ggml-sycl.cpp:128170`; `tests/test-sycl-set-rows-owner-routing.cpp:323`; `S/tests/test-mem-copy-site-census.cpp:131`.
- **RED:** A copied view can outlive its producer or be overwritten; delay on separate queues and inject async failure, abort and buffer reuse.
- **Acceptance:** Change only proven sites. Elide copy only for same owner, extent, layout and addressability. Otherwise retain source and destination to completion, gate first dependent use and last reader, preserve CPU KV locality, attribution and fallback on other backends. Require fewer bytes or exposed waits and correct delayed errors.
- **Gate:** `./build/bin/test-sycl-set-rows-owner-routing && ./build/bin/test-mem-copy-site-census`

### Hybrid work and streaming

#### H1 — Build a CPU/GPU split oracle with actual copy and join costs

`llama.cpp-d361` · Tier: mechanical · Depends on: A2

- **Files:** `S/moe-stream-plan.hpp:792`; `S/tests/test-moe-stream-phase.cpp:896`; `docs/backend/data/qwen-tp42-qualification.md:924`.
- **RED:** Use synthetic asymmetric rates where 67 percent loses either way. Include skew, ties, invalid IDs, zero rates, repeated expert per token, 128, 230, 511 and 512 tokens.
- **Acceptance:** Enumerate whole-expert prefixes in existing order. Charge unique staged matrices, input and output transfers, padded GEMM cost and real worker counts; account shared queues once. Unknown inputs preserve current plan. Hold out a layer and tail for prediction checks.
- **Gate:** `./build/bin/test-moe-stream-phase`

#### H2 — Share a deterministic prefix decision across admission and execution

`llama.cpp-fpqc` · Tier: mechanical · Depends on: H1

- **Files:** `S/moe-stream-plan.hpp:803`; `S/moe-stream-plan.cpp:580`; `S/ggml-sycl.cpp:103754`; `S/tests/test-moe-stream-phase.cpp:936`.
- **RED:** Change the target at admission only; reject mismatched tail accounting, inconsistent role plans, ties or unstable prefix across calls.
- **Acceptance:** Feed same immutable whole-expert boundary to admission, window prediction, pack and gate/up/down. Stable tie-break and fallback on unavailable or stale rates. No per-run fitting to future routes. Eligible host-backed prompt layers only; mixed and decode unchanged. Compare output bits against fixed policy.
- **Gate:** `./build/bin/test-moe-stream-phase && ./build/bin/test-moe-pp-pack`

#### H3 — Bound the CPU island input and return payloads

`llama.cpp-o5mi` · Tier: hardest · Depends on: H2

- **Files:** `S/moe-pp-pack.hpp:114`; `S/tests/test-moe-pp-pack.cpp:391`; `S/ggml-sycl.cpp:103923`; `tests/test-sycl-cpu-dispatch.cpp:1`.
- **RED:** Sparse suffix, broadcast activations, down-projection strides, repeated rows, empty or dense suffix and overlapping ranges. A naive gather duplicates or misorders inputs.
- **Acceptance:** Use a validated remap only if saved transfer wall exceeds gather and scatter; preserve task order and original dot/quantization. Keep existing contiguous copy for dense cases. No extra sync, allocation outside plan or unowned DMA; CPU suffix rejoins exactly once.
- **Gate:** `./build/bin/test-moe-pp-pack && ./build/bin/test-sycl-cpu-dispatch --trace-tests`

#### H4 — Prove ring overlap and exact reader handoff before retiming

`llama.cpp-qgjy` · Tier: mechanical · Depends on: A2

- **Files:** `S/tests/test-moe-stream-ring.cpp:621`; `S/tests/test-sycl-copy-overlap.cpp:1`; `S/moe-stream-plan.cpp:228`; `S/ggml-sycl.cpp:104546`.
- **RED:** Two queues may resolve to one. Plant delayed region readers, stale next-role IDs, cancelled copy, tail wrap and role refusal.
- **Acceptance:** Separate actual queue identity and device overlap from submission times. Verify pinned lifetime and reader-before-refill for both halves. Measure exposed window time versus existing checked prefetch; zero misses is not proof. No new profiling on dedicated copy queue.
- **Gate:** `./build/bin/test-moe-stream-ring && ./build/bin/test-sycl-copy-overlap`

#### H5 — Overlap validated next-window refill and host work across queues

`llama.cpp-vj8w` · Tier: hardest · Depends on: H4 H2

- **Files:** `S/moe-stream-plan.cpp:228`; `S/moe-stream-ring.hpp:128`; `S/ggml-sycl.cpp:104563`; `S/tests/test-moe-stream-ring.cpp:621`.
- **RED:** Delay copy, stale prediction or reader completion over two rotations. Fail after first submit, during cancellation and at teardown.
- **Acceptance:** Only if H4 shows room. Dependency chain: last reader to refill to window-ready to first reader. Keep leases until all users finish. No realignment of role data on a wrong prediction; use demand path. No self-dependency, extra slot, drain, post-submit CPU replay or silent error. Compare through next consumer.
- **Gate:** `./build/bin/test-moe-stream-ring && ./build/bin/test-moe-stream-phase`

#### H6 — Price remaining PLE misses and allocation overlap, design only

`llama.cpp-7d45` · Tier: mechanical · Depends on: none

- **Files:** `src/models/qwen4exp.cpp:1841`; `src/llama-lazy-storage.cpp:64`; `tests/test-llama-graph-input-failed.cpp:1`; `docs/backend/data/qwen-tp42-qualification.md:894`.
- **RED:** Reject accounting that counts compulsory first touch as a cache hit opportunity or adds concurrent gather and allocation intervals.
- **Acceptance:** Use existing 7d45 scope. Report exposed PP/TG time, first-touch and reuse, physical backing, cache and startup sensitivity; check existing allocation-failure and join behavior. No A12, STORAGE cap or allocator change.
- **Gate:** `./build/bin/test-llama-graph-input-failed`

### GPU execution

#### G1 — Attribute resident SOA dequantization and GEMM device service

`llama.cpp-8fd5` · Tier: mechanical · Depends on: none

- **Files:** `S/ggml-sycl.cpp:104193,104581`; `scripts/parse-sycl-profile-ledger.py:180`; `tests/test-sycl-profile-ledger-parser.py:81`.
- **RED:** Missing completion, unsupported timestamps or overlapping host and device spans must not appear as fast kernels.
- **Acceptance:** Use actual existing events with current batched SOA eligibility, not the old single-dequant trace. Account coverage, union and residual through next gate. Mark unavailable stamps unknown. Preserve layer-25 packing. Coordinate qmen; avoid duplicate instrumentation.
- **Gate:** `python3 -m pytest -q tests/test-sycl-profile-ledger-parser.py`

#### G2 — Optimize only the measured limiting resident GPU stage

`llama.cpp-66tw` · Tier: bounded · Depends on: G1 A2

- **Files:** `S/ggml-sycl.cpp:104193,104581`; `S/tests/test-moe-pp-batched-dequant.cpp:1703`; `S/tests/test-moe-pp-pack.cpp:391`.
- **RED:** Replay one full and one tail shape with alignment, partial final group and guard rows. Require an attributable device bottleneck, not host API latency.
- **Acceptance:** Select one measured launch, tile or batching change and keep reference path. Preserve SOA, scale and padding semantics, group dimensions and order, scratch ceiling, byte-exact output and fallbacks. No new math or kernel work if attribution cannot distinguish the stage.
- **Gate:** `./build/bin/test-moe-pp-batched-dequant --types q8_0 --arm woq && ./build/bin/test-moe-pp-pack`

### Integration and acceptance

#### V0 — Audit defaults and interaction cases offline before GPU selection

`llama.cpp-d14h` · Tier: mechanical · Depends on: K7 R3 R4 R5 R6 C2 H3 H5 G2 D2

- **Files:** `tests/test-fixed-prefix.py:121`; `scripts/compare-fixed-prefix.py:173`; `docs/backend/fixed-prefix.md:12`.
- **RED:** A manifest with a candidate toggle but zero eligible sites, changed effective placement or a missing full-context case must fail qualification.
- **Acceptance:** Build offline positive and negative manifest fixtures; map every eligible arm to tests, feature-off checks, selective feature incompatibility declines, evidence, stale scratch and changed build rejection. Preserve baseline comparisons separately from intentional placement experiments.
- **Gate:** `python3 -m pytest -q tests/test-fixed-prefix.py`

#### V1 — Stage opt-ins, integrate positive arms and verify rollback

`llama.cpp-f20b` · Tier: mechanical · Depends on: V0 H6

- **Files:** `docs/backend/sycl-env-vars.md:1`; `tests/test-fixed-prefix.py:121`; `scripts/compare-fixed-prefix.py:173`; `docs/backend/data/qwen-tp42-qualification.md:947`.
- **RED:** Reject accidental auto-enable, unknown combinations, changed baseline placement, missing mode engagement, invalid evidence and unsupported-card runs.
- **Acceptance:** Publish per-flag prerequisites and rollback. Merge only independently admitted arms; prove defaults, off switches, combined mode, negative admission, graph invalidation, partial failure and no new allocation hot paths. Attach focused host and device evidence by feature; retain a no-change result for no-go branches.
- **Gate:** `python3 -m pytest -q tests/test-fixed-prefix.py tests/test-sycl-profile-ledger-parser.py && python3 -B tests/test-sycl-sched-census.py`

#### V2 — Independent guarded qualification and decision record

`llama.cpp-pbn6` · Tier: mechanical · Depends on: V1

- **Files:** `docs/backend/data/qwen-tp42-qualification.md:947`; `docs/backend/fixed-prefix.md:12`; `docs/backend/sycl-perf-baselines.md:1`; `docs/plans/2026-12-19-qwen4-b70-residency.md:1`.
- **RED:** Reject a shifted wait, data drift, unfair baseline, new default, missing controls, unsafe backing, shorter context, skip or invalid guard.
- **Acceptance:** Tester audits RED evidence, diff and outputs; lead alone runs the agreed unique GPU arms. Record exact 1766+128, deeper separate coverage, phase wall, transfer counts, VRAM, context growth, regressions and controls. Keep opt-in or withdraw. No automatic default flip, no push. With no retained candidate, audit documented no-go evidence instead of launching a model.
- **Gate:** `git diff --check && python3 -m pytest -q tests/test-fixed-prefix.py`
