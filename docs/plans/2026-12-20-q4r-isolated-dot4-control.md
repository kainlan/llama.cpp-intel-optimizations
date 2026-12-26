# Q4R: isolate the bounded DOT4 control

Design review `llama.cpp-giib` for `woon` and `31oy`. Source baseline `0c5ee778ce`.
This is a correctness experiment, not a benchmark or a default change.

## Decision

Use **process isolation**, not two contexts on a live model. Build one private diagnostic executable.
Give it two immutable roles: a greedy `layers` reference with one channel per oneDNN GEMM and a
`layers` replay with 2,048 channels per GEMM. Both use the tiled planner, the same 8 MiB activation
reservation and the same decode path. Change only the batch width of the four large prompt PLE calls.

The lead session runs **two distinct, separately guarded diagnostics**, one model load in each fresh
process. It does not meet a one-load-total constraint. Follow the [fixed-prefix protocol](../backend/fixed-prefix.md)
and [host safety rules](../backend/sycl-host-safety.md): no automatic second invocation, repeat, retry,
loop or model-loading CTest. Reuse compatible evidence first. If either diagnostic is not admitted as
new work, stop. Changing a label or executable name does not make a repeat a new test.

A pass would show that the bounded implementation preserves **observed** expert ranks, residuals,
greedy IDs and logit bytes relative to the one-channel arithmetic control on this history. It would
not establish equivalence to the unbounded `capture` implementation for every input, uninstrumented
routing, replay safety, throughput, or correctness at full fill. Retain the separate
[model-free and historical checks](../backend/data/qwen4-b70-roofline.md#bounded-ple-diagnostic).
If the required reference is specifically a live 32 MiB `capture` arm, this pair cannot certify it.

## Why not switch in place?

- [DOT4 mode](../../ggml/src/ggml-sycl/ggml-sycl.cpp#L69954) and the
  [plane switch](../../ggml/src/ggml-sycl/ggml-sycl.cpp#L126725) are function-static. `setenv` between
  calls cannot select the second arm. `off` and `1` also change decode; scalar dots are not oneDNN.
  `capture` with plane sizing can decline before any GEMM. A fallback is not an executed control.
- Clearing [hybrid memory](../../src/llama-memory-hybrid-idx.cpp#L144) does not reinstall the model
  owner's [discovery and popularity state](../../ggml/src/ggml-sycl/ggml-sycl.cpp#L4264).
  [Context destruction](../../ggml/src/ggml-sycl/ggml-sycl.cpp#L110128) can leave refill debt;
  [publication](../../src/llama-context.cpp#L2313) replans KV and MoE. A second context is not a
  reset proof. Do not clear process globals, impersonate a new owner or fork an initialized runtime.
- A one-load shadow could compare discarded PLE outputs on the same inputs, with separately funded
  storage and proper last-reader retention. Only one output drives the downstream router. It cannot
  produce two independent histories. Do not substitute it or a synthetic second manifest. A future
  single-load pair needs a separate protocol review and demonstrable isolation of all mutable state.

## Fix the capture width before requesting hardware (`9hqy`)

There is a deterministic rejection before any comparison. At this revision
[`layer_trace::init`](../../tests/test-fixed-prefix.cpp#L59) uses `llama_model_n_embd_out` (2,048),
but `observe` checks `ne[0]*ne[1] == width`. Qwen4Exp names the [pre-mixer residual](../../src/models/qwen4exp.cpp#L616)
`l_last`, with four hyper-connection channels. Its [nextn width](../../src/models/qwen4exp.cpp#L58)
is 8,192. The two [API accessors](../../src/llama-model.cpp#L5142) return different values here.
Local `woon-model-cc46f6db33/tiled-plain/stderr` lines 38, 132, 65456 and 67508 show count 4,
output width 2,048 and residual shapes `[2048,4,2,1]` and `[2048,4,1,1]`. The older `tp42-fayu/probe`
manifest reports width 8,192; its different cap and thread count preclude using it as the reference.

For Qwen4Exp `layers` and `prefill`, obtain the full width from `llama_model_n_embd_nextn`. Validate
against checked `n_embd * hyper_connection.count` and the actual contiguous F32 shape, not just a
matching product. Do not weaken the check, truncate three channels, infer width from a callback,
or change `plain`. A host mock must return **different** output and nextn widths: reject the valid
fixture on the old code, then preserve the last element of the fourth channel in prompt and decode;
reject transposed, shortened, noncontiguous or stale rows. Check PP cropping and a one-bit change
in that last channel. For 128 steps expect `rows.bin` = `4*128*(248320+40*(8192+8))` = 295,075,840 B
and `prompt-routes.bin` = `4*1766*40*8` = 2,260,480 B. This changes no file format.

## Private execution boundary

Use a manual, non-DL, non-installed test target derived from
[`test-fixed-prefix.cpp`](../../tests/test-fixed-prefix.cpp#L334). A proposed private entry point
accepts exactly `serial-reference` with `REF=-` or `tiled-replay` with an already validated reference
folder, always in `layers` mode. Reject unknown, missing, repeated or contradictory selections before
`common_init` or argument parsing. Install a write-once process configuration in the private implementation
before backend discovery. No reset, environment mutation, public header change, dynamic override or
seam in ordinary `ggml-sycl`, even with `BUILD_TESTING=ON`. Bind the role to a new capture ID and a
fresh output directory. Refuse a second capture in the process.

**Prove linkage independently of the width fix (`dgc3`).** The [private carrier](../../ggml/src/ggml-sycl/CMakeLists.txt#L9150)
embeds backend objects and a [static registry](../../ggml/src/CMakeLists.txt#L386). Do not add it beside
ordinary [llama-common](../../common/CMakeLists.txt#L190) and [llama](../../src/CMakeLists.txt#L81):
those pull in `ggml` and its ordinary SYCL backend. Build private static variants from the same source
lists and effective flags, replacing the `llama-common -> llama -> ggml` edges by private variants and
the private registry. Link backend objects exactly once at the executable, not through multiple archives.
Keep use requirements and CPU fallback; isolate the role selector to the dedicated fixture build.
Disable plugin discovery in this private registry: [argument parsing](../../common/arg.cpp#L230) can
[load modules](../../ggml/src/ggml-backend-reg.cpp#L1521) after link inspection. Reject injected module
paths and unexpected registries. Audit dependencies, symbols and actual loaded modules before model
initialization and at exit. Refuse a second SYCL implementation or missing CPU/SYCL registration.
If the private closure cannot be demonstrated, stop rather than modify the shipping backend.

### Treatment and memory

Both roles require `GGML_SYCL_F16_DOT4=tiled`, `GGML_SYCL_F16_SRC1_PLANE` unset, normal shape and
layout checks, and the unmodified [walk](../../ggml/src/ggml-sycl/ggml-sycl.cpp#L126737). In the
[direct execution branch](../../ggml/src/ggml-sycl/ggml-sycl.cpp#L70165), after ordinary admission
but **before** computing `elems`, the serial role changes `batch` from 2,048 to 1 only for the exact
[PLE weight](../../src/llama-arch.cpp#L780) `blk.1.ple_conv1d.weight` on the approved shards. Bind to
the actual loaded weight and model owner, not just a tensor name. Require layer list `[1]`, default
precision, contiguous AOS F16 `[4,1,8192,1]`, F32 `[4,T,8192,1]` and F32 output `[1,T,8192,1]`,
`T` in the measured sequence `512,512,512,230`. Check the actual phase; exclude warmup. Any unexpected
measured PLE shape or route invalidates the diagnostic. Never select by token count alone.

Use the existing conversion and GEMM loop for both. For width `B`, use `first = 0,B,...,8192-B`;
weight, activation and output offsets in elements are `4*first`, `4*T*first`, `T*first` respectively.
For `B=1` the descriptor matches [`row_gemm(1,T,4,ldc=1)`](../../ggml/src/ggml-sycl/gemm.hpp#L609):
F16/F16 to F32, strides `(1,4,4)` and `(1,4,4*T)`, both batch counts 1, same build math mode. This
is a legacy-math comparator, not the complete legacy dispatcher. oneDNN may choose a different
reduction for a different batch width; bit equality is a test, not an assumption.

| Measured prompt | GEMMs per call | GEMMs in four calls | src1 bytes at T=512 / 230 |
| --- | ---: | ---: | ---: |
| Serial reference | 8,192 | 32,768 | 4,096 / 2,048 |
| Tiled replay | 4 | 16 | 8,388,608 / 3,768,320 |

These are [256-byte rounded](../../ggml/src/ggml-sycl/zone-sizing.cpp#L720) requests, not additional
allocations. Use checked `round_up(2*4*T*B,256)`; the serial tail is 1,840 B before rounding. Both
walks still price the tiled geometry. Refuse an owner plan other than 8 MiB, any demand or holding
above it, short capacity at use, replacement, spill, extra allocation or in-op growth. Guard **before**
`ensure_buffer` and at acquisition, then reconcile the final ledger. Do not use the global walk-limit
hook: it also affects src0. Account separately for oneDNN scratch and all other owners; no borrowing.

Keep the same in-order queue, ready dependencies, conversion precision, pins, retention ticket and
last-reader event. No new per-op host wait. Reject any preflight or execute decline as qualification
failure even if normal dispatch can fall through. After a partial write preserve the existing error
and cleanup path; no restart. Unexpected recording, fallback, missing output or asynchronous failure
invalidates the whole process, including any manifest already written.

### Execution evidence

In the private build collect bounded host records, not a device allocation or an event per channel.
Arm the measured phase after warmup. Tag the single logical prompt call, then each of the 127 decode
calls around [`llama_process`](../../tests/test-fixed-prefix.cpp#L261). Within the prompt, number PLE
occurrences by observed order and match to actual ubatches. Record capture, role, model/context, device,
queue, graph sequence, weight, shape, plan, capacity and aligned requests. A graph sequence is local to
its context, not a global ubatch or a cross-process ID. Exclude unrelated graph splits and reject any
ambiguous owner or extra PLE occurrence.

Advance a per-call `next_first` only on a **non-query returned execute event** after checking actual
width and offsets. A duplicate, gap, wrong descriptor or reversal permanently fails the witness, even
if the total is correct. Require `next_first == 8192`, the exact count above and successful `finish`.
Keep warmup and TG separate; observe the same unchanged `T=1, B=8192` path in both roles for every
decode. The existing `[SYCL-Q4R-DOT4]` rows omit TG and only prove submission. Do not equate them,
queries, or aggregate profiler counts with completion.

Mark each submitted prefix complete only at a covering **existing** successful backend synchronization
on that context and stream, after the [async failure check](../../ggml/src/ggml-sycl/ggml-sycl.cpp#L110578).
Require proof of coverage for a deferred event or wait for a covering stream drain already in the path;
otherwise reject. A return from a void synchronize is not a success receipt. Require the downstream
capture, no late failure through teardown, both exit codes and the external guard before accepting.

## Two independent decisions, not a launch script

1. **Freeze before either request.** Reuse the [grouped contract](../backend/fixed-prefix.md#historical-b70-grouped-control-ra16)
   and [Q4R controls](2026-12-19-qwen4-b70-residency.md#goal-and-recommendation), overriding DOT4 as
   above. Set `LLAMA_KV_ROWS_DISABLE=1`, `LLAMA_QWEN4_PLE_IM2COL=1`, `GGML_SYCL_Q4R_PLACEMENT=1`,
   `GGML_SYCL_DISABLE_GRAPH=1`, `LLAMA_GRAPH_REUSE_DISABLE=1` identically. Require direct execution
   and zero recordings/replays, not just the flags. No external tracing. Pin identical binary and
   library hashes, two ordered shards, prompt bytes and IDs, B70, driver, cache policy, instrumentation,
   seed 42, greedy, warmup, 4/16 threads, batch 2,048, ubatch 512, native 1,048,576 context, 40 layers,
   256 experts, eight ranks, vocabulary 248,320. No swap, spread, forced offload or shorter context.
2. **Reference after the host and model-free checks pass.** Run one fresh greedy `layers` capture, `replay=false`. Require
   1,766 prompt tokens and 128 predictions, no early EOG. Validate each step against the saved plain
   history before admitting the next: compare the lowest-ID argmax and raw vocabulary prefix of each
   traced row, not whole traced files against plain. The 127,139,840 projected bytes must match the
   [historical digest](../backend/fixed-prefix.md#historical-b70-grouped-control-ra16) and verified
   `wallref` bytes; compare target IDs and prompt to `ra16`. Use the archived 16-thread settings for
   identity, not `wallref`'s 4-thread manifest. The plain archive has no routes. Never relabel it.
   Validate and archive all evidence after teardown. Get an independent offline review of the receipt.
3. **Replay after that review and a fresh preflight pass.** With a fresh process and custody, read the genuine
   reference, `replay=true`. Feed its 127 preceding greedy IDs, never candidate IDs. Because the
   reference was checked against history, this forces the same history without changing the v1
   manifest contract. Verify the replay's own predictions and projected logits independently.
   Stop on the first mismatch and retain partial evidence as failed, not a valid shortened capture.
4. **Both arms independently** must demonstrate unchanged final expert identities across all 30,720
   role records, 6,604 complete device triplets, 68 slots, ten host KV layers, matching compute
   reservations, ring decisions, backing safety and scratch accounting. Compare full placements,
   not just counts. Reject unobserved drift or CPU substitution. Keep private raw evidence and hash
   the six existing `evidence.json` fields independently per arm. In a separate receipt bind role,
   run ID, reference digest (replay only), manifests, binary outputs, actual submissions, completion,
   placement sources and guard logs. Recompute from raw files. Reject self-pairs, role swaps, missing
   records, reused receipts, changed binaries or differences outside the predeclared treatment.
5. **Offline acceptance.** Validate the reference on its own before seeking replay. Require prompt
   routes in position/layer/rank order, distinct valid IDs, identical crop masks, all `-1` only for
   eligible layer-39 rows away from logical batch ends, prompt tail equal to step zero, and 127 fresh
   complete ordered decode witnesses. Require finite exact residuals at captured positions, not a
   claim about unobserved prefill residuals. Run `python3 scripts/compare-fixed-prefix.py "$REF" "$OUT" --qualify layers`,
   `cmp "$REF/rows.bin" "$OUT/rows.bin"` and `cmp "$REF/prompt-routes.bin" "$OUT/prompt-routes.bin"`.
   Require exit zero including signed zeros. The comparator alone does not verify provenance,
   engagement, or the historical projection.

For any later device work the lead follows the [execution gates](2026-12-19-qwen4-b70-residency.md)
under fresh global GPU custody, normal pre/postflight, backing checks and `bench-guard` for each
payload. Require recovery, VALID and no skip, fault, reset or throttle. The protocol has no retry edge.

## Before loading the model

- **Host prerequisites:** both `9hqy` and `dgc3` must pass. For the link proof, build the private closure and ordinary controls. Run
  `python3 tests/test-sycl-private-carrier-linkage.py "$PRIVATE_BINARY"`, inspect the complete link
  and runtime registry, and prove a deliberately mixed closure fails. Verify no private seam or runtime
  option in the ordinary backend. Do not put model loads in the automated suite.
- **Host tests:** extend `tests/test-sycl-f16-src1-plane.py` with actual admission and execution
  selection, 128/129/230/512/513 boundaries, wrong owners, decoy names, failures, short capacity,
  recording, stale receipts and uncovered drains. Extend `tests/test-fixed-prefix.py` with fixture
  mutations for swapped roles, two replays, stale routes, wrong crop, early EOG, signed zero, changed
  placement with identical totals, and forged or incomplete evidence. Require every negative to fail
  for the intended reason. From the isolated worktree with the corresponding build directory:

  ```sh
  python3 -m pytest -q tests/test-sycl-f16-src1-plane.py tests/test-fixed-prefix.py
  ctest --test-dir "$BUILD" -j1 -R '^test-fixed-prefix-routes$' --no-tests=error --output-on-failure
  ```

- **Model-free only, separately guarded:** adapt the private fixture to compare actual one-channel
  and tiled executions on identical adversarial inputs at 512 and 230, including half-rounding,
  exact output, pointer rebinding, first/late refusal and unchanged decode. Use a separate fixture
  binding, never broaden live weight matching. Check the budget and no driver failure. The old
  `--check-ple` compared tiled with capture, not this new control. Failure stops the proposal.

Rollback is to omit the private diagnostic, not enable a 32 MiB control or change production defaults.
Even a successful pair leaves the separate plain, deeper-context, graph and performance gates in place.
