# Fixed-prefix Qwen diagnosis (9ob1, yky5)

Use `test-fixed-prefix` for a **new diagnostic**, not a benchmark or a rerun of
[the placement survey](data/qwen38-matched-1ab0542510.md). The probe loads one model once.
It tokenizes the raw prompt like non-conversation completion, takes the lowest-ID raw FP32
argmax (no sampler, penalties, grammar or text round trip), and records through EOG or cap.
A replay validates the prompt IDs and effective settings, then feeds exactly the reference
IDs one at a time, even after a different prediction or early candidate EOG. It never feeds
terminal EOG. A later step is conditional on the reference history, not free generation.
This cannot recover the original run's logits, prove ordinary completion parity or qualify speed.

## Lead only: one arm per invocation

The lead session runs hardware tests without asking the user for permission. Before each arm,
check [the repository safety rules](../../CLAUDE.md#running-tests) and the evidence below.
Proceed when they pass. A failed check blocks that run; a prior pass never replaces a fresh check.

Build `./scripts/sycl-build.sh test-fixed-prefix` per the repository build protocol. Use a clean
shell, source `/opt/intel/oneapi/setvars.sh --force`, and follow the full
[measurement contract](../plans/2026-12-17-sycl-qwen-placement-review.md#measurement-contract).
Check `uptime`, competing processes, driver/PCI mapping, kernel and disk space first. Save the
revision, binary and fixture hashes, all-shard identity, environment and placement logs. Match
threads, cache state, warmup, batch, context and tracing. Stop on any discrepancy. Never loop,
repeat a GPU load of a test, or run B50 Qwen3.8. Pick **one** mode for both arms:

- `plain`: full-vocabulary logits without an eval callback. No layer or route evidence.
- `layers`: qwen4exp MoE only. The scheduler splits and synchronizes graphs at callbacks;
  this can change fusion, replay and routing execution. Compare only like instrumentation.
  Use for localization, not proof of the uninstrumented path. Missing evidence is an error.
  In addition to the prediction rows, `prompt-routes.bin` stores little-endian int32 expert IDs in
  [input position, layer, rank] order. Every row has `used` entries. The final layer may have no
  requested output on earlier prompt positions: its entire row is then -1, **not** a route.
  Each logical batch's final position requires a route, even before the end of the prompt.
  The comparator reports the first differing prompt route and checks the last position against step 0.
  Both inputs must have this file or neither (legacy captures). Don't count the last position twice.
  Each subsequent decode call must deliver one top-k row for every layer, in layer order. A second
  layer-zero callback cannot restart a step. Missing, duplicate, stale or multirow evidence fails capture.
- `prefill`: like `layers`, plus `prefill.bin`, little-endian FP32 in [layer, position, width]
  order for the first micro-batch. Excludes the final layer because it can be cropped away.
  Requires `prefill_rows = min(ubatch, prompt length)` and a complete prompt-route history.
  `first_prefill_delta` reports the earliest differing layer, the first position there and the
  number of changed rows in that layer. `first_prefill_rank_delta` and `first_prefill_set_delta`
  use the same layer-first order for ranked IDs and unordered membership, respectively. The
  whole-prompt `first_prompt_route_delta` remains position-first for compatibility.
  Use this when a shorter CPU tail would otherwise replace the streamed batch's residuals.
  Check the executor trace for actual staging; the callback can change split visibility.

The manifest records `startup_us` from initialization to the start of prefill and cumulative
`elapsed_us` from prefill through each prediction's logits becoming available, using a steady host
clock. This includes earlier capture I/O and validation, not just model work. The first element
is time to first logits excluding startup. The comparator reports each arm under `timing_us` (null for
legacy captures), including cumulative times at 32/128/512 predictions when available. Excluding
prefill and the first four decode intervals, it reports count, median and p95 (sorted index
`floor(0.95 * count)`); an empty sample has null percentiles. These are diagnostics even on
divergent captures, not a speed comparison. Keep them separate from untraced benchmarks.

`LLAMA_FIXED_PREFIX_QUEUED_STEP=1` checks the teardown. After the rows and the manifest are written, the probe
submits the last target as one more step and frees the context without reading its logits. The log then has
`one queued step left at teardown`. The files are the same with and without it. Exit 0 and a clean kernel log are
the pass.

New manifests also include `prefill_steady_us`, a **process-local** anchor. For a single-device
diagnostic, run `scripts/parse-sycl-profile-ledger.py --fixed-prefix OUT/manifest.json RAW.json`
with raw kernel profile JSON from that very invocation. The parser checks whole-file sample counts,
then selects host intervals within prefill through first logits. It reports missing anchors,
boundary crossings and failed timestamps. Host spans, host submissions and device events are
separate interval unions; do not add them or subtract device timestamps from host timestamps.
A query failure is not zero device work. This report does not establish wall coverage or parity.

In Bash, initialize `Q38`, `Q4` and `D` as in the linked contract. Create one fresh
`RUN=$(codescout scratch new measure --owner lead --name fixed-prefix)` per diagnostic pair.
Choose the reference or replay assignment below independently. Retain the reference between
arms. Validate the reference, logs and exit status before running the distinct replay.
Use no other overrides.

```bash
# 9ob1: B70 default vs spread only; expected 4065 input, ctx 262144, batch 2048 / auto 512.
MODEL=$Q38 CARD=0 N=640 MODE=layers
unset GGML_SYCL_MOE_SPREAD_PLACEMENT GGML_SYCL_MOE_SWAP
OUT=$RUN/default REF=-
# For the distinct spread arm instead:
# export GGML_SYCL_MOE_SPREAD_PLACEMENT=1
# OUT=$RUN/spread REF=$RUN/default
```

For **yky5** use the following pair **instead**. This is a same-mode cross-card test, not a
comparison against either historical stdout hash (B70 was traced and contended). Use the
same `deep-prompt.txt`, binary, shard set and flags on both cards. Select `plain` to avoid
callback-induced graph changes when checking cross-card logits, or choose `layers` for
both up front if localization is the objective. Do not switch modes between cards or rerun.

```bash
# Qwen4 v1.2 Q8_0: expected 4065 input, ctx 1048576, batch 2048 / auto 512.
MODEL=$Q4 N=64 MODE=plain
unset GGML_SYCL_MOE_SPREAD_PLACEMENT GGML_SYCL_MOE_SWAP GGML_SYCL_OP_TIMEOUT_MS
CARD=0 OUT=$RUN/b70 REF=-
# For the distinct B50 replay instead:
# CARD=1 OUT=$RUN/b50 REF=$RUN/b70
```

Compare prefill shape and host/KV demotions in the logs; record any differences. Even an
exact match qualifies only this fixed-history probe. Neither earlier timing becomes valid.

Run the following **once** for the chosen arm. Monitor backing throughout in another terminal
(`watch -n 1 -x bash -c 'source scripts/sycl-host-backing.sh; sycl_gpu_host_backing_gib'`); stop above ~100 GiB. Require backing below 30 GiB under lock before device access,
respect stricter guard refusals, and escalate if not settled within ten minutes. On interruption
ensure the child has exited before releasing the lock. Stop on fault, reset, refusal or SUSPECT.

```bash
(
  source scripts/sycl-lock.sh && source scripts/sycl-host-backing.sh || exit 1
  lock=/Apps/llama.cpp/GPU.lock holder="prefix-$BASHPID-$(date +%s)"
  sycl_lock_take "$lock" "$holder" 1 || exit 1
  trap 'sycl_lock_release "$lock" "$holder" || exit 1' EXIT
  kb=$(sycl_gpu_host_backing_kb) || exit 1
  echo "pre: $kb KiB"; (( kb < 30*1024*1024 )) || exit 1
  export ONEAPI_DEVICE_SELECTOR="level_zero:${CARD:?}"
  bash scripts/sycl-gpu-preflight.sh "$ONEAPI_DEVICE_SELECTOR" || exit 1
  [[ $CARD != 0 ]] || export GGML_SYCL_OP_TIMEOUT_MS=180000
  rc=0
  bash scripts/bench-guard.sh --log "${OUT:?}.log" --budget 1800 -- \
    ./build/bin/test-fixed-prefix "$OUT" "${REF:?}" "${MODE:?}" -m "${MODEL:?}" \
    -f "${D:?}/deep-prompt.txt" -n "${N:?}" --seed 42 --temp 0 -no-cnv --no-display-prompt || rc=$?
  sleep 5; sycl_gpu_host_backing_gib || exit 1
  bash scripts/sycl-gpu-preflight.sh "$ONEAPI_DEVICE_SELECTOR" || exit 1
  sycl_lock_holder_is "$lock" "$holder" || exit 1
  exit "$rc"
)
```

Require inner and outer rc 0, guard VALID and clean pre/post checks; verify actual width,
placement/slot counts, ring decisions and no unrequested swap. Archive the successful
captures before scratch cleanup. Compare **offline** after the replay:

```bash
python3 scripts/compare-fixed-prefix.py "$REF" "$OUT" > "$OUT.compare.json"
```

By default, exit 0: numerically equal observed values (signed zeros compare equal). 1: observed drift,
not necessarily a greedy flip. 2: invalid or unmatched evidence. Do not score divergence or
weaken acceptance for near ties. Read `first_flip` and that step's two ranked IDs, logits,
margins and full-vocab max/RMS delta. Step 0 predicts the first continuation; `position` is
the zero-based **last input** position. `first_layer_delta` and `first_route_delta` are the
first differing observed step/layer (zero-based), not a causal attribution. Each step reports
its earliest differing residual and ranked route. Residuals cover only the final token of
prefill and each decode position. Prompt route IDs cover earlier positions too, not host/device
execution or expert weights. Null with `layers_observed=false` means unavailable.

## Strict same-placement checks (`Q4R A0`)

For a new matched pair, archive an `evidence.json` alongside each `manifest.json`.
The capture binary does not create this sidecar. The measurement owner records these
six fields from the run artifacts, not from the other arm. Use lowercase hexadecimal
SHA-256 digests of the following inputs; keep the inputs for independent review:

| Field | Input |
| --- | --- |
| `manifest` | This arm's exact `manifest.json` bytes (the two manifests normally differ). |
| `prompt` | Original prompt file bytes, in addition to the token comparison. |
| `shards` | Nonempty JSON array of individual GGUF digests in shard order. |
| `build` | Sorted digest list of the executable and loaded libraries, by basename, without absolute paths. |
| `placement` | Final per-layer expert IDs, KV tier, ring geometry, compute and scratch reservations, not an early provisional plan or just totals. |
| `instrumentation` | Card, driver, tracing, callbacks and profiler settings, excluding the predeclared treatment. |

For the last two fields hash canonical UTF-8 JSON (sorted keys, compact separators,
no newline). For `build` use one `digest`, two spaces, `basename`, LF per file.
The comparator checks digest format and agreement, not the truth of the submitted
measurements. Missing artifacts are a blocked comparison. Do not invent digests,
copy a sidecar or omit an expected placement change to get a match. Intentional
placement experiments require their own controls and are not same-placement evidence.

```bash
python3 scripts/compare-fixed-prefix.py "$REF" "$OUT" --qualify "$MODE"
cmp "$REF/rows.bin" "$OUT/rows.bin"
```

`--qualify` checks the requested mode and requires byte equality of every observed
binary (`exact_files`), including signed zeros. Byte drift exits 1 even if the numeric
deltas are zero. Missing or unmatched evidence exits 2. `layers` and `prefill` require
both prompt route histories. `plain` checks logits but **cannot certify routes**;
collect separate matched route evidence. None of these checks qualifies speed.

### Model-free Q4R prerequisite (`hgx4`)

`test-q4r-dot4-device` is a manual Linux target, not a CTest or benchmark.
It does **not** load Qwen. The existing `test-sycl-f16-dot4 --check-ple` checks a different control
(`capture` versus `tiled`). Here the same private binary must run in two fresh, separately guarded
B70 processes. Each needs lead supervision, global `GPU.lock`, normal pre/postflight, the backing
monitor and a VALID bench guard per [host safety](sycl-host-safety.md). No recovery override,
automatic second arm, retry, or model launch. Stop on any discrepancy, including a skip.

- First arm: `--write-serial REF/ref.bin`, an exclusive new file in the serial evidence directory.
  Review and independently pin its receipt **before** considering `--check-tiled REF/ref.bin` in
  a different evidence directory. Use canonical absolute paths. Do not overwrite a failed reference.
- Both use exactly the checker's `PROBE_ENV`: B70 `level_zero:0`, Sysman on, graphs off,
  DOT4 `tiled`, placement and zero-allocation tracing on. Leave src1 plane sizing, profiling,
  module overrides and loader injection unset. Check the linkage audit and actual loaded modules.
- Both price 2,048 channels for PP, largest graph first. With no model plan the src1 holding must
  reach 8 MiB once, with no growth in an op. Serial converts one channel per GEMM; tiled uses 2,048.
  At 512 and 230 tokens, run five changing inputs per binding, then repeat with new pointers and
  negated weights while the first allocation is live. On each original PP binding the first-execute
  refusal must fall through before any write; the second-execute refusal must fail after one returned
  event, with no partial readback. The next graph must succeed. Decode uses one 8,192-channel GEMM
  on both bindings. The 30 graphs produce 28 complete F32 outputs (219,152,384 bytes). Require exact
  bytes, including signed zero, and clean queue drains and teardown. PP trace counts are 131,074
  serial or 66 tiled, including the two partial prefixes, **not** the fallback GEMMs.

For **offline** review use `python3 scripts/check-q4r-receipt.py --probe --reference "$REF"`
with `--reference-sha "$REVIEWED_REFERENCE_SHA"`; add `--replay "$OUT" --replay-sha "$REVIEWED_REPLAY_SHA"`
only with real second-arm evidence. Use the sidecar and build formats below with `trace` set to
`dot4`, `role` set to the literal arm flag and `files` covering `guard`, `stderr`, `inner.rc`,
`outer.rc`, `env`, `hashes` and `ref.bin` (the same serial file for both). The guard command is
`python3 -B …/monitor.py ARM_DIR …/test-q4r-dot4-device ROLE REF/ref.bin`; here the monitor takes
**the arm directory itself**. Preserve stdout between the guard header and monitor peak line.
A serial-only pass checks a candidate reference, not equality. Neither result establishes model
placement, expert routes, 1M-context behavior or speed.

### Private Q4R carrier and offline review

The [isolated DOT4 control](../plans/2026-12-20-q4r-isolated-dot4-control.md) is a correctness
experiment, **not a benchmark**. The manual Linux `test-q4r-fixed-prefix`
target embeds a private SYCL backend. It takes six positional arguments: a fresh absolute output
directory, `-` or an independently reviewed reference directory, `serial-reference` or `tiled-replay`,
the grouped manifest, the plain wallref rows and the prompt file. It fixes `layers` mode and the
common arguments internally. Unlike the ordinary CLI it rejects a changed historical prediction or
logit row before proceeding. On drift it reports the zero-based step, expected and actual greedy IDs,
and the first differing vocabulary index and FP32 bit patterns (or `logits=equal` for ID-only drift).
The failed row is not written. `dot4.json` is written only after context and model destruction, the
backend shutdown and final failure-latch check. A manifest without that file is not a valid arm.
Run each arm in a fresh process after its own checks. No automated retries.

**Split policy (`llama.cpp-26jm`).** The carrier's eval callback slices every split, and the carrier runs
with graphs off, so without help every piece would run direct and fused. The plain run fused a keyed
split only on the first sight of its key and walked it node by node once it recorded. After the warmup
the carrier arms [`q4r-split-policy.hpp`](../../ggml/src/ggml-sycl/tests/q4r-split-policy.hpp): the
backend registers each whole split from `graph_optimize`, takes the plain slot key on it at its first
piece, and runs all its pieces fused or node by node as the plain state machine says. Prompt steps are
never changed. A lost or unfinished split, a changed node list, a cut between two fusable nodes, a
per-node decision the direct path did not run, or step counters other than the archived plain profile
(41 warmups at step 1, 41 records at step 2, ten of each at steps 27 and 28, 41 keyed calls per decode
step) stop the capture; stderr carries one `[Q4R-SPLIT-POLICY]` line per step. The node walk runs
without a command-graph recording, so ops that branch on the recording state are not covered by any
offline check: `test-q4r-split-policy-device` (one guarded B70 process, graphs on, no arguments)
compares a sliced split under the policy with the same split warmed, recorded and replayed through the
plain keyed slot, bit for bit, with an unpolicied sliced arm as the control. Host test:
`test-q4r-split-policy`; offline check against the archive: `qwen4-b70-drift.py`.

Offline (no model or device), `test-q4r-history` takes only the last three files. The Python gates
are cumulative: `scripts/check-q4r-projection.py` checks history and traced data, while
`scripts/check-q4r-receipt.py` also checks the private witness, plan, raw prompt submissions,
executor summary, scratch and guard. The live log must start its DOT4 records with the two-token
warmup (graph 1, 8,192 channels, 131,072 bytes, not recording). This runs before witness binding:
it is neither a prompt tile nor one of the 131 traced calls. The logger writes a line's prefix and its
message separately, so a record can land between them (`1.35.399.430 W [SYCL-Q4R-PLAN] ...`). The
checker gives that one prefix back to the next line that is not a record, which must have none of its
own, and refuses every other text before a record. Never edit the log. The test prints nothing to
stdout, so the guard must hold no line between its header and the monitor peak line, with one exception:
a single UCX `inotify_add_watch(/run/user/N/ucx) failed: No space left on device` line, which means the
host has no inotify watches left. Run the latter checker first for the reference alone:

```bash
python3 scripts/check-q4r-receipt.py --ra16 "$RA16_JSON" --wallref "$PLAIN_ROWS" \
    --reference "$REF" --reference-sha "$REVIEWED_REFERENCE_SHA"
```

Only after an independent replay, add `--replay "$OUT" --replay-sha "$REVIEWED_REPLAY_SHA"`.
The SHA arguments are **external pins** for the respective `receipt.json` bytes. Hashing an
untrusted receipt at comparison time does not establish provenance. Retain the original canonical
capture paths: moving or renaming a directory invalidates the path binding. Each sidecar is an
object with exactly `capture` (that absolute path), `role`, `reference` (null for serial, reviewed
reference receipt SHA for replay), and `files` (basename to SHA-256 for each file in the checker's
`FILES`). The measurement owner must preserve the monitor's unmodified `stderr`, `guard`, `inner.rc`
and `outer.rc` beside the capture, and supply `hashes`, `env`, and the usual six-field `evidence.json`.

- `hashes` is the sorted build digest list above. `env` is canonical JSON containing `card` (PCI BDF),
  `driver` (exact version string), `trace` (`layers`), `profiler` (false), and `environment` (sorted
  `NAME=value` entries as in the checker's `ENV`). Hash the actual inventory and settings, not the template.
- Placement is canonical JSON with `host_kv_layers` and `plan`, the sorted list of all raw plan
  payloads without `[SYCL-Q4R-PLAN] `, including duplicates. After matching both frames to the
  witness, normalize `model/load/slot/generation` to `1/1/0/1`. Both frames must match the full
  expected geometry, not just the resident count. The checker reconstructs this digest independently.
- Review actual loaded modules, driver, shard bytes, monitor identity, pre/postflight, backing recovery,
  kernel errors and guard custody independently. The checker cannot authenticate a producer or prove
  the absence of unlogged failures. It requires the `python3 -B …/monitor.py` guard format, with the
  parent of the capture as the monitor directory. It does not execute commands from the evidence.

### Historical B70 grouped control (`ra16`)

[Grouped result](data/qwen-tp42-qualification.md#reuse-host-q8-row-tiles-ra16),
Qwen4-35B-A3B-Unbound v1.2 Q8_0, two shards, `code-2k.txt`, plain,
`-n 128 --seed 42 --temp 0 -no-cnv --no-display-prompt -t 4 -tb 16`, no `-c`,
1,766 prompt tokens, context 1,048,576, batch 2,048, ubatch 512. B70 only,
`ZES_ENABLE_SYSMAN=1`, `GGML_SYCL_OP_TIMEOUT_MS=180000`, `LLAMA_GRAPH_RESULT_DEBUG=0`,
`GGML_SYCL_MOE_PP_Q8_0_HYBRID=1`, `GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1`,
`GGML_SYCL_F16_DOT4=capture`, `GGML_SYCL_CPU_Q8_ROW_GROUPS=1`, `GGML_CPU_FA_F16_ROWS=1`,
`LLAMA_QWEN4_PLE_OVERLAP=1`. No CPU Q8 DOT4, spread or swap.

Archived SHA-256 values from `tp42-ra16/logs/grouped.{run,hashes}`:

```text
30a9430524da628c979d9a8d2b03d18625e420901af116ea89e630e040b606c6  code-2k.txt
7c63ba94f80744b3905b90f065caac117389527b7d4b8068a09f4818a0b01fdf  rows.bin
760ff730df508f1e44b574acb6f1e0964fe54b5dd1d7f32f4fcccc48db0560df  test-fixed-prefix
13f082cb477e51e031804953620cefe7a52fa2b4d8638b81ddbcf1ad700d2c8e  libggml-sycl.so
2fad32cff56235834a48d8fa2278f9893f90e259794ba1b830befb96db04f8b8  libggml-cpu.so
24d535ef305b10a41b975ab38f6246ccb998ee559bb905cf916fc2e2bbbeca55  libggml-base.so
8a47c5506036fa43aef66d37952a1858294cde4eee4e984686c070186abc59df  libllama.so
```

These historical hashes are not a complete sidecar or a new reference run.

### Reconstructing the grouped graph after the QSA and PLE changes

The historical environment alone no longer selects the historical graph. In the
[Q4R diagnostic](data/qwen4-b70-roofline.md#guarded-diagnostics-not-speed-results),
`LLAMA_KV_ROWS_DISABLE=1` restored dense QSA masks and the expert cutoff. It did
not restore the logits. Adding `LLAMA_QWEN4_PLE_IM2COL=1` selected the existing
im2col + matmul PLE path before measurement and allocation, avoiding the CPU
direct depthwise convolution. Only the literal `1` opts in for Qwen4Exp with a
PLE convolution. The K/V row switch tests presence, not value. **Unset both**
for rollback; do not infer support for a new default. The im2col arm grew the
F16 activation scratch beyond its planned size (`llama.cpp-woon`).

## Qwen4 transfer and resident projection diagnostics

For a predeclared **plain** B70 Qwen4 Q8_0 diagnostic, set `GGML_SYCL_MOE_IDS_COPY_TRACE=5`
and `GGML_SYCL_MEMCPY_SITE_CENSUS=1` before startup. Keep the entire stderr stream, including
warmup, worker records and the final cumulative site table. This is high-volume instrumentation,
not a throughput arm. Do not repeat a load to collect a missing artifact.

```sh
python3 scripts/parse-sycl-sched-census.py RUN.stderr --transfers OUT/manifest.json --placement baseline > transfer.json
python3 scripts/parse-sycl-profile-ledger.py --fixed-prefix --resident-soa --ids-log RUN.stderr OUT/manifest.json RAW.json
```

In the first command, use `baseline` only to establish the control. For a matched candidate,
pass the control's `placement` digest instead. This checks observed split and request placement,
not the underlying expert or KV allocation plan; retain the separate A0 evidence. The ledger
assumes 40 layers and eight int32 IDs per token. A copy of a view counts only when backed by a
resolved leg. A reused snapshot is not another DMA. A worker's `ready_upper_ns` includes all job
inputs. Host waits are interval unions, not device time. Outside-split waits and unmatched bytes
are separate; no observed copy waits in a graph means insufficient evidence, not zero cost.

For the transfer join, use `--fixed-prefix --transfer-log RUN.stderr --placement DIGEST`
with the manifest and raw JSON. `graph_safe_labels` covers the entire profiler file,
not just timed steps. A `graph_recording=0` return label must have one matching
mem-ops event by device, size, node and all device stamps. Only the latter counts
as a copy. Unplaced `graph_recording=1` labels are not replay counts or timings;
the total stays unknown. Do not enable copy-queue profiling to fill missing BCS
stamps on this card.

The second command also requires raw kernel profile JSON with profiling timestamps from that
invocation. It brackets resident prompt projections from one gate refresh end to the next.
`coverage_status` describes observed, explicitly tagged batched SOA launches only. Reject
`unknown` for scoring. The oneDNN completion event need not cover the GEMM itself:
`gemm_service_ns` stays null. Neither unattributed time nor a shorter host submission proves a win.

## Capture format

`manifest.json` v1 contains the settings, exact prompt, EOG set, target and greedy IDs.
`rows.bin` is little-endian, one row per prediction: `vocab` float32 logits followed for
each traced layer by `width` float32 `l_last` residuals and `used` int32 `ffn_moe_topk` IDs.
Budget `4 * (cap * (vocab + layers * (width + used)) + prompt_length * layers * used)` bytes per arm. Treat captures as prompt
and model data. Paths are checked, not shard hashes: verify these and all unrecorded flags
separately. No third-party math package is needed. Offline gate: `python3 -m pytest -q tests/test-fixed-prefix.py`.
