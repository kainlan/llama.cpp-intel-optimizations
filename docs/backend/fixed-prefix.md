# Fixed-prefix Qwen diagnosis (9ob1, yky5)

Use `test-fixed-prefix` for a **new, authorized diagnostic**, not a benchmark or a rerun of
[the placement survey](data/qwen38-matched-1ab0542510.md). The probe loads one model once.
It tokenizes the raw prompt like non-conversation completion, takes the lowest-ID raw FP32
argmax (no sampler, penalties, grammar or text round trip), and records through EOG or cap.
A replay validates the prompt IDs and effective settings, then feeds exactly the reference
IDs one at a time, even after a different prediction or early candidate EOG. It never feeds
terminal EOG. A later step is conditional on the reference history, not free generation.
This cannot recover the original run's logits, prove ordinary completion parity or qualify speed.

## Lead only: one arm per invocation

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
arms; inspect it, require valid logs/exit, and obtain authorization for the distinct replay
before invoking it. Use no other overrides.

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

Exit 0: numerically equal observed values (signed zeros compare equal). 1: observed drift,
not necessarily a greedy flip. 2: invalid or unmatched evidence. Do not score divergence or
weaken acceptance for near ties. Read `first_flip` and that step's two ranked IDs, logits,
margins and full-vocab max/RMS delta. Step 0 predicts the first continuation; `position` is
the zero-based **last input** position. `first_layer_delta` and `first_route_delta` are the
first differing observed step/layer (zero-based), not a causal attribution. Each step reports
its earliest differing residual and ranked route. Residuals cover only the final token of
prefill and each decode position. Prompt route IDs cover earlier positions too, not host/device
execution or expert weights. Null with `layers_observed=false` means unavailable.

`manifest.json` v1 contains the settings, exact prompt, EOG set, target and greedy IDs.
`rows.bin` is little-endian, one row per prediction: `vocab` float32 logits followed for
each traced layer by `width` float32 `l_last` residuals and `used` int32 `ffn_moe_topk` IDs.
Budget `4 * (cap * (vocab + layers * (width + used)) + prompt_length * layers * used)` bytes per arm. Treat captures as prompt
and model data. Paths are checked, not shard hashes: verify these and all unrecorded flags
separately. No third-party math package is needed. Offline gate: `python3 -m pytest -q tests/test-fixed-prefix.py`.
