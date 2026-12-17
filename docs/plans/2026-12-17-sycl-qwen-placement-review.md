# Qwen4 and Qwen3.8 Flash Next on Intel Arc: what to optimize next

Planning review `llama.cpp-iqu9`, against `master` at `124ef342fa`, driver package 26.44.40734.11.
No policy changes or permission to enable experiments. Short IDs below are `llama.cpp-` issues.
The [first placement diagnostic](../backend/data/qwen-placement-1ab0542510.md) found no Qwen4 prompt
streaming despite budgeted ring space. It is not a speed comparison; the matched matrix remains open.

## Recommendation

Keep the default contexts. First **measure the cost of where work runs**, then change placement only if the
saving exceeds the cost of moving data. Independently fix the Qwen4 host reservation estimate and test lazy
physical commitment. These are different outcomes: fewer locked pages can improve load time and coexistence
without saving a microsecond per generated token.

| Model and primary vehicle | First decision | What would change the decision? |
| --- | --- | --- |
| Qwen4-35B-A3B-Unbound **v1.2 Q8_0**, 1,048,576, B70 then B50 | Keep CPU attention on host KV as control. Test shallow device attention, not an automatic switch. | If the speed difference survives matching expert placement, price device KV against the lost expert coverage. Otherwise leave the layers on host and profile the actual critical path. |
| Qwen3.8 Flash Next **exps-IQ4_NL**, 262,144, B70 | Compare layer-first, spread alone and spread plus swaps. Count how often a block still needs the CPU, not just expert hits. | If better coverage saves no wall time, stop moving experts. Separate mixed-block dispatch, device work between CPU jobs and token setup. B50 correctness comes before B50 tuning. |
| Both, prompt processing | Identify the executor and backing at the first and subsequent micro-batches, at the supported width. | If mapped experts lose the ring, address staging first. If the ring runs, optimize its measured bottleneck, not its advertised throughput. |

Two alternatives are worth keeping in reserve. **Kernel-first** is cheaper if an unchanged, well-fed device
kernel dominates; it cannot cure host splits, storage reads or copy churn. **Elastic KV first** promises more
usable VRAM, but introduces ownership, graph replay and state-restore risks before we know the return. Do not
make either the critical path. No new quant, context cap, peer access, iGPU or two-card placement policy.

## What changed since the original plans

- `fmcp` is still a goal, not a baseline. `7fmt` landed in `00e349b542`. The later Qwen4 comment is not a
  reason to reimplement it. `kv-room-cost.hpp:37-55,128-145,239-248` gives IQ4_NL the old GSQ-RCO **mix**
  rate of 22 GB/s; Q8_0 has no measurement. Without an override an unmeasured type makes the **default**
  room unpriced. An explicit context can use the fallback. Thus `-c 3328` changes both geometry and pricing.
  Check `[PLACEMENT] KV context room` and final runtime placement, not just the requested size.
- `c54c64acd8` stopped staging host KV with no SYCL reader (v1.1 B70 0.78 to 14.65 t/s). `39928adfb6`
  reserved host KV beside the pinned plan; it did not abolish host-pressure refusals. The separate v1.2 B70
  reading is 152.58 prompt / 14.73 decode, ten host attention layers, 4,493 prompt tokens. See
  [the KV scope](../design/sycl-kv-commits-with-fill.md). Do not combine weight versions into a speedup.
- `tx8e`, `vwmj`, `hgm4`, `o6mp` landed: swaps remain opt-in, profiling is not normally on, plan copies and
  deferred frees changed. `kyae` corrected its own premise: 3,651 cold evictions and 3,651 hot admits were
  **different** sets. The observed stall fell from 5.85 to 0.65 s after compaction. Recheck before optimizing.
  `fmcp`'s profile at `1b601f5d0b` attributed about 18.6 ms to gaps between jobs, 15 ms to host compute and
  13 ms to setup/tail. A gap is not proof of GPU idle time. `hjny` failed performance, `n8ok` is frozen;
  do not resume either branch from its tracker status. `f2c8` is not the IQ4_NL path: `2d67a00509` planned
  the MMID pool in RUNTIME and reported no such pool for this pack.
- [QD and QS](../backend/data/lazy-reclaim/baseline-d1c44d68e.md) measured 21.15 and 15.00 decode t/s,
  respectively, but 4,065 vs 349 prompt tokens, 301 vs 127 decode steps and different counters. Not a pair.
  `6uon`'s old side comparison freed 6,720 MiB and added 2,549 device triplets for 19.68 to 20.71 t/s
  (5.2%, below single-run B70 noise). This is evidence of capacity, not of a speed win.
- [November roadmap](2026-11-28-sycl-multi-track-perf-roadmap.md) Wave 1 merged at `ed597d4a0`;
  `3ebe2ceddc` removed the dequant pointer upload. Do not redo these. The auto ceiling and control check
  remain (`src/llama-auto-ubatch.h:65`, `moe-control-plan.cpp:390`). Keep `rlqm`/`p56t` behind the
  [width plan](2026-11-15-fmcp-width-moe-prompt-micro-batches-above-512-rows.md), `ve38`, sizing,
  quality and owner gates. Do not run the resetting `s7xy` test. [MTP results](../backend/qwen4exp-mtp-findings.md)
  are CPU-only; revisit only with a costed hybrid verify batch including draft memory and displaced experts.

## Measurement contract

Lead only, one GPU arm at a time. Before running, follow `CLAUDE.md` and the
[measurement protocol](../backend/sycl-perf-baselines.md): verify device mapping, driver, `uptime`, competing
processes and kernel health, source oneAPI, take global `GPU.lock` via `scripts/sycl-lock.sh`, check backing
via `scripts/sycl-host-backing.sh` below 30 GiB after locking and respect the guard's stricter refusal.
Before device access run `bash scripts/sycl-gpu-preflight.sh "level_zero:${CARD:?}"` under the lock; stop
on failure. A recent journal window and a VALID guard stamp do not exclude earlier resets on this boot.
Monitor throughout, stop above about 100 GiB, sample again after 5 s and release. No builders for host timing. Use
`scripts/bench-guard.sh`; require VALID, rc 0, no reset, correct tokens and actual path engagement. Stop on a
fault, unexpected refusal or SUSPECT. No loops or repeated GPU loads of a test. This survey is directional;
release requires interleaved paired evidence. Where older ABBA or width instructions require repeated loads,
obtain a compliant single-load protocol or explicit owner resolution first. Missing evidence means no flip.

The following is **one arm**, not a sweep. Run only after the above precautions. Set `LOG` to a fresh
`codescout scratch new measure` log path, `CARD` to 0 (B70) or 1 (B50), `MODEL` to one of the two first
shards below, `PROMPT` to a named fixture, and `N` to the specified output cap. Use a clean environment.

```bash
Q38=/models/Qwen3.8-Flash-Next-GGUF/exps-IQ4_NL/Qwen3.8-Flash-Next-exps-IQ4_NL-00001-of-00006.gguf
Q4=/models/Qwen4-35B-A3B-Unbound-GGUF-v1.2/Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf
D=docs/backend/data/lazy-reclaim
arm() {
    bash scripts/sycl-gpu-preflight.sh "level_zero:${CARD:?}" || return $?
    if [[ $CARD == 0 ]]; then local -x GGML_SYCL_OP_TIMEOUT_MS=180000; fi
    ONEAPI_DEVICE_SELECTOR="level_zero:${CARD:?}" bash scripts/bench-guard.sh --log "${LOG:?}" --budget 1800 -- \
        bash -c 'exec "$@" >"$0"' "$LOG.out" ./build/bin/llama-completion \
        -m "${MODEL:?}" -f "${PROMPT:?}" -n "${N:?}" --seed 42 --temp 0 -no-cnv --no-display-prompt "$@"
}
```

Save the revision, driver, model/fixture hashes, actual input/decoded counts and EOS, shape, auto width, host
budget, pinned/mapped split, slots/bytes by tier, final resident triplets, ring decisions, peak backing, cold
load, prompt t/s and inclusive decode ms/token. Keep same-day generated text apart from logs; compare matched
arms byte-for-byte, investigate divergence before scoring. Do not import an IQ3 exception into IQ4_NL or Q8_0.
The guard captures stderr in `LOG`; `LOG.out` holds stdout. Use a separate diagnostic arm with
`-v --log-timestamps` (`tools/completion/completion.cpp:697`, `n_remain`), never score it as untraced.
Report start, steady and tail separately where observed; mark unavailable fields unknown, never zero. Commit
fixture references, commands, summarized evidence and verdict under `docs/backend/data/` before cleaning scratch.

## Dependency graph and ownership

`iqu9 -> rq4e -> {kyae, qp3v, u38q, 6uon}` (reuse records, not reloads). Preserve the existing `cjbz` gate
on `qp3v`: verify the ring actually reserves the slots it claims. `073y` informs `u38q` and `6uon`.
`hfoy` gates only Qwen3.8 B50. In parallel: `iqu9 -> m23v -> vt17 -> gzr8 -> do5v`; `e2cg` precedes
host-plan acceptance. `6uon` is design only after evidence, with Qwen4 included only if `u38q` qualifies.
Other referenced tickets are existing downstream gates, not additional implementation assignments.

Paths below are relative to `ggml/src/ggml-sycl/` unless prefixed `src/`, `tests/` or `docs/`; `S` means
`ggml/src/ggml-sycl`. For future work use `codescout scratch new worktree --task <id> --owner <name> --branch <branch>`;
use `codescout scratch new tmp` for temporary inputs and `codescout scratch remove <path>` after review.
One writer per file, especially `ggml-sycl.cpp` and `unified-cache.cpp`. Build via `./scripts/sycl-build.sh`;
shared builds take `BUILD.lock`. For host gates below, in the matching built tree use:

```bash
host() {
    ONEAPI_DEVICE_SELECTOR=level_zero:0,1 ctest --test-dir build --no-tests=error -j 1 -R "^($1)$" --output-on-failure
}
```

### Evidence and correctness first

1. **rq4e (lead), Tier: mechanical.** Own the measurement record in `docs/backend/data/`; inputs
   `docs/backend/data/lazy-reclaim/baseline-d1c44d68e.md:43-58` and `unified-cache.hpp:3111`.
   RED: the old QD/QS rows cannot isolate placement. Gate: `MODEL=$Q38 PROMPT=$D/attrib-prompt.txt N=128 CARD=0 arm`.
   Compare default, `GGML_SYCL_MOE_SPREAD_PLACEMENT=1` alone, then also `GGML_SYCL_MOE_SWAP=1` at the same
   prompt and horizon. If placement engages, use `deep-prompt.txt` and `N=640` for the sustained comparison,
   reporting actual common token windows, not requested tokens. Include Q4 default with the deep fixture and
   `N=64` on each card. Reject unmatched backing, changed width or early termination as proof of causality.
2. **hfoy (lead), Tier: mechanical.** Diagnostic only. `ggml/src/ggml-cpu/ops.cpp:5434`,
   `src/models/qwen4exp.cpp:163`. RED: B50 f16 GET_ROWS asserted on the deep fixture at `9f4b7c0e3`.
   Gate: `GGML_SCHED_DEBUG=2 MODEL=$Q38 PROMPT=$D/deep-prompt.txt N=32 CARD=1 arm -lv 5`.
   Require rc 0 and correct text against matched B70 before timing. On failure capture source shape, offending
   IDs, producer, view and completion dependency, then stop. Do not clamp IDs or force another executor.
3. **073y, Tier: mechanical.** `kv-room-cost.hpp:37,128`, `S/tests/test-kv-room-cost.cpp:439`.
   RED: Q8_0 unpriced, IQ4_NL rate borrowed. Gate: `host sycl-kv-room-cost` plus a rate provenance table.
   Use [the CPU oracle](../backend/sycl-cpu-expert-bandwidth.md) only as a bound. Require matched effective
   ms/token deltas and displaced bytes with the same attention path before changing any rate. Report unpriced
   if not identifiable. Check `idar` against the existing without-room pack (`unified-cache.cpp:41067`):
   slack costs zero, count marginal whole triplets only once, not every reserved byte. Preserve KV-before-experts.
4. **u38q (lead), Tier: mechanical.** `unified-cache.cpp:40282`, `ggml-sycl.cpp:21666,126475`.
   RED: no controlled Q4 device-attention result. Gate: `MODEL=$Q4 PROMPT=scripts/sycl-moe-exec-prompts/code-2k.txt N=64 CARD=0 arm -c 3328`
   versus its no-`-c` twin, side reading only. Verify prompt plus budget fits without shifting; record actual
   tokens. Check ten device vs ten host layers including indexer, split count, expert loss and width. A gain
   above 10% only warrants a matched default-context feasibility study. If the change is confounded, label it
   inconclusive; if clean and below noise, drop Q4 migration. Never select a small context as the fix.
5. **kyae, Tier: mechanical.** `ggml-sycl.cpp:24637,24837,35645`, `moe-swap-driver.hpp:916`.
   RED: no current break-even. Gate: `python3 tests/test-sycl-moe-swap-driver-source.py --self-test` plus
   `rq4e` timelines. Attribute first two tokens, transaction and graph rebuild costs, H2D/D2H bytes, busy
   refusals and blocks with any host job. `GGML_SYCL_MOE_IDS_COPY_TRACE=2` is diagnostic; do not sum overlapping
   waits. Compare cumulative wall through each horizon. Break-even tokens = extra startup ms divided by positive
   steady ms saved per token including ongoing moves. No saving means no crossover. If the device chain dominates,
   take `w08y`; if mixed submissions dominate, test `jbry`/`xq0j` only on the observed route. No `f75j` flip.
6. **qp3v, Tier: mechanical.** `moe-exec-cost.hpp:91`, `moe-stream-plan.cpp:189`, `ggml-sycl.cpp:103253`.
   RED: old per-expert timings predate batching. Gate: `python3 tests/test-sycl-moe-pp-batched-types-source.py`
   plus a deep-prompt route table per pack. Compare auto with `GGML_SYCL_MOE_EXEC=cpu` only if auto stages;
   `GGML_SYCL_MOE_EXEC_TRACE=1` identifies decisions separately. Account for PLE/file reads, gather, dequant,
   GEMM, scatter, waits and attention. If mapped and ring-unavailable, follow `9n0k`, `9y59`, `a9gt` instead of
   widening. QM0's 120.76 vs QD's 192.01 prompt t/s changed host budget and tracing too, not an isolated win.

### Host commitment and device feasibility

1. **e2cg, Tier: mechanical.** `unified-cache.hpp:972,1718`, `unified-cache.cpp:39646`,
   `S/tests/test-sycl-kv-demand-idx.cpp:151`. RED: reproduce the extra 2,054 MiB using a weight-only tail
   beyond valid slot truth. `kv_layer_count()` includes weight layer IDs; out-of-range widths fall back to
   uniform. Confirm the actual offending ID before assuming MTP. Pin early/final/runtime agreement for equal
   placement, count indexer once and preserve real host-only, repeated, shared and legacy slots. No hard-coded
   layer subtraction. Gate: `host 'sycl-kv-demand-idx|sycl-kv-layer-sizing|sycl-kv-runtime-demotion'`.
2. **m23v, Tier: mechanical.** `tests/test-sycl-host-cpu-mapping.cpp:129,214`, `host-cpu-mapping.cpp:83`.
   RED: full `mlock` populates the range. Gate: `host test-sycl-host-cpu-mapping` with Linux child cases for
   on-fault locking, finite limits, reads as well as writes, huge-page rounding, discard and relock failure.
   Compare mapping-specific `smaps` Rss/Locked before touch, across page boundaries and after clear. `VmLck`
   and RLIMIT can reflect the whole lock request. GPU host backing is a safety metric, not anonymous KV.
3. **vt17, Tier: hardest (buffer lifetime).** `host-cpu-mapping.hpp:75`, `host-cpu-mapping.cpp:110`,
   `unified-cache.cpp:22736`, `ggml-sycl.cpp:59599,59925`. RED: `src/llama-memory.cpp:93` clears at creation;
   `src/llama-kv-cache.cpp:678` clears again on reset. A mapping change alone touches every page. Specialize
   only context KV through its buffer interface. Require zero padding even after reuse, preserve nonzero clears,
   synchronize readers before discard, retain the handle and fail safely if lock restoration is unavailable.
   No policy relaxation. Gate: `host 'test-sycl-host-cpu-mapping|test-sycl-host-cpu-tier-kv-host-buft'` with
   clear/refill and failure tests. A silent skip on a reused mapping is a failure.
4. **gzr8, Tier: mechanical.** `unified-cache.cpp:1435,1612`, `S/tests/test-sycl-host-ledger.cpp:613`,
   `ggml-sycl.cpp:21451`. RED: one charge cannot describe physical use. Gate: `host test-sycl-host-ledger`.
   Keep admission charged once, report reserved, observed resident and locked bytes separately at lifecycle
   boundaries, not per token. Test two contexts, pinned-share growth and release. Do not treat sampled pages
   as spendable room: the room and charge paths already differ on pinned growth. For Q4 the raw 4,493-token
   payload is 109.7 MiB vs 25,600 MiB; allow documented page/padding overhead and test growth, not an exact RSS.
5. **do5v, Tier: bounded (owner decision).** `include/llama.h:1029-1042,1134`, `src/llama-context.cpp:6282`.
   RED: no pre-write growth refusal. Recommend retaining full **ledger** reservation initially. That does not
   guarantee future physical pages or cure the pressure refusal. On-fault locking alone cannot return a slot
   error on memory pressure. Before any pay-as-you-grow policy require a fallible whole-batch preflight covering
   all touched ranges, rollback across KV, indexer and recurrent state, and concurrency review.
   Gate: `host test-sycl-host-ledger` plus proof by fault injection of status 1 and unchanged state through both APIs.
   No owner choice or no proof means keep the present admission contract; no new policy implied here.
6. **6uon, Tier: hardest (aliasing and replay), design only.** `ggml-sycl.cpp:6243,23485,55588,56143`,
   `src/llama-memory-hybrid-idx.cpp:114,257`. RED: rebalance only logs; the opt-in all-device VM path maps
   whole layers upfront. Compare fixed chunks under cache leases against whole-layer handback. Prefer the
   latter if it avoids aliases; reject it if measured copy pauses exceed the saving. Use occupied slot ranges,
   not a token counter or a fixed 50% fill. Gate: `host 'sycl-kv-demand-idx|sycl-kv-runtime-demotion|test-sycl-moe-swap-driver'`
   plus a reviewed ownership and failure table before implementation. Prove disjoint physical ownership for
   complete triplets and KV chunks, including padding, K/V strides, indexer and sparse positions. A live
   contiguous KV handle is **not** free space. Reserve headroom for the whole next batch before submitting
   writes, including prompt jumps and restore. A busy lease keeps the old valid plan; no forced reclaim or
   submit-thread wait. Publish a generation only after dependent copies, invalidate stale replay and pointer
   tables, retain old handles through last use. Require rollback, multi-context isolation, clear, sequence edits,
   restore and a real crossing of the first loan boundary. If safe handback or a net win is missing, stay static.

## Release decision

Respect the [canonical contract](../design/sycl-canonical-memory-architecture.md) and
[memory design](../backend/sycl-memory-design.md). One planner and cache; no raw or side allocator. Placement
selects execution, loaded layout selects the kernel. Only cost-approved prompt staging, via pinned staging for
mapped sources. Named residency changes are not per-token weight streaming. Reclaim only ready, unleased
entries for a shortfall. The [mapped parity result](../backend/sycl-mapped-expert-drop-spike.md) covers the
measured IQ4_NL layout, not arbitrary Q8_0 or transformed weights. Keep the [lazy reclaim dependencies](./2026-11-28-lazy-reclaim-unified-cache.md)
for `c797`, `twwn`, `jrwt` and `qclr`. Park QSA compaction (`ffmf`) until deep-fill memory merits a format change.

Implementer demonstrates RED then GREEN. Independent tester checks actual route, text, state and failure paths,
backing, raw exits and timing provenance; require separate ownership review for `vt17` and `6uon`. Before any
promotion require paired default-context wins beyond noise, no loss at the long prompt or short horizon, clean
B50 GPT-OSS and B70 Mistral controls and the full affected model gates in `CLAUDE.md` and `f75j`. A host
footprint improvement may land without a speedup if it preserves performance and correctness. The existing
1000 prompt / 40 decode ambition is not a pass threshold or a forecast.
