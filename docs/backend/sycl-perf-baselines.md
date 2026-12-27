# SYCL Performance Baselines (this fork)

Reference throughput for this fork on the local hardware. The decision-critical
**regression guardrails** stay in `CLAUDE.md`; the fuller context and the
measurement provenance live here.

Always verify correctness (Mistral / GPT-OSS completion gates in `CLAUDE.md`)
before trusting any `llama-bench` number — throughput alone never proves a path
is correct.

> **Hardware change, 2026-07-24.** The **Arc B580 has been physically replaced by
> an Arc Pro B70.** Every B580 figure in this document is retained as history for
> that card and marked **SUPERSEDED**; none of them gates anything. Measuring a
> B70 against a B580 target makes a healthy run look like a catastrophic
> regression.

---

## Measurement protocol (mandatory since 2026-08-21)

**Every benchmark or correctness-gate run goes through `scripts/bench-guard.sh`**,
not the raw binary. The guard refuses to run (exit 3) on a corrupted host, and on
a clean host it stamps the archived `--log` with a `VALID`/`SUSPECT` verdict as
its first line. Tests: `tests/test-bench-guard.sh` (also `ctest -R
'^test-bench-guard$'`).

Three preflight refusal classes, checked in the order the script runs them
(tenants and Shmem are single checks; the throttle/act_freq check is a poll
loop, which is why it runs last):

- **Stale GPU tenant** — any live `llama-cli|llama-bench|llama-completion`
  process.
- **GPU host backing ceiling** — `Shmem` in `/proc/meminfo`, net of the summed
  "Used" of tmpfs mounts (`df -k -t tmpfs`, overridable with `--df-cmd`), plus
  the meminfo remainder (`scripts/sycl-host-backing.sh`; a discrete card's
  host-pinned memory is in no meminfo field, so `Shmem` alone is flat for it),
  above 10 GiB (`SHMEM_CEIL_KB`; the TTM-shmem OOM signature this repo has hit
  repeatedly). An unreadable meminfo, or one without `MemTotal`, refuses. This became net
  of tmpfs on 2026-09-04, after the guard refused every baseline run because
  other sessions' ordinary `/tmp`/`/dev/shm` files — not GPU-BO backing — held
  ~9.7 GB of Shmem. If tmpfs usage meets or exceeds raw Shmem the effective
  figure clamps to 0 rather than going negative, and the guard prints a note
  to stderr once, at preflight, when this happens — not hypothetical, it
  fires on this host (tmpfs Used ~9.94 GB vs. Shmem ~9.39 GB, since
  swap-backed tmpfs pages and `none`-fstype rows count toward `df`'s "Used"
  without counting toward `Shmem`). The archived `--log` header stamps raw
  Shmem, tmpfs used, and the net figure separately for both the pre- and
  post-run sample
  (`pre_shmem_raw`/`pre_tmpfs`/`pre_shmem_eff`, mirrored for `post_*`) rather
  than only the net number, and adds the remainder and the sum
  (`pre_remainder`/`pre_backing`, mirrored for `post_*`), so a SUSPECT-for-growth
  verdict (`backing-grew`, more than 5 GiB across the run) can still be traced
  back to which component moved. A first post-run sample over that threshold is
  re-taken after `BENCH_GUARD_POST_RECHECK_S` seconds (default 5), because the
  exiting process's host backing is released a moment after exit; only the
  second sample counts and it is the one the header records.
- **PL2 throttle / active card** — `throttle/status != 0` or `act_freq != 0`,
  polled up to `--max-wait` (default 360 s) under
  `<card>/device/tile0/gt0/freq0/{throttle/status,act_freq}`. `<card>` is
  derived **live**: the guard enumerates `/sys/class/drm/card*` (overridable
  with `--drm-root`), keeps discrete Intel display controllers (excluding the
  integrated GPU), sorts them by PCI address, and maps `level_zero:N` to the
  N-th survivor — never a static `cardN` index or a fixed PCI-address table,
  since both DRM numbering and the PCI bus addresses themselves move across
  boots (`0000:03:00.0`/`0000:07:00.0` before the 2026-09-05 boot,
  `0000:04:00.0`/`0000:09:00.0` after; the B70 has been the lower address on
  every boot observed). `--pci`/`--sysfs-card` bypass the derivation
  explicitly. See `scripts/bench-guard.sh`'s header comment for the full rule
  (llama.cpp-imns).

**A number whose log does not start with `# bench-guard: VALID` is not a
baseline and must not be cited** — cite the SUSPECT reason instead, or re-run.

Evidence (2026-08-21): PL2 throttling alone decayed identical-binary readings
2–5× with a clean kernel log — HEAD default pp512 121.2 → 22.9, baseline-worktree
pp512 908.9 → 456. Separately, two 16-hour-stale hung `llama-cli` tenants
depressed every reading taken alongside them *and* masked a real B70 defect
(`llama.cpp-o3h1`) until the tenants were found and killed.

---

## How these numbers were taken (read before adding any)

Each rule below cost a round of discarded measurements.

1. **One `llama-bench` run is not a baseline.** The `±` that `llama-bench`
   prints is the spread of repetitions *inside one process*; it is far tighter
   than the spread *between* processes and will make a noisy configuration look
   precise. Every figure below is **mean ± sd across ≥5 separate processes**,
   with the observed min–max range given alongside. Quote the across-run spread,
   never the single-line `±`.
2. **Record free VRAM on every run.** A background workload (ComfyUI) once held
   18.3 GiB on the B70, so llama.cpp saw 13.8 GB instead of 32.6 GB, and an
   entire round of measurements was invalidated. Expect **~32.6 GB free on the
   B70** and **~16.2 GB on the B50**. A B70 run reporting ~13.8 GB is
   confounded — discard it, do not rationalise it. `llama-bench -v` prints the
   `... - NNNNN MiB free` line; plain `llama-bench` does not. Independently,
   sweep for holders:

   ```bash
   # any process with non-zero drm-resident-vram0 on either discrete Intel
   # GPU. Do not hardcode a PCI-address pair here -- both cards' addresses
   # are boot-dependent (0000:03:00.0/07:00.0 before the 2026-09-05 boot,
   # 0000:04:00.0/09:00.0 after; llama.cpp-imns), so derive them live from
   # `lspci` instead, the same way bench-guard.sh's own
   # derive_card_for_selector does from sysfs. `-D` prints the PCI domain so
   # the address is already in the drm-pdev dddd:bb:dd.f form (no need to
   # prefix "0000:" ourselves, which would be wrong on a host whose domain
   # isn't 0000). \[03[0-9a-f]{2}\]: matches only the PCI class-code
   # bracket (class 0x03 = display controller; it is the bare 4-hex-digit
   # shape -- 03xx with no internal colon -- that distinguishes it from the
   # device-id bracket further down the line, e.g. [8086:e212], not the
   # trailing ':'), and excluding any bus 00 (one or more hex digits of
   # domain followed by :00:) drops the integrated GPU regardless of domain
   # width:
   mapfile -t gpu_pci < <(lspci -D -d 8086: -nn | grep -E '\[03[0-9a-f]{2}\]:' \
       | awk '{print $1}' | grep -vE '^[0-9a-f]+:00:')
   for pci in "${gpu_pci[@]}"; do
       echo "== $pci =="
       for f in /proc/*/fdinfo/*; do
           grep -l "drm-pdev:.*${pci}" "$f" 2>/dev/null
       done
   done
   ```

3. **Key off the `ONEAPI_DEVICE_SELECTOR`, never the logged `device=N`.** That
   index is assigned *after* selector filtering — a B50-only run and a B70-only
   run both print `device=0`.
4. **Check for GT resets before and after.** Numbers taken across a card fault
   are invalid; discard them and say so. A teardown reset before the run does not
   call for a reboot: after a clean hour and a passed `scripts/sycl-gpu-recover.py
   qualify`, timed runs and baselines on that boot are valid (ruling 2026-12-26).
5. **Interleave A/B arms.** Throughput drifts within a session. A B50 block here
   trended 31.00 → 31.44 → 33.20 → 33.22 → 32.95 across five consecutive
   identical runs — a 7% climb *within one configuration*, comparable to the
   effect sizes people try to measure. Sequential blocks cannot separate a flag
   effect from drift; alternate the arms.

   **The sharpest evidence is a sign flip within a single session.** The same
   flag, same build, same card, same day, measured two ways:

   | design | B70 tg128 result |
   |---|---:|
   | sequential blocks (default block, then legacy block) | **−3.6%** |
   | interleaved, 6 pairs | **+2.3%** (t = 0.72, ns) |

   Blocked designs here do not merely inflate an effect — they can invert its
   sign. Neither number is the "real" one at 3–4%; the point is that a blocked
   design's output is not a measurement of the flag at all. Pair the arms and
   report the paired statistic.

6. **B70 runs require `GGML_SYCL_OP_TIMEOUT_MS=180000`.** Its cold prestage
   exceeds the 30 s default watchdog. That is not a hang.

---

## Long-Prompt Baselines (pp2048 / pp8192) — 2026-09-07, master `0d8b160c5`, driver 26.31, bench-guard VALID

Added under llama.cpp-bn5k item 3 (plan task L4, run as llama.cpp-2egq). The vLLM
comparison (llama.cpp-wm4j c-dpug) showed the attention gap grows 2.4x → 15.3x from
pp128 → pp2048, so the pp512-only gates above understate attention wins and regressions
at realistic prompt lengths; the 2026-09-04 snapshot below showed the same thing from
the other side (a prefill collapse past one ubatch that pp512 could not see).

**Protocol.** Five separate `llama-bench -m <model> -p <N> -n 128 -fa 1 -r 5 -v`
PROCESSES per cell, each behind `scripts/bench-guard.sh --log` (all stamped `VALID`),
round-robin over cells so a cell's five samples are spread over ~40 minutes; the
figure is the mean ± sample sd ACROSS processes (the in-process `±` is ignored).
Binaries built at `6e54ba2eb` (the SYCL backend is unchanged through `0d8b160c5`);
models read from `/models` for the four pre-reboot B70 n=1 Mistral/GPT-OSS runs and
from the byte-identical NFS copies under `/Storage/GenAI/models` for the other 52
(`/models` was mid-migration; each log's own header records its `-m` path); ambient load ~17; B70 free VRAM 30553 MiB and B50
14618 MiB on every run. `ctx achieved` is the `llama_context: n_ctx` the pp8192 test
actually ran with (llama-bench sizes it per test). Table rows produced by
`python3 scripts/parse-sycl-bench-matrix.py --matrix long-prompt --dir artifacts/perf-6ae16115c-longprompt --table --partial-arm "b50-mistral-pp8192=GPU CAT error on 2 of 2 attempts after the 2026-09-07 reboot, llama.cpp-0oxf"`
from the archived logs; only the `notes` column was added by hand. The logs were
captured with `scripts/bench-guard.sh` at the pre-imns master revision `8f858e763`
under its `--pci` override, which predates the llama.cpp-imns `pci=`/`card=` header
stamp, so the archived headers do not name the card (the driver log and
`l3-prefill-gate.txt`, whose own run used the guard at `42184389d`, do).

| card | model | PP2048 | TG128 | PP8192 | TG128 | ctx achieved | notes |
|---|---|---|---|---|---|---|---|
| B70 | Mistral 7B Q4_0 | 2859.24 ± 54.97 | 109.70 ± 2.11 | 1555.38 ± 48.27 | 110.36 ± 2.63 | 8192 | - |
| B70 | GPT-OSS 20B MXFP4 | 1544.44 ± 43.28 | 48.40 ± 9.68 | 1262.05 ± 25.68 | 49.60 ± 7.52 | 8192 | tg bimodal, see note 2 |
| B70 | gemma4 E4B Q8_0 | 2533.00 ± 106.25 | 75.26 ± 1.27 | 1948.32 ± 69.98 | 75.63 ± 1.57 | 8192 | first process fastest, note 3 |
| B50 | Mistral 7B Q4_0 | 1229.01 ± 8.17 | 47.01 ± 0.43 | 804.16 (n=1, GPU CAT error on 2 of 2 attempts after the 2026-09-07 reboot, llama.cpp-0oxf) | 46.56 (n=1, GPU CAT error on 2 of 2 attempts after the 2026-09-07 reboot, llama.cpp-0oxf) | 8192 | note 1 |
| B50 | GPT-OSS 20B MXFP4 | 799.69 ± 9.45 | 36.16 ± 2.21 | 653.61 ± 6.74 | 37.08 ± 1.44 | 8192 | - |
| B50 | gemma4 E4B Q8_0 | 1372.74 ± 91.87 | 35.37 ± 0.28 | 1047.87 ± 8.97 | 35.46 ± 0.32 | 8192 | pp2048 sample 1 = 1210 (in-process ± 453), note 3 |

These are **report-only rows, not gates**: no floor or band is declared for the
long-prompt matrix until the owner rules on one (CLAUDE.md: a new guardrail is an
owner decision). The parser refuses (exit 2, nothing on stdout) on any missing or
short arm unless the arm is explicitly named by `--partial-arm`, so a future run
cannot silently drop a cell.

Notes:

1. **B50 Mistral pp8192 is a partial cell (n=1).** The one sample passed before the
   2026-09-07 20:02 reboot; after it the same command faulted on 2 of 2 attempts with
   `xe 0000:09:00.0: Engine memory CAT error class=ccs` + engine reset, then
   `UR_RESULT_ERROR_OUT_OF_RESOURCES` and (once) a segfault. Tracked as
   **llama.cpp-0oxf (P1) — fixed and merged as `ee3c0c9e3`.** This cell must
   still be re-measured on a post-fix build before it stops being partial;
   both faulted logs are kept as
   `artifacts/perf-6ae16115c-longprompt/b50-mistral-pp8192-2-first-attempt.log.FAULT`
   (the segfaulting first attempt, with its RssAnon sidecar) and
   `b50-mistral-pp8192-2.log.FAULT` (the retry). The card
   recovered without a reboot (Mistral gate correct afterwards) and every other B50
   run's own kernel-log window was fault-free.
2. **B70 GPT-OSS tg128 is bimodal** (39-42 vs 57-59 across the five processes, sd 9.7):
   the host-CPU-contention slow mode documented in the snapshot below and
   llama.cpp-gvu7, not a regression; the pp columns are unaffected (sd 2-3 %).
3. **The first process of a card's session runs faster** on gemma4 B70 (2713 vs
   2437-2519 pp2048) — thermal steady state, which is why five processes are required.
   The B50 gemma4 pp2048 outlier (1210, in-process ± 453) is one slow rep in the first
   process; samples 2-5 sit at 1404-1435 (sd 13).
4. **bench-guard's kernel-fault stamp was blind during this campaign**
   (llama.cpp-m1ny: its `grep -q` check is SIGPIPE fail-open); every run's journal
   window was therefore checked independently by the driver and the only fault lines
   on the boot are the three windows around note 1.

**Prefill scaling on the same tree** (plan task L3 gate, `scripts/sycl-prefill-scaling.sh
--models-dir /Storage/GenAI/models`; `llama-bench -p 128,512,1024,2048 -n 0 -r 2` per
pair, guard-VALID, no kernel faults; full output in
`artifacts/perf-6ae16115c-longprompt/l3-prefill-gate.txt`):

| model | card | pp128 | pp512 | pp1024 | pp2048 | ratio1024 | intercept_ms | status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Mistral 7B Q4_0 | B70 | 1220.01 | 3217.23 | 2906.69 | 2816.19 | 0.903 | 86.8 | PASS |
| Mistral 7B Q4_0 | B50 | 478.81 | 1329.95 | 1265.53 | 1210.46 | 0.952 | 228.1 | PASS |
| GPT-OSS 20B MXFP4 | B70 | 586.64 | 1653.30 | 1557.09 | 1521.73 | 0.942 | 187.7 | PASS |
| GPT-OSS 20B MXFP4 | B50 | 293.15 | 852.38 | 840.70 | 811.37 | 0.986 | 382.0 | PASS |
| gemma4 E4B Q8_0 | B70 | 1354.63 | 3250.24 | 2867.69 | 2635.89 | 0.882 | 73.5 | FAIL (< 0.9) |
| gemma4 E4B Q8_0 | B50 | 674.11 | 1636.45 | 1534.87 | 1448.94 | 0.938 | 148.9 | PASS |

Table produced by `scripts/sycl-prefill-scaling.sh@d7bf48a19` (see
`artifacts/perf-6ae16115c-longprompt/l3-prefill-gate.txt:1`), before the
`ub` column landed in `532766c9b` -- a current run of the gate prints an
`ub` column between `card` and `pp128` that this nine-column table lacks.

The collapse in the snapshot below (pp1024/pp512 of 0.30-0.69) is gone after L2/L2b
(llama.cpp-dfo0 steps 1-2, llama.cpp-h9uv): five of six pairs are at or above the 0.9
floor. gemma4 on the B70 is reproducibly 0.875-0.896 (three runs), 0.4-2.5 points under it,
and the per-decode fixed cost (the `intercept_ms` column: ~75-90 ms B70 dense, ~190 ms
B70 MoE, 150-380 ms B50) is the residual the gate records; both stay open on
**llama.cpp-dfo0**. Repeated single runs of the B70 ratio move by ±3 points
(Mistral 0.903 / 0.933 / 0.930), so treat a one-run ratio near 0.9 as a coin toss and
re-run before calling a regression.

---

## 2026-09-04 snapshot — master `2c2570fe3`, driver 26.31 (NOT bench-guard VALID; not gates; SUPERSEDED 2026-09-07 by the Long-Prompt Baselines section above, kept as history)

Taken after the llama.cpp-pktr / llama.cpp-6cgq merges, on the rebuilt master in the main
checkout. **These rows are orientation, not baselines**, and the reason is recorded rather than
smoothed over: `scripts/bench-guard.sh` refused every run (`REFUSED: Shmem 10506304 kB above
ceiling 10485760 kB`) because other live sessions held ~9.7 GB of ordinary tmpfs (3.6 GB under
`/tmp/5onn-focused40`, 1.2 GB `/tmp/research`, 3.2 GB of `/dev/shm/29ds-*` still being
written) — 20 MB over the ceiling, and not GPU-BO shmem at all. The guard cannot tell tmpfs
files from TTM backing; until it subtracts tmpfs usage (or the ceiling is revisited) the
5-process protocol above cannot run on this host while those sessions are live. Runs below
are raw `llama-bench -p 512 -n 128 -r 2`, throttle `status=0 reason_pl2=0` sampled before and
after each, no other render-node tenant, ambient load ~17, 1-4 processes per cell (the
in-process `±` is printed where it is the only spread available).

| model | B70 pp512 / tg128 | B50 pp512 / tg128 | processes |
|---|---:|---:|---|
| Mistral 7B Q4_0 | 3224 / 104.6 | 1319 / 46.1 | 1 each |
| gemma4 E4B Q8_0 (`/Storage/GenAI/models/stock-gemma-4-E4B-it.Q8_0.gguf`) | 2936 ± 88 / 68.5 ± 1.3 | 1648 ± 25 / 34.0 ± 0.2 | 1 each; matches the pktr A/B (67.4 / 33.8 over 2 pairs) |
| GPT-OSS 20B MXFP4 | 1704, 1778 / 40.1, 39.7 (fast mode) | 874, 865 / 31.8, 31.8 | 2 pairs vs a pre-pktr control: control 1773, 1730 / 38.4, 38.5 and 864, 872 / 31.5, 31.5 — no regression, B70 tg +2-4% |

Mistral Q8_0 (from the pktr round-5 A/B, same code): B70 2309 / 65.2, B50 1130 / 27.2.

Two things this snapshot established that the gate tables above cannot show:

1. **B70 GPT-OSS decode is bimodal** — ~28 tok/s in rare transient windows (2 of 13 master
   runs, consecutive; also one pre-merge pair) vs 39-40 normally, with the throttle sysfs
   clean. The documented ~44 B70 GPT-OSS tg floor predates driver 26.31; ~39-40 is what this
   tree does. Three consecutive runs in one mode before calling either a regression or a
   recovery (llama.cpp-gvu7).
2. **pp512 is a ONE-ubatch measurement and hides a prefill collapse past it** — measured the
   same day, `llama-bench -p 128,512,1024,2048 -n 0 -r 2`, tok/s:

   | card | model | pp128 | pp512 | pp1024 | pp2048 |
   |---|---|---:|---:|---:|---:|
   | B70 | Mistral 7B Q4_0 | 1315 | 3320 | 1437 | 1474 |
   | B70 | gemma4 E4B Q8_0 | 1353 | 3252 | 974 | 1063 |
   | B70 | GPT-OSS 20B MXFP4 | 532 | 1655 | 878 | 919 |
   | B50 | Mistral 7B Q4_0 | 469 | 1325 | 862 | 857 |
   | B50 | gemma4 E4B Q8_0 | 607 | 1629 | 728 | 773 |
   | B50 | GPT-OSS 20B MXFP4 | 291 | 840 | 580 | 586 |

   `-p 1024 -ub 1024` (one ubatch) runs at 4053 tok/s on the B70, so the GEMMs scale; every
   ubatch after the first costs ~200 ms of host or idle time (device kernel time per ubatch is
   identical between pp512 and pp1024; attention and graph-replay toggles do not change the
   ratio). A whole-process `perf` first blamed `pack_q4_0_aos_to_s4`, but gdb shows every call
   to it is under model load (the S1-preload WoQ alt-plane staging) — a whole-process profile
   is not a prefill profile. The per-ubatch cost is unattributed; tracked as **llama.cpp-dfo0
   (P1)**. Until it lands, any prefill claim must carry a pp1024 or pp2048 point; the
   long-prompt table planned under llama.cpp-bn5k item 3 (pp2048 / pp8192) is still owed.
   **Resolved 2026-09-07:** the collapse is gone after L2/L2b (see the Long-Prompt Baselines
   section above: five of six pairs at or above the 0.9 pp1024/pp512 floor, gemma4 B70 at
   0.88, per-decode intercept ~75-90 ms B70); the long-prompt table is in that section; the
   residual stays on llama.cpp-dfo0.

---

## Current baselines — GPT-OSS 20B MXFP4, FA-on

⚠️ **OWNER RULING 2026-08-25 (llama.cpp-iikr, ticket comment c-mnd7): the
oneDNN-batched MoE PP arm (`GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED`) is now the
DEFAULT on BOTH cards.** `=0` opts out; unset or any other value stays on the
batched route (see `docs/backend/sycl-env-vars.md`'s row for the flag). The
new gate, certified clean-host (o3h1 chain complete at `4f3b70d75`, zero
co-resident tenants, PL2/status 0 pre AND post, bench-guard VALID):

| Device | Arm | PP512 | TG128 |
|---|---|---:|---:|
| B50 (`level_zero:1`) | batched, default (this ruling) | **871.43 ± 15.59** | **33.68 ± 0.16** (best-ever tg) |
| B70 (`level_zero:0`) | batched, default (this ruling) | **1730.68 ± 31.40** | **40.85 ± 1.15** |

**The A–D table immediately below this note is KNOWN-STALE on a clean host
and must not be gated against.** It measures the OLD default (non-batched)
arm, which on a genuinely clean host (no co-resident GPU tenant) collapses to
roughly ~130 PP512 (B50) / ~515 (B70) — a 6.7x-plus regression from the
~894/~1415 this table shows. Those old numbers were never wrong measurements
of what they measured; they were measured with codescout's OpenVINO embedder
secretly resident on the B50 (`semantic.openvino_device=GPU.2`), the exact
masking-bug class `llama.cpp-o3h1` fixed one layer down in the VRAM-budget
authority, recurring here one layer up in which MoE PP arm looks fastest.
This default-route collapse is real and is tracked separately as
**`llama.cpp-9klr` (P2, open)** — it is NOT fixed by the batched-arm flip
above, and the numbers below are not superseded so much as **invalidated**:
do not use them as a regression gate for anything until `llama.cpp-9klr`
re-measures the default arm clean and either fixes or re-documents it.

**Measured 2026-07-24/25.** Build `ab7e79cb4` (`b12099`), branch
`feature/sycl-b70-capability`, compute-runtime **26.27.39122.12**,
`GGML_SYCL_F16=ON`. Command:

```bash
ONEAPI_DEVICE_SELECTOR=<sel> GGML_SYCL_OP_TIMEOUT_MS=180000 \
  ./build/bin/llama-bench -m /models/gpt-oss-20b-mxfp4.gguf \
  -p 512 -n 128 -fa 1 -r 5 -v
```

All figures **MEASURED**, mean ± sd across independent processes:

| # | Device (selector) | Config | Runs | Free VRAM | PP512 tok/s | TG128 tok/s |
|---|---|---|---:|---|---:|---:|
| A | Arc Pro B70 (`level_zero:0`) | default | **21** | 32602 MiB | **1414.62 ± 11.13** <br>[1384.81–1434.14] | **43.57 ± 1.46** <br>[40.18–46.27] |
| B | Arc Pro B50 (`level_zero:1`) | default | 5 | 16250 MiB | **893.77 ± 2.32** <br>[891.65–897.06] | **32.06 ± 0.22** <br>[31.81–32.35] |
| C | Arc Pro B70 (`level_zero:0`) | `GGML_SYCL_UNIFIED_FORCE_LEGACY=1` | 11 | 32602 MiB | 1414.67 ± 17.07 <br>[1393.69–1450.30] | 43.25 ± 2.55 <br>[40.65–48.80] |
| D | Arc Pro B50 (`level_zero:1`) | `GGML_SYCL_UNIFIED_FORCE_LEGACY=1` | 5 | 16250 MiB | 893.43 ± 4.39 <br>[887.03–897.81] | 32.36 ± 1.06 <br>[31.00–33.22] |

Free VRAM was identical on all 32 runs (32602 MiB / 16250 MiB), 32 independent
holder sweeps were clean, and the kernel log showed **no GT resets or GPU hangs**
before, during, or after.

### Policy-route PP snapshot (perf-recovery epic, C4 — 2026-08-22)

**Measured at HEAD `79b55ceb`** (C3 complete: WOQ batched PP executor, 2-D arm
default), `-p 512 -n 128 -r 2` via `scripts/bench-guard.sh`, all VALID, host
under permanent ambient load (not quiet-host baselines — the A/B structure is
the evidence; full matrix and ONEDNN_VERBOSE share analysis in
`artifacts/perf-recovery/C4-pp-validation.md`):

| Device | Arm | PP512 | TG128 |
|---|---|---:|---:|
| B70 | baseline worktree `79ae63559`, default | 1422.61 ± 57.08 | 49.47 ± 0.14 |
| B70 | HEAD `GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED=1` (WOQ) | 750.36 ± 5.94 | 39.73 ± 0.06 |
| B70 | HEAD policy + `GGML_SYCL_MOE_PP_WOQ=0` (f16) | 424.41 ± 0.38 | 40.48 ± 0.17 |
| B50 | baseline worktree `79ae63559`, default | 906.42 ± 6.61 | 36.35 ± 0.08 |
| B50 | HEAD `GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED=1` (WOQ) | 426.80 ± 3.69 | 32.02 ± 0.07 |
| B50 | HEAD policy + `GGML_SYCL_MOE_PP_WOQ=0` (f16) | error 40, `llama.cpp-rtf1` | — |

These are **snapshot rows, not gates**, and were superseded on 2026-08-25
(llama.cpp-iikr) along with the rows they used to point at: gate the batched
arm against the certified rows in the note at the top of this section
(B50 871.43 ± 15.59 / 33.68 ± 0.16, B70 1730.68 ± 31.40 / 40.85 ± 1.15), not
rows A–D (known-stale, see the same note) or the WOQ figures immediately
above (750.36/426.80, from before the o3h1 chain's clean-host certification
was even possible). Both cards' WOQ arms sitting at ~half their baselines
here reflected the 2026-08-22 measurement's own conditions, not the current
default; attribution tracked in `llama.cpp-alt6` if still relevant to
re-derive against current numbers.

D3 (same session, same protocol) adds the B70 HEAD-default row —
**399.63 ± 0.68 / 39.36 ± 0.19** — and derives the Track E B70 flip
thresholds from the baseline-worktree references: **pp512 ≥ 1351.5 AND
tg128 ≥ 48.5** (ref×0.95 / ref×0.98; see
`artifacts/perf-recovery/D3-b70-baseline.md`).

**Why row A pools 21 runs across three designs.** Its runs come from a sequential
block (5), the interleaved A/B's default arm (6), and a thermal probe (10). All
21 are the *same configuration* on the same build with the same free VRAM, so
they are 21 samples of one quantity; the designs differ only in what other work
surrounded them, which is exactly the session-to-session variation a baseline
should span rather than exclude. The three designs agree closely — tg means
42.69 / 43.99 / 43.76, pp means 1409.00 / 1415.13 / 1417.13 — so pooling is not
hiding a disagreement. (An earlier revision quoted the 11-run subset as
1412.34 ± 14.63 / 43.40 ± 1.83; the pooled figure supersedes it and is tighter.)
Rows C and D remain unpooled at their stated run counts.

**Spread.** The B70's token generation is the noisy axis: cv 3.3% across 21 runs,
range 40.18–46.27. The B50 is inherently steady (cv 0.7% tg, 0.3% pp). Treat
B70 tg differences below ~10% between single runs as nothing.

## Current baselines — Mistral 7B Q4_0, FA-on

Same build and method, 5 runs per device (the default arm of the interleaved
Mistral A/B below). All **MEASURED**:

| Device (selector) | Runs | Free VRAM | PP512 tok/s | TG128 tok/s |
|---|---:|---|---:|---:|
| Arc Pro B70 (`level_zero:0`) | 5 | 32602 MiB | **2495.42 ± 62.88** <br>[2425.24–2594.58] | **107.66 ± 1.06** <br>[106.57–109.15] |
| Arc Pro B50 (`level_zero:1`) | 5 | 16250 MiB | **1187.83 ± 18.79** <br>[1165.35–1211.57] | **46.53 ± 0.19** <br>[46.27–46.78] |

Two things worth noting:

- **The B70 comfortably clears the retired B580 Mistral guardrail** (>2000 PP512,
  >85 TG128): it measures ~2495 / ~108 against the B580's ~2174 / ~88. So the
  hardware change was an upgrade on this workload, and the old guardrail — while
  still not the right gate for a different card — is not a level the B70
  struggles to reach.
- **The B50 Mistral figures reproduce their historical values** (~1197 PP512,
  ~44 TG128 → measured 1187.83 / 46.53). Unlike the B50's GPT-OSS numbers, there
  is **no regression here**, which localises that regression to the GPT-OSS path
  rather than to the card or the driver generally.

Mistral is also far steadier than GPT-OSS on the B70 (tg cv 1.0% vs 3.3%), so it
is the better workload for detecting small changes on that card.

> ⚠️ **SUPERSEDED FOR GATING BY THE 26.31 DRIVER — do not gate on the B70 row
> above.** The table stays as the record of what 26.27 measured; it is no longer
> what this host produces. Re-measured 2026-09-02 on compute-runtime **26.31**
> (`libze_intel_gpu.so.1.17.39395`, the one-way PPA upgrade of 2026-08-18),
> 5 interleaved B70 pairs + 3 B50, quiet host, `throttle/status` and `act_freq`
> sampled before every run:
>
> | Device | PP512 (26.27 → 26.31) | TG128 (26.27 → 26.31) |
> |---|---|---|
> | B70 | 2495 → **2956** (+18%) | 107.66 → **88.20** (−18%) |
> | B50 | 1188 → **1297** (+9%) | 46.53 → **46.04** (−1%, noise) |
>
> The `~108` B70 tg figure is **unreachable on this host** and gating against it
> reads as a phantom ~19% regression — which is exactly what happened on
> 2026-09-02 before this note existed (`llama.cpp-r3f1`). The `~2495` pp figure
> is stale in the other direction: it is now a floor a healthy host clears by 18%,
> so it will not catch a real prefill regression either.
>
> This is attributed to the driver, not to any code change, by a **controlled**
> comparison rather than by inference: a pre-wave0 binary (`fed0b58e2`, built
> 2026-09-01) and current master measure the same tg on the same host
> (88.20 vs 87.98), so nothing landed in between caused it. Note the driver's
> effect is not uniform — it cost the B70 18% of decode while leaving the B50's
> decode untouched, and lifted prefill on both.
>
> **Method note, because it changes what counts as a valid B70 measurement:**
> within-arm spreads here were 0.1–1.8%, close to the documented cv. A concurrent
> session measuring the same axis while its own GPU queue was running saw ±15%
> and nearly concluded the B70 tg axis was unmeasurable. It is measurable to ~2%;
> the wide spread was host load. Check for competing GPU work before treating B70
> tg noise as inherent. One B50 run read `throttle/status = 1` with in-line
> numbers, so the throttle bit alone is not grounds to discard a reading.

### Correctness gates — all PASS on both devices

Same build, both selectors, **both configurations** — 8 of 8 pass:

| Gate | config | B70 (`level_zero:0`) | B50 (`level_zero:1`) |
|---|---|---|---|
| Mistral 7B Q4_0 deterministic completion | default | PASS — `1, 2, 3, 4, 5, 6, 7, 8, 9, 10` | PASS — `1, 2, 3, 4, 5, 6, 7, 8, 9, 10` |
| Mistral 7B Q4_0 deterministic completion | `FORCE_LEGACY` | PASS — `1, 2, 3, 4, 5, 6, 7, 8, 9, 10` | PASS — `1, 2, 3, 4, 5, 6, 7, 8, 9, 10` |
| GPT-OSS 20B MXFP4 count gate | default | PASS — `1, 2, 3, 4, 5` | PASS — `1, 2, 3, 4, 5` |
| GPT-OSS 20B MXFP4 count gate | `FORCE_LEGACY` | PASS — `1, 2, 3, 4, 5` | PASS — `1, 2, 3, 4, 5` |

Generated text is **identical** between the default and `FORCE_LEGACY` arms on
both devices for both models — so the flag's large Mistral PP cost documented
below is a pure throughput loss, not a correctness difference. Gate both arms of
any dispatch A/B: a routing change that produced correct tokens on one model and
garbage on another would otherwise be invisible.

The Mistral gate output **starts** `1, 2, …, 10` and stops there on EOS. An older
note claimed it must *end* `…14, 15`; that string is unreachable at `-n 15` and
turned a passing gate into a false alarm. Corrected in `CLAUDE.md`.

Note `llama-cli` / `llama-completion` do **not** print the backend's free-VRAM
line, so the gates' VRAM state was verified by the independent holder sweep
rather than from their own logs.

---

## Inkling 2 Mini UD-Q8_K_XL, FA-on — 2026-12-02, fork/master `dcce9cda2c`, driver 26.44

These come from Inkling Task 30j's interleaved ABBA against `db401488b3` (8 reps per arm, 0 of 238 busy samples). The
evidence is in `docs/backend/data/inkling2/t30-speed-abba-dcce9cda2c.txt`. The run used `GGML_SYCL_MOE_MULTI_GPU=0`,
no `-ngl`, and llama-bench's own context (`-p 512 -n 128`). The cells are the medians of the two `dcce9cda2c` arms.

| Device (selector) | PP512 t/s | TG128 t/s | Against `db401488b3` |
|---|---:|---:|---|
| Arc Pro B70 (`level_zero:0`), all weights in VRAM | **801** (803, 800) | **31.9** (31.9, 31.8) | both REAL-UP |
| Arc Pro B50 (`level_zero:1`), host-tiered experts | not measured in this ABBA | 12.9 (13.0, 12.8): NOT a baseline | REAL down, about -3%: llama.cpp-3x8s |

- The B50 TG figure is a regression under bisect. Its gate stays at the base's 13.3 t/s until llama.cpp-3x8s closes.
- B50 real-text prompt, `-c 8192`, the 4752-token prompt in `inkling/lead/prompt-long-raw.txt`: 135.2 and 136.3 t/s
  for the prompt and 10.5 t/s for decode. That is the push ABBA of 2026-11-30 (`w-prepush-abba3`). On master
  `d4afdf0442`, which has no prompt ring for host-tiered NVFP4, the same cell gives 48.4 and 48.6 t/s.
- B70, `docs/backend/data/inkling2/prompt-1208.txt`, `-c 8192`: 482.1 t/s prompt, 29.3 t/s decode (one run).
- The default context (1M) does not load on either card yet: the host-tier KV cannot get its pinned buffers
  (llama.cpp-ri1g).

---

## Dense Q8_0 on the stored int8 weights, FA-on — 2026-12-23, `83c148c2e0`, driver 26.44

These come from the interleaved A/B of llama.cpp-2zsc against its merge base `2139d46991` (order old, new, new, old;
3 repetitions per run; every run `bench-guard: VALID`). The command was `llama-bench -p 512 -n 128 -fa on` with no
`-ngl`. Each cell is the mean of the two runs of its arm.

| Device (selector) | Model | PP512 t/s, old | PP512 t/s, new | TG128 t/s, old | TG128 t/s, new |
|---|---|---:|---:|---:|---:|
| Arc Pro B70 (`level_zero:0`) | Mistral 7B Q8_0 | 2262 | **6140** | 67.3 | **66.9** |
| Arc Pro B70 (`level_zero:0`) | Gemma 4 E4B Q8_0 | 6115 | **8660** | 66.8 | **67.2** |
| Arc Pro B50 (`level_zero:1`) | Mistral 7B Q8_0 | 1111 | **2198** | 27.0 | **26.8** |
| Arc Pro B50 (`level_zero:1`) | Gemma 4 E4B Q8_0 | 3015 | **4179** | 34.6 | **35.1** |

- The Gemma PP512 samples spread by about 8% (B50) and 9% (B70) inside one run. Do not gate on a smaller move.
- Prompt batches of 4 and 8 rows were timed in the same runs. Their worst change was -1.1% (Mistral, B50, 8 rows).
- The new arm was built at `65c9d875d6`, which differs from `83c148c2e0` only in two Python test scripts.
- The same binary gives the old path with `GGML_SYCL_Q8_DENSE_LAYOUT=coalesced GGML_SYCL_ONEDNN_WOQ_Q8=0`.

---

## Qwen4-35B-A3B-Unbound v1.2 Q8_0, FA-on — 2026-12-26, `0970011dac`, driver 26.44

These come from package 12 of the Qwen4 plan (llama.cpp-rhns): one build, one load an arm, `llama-completion` at the
model's default context (1,048,576), 255 decode steps, micro-batch 512, 4 decode threads, `--temp 0`. The runs did not go
through `bench-guard.sh`; the runner held `GPU.lock`, ran the preflight and found the kernel log clean after every arm. Each arm
changes one thing against "on". "Off" turns the fused MoE blocks and the KV room off and uses an F16 cache.

| Arc Pro B70 (`level_zero:0`), ms a token | code prompt, 1,766 tokens | source text, 4,435 tokens |
|---|---:|---:|
| on, first and last arm | **23.28, 22.87** | **23.28, 23.18** |
| off, second and seventh arm | 33.17, 33.26 | 34.88, 34.87 |
| fused MoE blocks off (`GGML_SYCL_QWEN4_FUSED_DECODE=0`) | 24.44 (on beside it: 22.69) | 24.79 |
| KV room off (`GGML_SYCL_KV_DECODE_ROOM=0`) | 33.08 | 34.23 |
| K/V row lists off (`LLAMA_KV_ROWS_DISABLE=1`) | 31.59 | 34.04 |
| F16 cache (`-ctk f16 -ctv f16`) | 22.21 | 22.53 |

- On against off, decode takes 31% less time on the code prompt and 33% less on the long text: 43 to 44 t/s against 29 to 30.
  The gains overlap, so do not add up the rows.
- The prompt takes 2.33 to 2.53 ms a token in every arm (395 to 428 t/s), and no switch moves it by more than the arms of one
  switch differ from each other.
- The NVFP4 cache is not faster than F16 in decode: F16 is about 3% faster here. NVFP4 saves host memory: 5.6 GiB for K and V
  at the default context against 20 GiB.
- The arms do not place the same experts on the card, because the room and the cache type change what is left for them: 7,510
  groups with everything on, 7,537 with everything off, 7,183 without row lists and 7,475 with the F16 cache.
- "Off" is the old path bit for bit when the experts are placed the same. It was compared with the logits stored at
  `2a9fe92ff0`, before the first kernel of the plan (both with `LLAMA_QWEN4_PLE_IM2COL=1`). At today's placement 1 of 128
  top choices differs (mean KL 0.0004), because the card now holds 7,537 expert groups instead of 7,465: 72 groups of layer 29
  moved from the CPU to the card. With `GGML_SYCL_VRAM_ARENA_EXTERNAL_HEADROOM_MB=2278` the card holds 7,465 again, and all 128
  rows of logits are identical.
- Quality, on against off, 21,000 tokens fed one at a time: PASS. The loss changes by -0.0006 nats a token, 90% interval
  -0.0045 to +0.0025, limit 0.01; 4.0% of the top choices differ. Three texts of 7,000 tokens, each inside the 8,192-cell
  room: `src/llama-graph.cpp` (+0.0006), `docs/backend/sycl-host-safety.md` (-0.0050) and `tools/server/README.md`
  (+0.0026). The rule was written down before the run (llama.cpp-rhns), after a first sample of 5,800 tokens was too small to
  decide (+0.0025, interval -0.0050 to +0.0108). That sample is not pooled in.
- The first fused-off arm of the code prompt ended after 36 tokens and is not used; the figure above is a repeat beside its own
  "on" arm.

The same build on the two gate models (`llama-bench -p 512 -n 128 -fa on`, one run each; not new baselines):

| Device (selector) | Model | PP512 t/s | TG128 t/s |
|---|---|---:|---:|
| Arc Pro B70 (`level_zero:0`) | Mistral 7B Q4_0 | 3468.5 | 111.4 |
| Arc Pro B70 (`level_zero:0`) | GPT-OSS 20B MXFP4 | 2002.7 | 69.1 |
| Arc Pro B50 (`level_zero:1`) | Mistral 7B Q4_0 | 1403.3 | 46.4 |
| Arc Pro B50 (`level_zero:1`) | GPT-OSS 20B MXFP4 | 922.7 | 40.9 |

Merged with master `30ccb285a6` (`ee7560b748`, 2026-12-27) the figures hold. Qwen4, 4,435-token text, ms a token in decode:
NVFP4 23.71, 23.24 and 23.11, F16 22.49, 22.58 and 22.37; prompt 2.36 to 2.46. `llama-bench` PP512 / TG128: B70 Mistral
3468.4 / 111.4 and GPT-OSS 2012.7 / 70.1, B50 Mistral 1404.9 / 46.5 and GPT-OSS 926.4 / 41.0. One more NVFP4 arm gave 42.02
and is not used: another program indexed files on up to 24 threads during it, its prompt was slower too (4.54), and its plan
was the same. Decode of a model with experts on the CPU needs a quiet host.

Raw logs, not in git: `.codescout/measurements/q4i-rhns-*` (`0970011dac`, `c3f7ce8f4b`, `ee7560b748`, `8846caaaa5`) in the
main checkout.

---

## MoE executor: Qwen3.8 B70 prefill and the GPT-OSS B50 control (2026-10, llama.cpp-36j0)

The executor cost model and the prefill expert ring (epic `llama.cpp-36j0`) exist to move prompt
processing for a MoE model with host-resident experts off the CPU. The case that motivated them is
Qwen3.8-Flash-Next IQ3_XXS on the Arc Pro B70, where half the experts live on the host. This section
is where the gate's recorded run goes, and what it needs to be read correctly.

**Status: the table below is a record, not a baseline.** It is run 2 of `scripts/sycl-moe-exec-gate.sh` at
8c44f3b3c (`llama.cpp-x6zo`), taken under `--no-head-check`, with `build_commit` reading 8c44f3b3c in every csv
standing in for the head check and the sha checked by hand. The ring did not engage (`llama.cpp-bcre`,
`llama.cpp-pu8v`, `llama.cpp-6aj4`) and `Q_pp` and `GO_pp` FAIL, so no row is a gate floor, and none of the
figures in the plan is a baseline either. It becomes a baseline when a run under the final script's head
check engages the ring.

### Method

- **Script.** `scripts/sycl-moe-exec-gate.sh <merge sha>`, run by the lead only, detached, one run at a
  time, under `GPU.lock`. The lead form runs a snapshot copy of the script against a build whose source
  tree is the merge tree:
  `cp -a scripts/sycl-moe-exec-gate.sh scripts/sycl-host-backing.sh scripts/sycl-moe-exec-prompts scripts/qwen4exp-mtp-prompts <snapshot>/scripts/`,
  then `bash <snapshot>/scripts/sycl-moe-exec-gate.sh --build-dir <merge-tree>/build --out-dir <fresh dir> <sha>`.
  The prompts resolve next to the script (the snapshot); the head check and the binary-newer-than-head
  check read the build's own source tree, `--src-dir`, which defaults to the parent of `--build-dir`. The
  sha is checked against that tree's `HEAD`. `--no-head-check` is only an explicit escape. It skips the
  head comparison and the newer-than-head check, so it gives up the guarantee that the binaries were built
  from the sha, and it still validates the sha format and still refuses a missing binary. A table taken
  under it is not a baseline.
  The script refuses unless the host has settled (GPU host backing under 30 GiB; `MemAvailable` is not a condition) and the
  builders (ninja plus icpx) clear. A running build is waited out, before the lock at the start and before
  every arm, like the settle wait (15 minutes at most, then the run stops). It samples `Shmem`, GPU host backing and
  `MemAvailable` before every arm and 5 s after it, with builders also sampled every 5 s during the arm.
  The log ends `verdicts_pass=N GATE_DONE`.
- **Repeats and spread.** Every `llama-bench` arm uses `-r 3` except `Q_staged`, which uses `-r 1`: it
  counts staged slots, not throughput, so a repeat adds nothing. A cell is the mean of the three, with the
  standard deviation `llama-bench` prints beside it (`stddev_ts`). Three repeats make a spread, not a
  confidence interval, and the B70 token-generation axis is the noisy one (see "Current baselines" above).
- **Micro-batch.** The Qwen prefill arms pass no `-ub`: the auto micro-batch trial chooses it, and the
  verdict line carries the value it chose (`ub=`). The table records that value. A number taken at a
  different `-ub` is not comparable.
- **Decode arms.** `Q_tg` and `Q_noc` are the q0xu `Q_c4096` and `Q_noc` arms verbatim (`code.txt`,
  `-n 60 -ub 256 -t 4`), so their floors (11.0 and 9.5 tok/s) and reference output (md5 `25b7738a`) carry over.
  A changed md5 is a regression only when it shares fewer than 128 bytes with the reference text
  (`flip=no`); a later divergence is the greedy near-tie flip and passes with `flip=yes`.
- **Driver and load.** Driver `26.35.39758.11` (libze-intel-gpu1 26.35.39758.11-1~26.04~ppa1), built with
  `GGML_SYCL_MMQ_ESIMD=OFF` (the plan's end-to-end section). Ambient host load 35.7-48.1, the per-arm
  load range: the minimum and maximum of the one-minute load the gate logs in each arm's pre line. It is
  recorded for the reader and never deferred for a quiet host. Every verdict line carries `builders_pre=`
  and `builders_post=`; an arm whose `builders_post` is above 0 is `NOT_SCORED(tainted=builders,...)` and
  its row is not a baseline.
- **Tuning cache.** The gate does not redirect `GGML_SYCL_TUNING_CACHE_DIR` unless `--tuning-dir` is
  given, so a run writes the real cache, including the H2D rate the executor reads.

### Table

One row per verdict-bearing arm and per recorded metric, filled by the lead from the gate's log, with the
columns arm, metric, value, floor, verdict, builders_post and notes.

Taken 2026-10-23 at 8c44f3b3c from the merge tree's build (its `build_commit` column reads 8c44f3b3c in every
csv), by the lead from a snapshot of the gate script as of d92a4e632 with `--no-head-check`, because that
version read the lead checkout's HEAD rather than `--src-dir` (fixed since). The sha was checked by hand, and
the row values were re-scored with the final script's `--score-arm`. Seven arms were re-run after a teammate's
build overlapped their first run (six at 16:18-16:39: Q_pp, Q_pp_cpu, GO_pp, MI_b70, MI_b50 and resets; GO_noc
at 16:50). `builders_post` is derived from the builds' timestamps (15:29-15:42 and 16:10-16:17; no arm kept
overlaps either), because that script version did not sample builders during an arm. The Qwen placement lines
were `MoE experts: 38004 on device, 35724 on host` (`Q_tg`) and `MoE experts: 25950 on device, 47778 on host`
(`Q_noc`). Summary: `verdicts_pass=8` of 15 arms scored (8 PASS, 4 RECORDED, 1 NOT_EXERCISED, 2 FAIL: `Q_pp`
and `GO_pp`), `ring_engaged_any=no`, `loan_exercised_any=no`, gate exit 1.

| arm | metric | value | floor | verdict | builders_post | notes |
|-----|--------|-------|-------|---------|---------------|-------|
| Q_pp | pp512 t/s | 13.3 ± 0.70 | 500 | FAIL | 0 | ub=512 layers=24 summary=2 pp_moe_refused=0 ring_engaged=no ring_layer_ubatches=0 loan_exercised=no; the 10 % cap refuses the ring (llama.cpp-bcre) |
| Q_pp | pp2048 t/s | 30.7 ± 0.60 | 800 | FAIL | 0 | same run |
| Q_pp_cpu | pp512 t/s | 14.0 | - | RECORDED | 0 | forced_cpu_lines=24 rc=0 |
| Q_pp_cpu | pp2048 t/s | 31.8 | - | RECORDED | 0 | same run |
| Q_staged | ring_layers | 0 | - | NOT_EXERCISED | 0 | ring_engaged=no |
| Q_tok | md5 | 9577403b | - | RECORDED | 0 | auto load 1 |
| Q_tok_2 | md5 | 2a6c2cf6 | - | RECORDED | 0 | auto load 2 |
| Q_tok_cpu_1 | md5 | 199c6905 | - | RECORDED | 0 | cpu load 1 |
| Q_tok_cpu | md5 | 9577403b | pairs_equal >= 1, min_prefix >= 64 | PASS | 0 | distinct_auto=2 distinct_cpu=2 pairs_equal=1 min_prefix=115 auto_flip=yes cpu_flip=yes (auto load 1 equals cpu load 2) |
| Q_tg | tg t/s | 11.16 | 11.0 | PASS | 0 | md5=3ce606c1 flip=yes prefix=173 place=unscored refill=not_exercised |
| Q_noc | tg t/s | 11.54 | 9.5 | PASS | 0 | md5=25b7738a (the reference) prefix=277 place=unscored refill=not_exercised |
| GO_gate | count | 1 | 1 | PASS | 0 | layer_lines=0 |
| GO_noc | count | 1 | 1 | PASS | 0 | layer_lines=0 recorded |
| GO_pp | pp512 t/s | 764.1 ± 9.3 | 827.4 (95 % of 871) | FAIL | 0 | llama.cpp-zuze: master regression, expected until it lands |
| GO_pp | tg128 t/s | 32.6 ± 0.46 | 31.0 (97 % of 32.0) | PASS | 0 | same run |
| MI_b70 | digits | 1 | 1 | PASS | 0 | |
| MI_b50 | digits | 1 | 1 | PASS | 0 | |
| resets | count | 0 | 0 | PASS | 0 | journalctl -k since 15:25:03; its resets.out was taken at 16:38:56 and does not cover the kept GO_noc run (16:50:59-16:51:21), so the reviewer also ran `journalctl -k --since "2026-10-23 16:38:50" --until "2026-10-23 16:53:00"`: rc 0, 26 lines, 0 reset matches |

#### Record at 660a34602 (2026-10-24 02:03-02:32 EDT)

The same gate, run from the merge tree whose HEAD is 660a34602, under the head check (no `--no-head-check`), by the
lead. Summary: `verdicts_pass=8` of 15 arms scored (8 PASS, 4 RECORDED, 1 NOT_EXERCISED, 2 FAIL: `Q_pp` and
`GO_pp`), `ring_engaged_any=no`, `loan_exercised_any=no`. The gate's exit code is 1: the log does not record it, and
the script returns 1 whenever an arm FAILs. The Qwen placement lines were `MoE experts: 42693 on device, 31035 on
host` (`Q_tg`) and `MoE experts: 29637 on device, 44091 on host` (`Q_noc`). `builders_post` is 0 in every arm,
`Shmem` stayed flat at 1.42 GB, and the per-arm load average read 8.93-20.32, from the arms' pre lines as the Method
section defines. This is a record, not a baseline: the ring did not engage, so the Qwen numbers are the CPU-executor
numbers.

| arm | metric | value | floor | verdict | builders_post | notes |
|-----|--------|-------|-------|---------|---------------|-------|
| Q_pp | pp512 t/s | 17.7 ± 0.65 | 500 | FAIL | 0 | ub=512 layers=24 summary=2 pp_moe_refused=0 ring_engaged=no ring_layer_ubatches=0 loan_exercised=no; the ring stays short and the 10 % cap refuses it (llama.cpp-bcre) |
| Q_pp | pp2048 t/s | 48.5 ± 0.38 | 800 | FAIL | 0 | same run |
| Q_pp_cpu | pp512 t/s | 17.70 | - | RECORDED | 0 | forced_cpu_lines=24 |
| Q_pp_cpu | pp2048 t/s | 48.40 | - | RECORDED | 0 | same run |
| Q_staged | ring_layers | 0 | - | NOT_EXERCISED | 0 | ring_engaged=no |
| Q_tok | md5 | 9577403b | - | RECORDED | 0 | auto load 1 |
| Q_tok_2 | md5 | 199c6905 | - | RECORDED | 0 | auto load 2 |
| Q_tok_cpu_1 | md5 | 199c6905 | - | RECORDED | 0 | cpu load 1 |
| Q_tok_cpu | md5 | - | pairs_equal >= 1, min_prefix >= 64 | PASS | 0 | distinct_auto=2 distinct_cpu=2 pairs_equal=2 min_prefix=153 |
| Q_tg | tg t/s | 18.52 | 11.0 | PASS | 0 | md5=3ce606c1 flip=yes prefix=173 |
| Q_noc | tg t/s | 17.66 | 9.5 | PASS | 0 | md5=25b7738a (the reference) |
| GO_gate | count | 1 | 1 | PASS | 0 | |
| GO_noc | count | 1 | 1 | PASS | 0 | |
| GO_pp | pp512 t/s | 814.3 ± 7.9 | 827.4 (95 % of 871) | FAIL | 0 | llama.cpp-zuze: master regression |
| GO_pp | tg128 t/s | 39.0 ± 0.09 | 31.0-33.0 (32.0 ± 3 %) | FAIL | 0 | above the band; the gate's tg check is two-sided; B50 GPT-OSS decode 22 % above the ~32 reference here and 6 % above it (33.96) at f14082f2b, both above the 33.0 band edge, unexplained, owner flag |
| MI_b70 | digits | 1 | 1 | PASS | 0 | |
| MI_b50 | digits | 1 | 1 | PASS | 0 | |
| resets | count | 0 | 0 | PASS | 0 | |

An earlier run at f14082f2b (2026-10-23 22:51:52-23:34:52 EDT, same gate and head check) read:

- `Q_pp` 12.9 ± 0.73 pp512 and 31.4 ± 1.80 pp2048, FAIL.
- `Q_pp_cpu` 13.57 and 29.97, RECORDED.
- `Q_tg` 12.79 and `Q_noc` 10.84, both PASS.
- `GO_pp` pp512 782.8 ± 13.9, FAIL (llama.cpp-zuze), and tg128 33.96 ± 0.65, also above the 31.0-33.0 band, so FAIL.
- `verdicts_pass=8`.

Its md5s partly differ from the 660a34602 run. `Q_tok` and `Q_tok_cpu_1` read 2a6c2cf6 (9577403b and 199c6905 at
660a34602), while `Q_tok_2` 199c6905, `Q_tg` 3ce606c1 and `Q_noc` 25b7738a match. Its `Q_tok_cpu` passed with
distinct_cpu=1 pairs_equal=2 min_prefix=105. The Qwen figures differ between the three runs although the ring engaged
in none of them, so they move with the host's load and the tree. Compare them only with each other in a paired arm,
never as baselines.

#### Record at 0f1d9172c, the window ring (2026-10-25 00:59-02:31 EDT, Task 10 of `llama.cpp-a2xb`)

The first run with the window ring (`llama.cpp-qov5`, comments c-bg4s, c-2w7h, c-vu9s and c-xkq4), by the lead, from a
snapshot of `scripts/sycl-moe-exec-gate.sh` taken from the merge tree, `--pp512-min 200 --pp2048-min 500`. Host load
31-38, `builders_post` 0 in every arm, `Shmem` flat at 1.44-1.49 GB, no GT-reset events. **This is a record, not a
baseline**: the ring arms FAIL at this build, and the ring was re-run on master 4229a205d (rows at the end of the
table, `llama.cpp-8ucb` owns the attribution). The Qwen3.8 placement is the B70's, 23 host layers.

| arm | metric | value | floor | verdict | builders_post | notes |
|-----|--------|-------|-------|---------|---------------|-------|
| Q_pp | pp512 t/s | 14.3 ± 1.12 | 200 | FAIL | 0 | ub=512 layers=23 summary=2 ring_engaged=yes ring_layer_ubatches=207 loan_exercised=yes windows=1554 exposed=207 misses=0. Context 1 (n_ctx 512) never got a ring (92 layer-ubatches "cpu (ring-unavailable)"), so this is the CPU path: `moe_stream_ring::reserve` needed one contiguous block and the loans lent scattered triplets (`llama.cpp-am87`, merged after this run) |
| Q_pp | pp2048 t/s | 56.4 ± 18.30 | 500 | FAIL | 0 | same run. Context 2 had the ring for 9 of 12 ubatches; 50223 MiB streamed, 0 declines, 0 PP-MOE refusals. The decision log priced a ring layer-ubatch at 40-88 ms, the measured wall is about 0.4 s per host layer-ubatch (attribution pending, Task 12) |
| Q_staged | ring_layers | - | - | NOT_EXERCISED | 0 | ring_engaged=no (one context, 107 triplets lent, the ring never reserved) |
| Q_pp_ub2048 | pp2048 t/s | - | - | FAIL | 0 | rc=1: a planner refusal at context creation, unrelated to the ring (the PP MoE oneDNN scratch ring for n_ubatch=2048 needs 15785 MB RUNTIME, 4237 available, result=19) |
| Q_pp_cpu | pp512 t/s | 15.77 | - | RECORDED | 0 | forced_cpu_lines=23 rc=0 |
| Q_pp_cpu | pp2048 t/s | 32.52 | - | RECORDED | 0 | same run; the ring-engaged pp2048 above is +73 % over this |
| Q_tok | md5 | 2a6c2cf6 | - | RECORDED | 0 | auto load 1: the ring served 217 of 248 layer-ubatches with no loan, 2670 windows, 217 exposed, 0 misses |
| Q_tok_2 | md5 | 199c6905 | - | RECORDED | 0 | auto load 2 |
| Q_tok_cpu_1 | md5 | 199c6905 | - | RECORDED | 0 | cpu load 1 |
| Q_tok_cpu | md5 | - | pairs_equal >= 1, min_prefix >= 64 | PASS | 0 | distinct_auto=2 distinct_cpu=2 pairs_equal=2 min_prefix=153 auto_flip=yes cpu_flip=yes: the window path's text equals the CPU path's, pairwise |
| Q_tg | tg t/s | 4.91 | 11.0 | FAIL | 0 | md5=3ce606c1 flip=yes prefix=173 refill=balanced(9/9) loan_exercised=yes ring_engaged=no; a second run read 4.32. The 9 most popular triplets were lent at the prompt-to-decode boundary and not returned (`llama.cpp-i4ny`) |
| Q_noc | tg t/s | 11.91 | 9.5 | PASS | 0 | md5=25b7738a flip=no prefix=277 loan_exercised=no ring_engaged=yes; a second run read 11.95 |
| GO_gate | count | 1 | 1 | PASS | 0 | |
| GO_noc | count | 1 | 1 | PASS | 0 | |
| GO_pp | pp512 t/s | 792.0 | 827.4 | FAIL | 0 | `llama.cpp-zuze`, the known master regression; tg128 36.3 passes |
| MI_b70 | digits | 1 | 1 | PASS | 0 | |
| MI_b50 | digits | 1 | 1 | PASS | 0 | |
| resets | count | 0 | 0 | PASS | 0 | |
| Q_decline | md5 | 9577403b | md5 equals Q_tok or Q_tok_2 | PASS | 0 | taken apart from the run above, at 4229a205d on the B70 (`llama.cpp-ny6i` c-pvhl, `GGML_SYCL_MOE_EXEC_DECLINE_LAYER=20`): decline_lines=1 declined_layers=1 summary_cpu=35 ref_layer20=ring, with the two auto loads reading 2a6c2cf6 and 9577403b |
| Q_pp (4229a205d) | pp512 t/s | 30.9 ± 29.39 | 200 | FAIL | 0 | ub=512 layers=23 summary=2 ring_engaged=yes ring_layer_ubatches=391 loan_exercised=yes windows=2880 exposed=391 misses=0. The ring engaged at the fourth ubatch (reserve held 11, 135, 135, then 136 of 136 slots; loans of 62, 1, 1 triplets), so the two pp512 repetitions straddle the engagement, hence the spread |
| Q_pp (4229a205d) | pp2048 t/s | 66.5 ± 1.03 | 500 | FAIL | 0 | same run; the pp2048 phase ran all-ring: 368 layer-ubatches ring, 0 cpu, 86576 MiB streamed, 2706 windows, 368 exposed, 0 misses. Q_pp_cpu on the same tree is 32.5, so the ring is 2.0x the CPU executor (`llama.cpp-8ucb` c-t791 has the attribution data) |
| Q_staged (4229a205d) | ring_layers | - | - | NOT_EXERCISED | 0 | ring_engaged=no: two ubatches, reserve held 11 then 135 of 136 slots (loans 62 then 1 triplets), the context ended one slot short. The loan is sized in bytes, not slots: `llama.cpp-9x8t` |
| Q_pp_ub2048 (4229a205d) | pp2048 t/s | - | 500 | FAIL | 0 | rc=1, the same planner refusal as at 0f1d9172c ("PP MoE oneDNN scratch ring for n_ubatch=2048 needs 15785.0 MB ... RUNTIME zone has 4237.5 MB", `llama.cpp-86bl`) |
| Q_tg (4229a205d) | tg t/s | 4.10 | 11.0 | FAIL | 0 | md5 3ce606c1 flip=yes prefix=173 refill=balanced(9/9) loan_exercised=yes ring_engaged=no; reserve held 119 of 136 slots at the pp-to-tg boundary, 9 triplets / 15 MiB lent, returned only at exit (`llama.cpp-i4ny` c-789n) |
| Q_noc (4229a205d) | tg t/s | 11.63 | 9.5 | PASS | 0 | md5 25b7738a flip=no prefix=277 refill=not_exercised loan_exercised=no ring_engaged=yes (7 ring layer-ubatches, no loan) |

Re-run on master 4229a205d (2026-10-25 06:35-07:15 EDT, merge-tree build, B70 `level_zero:0`, load 31-33, builders 0 in
every arm, `Shmem` flat at 1.45 GB; `llama.cpp-qov5` c-c774). A record, not a baseline. The 0f1d9172c and 4229a205d rows
differ by Tasks 5, 11 and 8 (`llama.cpp-a64a`, `llama.cpp-am87`, `llama.cpp-ny6i`): the per-slot reserve moved the
ring's engagement from the twelfth boundary to the fourth and pp2048 from 56.4 to 66.5; the floors remain unmet.

#### Record at 671279356, the window ring with 8p5x/384v/86bl merged (2026-10-31 03:44-04:11 EDT, Task 10 run r7)

The gate re-run for Task 10 (`llama.cpp-qov5`, comments c-1hc8, c-7vb3 and c-4m7d), by the lead, from the merge tree
at master 671279356 with a build made after that commit. "r7" is the seventh Task 10 gate launch of this session: r1
to r4 are the 0f1d9172c record, r5 is the 4229a205d record, and r6 was refused for a stale binary and is not a run.
The tree contains the three merges that landed since 4229a205d: `llama.cpp-8p5x`, `llama.cpp-384v` and
`llama.cpp-86bl`. All arms ran with the gate's defaults, 200 and 500 for the PP floors. The Qwen3.8 arms and `MI_b70`
ran on the Arc Pro B70 (`level_zero:0`), and `GO_gate`, `GO_pp`, `GO_noc` and `MI_b50` on the Arc Pro B50
(`level_zero:1`) (c-4tfx corrects c-4m7d). Host load read 13.4-21.8, `builders_pre` and `builders_post` were 0 in
every arm, `Shmem` went 0.58 -> 0.61 GB, and the kernel log shows 0 GT-reset/guc_id/CAT-error lines (`journalctl -k`
since 03:40, read 04:20). The Qwen placement lines were `MoE experts: 42633 on device, 31095 on host` (first context)
and `37962 on device, 35766 on host` (second), 23 host layers in the default-ub Qwen arms (`Q_pp_ub2048` reports
layers=38, because the explicit `-ub 2048` placement demotes more experts to the host; c-4tfx). The gate's own summary
reads `verdicts_pass=10 verdicts_fail=3 not_exercised_or_unscored=0`, with four arms RECORDED and not scored; every
arm returned rc=0 and the script itself exits 1 because arms FAILed. The ring engaged on every layer-ubatch in every
PP arm with 0 refusals, and with 0 misses where the arm's line reports them (not `Q_staged`, which reports
`trace_misses=0`). The explicit `-ub 2048` arm placed without a refusal (`llama.cpp-86bl`).

**This is a record, not a baseline for the Qwen prefill figures**: the 200/500 floors are unmet with the ring fully
engaged, and the attribution is `llama.cpp-8ucb`'s (see "Attribution at 3eb28b301" below). The three FAILs are `Q_pp`,
`Q_pp_ub2048` and `GO_pp`. `GO_pp` failed on both items: pp512 is the `llama.cpp-zuze` master regression, and tg128
39.2 is above the 31.0-33.0 band, which is a baseline question for that ticket's neighbourhood and not a Task 10
defect (c-4m7d). Q_pp_cpu reads 16.0 and 47.5 on this tree, so the ring is 4.8x and 1.6x over the CPU executor.

### Attribution at 3eb28b301 (`llama.cpp-8ucb`, 2026-10-31)

Lead-run on the merge tree at master 3eb28b301 (`llama.cpp-ivb6` merged), Arc Pro B70 (`level_zero:0`),
Qwen3.8-Flash-Next-GSQ-RCO IQ3_XXS, `llama-bench -p 2048 -n 0 -r 3 -fa 1`; every arm rc=0, `builders` 0, `Shmem`
0.58 GB flat, kernel log 0 GT-reset/guc_id/CAT-error lines; comments c-w5fg and c-3xqg on the task, outputs in the
session scratchpad `8ucb-roundD/`. The ring engaged on all 368 layer-ubatches in every arm with 0 refusals, 0 loans
and 0 misses.

Trace perturbation (U T T U, `GGML_SYCL_MOE_EXEC_TRACE=2` on the T arms): pp2048 74.20 / 75.20 / 75.28 / 76.83 t/s;
traced and untraced agree within the untraced spread, so the window lines describe the untraced path.

Per-window budget of one engaged layer-ubatch (2688 windows over 368 layer-ubatches): 232.9 MiB copied in 9.30 ms
(26.3 GB/s against the probe's 25.6; pinned source), `readers_wait_us` 0 on 2677 of 2688 windows, host submit 7.8 ms,
420 launches, exposed-window start lag 17.8 ms median, MoE op host time ~32 ms; the cost model predicted
`t_ring` 69-88 ms per layer-ubatch. Candidates (b) pageable source, (c) readers_done serialisation and (d) copy
granularity are dead by measurement; (a) launch overhead is real but small.

**The largest contributor is not the ring.** The per-layer-embedding table `per_layer_token_embd.weight` (IQ4_NL [160,
320001536], 27466 MiB, 16 random 90-byte rows per token) stays mmap-backed under upstream's lazy-read AUTO mode ("lazy
read enabled", `CPU_Mapped model buffer size = 27465.95 MiB`) and the CPU scheduler split page-faulted it from the
bcachefs array on every ubatch: a state+wchan sampler put the bench main thread in D state on
`bch2_read_single_folio` for 90 of 138 samples in ~4.7 s bursts per ~6.8 s ubatch, the DWARF stack ran
`ggml_compute_forward_get_rows` -> `dequantize_row_iq4_nl` -> page fault -> bcachefs read, and the GT idle sampler
showed the B70 busy ~2 s then idle for the rest of each ubatch. Same-binary ABBA on `llama-bench -lzm`:

| arm | lazy mode | pp2048 t/s | sd |
|---|---|---:|---:|
| lzm_auto_1 | auto (default) | 76.95 | 0.43 |
| lzm_off_1 | off | 265.82 | 3.44 |
| lzm_off_2 | off | 266.42 | 4.68 |
| lzm_auto_2 | auto (default) | 76.57 | 0.58 |

3.46x from the load mode alone; with the table read into RAM the device is 99 % busy through the pp phases and the
ring executes at or under its predicted `t_ring` (a 512-token ubatch takes 1.93 s for 47 MoE layers). The follow-up
is `llama.cpp-th32` (planner-decided placement of lazy n-gram tables). The remaining gap to the 500 floor is device
time the kernel profiler does not attribute (434 ms of ~1930 ms per ubatch are labelled; the `moe.pp.dequant` label
records ~100 ns per launch): `llama.cpp-qmen`, then the dequant/GEMM work under `llama.cpp-36j0`. **These are
records, not baselines**; at the default load mode every Qwen3.8 prefill figure on this host measured the disk, not
the executor, on the bcachefs layout, and the 200/500 floors were set for the executor.

History: /models moved to XFS per drive under mergerfs on 2026-11-01; the stall has not been re-measured on that layout
(Task 27 of `docs/plans/2026-11-01-th32-storage-tier-lazy-tables.md` re-measures).

Against the 4229a205d record (c-4m7d): Q_pp pp512 30.9 ± 29.39 -> 76.5 ± 0.17, because the straddle is gone and the
ring engages on the first context with no loan (`llama.cpp-86bl`, `llama.cpp-384v`); pp2048 66.5 -> 75.7; Q_pp_ub2048
planner refusal -> 87.8 with the ring on all 152 layer-ubatches; Q_staged NOT_EXERCISED -> PASS; Q_tg 4.10 (with a
loan) -> 18.43 (no loan); Q_noc 11.63 -> 17.81; Q_pp_cpu pp2048 32.5 -> 47.5, which is host state and not a change
this record can attribute. The floors in the table are the gate's defaults as carried in the earlier records in this
file: c-c774 and c-xkq4 for 200/500, 11.0 and 9.5, and the `Q_tok_cpu` and `Q_decline` rules as in the earlier tables.
The `Q_staged` cell is the plan's `ring_engaged=yes` and `trace_misses=0` criterion (c-7vb3), and the control arms'
count rules (`GO_gate`, `GO_noc`, `MI_b70`, `MI_b50`, `resets`) are as in the earlier tables. The `GO_pp` reference
figures (827.4, 871, the 31.0-33.0 band, 32.0) come from the gate's own `GO_pp` line (c-7vb3) and c-4m7d.

| arm | metric | value | floor | verdict | builders_post | notes |
|-----|--------|-------|-------|---------|---------------|-------|
| Q_pp | pp512 t/s | 76.5 ± 0.17 | 200 | FAIL | 0 | ub=512 layers=23 summary=2 pp_moe_refused=0 ring_engaged=yes ring_layer_ubatches=460 loan_exercised=no windows=3393 exposed=460 misses=0 trace_misses=NA |
| Q_pp | pp2048 t/s | 75.7 ± 0.28 | 500 | FAIL | 0 | same run |
| Q_pp_ub2048 | pp2048 t/s | 87.8 ± 0.67 | 500 | FAIL | 0 | ub=2048 layers=38 summary=1 pp_moe_refused=0 ring_engaged=yes ring_layer_ubatches=152 loan_exercised=no windows=1644 exposed=152 misses=0 trace_misses=NA; pp512=NA; placed with no refusal (`llama.cpp-86bl`) |
| Q_staged | ring_layers | 23 | ring_engaged=yes and trace_misses=0 | PASS | 0 | executor_dispatches=282 ring_layer_dispatches=138 pp_moe_arm_f16_lines=7 pp_moe_refused=0 ring_engaged=yes ring_layer_ubatches=46 trace_misses=0 |
| Q_pp_cpu | pp512 t/s | 16.02 | - | RECORDED | 0 | layers=23 forced_cpu_lines=23 rc=0 |
| Q_pp_cpu | pp2048 t/s | 47.49 | - | RECORDED | 0 | same run |
| Q_tok | md5 | 2a6c2cf6 | - | RECORDED | 0 | auto load 1, rc=0 |
| Q_tok_2 | md5 | 9577403b | - | RECORDED | 0 | auto load 2, rc=0 |
| Q_tok_cpu_1 | md5 | 2a6c2cf6 | - | RECORDED | 0 | cpu load 1, rc=0 |
| Q_tok_cpu | md5 | - | pairs_equal >= 1, min_prefix >= 64 | PASS | 0 | distinct_auto=2 distinct_cpu=2 pairs_equal=2 min_prefix=154 auto_md5=2a6c2cf6,9577403b cpu_md5=2a6c2cf6,9577403b auto_flip=yes cpu_flip=yes |
| Q_tg | tg t/s | 18.43 | 11.0 | PASS | 0 | md5=3ce606c1 flip=yes prefix=173 place=unscored refill=not_exercised loan_exercised=no ring_engaged=yes bulk_refill=not_owed |
| Q_noc | tg t/s | 17.81 | 9.5 | PASS | 0 | md5=3ce606c1 flip=yes prefix=173 place=unscored refill=not_exercised loan_exercised=no ring_engaged=yes bulk_refill=not_owed |
| Q_decline | md5 | 9577403b | md5 equals Q_tok or Q_tok_2 | PASS | 0 | decline_lines=1 declined_layers=1 summary_cpu=35 ref_md5=2a6c2cf6,9577403b ref_layer20=ring layers=31 kv_rejected=0 wrong_device=0 rc=0 |
| GO_gate | count | 1 | 1 | PASS | 0 | layer_lines=0 |
| GO_pp | pp512 t/s | 813.8 ± 5.78 | 827.4 (95 % of 871) | FAIL | 0 | `llama.cpp-zuze`: master regression; ref_pp512=871 |
| GO_pp | tg128 t/s | 39.2 ± 0.11 | 31.0-33.0 (32.0 ± 3 %) | FAIL | 0 | above the band; the gate's tg check is two-sided and it reported `tg128=39.2>33.0` inside the GO_pp FAIL line (c-4m7d corrects c-7vb3's reading); ref_tg128=32.0 |
| GO_noc | count | 1 | 1 | PASS | 0 | layer_lines=0 |
| MI_b70 | digits | 1 | 1 | PASS | 0 | |
| MI_b50 | digits | 1 | 1 | PASS | 0 | |
| resets | count | 0 | 0 | PASS | 0 | |

#### Copy overlap: does a cache-queue H2D copy overlap a compute kernel? (`llama.cpp-efck`, 2026-10-24)

`test-sycl-copy-overlap` times 16 x 4 MiB pinned H2D copies alone and then concurrent with a spin kernel on the compute
queue, on the cache's BCS queue and on its compute queue. Lead run, binary from 98c496ae7 (`llama.cpp-efck` c-0cu6),
Level Zero v2 adapter, under `GPU.lock`, builders 7, load about 32, `Shmem` 1.45 GB before and after, rc=0 and
`staged_h2d=0` on every row. **A record, not a baseline.** Every row reads `overlap=yes`: a copy that ends in 2.5-3.5 ms
under a spin kernel of 89-131 ms is not queued behind it. Later runs on 4d1362427 (c-2oac) and 483449621 (c-os3q, whose
`resolved=` field confirms each arm timed the queue it names) read the same timing. The engine counters of the first run
(c-0cu6) were uninformative: both classes read busy for the whole window. After the window fix, c-2oac shows the BCS
class busy for the whole copy window with the CCS class at 0 on five of eight rows, for either cache queue, so the
copies are blitter work. This is why the ring and the probe share the BCS queue and
no copy-engine queue was built (`llama.cpp-a64a`).

| card | queue | spin | alone_ms | with_kernel_ms | kernel_ms | overlap |
|------|-------|------|---------:|---------------:|----------:|---------|
| B50 (`level_zero:1`) | bcs | 1wg | 2.6 | 2.5 | 95.8 | yes |
| B50 (`level_zero:1`) | compute | 1wg | 2.5 | 3.3 | 95.8 | yes |
| B50 (`level_zero:1`) | bcs | full | 2.5 | 3.5 | 131.3 | yes |
| B50 (`level_zero:1`) | compute | full | 2.6 | 2.6 | 131.3 | yes |
| B70 (`level_zero:0`) | bcs | 1wg | 2.6 | 2.6 | 88.9 | yes |
| B70 (`level_zero:0`) | compute | 1wg | 2.7 | 2.6 | 88.9 | yes |
| B70 (`level_zero:0`) | bcs | full | 2.6 | 2.6 | 109.4 | yes |
| B70 (`level_zero:0`) | compute | full | 2.7 | 2.6 | 109.4 | yes |

### How to read the verdict fields

- **`ring_engaged=no`.** (Written before the window ring. The ring now holds one executor window per region, not a
  whole layer, so the whole-layer 10 % cap refusal described here is history; why a run may still not engage is in
  the 0f1d9172c record above.) No layer-ubatch used the ring: the `[MOE-EXEC] summary: K layer-ubatches ring`
  lines add up to 0 (`ring_layer_ubatches=0`). In the 8c44f3b3c era that was the expected answer until
  `llama.cpp-bcre` was decided, because the 10 % cap refused the ring on both canonical models under
  whole-layer host placement. The gate does not read it from the `stream ring unavailable` WARN, because
  `auto` at default verbosity does not print that line. `Q_staged` then reports `NOT_EXERCISED`, which is
  neither a pass nor a fail. The summary line says `ring_engaged_any=no` and the gate's exit code is 3 rather
  than 0, even when `Q_pp` passed its floors and nothing failed. Do not read it as green.
  A second reason the ring did not engage is the loan. A model that passes the cap (Qwen1.5 at a 33-35 % VRAM budget)
  finds the ring short and asks for a loan. At `8c44f3b3c` the loan was refused with "host storage too small"
  (`llama.cpp-pu8v`, the host copy sized from dst_size). The pu8v fix (`5d0727255`) got the loan accepted (41
  triplets, 190 MiB), but lent room was not returned on reclaim (`llama.cpp-6aj4`). Both tickets are closed, and the
  660a34602 and f14082f2b records are the runs after both fixes. The ring still did not engage in them: only 41 of
  about 1301 triplets are lendable, since `moe_loan_triplet_is_lendable` refuses bulk-staged tensors (`llama.cpp-bcre`
  c-aerm), and on Qwen3.8 the 10 % cap refused before any loan. The 8c44f3b3c table predates both fixes.
- **`Q_staged`.** The executor prints its `[MOE-EXEC-TRACE] executor device` line for every dispatch,
  resident layers included, and `staged=0` is correct for those. The arm scores only the layers the ring
  served: a layer with a `[MOE-EXEC] layer N: ring` line is a host layer, and every `blk.N.*` dispatch of it
  needs `staged` above 0 and `arm=f16`. It also needs a `[PP-MOE] ... arm=f16` line and zero
  `[PP-MOE] refused`. `ring_layers=` and `ring_layer_dispatches=` in the verdict say how much it scored.
- **`layers=` and `summary=`.** `Q_pp` needs at least one `[MOE-EXEC] layer N:` line and at least one summary.
  The layer count is the number of layers that have host experts under the chosen placement (24 on the
  3460 run, not the 48 the plan wrote), and `llama-bench` prints one summary per context, so `-p 512,2048`
  prints two. The table records both; `--q-layers N` makes the layer count exact.
- **`loan_exercised=no` and `refill=not_exercised`.** Nothing lent experts to the ring in that arm, so the
  "re-admitted equals lent" check had nothing to count. Production only originates a loan at a short
  reserve under `auto` (`llama.cpp-3460`), and a loan can still be refused (the `8c44f3b3c` runs saw it refused
  by `llama.cpp-pu8v`, since fixed).
- **`place=unscored` and `place=unchanged`.** The references `--place-ref-tg` and `--place-ref-noc` default to
  `-`, so the `MoE experts: N on device, M on host` line is recorded and `place=unscored`. The lead passes the
  values of this table; `place=unchanged` then means the line equals them, and a different line is a `FAIL`.
  This tree's values (run 2 on `8c44f3b3c`): `Q_tg` is `MoE experts: 38004 on device, 35724 on host` (equal to
  the q0xu reference), and `Q_noc` is `MoE experts: 25950 on device, 47778 on host`. The q0xu `Q_noc` reference
  (38163 on device, 35565 on host) is stale for this tree: the cost-based KV room (`llama.cpp-w013`) demotes more
  experts at the default context.
- **`rc=` and `builders_post=`.** Every arm scores a non-zero exit status as a `FAIL` naming it (`rc=124` is
  the timeout, `rc=137` a kill, `rc=134` an abort, including one in teardown after the right answer was
  printed). The `resets` arm keeps `journalctl`'s own status, so a failed `journalctl` is a `FAIL` rather
  than a clean log. A `PASS` with `builders_post` above 0 is reported as
  `NOT_SCORED(tainted=builders,was=PASS)` and the exit code is 3.
- **`Q_pp_cpu`.** Recorded, not gated. It is the before-number, taken with `GGML_SYCL_MOE_EXEC=cpu`. The
  plan records the before-number from the q0xu gate as 13.5-14.4 tok/s for pp512 at `-ub 256`; at the auto
  micro-batch it may read higher.
- **`Q_tok_cpu` and the greedy flip.** Qwen3.8 greedy decoding on the B70 has a near-tie that flips from load to
  load, in both policies, and the flip cascades after its token. Run 2 gave four loads and three distinct 32-token
  outputs: auto load 1 equals cpu load 2 byte for byte, and every other pair diverges at byte 106-116, after the
  identical prefix `<think> The user wants me to summarize the document about GPT-OSS Testing & Prompt Template
  Rationale.` Two loads per arm cannot enumerate that. `Q_tok`, `Q_tok_2`, `Q_tok_cpu_1` and `Q_tok_cpu` each
  load the model once and write stdout to its own file (the log goes to stderr). `Q_tok_cpu` passes when at least
  one auto md5 equals at least one cpu md5 (identical 32-token text across the policies is the evidence the math
  agrees) and every auto output is identical to a cpu output or shares a prefix of at least 64 bytes with its
  best-matching cpu output. It prints `distinct_auto=`, `distinct_cpu=`, `pairs_equal=` (the number of equal
  auto/cpu pairs, of 4) and `min_prefix=` (the shortest best-match prefix, in bytes). **A defect shows as
  `pairs_equal=0` with an early `min_prefix`; a flip shows as `pairs_equal` of 1 or more with a late one.**
- **`Q_tg` and `Q_noc`: `md5=`, `flip=`, `prefix=`.** An md5 equal to the reference `25b7738a` is a `PASS` with
  `flip=no`. A different md5 is the same greedy near-tie flip: `PASS` with `flip=yes` when the output shares at
  least 128 bytes with the reference text (`scripts/sycl-moe-exec-prompts/code-ref-25b7738a.txt`, taken from run
  2's `Q_noc` output), and `FAIL` with `flip=no` below that. `prefix=` is the shared byte count. In run 2 `Q_noc`
  reproduced the reference and `Q_tg` diverged at byte 174 (`prefix=173`, a flip).

### Caveats

- **The GPT-OSS B50 control compares against 871 / 32.0.** `GO_pp` fails a pp512 outside 5 % of 871 and a
  tg128 outside 3 % of 32.0 (the B50 is steady, cv 0.7 %, and the table above states B50 GPT-OSS TG128 as about
  32). Master already reads pp512 about 770 on the B50 (`llama.cpp-zuze`), so a `GO_pp` pp512 below the window but
  within 15 % below 871 is that open regression: it is expected to `FAIL` until zuze lands, and the verdict names
  it (`see=llama.cpp-zuze`). Its decode and count gates are unaffected.
- **`GO_noc` records its layer count.** GPT-OSS without `-c` keeps every expert on the device, and what overflows
  at the default context is KV, which the planner demotes to host tiers (`llama.cpp-uize`), so no executor
  decision prints and `layer_lines=0` is the expected answer. `--go-noc-layers N` makes it an exact check.
- **A complete run takes about 45 minutes** on this host with the ring off: `Q_pp` 9.5 min, `Q_pp_cpu` 9.3,
  `Q_staged` 3.5, each `Q_tok` load about 2, `Q_tg` and `Q_noc` about 2.5 each, the GPT-OSS and Mistral arms about
  1 each. `Q_pp` and `Q_pp_cpu` carry a 1500 s timeout, the other Qwen arms 900 s.
- **`llama-bench` has no `-c`.** Its context is `n_prompt + n_gen`, so `GO_pp` runs at 640, not at the
  `-c 4096` the plan's table wrote.
- **Cold load.** The Qwen model is about 70 GB read from `/models`; a cold first arm takes minutes and
  the Qwen arms carry `timeout 900` (`Q_pp` and `Q_pp_cpu` 1500).
- **The numbers are this build, on this host's drivers and load.** A table from another driver, card
  pairing or load is not a baseline for this one.

---

## The production TG path is MMVQ with q8_1 activations — not DMMV

**For a batch=1 quantized `MUL_MAT` whose weight resolved to a non-AoS layout, a
default run dispatches MMVQ, and the coalesced DMMV kernel does not execute.**
This is the settled answer to a question that cost `llama.cpp-szv8` three rounds
of RCA, and it changes how two other things must be read: the accuracy figures
below, and what a `GGML_SYCL_FORCE_DMMV` run actually proves.

### The mechanism

`ggml_sycl_mul_mat()` carries a **TG fast-path** whose own comment says it
"bypasses orchestrator, name parsing, prefetch, TP checks for maximum speed". For
`src1->ne[1] == 1`, a quantized and GPU-accessible `src0`, and a resolved layout
other than `GGML_LAYOUT_AOS`, it calls

```cpp
ggml_sycl_op_mul_mat<quantize_and_reorder_q8_1_soa>(ctx, src0, src1, dst,
                                                    ggml_sycl_op_mul_mat_vec_q, soa_layout);
return;
```

and **returns**. Both `GGML_SYCL_FORCE_DMMV` consultation sites — the one in
`ggml_sycl_select_preferred_kernel()` and the one in the main dispatch body — sit
downstream of that `return`, as does the kernel choice made by
`GGML_SYCL_LAYOUT_OVERRIDE`. Q4_0 always qualifies, because
`ggml_sycl_supports_reorder_mmvq(GGML_TYPE_Q4_0)` is true.

Locate the block and both force sites rather than trusting line numbers, which
drift constantly in this file:

```bash
cat ggml/src/ggml-sycl/ggml-sycl.cpp | grep -n 'TG fast-path\|FORCE_DMMV'
```

Consequences:

- **`GGML_SYCL_FORCE_DMMV=1` alone does not reach a DMMV kernel at batch=1.** It
  is not ignored — it is never read, because the dispatch already returned. Pair
  it with `GGML_SYCL_TG_FAST=0`, which is the fast-path's documented disable and
  the only thing that makes the forcing bind.
- **The Q4_0 coalesced DMMV kernel is a fallback/debug path**, not the production
  TG kernel for reorder-eligible types. Its test coverage certifies a fallback.
  It is still reached for weights that resolve AoS, for types MMVQ cannot reorder,
  and whenever the fast-path's dispatch fails and falls through.
- **A layout override binds on materialization but not on kernel selection.** In
  `szv8` the COALESCED buffer really was built and really was byte-exact against
  the addressing contract, and MMVQ then read it. Every structural precondition
  passed while the named kernel never ran.

### The accuracy contract of MMVQ q8_1 activations — by design, not a defect

MMVQ quantizes the activation to **q8_1**: 8 bits per 32-element block, scale
`amax/127`, plus a per-block `sum` of the raw activation floats, with both scale
and sum stored as fp16. `vec_dot_q4_0_q8_1_impl` folds Q4_0's −8 offset as
`d4 * (sumi*ds.x − 8*ds.y)`, subtracting that raw sum. This matches the upstream
CUDA convention.

So MMVQ's output is **not** the full-precision-activation answer, and scoring it
against a full-precision oracle produces large relative errors that are correct
behaviour rather than a bug. Measured on the B70 (`llama.cpp-szv8`, three shapes
`ncols×nrows` = 1024×64 / 2048×128 / 4096×256):

| MMVQ output scored against | errors past the 1e-2/1e-3 gate | max_rel |
|---|---|---|
| full-precision (dfloat) activation oracle | 55 / 116 / 229 | 0.165 / 0.176 / 0.344 |
| **the q8_1-MMVQ arithmetic it actually implements** | **0 / 0 / 0** | **~4e-6 / 8e-6 / 5e-4** |

The historical "12–31% wrong answer" for the Q4_0 coalesced DMMV path is the
first row of that table. It was never a wrong answer; it was the right kernel
being scored against the wrong arithmetic. The single clearest line from the
hardware run, row 0 of the first shape: `gpu=-14.931747`,
`q8_1_mmvq=-14.931746`, `dfloat=-14.980540` — seven significant figures against
an oracle written before the run.

**Read accuracy claims about a batch=1 quantized dispatch as a ratio, never as a
tolerance.** Widening a tolerance moves every candidate oracle's fit together and
so cannot tell you which kernel ran; the fit *ratio* between two oracles can.
`tests/test-dmmv-q4-0-coalesced.cpp` gates on exactly that (the dfloat oracle
must fit ≥100× better than the q8_1-MMVQ oracle) and clears it by 4239–8150×
when DMMV genuinely runs.

### Proving which kernel ran

`GGML_SYCL_MUL_MAT_ROUTE_TRACE=1` emits a line naming the kernel and layout at
the point of dispatch, on both routes (the fast-path half was added by
`llama.cpp-erf1`; before it, a traced fast-path run printed `entry` and no kernel
name at all):

```
[MUL-MAT-ROUTE] dispatch-tg-fast idx=… kernel=MMVQ_COALESCED layout=coalesced …   # default TG
[MUL-MAT-ROUTE] dispatch-legacy  idx=… kernel=DMMV_COALESCED layout=coalesced …   # GGML_SYCL_TG_FAST=0
```

The kernel token distinguishes `DMMV_COALESCED` from `DMMV_SOA`, which the
`[DMMV] dispatch` line under `GGML_SYCL_DMMV_Q8_DEBUG=1` cannot. Both are raw
`fprintf(stderr)` sites, so they survive the `GGML_LOG_INFO` verbosity gate that
swallows most backend logging; neither costs anything when its variable is unset.
`GGML_SYCL_MUL_MAT_ROUTE_TRACE_LIMIT=N` caps the number of traced ops (default
256).

Evidence: `llama.cpp-szv8` comments c-lsrd (offline identification of the q8_1
arithmetic), c-8b04 (seven-prediction scorecard and the mechanism), c-0tp9
(RED/GREEN on hardware), c-f9ab (lead verification and close-out);
`llama.cpp-erf1` (this section and the route trace).

---

## `GGML_SYCL_UNIFIED_FORCE_LEGACY` — measured, and the +21.8% claim does not replicate

An earlier task reported this flag worth **+21.8% tg128 on the B70** (37.27 ± 2.70
→ 45.41 ± 0.30, 3 runs vs 8, sequential blocks). **That does not reproduce here.**

**Interleaved A/B, 6 pairs, B70** (arms alternated so drift loads both equally):

| | PP512 | TG128 |
|---|---:|---:|
| default | 1415.13 ± 18.43 | 43.99 ± 2.19 |
| `FORCE_LEGACY` | 1426.89 ± 12.93 | 45.01 ± 2.19 |

Paired difference (legacy − default), tg128: **+1.02 ± 3.48 sd, sem 1.42,
t = 0.72 on 5 df — not significant** (|t| would need to exceed 2.57 at p = 0.05).
Per-pair: −0.31, +6.04, −3.18, +4.23, −1.36, +0.69. As a percentage: **+2.3%,
not +21.8%.** PP512: +0.8%, sem 9.33 — also nothing.

**The variance-collapse claim does not replicate either.** The earlier result
reported legacy sd 0.30 against default sd 2.70 and concluded "the B70's
run-to-run instability is caused by that code path." Interleaved, both arms have
**sd 2.19**; pooled over the matched 11-run subsets, legacy is the *noisier* arm
(2.55 vs 1.83), and against the full 21-run default sample the gap widens
(2.55 vs 1.46).

**On the B50 the flag does nothing** — 32.06 → 32.36 tg, inside noise. That half
of the earlier finding replicates.

### What the flag actually does here — verified, not assumed

With `GGML_SYCL_MUL_MAT_ROUTE_TRACE=1`, routing is **identical** in both arms:

```
backend=legacy kernel=MMQ_COALESCED   36     (both arms)
backend=legacy kernel=ONEDNN_AOS       6     (both arms)
entry 50 / graph 50 / selected 14 / dispatch-legacy 14 / dispatched-legacy 14
```

On GPT-OSS the MUL_MAT path **already selects `backend=legacy` by default**. The
flag removes only host-side preamble (`ggml_sycl_resolve` plus oneDNN
eligibility) ahead of the same fall-through. The proposed *mechanism* is sound;
the disagreement is purely about magnitude.

> **Trap for anyone repeating this.** The `[MUL-MAT-ROUTE] unified` line inside
> the `!force_legacy` block prints **zero times in both arms** — it sits in a
> oneDNN sub-branch MXFP4 never enters, so it is useless as a flag-liveness
> probe. Use the routing tallies above.

> **The flag is presence-tested, not value-tested.** At
> `ggml/src/ggml-sycl/ggml-sycl.cpp:51354`:
> ```cpp
> static bool force_legacy = (std::getenv("GGML_SYCL_UNIFIED_FORCE_LEGACY") != nullptr);
> ```
> **`GGML_SYCL_UNIFIED_FORCE_LEGACY=0` ENABLES the bypass.** To disable it, unset
> the variable (`env -u GGML_SYCL_UNIFIED_FORCE_LEGACY`). The `=1` spelling used
> throughout the docs implies a value check that does not exist. It is also
> `static`, so it latches on first evaluation — per-process only.

**Do not change any default on the strength of this.** Two independent sessions
disagree about the effect's sign and size on GPT-OSS — and on Mistral the flag is
catastrophic, as the next section measures.

### On Mistral the same flag costs ~⅔ of prompt processing

The GPT-OSS null result is **workload-specific and must not be generalised.**
Interleaved, 5 pairs per device, Mistral 7B Q4_0 FA-on, same build:

| device | metric | default | `FORCE_LEGACY` | paired change |
|---|---|---:|---:|---:|
| B70 | PP512 | 2495.42 ± 62.88 | **835.67 ± 3.43** | **−66.5%** (t = −58.9) |
| B70 | TG128 | 107.66 ± 1.06 | 105.36 ± 1.50 | −2.1% (t = −2.6) |
| B50 | PP512 | 1187.83 ± 18.79 | **357.26 ± 0.66** | **−69.9%** (t = −100.1) |
| B50 | TG128 | 46.53 ± 0.19 | 46.43 ± 0.11 | −0.2% (t = −1.3, ns) |

The arms do not overlap at all. Token generation is untouched; the entire loss is
in prompt processing, on both cards.

**Why GPT-OSS showed nothing and Mistral collapses** — route tallies, not
inference:

```
Mistral, default :  794 backend=unified kernel=MMQ_AOS        (400 unified-block traces)
Mistral, legacy  : 1191 backend=legacy  kernel=MMQ_COALESCED  (  0 unified-block traces)

GPT-OSS, default :   36 backend=legacy  kernel=MMQ_COALESCED  (  0 unified-block traces)
GPT-OSS, legacy  :   36 backend=legacy  kernel=MMQ_COALESCED  (  0 unified-block traces)
```

On GPT-OSS MXFP4 the flag is a **no-op** — MUL_MAT already routes to legacy, so
there is no oneDNN path left to lose, which is exactly why its A/B came back
null. On Mistral Q4_0 the default genuinely routes `backend=unified`, and the
flag diverts it to `backend=legacy`, forfeiting the oneDNN prompt-processing
path. A null result on one model is not evidence the flag is inert.

**The whole caveat in one line:** the flag's cost depends entirely on *which
routing decision that model's MUL_MAT would otherwise have made*. Same flag,
opposite consequences.

> ### Do not read the GPT-OSS null as "the flag is harmless"
> Setting `GGML_SYCL_UNIFIED_FORCE_LEGACY` globally on the strength of a null
> GPT-OSS result destroys Mistral prompt processing by a factor of three.

**This was already on record and had been missed.** The superseded B580 table
further down this document has always carried:

```
| PP512 (Level 0, all VRAM) | ~1700 | default no-FA bench path |
| PP512 (legacy)            | ~159  | GGML_SYCL_UNIFIED_FORCE_LEGACY set |
```

A ~10x Mistral PP collapse under this flag, recorded on B580-era hardware with no
build SHA, date, or rep count. It is **not** a figure this session measured, and
its magnitude is unverified on current hardware — the measured collapse here is
~3x (B70) and ~3.3x (B50), not ~10x, so treat ~159 as directionally
corroborating and numerically historical. What matters is that the *mechanism*
was documented long before this session and the plan still spent a full task
treating the oneDNN-PP downside as speculative.

This is the measured basis for the recommendation above. Earlier revisions of
this document asserted the oneDNN-PP downside on plausibility; it is now
quantified.

### The unresolved part — stated rather than smoothed over

The two sessions disagree on **both arms**, in opposite directions:

| | default tg128 | `FORCE_LEGACY` tg128 |
|---|---:|---:|
| earlier session (sequential blocks) | 37.27 ± 2.70 [32.58–41.11] | 45.41 ± 0.30 |
| this session (default 21 runs, legacy 11) | 43.57 ± 1.46 [40.18–46.27] | 43.25 ± 2.55 |

This session's *default* arm lands near the earlier session's *FORCE_LEGACY* arm.
**Ruled out as the cause:** the build. The only code commit between the two
measurement sets (`f7d59875f`) is comment-only on every hot path; its sole
functional change is an early return for a **negative device id** in a
diagnostic, unreachable in normal operation. **Not yet explained:** why the
earlier default arm was both slower and three times noisier. Until that is
understood, treat B70 tg128 as a quantity that can shift ~15% between sessions
for reasons not yet identified, and do not build a tight guardrail on it.

---

## Guardrail status

**No numeric B70 guardrail is being set by this document**, and the reason is
the spread, not the effort:

- **PP512 is stable enough** (cv 0.8% over 21 runs, min 1384.81) — but the
  earlier session saw 1353.74 ± 64.52 with a min of **1233.51**. Across sessions
  the honest floor is ~1200, which is so far below the working mean that it
  would catch only catastrophic failures.
- **TG128 is not stable enough.** Two sessions disagree by 16% on the mean. Any
  floor tight enough to be useful (say >39) would have fired constantly during
  the earlier session's perfectly healthy runs.

Setting a guardrail now would encode one session's conditions as a correctness
criterion. The prerequisite is explaining the session-to-session tg shift above,
not collecting more runs.

**Mistral is the better guardrail candidate for the B70** — its spread is far
tighter (PP cv 2.5%, TG cv 1.0%, versus GPT-OSS's 3.3% TG and a 16% cross-session
disagreement), and its B50 values reproduce their historical figures, which
GPT-OSS's do not. What it still lacks is a **second independent session**: these
are 5 runs from one sitting, and the whole point of the GPT-OSS failure above is
that one sitting can mislead. Re-measure Mistral on a separate boot before
proposing a number.

For orientation only — **not gates** — this build on clean cards delivers:

| model | B70 | B50 |
|---|---|---|
| GPT-OSS 20B MXFP4 | ≈ 1410 PP512 / ≈ 43 TG128 | ≈ 894 PP512 / ≈ 32 TG128 |
| Mistral 7B Q4_0 | ≈ 2495 PP512 / ≈ 108 TG128 | ≈ 1188 PP512 / ≈ 47 TG128 |

### Open regression: the B50 GPT-OSS PP gap against its historical evidence

⚠️ **Read the amendment at the end of this section before quoting the ≥1100
figure. It is no longer a guardrail anywhere, and resurrecting it as one has
already caused three false-regression scares in a single session.**

`CLAUDE.md` **used to** record the B50 GPT-OSS 20B MXFP4 FA-on guardrail as
**≥1100 PP512 and ~50+ TG128**, citing restored-fast-path evidence of ~1255
PP512 / 52 TG128, and this document previously listed ~926 PP512 / ~48 TG128 as
"current".

Measured on this build: **893.77 PP512 / 32.06 TG128.**

That is **3.5% below the previously documented ~926 PP512**, **18.7% below the
≥1100 PP512 guardrail** (28.8% below the 1255 restored-fast-path evidence), and
**36% below the ~50+ TG128 guardrail**. An earlier task
independently measured 895.47 PP512 / 31.02–33.22 TG128 on the same card, so this
is reproducible and not an artifact of this session.

**The regression is specific to GPT-OSS, not to the card.** The same B50 on the
same build reproduces its historical Mistral figures (~1197 → 1187.83 PP512,
~44 → 46.53 TG128). So the card, the driver install and the general SYCL path
are all delivering expected throughput; whatever regressed lives on the GPT-OSS
/ MoE path.

**Split the shortfall into what is attributed and what is not**, so a bisect
starts in the right place:

| component | status | evidence |
|---|---|---|
| **TG**, ~50+ → ~32 | **partly attributed to the driver** | 26.27 costs ~8.6% TG vs 26.22 on this exact card and model (26.22: 899.40 PP / 32.81 TG → 26.27: 884–893 PP / 29.5–30.7 TG). Measured with the *same binary* either side of the driver change |
| **PP**, ≥1100 → ~894 | **UNATTRIBUTED** | the driver costs only ~1.4% PP, so it explains essentially none of this gap. Measured 893.77 sits squarely inside the 26.27 band |

So the driver is a real but **partial** contributor on the TG axis and a
non-explanation on the PP axis. **The PP gap is where a bisect should start** —
against the build that produced 1255/52 — not the TG one.

> **Driver rollback is not available via `apt`.** The PPA carries only the newest
> build and the upgrade deleted the prior `.so`. Snapshot the `.deb` before any
> future driver change; treat the driver as a pinned, tuned dependency rather
> than something to keep current.

**These numbers are reported as a regression, not adopted as the new B50
baseline.** The residual cause may predate this plan. Do not "fix" the
discrepancy by lowering a guardrail.

#### Amendment 2026-08-08: the ≥1100 / ~50+ figures are RETIRED as a gate

The sentence above originally read "the documented guardrails stand." That is no
longer accurate about the ≥1100 PP512 / ~50+ TG128 pair specifically, and the
correction matters in the opposite direction from the rest of this section.

`CLAUDE.md` **removed** that guardrail on 2026-07-25 on the grounds that it
predates the 26.27 driver: against it, a healthy B50 (~894–902 PP512) reads as an
~18% catastrophe, and it triggered three separate false-regression scares in one
session. Its current text is explicit — *"A `≥1100 PP512, ~50+ TG128` B50 GPT-OSS
guardrail appeared here until 2026-07-25 and was wrong… If you find it quoted
anywhere else, it is wrong there too."* This document was one of the places it
was quoted.

What survives the retirement, and what does not:

- **Not a gate:** ≥1100 PP512 and ~50+ TG128. Never block a merge, fail a run, or
  open a regression ticket on them. The same applies wherever they are still
  baked into tracker acceptance criteria — `llama.cpp-po3nd.2` and its children,
  `llama.cpp-ix58x`, `llama.cpp-aqzz3` — which a doc pass cannot reach and which
  therefore cannot be closed as written.
- **Still a gate:** the merge-certification floors in the section below, which
  are the numbers this branch is actually certified against.
- **Still genuinely open:** the *analysis*. The measured 893.77 PP512 sits ~29%
  below the 1255 PP512 restored-fast-path evidence, the driver explains only
  ~1.4% of it, and nothing has attributed the remainder. That is an unexplained
  historical gap on the GPT-OSS/MoE path, worth a bisect against the build that
  produced 1255/52 — but it is **not** a regression of this branch against a live
  guardrail, and merge certification does not turn on it.

The distinction is the whole point: a retired guardrail is not the same as a
resolved question. Retiring the number does not close the investigation, and the
investigation does not license reinstating the number.

---

## Merge-certification performance gate (plan Task 20 step 6)

The numeric conditions under which
`docs/plans/2026-08-02-sycl-merge-readiness.md` certifies this branch. They are
stated here so the gate is read from the baseline document rather than from a
task's acceptance criteria — several of which still carry the retired figures
above.

**Matrix.** Five separate `llama-bench` processes per arm, four arms
(B70/B50 × Mistral 7B Q4_0 / GPT-OSS 20B MXFP4), `-p 512 -n 128 -fa 1 -r 5 -v`,
selector pinned per card, each call through the plan's `run_gpu` wrapper so
memory settlement is enforced between runs. `-v` is mandatory: without it
`llama-bench` installs a null log callback and the free-VRAM line never appears.

**B50 — explicit floors.** Five-process mean must be at least:

| model | PP512 floor | TG128 floor |
|---|---:|---:|
| GPT-OSS 20B MXFP4 | 849 | 30.4 |
| Mistral 7B Q4_0 | 1128 | 44.6 |

**B70 — no numeric floor is authorized.** This document does not license one.
The test is band membership against the recorded historical min–max:

| model | PP512 band | TG128 band |
|---|---|---|
| GPT-OSS 20B MXFP4 | 1600–1810 | 38.0–46.5 |
| Mistral 7B Q4_0 | 2850–3200 | 95.0–112.0 |

*(Bands refreshed 2026-08-26 under owner ruling, llama.cpp-kzug: the previous
rows — GPT-OSS 1384.81–1434.14 / 40.18–46.27, Mistral 2425.24–2594.58 /
106.57–109.15 — predated the oneDNN-batched MoE PP default-ON flip
(llama.cpp-iikr) and a master pp improvement; in the Phase C paired
certification BOTH binaries exceeded the pp bands by ~20% and missed the
Mistral tg band identically. New anchors: perf-final paired data at
410433dd5, widened to the documented B70 noise.)*

A B70 mean outside its band **blocks merge and opens an owner-reviewed
baseline/regression task**. It does not authorize inventing a floor, and it does
not authorize lowering one.

**Free VRAM must be checked on every run**, from the `-v` log: about 32602 MiB
(B70) and 16250 MiB (B50). A B70 run reporting ~13.8 GB is confounded by another
tenant and must be discarded, not rationalized.

**No quiet-host precondition** (owner ruling, 2026-08-07). The host's ambient
load — roughly 60, from Emby, the `ws2022ci` qemu VM and Frigate's ffmpeg — is
its permanent operating state. Run the matrix under it; never defer waiting for
quiet. If an arm misses its floor or band, discriminate load from regression with
an interleaved paired A/B against a known-good comparator build on the same card,
model and host state. Paired ratio within noise means load-depressed (file the
owner-reviewed baseline task with the pairing attached); branch consistently
slower within pairs means a real regression and blocks merge. Absolute numbers
taken under load still must not become new baselines.

### Fail-closed parsing — required procedure, and its current gap

The gate above is only as good as the step that reads the logs, and reading them
by eye fails **open**: a missing arm, a truncated log, or a run that emitted no
`-fa 1` row all look the same as a clean pass. The plan therefore requires a
parser that:

1. extracts the `-fa 1` PP512 and TG128 rows from each `llama-bench -v` log;
2. asserts **exactly five samples per arm** — a short arm is an error, not a
   smaller sample;
3. asserts the free-VRAM line is present and within the expected band for that
   selector;
4. computes the per-arm mean and compares it against the floor or band above;
5. **exits non-zero on any missing, short, or unparseable sample** — never
   reports a verdict it could not compute.

Point 5 is the fail-closed property and the reason the parser exists. An empty
grep over an empty capture returns clean forever; the parser must be able to say
"I could not measure this", and that must be a failure.

### `scripts/parse-sycl-bench-matrix.py` — the implementation

Stdlib-only Python, invoked directly by the lead. It is deliberately **not** a
registered CTest target: it reads evidence, it is not a test.

```sh
# after the matrix has run
python3 scripts/parse-sycl-bench-matrix.py --dir artifacts/perf-final

# verify the parser itself before trusting its verdict (see below)
python3 scripts/parse-sycl-bench-matrix.py --self-test

# explicit arms, if the logs are not in the conventional layout
python3 scripts/parse-sycl-bench-matrix.py --arm b50-mistral=a.log,b.log,c.log,d.log,e.log ...
```

`--dir` expects `<arm>-<n>.log` (or `.txt`) for n in 1..5, with arms named
`b70-mistral`, `b70-gptoss`, `b50-mistral`, `b50-gptoss` — the layout plan step 6
already writes.

**Long-prompt matrix (plan task L4, llama.cpp-z0wt).** `--matrix long-prompt`
switches to a second, independent matrix: twelve arms
`<card>-<model>-pp<pp>` for card in `{b70,b50}`, model in
`{mistral,gptoss,gemma4}`, pp in `{2048,8192}`, same five-process-per-arm
shape (`llama-bench -p <pp> -n 128 -fa 1 -r 5 -v`). It is **report-only**: no
floor or band has been declared for it (a new guardrail needs an owner
ruling), so it can only ever exit 0 (input clean) or 2 (input gap) — exit 1
is structurally unreachable for this matrix, and the report says so
explicitly. `--table` (long-prompt only; error exit 2 combined with
`--matrix merge-cert`) additionally prints the markdown rows for the Long-Prompt
Baselines section above (whose rows this command produced), derived from the
same parsed samples as the report, never re-parsed:

```sh
python3 scripts/parse-sycl-bench-matrix.py --matrix long-prompt \
  --dir artifacts/perf-<sha>-longprompt --table
```

The parser only produces the rows; the measured rows live in the Long-Prompt
Baselines section above and were pasted from this command's output.

**`--partial-arm ARM=REASON`** (repeatable, long-prompt only; error exit 2
combined with `--matrix merge-cert`) accepts 1..runs-1 samples for one
declared arm that could not be fully measured — e.g. a GPU fault mid-sweep —
so the real data it does have is reported rather than discarded, with its
report line reading `PARTIAL (n=k of runs)` and its `--table` cells reading
`mean (n=k, REASON)`; a zero-sample arm (nothing to report) or an
already-complete arm (the flag would be stale) under that name is still
exit 2.

**Exit codes, and why there are three rather than two:**

| exit | meaning | what to do |
|---:|---|---|
| 0 | every arm present, parseable, and within its floor/band | proceed |
| 1 | **VERDICT FAIL** — everything parsed, and a mean missed its gate | discriminate load from regression with an interleaved paired A/B; a B70 miss opens an owner-reviewed baseline task |
| 2 | **INPUT/PARSE FAILURE** — no verdict could be computed | fix the inputs and re-run the matrix; **this is not a pass and not a fail** |

"The branch is slow" and "I could not measure the branch" are different facts,
and collapsing them into one non-zero code is how a missing arm gets triaged as
a performance problem.

**Stream routing is part of the contract**, so a caller that captures only
stdout cannot mistake an error for a result: stdout carries results (the
per-arm means table, and a `PASS` verdict), stderr carries every diagnostic
that accompanies a non-zero exit. **Exit 2 writes nothing at all to stdout** —
no verdict was computable, so there is no result to report. The `--self-test`
asserts this per case rather than taking it on trust; a mutation routing one
diagnostic back to stdout fails every exit-2 case at once (a precise pass
count is intentionally not repeated here — it drifts every time a case is
added, which is exactly the trap this note is warning about).

Every one of these is exit 2, not a smaller sample: a missing file, an empty
file, an arm with fewer than five logs, an arm entirely absent, a results
directory that does not exist, a directory that exists but is empty, an
unparseable `t/s` cell, a table with no `fa` column (i.e. not the `-fa 1`
matrix), a log with no `- NNNNN MiB free` line (i.e. run without `-v`), a run
whose free VRAM is below the contamination floor, `--table` combined with
`--matrix merge-cert`, (long-prompt `--table` only) a sample with no achieved
`n_ctx` at all, the five processes of one arm disagreeing on the achieved
`n_ctx`, or an achieved `n_ctx` below the arm's own prompt length,
`--partial-arm` combined with `--matrix merge-cert`, naming an arm that isn't
declared, naming an arm with zero samples, or naming an arm that already has
the full sample count (the flag would then be stale), and a `--partial-arm`
string with no `=` at all, an empty arm name, an empty reason, a reason
containing `|` or a newline (either sits verbatim in a markdown table cell,
where it would split the row into extra columns or extra lines instead of
staying inside one), or one that repeats an arm already given (the later
reason would otherwise silently win) — never a silent default or a lingering
flag for any of these.

**Verify the parser before trusting it.** `--self-test` runs it against the
committed fixtures in `artifacts/task18-parser-fixtures/` and must report
**31/31** (ten cases for the merge-cert matrix, nine for long-prompt and
`--table`, five for `--partial-arm` through `evaluate()`, and seven
exercising `parse_partial_arms()`'s own parsing directly — the self-test
prints its own total, so this figure is not hand-maintained). The cases
exist to prove the parser returns *all three* exit codes — including a
below-floor fixture that must produce exit 1 — so that a `PASS` is a
measurement rather than the only answer it is capable of giving. A checker
nobody has seen fail is
indistinguishable from a checker that cannot fail.

> ⚠️ **The free-VRAM floors are contamination detectors, not precision checks,
> and the documented B50 figure does not match reality.** This document states
> "~16.2 GB free on the B50", but the only two committed real B50 `-v` captures
> (`captures/16-soak-mistral-bench-r30.err`, `captures/17-soak-gptoss-bench-r15.err`)
> both report **14677 / 14679 MiB free on a healthy card**. A check pinned to the
> documented figure would fail every healthy B50 run — the same shape as the
> retired ≥1100 guardrail, a stale number manufacturing a false alarm. The
> discrepancy is unresolved (16250 is suspiciously close to the card's ~16304 MB
> *total*, so the documented value may be a total rather than an observed free),
> so the parser defaults to floors that catch gross contamination — 30000 MiB
> (B70) and 14000 MiB (B50) — and exposes `--min-free-mib b70=NNNNN`. **No
> committed B70 `-v` capture exists at all**; the B70 floor is derived from the
> ~32602 MiB figure here and should be tightened once a real capture lands.

> ⚠️ **The matrix itself has not been run.** `artifacts/perf-final/` does not
> exist, so there are no results to parse yet — the parser is verified against
> fixtures only. Until Task 20 runs the matrix, this gate is unmeasured, and an
> unmeasured gate must never be recorded as passed.

Historical note on what *not* to copy: `captures/soak_analyze.py` prints
`NO SITE ROWS -- capture is VOID, not clean` on empty input but **exits 0 on
every path**. It is fail-loud, not fail-closed — fine for a human reading its
output, useless in a gate that checks a status code.

---

## SUPERSEDED — Arc B580 (card removed 2026-07-24)

> **Hardware no longer installed.** Retained as valid history for the B580 only.
> These figures gate nothing and must not be used as B70 targets.

Mistral 7B Q4_0, Arc B580:

| Metric | tok/s | Notes |
|--------|-------|-------|
| PP512 (Level 0, all VRAM) | ~1700 | default no-FA bench path |
| TG128 (Level 0, all VRAM) | ~81 | MMVQ fast-path, SOA layout, graph replay, SCRATCH TLSF zone |
| TG128 (no graph) | ~70 | MMVQ fast-path alone (graph adds ~13%) |
| PP512 (Level 3, 30% budget) | ~269 | 15/33 GPU layers, rest on CPU |
| TG128 (Level 3, 30% budget) | ~14 | CPU offload via fit_params |
| PP512 (legacy) | ~159 | `GGML_SYCL_UNIFIED_FORCE_LEGACY` set — a ~10x PP collapse; see the Mistral FORCE_LEGACY section, where the same mechanism is measured on current hardware |
| TG128 3-device (B580+B50+CPU) | ~27 | `GGML_SYCL_SPLIT_RATIO="60,32,8"` tensor split |
| TG128 (persistent TG, phase) | ~30 | `GGML_SYCL_PERSISTENT_TG=1` (experimental) |
| TG128 (persistent TG, DAG) | ~19 | `GGML_SYCL_PERSISTENT_TG=1` + `PHASE=0 DAG=1` |

A B580 record of `5b206c499-dirty` at **2173.92 PP512 / 88.42 TG128** (Mistral
7B Q4_0, FA-on) appears in `docs/backend/SYCL.md`. Same status: B580 history.

GPT-OSS 20B MXFP4 on the B580: **~66 PP512 / ~17 TG128** — its small VRAM budget
caused heavy memory pressure on this model.

The three-device split figure above involves a card that no longer exists.

⚠️ **The "B70↔B50 P2P has not been re-tested" hedge that stood here is RETIRED.**
It was re-verified on the B70 on 2026-07-31 and the answer is settled: **there is
no direct P2P between the two discrete cards**, and the cause is PCI topology
rather than a property of either card — different CPU root ports (`00:06.0` vs
`00:06.3`), no shared upstream bridge, so the kernel refuses peer DMA outright.
A 256 KiB direct device-to-device USM copy fails **both** directions with
`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY` on a card with 31.89 GiB free, and
`can_access_peer` returns false both directions. Note that
`ext_oneapi_enable_peer_access()` returns OK anyway — it is not a capability
check. Full account in `CLAUDE.md`, "Patched compute-runtime & P2P topology".
Consequently host-bounce (`level_zero:0,1`) remains the only multi-device
transfer path and `GGML_SYCL_MOE_MULTI_GPU` stays opt-in.

---

## Historical — Arc Pro B50, ECC disabled

Mistral 7B Q4_0 (card still installed; these predate the current build):

| Metric | tok/s | Notes |
|--------|-------|-------|
| PP512 (Level 0, all VRAM) | ~1197 | default no-FA bench path, ECC disabled |
| TG128 (Level 0, all VRAM) | ~44 | Coalesced/SOA MMVQ, 70 W power cap |

⚠️ **RETIRED 2026-08-08 — the warning that stood here was wrong in both
directions.** It read: *"Do not use `GGML_SYCL_FA_ONEDNN_ALLOW=1` to restore
Mistral PP numbers. It can raise PP throughput, but the deterministic completion
gate produces incorrect output with the current `nc != D` contiguity
fast-path."* Both clauses are false:

1. **The variable does not exist.** `3c8f296fd` (2026-05-15) removed the
   `getenv("GGML_SYCL_FA_ONEDNN_ALLOW")` bypass **and added that warning in the
   same commit** — it documented a footgun it had just deleted. Setting the name
   today is a no-op. Both sites this note first listed as stale prose have since
   been corrected and are now history rather than advice:
   `ggml/src/ggml-sycl/fattn.cpp:2803-2807` states outright that "That getenv was
   removed in `3c8f296fd` and the materializer landed in `16a241dd1`; the
   variable no longer exists anywhere, so do not reintroduce it as a 'safety'
   switch", and `docs/backend/SYCL.md:897` carries its own correction. The last
   live settings of the dead name — one test leg and two lines of
   `scripts/validate-kkxtv7-sycl.sh` — were removed under `llama.cpp-ivue`.
2. **oneDNN SDPA is on by default and Mistral uses it, with no correctness
   penalty.** `16a241dd1` (2026-05-30) added the `MATERIALIZE_REQUIRED` path, so
   nc≠D GQA is no longer rejected. Disabling it costs ~39% of PP512 (1.63x
   slower) on an interleaved paired B50 A/B.

The real variable is **`GGML_SYCL_FA_ONEDNN`** (default ON; `=0` disables).
Full derivation in `CLAUDE.md`, "Performance Expectations".

Multi-device (`level_zero:0,1`) GPT-OSS throughput is still **TBD**; direct P2P
is unavailable, so host-bounce transfer paths are required.

## 2026-08-26 — Phase C upstream b10630 merge landed (history append, NOT a gate change)

Paired interleaved certification at landed tip `410433dd5` vs pre-merge master
`fbdb31f43` (4 arms x 5 pairs, bench-guard wrapped, ambient load ~60; evidence
`artifacts/merge-b10630/perf-final/` in the retained merge worktree):

| arm | pre-merge mean | landed mean | verdict |
|-----|---------------:|------------:|---------|
| B70 Mistral pp512 / tg128 | ~3018 / ~101.9 | 3018.33 / 101.34 | parity |
| B70 GPT-OSS pp512 / tg128 | ~1717 / ~40.5 | 1712.42 / 40.22 | parity (cand >= pre in 4/5 pp pairs) |
| B50 Mistral pp512 / tg128 | ~1293 / ~46.7 | 1290.82 / 46.67 | parity |
| B50 GPT-OSS pp512 / tg128 | ~857 / ~32.3 | 852.40 / 31.92 | parity (post-qfae fix) |

Notes: (1) the −3.5% GPT-OSS PP deficit the first pass caught was upstream's
broken nextn last-layer crop, fixed at `2e6dc4782` (llama.cpp-qfae) and
verified to parity with seed-pinned equal-work pairs; (2) the parser's B70
bands are stale-low — both binaries EXCEED the pp bands by ~20% and miss the
tg band identically — refresh is owner-review task llama.cpp-kzug; these rows
are history, not new floors; (3) absolute values under ambient load are not
baselines (standing rule).

## Orientation figures and guardrail history moved from `CLAUDE.md` (2026-11-16)

This section holds the text that `CLAUDE.md` carried under "Performance Expectations" and
"Regression Baselines (hard guardrails)" until 2026-11-16. `CLAUDE.md` now keeps the guardrail rule
and the gate figures in a few lines, and points here. The moved text is unchanged. In it, "this
file" means `CLAUDE.md` as it stood before that date. It overlaps "Guardrail status" above. Where
the two differ, the tables in this document are the gate.

Note, checked 2026-11-16: the loaded driver is 26.44 since 2026-11-14 (see
`docs/backend/compute-runtime.md`). The figures below were measured on the driver named beside
them and have not been re-validated on 26.44.

### Performance Expectations (as it stood)

Full tables, run counts and spreads live in `docs/backend/sycl-perf-baselines.md`.
**Gate against that document, not this one.** Orientation figures, `-p 512 -n 128`,
driver 26.27:

| card | model | PP512 | TG128 |
|------|-------|------:|------:|
| Arc Pro B70 (`level_zero:0`) | GPT-OSS 20B MXFP4 | ~1415 | ~44 on 26.27 — **~39-40 on 26.31, see Regression Baselines** |
| Arc Pro B70 (`level_zero:0`) | Mistral 7B Q4_0 | ~2495 | ~108 |
| Arc Pro B50 (`level_zero:1`) | GPT-OSS 20B MXFP4 | ~894 | ~32 |
| Arc Pro B50 (`level_zero:1`) | Mistral 7B Q4_0 | ~1188 | ~47 |

Re-measured 2026-07-25 at `79ae63559` (machine under load): B70 1397.55/47.79 and
2513.76/108.94; B50 902.26/36.55 and 1200.21/46.94. Seven of eight at or above
baseline, so the table above is current.

**B70 tg128 is the noisy axis** — cv 3.3% over 21 runs, range 40.18–46.27. Ignore
B70 tg differences below ~10% between single runs. The B50 is steady (cv 0.7% tg,
0.3% pp), so a B50 move of a few percent is real.

Any **B580** figure in older notes is history — that card was replaced by the B70.
Measuring a B70 against a B580 target makes a healthy run look catastrophic.

⚠️ **`GGML_SYCL_FA_ONEDNN_ALLOW` does not exist, and the warning that used to
stand here was wrong in both directions.** It read: *"Do not use
`GGML_SYCL_FA_ONEDNN_ALLOW=1` to restore Mistral PP numbers — it can raise PP
throughput, but the deterministic completion gate produces incorrect output with
the current nc!=D contiguity fast-path."* Corrected 2026-07-30. Every clause of
that is now false:

1. **No such variable.** Commit `3c8f296fd` (2026-05-15) *removed* the
   `getenv("GGML_SYCL_FA_ONEDNN_ALLOW")` bypass **and added that warning in the
   same commit** — it documented a footgun it had just deleted. Setting it today
   is a no-op; verified, the Mistral gate emits the identical correct
   `1, 2, 3, 4, 5, 6, 7, 8, 9, 10` with and without it. The name survives only in
   a stale comment at `fattn.cpp` and here.
2. **oneDNN SDPA is not retired for Mistral — it is ON by default and Mistral
   uses it.** `16a241dd1` (2026-05-30) added the `MATERIALIZE_REQUIRED` path, so
   nc≠D GQA is no longer rejected: the planner
   (`fattn-onednn.cpp:140`) asks a unified-cache-backed materializer for dense
   f16 K/V, and `fattn.cpp:2618` accepts that plan alongside `DIRECT`. Confirmed
   live with `GGML_SYCL_FA_DISPATCH_DEBUG=1` — 32 dispatches per generation:
   `oneDNN MATERIALIZED D=128 ne01=16 ne11=256 H_q=32 H_kv=8` (H_q≠H_kv **is**
   the GQA shape the old note claimed corrupts).
3. **There is no correctness penalty, and disabling it is expensive.**
   Interleaved paired A/B, Mistral Q4_0 pp512 on the B50:

   | pair | default (oneDNN on) | `GGML_SYCL_FA_ONEDNN=0` |
   |------|--------------------:|------------------------:|
   | 1 | 1142.76 | 695.31 |
   | 2 | 1145.14 | 697.12 |
   | 3 | 1113.92 | 697.23 |

   **Turning oneDNN FA off costs ~39% of PP512** (1.63x slower). Taken under
   load 38 — absolute values are depressed and are not baselines, but the
   interleaved pairing makes the *ratio* sound, and the spreads are tight
   (off: cv 0.15%).

The real variable is **`GGML_SYCL_FA_ONEDNN`** (default ON; `=0` disables).
Leave it alone unless you are deliberately bisecting the attention path.

### Regression Baselines (as it stood)

Do not accept lower post-merge/post-debug numbers as new baselines (codescout
tasks `llama.cpp-aqzz3.1`, `llama.cpp-po3nd.2.45/.46`, `llama.cpp-ix58x`):

**Gate against the rows in `docs/backend/sycl-perf-baselines.md`** (reproduced in
Performance Expectations above), never against a number remembered from an older
card or an older driver. Allow the stated spread: B70 tg is noisy (±10% between
single runs means nothing), the B50 is steady.

- **B50 GPT-OSS 20B MXFP4 FA-on:** ~894 PP512 / ~32 TG128, count gate passing.
- **B70 GPT-OSS 20B MXFP4 FA-on:** ~1415 PP512 / **~39-40** TG128, count gate
  passing.
  ⚠️ **This line carried `~44 TG128` until 2026-09-17 and it was stale in exactly
  the way the `≥1100` story below describes.** `docs/backend/sycl-perf-baselines.md`
  — the document this section defers to — states in the notes under its pp512
  table: *"The documented ~44 B70 GPT-OSS tg floor predates driver 26.31; ~39-40
  is what this tree does."* Every measurement since 2026-08-18 ran on 26.31 (see
  the stale-pin correction under Patched compute-runtime). Scored against ~44, a
  healthy B70 reads as a ~10% regression — and B70 tg is the noisy axis, so a
  single run cannot tell you which it is. If you find ~44 quoted as a gate
  anywhere else, it is wrong there too.
- **B50 / B70 Mistral 7B Q4_0:** ~1188 / ~2495 PP512, ~47 / ~108 TG128.

⚠️ **A `≥1100 PP512, ~50+ TG128` B50 GPT-OSS guardrail appeared here until
2026-07-25 and was wrong** — it predates the 26.27 driver. Against it a healthy
B50 (~894–902 PP512) reads as an ~18% catastrophe. That stale figure triggered
three separate false-regression scares in one session. If you find it quoted
anywhere else, it is wrong there too.

- ~~**B580 Mistral 7B Q4_0 FA-on:** >2000 PP512, >85 TG128~~ — **SUPERSEDED, not
  a gate.** The B580 was replaced by the Arc Pro B70 and is no longer installed.
  The figure `docs/backend/SYCL.md` records (`5b206c499-dirty`, 2173.92 PP512 /
  88.42 TG128) remains valid history *for that card only*. **Do not gate on it.**

Keep these opt-in until same-build B50 GPT-OSS + B70 Mistral gates pass on
cards that pass the preflight: `GGML_SYCL_MOE_BLOCK_GRAPHLETS`, `GGML_SYCL_XMX_MOE_PP` /
`GGML_SYCL_XMX_MOE_ALLOW_UNSAFE_PP`, `GGML_SYCL_PP_PIPELINE` (the last has shown
GPT-OSS chat correctness failures).

⚠️ **The stale guardrail above is also baked into the tracker**, where the doc
pass could not reach it. `llama.cpp-po3nd.2` (epic, 42 dependents) carries both
dead figures in its **acceptance criteria**, and a June "gate audit" propagated
them into every open child (`.2.13`, `.2.21`, `.2.27`, `.2.30`, `.2.38`, `.2.45`,
`.2.46`) plus `llama.cpp-ix58x` and `llama.cpp-aqzz3`. Both conditions are now
unreachable — B50 ≥1100 PP512 exceeds a healthy card, and the B580 gate names
hardware that is no longer installed — so those tasks cannot be closed as
written. See the 2026-07-25 comment on `llama.cpp-po3nd.2`. Re-read the gate from
`docs/backend/sycl-perf-baselines.md`, never from a task's acceptance criteria.

Active regression-hunt state (commit deltas, suspect changes) lives in the
codescout task tracker. Find it with `task_search` (pass `semantic=false` — the
semantic path times out on this store); there is no single standing task id.

## 2026-11-21 upstream sync (19bc41dbb): first measurements and one resolved regression

Tree `278a6e4a3` (merge of ggml-org/master `19bc41dbb` into `a450d2c81`), driver 26.44, `llama-bench -fa 1 -v`, one
model load per command, pinned selector, under `GPU.lock`. Another session ran about 32 compiler processes during the
runs, so absolute figures carry the "builders" invalid bit; the B70 and B50 Mistral prompt-processing figures still sit
at or above the table above. Mistral gate and GPT-OSS gate pass on both cards (`scripts/sycl-canonical-gates.sh`).

| model | card | pp512 | pp2048 (ub 2048) | tg128 |
|---|---|---:|---:|---:|
| Mistral 7B Q4_0 | B70 | 3228.8 ± 26.8 | 4228.8 ± 8.5 | 109.2 ± 0.9 (`-p 0 -r 8`); 92.3 ± 7.7 in the mixed run |
| Mistral 7B Q4_0 | B50 | 1329.0 ± 3.5 | 1636.7 ± 2.3 | 44.1 ± 1.7 |
| GPT-OSS 20B MXFP4 | B70 | 1628.9 ± 36.8 | 1180.9 ± 146.2 | 36.4 ± 3.8 (mixed run); 51.2 ± 1.2 (`-p 0`, tiny context, not comparable) |
| GPT-OSS 20B MXFP4 | B50 | 550.3 ± 5.4 at ub 256 (after the fix below) | not measured | 34.69 ± 0.19 (after the fix below) |

**B50 GPT-OSS (resolved).** Paired ABBA against `a450d2c81` (pre-merge, own worktree, `-p 512 -n 128 -r 3`):

| arm | n_ubatch chosen | pp512 | tg128 | worst case at ub 512 | compute probe at n_ctx 131072 |
|---|---:|---:|---:|---:|---:|
| pre-merge, run 1 / 2 | 256 | 455.7 ± 110.7 / 423.0 ± 208.2 | 34.8 ± 0.4 / 34.6 ± 0.3 | 1445.1 MB | 404.0 MiB |
| merged, run 1 / 2 | 256 | 552.0 ± 5.2 / 424.9 ± 219.5 | none (refused) | 1522.8 MB | 543.3 MiB |

- The drop from `n_ubatch` 512 to 256 on this card is **not** from the merge: the pre-merge fork does it too (the card
  has about 1.6 GB free for compute after the planned zones). The B50 GPT-OSS figures near 870 pp512 above were measured
  at ub 512 on an earlier tree and no longer describe HEAD.
- What the merge added: the load-time compute probe (`stage=probe`, n_ctx 131072, ub 512, 93 splits) measured 543.3 MiB
  on SYCL0 instead of 404.0 MiB (+139.3 MiB). The RUNTIME zone rose 1919 -> 2059 MB, the weight zone shrank, 8 MoE
  expert layers (100.9 MB) moved to the host, and at ub 128 the context needed 1198.9 MB with 167.7 MB free, under the
  256 MB driver headroom, so creation failed.
- Cause: upstream 0bb496dbd (mixed token and embedding batches) makes the input select 3-way. The unselected branch
  ends in a node with no consumer that is never computed (`DUP` then `SET_ROWS` of `[2880, 512]`). `ggml-alloc` frees a
  node only when a consumer finishes, so that block stayed allocated to the end of the graph, next to the 128 MiB
  attention-mask copy. When the mask was freed the hole was too small for the 392 MiB logits tensor, which went above
  it: +128 MiB mask hole plus two 5.62 MiB blocks. Found by diffing the node lists of both trees (they differ only in the
  mixed path) and by disabling the mixed path (probe back to 404.0 MiB).
- Fix: `ggml_gallocr_alloc_graph_impl` frees a node that is not computed, not an output and has no consumers or views as
  soon as it is allocated. With the mixed path on, the probe is 404.0 MiB, the tg128 context is created again and tg128
  is 34.69 ± 0.19 (pre-merge 34.7). B70 tg128 after the fix: Mistral 109.5 ± 1.0 (`-p 0 -r 8`), GPT-OSS 53.3 ± 1.8
  (`-p 0`, tiny context, not comparable). Regression test: `test_unselected_branch_is_not_pinned` in
  `tests/test-alloc.cpp` (80 bytes with the fix, 88 without).
- Also fixed in the merge: CPU flash attention aborted on the F16 Q that the SYCL graph casts (`GGML_SYCL_FATTN_Q_TYPE`)
  once upstream gave F16 an F32 `vec_dot_type`; `ggml_compute_forward_flash_attn_ext_f16_one_chunk` widens an F16 Q row,
  and the SYCL baseline trait table in `cpu-traits-support.cpp` follows upstream's F16 entry.
- Gates after the fix: Mistral and GPT-OSS completion gates pass on both cards (`scripts/sycl-canonical-gates.sh`).
