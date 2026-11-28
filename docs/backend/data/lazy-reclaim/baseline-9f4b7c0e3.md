# Lazy-reclaim plan: baseline capture at master `9f4b7c0e3`

Captured once on 2026-11-28, on a worktree of master `9f4b7c0e3` (the commit just before the lazy-reclaim plan's first
commit), before any allocation-changing task of the plan merged. The end-to-end validation of the plan compares the
finished master with the figures here, and with nothing else. A row marked "not a reference" or "not captured" has no
baseline: the matching end-to-end check reports "no baseline" and is not compared with a remembered figure.

- Build: `GGML_SYCL:BOOL=ON`, `ldd build/bin/llama-completion` shows 2 SYCL libraries, Level Zero driver library
  `libze_intel_gpu.so.1.18.40734` (`baseline-9f4b7c0e3/preflight.txt`).
- Each run happened once, under `GPU.lock`, with the selector pinned to one card. The kernel log shows 0 lines for
  `GT reset|guc_id|GPU hang|CAT error` after every run.
- Host load during the capture was 17 to 33 with one or two `ninja` builds running. Prompt-processing figures and
  everything that counts bytes, rows or tokens are unaffected. Decode speed is not: see the rows marked below.
- "Peak GPU host backing" is the highest 2 s sample of `Shmem` plus the `/proc/meminfo` remainder while the command
  ran. It is a host-wide figure: 3.7 to 6.0 GiB of it was there before each run started.
- The load log prints the pinned pool in "GB". Its chunks are 2048 MiB each, so those figures are GiB.

## QS: Qwen3.8 flash-next, swap and spread placement on, 349-token prompt, 128 tokens, B70

Command: `llama-completion -f attrib-prompt.txt -n 128 --seed 42 --temp 0 -no-cnv -v`, no `-c`, with
`GGML_SYCL_COUNTER_DUMP=1 GGML_SYCL_MOE_SWAP=1 GGML_SYCL_MOE_SPREAD_PLACEMENT=1`,
`ONEAPI_DEVICE_SELECTOR=level_zero:0`. Prompt: `attrib-prompt.txt` (md5 prefix `3e6a6975b00e`).

| figure | value | source |
|---|---|---|
| exit code | 0 | `baseline-9f4b7c0e3/QS.summary.txt` |
| output text md5 (first 10 hex digits) | `faacbed8de` | `QS.summary.txt`, text in `QS.out` |
| prompt processing | 112.10 t/s (349 tokens, 3113.31 ms) | `QS.err` |
| decode | 7.51 t/s (127 runs): **not a reference**, captured with two builds running | `QS.err` |
| peak GPU host backing | 78,576,512 kB (74.9 GiB); 3,924,324 kB before the run | `QS.run` |
| pinned pool at load end | 68.00 GiB (34 chunks) | `QS.err`, `[HOSTMEM] phase=load-end` |
| swap evicts written to the host | 5310 (14004.9 MiB) | `QS.err`, `[MOE-SWAP]` summary |
| swap admits | 5310 (14004.9 MiB), of them 3651 (9629.3 MiB) at the prompt boundary | `QS.err`, `[MOE-SWAP]` summary |
| boundaries | 129 (0 off, 0 skipped, 0 held by loans), 127 decode graphs | `QS.err` |
| reclaim summary | not printed on this tree (the plan adds it) | |

An earlier capture of the same command at `fdc64e955` measured 14.84 t/s (history, not a reference). Because this
capture ran under build load, the plan's end-to-end decode check does not read a baseline row: it is a paired run of
the base binaries and the final binaries in the order base, final, final, base.

Model: `Qwen3.8-Flash-Next-exps-IQ4_NL` (6 GGUF parts), context 262144 (the default), `n_ubatch` 512 (auto).

## QD: Qwen3.8 flash-next, default placement, 4065-token prompt, 640 tokens, B70

Command: `llama-completion -f deep-prompt.txt -n 640 --seed 42 --temp 0 -no-cnv`, no `-c`, with
`GGML_SYCL_QUEUE_PROFILING=0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`. Prompt: `deep-prompt.txt` (md5 prefix
`860615ab74d6`).

| figure | value | source |
|---|---|---|
| exit code | 0 | `baseline-9f4b7c0e3/QD.summary.txt` |
| output text md5 (first 10 hex digits) | `4c9e55fa81` | `QD.summary.txt`, text in `QD.out` |
| prompt eval time | 22553.67 ms for 4065 tokens (180.24 t/s) | `QD.err` |
| decode | 17.88 t/s (301 runs; the model stopped at 301 of 640): **not a reference**, captured with two builds running | `QD.err` |
| peak GPU host backing | 67,033,096 kB (63.9 GiB); 4,374,940 kB before the run | `QD.run` |
| pinned pool at load end | 56.00 GiB (28 chunks), 58.00 GiB (29 chunks) at the first decode | `QD.err`, `[HOSTMEM]` |

## Raw-exit census, one run per model and card

Runner: the plan's census script, long real-text prompt (`deep-prompt.txt`), trace and counter dump on. Score files,
`[EXT-ALLOC]` rows and run headers are in `artifacts/lazy-reclaim-census/9f4b7c0e3/`, beside the earlier capture
`fdc64e955/`.

| arm | exit code | valid | `[EXT-ALLOC]` arena=1 rows | arena=0 rows | `[RAW-EXIT]` lines | zone plan refusals | peak GPU host backing (kB) | load, builds |
|---|---|---|---|---|---|---|---|---|
| gptoss-b50 | 0 | yes | 76 | 0 | 0 | 0 | 20,565,484 | 17.2, 1 |
| gptoss-b70 | 0 | yes | 17 | 0 | 0 | 0 | 12,315,092 | 17.2, 1 |
| inkling-b50 | 0 | yes | 6 | 0 | 0 | 0 | 15,904,460 | 16.8, 1 |
| inkling-b70 | 0 | yes | 16 | 0 | 0 | 0 | 15,643,584 | 17.8, 1 |
| qwen-b70 | 0 | yes | 6 | 0 | 0 | 0 | 66,328,136 | 10.9, 1 |
| qwen-b50 | 134 | no | 4 (run cut short) | 0 | 0 | 0 | 15,442,288 | 15.9, 1 |
| mistral-b50 | 1 | no | 1 | 0 | 0 | 1 | 12,428,404 | 26.3, 2 |
| mistral-b70 | 1 | no | 0 | 0 | 0 | 1 | 11,063,884 | 20.2, 2 |

Every valid arm takes all of its external allocations inside the arena (arena=0 rows: 0) and no raw exit.
`inkling-b70` reports one KV-zone-full hold spill of 974542.0 KB in its `[SCRATCH-STATS]` line.

Not captured:

- **mistral-b50, mistral-b70: no baseline at `9f4b7c0e3`.** Both runs are refused by name during prompt processing:
  `[ZONE-PLAN-BUG] dev=0 zone=RUNTIME cohort=mul-mat-dequant-f16-src0 site=common.hpp:6494 bytes=117440512
  zone_used=502793472 zone_capacity=536870912`. The dense f16 dequant temporary is not in the RUNTIME zone plan at
  `-ub auto` (tracker `llama.cpp-t31w`). The Mistral rows are captured on the first master commit that holds that fix,
  and merges before it must not change allocation behaviour.
- **qwen-b50: not captured, the run aborts.** `ggml/src/ggml-cpu/ops.cpp:5355: GGML_ASSERT(i01 >= 0 && i01 < ne01)
  failed` in `ggml_compute_forward_get_rows_f16` (tracker `llama.cpp-hfoy`). The earlier capture at `fdc64e955` aborts
  at the same line (`fdc64e955/qwen-b50.abort.txt`). The lines are in `9f4b7c0e3/qwen-b50.abort.txt`.

## Files

- `attrib-prompt.txt`, `deep-prompt.txt`: the two prompts.
- `baseline-9f4b7c0e3/`: `preflight.txt`, and for QS and QD the stdout (`.out`), the log (`.err`), the runner record
  (`.run`) and the scored summary (`.summary.txt`). The lead's scratchpad path is replaced by `<lead-scratchpad>`.
- `artifacts/lazy-reclaim-census/9f4b7c0e3/`: per arm `.score.txt`, `.ext-alloc.txt`, `.run`; `prompt.md5`;
  `qwen-b50.abort.txt`.
