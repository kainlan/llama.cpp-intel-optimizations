# Lazy-reclaim plan: second baseline capture, at master `d1c44d68e`

Captured on 2026-11-29. `d1c44d68e` is the merge commit of llama.cpp-t31w and the first master commit on which Mistral
7B Q4_0 runs a long prompt at default settings: at `9f4b7c0e3`, where the first baseline was taken
(`baseline-9f4b7c0e3.md`), both Mistral census arms were refused by name. This record adds what that one could not
hold. The plan's end-to-end validation reads the Mistral rows from here and everything else from the first record.

- Driver: Level Zero library `libze_intel_gpu.so.1.18.40734`, package 26.44, the same as the first capture.
- Each run happened once, under `GPU.lock`, with the selector pinned to one card. The kernel log shows 0 lines for
  `GT reset|guc_id|GPU hang|CAT error` after every run.
- No build ran beside any run here (`ninja=0` in every `.run` header). Host load was 3.1 to 9.5.
- "Peak GPU host backing" is the highest 2 s sample of `Shmem` plus the `/proc/meminfo` remainder while the command
  ran. It is host-wide: 3.3 to 4.1 GiB of it was there before each run.
- Rates are single runs under the host's permanent load. They are rows for this plan's own comparison, not entries
  for `docs/backend/sycl-perf-baselines.md`.

## Mistral 7B Q4_0, the raw-exit census's two arms, 4627-token prompt, 32 tokens

Command: `llama-completion -m mistral-7b-v0.1.Q4_0.gguf -f deep-prompt.txt -n 32 --seed 42 --temp 0`, no `-c`, with
`GGML_SYCL_EXT_ALLOC_TRACE=1 GGML_SYCL_COUNTER_DUMP=1 GGML_SYCL_OFFLOAD_STATS=1 GGML_SYCL_TUNING_CACHE=0`. Prompt:
`deep-prompt.txt` (md5 prefix `860615ab74d6`). The runs were made by t31w's merge gate on its merge commit, before
master moved; they were not repeated for this record. Context 32768 (the model's default), `n_ubatch` 2048 (auto:
`tried 512,1024,2048; ladder exhausted`).

| figure | B50 (`level_zero:1`) | B70 (`level_zero:0`) | source |
|---|---|---|---|
| exit code, census score | 0, valid | 0, valid | `baseline-d1c44d68e/mistral-b{50,70}.score.txt` |
| prompt processing | 1354.85 t/s (4627 tokens, 3415.13 ms) | 3256.27 t/s (4627 tokens, 1420.95 ms) | `.census.txt` |
| decode | 39.16 t/s (31 runs) | 86.54 t/s (31 runs) | `.census.txt` |
| `[EXT-ALLOC]` rows, all with an arena active | 8 | 6 | `.ext-alloc.txt` |
| zone plan refusals, cascade misses, unattributed refusals | 0, 0, 0 | 0, 0, 0 | `.score.txt` |
| graph-entry refusal lines | 0 | 0 | `.census.txt` |
| the 448 MiB compute buffer (458752 KB) | a raw hold spill (`hold_spills_raw=1`), one WARN line | in the arena's KV zone (`hold_spills_kv_zone=1`) | `.score.txt` |
| peak GPU host backing | 9,737,932 kB | 9,548,992 kB | `.run` |

Each arm's whole log is `baseline-d1c44d68e/mistral-b<card>.census.txt`: the census writes it as `<arm>.log`, a name
the repository ignores, so it is committed under this one.

The B50 row's raw hold spill is the allocation the plan's Task 22b decides on. The B50's `[EXT-ALLOC]` rows hold two
more groups than the B70's: the 448 MiB backend buffer (`ggml-sycl.cpp:52973`, 469,762,048 bytes) and one 7,315,200
byte allocation (`ggml-sycl.cpp:124084`).

## Qwen3.8 flash-next text hashes on this commit: unchanged

t31w moves the dense f16 dequant temporary into the RUNTIME zone, an allocation change merged from outside the plan,
so its merge gate ran the first record's two Qwen3.8 arms once each on `d1c44d68e` (same commands, prompts and
environment as `baseline-9f4b7c0e3.md`).

| arm | exit | output text md5 (first 10 hex) | first record | prompt processing | decode | peak GPU host backing |
|---|---|---|---|---|---|---|
| QD (default placement, 640 tokens) | 0 | `4c9e55fa81` | `4c9e55fa81` | 192.01 t/s (4065 tokens) | 21.15 t/s (301 runs) | 64,850,912 kB |
| QS (swap and spread placement, 128 tokens) | 0 | `faacbed8de` | `faacbed8de` | 137.68 t/s (349 tokens) | 15.00 t/s (127 runs) | 77,269,660 kB |

Both hashes equal the first record's, so its text references stand. The lines above are in
`baseline-d1c44d68e/QD-QS.gate-summary.txt`; the full logs of these two arms are not committed (the texts are
byte-identical to `baseline-9f4b7c0e3/QD.out` and `QS.out`). The decode rates were taken with no build running, where
the first record's were not; the plan's decode verdict is still a paired run, not a comparison with either figure.

## QM0: Qwen3.8 default placement with the host budget forced short, B70

This is the precondition of the end-to-end check "a mapped expert through the prompt ring": it shows, on a tree
without the plan's ring change, what the forced budget does today.

Command: the QD command with `-n 32` and `-v`, and with
`GGML_SYCL_QUEUE_PROFILING=0 GGML_SYCL_MOE_EXEC_TRACE=1 GGML_SYCL_HOST_RESERVE_MB=32768`. It ran on master
`fb46a3c4e`, which differs from `d1c44d68e` in documentation only (`git diff --stat d1c44d68e fb46a3c4e`: five files
under `docs/`, `.claude/rules/` and `CLAUDE.md`), on a build of that tree. Files: `baseline-d1c44d68e/QM0.err`
(the log), `QM0.out` (the text), `QM0.run`, `QM0.summary.txt`.

| figure | value | source |
|---|---|---|
| exit code | 0 | `QM0.out` |
| `[PLACEMENT] routed host experts stay mapped` (WARN) | 2 lines (the plan is sized twice on this model): `QM0.err` 258 and 3513 | `QM0.err` |
| what the first line says | the pinned plan's 57344.0 MB exceeds the 32768.0 MB budget; a lazy table refuses it (`lazy-table-cache-below-floor`); 51811.5 MB of experts go back to the mapping; 119.5 MB of window-ring room stays held | `QM0.err` 258 |
| the second line | the same, with 52510.3 MB going back to the mapping | `QM0.err` 3513 |
| `[MOE-EXEC] device 0: stream ring unavailable: host experts left mapped by the plan` (WARN) | 1 line, `QM0.err` 9853 (`window_slots=0`, `resident_expert_bytes=12886732800`) | `QM0.err` |
| `[MOE-EXEC] layer <n>:` lines | 38, layers 9 to 46, every one `cpu (... ring-unavailable)`: 37 with `t_cpu=2989 us t_ring=3061 us`, layer 9 with `t_cpu=2731 us t_ring=2827 us` | `QM0.err` |
| `[MOE-EXEC-TRACE] stage window` lines | 0 (no layer chose the ring) | `QM0.err` |
| `[FILE-MAPPED] counters:` | 2 lines, both `stream_dma_refusals=0 device_copies_outside_materialization=0` | `QM0.err` 4069, 12592 |
| graph-entry refusal or failed-decode lines | 0 | `QM0.err` |
| segment-recording failure lines (`[SYCL-SEG] Segment ... recording failed`) | 0 | `QM0.err` |
| prompt processing | 120.76 t/s (4065 tokens, 33661.37 ms) | `QM0.err` |
| decode | 16.23 t/s (31 runs) | `QM0.err` |
| pinned pool | 6.00 GB (3 chunks) at load end, 8.00 GB before the first decode | `QM0.err` 4067, `[HOSTMEM]` |
| peak GPU host backing | 12,557,952 kB; 4,055,380 kB before the run | `QM0.run` |
| output text md5 (first 10 hex) | `293c823cf0`: recorded, not scored, because the forced budget changes the placement | `QM0.summary.txt` |

What it establishes: with the budget forced short, the host experts stay mapped, the prompt ring is unavailable, and
every layer that printed an executor line (38 of them, layers 9 to 46) runs its host experts on the CPU. So this arm
does reach "a mapped host expert that the ring cannot stage", which is the state the plan's ring tasks change. The
ring-unavailable WARN prints once per prompt, for the first such layer only, so the 38 layer lines are the evidence
for the other layers, not that line. Against QD on `d1c44d68e`, prompt processing is 120.76 t/s where QD measured
192.01 t/s, and the pinned pool is 6 to 8 GB where the first record's QD held 56 to 58 GiB.

## What merged between the two captures

`git log --first-parent 9f4b7c0e3..d1c44d68e`. The Mistral rows above stand for a base that could not run Mistral, so
every plan merge before `d1c44d68e` has to be allocation-neutral for them.

| merge | from | what it changes | allocation-neutral for the Mistral rows because |
|---|---|---|---|
| `d672fb0f6` | the plan, Task 2 | `ggml/src/ggml-sycl/tests/test-mem-handle-eviction.cpp`, one source contract, two CMake registrations | test code and registrations only; no file of the backend library |
| `63a6dd53c` | the plan, Task 3 | `tests/test-sycl-lazy-reclaim-mock.cpp`, its CMake target, one findings document | a new host-only test target; no file of the backend library |
| `d1c44d68e` | llama.cpp-t31w, outside the plan | the dense f16 dequant temporary is planned in the RUNTIME zone at the context's micro-batch | not neutral, and not required to be: it is the change that makes the rows exist |

Also in `9f4b7c0e3..d1c44d68e`, from outside the plan: the Inkling branch. It merged the first record's data commit
(`b0c8d9317`) and master was then fast-forwarded onto it, so its commits are in `d1c44d68e` and were not in the tree
the first record measured. One of them changes backend code: `8329b3191`, which batches the CPU dispatch path's Q1_0
and NVFP4 recipe tasks (llama.cpp-o1hw); with it come two test commits and one comment commit. Mistral Q4_0 has no
Q1_0 or NVFP4 weight and no routed expert, so that path does not run for these rows. It can run for the Inkling
model, so it belongs on the list of outside commits the plan's attribution step keeps.
