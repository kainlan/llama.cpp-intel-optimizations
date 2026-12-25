# Qwen4 decode ledger with the KV room on (llama.cpp-ngat)

Package 1 of [the plan](../../plans/2026-12-24-qwen4-intel-kernels-mtp-nvfp4.md). Script:
`scripts/qwen4-decode-ledger.py`. Offline test: `python3 tests/test-qwen4-decode-ledger.py`.
**No ledger has been measured yet.** The result table is empty until the lead runs the commands below.

## Decision rule (copied from the plan)

**Decision rule, fixed now:** build 2 and 3 only if gaps plus small-op time in resident layers are at least 10% of the
step. Build 4 for speed only if attention at the room's size is at least 5% of the step; otherwise build 4 only as the
kernel that 5 and 10 need. A no-go goes to the owner before any package is dropped.

## Method

- Two arms on the B70, one load each, KV room on. The plain arm gives the step time (mean of the `elapsed_us`
  differences in `manifest.json`). The profiled arm gives the kernel records and is replayed on the plain arm's tokens.
- The profiled arm runs with the graph off (`GGML_SYCL_DISABLE_GRAPH=1`): the kernel profiler does not count replayed
  graphs.
- The decode steps are the last N graph computes, N being the plain arm's step count. They must be consecutive, have
  one node count and launch in every layer. Otherwise the script refuses the capture.
- Residency comes from the load log's `[SYCL-Q4R-PLAN] expert` lines. A layer with any triplet off the card is
  hybrid. A torn or incomplete log is refused. A layer is GDN or QSA by its tensor names (`linear_attn` and
  `beta_alpha`, or `indexer` and `Kcur`).
- Classes: resident GDN, resident QSA, hybrid, rest (a node with no layer in its name), no node context. Unknown time
  is reported, never spread over the classes.
- Busy is the union of device spans in a class. A gap is idle device time before a launch, charged to that launch's
  class. A small op is a timed launch whose kernel name does not start with `mulmat.`, `moe.`, `mxfp4.`, `fattn` or `gdn.`
  (the plan does not define "small op"; this is the script's definition).
- Packages 2 and 3 are decided on a bracket. Lower bound: resident small-op time. Upper bound: lower bound plus the
  smaller of the resident gaps and the step time no timed kernel explains. `GO` if the lower bound reaches 10%,
  `NO-GO` if the upper bound does not, else `NOT DECIDED`.
- Package 4: attention device time per layer at 8,192 cells times the QSA layer count, over the plain step.

## What this cannot tell

- **A name says which call site launched the command, not which kernel ran.** The op files and `ggml-sycl.cpp` label
  their launches by family (`sycl.cpy`, `sycl.concat`, `gdn.delta_net`); `tests/test-sycl-kernel-labels.py` keeps
  them labelled and lists the exemptions. It does not read the other kernel files, and it does not see the blocking
  `mem_copy` and `mem_fill`, so time from those still shows as gaps.
- Copies recorded through `ggml_sycl_profile_record_returned_event` (`sycl.memcpy.graph_safe`) carry no host submit
  time: they add no host submit time, and one with no node context falls outside every step window.
- Graph off and profiling on change the launch set and the fusion, so launch counts and gaps are not production's.
  That gaps with the graph off are at least the replayed gaps is an assumption, not measured.
- Host wait per class is not measured. The table has host submit time only.
- Records the profiler cannot time (`Untimed`) add no busy time.

## Result (empty)

| Class | Layers | Busy us | Small-op us | Gap us | Launches | Untimed | Host submit us |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resident GDN | | | | | | | |
| resident QSA | | | | | | | |
| hybrid | | | | | | | |
| rest | | | | | | | |
| no node context | | | | | | | |

| Attention at | 1,792 | 2,048 | 8,192 | 32,768 | 131,072 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gpu_chain` median us a layer | | | | | |

Decision, packages 2 and 3: not measured. Decision, package 4: not measured.

## Commands (lead only, GPU)

Take `GPU.lock` with `sycl_lock_take`, wait for GPU host backing below 30 GiB, and run
`bash scripts/sycl-gpu-preflight.sh level_zero:0` first. Build `build/` of the tree under test with
`./scripts/sycl-build.sh test-fixed-prefix` (no source change is needed for the ledger).

```bash
source /opt/intel/oneapi/setvars.sh --force
O=/Apps/llama.cpp/.codescout/measurements/q4i-ledger-$(git rev-parse --short=10 HEAD); mkdir "$O" "$O/plain" "$O/prof"
M=/models/Qwen4-35B-A3B-Unbound-GGUF-v1.2/Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf
P=/home/kainlan/.cache/codescout/scratch/llama.cpp-b68a5f28/llama.cpp-9n44-tmp/q4i/long/a.txt
ENVS=(ONEAPI_DEVICE_SELECTOR=level_zero:0 GGML_SYCL_OP_TIMEOUT_MS=180000 LLAMA_GRAPH_RESULT_DEBUG=0
  LLAMA_QWEN4_PLE_IM2COL=1 LLAMA_QWEN4_PLE_OVERLAP=1 GGML_SYCL_F16_DOT4=tiled GGML_SYCL_CPU_Q8_ROW_GROUPS=1
  GGML_CPU_FA_F16_ROWS=1 GGML_SYCL_MOE_PP_Q8_0_HYBRID=1 GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1
  GGML_SYCL_Q4R_PLACEMENT=1 GGML_SYCL_KV_DECODE_ROOM=1)
ARGS=(-m "$M" -f "$P" -n 128 --seed 42 --temp 0 -t 4 -tb 16 -ub 512 -lv 4 -no-cnv --no-display-prompt)

env -u LLAMA_KV_ROWS_DISABLE "${ENVS[@]}" bash scripts/bench-guard.sh --log "$O/plain/log" --budget 900 -- \
  build/bin/test-fixed-prefix "$O/plain/out" - plain "${ARGS[@]}"

env -u LLAMA_KV_ROWS_DISABLE "${ENVS[@]}" GGML_SYCL_DISABLE_GRAPH=1 GGML_SYCL_KERNEL_PROFILE=1 \
  GGML_SYCL_KERNEL_PROFILE_RAW=1 GGML_SYCL_KERNEL_PROFILE_FORMAT=json GGML_SYCL_KERNEL_PROFILE_OUTPUT="$O/prof/raw" \
  GGML_SYCL_TIMELINE=summary bash scripts/bench-guard.sh --log "$O/prof/log" --budget 900 -- \
  build/bin/test-fixed-prefix "$O/prof/out" "$O/plain/out" plain "${ARGS[@]}"

journalctl -k --since "1 hour ago" --no-pager | grep -iE 'GT reset|guc_id|CAT error|GPU hang|xe.*reset'
python3 scripts/qwen4-decode-ledger.py --raw "$O/prof/raw.json" --log "$O/prof/log" \
  --manifest "$O/plain/out/manifest.json"
```

Expected in both logs: `[KV-ROOM] device 0: held the decode KV room: 10 layer slots of 8192 cells, 209715200 bytes
(200.0 MiB), 62 expert triplets displaced` and `llama_kv_room: decode steps in room form: 127`. Expected in the
profiled log only: `SYCL kernel profile (` and the warning `[SYCL] GGML_SYCL_KERNEL_PROFILE is set, so the backend's
queues carry event profiling`. The kernel log line must print nothing. The raw JSON can be hundreds of MB.

Attention timing loads no model. It needs the cell counts added to the parity test first: `git apply` the patch
`/Apps/llama.cpp/.codescout/scratch/llama.cpp-ngat-logs/attn-time-cells.patch` (it also caps the selected pools at
production's 512; `git apply --check` passes, not compiled), then:

```bash
./scripts/sycl-build.sh test-sycl-fattn-cpu-gpu-parity
ONEAPI_DEVICE_SELECTOR=level_zero:0 GGML_CPU_FA_F16_ROWS=1 LLAMA_KV_ROWS_DISABLE=1 taskset -c 0-7 \
  ./build/bin/test-sycl-fattn-cpu-gpu-parity --time-decode
```

Expected: `K1_TIME {"kv":8192,...` and the same for 32768 and 131072, a `K1_TIME_CHECK` `PASS` for each, then
`K1_TIME_DONE`. 131,072 cells hold about 2.7 GB of K and V on the card. A check failure stops the later sizes. Pass
the mean of the two `gpu_chain` medians at 8192 as `--attn-us` to the script.
