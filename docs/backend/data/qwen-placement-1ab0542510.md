# Qwen placement on Arc, 2026-12-17: diagnostic only

**No performance verdict.** The B70 Qwen4 plan made room for a prompt ring but the executor streamed
nothing. Diagnose that mismatch before tuning the ring kernel. The PLE cache had no evictions; enlarging it
is not the first experiment. Keep the full contexts and existing defaults. See the [survey plan](../../plans/2026-12-17-sycl-qwen-placement-review.md)
(`llama.cpp-rq4e`) and [Qwen3.8 matched results](qwen38-matched-1ab0542510.md).
[Selected B70 log lines](qwen-placement-1ab0542510.txt) include both planner passes.

## B50 control after reboot: the ring also stayed idle

[Selected records and response](qwen4-b50-1ab0542510.txt), same build and deep fixture as B70 below.
`MODEL=$Q4 PROMPT=$D/deep-prompt.txt N=64 CARD=1 arm` under the single-arm protocol, no tracing,
`level_zero:1` (`0000:09:00.0`, device 0 within this process). Context 1,048,576, batch 2,048,
auto micro-batch 512. Full-boot preflight passed before and after, guard VALID, rc 0, no builders
in 246 samples. Backing before / peak / 5 s after: 2.02 / 36.48 / 2.04 GiB. For sampler definitions
see [Qwen3.8](qwen38-matched-1ab0542510.md#reproduction-and-limits).

- The plan held 72.2 MiB for 68 slots and placed 1,695 expert triplets on device. Load-end pinned pool
  32 GiB, WEIGHT used 26.60 GiB. The executor recorded 297 CPU decisions and zero windows. The first
  `ring-unavailable` was layer 6, `p=0.06`. This untraced run does not establish the refusal reason
  (`k8nb`). As on B70, 408 PP allocation warnings are baseline comparisons, not 408 allocations
  (`fvtb`, first and last +80 MiB).
- Ten attention layers ran on CPU with 25 GiB host KV. Peak process VmLck 27.00 GiB. The 20.27 GiB
  embedding table used STORAGE with a 2 GiB cache, 57,256 misses, 8,824 hits and no evictions.
- Load 91.71 s, 4,065 input tokens at 131.78 t/s, 63 eval steps at 86.32 ms/step (11.58 t/s),
  no EOS observed. The capped output begins `[Request interrupted by thinking]` followed by a partial
  summary. Its prompt-free SHA-256 differs from the traced B70 output below. That run also saw builders.
  No matched cross-card accuracy or speed claim (`yky5`). No repeat of the B70 model load.

## After the reboot: the first ring refusal was not a failed allocation

`llama.cpp-bajw`, [trace excerpts](qwen4-ring-1ab0542510.txt). The Dec 17 19:16 local boot passed the
full-boot preflight before and after this distinct diagnostic. Same B70, build, deep fixture, cap and
context as below; added `--no-display-prompt`, `GGML_SYCL_MOE_EXEC_TRACE=1` and
`GGML_SYCL_OP_TIMEOUT_MS=180000`. Guard VALID, inner and outer rc 0. Free VRAM before launch was
32,616 MiB (cgroup capacity less usage). System GPU backing before / sampled peak / after 5 s:
2.11 / 21.69 / 3.20 GiB. A CI build began after launch (90 of 125 samples), so this is route evidence,
not a throughput result. Output SHA-256 `2c0b23c41ad43de548f9b83e9cfbffc41b5a35774e335664dba8a8c921bfb997`
excludes the prompt. No text-parity claim.

The planner again held space for 68 slots. The runtime reported `executor does not claim` with **zero**
streamable matrices, window slots, matrix bytes and requested slots. That decision never got as far as a
reserve. It did not ask for 68 slots and receive fewer. The backend also recorded a fragmented graph and
CPU attention on ten layers. The final tally was again 126 CPU decisions and no streamed windows. The
first warning is once per prompt (`moe-stream-plan.cpp:839`), and the ordinary layer log only reports a
change of choice. The displayed `p=0.06` fits two rows, not 512. This run did not enable the INFO sink
(`-lv 4` or `-v`), so the refusal reason for each full-width decision remains unknown.

**Why test split visibility next?** `moe_layer_scan_graph_topology` clears and repopulates the weight
registry for each graph (`ggml-sycl.cpp:117481`). The ring index consults that registry through
`ggml_sycl_moe_stream_layer_weight` and `ggml_sycl_moe_stream_library_claims` (`:40767,43730`). But
`moe_stream_phase::begin_layer` prepares the index at the start of a micro-batch, not at each higher
layer in a new graph (`moe-stream-plan.cpp:93`, `moe-stream-plan.hpp:678`). A split containing only
device-resident layers can therefore leave later host weights invisible to that index.

Host-only counterexample using the production `moe_stream_plan_ring_geometry` and `moe_exec_weigh`:
40 layers of 256 Q8_0 triplets, first 6,604 on device, pinned host remainder, 2,048 x 512 matrices
(down transposed), 136 MiB f16 double-buffer slot, top-8, seed rates with 23.8 GB/s H2D. Change only the
claim callback from `layer <= 2` to `layer <= 39`. Both inputs have 22,072,786,944 resident expert bytes.

| Visible layers (simulated) | Max streamable matrices per layer | Slots | Layer 26, 2 rows | Layer 26, 512 or 481 rows |
| --- | ---: | ---: | --- | --- |
| 0-2 | 0 | 0 | CPU, unavailable | CPU, unavailable |
| 0-39 | 768 | 68 | CPU, cheaper | Ring, cheaper |

This demonstrates a mechanism, not the live split boundaries or a speedup. `llama.cpp-k8nb` should compare
first-split and current-split role coverage, graph sequence and per-layer decisions at full width. Preserve
all layout, backing and lifetime checks; never reuse pointers from a previous graph.

## Before the reboot: what ran and why it cannot be scored

`master` `1ab0542510`, build 23093, IntelLLVM 2026.2.1, driver 26.44.40734.11, Linux 7.1.2,
Core Ultra 7 270K Plus. The B50 Mistral counting and GPT-OSS templated counting controls returned the expected
sequences (guard VALID, exit 0). These are observations, not a clean-boot qualification. The only pre-reboot Qwen
load was **Qwen4 v1.2 Q8_0**, B70 (`level_zero:0`, `0000:04:00.0`), via `scripts/bench-guard.sh` with an
1800 s budget and a sampling wrapper. Inner arguments, for identification, not an unattended recipe:

```text
./build/bin/llama-completion -m /models/Qwen4-35B-A3B-Unbound-GGUF-v1.2/Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf -f docs/backend/data/lazy-reclaim/deep-prompt.txt -n 64 -no-cnv --seed 42 --temp 0
```

4,065 prompt tokens, 63 eval steps, cap reached, no EOS observed. Auto micro-batch 512, batch 2,048.
Prompt echo was on; stdout SHA-256 `969743025fb8040fa64227aaf125f5f149fc63d048da1f6e68fec456c4854f50`
includes the prompt and a truncated response, not a verified reference. [Fixture](lazy-reclaim/deep-prompt.txt)
SHA-256 `2a541a51c4e4884e5975f690583bb5f66e23d8f6de7da4620c0f881097eaaa44`.
Shard sizes 38,232,743,872 and 21,760,487,616 bytes; model hashes and independent pre-run free VRAM not recorded.

- The one-hour journal check was clear, but **the full-boot preflight returned 4** after launch. Earlier xe
  engine resets include B50 on Dec 17 at 08:45:51 and B70 on Dec 10 at 04:59:47 (local). No new match during
  these runs. No further GPU loads. A VALID guard header does not supersede the boot check.
- An unrelated Cargo build started during the run. 349 of 357 samples saw builders. The inner process exited
  0; the outer script exited 2 after an in-place harness edit during execution disrupted shell parsing.
  The lock was released; the scheduled post-check was lost. A separate later backing check read 7.5 GiB.
  Keep launched scripts immutable. Do not use this run for timing, text parity or acceptance.
- After a clean boot, run `scripts/sycl-gpu-preflight.sh` **before** any device access in addition to the
  [protocol](../sycl-perf-baselines.md), global lock, backing and guard checks. Use a quiet host. No Qwen4
  B50 or Qwen3.8 arm was attempted. Qwen3.8 B50 still needs `hfoy`.

## What the counters establish

**Prompt experts (`bajw`).** The final plan budgeted 72.2 MiB (68 slots, two regions) at the cost of
23 device triplets: 6,604 planned vs 6,627 without that room. Not the preliminary 7,470. The pinned pool
reported 11.32 GiB of WEIGHT in use at load end. Layers 25 through 38 first reported `ring-unavailable`
at touch probability 0.06. The end summary was **126 CPU, 0 ring, 0 forced layer-microbatches; 0 windows**.
This only covers consulted layers. It does not say that all prompt work ran on the CPU, or that all 126
choices failed for the same reason.

`ggml/src/ggml-sycl/unified-cache.cpp:40499` budgets space. Actual staging needs a graph-local claim
(`ggml-sycl.cpp:40767,43730,117481`), usable geometry and an in-order queue (`moe-stream-plan.cpp:451`),
and a successful reservation when selected (`moe-stream-plan.cpp:136`). A different Qwen pack's short
reserve (`cjbz`) is not proof of this cause. Use `GGML_SYCL_MOE_EXEC_TRACE=1` in a separate diagnostic to
get the refusal rule (`moe-stream-plan.cpp:832`), full-width decisions and slots actually obtained. Do not
force a ring or subtract the 72.2 MiB twice. A changed KV path may also change graph splits and ring eligibility.

**KV (`073y`, `m23v`).** Q8_0 lacked a measured CPU rate. The planner declined the extra 25,587.5 MiB
without costing it; runtime placed 10 layers, 25,600 MiB, on host with CPU attention at 1,048,576 context.
That is 25 GiB, not the 64 MiB early host-plan KV field. At 4,128 positions the logical payload is about
101 MiB (`4128 * 25600 B`), not a measurement of resident pages. Sample maxima were 29.15 GiB anonymous
RSS, 35.01 GiB file RSS, 27.00 GiB VmLck, 27.95 GiB system GPU host backing and 29.68 GiB largest observed
[xe client resident VRAM](https://docs.kernel.org/gpu/xe/xe-drm-usage-stats.html). These overlap or peak at
different times. Do not add them or call VmLck GPU backing.

**PLE (`7d45`).** `src/llama-model.cpp:1075` sets `storage_only` for this family;
`unified-cache.cpp:38349` skips the HOST test. This is the [A12 policy](../../plans/2026-11-14-fmcp-a12-the-qwen-ple-table-is-read-from-storage.md),
not evidence that RAM was too small or that storage won a cost comparison. The final host plan showed
95,038,856,704 B left before runtime KV placement. The 21,760,487,424 B table stayed on STORAGE, with a
2 GiB cache. Whole-process counts: 8,823 hits, 57,257 misses and submissions, **zero evictions**. The
66,080 lookups include 32 more than `16 * (4065 + 63)`; don't assign them all to generation. Misses can
include in-flight duplicates. `lazy-gather.cpp` waits on the ticket before returning; there was no exposed
wait breakdown. A submission is not a physical disk read.

All eight shards of these two packs resolved through mergerfs to XFS on `/mnt/models-ugreen`, USB SSD `sdb`,
not NVMe. Device-wide sectors read since launch amounted to 46.50 GiB; 46.08 GiB had already been read by
the sample just after load-end. The process's last sampled `read_bytes` was 207,413,248 B. Neither counter
isolates PLE. Measure `ple_busy`, hits and submissions by phase with `GGML_SYCL_MOE_IDS_COPY_TRACE=1` before
considering a placement change. The [Qwen3.8 report](https://raw.githubusercontent.com/QwenLM/Qwen3.8-Flash-Next/refs/heads/main/tech_report.pdf)
places the embedding at layer two to allow prefetch during layer one; [Qwen4's model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
also specifies layer two. Overlap would require preserving row order, ownership and failure before consumption,
not simply removing the wait.

**Allocation (`fvtb`).** 408 identical PP warnings reported **one observed delta** of +80 MiB from the
3,135.6 MiB baseline, not 408 allocations. SCRATCH high water 80.06 MiB, zero zone misses; dequant-f16-src1
capacity 32 MiB vs planned 8 MiB, zero op growths. Attribute the delta before changing a reservation.

## What can be reused for Qwen3.8

Historical, not new measurements: [QS](lazy-reclaim/baseline-9f4b7c0e3/QS.err) held all 12 attention layers,
streamed 24,648 MiB in 579 windows and recorded 5,310 evictions and 5,310 admits of expert triplets. Its
PLE cache had 240 hits, 7,408 misses and zero evictions. [QM0](lazy-reclaim/baseline-d1c44d68e/QM0.err)
under a forced host limit logged 342 CPU decisions, no windows and 8,572 PLE hits, 56,996 misses, no evictions.
Different inputs, flags and builds: these demonstrate distinct routes, not the benefit of one over another.

For automatic tiering, compare **load + prompt + transition + decode to the same output horizon** and report
warm service separately. [Fiddler](https://arxiv.org/html/2402.07033) motivates comparing CPU execution with
moving selected experts, not adopting its rates. Charge transfers and displaced triplets once; count layers
still waiting on CPU work. Require unchanged text, default context, actual backing and auto width across
layer-first, spread and spread+swap. Until then neither the optimal tier nor a speedup has been shown.
