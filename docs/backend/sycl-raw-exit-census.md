# SYCL raw device exit census (lazy-reclaim plan, Task 20)

This is the input to the lazy-reclaim plan's sizing tasks (T21) and to the exemption list of its raw-exit refusal
(T22a). Plan: `docs/plans/2026-11-28-lazy-reclaim-unified-cache.md`. Tracker: llama.cpp-kq3y (T20), design record
llama.cpp-6ns6.

A **raw device exit** is an allocation that leaves the unified cache's zones for the driver while an arena is active.
`GGML_SYCL_EXT_ALLOC_TRACE=1` prints one `[EXT-ALLOC]` line for each, with `arena=1`. The owner's design says every
byte is planned and placed in a zone. Each `arena=1` row below is therefore either a sizing gap (a T21 task) or a named
exemption.

## Run

- Tree: master `fdc64e955`, built in the lead worktree.
- Driver: `libze_intel_gpu.so.1.18.40734` (compute-runtime 26.44).
- Start: `06:38:28 up 16 days, 12:15, load average: 5.11, 7.05, 8.81`. The builder check is recorded in the lead's
  `census-start.txt`.
- Prompt: the 4K deep prompt (16068 bytes, about 4065 tokens, md5 prefix `860615ab74d6`), real text.
- Env per arm: `GGML_SYCL_EXT_ALLOC_TRACE=1 GGML_SYCL_COUNTER_DUMP=1 GGML_SYCL_OFFLOAD_STATS=1`.
- Settings: no `-c` (default context) and no `-ub`, except Inkling (`-c 8192`, `GGML_SYCL_MOE_MULTI_GPU=0`, its gate
  shape).
- Discipline: each arm ran once, under GPU.lock, through the lead's `run-one.sh` (host-backing samples, a pinned card).

**Amendment to T20's stop rule (lead, 2026-11-28).** The plan said the census stops at the first arm that fails. The
first arm failed with a by-name refusal on a healthy card (0 kernel reset lines). That refusal is a real master defect,
llama.cpp-t31w, not a sick card. So the rule became:
- a clean `rc=1` refusal is that row's result;
- only a timeout, a signal or a kernel reset line stops the census.

No arm was repeated.

## Rows

Columns follow the `[EXT-ALLOC]` line:
- role is `alloc_role`: 1 COMPUTE, 3 STAGING, 6 EXPERT_STAGING, 7 CONTROL;
- category is the request's `intent.category`, a `runtime_category` (`host-zone-kinds.hpp:22`): 1 COMPUTE,
  2 STAGING, 6 CONTROL;
- zone is `prefer_vram_zone` (`vram_zone_id`): 1 WEIGHT, 3 RUNTIME, 5 COUNT, meaning none preferred.

Every row is `arena=1` and `tag=unified_alloc:device`. Across every arm the scorer found 0 arena=0 rows, 0 `[RAW-GATE]`
lines, 0 host fallbacks, 0 graph-time host fallbacks, 0 raw hold spills and 0 `unified_alloc failed` lines.
For the two GPT-OSS arms that sentence was weaker than it reads: `llama-cli` dropped every WARN line of this run, so
only the `[EXT-ALLOC]` rows and the counters were visible there. "The GPT-OSS arms again, with WARN lines visible"
below reran both arms with `-v` and confirms the zeros.

| Arm (model, card) | Result | Site (function) | role | cat | zone | count | bytes |
|---|---|---|---|---|---|---|---|
| mistral-b50 (Mistral 7B Q4_0, B50) | **refused, rc=1** (t31w) | gs 123996 `ggml_sycl_mmvq_soa_pre_allocate_buffers` | 1 | 1 | 1 | 1 | 7315200 |
| mistral-b70 (Mistral 7B Q4_0, B70) | **refused, rc=1** (t31w) | none | | | | 0 | 0 |
| gptoss-b50 (GPT-OSS 20B MXFP4, B50) | pass | gs 74653 `ggml_sycl_ensure_moe_ptr_table` | 3 | 2 | 5 | 69 | 17664 |
| | | mmvq 2024 `mxfp4_moe_tg_reuse_get_or_alloc_q8` | 6 | 2 | 5 | 1 | 12960 |
| | | mmvq 2067 `mxfp4_moe_tg_reuse_get_or_alloc_device_scratch` | 6 | 2 | 5 | 2 | 207360 |
| | | uc 30209 `moe_preallocate_inference_buffers` (4 tags) | 7 | 6 | 5 | 4 | 25348 |
| gptoss-b70 (GPT-OSS 20B MXFP4, B70) | pass | common.hpp 7472 `ggml_sycl_runtime_scratch_ensure` | 3 | 2 | 5 | 10 | 18476 |
| | | mmvq 2024 | 6 | 2 | 5 | 1 | 12960 |
| | | mmvq 2067 | 6 | 2 | 5 | 2 | 207360 |
| | | uc 30209 (4 tags) | 7 | 6 | 5 | 4 | 43012 |
| inkling-b70 (Inkling-2-Mini Q8_K_XL, B70) | pass | common.hpp 7472 | 3 | 2 | 5 | 12 | 36912 |
| | | uc 30209 (4 tags) | 7 | 6 | 5 | 4 | 147460 |
| inkling-b50 (Inkling-2-Mini Q8_K_XL, B50) | pass | gs 52969 `ggml_backend_sycl_buffer_type_alloc_buffer` (cohort `backend-buffer-runtime-zone`) | 1 | 1 | 3 | 1 | **1028870272** |
| | | expert-prefetch 931 `ExpertPredictor::predict_pregate` | 1 | 1 | 5 | 1 | 512 |
| | | uc 30209 (4 tags) | 7 | 6 | 5 | 4 | 133124 |
| qwen-b70 (Qwen3.8 Flash Next IQ4_NL, B70) | pass | common.hpp 7472 | 3 | 2 | 5 | 2 | 10256 |
| | | uc 30209 (4 tags) | 7 | 6 | 5 | 4 | 651268 |
| qwen-b50 (Qwen3.8 Flash Next IQ4_NL, B50) | **aborted, rc=134** (llama.cpp-hfoy) | uc 30209 (4 tags), until the abort | 7 | 6 | 5 | 4 | 393220 |

The uc 30209 tags are `moe_compact_missing`, `moe_compact_ptrs`, `moe_expert_ptr_tables` and `moe_ids_staging`
(role CONTROL, category CONTROL). Since Task 21d these four are RUNTIME zone requests (`must_device`,
`forbid_vram_zone_spill`) and leave the census.

`ext_alloc_match=1` on every arm: the extracted lines equal the counter's `ext_alloc_count`.

Since `2d67a00509` (llama.cpp-n1r4, Task 21e-2a) the inkling-b50 arm has no `backend-buffer-runtime-zone` row: at
`396a1945e9` its `ext_alloc_count` is 4, the four uc 30209 tags, and the compute buffer's landing line reads
`zone=runtime`. The table above stays as this census's record.

### Counters and other lines

- `zone_plan_refusal`: 1 on both Mistral arms, 0 elsewhere. `zone_cascade_miss`, `zone_unconverted_miss` and
  `refusal_unattributed`: 0 on every arm.
- Hold spills. Inkling B70 reports `hold_spills_raw=0 hold_spills_kv_zone=0 hold_spills_kv_zone_full=1
  hold_spills_kv_zone_full_bytes=974542.0 KB`. That is one 952 MiB spill into the KV zone. It is not a raw exit
  (T22a's exempt marked hold spill only covers the raw case). It is not planned either: the buffer's planned home is
  the RUNTIME zone, which was full, and the counter is the zone-full one (`unified_cache_note_zone_full_kv_placement`).
  It is T21-e's defect on the card whose KV zone had room. At `396a1945e9` (Task 21e-2a) the B70 arm has no hold spill:
  the RUNTIME zone holds the pool and the compute buffer, the landing line reads `zone=runtime`, and the
  hold-spill summary line is not printed at all.
- Qwen B70 prints its `[HOST-PLAN] lazy` lines with `refusal=none`.
- Kernel log: 0 `GT reset|guc_id|GPU hang|CAT error` lines after every arm.

### The Mistral refusal (llama.cpp-t31w, reopened)

Both cards, same line:
`[ZONE-PLAN-BUG] dev=0 zone=RUNTIME cohort=mul-mat-dequant-f16-src0 site=common.hpp:6494 bytes=117440512
zone_used=502793472 zone_capacity=536870912`, then `[DEQUANT-F16] graph refused before submission ... planned 0.0 MB
for both buffers at the runtime n_ubatch=2048`.

The auto micro-batch trial chose 2048 rows. The planner counted the 112 MB f16 dequant fallback as supplied by the
oneDNN pair, but at 2048 rows the pair does not fit. Every long prompt on Mistral 7B Q4_0 at default settings fails on
both cards. The CLAUDE.md count gates use a five-token prompt, so they cannot see it. The fix is tracked on t31w and is
not part of this plan.

### The Qwen B50 abort (llama.cpp-hfoy, new)

Every expert is host-side here (`[HOST-PLAN] lazy ... weights=0 ... refusal=none`), and every MoE layer runs `cpu
(ring-unavailable)`. The first prompt graph then dies on four CPU threads with
`ggml-cpu/ops.cpp:5355: GGML_ASSERT(i01 >= 0 && i01 < ne01)` in `ggml_compute_forward_get_rows_f16`: a CPU GET_ROWS
reads a row index outside its source. The card is clean, and the same command passes on the B70. The run has no counter
end line, so its `ext_alloc_count` reads 0 against 4 traced lines (`ext_alloc_match=0`). The counters were never dumped,
so this mismatch is not a trace fault.

This was the last arm. The amended rule stops on a signal, so the census ended here, and nothing was left unrun.

## The GPT-OSS arms again, with WARN lines visible (master `5b4a0af34`, 2026-11-29)

`llama-cli` sets its log threshold to ERROR (`tools/cli/cli.cpp`, `params.verbosity = LOG_LEVEL_ERROR`), so it drops
every WARN line. `llama-completion` keeps WARN. The two GPT-OSS arms above ran through `llama-cli` with no `-v`, and
their logs hold no line with a level prefix at all (0 WARN, 0 ERROR, 0 INFO in 4014 and 1054 lines). Their
`[EXT-ALLOC]` rows and `[SYCL-COUNTER]` dump print on raw stderr, so the rows in the table were complete. Everything
the backend prints through the logger was missing: `[RAW-GATE]` refusals, host fallbacks, the hold-spill warning,
`unified_alloc` failures, the placement lines.

Both arms ran once more with `-v` added and nothing else changed (same prompt, same environment, each once, under
GPU.lock, no build beside them, 0 kernel reset lines). The tree is master `5b4a0af34`, not `fdc64e955`: it also holds
llama.cpp-t31w and the commits merged between the two, so this is a later reference row, not a repeat of the same
tree.

| figure | gptoss-b50 | gptoss-b70 |
|---|---|---|
| exit code, census score | 0, valid | 0, valid |
| `[EXT-ALLOC]` rows, all `arena=1` | 76: the same four groups, counts and bytes as above | 17: the same four groups, counts and bytes as above |
| WARN lines, ERROR lines | 616, 0 | 360, 0 |
| `[RAW-GATE]` WARN or ERROR lines | 0 | 0 |
| host fallbacks, graph-time host fallbacks | 0, 0 | 0, 0 |
| raw hold-spill warnings, `unified_alloc` failure lines | 0, 0 | 0, 0 |
| zone refusal lines | 0 | 0 |
| `[SYCL-ZERO-ALLOC-CHECK]` lines, all in the prompt phase | 250: +26.5 MB (25 lines) and +26.6 MB (225) over a 335.1 MB baseline | 10: +26.5 MB growing to +30.5 MB over a 3418.2 MB baseline |
| KV placement at the default context (131072) | 12 full-attention layers' KV on the host (3072.0 MB), their attention on the CPU; "Largest all-VRAM context is about -c 7936" | no `KV overflow` line and no CPU-attention line |
| prompt processing, decode (with `-v`, orientation only) | 139.08 t/s (4057 tokens), 23.53 t/s (48 tokens) | 1182.55 t/s (4057 tokens), 57.14 t/s (48 tokens) |
| peak GPU host backing | 17,966,396 kB | 14,129,924 kB |

The sites moved with the tree: gs 74653 is now gs 74657, and uc 30209 is now uc 30597.

What the WARN lines add:
- The zeros of the first run hold for GPT-OSS with the lines visible. No disposition changes.
- The zero-allocation check fires 250 times on the B50 and 10 times on the B70, every time in the prompt phase. It
  reports 26 to 31 MB over its baseline, and the `[EXT-ALLOC]` rows of a whole arm total under 0.3 MB, so the rows do
  not account for it. What it counts is open on llama.cpp-vr1q.
- On the B50 the default context puts the KV of all 12 full-attention layers on the host: the cost model refuses them
  the device room (`[PLACEMENT] KV context room ... refused all 12 full-attention layer(s) by cost`, printed on both
  cards), and on the B50 the overflow then goes to the host tier (`[SYCL-PLAN] KV overflow re-placed to host tier`).
  The B50's prompt rate here, 139 t/s against the B70's 1183, goes with that placement; no arm isolated its share.
  It is a placement result, not a raw exit.

With `-v`, `llama-cli` also prints INFO and DEBUG lines, and echoes the whole prompt as one line. The scorer was
changed for that, with no arm rerun: a failure pattern inside the prompt's own text is cut out before the line is
tested (the prompt's prose names `DEVICE_LOST`), and the `[RAW-GATE]` section counts WARN and ERROR lines only (the
gate also prints one INFO accounting line per run, reported as `raw_gate_info_lines`). The changed scorer gives the
same score as the old one on all 20 earlier census logs, and counts each of three synthetic failure lines.

From here on a GPT-OSS census row is compared against this run, not against the `fdc64e955` rows.

## Dispositions (one T21 instance per site, or a named exemption)

| Id | Site | Disposition |
|---|---|---|
| T21-a | gs 74653 `ggml_sycl_ensure_moe_ptr_table` own-alloc tables (GPT-OSS B50, 69 x 256 B) | T21: the term is the MoE CONTROL term (one table per expert tensor, not per op); after Task 21d the block holds all 72 tables, but the table index comes from the first split's nodes (`g_moe_layer_seq`), so the 69 tensors of later splits still take the own-alloc branch (`row73_own_alloc`). T21-a gives every expert tensor a slot. |
| T21-b | common.hpp 7472 `ggml_sycl_runtime_scratch_ensure` (GPT-OSS B70, Inkling B70, Qwen B70) | T21: the replacement path gives no zone preference (`prefer_vram_zone=COUNT`). Route it to RUNTIME or SCRATCH and plan its high-water mark. |
| T21-c | mmvq 2024 and 2067, the MXFP4 MoE decode reuse buffers (GPT-OSS, both cards) | T21: plan the decode q8 and device scratch at load from the expert shape, in RUNTIME. |
| T21-d | uc 30209 `moe_preallocate_inference_buffers` (every MoE arm) | T21 (Task 21d, llama.cpp-75zh): the home existed (the plan's MoE CONTROL term, in the RUNTIME base); the block is now sized from the plan's control layout, asked as a `must_device` RUNTIME request with `forbid_vram_zone_spill`, and dropped at the last release. The four `moe_*` rows leave every MoE arm. |
| T21-e | gs 52969 `ggml_backend_sycl_buffer_type_alloc_buffer` RUNTIME request (`ggml_sycl::alloc_request runtime_req{};`), cohort `backend-buffer-runtime-zone` (Inkling B50: 1028870272 bytes at `fdc64e955`, 826134528 at `302cfeb132`) | T21, first in order. Decided (llama.cpp-1zds): the `[EXT-ALLOC]` line is true, the bytes are a raw driver allocation. The `[SYCL-REPORT] landing` line printed the route the request took (`origin="arena RUNTIME zone"`, a literal of the call site), not where the allocator put the bytes. It now prints `route="..." zone=<landing>`, the zone read from the buffer's handle, and reads `zone=raw` for this row. The zone's plan holds the compute term (893.0 MiB planned, 787.9 MiB asked at `302cfeb132`); the buffer misses because the zone also holds the MoE MMID workspace's device pool (cohort `moe_mmid_workspace`, 193462272 bytes, held by the workspace registry for the model's plan), which the placement plan charges to the device total (`account_moe_mmid_workspaces`) and no RUNTIME term counts. The B70's zone at `fdc64e955` held the same 193462272 bytes beside the ring and the state buffer, and there the buffer landed in the KV zone. No zone rebuild is involved at `302cfeb132`. Done on master at `2d67a00509` (llama.cpp-n1r4, 21e-2a): both planners publish the pool as a RUNTIME term and the zone is sized for it; at `396a1945e9` the inkling-b50 and inkling-b70 arms land the compute buffer `zone=runtime`. Open only for a context micro-batch above 512 rows (21e-2b, after llama.cpp-ve38). |
| T21-f | expert-prefetch 931 `ExpertPredictor::predict_pregate` scores (Inkling B50, 512 B) | T21: its comment says it "tries arena first, falls back to sycl::malloc_device". Give it a planned RUNTIME home. |
| T21-g | gs 123996 `ggml_sycl_mmvq_soa_pre_allocate_buffers` (Mistral B50, 7.3 MB, prefers WEIGHT) | T21: the bulk SOA MMVQ block prefers the WEIGHT zone but leaves it. Plan it with the weights it serves. Its B70 twin had no row (it fit), so this is a B50 sizing gap. |

No row is proposed for exemption. T22a's only exemption stays the marked hold spill (Ruling 6), and no arm hit it raw.

## Artifacts

`artifacts/lazy-reclaim-census/fdc64e955/`: per arm, the `score.txt`, the `ext-alloc.txt` (extracted lines) and the
`.run` capture. Full logs stay in the lead scratchpad until this doc is reviewed.

`artifacts/lazy-reclaim-census/5b4a0af34/`: the two GPT-OSS arms with `-v`. The same three files per arm, plus
`warn-lines.txt`: every WARN and ERROR line of the log, grouped (lines equal after each number is replaced), as
count, level and the group's first line.
