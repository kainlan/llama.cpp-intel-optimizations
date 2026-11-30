# Intel Arc SYCL Multi-Track Performance Optimization Roadmap & Specs

**Date:** 2026-11-28
**Base commit:** `fdc64e95` (`master`, after Inkling Tasks 26a–26b-5 NVFP4 stored-order WOQ GEMM and `llama.cpp-o6mp` `O(n)` deferred-free compaction)
**Target hardware:** Intel Arc Pro B70 (`level_zero:0`, Battlemage G31, 256 CU, ~32.6 GB VRAM) and Intel Arc Pro B50 (`level_zero:1`, Battlemage G21, 128 CU, ~16.2 GB VRAM), plus host-offloaded CPU execution on the dual-card host.
**Driver / Toolchain:** oneAPI SYCL (`icpx`), oneDNN 3.13+, Level Zero (`libze-intel-gpu1` 26.44), CMake + Ninja (`./scripts/sycl-build.sh`).

> **Governance:** Every change in this roadmap follows [CLAUDE.md](../../CLAUDE.md), the memory-ownership contract in [docs/design/sycl-canonical-memory-architecture.md](../design/sycl-canonical-memory-architecture.md), and the regression guardrails in [docs/backend/sycl-perf-baselines.md](../backend/sycl-perf-baselines.md). No throughput win is claimed until correctness gates pass and interleaved paired A/Bs run cleanly under `GPU.lock` and `scripts/bench-guard.sh`.

---

## 1. Executive Summary & ROI-Ranked Roadmap

After Tasks 22a–26b-5 landed on `master` (`fdc64e95`), Inkling-2-Mini B70 prompt processing rose from `267 → 747 t/s` (`pp512`) and `159.9 → 382.0 t/s` on the 4,737-token real-text prompt (`perplexity = 7.5791`), while decode rose from `21.2 → 30.5 t/s` (Tasks 18–19). Task 26b replaced NVFP4's per-expert F16 dequant with a batched reorder (`nvfp4.pp.repack.nk`, `880` launches, `1,379.6 ms`, `608.8 GB`) + 3-D oneDNN WOQ GEMM (`nvfp4.pp.gemm.execute`, `6,376` calls, `1,082.3 ms`), and `llama.cpp-o6mp` made deferred-free compaction `O(n)`.

Across all three active Intel Arc SYCL tracks, the highest-ROI opportunities left in the tree at `fdc64e95` are ranked below by **measured/attributed impact vs. implementation effort & blast radius**.

### Wave 1 — Top Priority Task Per Track (Full Specs Below)

| Rank | Track | Task ID | Title | Measured / Attributed Bottleneck (at `fdc64e95`) | Expected Win | Effort / Risk |
|---:|---|---|---|---|---|---|
| **1** | **Track A (MoE PP)** | **Task 27a** | `fmcp` Stage 4 width lift (`W4.0` measurement + raise `llama_auto_ubatch_moe_ceiling` past `512`) | `fmcp` Stages 1–3 are already merged, but `src/llama-auto-ubatch.h:65` still caps MoE at `512`. At `512`, a 4,737-token Inkling prompt runs `10` ubatches, paying `1,379.6 ms` (`608.8 GB`) in `nvfp4.pp.repack.nk` + `1,082.3 ms` in `nvfp4.pp.gemm.execute`. Lifting `-ub` `512 → 2048` shrinks `10 → 3` ubatches, cutting repack bandwidth **~3.3×** (`~1,380 ms → ~415 ms`) and slashing GEMM launch count & padding waste with zero layout changes. | Largest immediate PP win across Inkling B70, GPT-OSS B70, and Qwen3.8 B70 wherever `1024/2048` fits with 0 expert eviction. | Low code / Gate-heavy (owner width gate) |
| **2** | **Track B (Decode / TG)** | **Task D1** | Eliminate decode host-submission overhead (D1a `binbcast` `REUSE` default, D1b identity `REPEAT` elision, D1c `MUL_MAT_ID` resident-decode bundle/scratch reuse, D1d tiny `m<=16` F32 native GEMV) | Host time dominates decode on Inkling B70 (`~33 ms` wall vs `11.9 ms` device time): `binbcast.cpp:171` silently upgrades default `BARRIER` to `SAFE` (`11,552` empty `single_task` markers / `5.93 ms` device time across all models); `96` `MUL_MAT_ID` nodes spend `8.3 ms` host time (`~130` `mem_handle` copies + SCRATCH alloc/free per node); `208` identity `REPEAT`s/tok in `inkling2.cpp:186`; `~2,200` tiny `m=2..5` F32 `MUL_MAT`s hit oneDNN (`~7.4 ms`). | Cross-model TG uplift (Mistral, GPT-OSS, Qwen, Inkling); biggest single lever toward closing Inkling B70 decode wall (`33 ms`) toward its `~12 ms` device floor. | Low–Med / Low |
| **3** | **Track A (MoE PP)** | **Task 27b** | Fix `moe.pp.dequant.*` profiler timing + batch per-phase F16 dequant for non-WOQ quantized types (`llama.cpp-cl5q` part b) | Task 26b eliminated per-expert dequant for NVFP4's WOQ arm, but every non-WOQ quantized MoE type (Qwen3.8 `IQ3_XXS`, `IQ4_NL`, `Q2_0`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ1_S`/`IQ1_M`/`IQ4_XS`, plus the NVFP4 F16 fallback arm) still runs 1 launch per active expert per phase (`ggml-sycl.cpp:101647, 101957`) with broken `ext_oneapi_get_last_event()` timing. | Collapses per-expert F16 dequant launches from `O(ubatches × layers × active_experts)` down to `1` launch per phase across Qwen/IQ/Q models & windowed ring, and fixes profiler timing; 0 extra VRAM. | Medium / Low |
| **4** | **Track C (Hybrid MoE)** | **Task H1** | GPU MMVQ-ID decode kernels for `IQ1_S`, `IQ1_M`, `IQ4_XS` + close Task 21 step 1d claim-without-ring gap | Dense `vec_dot_iq1_s/iq1_m/iq4_xs_q8_1` already exist (`vecdotq.hpp:1560-1647`), but lack MMVQ-ID instantiations (`mmvq.cpp:24184+`). Without them, IQ experts stay CPU-only on decode, cannot use staged ring windows (`moe-mmvq-tables.hpp:463`), force the PP MoE ring to stay even when evicting experts, and expose an unringed `SCRATCH_UNPLANNED` claim gap. | Unlocks full GPU decode + staged prefill for `IQ1_S`/`IQ1_M`/`IQ4_XS` MoE models (Qwen3.8 / IQ quants) and closes the policy/claim hole. | Medium / Low |

### Wave 2 — Ranked Secondary Backlog (After Wave 1 Measurements Land)

| Priority | Track | Candidate | Measured Signal / Evidence | Why Wave 2 |
|---:|---|---|---|---|
| **5** | Track A (PP) | **Task 28: Prompt FlashAttention (`xmx_v2`) optimization** | `2.13 s` on Inkling B70 4,737-token prompt (`xmx_v2_f16_ncols32_large_f32sv_v8`) — now the single largest remaining device-time consumer on Inkling B70 after Task 26b (`nvfp4.pp.repack.nk` `1.38 s`, `nvfp4.pp.gemm.execute` `1.08 s`). | Re-profile after Task 27a changes ubatch geometry (`512 → 2048`), then optimize `xmx_v2` tile/occupancy/register pressure for long prompts. |
| **6** | Track C (Hybrid) | **Task H2: CPU host-expert decode acceleration (`cpu-dispatch.cpp`)** | `docs/backend/sycl-cpu-expert-bandwidth.md`: switching batch-1 MXFP4 from stack-spilling `simd_mxfp4_q8_0_16row` (`cpu-dispatch.cpp:1418`) to `simd_mxfp4_q8_0_8row` (`1.0–1.4×` at 22T, `1.6–3.5×` 1T) + adding `Q2_0` AVX-VNNI kernel (`1.33–2.2×`) + tuning non-pool TBB `grain` (`cpu-dispatch.cpp:1253`). | Very clean, self-contained host-side wins for host-offloaded MoE decode on Qwen/B50; ready right behind H1. |
| **7** | Track C (Hybrid) | **Task H3: Ring-dropped resident-expert prompt path (`llama.cpp-lj12`)** | Task 26b-5 revealed that on B50, Inkling drops the PP MoE ring and runs resident experts through `mulmat.mmvq.id_aos_nvfp4` (`19,080` launches, **`49.4 s` of `60.3 s` device time**, `20.6 t/s` prompt). | Needs a compact low-VRAM prompt kernel (or tiny-ring / tiled-MMQ prompt path) that doesn't displace experts on 16 GB cards. |
| **8** | Track B (Decode) | **Task D2: Graduate `GGML_SYCL_MOE_BLOCK_GRAPHLETS` + NVFP4/MXFP4 decode kernel tuning** | `mulmat.mmvq.id_aos_nvfp4` (`6.8 ms` of `11.9 ms` device time on Inkling B70); `GGML_SYCL_MXFP4_GATEUP_KSPLIT` sweep + GPT-OSS 72 `.bias` preload (`ADD_ID` currently uses `get_data_ptr_slow`); `MOE_BLOCK_GRAPHLETS` still opt-in pending clean-boot B50 GPT-OSS + B70 Mistral gates. | Once D1 removes unnecessary host overhead, D2 attacks remaining device kernel time and full-block graph replay. |
| **9** | Track C (Hybrid) | **Task H4: B50 mixed-path workspace pooling & abort cleanup** | Up to `288` live pinned host workspaces per decoded Inkling token on B50 (Task 8c) + two remaining `GGML_ABORT` paths on deferred scatter / retained worker. | Important for B50 `Shmem`/host-backing headroom and fault resilience. |
| **10** | Track A/B | **Task 25 follow-up (`llama.cpp-cl5q` `c-pkth`)** | `moe_pp_packed_row` could carry `{i1, i2, packed_row}` directly and share the row-map upload stage. | Minor polish; can fold into Task 27b or stay a small follow-up. |

---

## 2. Parallel Execution Topology & File Ownership

Up to **3 concurrent implementers** (one per track), with zero overlapping edit regions across Wave 1's active tasks:

```text
Track A:  Task 27a (fmcp Stage 4 width lift: W4.0 + ceiling bump)  ──►  Task 27b (batched per-phase F16 dequant + profiler fix)
Track B:  Task D1  (D1a binbcast REUSE → D1b repeat elision → D1c resident decode host cost → D1d tiny F32 GEMV)
Track C:  Task H1  (IQ1_S / IQ1_M / IQ4_XS MMVQ-ID kernels + ring-consumer/claim fix)
```

| File / Region | Owner | Conflict Risk |
|---|---|---|
| `src/llama-auto-ubatch.h`, `src/llama-context.cpp`, `tests/test-auto-ubatch-ladder.cpp`, `tests/test-sycl-auto-ubatch-source.py` | **Track A (Task 27a)** | None |
| `ggml/src/ggml-sycl/convert.hpp`, `convert.cpp`, `moe-pp-pack.hpp`, `ggml-sycl.cpp` (`try_pp_onednn_f16_batched` phase loop `~101640-101970`), `moe-mmvq-tables.hpp` (`moe_pp_batched_refusal` `~646-755`) | **Track A (Task 27b)** | Disjoint from B & C (coordinate `moe-mmvq-tables.hpp` merge order with H1: disjoint line ranges `56-515` vs `646-755`) |
| `ggml/src/ggml-sycl/binbcast.cpp`, `tests/test-unified-cache-unpin-event.cpp`, `src/models/inkling2.cpp`, `ggml-sycl.cpp` (`ggml_sycl_mul_mat_id_nvfp4_resident_decode` `~91375-91530` & F32 GEMM `~68460-68530`) | **Track B (Task D1)** | Disjoint from A & C (`ggml-sycl.cpp` regions separated by >10k lines) |
| `ggml/src/ggml-sycl/mmvq.cpp` (`~3529-3560`, `~24184-24330`), `moe-mmvq-tables.hpp` (`~56-125`, `~455-525`), `moe-ring-consumer.hpp`, `ggml-sycl.cpp` (`ggml_sycl_moe_pp_onednn_batched_claims_tensor` `~91590-91680`), `tests/test-sycl-moe-mmvq-tables.cpp`, `tests/test-sycl-moe-ring-consumer.cpp` | **Track C (Task H1)** | Disjoint from A & B |

---

## 3. Implementation-Ready Specifications (Wave 1)

---

### Track A — Task 27a: `fmcp` Stage 4 Width Lift (MoE Micro-Batches Above 512 Rows)

- **Track:** A (MoE Prompt Processing)
- **Tracker:** `llama.cpp-fmcp` Stage 4 (`W4.0` measurement + `W4.1` picker lift)
- **Base:** `fdc64e95` (`master`)
- **Reference plan:** [docs/plans/2026-11-15-fmcp-width-moe-prompt-micro-batches-above-512-rows.md](./2026-11-15-fmcp-width-moe-prompt-micro-batches-above-512-rows.md)

#### Problem & Evidence
- `fmcp` Stages 1–3 are already landed on `master`:
  - Stage 1: fast exit (`69`) + loss capture.
  - Stage 2: group-packed activation/output scratch (`moe_pp_pack_gemm_groups`) + packed ring sizing.
  - Stage 3: per-context MoE sizing + `moe_row_ceiling` field in `UbatchCacheKey` (`tuning-cache-io.hpp`, `ubatch-tuning-cache.cpp`).
- Only **`src/llama-auto-ubatch.h:65`** (`static const uint32_t llama_auto_ubatch_moe_ceiling = 512;`) still holds MoE models at 512 rows!
- Now that Task 26b (`fdc64e95`) moved NVFP4 prompt experts onto the stored-order WOQ arm (`nvfp4.pp.repack.nk` `1,379.6 ms` / `608.8 GB` + `nvfp4.pp.gemm.execute` `1,082.3 ms` across `10` ubatches on the 4,737-token Inkling prompt), lifting `-ub` from `512 → 2048` reduces micro-batches from `10 → 3`:
  - Every active expert is repacked/dequantized `3×` instead of `10×`, slashing `nvfp4.pp.repack.nk` from `~608.8 GB` (`~1,380 ms`) to `~183 GB` (`~415 ms`) (**~3.3× reduction**).
  - Cuts `nvfp4.pp.gemm.execute` calls and group-padding waste simultaneously, and gives the same `~3.3×` dequant/repack amortization to GPT-OSS MXFP4 and Qwen3.8 IQ/Q models — with zero weight-layout changes.

#### Architecture & Design (Two-Step Execution per 2026-11-15 Owner Ruling)
1. **Step 1 — `W4.0` Measurement & Fault Gate (lead on Arc B70 & B50, no code change yet):**
   - Measure explicit `-ub 512`, `-ub 1024`, `-ub 2048`, `-ub 4096` at `fdc64e95` across **Inkling-2-Mini (B70)**, **GPT-OSS 20B (B70 & B50)**, and **Qwen3.8 (B70)** using `scripts/bench-guard.sh`:
     - **Width perplexity gate (2026-11-15 ruling #7):** `5` runs of real-text perplexity at each candidate width (`1024`, `2048`, `4096`) with **0** GT resets / CAT errors / fast-exits (`rc=69`); every final perplexity within `1%` of the 5-run mean at `512`.
     - **Monotonicity check (ruling #2):** Interleaved pairs confirm no wider rung is slower than the rung below it on each `(model, card)` where it fits.
     - **Zero expert eviction at 2048 (ruling #2):** Compare `[PLACEMENT]` resident expert counts at `-ub 512` vs `-ub 2048` — no routed expert leaves the device to pay for wider scratch.
     - Verify whether `Q_pp_ub2048`'s older October planner refusal (`15785 MB RUNTIME` before Stage 2 group-packing) is resolved by Stage 2+3 packed sizing; if any model still hits a specific rung's RUNTIME cap, confirm the auto-ubatch ladder cleanly descends without evicting experts.
   - **Owner gate:** Record `W4.0` results and obtain owner sign-off on the new ceiling value (`2048` or `4096`, or per-tier policy).
2. **Step 2 — Picker Lift (`W4.1`, after owner gate):**
   - Update `llama_auto_ubatch_moe_ceiling` in `src/llama-auto-ubatch.h:65` to the owner-approved rung (expected `2048` or `4096`; **never** `4294967295`, per `fmcp` Part D note 1).
   - Because `moe_row_ceiling` is already part of `UbatchCacheKey` (Stage 3 W3.8), no `CACHE_VERSION` bump is needed: existing `512`-keyed cache files cleanly miss once and re-probe to the new rung.
   - Update pinned expectations in:
     - `tests/test-auto-ubatch-ladder.cpp`
     - `tests/test-sycl-auto-ubatch-source.py` (`_MOE_CEILING_DECL` at `:445` and row pin at `:2666`)
     - `docs/backend/sycl-env-vars.md` (auto-ubatch row).

#### Verification & Acceptance Gates
- `ctest --test-dir build -R '^(test-auto-ubatch-ladder|test-tuning-cache-io|test-sycl-auto-ubatch-source)$' --output-on-failure`.
- All 512-row regression guardrails hold on Mistral 7B and GPT-OSS 20B (both cards); Inkling B70 (4,737-token prompt & `pp2048`) and Qwen3.8 B70 show verified gains with `0` kernel resets (`journalctl -k`).

---

### Track A — Task 27b: Fix `moe.pp.dequant.*` Profiler Timing & Batch Per-Phase F16 Dequant (Non-WOQ Types)

- **Track:** A (MoE Prompt Processing)
- **Tracker:** `llama.cpp-cl5q` part (b) (completes the dequant half left out of Task 25 for every non-WOQ quantized type)
- **Base:** `fdc64e95` (`master`)

#### Problem & Evidence
Task 26b (`fdc64e95`) moved NVFP4's default prompt arm onto `nvfp4.pp.repack.nk` (1 batched launch per node/phase) + 3-D WOQ GEMM. However, **every non-WOQ quantized MoE type** — Qwen3.8 `IQ3_XXS`, `IQ4_NL`, `Q2_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`/`IQ1_M`/`IQ4_XS` (once Task H1 lands), plus the NVFP4 F16 fallback arm — **still executes the per-expert F16 dequant loop** (`dequant_expert_f16` at `ggml/src/ggml-sycl/ggml-sycl.cpp:101647`, called inside `for (size_t i = phase.begin; i < phase.end; ++i)` at `:101957`).
- Every active expert in every phase submits an individual SYCL kernel launch (`O(ubatches × layers × active_experts)` submits per prompt).
- Its profiler wrapper calls `profiled_queue.ext_oneapi_get_last_event()` (`ggml-sycl.cpp:101671`) because `to_fp16_sycl_t` returns `void` (`convert.hpp:21`), which under-reported `96,556` dequants as `9.7 ms` in Task 25's profile.

#### Architecture & Design
1. **Batched phase-level dequant entry point (`ggml/src/ggml-sycl/convert.hpp`, `convert.cpp`):**
   - Define a batched dequantizer interface that crosses the `ggml-sycl.cpp` → `convert.cpp` boundary using `ggml_sycl::mem_handle` (never raw `void *`, per `docs/design/sycl-canonical-memory-architecture.md` §1.3), resolves transient device views immediately before kernel submission, and **returns `sycl::event` directly**:
     ```cpp
     // Dequantizes n_experts identically-shaped experts from
     // src_ptrs_handle[src_ptrs_offset .. +n_experts) into
     // dst_handle[dst_elem_offset + e * weight_elems] in a single SYCL kernel
     // launch. Resolves both mem_handles on `device` right before launch (never
     // stores raw pointers). Returns an engaged event on success, or std::nullopt
     // if (type, layout) has no batched kernel or either handle is not device-resident.
     std::optional<sycl::event> ggml_sycl_dequant_batch_to_fp16(
         sycl::queue &                    stream,
         int                              device,
         ggml_type                        type,
         layout_mode                      layout,
         const ggml_sycl::mem_handle &    src_ptrs_handle,
         size_t                           src_ptrs_offset,
         size_t                           n_experts,
         const ggml_sycl::mem_handle &    dst_handle,
         size_t                           dst_elem_offset,
         int64_t                          weight_elems,
         int64_t                          ne00,
         int64_t                          ne01,
         const std::vector<sycl::event> & deps);
     ```
   - **Kernel shape:** Resolve `src_ptrs_handle.resolve(device)` and `dst_handle.resolve(device)` into transient kernel-local pointers only inside the launcher (`on_device` verified). Use a 2-D/3-D `nd_range<3>` where `group(1)` indexes expert `e ∈ [0, n_experts)` and `group(2)` indexes blocks `ib ∈ [0, nb)` within the expert (using a grid-stride loop over `ib` so large tensors never overflow 32-bit work-group indices), reading `src_ptrs_device[src_ptrs_offset + e]` and writing `dst_base + dst_elem_offset + e * weight_elems`:
     - **AOS quantized types (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q2_0`, `Q1_0`, `NVFP4` F16 fallback)**: one templated batched launcher reusing the existing per-block `dequantize_block_*` helpers in `dequantize.hpp` / `convert.cpp` (with `iq1s_grid_gpu` / IQ grid tables bound identically to the single-expert launchers).
     - **Q8_0 SOA (`GGML_TYPE_Q8_0`, `GGML_LAYOUT_SOA`)** & **MXFP4 SOA (`GGML_TYPE_MXFP4`, `GGML_LAYOUT_SOA`)**: add batched wrappers or return `std::nullopt` for mixed-layout phases (where experts within one phase differ in `expert.layout`, e.g., SOA device experts mixed with AOS windowed-ring experts — check `phase_uniform_layout` first!).
   - **Fix single-expert fallback profiling too:** For any `(type, layout)` that falls back to the per-expert loop (or mixed-layout phases), return the actual kernel `sycl::event` (or pass `n_experts = 1` through the same launcher) instead of relying on `ext_oneapi_get_last_event()`.

2. **Executor integration (`ggml/src/ggml-sycl/ggml-sycl.cpp` in `try_pp_onednn_f16_batched`, `~101645-101970`):**
   - **Device pointer-table staging (strict unified-cache & `mem_handle` ownership):**
     - Allocate a single `scoped_unified_queue_temp<const void *> dequant_src_ptrs_dev` (which allocates through `unified_allocate_owner`, wraps in a `mem_handle`, and retains that `mem_handle` until its queue-ordered release marker completes) of capacity `active_count` alongside `packed_rows_dev` BEFORE `reserve_pp_moe_onednn_scratch`, with cohort id `"moe_pp_dequant_ptrs"` (respecting pin S5 of `tests/test-sycl-moe-gate-up-role-source.py` — no queue calls before `pp_batched_submitted = true`).
     - On allocation failure, return `reject_batched(moe_pp_batched_refusal::DEQUANT_PTR_STAGING, nullptr)` (new post-claim refusal right after `PACKED_ROW_STAGING` in `moe-mmvq-tables.hpp:669`, keeping `COUNT <= 32`; update `moe_pp_batched_refusal_name`, `moe_pp_batched_refusal_after_claim`, `tests/test-sycl-moe-mmvq-tables.cpp`, and `tests/test-sycl-moe-pp-batched-types-source.py`).
     - **Non-windowed path (`!pp_stream_windowed`):** Build `host_dequant_ptrs[0..active_count)` once from the experts' resolved `mem_handle` views (keeping every `expert.lease` alive via `retain_expert_leases_until`), upload once via `ggml_sycl_safe_memcpy` next to `packed_rows_ready` (yielding `dequant_ptrs_ready`), and pass `dequant_src_ptrs_dev.handle` + `phase.begin` and the slot's weight `mem_handle` + `phase_offset` for each phase `p`.
     - **Windowed-ring path (`pp_stream_windowed`):** Deferred experts resolve inside phase `p` right after `window_begin`. Copy only `phase_count = phase.end - phase.begin` pointers into `dequant_src_ptrs_dev` at offset `phase.begin` via `ggml_sycl_safe_memcpy` (disjoint slices per phase) and chain the copy event + `window_ready` into the batched dequant launch.
     - **Removed later (llama.cpp-daee):** with the per-phase pointer upload the Qwen3.8 B70 prompt (IQ4_NL experts, 4065-token prompt) read 154-155 t/s; without it, 207 t/s. The batched dequant now takes each launch's source pointers, at most 128, as kernel arguments (`dequant_srcs` in `dequant_phase_batched`), and `dequant_src_ptrs_dev`, `DEQUANT_PTR_STAGING` and both uploads are gone.
   - **Uniform-layout check per phase:** Verify all experts in `[phase.begin, phase.end)` share one `layout_mode`. If uniform and supported, submit **one** `ggml_sycl_profile_submit` call with `bytes = phase_count * weight_elems * sizeof(sycl::half)` and `metadata = "phase=expert_dequant_f16;batched=1"`. Otherwise fall back cleanly to the per-expert loop.
   - **Window & half-buffer barriers:** Preserve `half_readers[phase.buffer]` barrier and `window_done` unchanged.
   - **Host-only planner helper (`moe-pp-pack.hpp`):** Add pure helper `moe_pp_phase_uniform_layout(...)` tested on the host in `ggml/src/ggml-sycl/tests/test-moe-pp-pack.cpp`.

#### Verification & Acceptance Gates (Arc B70/B50 Host)
1. **Host tests (RED → GREEN):** `test-moe-pp-pack`, `test-sycl-moe-mmvq-tables`, `test-sycl-moe-pp-batched-types-source.py`, `test-sycl-moe-pp-pack-source.py`, and `ctest --test-dir build -L source-contract -j 4` (no new reds).
2. **Device correctness tests (pinned, serial, under `GPU.lock`):**
   - `test-moe-pp-batched-dequant` (both default WOQ and `-nvfp4-f16` arms) on B70 and B50: extend with multi-expert batched-vs-single-expert bit-exactness checks across IQ3_XXS, IQ4_NL, IQ4_XS, Q2_0, Q4_0, Q8_0, NVFP4-f16, and mixed-layout fallback.
   - `scripts/sycl-canonical-gates.sh` + Qwen3.8 `QD` / `QS` text parity + Inkling B70 `-nvfp4-f16` smoke check.
3. **Profiling & paired ABBA (`scripts/bench-guard.sh` VALID):**
   - `kprof.csv` on Qwen3.8 B70 (and Inkling `-nvfp4-f16` control) confirms `moe.pp.dequant.*` drops from 1 launch/expert to 1 launch/phase AND reports real device ms consistent with written bytes.

---

### Track B — Task D1: Eliminate Decode Host-Submission Overhead

- **Track:** B (Decode / TG Throughput on Arc Pro B70 & B50)
- **Base:** `fdc64e95` (`master`)
- **Structure:** Four small, independently bisect-able commits (D1a → D1b → D1c → D1d) in one track, each measurable on its own.

#### Problem & Evidence
After Tasks 18–19 (and with `llama.cpp-o6mp` already compacting deferred frees in `O(n)`), Inkling B70 decode still runs at `~30.5 t/s` (`~33 ms/token` wall time) against only **`11.9 ms` of device kernel time** (`docs/plans/2026-11-21-inkling2-mini-sycl-enable-profile-optimize.md:6225-6227`, `docs/backend/data/inkling2/t8i-kprof-tg-b70-1f2dc2606.csv`):
1. **`binbcast.cpp` extra empty marker per op (cross-model!):** `ggml_sycl_get_binbcast_event_mode()` defaults to `BARRIER` (`binbcast.cpp:103`), which `ggml_sycl_submit_binbcast_event()` **silently rewrites to `SAFE`** on every in-order SYCL queue (`binbcast.cpp:171-173`), submitting an empty `single_task<ggml_sycl_binbcast_unpin_event_kernel>` after EVERY `add`/`mul`/`sub`/`div`/`repeat`! In `t8i-kprof-tg-b70`, `sycl.binbcast.event` accounted for **`11,552` extra submissions** and **`5.93 ms` device time**. `REUSE` mode already exists (`binbcast.cpp:28-35, 141-147`) and returns the kernel's own event with the identical completion guarantee.
2. **Identity `ggml_repeat` dispatches in Inkling (`src/models/inkling2.cpp:186`):** `llama_model_inkling2::graph::mix` unconditionally calls `ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens))`. At `n_tokens == 1` (every decode step!), `query` already has shape `[n_embd, query->ne[1], 1]`, emitting **208 no-op `REPEAT` dispatches per decoded token**.
3. **Per-node host overhead in `ggml_sycl_mul_mat_id_nvfp4_resident_decode` (`ggml-sycl.cpp:91413-91530`):** The 96 `MUL_MAT_ID` nodes cost **`87 µs` of host time each (`8.3 ms/token`)**. Inspecting `ggml-sycl.cpp:91470-91515` shows why:
   - Every node calls `ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle`, allocating a `std::vector<mem_handle>` and copying **every active expert's `mem_handle` (~128–130 atomic refcount increments + vector heap alloc + deferred-release refcount decrements per node = ~12,500 handle ops/token!)**.
   - Every node performs a fresh `unified_allocate_owner` SCRATCH TLSF allocation + deferred release for the tiny `q8_bytes` buffer (96 TLSF lock + alloc/free cycles per token).
4. **Tiny `m <= 8` F32 `MUL_MAT`s hitting oneDNN (`t8i-kprof-tg-b70`):** Inkling's `graph::mix` executes ~2,200 unbatched F32 `MUL_MAT`s with `m = 2, 3, 4, 5` and `n = 1` through `DnnlGemmWrapper::gemm` (`ggml-sycl.cpp:68464-68520`), taking **`~7.4 ms`** (`~3.2 µs` each plus oneDNN primitive lookup/submission overhead).

#### Architecture & Design

##### D1a: Validate & flip `binbcast` default event mode `BARRIER` → `REUSE`
- **Files:** `ggml/src/ggml-sycl/binbcast.cpp` (`:100-115`), `tests/test-unified-cache-unpin-event.cpp`, `docs/backend/sycl-env-vars.md`.
- **Change:**
  - Change the unset-env default in `ggml_sycl_get_binbcast_event_mode()` (`binbcast.cpp:103`) from `BARRIER` to `REUSE`.
  - Keep `GGML_SYCL_BINBCAST_EVENT_MODE=safe|barrier|reuse` as an explicit opt-out / bisect knob.
  - Keep the safety fallback at `binbcast.cpp:141-147` and `:178-180`: if any binbcast path did not produce a valid `kernel_event` (`!kernel_event_valid`), it still manufactures a real `SAFE` submission so weight-cache unpin never polls an empty/already-complete event.
  - Audit all `bin_bcast_sycl` / `ggml_sycl_op_bin_bcast` call paths to verify `kernel_event_valid = true` is set on every normal kernel launch (`add`, `mul`, `sub`, `div`, `repeat`, `mul_add_fused`).
  - Update `tests/test-unified-cache-unpin-event.cpp` (default mode expectation becomes `"reuse"`, `"kernel"` when valid, `"submission"` when invalid) and `docs/backend/sycl-env-vars.md`.

##### D1b: Elide identity `ggml_repeat` at `n_tokens == 1` in `src/models/inkling2.cpp`
- **File:** `src/models/inkling2.cpp:186` (`llama_model_inkling2::graph::mix`).
- **Change:**
  - When `n_tokens == 1` and `query->type == GGML_TYPE_F32` and `query->ne[0] == n_embd` and `query->ne[2] == 1` and `query->ne[3] == 1`: use `query` directly (or `ggml_reshape_3d(ctx0, query, n_embd, query->ne[1], 1)` if 2-D) instead of `ggml_repeat(...)`.
  - Verify `ggml_mul_mat(ctx0, states, queries)` accepts `query` with identical dimensions/strides without mutating it, and verify CPU & SYCL output is bit-for-bit identical.

##### D1c: Cut all-resident `MUL_MAT_ID` per-node host cost (`ggml-sycl.cpp:91375-91530`)
- **Memory-ownership invariant (STRICT):** Every allocation goes through `unified_cache` and every expert lease/scratch buffer stays governed by `mem_handle` until GPU completion (`docs/design/sycl-canonical-memory-architecture.md` §1.2–§1.3). No raw-pointer storage, no bypassed retention, and **no `SCRATCH`-zone `mem_handle` held across token/graph boundaries**.
- **Optimization 1 — Shared immutable table dispatch bundle:**
  - On `ggml_tensor_extra_gpu`'s full-local AOS pointer table entry (updated only when the table is built or invalidated on an expert move/eviction), cache a `std::shared_ptr<const std::vector<ggml_sycl::mem_handle>> cached_dispatch_bundle` tagged with the table's generation counter.
  - Add a lightweight `retain_shared_handles_until_event_or_keep(std::shared_ptr<const std::vector<mem_handle>> bundle, const sycl::event & ev)` helper in `unified-cache` / `mem-handle` that stores the `shared_ptr` (1 atomic refcount bump!) instead of cloning 128–256 `mem_handle` objects per node.
  - **Mandatory invalidation & teardown rule:** On table rebuild, expert move/eviction invalidation, or model teardown, `cached_dispatch_bundle.reset()` MUST run immediately so the cache never retains stale `in_use_count > 0` weight leases or blocks `weight_entry_reclaimable()`; any still-in-flight GPU kernel keeps the old immutable vector alive solely through its own event-retained `shared_ptr` until completion.
- **Optimization 2 — Single-graph reusable resident-decode Q8_1 scratch `mem_handle`:**
  - Instead of calling `unified_allocate_owner` + deferred-free 96 times per token for `geometry.q8_bytes` (~3–10 KB), allocate **one** `mem_handle` via `unified_allocate_owner` → `mem_handle::from_owned_alloc` in `vram_zone_id::SCRATCH` scoped **strictly to a single `graph_compute` invocation** (never stored on `ggml_backend_sycl_context` across tokens, which would violate `SCRATCH`'s token-scoped contract and cause `zone_settle()` to refuse zone resets per §1.2).
  - Pre-size (or grow-once by releasing/replacing) to `max_q8_bytes` for the current decode graph; since all resident-decode nodes on a device submit onto the **same in-order `ctx.stream()`**, node `k+1`'s `quantize_row_q8_1` cannot overwrite the scratch before node `k`'s `mul_mat_vec_q_id` finishes reading it on the device.
  - At the end of `graph_compute` (and on any early exit/error), release the graph's single `mem_handle` through `retain_handles_until_event_or_keep(..., last_resident_decode_event)` so **0 `SCRATCH` handles survive past the graph's completion event**. Keep the per-node fallback if a multi-stream path is active.
  - Audit against `tests/test-sycl-alloc-zone-contract.py`, `GGML_SYCL_STRICT_LEASES=1`, and `scripts/sycl-static-storage-audit.py`.

##### D1d: Native SYCL small-`m` (`m <= 16, n == 1`) F32 dot/GEMV fast path
- **Files:** `ggml/src/ggml-sycl/ggml-sycl.cpp` (`~68460-68530`, before `DnnlGemmWrapper::gemm` for F32 `src0`/`src1`), plus a small kernel helper in `mmvq.cpp` / `ggml-sycl.cpp`.
- **Change:**
  - When `src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32`, `ne11 == 1` (single vector per batch), `ne01 <= 16` (covers Inkling's `m = 2, 3, 4, 5` depth-mixing GEMVs cleanly), contiguous inner dimension (`nb00 == sizeof(float)`, `nb10 == sizeof(float)`), and `ne02 == ne12`:
  - Pass `const ggml_sycl::mem_handle &` operands (`src0_handle`, `src1_handle`, `dst_handle`) into the helper and resolve transient views right at kernel launch (per §1.3; zero new allocations). Dispatch one lightweight native SYCL sub-group dot kernel (`1` sub-group per output `(m, batch)` element, vectorized `sycl::float4` loads when `ne00 % 4 == 0`, sub-group XOR reduction, single `parallel_for` across all `ne01 * ne12 * ne13` outputs), bypassing oneDNN primitive lookup and submission overhead entirely.
  - Profile under `mulmat.f32_small_gemv` so `kprof.csv` shows the exact before/after delta vs `mulmat.onednn_gemm.unbatched`.

#### Verification & Acceptance Gates (Arc B70/B50 Host)
1. **Host & contract tests:** `test-unified-cache-unpin-event`, `test-sycl-binbcast-*`, `test-sycl-alloc-zone-contract`, and `python3 scripts/sycl-static-storage-audit.py --check --check-classification`.
2. **Device correctness:** `test-backend-ops -o MUL_MAT -o ADD -o MUL -o REPEAT` on B70 and B50 (`0` regressions), `scripts/sycl-canonical-gates.sh`, Inkling B70 byte-equal text check + perplexity (`-c 2048`).
3. **Profiling & paired ABBA (`scripts/bench-guard.sh` VALID):**
   - `kprof.csv` on Inkling B70 decode confirms `sycl.binbcast.event` drops `11,552 → 0`, `sycl.binbcast.repeat` drops by `208`/token, and tiny `m=2..5` F32 GEMVs move to `mulmat.f32_small_gemv`.
   - Paired ABBA shows measurable decode uplift on Inkling B70 (`~30.5 t/s` baseline) and zero regression on Mistral B70 (`~111.7 t/s`), GPT-OSS B50 (`~40.0 t/s`), and Inkling B50 (`~11.2 t/s`).

---

### Track C — Task H1: GPU MMVQ-ID Decode Kernels for `IQ1_S`, `IQ1_M`, `IQ4_XS` & Ring-Claim Alignment

- **Track:** C (Hybrid / Host-Offloaded MoE — Qwen3.8 & IQ-quantized MoE models)
- **Tracker:** `llama.cpp-w4qk` + Task 21 step 1d owed item (`docs/plans/2026-11-21-inkling2-mini-sycl-enable-profile-optimize.md`, under `Tracker tasks owed`)
- **Base:** `fdc64e95` (`master`)

#### Problem & Evidence
- Dense `MUL_MAT` already has working SYCL MMVQ kernels for all three types (`mmvq.cpp:5658-5736`, `vecdotq.hpp:1560-1647`), with exact verified tuples:
  - `GGML_TYPE_IQ1_S`: `(QK_K, QI1_S, block_iq1_s, vdr = 1)` using `vec_dot_iq1_s_q8_1(..., iq1s_grid_gpu)`.
  - `GGML_TYPE_IQ1_M`: `(QK_K, QI1_S, block_iq1_m, vdr = 1)` using `vec_dot_iq1_m_q8_1(...)` (already generic signature; reads `iq1s_grid_gpu` internally at `vecdotq.hpp:1599`).
  - `GGML_TYPE_IQ4_XS`: `(QK_K, QI4_XS / 4, block_iq4_xs, vdr = 1)` using `vec_dot_iq4_xs_q8_1(...)` (already generic signature).
- However, `mmvq_submit_quant_aos_id` (`mmvq.cpp:24184-24330`) and `moe-mmvq-tables.hpp:56-120` omit all three (`IQ1_S`, `IQ1_M`, `IQ4_XS`), causing three compounding penalties:
  1. Every decode token for `IQ1_S`/`IQ1_M`/`IQ4_XS` MoE experts is **refused on the GPU** and falls back to CPU.
  2. `moe_pp_batched_takes_staged_type` (`moe-mmvq-tables.hpp:463`) excludes them because `moe_mmvq_admission_supports_type` is `false`, so host-resident IQ experts cannot use the prefill window ring either.
  3. Because they had no other device route, `moe-ring-consumer.hpp:45-49` forced the PP MoE ring to stay allocated even when it displaced experts to host — AND `ggml_sycl_moe_pp_onednn_batched_claims_tensor` (`ggml-sycl.cpp:91590-91642`) did not check whether a PP MoE ring is actually published on the device (leaving an unringed device able to claim a node and then decline with `SCRATCH_UNPLANNED`).

#### Architecture & Design
1. **Add `IQ1_S` generic adaptor & instantiate `_id` kernels (`ggml/src/ggml-sycl/mmvq.cpp`):**
   - Right after `vec_dot_iq2_xs_q8_1_id` (`mmvq.cpp:3557`), add the generic-signature adaptor for `IQ1_S`:
     ```cpp
     static __dpct_inline__ float vec_dot_iq1_s_q8_1_id(const void * __restrict__ vbq,
                                                        const block_q8_1 * __restrict__ bq8_1,
                                                        const int & iqs) {
         return vec_dot_iq1_s_q8_1(vbq, bq8_1, iqs, iq1s_grid_gpu);
     }
     ```
     (`vec_dot_iq1_m_q8_1` and `vec_dot_iq4_xs_q8_1` already match `vec_dot_q_sycl_t` directly.)
   - In `mmvq_submit_quant_aos_id` (`mmvq.cpp:24213+`), add three cases using the exact dense tuples verified at `mmvq.cpp:5672,5693,5735`:
     - `GGML_TYPE_IQ1_S`: `ncols % QK_K == 0`, `mmvq_submit_aos_id_impl<GGML_TYPE_IQ1_S, QK_K, QI1_S, block_iq1_s, 1, vec_dot_iq1_s_q8_1_id>(...)`.
     - `GGML_TYPE_IQ1_M`: `ncols % QK_K == 0`, `mmvq_submit_aos_id_impl<GGML_TYPE_IQ1_M, QK_K, QI1_S, block_iq1_m, 1, vec_dot_iq1_m_q8_1>(...)`.
     - `GGML_TYPE_IQ4_XS`: `ncols % QK_K == 0`, `mmvq_submit_aos_id_impl<GGML_TYPE_IQ4_XS, QK_K, QI4_XS / 4, block_iq4_xs, 1, vec_dot_iq4_xs_q8_1>(...)`.
   - Verify `QI1_S` (`4`) and `QI4_XS / 4` (`2`) divide `WARP_SIZE` cleanly in `mul_mat_vec_q_id` (`blocks_per_warp = vdr * WARP_SIZE / qi > 0`, matching the dense kernels).
2. **Admit `IQ1_S`, `IQ1_M`, `IQ4_XS` in capability tables (`ggml/src/ggml-sycl/moe-mmvq-tables.hpp`):**
   - Add `GGML_TYPE_IQ1_S`, `GGML_TYPE_IQ1_M`, `GGML_TYPE_IQ4_XS` to:
     - `moe_mmvq_batched_dispatch_supports_layout` (`:56-87`, `layout == GGML_LAYOUT_AOS`),
     - `moe_mmvq_batched_dispatch_supports_type` (`:100-125`),
     - companion admission switches in `ggml-sycl.cpp` (`supports_op` `MUL_MAT_ID` around `:55764` and `:135154`).
   - **Important interaction (verify intentionally!):** Adding them to `moe_mmvq_admission_supports_type` makes `moe_pp_batched_takes_staged_type(type)` (`moe-mmvq-tables.hpp:463`) return `true` for all three, so `moe_pp_ring_uses_of_type` becomes `MOE_PP_RING_USE_RESIDENT | MOE_PP_RING_USE_STAGED` — matching `IQ2_*`, `IQ3_*`, and `IQ4_NL`. Update comments in `moe-mmvq-tables.hpp` and `moe-ring-consumer.hpp:17, 45-49` (now the resident-only drop set is `NVFP4` alone by design (empty since Task 29c), while IQ1_S/IQ1_M/IQ4_XS are full first-class hybrid/staged types just like `IQ3_XXS`).
3. **Close Task 21 step 1d's claim-without-ring guard (`ggml/src/ggml-sycl/ggml-sycl.cpp:91590-91642`):**
   - In `ggml_sycl_moe_pp_onednn_batched_claims_tensor` (when called at dispatch time with `plan == nullptr`), check whether the device's `unified_cache` actually has a planned/published PP MoE ring (`pp_moe_onednn_ring_planned_weight_slot_bytes() > 0` or `pp_moe_onednn_ring_depth() > 0`). If no ring is planned on `device`, return `false` so the node stays on the MMVQ-ID / hybrid route instead of being claimed by the batched executor and immediately declining with `SCRATCH_UNPLANNED`.
   - Keep planning-time calls (`plan != nullptr`) reading the plan's own ring decision so there is no bootstrap circularity during model load.

#### Verification & Acceptance Gates (Arc B70/B50 Host)
1. **Host unit tests (RED → GREEN):**
   - `tests/test-sycl-moe-mmvq-tables.cpp`: assert `IQ1_S`, `IQ1_M`, `IQ4_XS` are admitted at `GGML_LAYOUT_AOS` (refused at non-AOS), `moe_pp_batched_takes_staged_type` is `true`, and `moe_pp_ring_uses_of_type` is `RESIDENT | STAGED`.
   - `tests/test-sycl-moe-ring-consumer.cpp`: update synthetic-plan tests reflecting `IQ1_S`/`IQ1_M`/`IQ4_XS` having `STAGED` use, and add a test pinning the claim-without-ring guard.
   - `ctest --test-dir build -L source-contract -j 4` (no new reds).
2. **Device correctness tests (pinned, serial, under `GPU.lock`):**
   - `ONEAPI_DEVICE_SELECTOR=level_zero:0 ./build/bin/test-backend-ops -o MUL_MAT_ID` and `level_zero:1`: verify **all `IQ1_S`, `IQ1_M`, and `IQ4_XS` `MUL_MAT_ID` cases** (excluding pre-existing `skip=1` `llama.cpp-bxxh`) now **PASS on GPU**.
   - `test-moe-pp-batched-dequant` on B70 and B50 passes.
   - `scripts/sycl-canonical-gates.sh` (Mistral, GPT-OSS, Inkling) + Qwen3.8 decode/prompt parity check (`Q_tg`, `Q_noc`, `QD`, `QS`).

---

## 4. Mandatory End-to-End Hardware Validation Rules (On Arc B70/B50 Host)

Because this roadmap was authored in a CPU-only cloud VM without oneAPI or Intel Arc hardware, **every implementation wave executes its build and GPU gates on the Arc B70/B50 host**:
1. Source oneAPI (`source /opt/intel/oneapi/setvars.sh --force`), build with `./scripts/sycl-build.sh` (taking `BUILD.lock` via `sycl_lock_take` in the shared checkout).
2. Run GPU tests **serially in the lead session only**, under `GPU.lock`, with `ONEAPI_DEVICE_SELECTOR` explicitly pinned (`level_zero:0` B70, `level_zero:1` B50, `level_zero:0,1` both).
3. Wait for GPU host backing `< 30 GiB` (`source scripts/sycl-host-backing.sh; sycl_gpu_host_backing_gib`), sample pre- and 5 s post-run, and abort if `> 100 GiB`.
4. Wrap every benchmark/gate in `scripts/bench-guard.sh --log <path>` (only `# bench-guard: VALID` logs count) and verify `journalctl -k --since "1 hour ago" --no-pager | grep -ciE 'GT reset|guc_id|GPU hang|CAT error'` is `0`.
5. Gate all throughput moves via **interleaved paired ABBA** (`≥ 5` runs or `8` reps/arm, zero concurrent builders) against [docs/backend/sycl-perf-baselines.md](../backend/sycl-perf-baselines.md).
