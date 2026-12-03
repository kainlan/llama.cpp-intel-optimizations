# Inkling Task 32: a mapped plan drops the NVFP4 PP oneDNN ring again (llama.cpp-3x8s)

> **Execution:** `team-driven-development` in Claude Code. One fresh implementer, fresh reviewers.

**Goal:** when a load leaves the routed host experts FILE_MAPPED, it drops the PP MoE oneDNN scratch ring as the
pre-29c tree did. Examples: `GGML_SYCL_MOE_PIN_HOST_EXPERTS=0`; a host whose plan moves PINNED experts back to mapped
because there is no ring room or the budget is exceeded. That returns ~116 triplet groups to VRAM on the B50 and
recovers ~3% of decode there. The default pinned load is unchanged: it keeps the ring, which its windowed NVFP4 prompt
op needs.

**Evidence (llama.cpp-3x8s, comments c-moyy, c-oimk):**
- **The gap.** B50 ABBA, both arms mapped: base db401488b3 13.46 / 13.45 t/s, W f245fc3ff9 13.06 / 12.99 t/s (-3.2%,
  REAL).
- **The plans.** Final triplet packing: base 2288 device groups vs W 2172. Base logs "drops its PP MoE oneDNN scratch
  ring (619.3 MB) ... WEIGHT zone grew from 12848.2 MB to 12960.0 MB". W keeps the ring silently, at
  `!check.displaces_experts()` in `ggml_sycl_stage_drop_displacing_ring` (ggml-sycl.cpp ~17478).
- **The cause.** Task 29c, commit 73362968fc. `moe_pp_batched_takes_staged_type` (moe-mmvq-tables.hpp ~472) now gives
  NVFP4 `MOE_PP_RING_USE_STAGED` unconditionally. That empties the resident-only drop set (moe-ring-consumer.hpp
  header).

**Design read (explorer, 2026-12-03):**
- **Pinned (default):** the ring is needed. The 29f2 windowed op stages host experts into the window ring
  (`window_begin`, ggml-sycl.cpp:103106), then repacks them into the oneDNN ring's weight_slot (102436, 102651-102669),
  and the batched GEMM reads them there (103185-103195). The window size itself comes from the weight_slot
  (moe-stream-plan.hpp:236-270).
- **Mapped:** no NVFP4 host expert reaches the executor. A layer with mapped items is not claimed
  (moe-stream-plan.hpp:458-492), and the CPU island refuses NVFP4 (ggml-sycl.cpp:92620-92625). The ring serves only
  resident layers, which have the MMID direct route (moe-mmvq-tables.hpp:547-560). That is clause (b) of the drop rule.
- **The flaw:** the STAGED claim never asks whether the plan actually stages.

## Task 32a: NVFP4 counts as STAGED only when the plan pins host experts and holds window-ring room

**File scope:**
- ggml/src/ggml-sycl/ggml-sycl.cpp: `ggml_sycl_inventory_ring_weights` and `ggml_sycl_plan_ring_resident_check`,
  ~16385-16423, plus the drop stage's comment.
- ggml/src/ggml-sycl/moe-ring-consumer.hpp: the rule text, and the check's inputs if the mask lives there.
- tests/test-sycl-moe-ring-consumer.cpp
- tests/test-sycl-moe-mmvq-tables.cpp, if a case there names the unconditional claim.
- The source contracts that pin the old text: tests/test-sycl-moe-pp-batched-types-source.py,
  tests/test-sycl-moe-stream-enqueue-source.py.
- docs/backend/sycl-memory-design.md: the "A resident-only ring that displaces experts is dropped" passage.

**Behaviour:**
- **When the ring check runs on a plan with no window ring** (no routed expert entry with `host_backing == PINNED`, or
  `plan.moe_stream_ring_reserve_bytes == 0`), `MOE_PP_RING_USE_STAGED` is masked out of the uses of every type whose
  staged use is window-ring-only. Today that is NVFP4.
  - Derive the set from the existing predicates (`moe_pp_batched_takes_staged_type` together with
    `moe_type_has_immutable_host_recipe`), not from a type name.
  - Then `displaces_experts()` and `moe_pp_ring_decide` decide as they did before 29c.
- **When the plan pins host experts and holds window-ring room, nothing changes:** the ring is kept.
- **The planner's staged-type mask is not changed.** `ggml_sycl_moe_stream_staged_types`, ggml-sycl.cpp:16326, still
  makes the pin decision.
- **The drop path re-plans without the ring.** Confirm with a test or a code read that the re-plan cannot flip the pin
  decision back to PINNED. If it can, the decision would oscillate: stop and report it to the lead instead of patching
  around it.
- **RED first,** in tests/test-sycl-moe-ring-consumer.cpp:
  - an Inkling-shaped NVFP4 plan with host experts FILE_MAPPED and no ring room: assert the ring is dropped;
  - the same plan with PINNED experts and ring room: assert it is kept.
  Update the cases that pinned "drop set empty". Each update names the plan state it now assumes.

**Done:** the new cases pass. The existing ring-consumer and mmvq-tables tests pass, with the updates explained in the
commit. The contracts pass. Static-storage inventory: `--check` rc=0, regenerated if it moved.

## End-to-End Validation (lead only, GPU)

1. **B50 mapped:** run once with `GGML_SYCL_MOE_PIN_HOST_EXPERTS=0` and llama-bench `-p 0 -n 128`. The log must show
   "drops its PP MoE oneDNN scratch ring" and about 2288 device groups.
2. **B50 ABBA:** base f245fc3ff9 against 32a, both mapped, decode only. Expect about +3%.
3. **B50 default (pinned):** the ring is kept, the window ring is held, and the device groups are unchanged from
   f245fc3ff9. Check prompt and decode against f245fc3ff9 on a 4752-token real-text prompt: no loss.
4. **Gates:** Mistral B70 and GPT-OSS B50 count gates pass; the kernel log is clean.
