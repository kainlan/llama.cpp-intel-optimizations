---
type: source
title: Qwen4 ring prefetch order and the CPU-split control
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: qwen4-staged-prefetch-order
---

# Qwen4 ring prefetch order and the CPU-split control

In e53431cd14, GGML_SYCL_MOE_PP_Q8_0_LATE_PREFETCH=1 only changes already eligible staged-dot prompt ops: submit the next fill after window_done, without adding a dependency on the current readers. Reuse still waits on that region’s own last reader. On B70 plain 1766+128, early and late matched all 31,784,960 reference logits and both counted 699 windows, 22060 MiB, zero misses. Late first logits 8.726 s versus early 9.596 s and archived CPU split 8.316 s. Startup and later decode varied too. Keep opt-in. The early model-free comparison used an unconfigured host zone; [[qwen4-direct-q8-mixed-controls]] supersedes it and found no order benefit for direct copies. Evidence: docs/backend/data/qwen-tp42-qualification.md, o8wr.

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
