---
type: source
title: Async gate marks are observer bounds only
status: insight
category: sycl
created: 2026-12-19
updated: 2026-12-19
slug: shift-gate-observer-bounds
---

# Async gate marks are observer bounds only

At ggml_sycl_moe_hybrid_decode_event_chained the gate arms before census wrap but submit_batch assigns immutable t_submit_ns after it. Join completed host stamps by that exact value. External in-order dependent marker command_end gives an upper bound, not the worker seeing the word. Check observer emptiness, not readiness of profiling events, before reading timestamps. Compare a level 3 control with level 4 only with GGML_SYCL_QUEUE_PROFILING=1 in both arms.

*Category: sycl*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
