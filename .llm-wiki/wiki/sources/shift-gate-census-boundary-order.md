---
type: source
title: Shift gate jobs cross the census boundary at arm
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: shift-gate-census-boundary-order
---

# Shift gate jobs cross the census boundary at arm

In ggml-sycl.cpp, ggml_sycl_moe_hybrid_decode_event_chained arms the input marker before moe_hostpath_waits_readback(..., true) closes the preceding census at layer wrap, then calls submit_batch. Key future probes by the sorted job stamp or marker serial, not the census counter at arm time. The Shift pickup.err run had 59 scored censuses with readbacks=0 and async=144. See bd2e184d4c and task llama.cpp-uao4.

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
