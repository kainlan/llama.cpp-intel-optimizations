---
type: source
title: Qwen3.8 ring copies missing from valid event totals
status: insight
category: profiling
created: 2026-12-18
updated: 2026-12-18
slug: qwen-stage-window-copy-accounting
---

# Qwen3.8 ring copies missing from valid event totals

On the B70 Qwen3.8 task-shift profile (1ab0542510), every one of the 136,365 stage_window copy timestamp queries failed. The 921,600-byte records still reconcile exactly with 125,673,984,000 bytes in 2,784 independently timed windows. Check event status, source site and window byte totals before inferring bandwidth from a profiler subtotal. A window span includes interleaving, not just DMA. See docs/backend/data/qwen38-native-profile-1ab0542510.txt and [[obs-2026-12-18-qwen-decode-marker-gaps-scale-with-layer-1-ple-channels]].

*Category: profiling*

---
*Captured: 2026-12-18*

## Related

_Add links to related pages._
