---
type: source
title: Shift gate time precedes the copy marks
status: insight
category: sycl
created: 2026-12-19
updated: 2026-12-19
slug: shift-observer-before-copy-marks
---

# Shift gate time precedes the copy marks

B70 `73259b6638`: 2,832 Shift gate probes matched by submit stamp and layer with byte-identical 64-step logits. Median observer submit to tail mark was 376.823 µs; each subsequent gap had median at most 8.854 µs. These are observer intervals, not DMA times. Host pre-submit and worker input costs moved in opposite directions. Use `scripts/sycl-decode-edges.py --require-gate-probes` to reject silent level-3 downgrades. See [[shift-gate-observer-bounds]].

*Category: sycl*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
