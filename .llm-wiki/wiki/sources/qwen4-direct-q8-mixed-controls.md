---
type: source
title: Qwen4 direct Q8 replay needs a zone-owned source
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: qwen4-direct-q8-mixed-controls
---

# Qwen4 direct Q8 replay needs a zone-owned source

The 1ivi timings do not describe production DMA. In 98bd33d698 the two B70 window orders take 68.5–68.9 ms, but producer marks stretch early to 112.9 ms. Direct replay requires pinned WEIGHT-zone metadata and no staged H2D. The d412 full mixed replay spends ~1473 ms in dots, 1617 ms drained, versus 1230–1312 ms for CPU with host inputs/outputs. In 3umq prepacking once per projection increased four-lane dot wall to 2336–2337 ms via SLM or 3085–3087 ms directly. Keep inline quantization. See docs/backend/data/qwen-tp42-qualification.md and [[sources/obs-2026-12-19-direct-q8-weight-copies-overturn-the-earlier-order-result]].

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
