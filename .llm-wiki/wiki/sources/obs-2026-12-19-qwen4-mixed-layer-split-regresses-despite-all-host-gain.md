---
type: source
title: "Observation: Qwen4 mixed-layer split regresses despite all-host gain"
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-qwen4-mixed-layer-split-regresses-despite-all-host-gain
relevance: medium
observed_at: 2026-12-19T13:42:42.643Z
---

# 🔍 Observation: Qwen4 mixed-layer split regresses despite all-host gain

B70 ezg6: all-host layer-batches drop from 1354/1391 ms to 851/850 ms at 67% of nonresident rows placed by highest reuse on GPU, but mixed layer 25 increases from ~33 to ~41 ms. Keep mixed nonresident rows on CPU for further qualification. No runtime change.

*Relevance: medium*

---
*Observed: 2026-12-19T13:42:42.643Z*
