---
type: source
title: "Observation: Qwen4 packed hybrid uses actual routes to price the prompt tail"
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-qwen4-packed-hybrid-uses-actual-routes-to-price-the-prompt-t
relevance: medium
observed_at: 2026-12-19T15:36:03.648Z
---

# 🔍 Observation: Qwen4 packed hybrid uses actual routes to price the prompt tail

ef1b4f4a84: opt-in packed Q8_0 AUTO uses captured expert counts for 128–511 tokens. B70 code-2k (1766+128) ran 52 ring / 18 CPU layer-batches, 5268 MiB, zero misses, 31,784,960 byte-identical logits. 7.804 s to first logits vs earlier 8.289 s full-only, unpaired. docs/backend/data/qwen-tp42-qualification.md ceu4.

*Relevance: medium*

---
*Observed: 2026-12-19T15:36:03.648Z*
