---
type: source
title: "Observation: Qwen logical-batch output rows must survive final-layer cropping"
status: observation
created: 2026-12-18
updated: 2026-12-18
slug: obs-2026-12-18-qwen-logical-batch-output-rows-must-survive-final-layer-crop
relevance: medium
observed_at: 2026-12-18T23:42:32.851Z
---

# 🔍 Observation: Qwen logical-batch output rows must survive final-layer cropping

test-fixed-prefix.cpp asks for final logits in every logical prompt decode. Capture, comparison and swap replay now reject a missing last-layer row at those boundaries. Archived 4065-token Qwen3.8 traces have both required rows; 4063 missing rows are valid. First spread discrepancy remains at prompt position 0 layer 14.

*Relevance: medium*

---
*Observed: 2026-12-18T23:42:32.851Z*
