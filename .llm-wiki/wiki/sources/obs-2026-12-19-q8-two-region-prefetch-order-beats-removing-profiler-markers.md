---
type: source
title: "Observation: Q8 two-region prefetch order beats removing profiler markers"
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-q8-two-region-prefetch-order-beats-removing-profiler-markers
relevance: medium
observed_at: 2026-12-19T06:29:18.335Z
---

# 🔍 Observation: Q8 two-region prefetch order beats removing profiler markers

**Superseded for direct transfers** by [[qwen4-direct-q8-mixed-controls]]. The original fixture lacked a host-zone owner. With direct copies the order effect disappears on B70, and producer marks materially slow early submission.

4052f25d9f adds --q8-windows to test-moe-pp-batched-dequant. Unprofiled 32-window model-free early vs after-reader submission was 179.482 vs 116.584 ms B70, 206.111 vs 113.061 ms B50. Both checked 12,582,912 floats per pass. No model speedup implied; evidence under .codescout/measurements/tp42-1ivi.

*Relevance: medium*

---
*Observed: 2026-12-19T06:29:18.335Z*
