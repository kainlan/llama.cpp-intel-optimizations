---
type: source
title: "Observation: B70 Qwen4 prompt CPU attention cost measured separately from KV writes"
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-b70-qwen4-prompt-cpu-attention-cost-measured-separately-from
relevance: medium
observed_at: 2026-12-19T15:54:49.238Z
---

# 🔍 Observation: B70 Qwen4 prompt CPU attention cost measured separately from KV writes

At 9e71507dd5 with temporary k5kc Linux timing probes, matching 1766+128 logits at -t 4 -tb 16, 40 CPU FLASH_ATTN_EXT spans through node barriers totaled 1137.025 ms. K/V SET_ROWS took 0.893 ms and all explicit scheduler sync calls took 1.934 ms during 6236.728 ms prefill. F16 Q/K/V D256, 16 Q heads, no KV row indirection. Decode differs: 784.165 ms SYCL copy_src sync across 123 later steps. Local evidence .codescout/measurements/tp42-k5kc/.

*Relevance: medium*

---
*Observed: 2026-12-19T15:54:49.238Z*
