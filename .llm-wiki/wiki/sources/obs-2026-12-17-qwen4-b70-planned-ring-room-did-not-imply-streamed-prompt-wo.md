---
type: source
title: "Observation: Qwen4 B70 planned ring room did not imply streamed prompt work"
tags:
  - qwen4
  - sycl
  - placement
status: observation
created: 2026-12-17
updated: 2026-12-17
slug: obs-2026-12-17-qwen4-b70-planned-ring-room-did-not-imply-streamed-prompt-wo
relevance: medium
observed_at: 2026-12-17T23:37:37.322Z
---

# 🔍 Observation: Qwen4 B70 planned ring room did not imply streamed prompt work

Diagnostic at 1ab0542510, docs/backend/data/qwen-placement-1ab0542510.md: Qwen4 v1.2 Q8_0 at default n_ctx 1048576, 68 slots budgeted, 23 planned triplets displaced, 0 windows and 126 CPU decisions among consulted layer-microbatches. Not a timing or correctness baseline. Need GGML_SYCL_MOE_EXEC_TRACE=1 on a clean boot for the actual refusal rule (bajw).

*Relevance: medium*
*Tags: qwen4 sycl placement*

---
*Observed: 2026-12-17T23:37:37.322Z*
