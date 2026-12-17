---
type: source
title: "Observation: Qwen default-context planner prices the two expert packs differently"
tags:
  - sycl
  - qwen
  - kv
  - placement
status: observation
created: 2026-12-17
updated: 2026-12-17
slug: obs-2026-12-17-qwen-default-context-planner-prices-the-two-expert-packs-dif
relevance: high
observed_at: 2026-12-17T19:02:55.722Z
---

# ⭐ Observation: Qwen default-context planner prices the two expert packs differently

At 124ef342fa, ggml/src/ggml-sycl/kv-room-cost.hpp:37-55,128-145 applies a 22 GB/s GSQ-RCO mix rate to IQ4_NL but has no Q8_0 rate. A default-context unmeasured mix without an override is unpriced, unlike explicit -c. Thus a small-context Qwen4 arm changes cost policy as well as footprint; verify actual placement and displacement before inferring an attention speedup.

*Relevance: high*
*Tags: sycl qwen kv placement*

---
*Observed: 2026-12-17T19:02:55.722Z*
