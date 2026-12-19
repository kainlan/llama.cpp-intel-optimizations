---
type: source
title: "Observation: Qwen4 window gaps precede the current consumer marker"
tags:
  - sycl
  - qwen4
  - tp42
  - profiling
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-qwen4-window-gaps-precede-the-current-consumer-marker
relevance: medium
observed_at: 2026-12-19T05:05:11.322Z
---

# 🔍 Observation: Qwen4 window gaps precede the current consumer marker

c7d8facfa3 attributes 682.506 ms of 685.055 ms between staged dots to 537 window boundaries. Next prefetch end marker just preceded the current consumer at all 498 eligible boundaries. Marker placement can hide prior queue delay. First logits matched all 31,784,960 floats through step 128; no promotion.

*Relevance: medium*
*Tags: sycl qwen4 tp42 profiling*

---
*Observed: 2026-12-19T05:05:11.322Z*
