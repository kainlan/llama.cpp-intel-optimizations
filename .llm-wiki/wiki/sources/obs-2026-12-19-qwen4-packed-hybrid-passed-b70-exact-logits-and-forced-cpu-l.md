---
type: source
title: "Observation: Qwen4 packed hybrid passed B70 exact logits and forced CPU layer decline"
tags:
  - sycl
  - qwen4
  - moe
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-qwen4-packed-hybrid-passed-b70-exact-logits-and-forced-cpu-l
relevance: medium
observed_at: 2026-12-19T14:34:31.729Z
---

# 🔍 Observation: Qwen4 packed hybrid passed B70 exact logits and forced CPU layer decline

03f80b2294 adds opt-in GGML_SYCL_MOE_PP_Q8_0_HYBRID=1. The 1766+128 B70 check matched all 31,784,960 reference logits both normally and with layer 26 declined. Checked prefetch took 8.289 s to first logits vs 8.949 s default and removed all 2312 misses versus the faster 7.660 s prototype. These single runs do not isolate speedup. See docs/backend/data/qwen-tp42-qualification.md (8hrs).

*Relevance: medium*
*Tags: sycl qwen4 moe*

---
*Observed: 2026-12-19T14:34:31.729Z*
