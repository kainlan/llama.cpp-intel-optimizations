---
type: source
title: "Observation: Staged Q8_0 fixture passed both cards but B70 logits diverged"
tags:
  - qwen
  - sycl
  - fayu
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-staged-q8-0-fixture-passed-both-cards-but-b70-logits-diverge
relevance: medium
observed_at: 2026-12-19T03:22:55.613Z
---

# 🔍 Observation: Staged Q8_0 fixture passed both cards but B70 logits diverged

llama.cpp-fayu, B70 lib 97b627de: original 1766+128 Qwen4 late claim with experimental GPU Q8_0 dot had 3 greedy changes, 91/98/99, despite 13,445 exact fixture outputs on each card. The non-DL SYCL CPU getter calls ggml_get_type_traits_cpu; not the portable baseline. 353 window, timing, type and staged source checks passed on the formatted experiment.

*Relevance: medium*
*Tags: qwen sycl fayu*

---
*Observed: 2026-12-19T03:22:55.613Z*
