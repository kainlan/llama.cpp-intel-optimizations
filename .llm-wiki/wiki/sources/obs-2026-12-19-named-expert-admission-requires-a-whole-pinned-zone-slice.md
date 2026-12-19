---
type: source
title: "Observation: Named expert admission requires a whole pinned zone slice"
tags:
  - sycl
  - moe
  - kcal
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-named-expert-admission-requires-a-whole-pinned-zone-slice
relevance: medium
observed_at: 2026-12-19T05:40:17.508Z
---

# 🔍 Observation: Named expert admission requires a whole pinned zone slice

The private IQ4_NL bulk-buffer fixture hit 'host copy not pinned' despite a successful named eviction. unified-cache.cpp:13040 requires matching owner base, size, pinned tier and a real host zone. ae3731a181 seeds an independent admission source via eviction instead of bypassing the production check.

*Relevance: medium*
*Tags: sycl moe kcal*

---
*Observed: 2026-12-19T05:40:17.508Z*
