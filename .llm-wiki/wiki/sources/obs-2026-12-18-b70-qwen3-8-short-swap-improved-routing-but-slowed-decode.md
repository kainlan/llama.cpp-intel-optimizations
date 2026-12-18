---
type: source
title: "Observation: B70 Qwen3.8 short swap improved routing but slowed decode"
status: observation
created: 2026-12-18
updated: 2026-12-18
slug: obs-2026-12-18-b70-qwen3-8-short-swap-improved-routing-but-slowed-decode
relevance: medium
observed_at: 2026-12-18T04:07:55.084Z
---

# 🔍 Observation: B70 Qwen3.8 short swap improved routing but slowed decode

Commit 047757ede8, docs/backend/data/qwen38-matched-1ab0542510.md: on the same IQ4_NL 349-token fixture and 127 decode steps, spread-only and spread+swap had identical stdout, 4682 slots and 576 streamed windows. Swap raised model hit rate 18.8% to 76.2% yet decode rose 78.85 to 93.70 ms/step. 64 transactions reported 1.233 s, not necessarily critical-path. Short horizon only; longer comparison in rq4e.

*Relevance: medium*

---
*Observed: 2026-12-18T04:07:55.084Z*
