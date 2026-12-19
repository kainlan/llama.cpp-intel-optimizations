---
type: source
title: "Observation: Qwen4 late claim first diverges at host expert boundary"
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-qwen4-late-claim-first-diverges-at-host-expert-boundary
relevance: high
observed_at: 2026-12-19T02:13:40.579Z
---

# ⭐ Observation: Qwen4 late claim first diverges at host expert boundary

B70 oa1k fixed-prefix prefill, layer 25: all 431 rows touching expert IDs >=204 changed; 81 resident-only rows exact, inputs ranked identically. Layer 26 first rank and set changes at 39 and 90. Replay 42 ring / 28 CPU / 699 windows, no misses. Not parity. 0a0ab8b222.

*Relevance: high*

---
*Observed: 2026-12-19T02:13:40.579Z*
