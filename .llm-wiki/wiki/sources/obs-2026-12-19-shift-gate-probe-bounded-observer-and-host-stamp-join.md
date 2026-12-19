---
type: source
title: "Observation: Shift gate probe bounded observer and host-stamp join"
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-shift-gate-probe-bounded-observer-and-host-stamp-join
relevance: medium
observed_at: 2026-12-19T05:19:24.887Z
---

# 🔍 Observation: Shift gate probe bounded observer and host-stamp join

5a20862a28 on shift-prologue-uao4 adds opt-in GGML_SYCL_MOE_IDS_COPY_TRACE=4, observing the pre-copy stream tail, activation, IDs, optional ready and actual input marker with external in-order marks. sycl-decode-edges.py requires exact host_submit_ns rather than census at arm. No device qualification by subagent.

*Relevance: medium*

---
*Observed: 2026-12-19T05:19:24.887Z*
