---
type: source
title: "Observation: Qwen4 ring copy control needs a configured host zone"
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-qwen4-ring-copy-control-needs-a-configured-host-zone
relevance: medium
observed_at: 2026-12-19T03:52:04.053Z
---

# 🔍 Observation: Qwen4 ring copy control needs a configured host zone

4gjd zone70: B70 model-free 20,781 x 1,114,112-byte H2D handle copies on BCS took 0.923s with configured host zones and zero staged_h2d vs 2.193s with just must_host_pinned before zones. Check mem_copy_staged_wait_census_this_thread and owner provenance for ring controls.

*Relevance: medium*

---
*Observed: 2026-12-19T03:52:04.053Z*
