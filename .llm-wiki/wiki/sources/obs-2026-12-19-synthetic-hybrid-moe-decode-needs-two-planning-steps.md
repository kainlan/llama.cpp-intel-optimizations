---
type: source
title: "Observation: Synthetic hybrid MoE decode needs two planning steps"
status: observation
created: 2026-12-19
updated: 2026-12-19
slug: obs-2026-12-19-synthetic-hybrid-moe-decode-needs-two-planning-steps
relevance: medium
observed_at: 2026-12-19T05:16:11.981Z
---

# 🔍 Observation: Synthetic hybrid MoE decode needs two planning steps

For test-moe-iq4-migration the mixed-residency demotions happen after all-card planner scatter sizing. Recompute the scatter term before the runtime-context claim, then begin/walk/commit host holders for gate/up/down before the first graph or host_pools_init_from_plan skips initialization. 6b4b62f151 is host-checked, device qualification pending.

*Relevance: medium*

---
*Observed: 2026-12-19T05:16:11.981Z*
