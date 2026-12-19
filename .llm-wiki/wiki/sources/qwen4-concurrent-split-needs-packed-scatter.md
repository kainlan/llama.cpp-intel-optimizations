---
type: source
title: Qwen4 concurrent split needs packed scatter
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: qwen4-concurrent-split-needs-packed-scatter
---

# Qwen4 concurrent split needs packed scatter

B70 6ev2 uses 39 fully host-resident layer-batches and preserves the mixed layer CPU island. Sending high-reuse experts covering 67% of rows to staged DP4A and running the tail on CPU gave ~993 ms versus CPU runs ~1554 ms after token/rank scatter, with exact generated outputs. Identical placement with moe_island_plan_build produced 35018 gathers and 95334 returns, ~1470 ms. Pursue a contiguous CPU output suffix and GPU scatter, not a policy-only flip. See [[sources/obs-2026-12-19-qwen4-mixed-layer-split-regresses-despite-all-host-gain]] and docs/backend/data/qwen-tp42-qualification.md. No model speed claim.

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
