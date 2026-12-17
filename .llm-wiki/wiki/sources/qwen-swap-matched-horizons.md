---
type: source
title: Qwen swap comparisons need matched generation horizons
status: insight
category: architecture
created: 2026-12-17
updated: 2026-12-17
slug: qwen-swap-matched-horizons
---

# Qwen swap comparisons need matched generation horizons

`docs/backend/data/lazy-reclaim/baseline-d1c44d68e.md:51-52` QD and QS are different correctness fixtures, not a placement A/B: 4,065 versus 349 input tokens and 301 versus 127 decode steps. A prompt-boundary swap pays a startup cost; compare default, spread only and spread plus swaps on the same prompt, horizon, backing and width. Score total time including moves, then check how many blocks avoided host work. See `docs/plans/2026-12-17-sycl-qwen-placement-review.md`.

*Category: architecture*

---
*Captured: 2026-12-17*

## Related

[SYCL canonical memory architecture](../entities/sycl-canonical-memory-architecture.md)
