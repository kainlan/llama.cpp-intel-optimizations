---
type: source
title: Qwen4 input gather dominates pre-split gaps
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: qwen4-first-split-ple-cost
---

# Qwen4 input gather dominates pre-split gaps

At 9e71507dd5 the `3luw` B70 prompt probe measured 864.729 ms total before the four initial splits. 609.765 ms was the raw PLE row gather, not dequantization (0.811 ms); 240.251 ms lay between graph build return and input setup. Raw gather includes locking, cache lookups, submission and completion; it does not isolate disk. See [[sources/obs-2026-12-19-b70-qwen4-prompt-cpu-attention-cost-measured-separately-from]] and `docs/backend/data/qwen-tp42-qualification.md`.

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
