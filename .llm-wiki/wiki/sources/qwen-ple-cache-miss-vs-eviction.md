---
type: source
title: Qwen PLE misses are not evidence of cache eviction
status: insight
category: architecture
created: 2026-12-17
updated: 2026-12-17
slug: qwen-ple-cache-miss-vs-eviction
---

# Qwen PLE misses are not evidence of cache eviction

At 1ab0542510 the Qwen4 v1.2 diagnostic recorded 57,257 PLE misses with zero evictions. Historical Qwen3.8 QS and QM0 also recorded no evictions. src/llama-model.cpp sets storage_only for qwen4exp: A12 deliberately skips the planner's HOST fit test. Check exposed gather time, in-flight duplicates, cold load and reuse over the same horizon before reconsidering the 2 GiB ceiling. See `docs/backend/data/qwen-placement-1ab0542510.md`.

*Category: architecture*

---
*Captured: 2026-12-17*

## Related

[Qwen swap comparisons need matched generation horizons](./qwen-swap-matched-horizons.md)
