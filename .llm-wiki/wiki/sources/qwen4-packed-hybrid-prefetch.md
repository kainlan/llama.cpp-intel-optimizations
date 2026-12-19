---
type: source
title: Qwen4 hybrid cross-role prefetch needs expert IDs
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: qwen4-packed-hybrid-prefetch
---

# Qwen4 hybrid cross-role prefetch needs expert IDs

A hybrid projection may refuse its CPU suffix independently of the previous projection. Validate the predicted expert IDs, not only the layer/role/phase number, before treating a missing entry as a lost whole prefetch. In 03f80b2294 this removed 2312 misses on B70 without changing the exact logits. Zero misses did not predict better wall time. The 8hrs section of docs/backend/data/qwen-tp42-qualification.md records the real-model controls following [[qwen4-staged-prefetch-order]].

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
