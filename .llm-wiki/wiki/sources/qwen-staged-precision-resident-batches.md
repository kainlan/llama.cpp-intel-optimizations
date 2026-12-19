---
type: source
title: Resident batch shapes affect Qwen4 staged parity
status: insight
category: sycl
created: 2026-12-19
updated: 2026-12-19
slug: qwen-staged-precision-resident-batches
---

# Resident batch shapes affect Qwen4 staged parity

For Qwen4 Q8_0 on B70, matching deferred expert arithmetic alone was insufficient: 14,773,248 staged values checked matched the CPU, but splitting resident oneDNN batches changed 19 of 81 resident-only layer-25 rows. Keep the CPU split’s resident order and group shapes, then append tight staged output ranges for scatter. 03a16766b9 matched all 1766+128 reference logits with 699 windows and no misses. It was slower to first logits, so this stays diagnostic. See docs/backend/data/qwen-tp42-qualification.md and [[sources/obs-2026-12-19-staged-q8-0-fixture-passed-both-cards-but-b70-logits-diverge]].

*Category: sycl*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
