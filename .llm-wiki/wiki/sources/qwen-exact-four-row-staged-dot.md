---
type: source
title: Qwen4 four-row dot parity and prompt timing
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: qwen-exact-four-row-staged-dot
---

# Qwen4 four-row dot parity and prompt timing

In 0b9b18656c, staged experts share a weight across four activation rows. Four SG32 lanes keep two accumulator chains each and combine at distances 4, 2, 1. Preserve [[sources/qwen-staged-precision-resident-batches]]: changing resident groups changes oneDNN numerics. Both cards passed 40,335 outputs, and B70 matched all 31,784,960 fixed-prefix logits. A paired model-free dot test fell from 3.040 to 1.525 s, but first logits took 10.810 s against an archived 8.316 s reference. Do not promote from an isolated kernel result. See docs/backend/data/qwen-tp42-qualification.md and llama.cpp-xx5d.

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
