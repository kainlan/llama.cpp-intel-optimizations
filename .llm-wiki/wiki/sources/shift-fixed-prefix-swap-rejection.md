---
type: source
title: Shift swap parity requires post-migration logits
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: shift-fixed-prefix-swap-rejection
---

# Shift swap parity requires post-migration logits

On B70 Qwen3.8 IQ4_NL with spread placement, 1,816 Shift inputs and 512 fixed predictions, matching prompt logits concealed later disagreements. Capped first changed logits at step 3, freeze and current at 2. All three changed argmax. The current arm's outer postflight failed after VALID bench-guard and normal model exit, so it is numerical evidence only. See `docs/backend/data/qwen-tp42-qualification.md` at bade2aa6f2 and [[sources/qwen-live-swap-graph-cadence]]. Keep policy off by default.

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
