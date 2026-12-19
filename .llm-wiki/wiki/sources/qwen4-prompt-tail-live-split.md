---
type: source
title: Qwen4 tail pricing needs live route counts
status: insight
category: performance
created: 2026-12-19
updated: 2026-12-19
slug: qwen4-prompt-tail-live-split
---

# Qwen4 tail pricing needs live route counts

In `ef1b4f4a84` the packed Q8 AUTO decision for 128–511 tokens uses the immutable host ID snapshot. For the 230-token tail, `fayu` callback routes projected 362 expert triplets and 16,138 rows across layers 26–38, but the plain `yfrd` executor trace showed 361 and 16,124. The live 361 × 3 × 1.0625 MiB explains the stream increase from 4118 to 5268 MiB. Preserve ID checks on cross-role prefetch even with matching logits. See [[sources/qwen4-packed-hybrid-prefetch]] and `docs/backend/data/qwen-tp42-qualification.md`.

*Category: performance*

---
*Captured: 2026-12-19*

## Related

_Add links to related pages._
