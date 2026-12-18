---
type: source
title: Qwen swap periods count graphs, not tokens
status: insight
category: architecture
created: 2026-12-18
updated: 2026-12-18
slug: qwen-live-swap-graph-cadence
---

# Qwen swap periods count graphs, not tokens

For the Dec 18 Qwen B70 campaign, the C++ MoE swap driver reproduced all three Python replay arms on the 295-step HIST38 reference at 32, 128 and 295 steps when given one graph per step and an always-successful transaction. Live `decode_graph_count` advances per SYCL split, not per token. Do not treat `GGML_SYCL_MOE_SWAP_POLICY=capped` (96 prompt pairs, then 16 per 16 graphs) as token-equivalent without measuring the graph cadence. The comparison is in `docs/backend/data/qwen-tp42-qualification.md`.

*Category: architecture*

---
*Captured: 2026-12-18*

## Related

_Add links to related pages._
