---
type: source
title: Qwen placement timing needs output parity before scoring
status: insight
category: architecture
created: 2026-12-18
updated: 2026-12-18
slug: qwen-cross-placement-parity
---

# Qwen placement timing needs output parity before scoring

At `1ab0542510` the Qwen3.8 IQ4_NL B70 short default, spread and spread+swap arms matched all 609 stdout bytes. The 4,065-input-token fixture diverged at byte 670 (default vs spread) and 1,306 (spread vs swap), with EOS at different horizons. Same prompt, seed, temperature, cap and width do not make those decode workloads identical. Do not derive a crossover from their aggregate timers. See `docs/backend/data/qwen38-matched-1ab0542510.md` and [[sources/qwen-swap-matched-horizons]].

*Category: architecture*

---
*Captured: 2026-12-18*

## Related

_Add links to related pages._
