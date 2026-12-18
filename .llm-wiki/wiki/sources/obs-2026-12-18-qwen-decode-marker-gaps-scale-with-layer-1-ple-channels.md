---
type: source
title: "Observation: Qwen decode marker gaps scale with layer-1 PLE channels"
tags:
  - sycl
  - qwen
  - profiling
status: observation
created: 2026-12-18
updated: 2026-12-18
slug: obs-2026-12-18-qwen-decode-marker-gaps-scale-with-layer-1-ple-channels
relevance: high
observed_at: 2026-12-18T09:06:52.963Z
---

# ⭐ Observation: Qwen decode marker gaps scale with layer-1 PLE channels

x0mm on 1ab0542510, B70: 27/27 Qwen4 and 91/91 Qwen3.8 later intervals have largest observed gap at the first matching post-multiply boundary, 23.816/29.775 ms median or 2.907/2.908 us per channel. First decode tags show 8192/10240 unbatched oneDNN GEMMs from a single MUL_MAT. Replay does not time their internals. Test the depthwise dot before blaming CPU waits or PLE storage (lxv6).

*Relevance: high*
*Tags: sycl qwen profiling*

---
*Observed: 2026-12-18T09:06:52.963Z*
