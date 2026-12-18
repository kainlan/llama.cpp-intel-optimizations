---
type: source
title: Prompt ring claim scope across graph splits
status: insight
category: architecture
created: 2026-12-18
updated: 2026-12-18
slug: sycl-split-scope-ring-claims
---

# Prompt ring claim scope across graph splits

A plan's prompt ring budget is not the runtime reservation. The runtime index uses graph-local weight claims, but moe_stream_ubatch_starts intentionally continues a micro-batch when graph_seq changes at a higher layer. Check first- and later-split coverage before diagnosing a failed reserve. GGML_SYCL_MOE_EXEC_TRACE=1 exposes the first refusal at WARN; per-decision INFO requires -lv 4 or -v. See docs/backend/data/qwen-placement-1ab0542510.md (709553bb95).

*Category: architecture*

---
*Captured: 2026-12-18*

## Related

[Qwen4 first ring refusal](./obs-2026-12-18-b70-qwen4-first-ring-refusal-precedes-allocation.md)
