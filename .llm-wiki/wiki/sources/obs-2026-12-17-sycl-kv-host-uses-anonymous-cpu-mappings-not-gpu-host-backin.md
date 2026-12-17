---
type: source
title: "Observation: SYCL_KV_Host uses anonymous CPU mappings, not GPU host backing"
tags:
  - sycl
  - host
  - kv
status: observation
created: 2026-12-17
updated: 2026-12-17
slug: obs-2026-12-17-sycl-kv-host-uses-anonymous-cpu-mappings-not-gpu-host-backin
relevance: medium
observed_at: 2026-12-17T19:02:58.086Z
---

# 🔍 Observation: SYCL_KV_Host uses anonymous CPU mappings, not GPU host backing

The KV-with-fill acceptance in docs/design/sycl-kv-commits-with-fill.md §5 should use mapping-level smaps Rss/Locked for resident KV, not GPU backing or process VmLck. See docs/backend/sycl-memory-design.md:1918 and ggml/src/ggml-sycl/host-cpu-mapping.cpp:83. Host backing remains a separate safety gate.

*Relevance: medium*
*Tags: sycl host kv*

---
*Observed: 2026-12-17T19:02:58.086Z*
