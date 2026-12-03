# Inkling Task 31: demoted KV lives on the CPU tier, and the plan holds its room (llama.cpp-ri1g)

> **Execution:** `team-driven-development` in Claude Code. One fresh implementer per task, fresh reviewers per review.

**Goal:** Inkling-2-Mini loads at its default context (1048576) on the B70 and the B50. Or, when the host cannot hold the
demoted KV, the context transaction refuses it up front, by name, with the context that fits. Today the allocation fails
inside `alloc_buffer`.

**Architecture:** the runtime-context transaction demotes full-attention KV layers to a host tier when VRAM cannot hold
them. Their attention and KV writes then run on the CPU backend: `supports_op` declines every op with a SYCL_KV_Host
operand (ggml-sycl.cpp ~21456-21463). Two things are wrong with that host tier:
1. **The wrong kind of memory.** SYCL_KV_Host asks for pinned USM (`must_host_pinned`, `ggml_sycl_host_buft_intent`,
   ggml-sycl.cpp:59213). No device reads it, so pinning buys nothing. Pinned memory also comes from the pinned pool,
   whose budget is a one-time snapshot of MemAvailable taken at cache build (host-budget.hpp:91-117). That budget was
   8 GB on the B70 and 22 GB on the B50 on 12-02, so 28-33 GB of KV cannot fit (`pinned-pool.cpp:763`).
2. **The room is never planned.** `plan_runtime_kv_residency` / `plan_device_kv_fit`
   (kv-runtime-demotion.cpp:12-80) weigh only VRAM. The transaction records `kv_demoted_host_bytes`
   (ggml-sycl.cpp ~21692) and `refresh_kv_byte_totals` raises `plan.host_zone_kv_bytes` (unified-cache.hpp:1854).
   Nothing checks that the host can hold it. The KV zone stays at its 64 MiB floor (unified-cache.cpp:39504).

The design read: placement decides the executor. KV a CPU executes belongs on the CPU-only tier,
`alloc_tier::HOST_CPU` (unified-cache.hpp:8755). That tier is an anonymous mapping (MADV_HUGEPAGE, mlocked), charged to
the host ledger through `unified_allocate_owner`, never mapped to a device. Its only users today are the lazy tables
(lazy-table.cpp:207, 343). No design document requires host KV to be pinned: canonical-memory-architecture.md:616 says
only "Host zone / kv_host_bytes".

**Rulings that bind this plan:** no -ngl; never shrink the context; no direct `sycl::malloc_*` or `mmap` outside the
unified cache; a refusal names the cause and the context that fits.

**Tech / tests:** C++17, the SYCL backend, host-only ctests under ggml/src/ggml-sycl/tests (Python source contracts in
tests/). Build with `./scripts/sycl-build.sh <target>` in your worktree, and only after the lead's BUILD GO.

## Tasks (one track, sequential: both edit ggml-sycl.cpp)

### Task 31a: SYCL_KV_Host allocates on HOST_CPU

**File scope:** ggml/src/ggml-sycl/ggml-sycl.cpp (`ggml_sycl_host_buft_intent`, `ggml_sycl_host_buft_alloc`, the
KV_HOST buft at ~59734-59770, and the buffer context it wraps, `sycl_host_buf_ctx` ~59300), unified-cache.cpp (role KV
with `must_host_cpu`: tier choice 21835-21850, zone select, the ledger charge 22443 and 23564-23581, reclaim on free),
host-zone plan and select (host-zone-plan.cpp; tests/test-sycl-host-zone-select.cpp:74-75), the tests named below, and
docs/backend/sycl-memory-design.md (one paragraph on the host KV tier).

**Behaviour:**
- A SYCL_KV_Host `alloc_buffer` goes through `unified_allocate_owner` with `must_host_cpu`, role KV, lifetime CONTEXT.
  It charges the host ledger. It never touches the pinned pool, and its buffer holds the owner (`mem_handle`) until the
  buffer is freed.
- The buffer still reports `is_host` and the same buft name, so the KV decline in `supports_op` and
  `llama-kv-cache.cpp:350-383` keep working unchanged.
- `get_max_size` for the KV_HOST buft no longer answers from the pinned KV zone's largest block: a chunk is bounded by
  the chunk cap only.
- RED first: a host-only test asserting that the KV_HOST intent carries `must_host_cpu`, not `must_host_pinned`, and
  selects the HOST_CPU tier. Extend `test-sycl-host-zone-select` or `test-host-cpu-tier`; name the target you use. Add
  a source contract only if no host-only C++ test can reach the intent.

**Done:** the KV_HOST intent is HOST_CPU in a passing host-only test. The static-storage inventory regenerates
(`~/miniconda3/bin/python3 scripts/audit-sycl-static-storage.py`, then `--check` and `--check-classification` rc=0).
Every test whose expectation named the pinned KV zone is updated, with the reason in the commit message.

### Task 31b: the context transaction plans the demoted KV's host room, or refuses up front

**Depends on:** 31a. **File scope:** ggml/src/ggml-sycl/kv-runtime-demotion.cpp/.hpp, the runtime-context
transaction in ggml-sycl.cpp (~21640-21900), tests/test-kv-runtime-demotion.cpp (or the ggml-sycl/tests copy, whichever
the build registers), docs/backend/sycl-memory-design.md.

**Behaviour:**
- `kv_demotion_input` / `kv_device_fit_input` gain the host room the demoted KV may take. That is the host ledger's
  free room for a HOST_CPU charge, read through the cache's own accessor. Never a fresh MemAvailable read in the
  planner.
- When VRAM plus that host room cannot hold the context's KV, the transaction refuses the context before any buffer is
  allocated. The refusal is an ERROR naming the device, the KV bytes needed, the host room available, and the largest
  context that fits, worded like the existing "-c N" hint.
- When it fits, the plan's `host_zone_kv_bytes` (or its HOST_CPU equivalent) carries the demoted bytes, and the
  `KV overflow re-placed` WARN adds "host room X MB of Y MB".
- RED first: a host-only test feeding 28 GB of demoted KV with 10 GB of host room, asserting a refusal with the fitting
  context; and with 60 GB of host room, asserting a fit with the bytes recorded.

**Done:** both tests pass, the existing demotion tests pass, and the transaction never reaches `alloc_buffer` for a
context it cannot hold.

## End-to-End Validation (lead only, GPU)

Run after both tasks merge into feat/inkling2 and the tree builds. Each run is once only, under GPU.lock with the guard,
and records `[HOSTMEM]`, `MemAvailable`, the `[SYCL-PLAN] KV overflow` line and the `[HOST-CPU]` charge.
1. B70 default context, no -c: `GGML_SYCL_MOE_MULTI_GPU=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 900
   ./build/bin/llama-completion -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -no-cnv -p '1, 2, 3, 4, 5,' -n 15 --seed 42
   --temp 0`. Pass: output starts "6, 7, 8" and runs to 15 tokens, or a 31b refusal naming the fitting context, with
   the host room it read.
2. The same on the B50 (`level_zero:1`).
3. The B70 `-c 8192` control and the B50 `-c 8192` control: text identical to the pre-31 tree's.
4. GPU host backing stays under ~100 GiB throughout. Note that HOST_CPU memory is anonymous and mlocked: it shows in
   RssAnon, not in the `Shmem` + remainder figure, so watch MemAvailable as well.
5. The kernel log is clean.

## Known limits
- 28-33 GB of mlocked host KV is real memory. On a host short of memory, the 31b refusal is the expected outcome, not
  a failure.
- Decode speed at 1M with seven or eight CPU-attention layers is not a goal of this task. Measure it once and record it.
