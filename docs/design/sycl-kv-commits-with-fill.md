# KV that commits as the context fills (scope, 2026-12-11)

Status: scope only, no code. Owner asked for it on 2026-12-11 after the Qwen4 KV-size analysis. One decision in
section 4 is the owner's; everything else is the maintainer's design.

## 1. The problem, measured

Qwen4-35B-A3B-Unbound v1.2 Q8_0 on the B70 at its default context (n_ctx 1,048,576, no `-c`), master `03cfb6c0bd`,
run of 2026-12-10:

- `[SYCL-PLAN] KV overflow re-placed to host tier: 10 layer(s) demoted, 0 SWA (25600.0 MB host KV, layers 3..39)`;
  the device had 85.9 MB free for KV.
- That is 2,560 B per token per full-attention layer (K+V 2,048 B f16 with 2 KV heads x 256, plus the QSA indexer
  row of 512 B), times 10 layers, times 1,048,576 tokens.
- The 4,493-token real prompt fills 0.43 % of it: about 110 MB of the 25.6 GB.
- Decode 14.73 t/s, prompt 152.58 t/s.

Where the 25.6 GB goes today:

1. `SYCL_KV_Host` (`ggml_backend_sycl_kv_host_buffer_type`, `ggml/src/ggml-sycl/ggml-sycl.cpp`, search
   `ggml_backend_sycl_kv_host_buffer_type_alloc_buffer`) asks the unified cache for a HOST_CPU allocation of role KV.
2. The HOST_CPU tier (`unified-cache.cpp`, the `tier == alloc_tier::HOST_CPU` branch; wrapper `host-cpu-mapping.cpp`)
   makes one anonymous mapping, `MADV_HUGEPAGE`, **mlocked in full**. mlock faults in and pins every page before it
   returns, so the whole 25.6 GB is physical and unswappable at context creation, and the mlock itself takes seconds.
3. The host ledger charges the full mapped size at the owner entry (`host_ledger_room()`,
   `unified-cache.hpp` "the process-global host ledger"). The runtime-context transaction plans the demoted KV against
   that room before any buffer exists, which is what refused the context in llama.cpp-fqis when ~2,000 leaked `pi`
   processes had taken host memory.
4. `llama_kv_cache::clear(true)` (`src/llama-kv-cache.cpp`, `ggml_backend_buffer_clear(buf, 0)`) zeroes every buffer.
   On an anonymous mapping that is already zero it is redundant, and under any lazy scheme it would touch, and so
   commit, every page.

So the cost is not the format; it is that 1M tokens of room are made physical and locked before the first token.

## 2. What the rulings already say

- Never shrink the context, never refuse init, place the KV (2026-08-31). Optimize at the full default context
  (2026-11-24).
- Room only for the requested context, and a cost-based room once one is requested (2026-10-09/10).
- The unified cache pre-allocates up front and reclaims lazily; a request that fits in free plus reclaimable must get
  its room in the same call (2026-11-27/28).
- llama.cpp-6uon (open, P1): on the device, let experts use KV room the context has not filled and hand it back as it
  fills. Its design note was asked for first (comment c-ezyy).

This scope does not overturn pre-allocation. It separates two things the code treats as one: the **reservation**
(address space and an accounting claim, made up front) and the **commit** (physical, locked pages, made as rows are
written). Pre-allocation is kept for the reservation. The open question is only what the reservation promises
(section 4).

## 3. The work, in three parts

### Part A: host-tier KV commits with fill (the main deliverable)

- The HOST_CPU tier gains a commit mode for role KV: the mapping is reserved in full as today, but locked with
  `mlock2(ptr, len, MLOCK_ONFAULT)` instead of `mlock`. Pages become resident and locked when first written, never
  before, and stay locked (no swap) after that. No fill hook is needed for the physical commit: the first CPU write
  to a page commits it. Weights and every other HOST_CPU consumer keep today's full lock.
- `SYCL_KV_Host` buffers skip the zeroing clear at creation (the mapping is zero). A later `clear(true)` on such a
  buffer releases rather than writes: `munlock` the range, `madvise(MADV_DONTNEED)`, then lock again with
  `MLOCK_ONFAULT`. That returns the pages instead of committing all of them.
- The ledger learns two figures for such an allocation: reserved and committed (resident). The committed figure comes
  from the mapping (`mincore` or `/proc/self/smaps` `Locked:` over the range, read at a graph boundary, not per
  token). The WARN `KV overflow re-placed to host tier` gains "committed X MB of Y MB".
- Every reader that sizes host room (the runtime-context transaction, the host working-set WARN, the
  `[HOSTMEM]` phase lines) reads the figure section 4 picks.
- Side effects to check: KV save/restore and `seq_rm` (llama-kv-cache state I/O reads only used cells; confirm), the
  QSA indexer cache (`src/llama-memory-hybrid-idx.cpp`) whose rows live in the same kind of buffer, `MADV_HUGEPAGE`
  with on-fault locking (2 MB faults are fine), and `RLIMIT_MEMLOCK` (unchanged: the same bytes are locked, later).

Expected effect at the default context with a 4.5K prompt: about 110 MB resident instead of 25.6 GB, and the load no
longer spends seconds in mlock. Throughput should not move (same executor, same bytes read); a first-touch page fault
per 2 MB of new KV per layer is the only new cost, and it falls on prefill.

### Part B: the device side, layer by layer as the context fills

Qwen4's 10 attention layers run on the CPU today because their 1M-token KV cannot fit the B70. At a shallow fill all
10 layers' KV is about 110 MB, which the device could hold if it lent that room from experts. The design that keeps
"placement decides the executor" intact is per layer and changes at a decode boundary:

- a full-attention layer starts device-resident with room for the fill it has, plus a margin;
- when the fill approaches its room, the layer's filled KV is copied to its host reservation and the layer is demoted
  (executor flips to the CPU) in the plan transaction's boundary step, or it takes more room from experts if the
  cost model prefers that;
- the same mechanism, run the other way, is llama.cpp-6uon (experts using KV room the fill has not reached). Part B
  is that ticket generalized to a model whose KV starts on the host. It is built after 6uon's design note, not beside
  it.

Part B is worth building only if the device executor pays for itself. That is unmeasured for Qwen4: task B0 measures
it before any design.

### Part C: trim the QSA indexer row (small, separate)

Each cell stores a raw indexer key and a pooled-key slot (2 x 128 f16). Only one pooled key per 4 cells is real.
Storing pooled keys once per block saves up to 192 B of 2,560 B per token per layer (7.5 %), more if raw keys are kept
only for the re-pool window that sequence edits need (`mem_idx_stale` in `llama-memory-hybrid-idx.cpp`). Up to about
4.5 GB at 1M, nothing at a shallow fill once Part A lands. Low priority.

## 4. The owner's decision: what does a KV reservation promise?

Part A makes commit lazy. What the context promises when it opens is a policy choice:

1. **Guaranteed (today's promise, lazily paid).** The ledger charges the full reservation at open, so the context
   opens only when the full context could fit, and filling it can never fail for lack of host memory. Gains: no
   25.6 GB physically locked while unused (other processes and models can use it), no seconds of mlock at load. The
   llama.cpp-fqis refusal under host-memory pressure stays.
2. **Opens on what it needs now, grows as it fills.** The ledger charges committed bytes plus a growth margin. The
   context opens whenever the current prompt fits, honouring "never refuse init" under host-memory pressure. If host
   memory runs out at depth, `llama_decode` returns 1 ("no KV slot"), the upstream answer for a full cache, at the
   depth the host allowed. Risk: a run can die at depth that the guaranteed policy would have refused up front.

Maintainer's recommendation: 2, with the WARN at open printing the depth the host can hold right now ("host room for
about N tokens now; the context grows into memory as it fills"). It is the policy closest to "never refuse init" and
to the 2026-11-28 "a request that fits gets its room". Task A3 implements whichever is chosen; A1 and A2 are the same
under both.

## 5. Acceptance (both cards, default context, no `-c`)

- Qwen4 v1.2 B70 with the 4,493-token prompt: same text md5 as master on the same day (the template writes the date),
  decode and prompt within noise of master by an interleaved ABBA, GPU host backing and the process `Locked:` figure
  at the end of the run near 110 MB of KV rather than 25.6 GB.
- The long real-text prompt arm, plus a run that fills past one 2 MB huge page per layer several times, decodes the
  same tokens as master.
- GPT-OSS 20B B50 at default context (3,072 MB host KV today): gate passes, no regression.
- Mistral gate unchanged (no host KV).
- Under policy 2: a fault-injection unit test (the existing `HOST_CPU_MLOCK_FAIL` hook style) where growth fails
  returns a full-cache error from decode, not an abort.
