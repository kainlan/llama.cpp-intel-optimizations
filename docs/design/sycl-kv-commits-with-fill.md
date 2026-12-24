# KV that commits as the context fills (scope, 2026-12-11)

Status: **Full guarantee retained (2026-12-18, `do5v`).** The owner chose option 1 in section 4.
Keep eager physical backing and the full ledger reservation. Do not admit a smaller prompt on the
assumption that the rest of its context can be funded later. A1 and A2 remain proposals, not defaults.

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

#### A0: why unlock, discard and relock is not a transaction (`m23v`)

[The Linux test](../../tests/test-sycl-host-cpu-mapping.cpp) links the actual `host-cpu-mapping.cpp` alone.
In a disposable child it changes **only** one private mapping to on-fault locking after discarding its eager
pages. The other owners use the unmodified eager wrapper. This probes the kernel, not the buffer interface,
`mem_handle` lifetime or ledger. One run on Linux 7.1.2, fixed 8 MiB soft `RLIMIT_MEMLOCK`, KiB:

| Observation | Candidate `smaps` Rss / Locked | Process `VmLck` |
| --- | ---: | ---: |
| 4 MiB + 1 byte rounded to 6 MiB, before caller touch | 6144 / 6144 | 6144 |
| On-fault, plus a 2 MiB eager peer; read byte 0 | 0 / 0 | 8192 |
| Write byte 0, then read at 4 MiB | 2048 / 2048 | 8192 |
| Write at 4 MiB | 4096 / 4096 | 8192 |
| Nonzero fill, then uncontended discard and relock | 0 / 0 | 8192 |
| Refill, discard, admit a third 2 MiB owner, relock fails (`ENOMEM`) | 0 / 0, unlocked | 4096 |

The same third request **before** discard is refused and unmapped once, leaving both owners intact. Ordinary
`MADV_DONTNEED` while locked fails with `EINVAL`, preserving the sentinel. After `munlock` a competitor can
take the headroom even without a limit change. By relock time `MADV_DONTNEED` has already destroyed the
old data: even after releasing the competitor, a successful `mlock2` retry restores the lock but reads back
zero instead of the sentinel. Both eager owners retain their bytes. This interleaving needs no concurrent
reader. `MADV_DONTNEED_LOCKED` preserved lock charge through discard and refill on this kernel; that control
proves neither portability nor how to handle a partial failure or an outstanding reader.

**Do not activate `vt17` on that basis.** `llama_memory_bufs::emplace` clears padding at creation;
`llama_kv_cache::clear(true)` resets cells and heads **before** issuing the `void` buffer clears. The shared
`ggml_backend_sycl_host_buffer_clear` synchronizes queues and calls `memset`; it cannot report failed relock.
Before discard, prove exclusive access through the last CPU reader and keep each buffer's handle live. Require
an infallible clear or a fallible transaction that preserves old data, locks and metadata across all buffers on
failure. Never expose an unlocked buffer, silently skip a reused range, or release another owner's claim.

#### Proposed A1 and A2 (not active)

- Only context KV would use `mlock2(ptr, len, MLOCK_ONFAULT)` instead of `mlock`. The full range counts
  against the lock limit immediately. Faults can populate pages on reads as well as writes; shared zero pages
  and huge-page granularity affect what is measured. Other HOST_CPU consumers keep today's full lock.
- Skip the creation-time zero clear only for a known fresh, zeroed `SYCL_KV_Host` mapping. Preserve nonzero
  clears, and reset every byte including padding on reuse. The reset mechanism remains open (A0 above).
- The ledger learns two figures for such an allocation: reserved and committed (resident). The committed figure comes
  from the mapping (`mincore` or `/proc/self/smaps` `Locked:` over the range, read at a graph boundary, not per
  token). The WARN `KV overflow re-placed to host tier` gains "committed X MB of Y MB".
- Every reader that sizes host room (the runtime-context transaction, the host working-set WARN, the
  `[HOSTMEM]` phase lines) reads the figure section 4 picks.
- Side effects to check: KV save/restore and `seq_rm` (llama-kv-cache state I/O reads only used cells; confirm), the
  QSA indexer cache (`src/llama-memory-hybrid-idx.cpp`) whose rows live in the same kind of buffer, `MADV_HUGEPAGE`
  with on-fault locking (2 MB faults are fine), and the full `RLIMIT_MEMLOCK` charge.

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

B0 (`u38q`) was inconclusive: [different placement, ring dispatch and generated tokens](../backend/data/qwen-tp42-b70.md)
prevent scoring the two arms. No automatic layer migration follows from that result.

#### Device loan boundary (`6uon`, model only)

The [host preflight](../../ggml/src/ggml-sycl/tests/kv-loan-preflight.hpp) exercises the reservation
contract in [test-kv-runtime-demotion](../../ggml/src/ggml-sycl/tests/test-kv-runtime-demotion.cpp).
The unified cache retains the entire physical extent. A loan changes its contents, not its charge.
Never return a partially used linear tensor's suffix to the allocator: a padded kernel, restore or
sequence edit can address it even when the token count is small.

1. At a quiescent boundary check the context and generation. For independently addressable chunks,
   reserve the union of occupied cells **after edits**, padded reads, indexer re-pool and the complete
   next write set at fixed offsets. Account K, V and indexer pitches separately, including tail padding.
   Reject geometry that cannot accommodate a full refill. With contiguous KV, stay static.
2. Fit whole gate/up/down triplets into the remaining holes, charging each rounded extent. A failed fit
   leaves that expert on its existing tier. No loan may depend on a future allocation to give KV back.
3. Before overwriting any borrowed bytes require a durable source for the displaced expert, completed
   last-use events, a reserved staging and rollback path and successful copies. Only then publish the
   new generation with its executor assignments, pointer tables and graph invalidations. On failure,
   retain the old generation and contents. Teardown waits for all consumers and returns the extent once.

The test models disjointness and rejects stale, busy, incomplete or over-budget transitions. It cannot
prove copy completion, recovery after a partial device write or isolation of live raw tensor pointers.
There is no production switch or credited memory saving. The default Qwen3.8 context still reserves
7665 MiB for 12 device layers, and the host guarantee in section 4 is unchanged.

**Decision for the Dec 18 plan: stay static.** The shorter-context observation (`6uon` c-i9av)
put 2549 more triplets on the card but changed the contract. Its 19.68 to 20.71 tokens/s was
inside the single-run noise band. It does not establish a benefit at full context. Whole-layer
handback avoids sublayer aliases but returns no room from a partly occupied layer unless a second
backing and an executor transition are funded. Fixed chunks need separate addressability in every
reader, including replay. Neither alternative clears both gates. `GGML_SYCL_PLAN_CTX_FILL_PCT`
is a load-time cost estimate, never a liveness test. Do not substitute either a fixed CPU bandwidth
or a measured dot-only rate for the net wall cost of the displaced jobs and completed transfers.

| Boundary | Ownership and failure rule for any future implementation |
| --- | --- |
| Admit a loan | Keep the entire context charge. Require exclusive chunk leases, durable expert source and reserved rollback capacity. Decline the loan if any are missing. |
| Schedule handback | Plan at least the entire next batch ahead, before graph binding. A jump, sequence edit or restore must cover all touched chunks, not just the frontier. If this cannot be guaranteed without stalling a writer, do not lend. |
| Withdraw a triplet | Use the named plan transaction. No forced reclaim, no bypass of `weight_entry_reclaimable`, no submit-thread wait. Until the last reader completes, the old epoch owns the bytes. |
| Publish or abort | Prove completion before publishing the table, placement and graph generation together. A partial write needs byte recovery before the old generation may run; a metadata rollback alone is insufficient. |
| Clear or destroy | Fence every reader of that context, including borrowed layouts. Return the outer extent exactly once; never release a sibling context's lease. |

### Part C: trim the QSA indexer row (small, separate)

Each cell stores a raw indexer key and a pooled-key slot (2 x 128 f16). Only one pooled key per 4 cells is real.
Storing pooled keys once per block saves up to 192 B of 2,560 B per token per layer (7.5 %), more if raw keys are kept
only for the re-pool window that sequence edits need (`mem_idx_stale` in `llama-memory-hybrid-idx.cpp`). Up to about
4.5 GB at 1M, nothing at a shallow fill once Part A lands. Low priority.

## 4. The owner's decision: what does a KV reservation promise?

The owner selected **1**. Refuse at open if necessary. A ledger charge does not guarantee future
physical pages. A page fault is not a recoverable allocation error: option 2 would require fallible whole-batch
admission before writes and rollback across KV, indexer and recurrent state.

1. **Guaranteed (today's promise, eagerly backed).** The ledger charges the full reservation at open. The
   llama.cpp-fqis refusal under host-memory pressure stays. To keep the guarantee that filling cannot fail for
   lack of host memory while avoiding the 25.6 GB eager lock would require a separate physical guarantee.
2. **Opens on what it needs now, grows as it fills.** The ledger charges committed bytes plus a growth margin. The
   context opens whenever the current prompt fits, honouring "never refuse init" under host-memory pressure. If host
   memory runs out at depth, `llama_decode` returns 1 ("no KV slot"), the upstream answer for a full cache, at the
   depth the host allowed. Risk: a run can die at depth that the guaranteed policy would have refused up front.

The dense two-owner test (`lzsf`) excludes a concurrent reader and preserves contents and metadata
when prefault fails on the second mapping. Its access lock does not cover the raw pointers in live
graphs, and a successful clear touches every page. Neither this test nor the device loan preflight
establishes equivalent physical backing. Do not unlock, discard or lend guaranteed pages on their strength.

## 5. Acceptance (both cards, default context, no `-c`)

- Qwen4 v1.2 B70 with the 4,493-token prompt: same text md5 as master on the same day (the template writes the date),
  decode and prompt within noise of master by an interleaved ABBA. Compare anonymous KV mappings' `smaps`
  Rss and Locked against fill (about 110 MB payload plus page and padding overhead, not 25.6 GB). Attribute
  only exact ranges, not merged VMAs. `VmLck` measures the lock charge; GPU host backing is a separate safety
  gate, not a measure of this CPU memory.
- The long real-text prompt arm, plus a run that fills past one 2 MB huge page per layer several times, decodes the
  same tokens as master.
- GPT-OSS 20B B50 at default context (3,072 MB host KV today): gate passes, no regression.
- Mistral gate unchanged (no host KV).
- Under policy 2: a fault-injection unit test (the existing `HOST_CPU_MLOCK_FAIL` hook style) where growth fails
  returns a full-cache error from decode, not an abort.

## 6. K1: does the GPU attention match the CPU attention the model uses today (`xtyg`)

Question: can the CPU attention island of the Q4R model be moved to the GPU at unchanged capacity (1,048,576
tokens)? Two things decide it. First, do the GPU numbers agree with the CPU numbers? Second, does the removed
CPU time pay for the copies, the transition and the displaced experts? This section covers the fixture and the
decision table, then the one GPU run.

### The fixture

`tests/test-sycl-fattn-cpu-gpu-parity.cpp`. It feeds the same inputs to the CPU path used today
(`GGML_CPU_FA_F16_ROWS=1`, `LLAMA_KV_ROWS_DISABLE=1`), to a CPU reference path, and to the GPU path (run twice
for repeatability). Stages, in order: K write, V write, indexer score, top-k, mask, attention, downstream
projection. Shapes: F16, head size 256, 16 query heads over 2 KV heads, 512, 1024, 1536 and 1792 columns, the
230-token tail, one-token decode, plus one synthetic shape with a selection. It prints one `K1_JSON` line per
stage and shape with the first differing element, its two bit patterns and the op that made it, then one
`K1_VERDICT` line per shape and `K1_DONE`.

Modes: `--self-test` (comparator and decision rule, no tensors, 8 planted-broken variants each fail it),
`--cpu-pair` (CPU today against CPU reference, host only), default (the GPU, SYCL build only). The first two are
ctests (`test-sycl-fattn-cpu-gpu-parity-self-test`, `-cpu-pair`). The GPU mode is a binary, not a ctest.

### Decision table

| Result | Verdict |
|---|---|
| no GPU result | INCONCLUSIVE |
| GPU not repeatable, or masked-column invariance fails, or NaN/Inf differ | NO-GO |
| drift before attention (K/V write, indexer score, top-k, mask) | NO-GO |
| attention drift above 2x the spread between the two CPU paths | NO-GO |
| all stages bit-exact, or equal to the CPU reference, or signed-zero drift only with exact propagation, or attention drift within 2x that spread | SHADOW-WORTHY |

SHADOW-WORTHY only asks for a shadow run in the real model. A synthetic exact result alone cannot lift the static
KV policy of section 4.

### What the host-only run already shows

The CPU path used today and the CPU reference agree bit for bit on K write, V write, indexer score, top-k and mask
on every shape. Attention is where they first differ: 91 to 96 percent of elements differ, by at most about
1.2e-7 to 2.1e-7 against values of 0.05 to 1.0. That is rounding-order drift. So a bit-exact GPU match against
today's CPU is not the realistic bar, and the rule above compares the GPU drift with that CPU-to-CPU spread.
Masked-column invariance holds on all CPU paths, but it is only a real test on the shapes that have dead columns
(tail, padding, selection).

### Economics (ledger arithmetic, not a measurement)

Ledger ceilings from A2: prompt 641.0 ms (12.4 percent of the 5,157.7 ms prompt wall), decode 2,119.4 ms (28.5
percent of the 7,424.4 ms decode wall). The bar is more than 10 percent net, so 515.8 ms (prompt) and 742.4 ms
(decode). Overhead that fits before the bar fails: 125.2 ms prompt (about 3.1 ms per layer batch) and 1,376.9 ms
decode (about 10.8 ms per step). Removing only the prompt CPU split compute (492.3 ms) is 9.5 percent, below the
bar. A shorter context is not a control. The cost of the experts displaced from VRAM is not priced anywhere yet;
attention layers 27, 31, 35 and 39 sit in host-expert layers. It needs a shadow measurement by the lead.

### Not known

The real indexer head count (the fixture assumes 4), real activations, the real cache layout, graph replay,
and what makes the prompt path less exact.

### GPU result (B70, one run, 2026-12-23)

**NO-GO on all six shapes under the table above.** The bits first differ at the indexer score. The GPU repeats
itself exactly, K and V writes match, and the top-k picks and the mask match on every shape, so the score drift
(at most 4.8e-7 against values up to 3.3) changed no selection here. The largest attention differences:

| Shape | GPU against today's CPU | Today's CPU against the CPU reference | Largest value |
|---|---:|---:|---:|
| 512 tokens, 512 columns | 3.1e-4 | 2.1e-7 | 1.0 |
| 512 tokens, 1024 columns | 2.7e-5 | 2.1e-7 | 0.12 |
| 512 tokens, 1536 columns | 1.9e-5 | 1.3e-7 | 0.075 |
| 230-token tail, 1792 columns | 1.7e-5 | 1.2e-7 | 0.083 |
| 512 tokens, 1536 columns, synthetic selection | 3.3e-5 | 1.5e-7 | 0.15 |
| One-token decode, 1792 columns | 3.0e-8 | 1.5e-7 | 0.052 |

- **Prompt:** the GPU differs by 130 to 1,500 times the spread between the two CPU paths. That size fits
  half-precision arithmetic, but the cause was not isolated. Moving prompt attention stays NO-GO.
- **Decode:** the GPU differs from today's CPU by less than the CPU paths differ from each other. It is still not
  bit-exact, so the table says NO-GO. The ruling below replaces the exact-bits bar for decode only.

**Owner ruling, 2026-12-23: a tolerance for decode attention.** On the ten host-KV layers, one-token decode attention
may run on the GPU, opt-in, when its output differs from today's CPU by no more than the two CPU paths differ from
each other on the same input, and the generated tokens are identical. How it is applied:

- Prompt attention is outside that spread and stays on the CPU. A device copy of the KV is therefore filled after the
  prompt, not by it.
- The ruling covers the attention output. K and V writes, the top-k picks and the mask must stay bit-exact against
  today's model. In the model the indexer score, the top-k and the mask already run on the GPU
  ([decode edges](../backend/data/qwen4-decode-edges.md), copies 9 and 11); only the fixture's reference path runs them
  on the CPU. They stay where they run today, so the ruling changes nothing for them.
- The fixture keeps its strict table, so it still prints NO-GO for decode. Read the decode row against this ruling.
- Synthetic inputs do not admit anything. A shadow run in the real model still has to show both conditions, and the
  net gain must still pass the 10 percent bar above. No default changes.

Run it again with `ONEAPI_DEVICE_SELECTOR=level_zero:0 GGML_CPU_FA_F16_ROWS=1 LLAMA_KV_ROWS_DISABLE=1` and
`test-sycl-fattn-cpu-gpu-parity`, under `GPU.lock`, by hand.

## 7. K4: a bounded device mirror for decode attention, and the way back (`tlsj`)

Question: on the ten host-KV layers, can one-token decode attention read a bounded device copy of K and V, with a way
back to the host that needs no copy and no allocation? This is a design review. It changes no production code. The
signed verdict is at the end of the section: **GO with conditions**, for the reservation and binding packages (K5 and
K5b, off by default) and not yet for a live prototype.

Terms. A cell is one token position in one layer. A row is the bytes of one cell in one tensor: 1,024 B in K and
1,024 B in V (two KV heads of 256 half-precision values), 512 B in the indexer storage. `cap` is the number of cells
the mirror of one layer holds. It is fixed when the context opens. The frontier is the highest used cell plus one.
Host form is today's graph: attention on the CPU over the host tensors. Device form is the same step with K and V
read from the mirror on the GPU.

### Design note

**Invariant.** While a device kernel can read the mirror of a layer, the mirror bytes equal the host tensor bytes over
cells `[0, cap)`, and no device access touches a cell at or past `cap`. The host tensor holds every cell at every
moment, so dropping the mirror loses nothing.

**Failure model.** The mirror is a second copy, so it can fail in three ways. A host cell changes and the mirror cell
does not. A device access leaves `[0, cap)`. The way back is missing when it is needed. Five actors can cause that:
the decode graph (row writes at any index, a padded read), every writer of the host tensor that is not the decode
graph (clear, restore, memset, K-shift, a step built in host form), the indexer's pool rebuild, a kernel that still
runs when the next step is planned, and the planner that sizes the slots.

**Classes.** One per hazard in the package's RED list. Each row names the code that produces the hazard and the check
that refuses it. File names without a directory are in `src/`.

| Class | Hazard | Where it comes from | Refused when |
|---|---|---|---|
| A | noncontiguous edit | `cpy_k` and `cpy_v` write a row list at any cell index (`llama-kv-cache.cpp:1803`, `:1838`); `seq_rm` frees cells below the frontier (`:683-738`) and a later step refills them | the device write list is not the host write list, element for element |
| B | padded read past the frontier | `get_n_kv` pads the read extent to a multiple of 256 cells (`llama-kv-cache.cpp:1590-1603`) | the padded extent is above `cap` |
| C | index re-pool | after an edit, the first ubatch rewrites pooled slots below the frontier (`llama-memory-hybrid-idx.cpp:771-781`); any step built in host form has the same shape | a step built in host form wrote rows after the last fill (the edit epoch moved) |
| D | cross-chunk write | a write index at or past `cap` would land outside the mirror | any write index is at or past `cap` |
| E | restore | `state_read_data` (`llama-kv-cache.cpp:3150`), `state_clear` (`:3349`), `clear` (`:676-679`) and the K-shift (`:1169`) write the host tensor outside the decode graph | a writer outside the decode graph ran after the last fill (the host epoch moved) |
| F | missing durable copy | a device row written with no host row | the device twin has no edge from the host write |
| G | busy reader | a kernel still reads the mirror when a refill or the next step is planned | the claim on the mirror slot is held |
| H | insufficient rollback capacity | a host slot smaller than the whole layer | the host slot cannot fund every cell of the layer |

**One mechanism.** One preflight per layer and decode step, on the host, before the graph is built. Its inputs are the
step's write indices, the padded read extent, two counters and the slot table. The host epoch moves when a writer
outside the decode graph changes the host tensor. The edit epoch moves when a step built in host form writes rows. The
mirror remembers both as they were at its last fill. The preflight answers bind or refuse, and a refusal names its
class. It checks A, B, C, D, E, F, H and then G. G is last because it takes the reader claim, the only side effect, so
a refusal changes nothing. A refused step is built in host form, which is today's graph and needs nothing from the
mirror. Nothing else decides: the device kernel has no bounds logic of its own, and a writer of the host tensor knows
nothing about the mirror except that it moves the host epoch. A refill takes the same claim, copies host cells
`[0, cap)` to the mirror at a decode boundary after the last reader, and remembers both counters.

The model of this preflight is `kv_loan_test::mirror` in `ggml/src/ggml-sycl/tests/kv-loan-preflight.hpp`. It uses the
production claim table (`kv_tenant_slots`) and host memory only. The `mirror_*` cases of
`ggml/src/ggml-sycl/tests/test-kv-runtime-demotion.cpp` cover each class, the refusal order, the way back, the refill
and growth up to the cap. The model proves the decision rule. It does not prove a device queue, a graph or a lifetime.

### 1. Readers and writers of a host-KV layer

Read at `8ec30dde31`. `kv` is the number of cells in the cache (1,048,576), `n_kv` the padded read extent, `row` the
bytes of one cell. Marks: **bounded** means the byte range is a closed function of cell indices at the cited line.
**Not proven** names what is missing. **Not reachable** is for this model with one sequence. Files without a directory
are in `src/`; `fattn.cpp` and `ggml-sycl.cpp` are in `ggml/src/ggml-sycl/`.

| # | Site | Tensor | Access and byte range | Thread or queue | Pointer past the call | Mark |
|---|---|---|---|---|---|---|
| W1 | `cpy_k`, `cpy_v`: `ggml_set_rows` (`llama-kv-cache.cpp:1803`, `:1838`, built at `models/qwen4exp.cpp:1275-1276`) | K, V | write one row per token at `idx*row`; a list of any cell indices, not a run; no padding | graph, CPU threads (the tensor is host tier) | none | bounded per row; the list is a preflight input (A, D) |
| W2 | `clear(true)`: `ggml_backend_buffer_clear` (`llama-kv-cache.cpp:676-679`) | K, V | write the whole buffer, all `kv` cells | caller, no graph | none | bounded; moves the host epoch (E) |
| W3 | `state_read_data` (`llama-kv-cache.cpp:3150`; K `:3232-3233`, V `:3266-3267`) | K, V | write runs `[from*row, to*row)` of consecutive cells | caller; with the host reader the bytes land in its destructor (`llama-context.cpp:7900-7922`), before `state_set_data` returns (`:8358`) | tensor, offset and size, no data pointer | bounded; moves the host epoch (E) |
| W4 | `state_clear` (`llama-kv-cache.cpp:3349`): `ggml_backend_tensor_memset` (K `:3378`, `:3381`; V `:3400`, `:3403`) | K, V | zero a run of cells, or single cells | caller, no graph | none | bounded; moves the host epoch (E) |
| W5 | stream copy in `update` (`llama-kv-cache.cpp:1112-1139`) | K, V | copy a whole stream tensor | caller, after `llama_synchronize` (`:1115`) | none | not reachable: it asserts more than one stream (`:1113`), and one sequence has one (`:209`) |
| W6 | K-shift in `update` (`llama-kv-cache.cpp:1142-1182`; graph built `:1160`, computed `:1169`) | K | rewrite K in place | graph, CPU threads | none | bounded (whole tensor); reachable, the gate refuses two other cases only (`:1496-1505`); moves the host epoch (E) |
| R1 | `get_k`, `get_v` views (`llama-kv-cache.cpp:1711`, `:1734`), read by the masked attention (`llama-graph.cpp:3421`) | K, V | read `[0, n_kv*row)`; `n_kv = min(kv, max(256, frontier padded to 256))` (`llama-kv-cache.cpp:1590-1603`), so up to 255 cells past the frontier | graph, CPU threads | none | bounded (B) |
| R2 | the same views read by the row-list attention (`llama-graph.cpp:3418`) | K, V | read the rows of a list | graph, CPU threads | none | bounded on the host; no SYCL kernel takes a row list (`fattn.cpp:2728-2732`), so there is no device form |
| R3 | `state_write_data` (`llama-kv-cache.cpp:2871`; K `:2900-2903`, V `:2927-2930`) | K, V | read runs of used cells | caller; the host writer moves the bytes in its destructor (`llama-context.cpp:7829-7852`) | tensor, offset and size | bounded, read only |
| R4 | on-device sequence state (`llama-context.cpp:8020-8114`) | K, V | read runs of used cells | caller | a `ggml_view_1d` over the KV tensor is kept across calls (`:8056`, `:8061-8101`) | not proven for a design that moves or lends the host tensor; this design never does |
| R5 | device attention kernel, device form only (`fattn.cpp:3867-3877`) | mirror of K, V | read `[0, n_kv*row)`; the `n_kv_max` hint is ignored and the mask decides (`:3845-3846`); F16 only (`:2761-2766`) | device queue; may still run after `graph_compute` returns | raw device pointers in the queued kernel and in a recorded replay graph | not proven: K5 must show the mirror outlives every queued kernel and every recording (G) |
| I1 | raw indexer key: `cpy_k` (`models/qwen4exp.cpp:1053`) | indexer | write one row per token: key part, pooled part zeroed | graph, CPU threads | none | bounded per row; not mirrored |
| I2 | `gather_key_gate` (`llama-memory-hybrid-idx.cpp:692-693`) over a view of all cells (`:688`) | indexer | read a row list | graph, CPU threads | none | bounded per row; not mirrored |
| I3 | `scatter_pooled` (`llama-memory-hybrid-idx.cpp:696-697`) over a view of all cells (`:689`) | indexer | write a row list: each pool's last member row; after an edit, rows below the frontier (`:771-781`) | graph, CPU threads | none | bounded per row; not mirrored (C applies if it ever is) |
| I4 | `gather_pooled` (`llama-memory-hybrid-idx.cpp:700-701`) | indexer | read every pooled row; the result is uploaded for the score (`docs/backend/data/qwen4-decode-edges.md`, copy 9) | graph, CPU threads | none | bounded per row; not mirrored |

Not in the table because they touch no tensor byte: `seq_rm` (`llama-kv-cache.cpp:683-738`) and `seq_cp` inside one
stream (`:752-777`) change cell metadata only. `seq_rm` moves the head down (`:707-708`), so a later step can write
below the frontier. That is class A.

What the table says for the mirror:

- W1 is the only writer inside the decode loop. Its device twin takes the same index list (A), and every index must be
  below `cap` (D).
- W2, W3, W4 and W6 run outside the decode graph and write runs or whole tensors. They get no device twin. Each moves
  the host epoch, and the next preflight refuses until a refill (E).
- R1 is the only padded access (B).
- No existing reader or writer changes the bytes it reads or writes. W2, W3, W4 and W6 each gain one step: move the
  host epoch. A writer that forgets leaves a stale mirror bound, so this is the one place the design can fail open.
  The one data pointer held across calls (R4) points at the host tensor, which this design never moves, lends or
  shrinks.
- The indexer storage stays on the host. The mirror holds K and V only.
- Replay: today these layers' attention runs on the CPU (`docs/backend/data/qwen4-decode-edges.md`, copies 10 to 12),
  so no recorded device graph holds a K or V pointer. In device form a recording holds the mirror's device pointers
  (R5). The mirror is allocated once and never moves, so those pointers stay valid while the context lives. The order
  at context destroy (recordings dropped before the mirror is released) is not proven and is K5's to show.
- Context destroy: the host tenant slots are erased by context id (`ggml-sycl.cpp:12394-12407`). The mirror needs the
  same rule, after the last kernel and recording.

### 2. What it can save

Per decode step, ten layers. The bar is 10 percent of the untraced step of 34.90 ms
([decode edges](../backend/data/qwen4-decode-edges.md), `default, 87f6604b57`): **3.49 ms**. That step is a median over
steps 30 to 125, which all attend to 2,048 cells. The same default arm moved by 1.7 ms between loads there, so only
paired interleaved runs can show a gain of this size.

The attention times are measured in the fixture, not in the model
([data](../backend/data/qwen4-decode-attn-time-73de8ae399.txt), mean of the two half medians, per layer):

| Attention arm, us a layer | 1,792 cells | 2,048 cells |
|---|---:|---:|
| CPU, K and V still in the last-level cache | 343.7 | 399.8 |
| CPU, K and V evicted first | 387.3 | 445.5 |
| GPU, queued after its inputs | 84.6 | 88.1 |

| Item, ms a step | Value | Kind | From |
|---|---:|---|---|
| Attention saved, CPU evicted | 3.46 | derived | table above, weighted over 26 steps at 1,792 cells and 101 at 2,048 |
| Attention saved, CPU warm | 3.01 | derived | same |
| Copies removed (query, mask, attention output; 30 a step) | at most 0.48 | derived from one measured pair | decode edges, rows 10 to 12 and the P5 result |
| **Best case** (evicted) | **3.94** (11.3 percent) | derived | 0.45 above the bar |
| **Low case** (warm) | **3.49** (10.0 percent) | derived | 0.00 above the bar |
| Preflight on the host | unknown | | |
| 20 row writes into the mirror, and their wait on the host row writes | unknown | | the K and V copies to the host stay |
| Refill after the first prompt: one copy of `cap` cells, 40 MiB at 2,048 | time unknown | size derived | once, not per step |
| Graph memory for GPU attention | unknown | | |
| Other GPU work delayed by the attention kernels | unknown | | |
| Expert triplets displaced | 0 at up to 2,048 cells | derived | 40 MiB fits in the 85.9 MiB of free room, if the graph needs no extra reserve ([table](../backend/data/qwen4-kv-triplet-loss.txt)) |

At the 2,048 cells of the median step the same sums are 4.05 ms (evicted) and 3.60 ms (warm). Which CPU figure applies
in the model is unknown. So the 0.45 ms of the best case must cover every unknown row above. In the low case nothing
is left, and any overhead fails the bar. The traced ledger figures of section 6 are upper bounds. Do not use them
here.

### 3. Capacity

The planner left 85.9 MiB (90,072,678 B) free for KV with 6,604 expert triplets on the card
([roofline](../backend/data/qwen4-b70-roofline.md), "Capacity and conditional service limits"). K and V of ten layers
take 20,480 B a cell. So the mirror holds **4,352 cells** in that room (a multiple of 256). The indexer is not
mirrored. That room is left over, not reserved: K5 has to plan it.

A longer context stays in host form. The gate prompt of 4,493 tokens with 128 predictions needs 4,864 padded cells,
95.0 MiB. It does not fit without giving up about three triplets, so class B refuses it and it runs as today. The
1,766-token prompt with 128 predictions needs 2,048 cells and fits.

### 4. The way back, authority and publication

**Authority.** The host tensor holds every cell at every moment. A device-form step writes the host row first and the
mirror row after it. So the mirror is never the only copy.

**Way back.** Build the next step in host form. No byte is copied and nothing is allocated. This needs both graph forms
to be reserved when the context opens. The first version does not go forward again by itself (plan, rule 3): it fills
once after the first prompt, and after a refusal the context stays in host form.

**Publication.** Two things are bound. The mirror slot and its size are fixed at open. The existing first publish of
the runtime context can carry them: `llama_context::sycl_publish_runtime_context` (`src/llama-context.cpp:2323`) calls
`ggml_sycl_set_runtime_context_for_model_impl` (`ggml/src/ggml-sycl/ggml-sycl.cpp:31919`). It already reserves the
host tenant slots before it publishes anything, and a republish never allocates (`:31990-32015`). It answers busy
while an invocation or a graph is open (`:32076`). The choice of graph form is made on the host for each step and
publishes nothing.

**Missing pieces.** The published section and the tenant table have no device mirror row. A second publish in the
middle of decode has no caller: `ggml_backend_sycl_graph_invalidate` and `_synchronize_for_replan`
(`ggml-sycl.cpp:128859`, `:128875`) are registered, and only `tests/test-sycl-replan-hooks.cpp` uses them. This
design needs no second publish, because the mirror never moves or grows. A design that resizes it would.

### 5. The attention form

The mirror needs the masked attention form. The fixture and the 34.90 ms run both set `LLAMA_KV_ROWS_DISABLE=1` (the
data file, line 2; the P5 device run script, which is not committed, sets it for every arm). Without it this model
takes row lists for one-token decode (`src/models/qwen4exp.cpp:891-895`, `src/llama-context.cpp:1522-1538`,
`:2551-2565`). No SYCL kernel takes a row list (R2), so a layer with row lists stays in host form and the mirror gains
nothing (`llama.cpp-gvfm`). How the row-list CPU time compares with the masked CPU time on these steps is not measured.
The indexer score, the top-k and the mask already run on the GPU and stay there.

### 6. What each later package implements

**K5 (`llama.cpp-0f3w`), the reservation.** One device tenant for each host-KV layer: K and V, `cap` cells, fixed at
open, planned together with the graph memory of both graph forms and any staging the refill needs. No room means no
mirror, and the context opens as today. Host admission does not change. Open proof: the mirror outlives every queued
kernel and every recorded graph that holds its pointers, in both teardown orders, and two contexts never share a slot.

**K5b (`llama.cpp-rs5a`), the binding, off by default.** The preflight in the step-building path. It refuses on every
claim result but OK (the model tests only the busy one: a missing slot has no cells there, so class B refuses first).
The device row write, with the same index list as the host one and an edge from it. The epoch moves at W2, W3, W4, W6
and at a host-form step that writes. Masked attention that reads the mirror. Open proof: how a graph names the mirror
tensor, and that a reused or replayed graph of the other form is never run.

**K6 (`llama.cpp-ov7m`), the opt-in prototype.** The refill at a decode boundary: it depends on the claim's event, it
releases the claim with the copy's event, and the submit thread does not wait. Then the shadow run and the measurement
below. Open proof: on the real queue no earlier kernel still reads the mirror when the refill writes it, and a failed
or partial refill leaves the step in host form.

**K7 (`llama.cpp-mcgv`), growth and state.** Growth past `cap`, sequence edits, state save and load, clear, two
contexts, teardown in both orders. Open proof: every writer of the host tensor moves the host epoch. A test must drive
each writer and see the refusal, and condition 2 below must catch a writer nobody listed.

### 7. Verdict

**GO with conditions.** Signed: `llama.cpp-tlsj` design review, 2026-12-23.

**On hold since 2026-12-23, before K5 was built.** A measurement in the model
([KV on the device](../backend/data/qwen4-decode-kv-on-device.md)) shows 12.94 ms a step when all KV of the ten layers,
the indexer included, is on the B70, at nearly the same expert count. This mirror holds K and V only and removes 3 of
the 12 scheduler copies a layer, so its estimate stays 3.5 to 3.9 ms. The same data show that giving up experts for KV
room costs little. K5 waits for a revised design that moves the whole decode KV of a layer.

For: every reader and writer of a host-KV layer is listed, and each hazard found has a refusal with a host test. The way
back needs no copy and no allocation. K and V of the 1,766-token run fit in room the planner left free. Against: the
gain clears the bar by 0.45 ms at best and not at all in the low case, the default attention form cannot use the
mirror, and the long gate prompt does not fit. So the verdict admits K5 and K5b. It does not promise a speedup.

K6 may start when K5 and K5b have closed their open proofs. It stops, and the static host KV stays, if any check fails:

| # | Check | It fails when |
|---|---|---|
| 1 | Shadow run in the real model, the ruling of section 6 | decode attention differs from the CPU by more than the CPU paths differ, or K or V writes, top-k or mask differ in any bit, or one generated token differs |
| 2 | Mirror read back after each bound step and each refill, in a check mode | any byte of `[0, cap)` differs from the host tensor; or, with one epoch move removed on purpose, the check still passes |
| 3 | Paired interleaved runs, all overhead included, against the fastest default host arm (masked or row lists) | the step is not more than 10 percent shorter |
| 4 | Unified-cache allocations between the first publish and destroy | switching the graph form allocates anything |
| 5 | Expert placement with and without the mirror | a triplet moves off the card and check 3 did not include that cost |
| 6 | The 4,493-token gate prompt on the same day as master | the mirror binds, or the text differs |
| 7 | Destroy with a kernel queued and a recording alive | the mirror is released before either is done |
