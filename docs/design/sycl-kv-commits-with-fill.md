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

- **Changed by the rulings of 2026-12-24 and 2026-12-26** (`docs/plans/2026-12-24-qwen4-intel-kernels-mtp-nvfp4.md`,
  "Rulings"). They replace "opt-in", "one-token" and "the generated tokens are identical" above:
  - The room is on by default for Qwen4 (`llama.cpp-s3fq`) and is judged by the quality bar in 8.10, not by equal text.
  - Check batches of up to 4 tokens run their attention on the GPU as well, judged by the quality of drafted against
    one-token decode. Drafting itself is opt-in (`--spec-type draft-mtp`).
  - The K and V rows of Qwen4 are NVFP4 by default, judged against an F16 cache at 2K and 32K context
    (`docs/backend/data/qwen4-nvfp4-kv.md`). An explicit `-ctk` or `-ctv` wins.
- Prompt attention is outside that spread and stays on the CPU. A device copy of the KV is therefore filled after the
  prompt, not by it.
- The ruling covers the attention output. K and V writes, the top-k picks and the mask must stay bit-exact against
  today's model. In the model the indexer score, the top-k and the mask already run on the GPU
  ([decode edges](../backend/data/qwen4-decode-edges.md), copies 9 and 11); only the fixture's reference path runs them
  on the CPU. They stay where they run today, so the ruling changes nothing for them.
- The fixture keeps its strict table, so it still prints NO-GO for decode. Read the decode row against this ruling.
- Synthetic inputs do not admit anything. A shadow run in the real model still has to show both conditions, and the
  net gain must still pass the 10 percent bar above. This ruling by itself changes no default.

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

A host-only model of this preflight (`kv_loan_test::mirror` and the `mirror_*` cases of
`test-kv-runtime-demotion.cpp`) covered each class, the refusal order, the way back, the refill and growth up to the
cap. It proved the decision rule, not a device queue, a graph or a lifetime. Section 8 replaces this shape, and K5
removed the model and its cases.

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

Note, 2026-12-24: the 85.9 MiB is headroom of the KV zone, not room left over in the planner's expert pack. A room that
the planner takes from the pack displaces triplets for all its bytes, with no 85.9 MiB credit (8.5). The "0 at up to
2,048 cells" row in section 2 counts on that headroom and does not hold for the planned room.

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
room costs little. K5 waits for a revised design that moves the whole decode KV of a layer. That design is
section 8, and it replaces this one.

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

## 8. K4b: the whole decode KV of the host layers in a device room, one authority at a time (`5n7k`)

Question: can one-token decode of the ten host-KV layers run with all of their KV on the B70, at the full default
context (1,048,576 cells), with a proven way back to host memory? This is a design review with host-only tests. It
changes no production code. The signed verdict is in 8.10: **GO with conditions**, for ten layers at once, opt-in.

Why again after section 7: with all KV on the device a decode step takes 22.57 ms against 35.51 ms at nearly equal
experts (measured, [data](../backend/data/qwen4-decode-kv-on-device.md)). The mirror of section 7 keeps the host row
writes and the indexer on the host, so it reaches 3 of the 12 copies a layer.

Terms, beside those of section 7. The *room* is device memory for K, V and the indexer rows (raw key and pooled key)
of the ten layers. It is reserved when the context opens and never moves. The *authority* is the side whose bytes are
the truth: host or room, for all ten layers together. A *stay* is the time between a move in (host to room) and the
next move back. *Marks* are two sets of cells: those the room wrote and the host does not have, and the reverse.
Figures are marked measured, derived (arithmetic on measured figures) or inferred (reasoning no run has checked).
Files without a directory are in `src/`; `ggml-sycl.cpp` is in `ggml/src/ggml-sycl/`. Lines were read at `b803a634e0`.

### 8.1 The shape, and what broke in the others

**Chosen.** After a prompt, the first decode step moves the marked cells to the room, and decode reads and writes
only there. Any access to the bytes of the host tensors takes the authority back first and copies the marked cells.
The hook is on the bytes, not on a list of calls.

The lead's candidate has this shape. Six points of it did not hold:

| Candidate | What is wrong | Instead |
|---|---|---|
| hand back at a list of calls | a caller nobody listed reads stale bytes. That is the dangerous direction | one accessor for the bytes (8.2) |
| hand back before a sequence edit | `seq_rm` and `seq_cp` in one stream change metadata only (`llama-kv-cache.cpp:683`, `:740`) | no move. The K-shift that a `seq_add` causes touches bytes and goes through the accessor |
| hand back before teardown | the contents die with the context | drain, drop the recordings, release |
| copy "the cells written since" | they are not the cells above a frontier. A re-pooled block writes the row of its last member, and a step that completes no pool still writes the first cell that ends no pool, normally cell 0 (`llama-memory-hybrid-idx.cpp:1005-1018`) | a set of marks: the row list and the pooled row list of each step |
| mark after the step | a failed step may have rewritten live pooled rows | mark before the step runs |
| copy the filled cells at each move in | repeats the whole context every turn | copy the cells the host wrote since the last stay |

**The alternative: device form, and the host kept complete by an asynchronous write-back at most N cells behind.**

| | Chosen | Write-back |
|---|---|---|
| KV bytes copied in a decode step | 0 | 25,600 B, in 30 or more copies every N steps |
| Truth | one side | both sides, so each cell needs a version: a pooled row can be rewritten while its copy is in flight |
| Move back | the cells of the stay | at most N cells and the copies in flight |
| Device lost | the context is lost | the context is lost too: the recurrent state of the other 30 layers is in device buffers (`llama-memory-recurrent.cpp:105-110`), and a SYCL error in a tensor copy ends the process (`ggml-sycl.cpp:110906-110910`) |

Its only gain is a shorter move back: 25.6 MB after 1,000 steps, about 1.1 ms once (derived, at the 23.8 GB/s of the
staging probe in [roofline](../backend/data/qwen4-b70-roofline.md)). It is not worth a second truth. It can be added
later, because it only clears marks early.

Section 7's mirror is the third shape. It stays on hold, and this section replaces it.

### 8.2 Authority

**The choke point** has two parts.

1. *Bytes.* `llama_kv_cache::layers` is private (`llama-kv-cache.h:377`, `:455`), and every reader and writer below
   gets its tensor from it. K5b replaces the direct uses of `.k`, `.v`, `.k_stream` and `.v_stream` by one accessor
   with two intents. `HOST_BYTES` takes the authority back, then returns the host tensor. `GRAPH` returns the tensor
   of the form the current step was given and moves nothing, because a worst-case graph is also built from it. `clear`
   reaches the buffers through `ctxs_bufs` (`llama-kv-cache.cpp:677`) and asks for `HOST_BYTES` as well.
2. *Form.* The step's form is chosen in `llama_memory_hybrid_idx_context::apply()`. It runs for every ubatch before
   the graph is reused or built (`llama-context.cpp:6116`, `:6130`), and it already knows the pools the step writes.
   The padded pool entry is picked later, when the inputs are set (`llama-memory-hybrid-idx.cpp:1005`). K5b moves that
   choice into `apply()`, so that the write list is complete before the check. If the move back fails, `apply()` fails
   and the decode returns an error. The authority and all marks are as before (8.3), and `llama_context::decode` then
   removes the cells of the batch, as after any failed step (`llama-context.cpp:6750`).

The attention cache and the indexer cache are two `llama_kv_cache` objects of one `llama_memory_hybrid_idx`. That object
owns the one authority, and both caches point to it.

| # (section 7) | Reader or writer | Needs | What moves the authority |
|---|---|---|---|
| W1 | `cpy_k`, `cpy_v` | side of the step's form | `apply()` |
| W2 | `clear(true)` | host | accessor |
| W3 | `state_read_data` | host; the bytes land later, in the reader's destructor, before the call returns | accessor, and it marks the cells it restores |
| W4 | `state_clear` | host | accessor, marks |
| W5 | stream copy in `update` | not reachable: the room asks for one stream | accessor all the same |
| W6 | K-shift in `update` | host, a CPU graph | accessor at the start of `update`, marks every cell of the room |
| R1 | `get_k`, `get_v`, masked attention | side of the step's form | `apply()` |
| R2 | the same, row lists | host form only: no SYCL kernel takes a list (`fattn.cpp:2728-2732`) | `apply()`; device form turns lists off (8.4) |
| R3 | `state_write_data` | host; the bytes are read in the writer's destructor | accessor. No decode runs in between |
| R4 | on-device sequence state | host; it keeps a view of the host tensor between calls | accessor. The host tensor never moves, so the view stays valid |
| R5 | device attention | room | `apply()` |
| I1, I3 | raw key row, pooled row (`models/qwen4exp.cpp:1053`, `:1075`) | side of the step's form | `apply()` |
| I2, I4 | gather of raw and pooled rows (`models/qwen4exp.cpp:1059`, `:1076`) | side of the step's form; padded pool reads name a cell of the batch | `apply()` |
| new | `get_k_storage`, `get_layer_tensors` (`llama-kv-cache.cpp:1556`, `:1562`) | hand the tensor out | `get_k_storage` is `GRAPH` for the pool views; `get_layer_tensors` serves tests |

Two readers stay outside the accessor. A cache that shares another cache's cells copies the tensor pointers when it is
built (`llama-kv-cache.cpp:313-323`), so a context with a shared cache gets no room. Qwen4 shares none today; K5b checks
it. A checkpoint with `PARTIAL_ONLY` skips the KV (`llama-kv-cache.cpp:2687`), so it causes no move.

### 8.3 The two moves

**When device form is allowed.** The batch is one ubatch of one token, or of a check batch: the 2 to 4 tokens that
check a draft (`src/llama-check-batch.h`, llama.cpp-1yvn). Its caller marks it for the room
(`llama_kv_room::set_check_batch`), since the end of a prompt can have as few tokens and stays in host form. The cache
has one stream, F16 K and V and flash attention. All ten layers have their slots. Every row, every pooled row, every
pool read and the padded extent are below the room size. The stay rule of 8.6 allows it. Otherwise the step runs in
host form, which is today's graph.

**Move in** (host to room):

1. Take no claim. The slots of all ten layers were taken when the room's buffers were allocated, and stay taken
   until those buffers are freed. A context without all ten slots has no room.
2. Queue the copies of the host marks below the room size on the context's compute queue, one for each run of cells,
   tenant and layer. The host rows are complete: the CPU backend has finished its splits when the last host step
   returns. No host writer can change them, because every one goes through the accessor.
3. Clear those marks and set the authority to the room.
4. Build and queue the decode step on the same in-order queue. The queue orders it after the copies, so the copies
   need no wait.

**Move back** (room to host):

1. Queue the copies of the room marks to the host tensors on the same queue, after the steps.
2. Wait once for the queue, because the caller is about to read or change the host bytes.
3. Clear the marks and set the authority to the host. The slots stay taken.

**Where the submit thread waits.** A decode step of a running stay copies nothing and waits for nothing. These wait:

- The first step of a stay. `llama_context::reserve_kv_room` synchronizes the scheduler and reserves the device graph at
  the full room size, and the reserve synchronizes again. A reserve may replace the compute buffer, so the scheduler
  must be quiet. This happens at the start of a stay, not in steady decode. The stay rule (8.6) limits how often a short
  stay repeats it. It also runs again after another graph reserve on the context, and at each step after a reserve that
  failed. Its time has not been measured.
- A move back, once, for the copies and the steps queued before them.
- The release of the room, and the test hook `GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY`.

| Failure | Result |
|---|---|
| before a copy is queued (the copy is refused) | nothing changed; host form, or the caller gets an error on the way back |
| during the move in | the host still has the authority, and its marks stay. The room holds a partial copy nobody reads |
| during the move back | the room still has the authority and all its marks. Some host cells already hold the new bytes, which nobody reads. The caller gets an error, and the move can be repeated |
| after the copy, before the publication | the same as during: authority and marks change together, last, in host memory |
| a decode step fails | its cells were marked before it ran, so they come back |
| the device is lost | all cells of the stay are lost, 25,600 B each, and the context with them (8.1) |

A copy returns false when it is refused, when it throws, or when the queue has recorded a failure for this room. The
wait after it reports a recorded failure the same way. A `ggml_sycl_fallback_error` is thrown on. No test injects a
failure into the device copies. The prompt's cells keep a host copy, but it cannot be used without the recurrent state.

### 8.4 The graph

**Copies.** With all four tenants in the room, all 12 copies a layer of [decode
edges](../backend/data/qwen4-decode-edges.md) disappear: rows 1 and 6 to 8 write to the room, rows 2 to 5 and 9 read
from it, and rows 10 to 12 only served the CPU attention. The 12 copies once per step stay. The row lists of the KV
writes now have to reach the device too, once per step and not per layer (inferred). The expert jobs on the CPU stay,
about 45 a step. They are not scheduler copies.

**Names.** The room has its own tensors with the row strides of the host tensors and `room` cells. `get_k`, `get_v`,
`cpy_k`, `cpy_v` and `get_k_storage` return them in device form. The pool views take their cell count from the tensor
(`llama-memory-hybrid-idx.cpp:684-689`), and `qwen4exp.cpp` needs no second path. Their names must contain `cache_k`
or `cache_v`, which the attention code looks for (`ggml-sycl.cpp:71425-71432`), and must differ from the host names.

**Executor.** `supports_op` sends a KV op to the CPU by the buffer type of its operand, not by the plan
(`ggml-sycl.cpp:138718-138722`, `:138769`, `:138790`). A room tensor in a normal device buffer therefore runs on the GPU
with no new plan published. But the KV buffer type cannot make the room: it follows the plan's owner of each layer, and
that is the host (`ggml-sycl.cpp:56493`). K5 needs its own allocation.

**Attention form.** The default host form uses row lists. Device form must set `n_group` to 0 in `sel_group`
(`models/qwen4exp.cpp:891`) and use the mask, as the measured arms did.

**Reuse.** With row lists disabled the two forms can give equal sizes, so a size check does not tell them apart. Both
`qwen4exp` graph builders add `llm_graph_input_kv_form` (`models/qwen4exp.cpp`), whose `can_reuse` compares the form.
It is an input of its own because a graph with dense attention on every layer has no pool input
(`test-memory-hybrid-idx-reserve` decodes such a model).

**Replay.** Decode splits replay from keyed slots. The key holds every tensor name and the identity and offset of its
buffer (`ggml-sycl.cpp:124588`), so a slot of one form cannot match the other. The room never moves, so a slot stays
valid when the context comes back to it. Checked and not a problem: the default context turns whole-graph recording
off for good at the first split-copy name, but keyed slots are exempt (`ggml-sycl.cpp:124513-124521`). Both measured
arms recorded no expert op and so used keyed slots, about 40 and 1 a step (inferred from the code and their counters).
The slot cache has a permanent off switch of its own, 512 warm-ups with no replay between them
(`graph-segment-cache.hpp:117-147`). The stay rule keeps form changes far below that. Before the room is released, the
recordings are dropped: `llama_kv_room::drop_recordings` waits for the queue and then calls
`ggml_backend_sycl_graph_invalidate`, through the hook that `llama_context_wire_kv_room` sets. With nothing recorded the
call does nothing.

**Re-plans.** The scheduler plans again when a node changes its backend (`ggml/src/ggml-backend.cpp:3049-3066`): once
at a move in and once at the first host step after a move back. A state save in the middle of decode causes none,
because no host graph is built. Every 256 cells the read extent grows and the graph is rebuilt, as today. K6 reserves
the device graph at the full room size at the move in, so that growth needs no larger plan. The extra time of the
three slow steps at such a growth was 206 ms with KV on the device and 132 ms in the default arm (measured, one growth
each). That is 0.3 ms a step more, spread over 256 steps (derived).

**Comparing bits.** A re-plan changes logits through replay history (`wz1v`), and the two forms use different attention
kernels. So "device form equals the default run" is never the test. Three checks replace it, each with
`GGML_SYCL_DISABLE_GRAPH=1` in both arms:

1. *The moves.* Force a move in and a move back at chosen steps and run decode in host form. The logits must equal the
   plain host run in every bit.
2. *The room.* Device form with a forced move back and in every k steps against device form without. Equal in every bit.
3. *The kernels.* A shadow in one step: the same query, K, V and mask through both attentions, under the ruling of
   section 6. The K and V writes, the pooled rows, the picks and the mask of that step must be equal in every bit for
   the same inputs. Across steps the forms may drift, because attention feeds the later layers.

### 8.5 Capacity

A cell of ten layers takes 25,600 B. A triplet is 3,342,336 B and costs 0.0006 ms a decode step (measured, one pair,
and small against the noise).

The planner takes the room from the bytes it packs the experts into (`unified-cache.cpp:40458`), and it packs whole
triplets until less than one is left (`unified-cache.cpp:41450-41486`; lines at 8bd10bd9de). So a room of B bytes
displaces `floor(B / 3,342,336)` triplets or one more, depending on the bytes the pack had left. The 90,072,678 B that
the planner reports free for KV is headroom of the KV zone, outside that pack, and does not lower the count.

| Room, cells | MiB | Triplets displaced | Decode price, ms a step | Attention over the full room, ms a step more than at 2,048 cells |
|---:|---:|---:|---:|---:|
| 3,328 | 81.2 | 25 or 26 | 0.015 | 0.2 |
| **8,192** | **200** | **62 or 63** | **0.04** | **0.8** |
| 16,384 | 400 | 125 or 126 | 0.08 | 2.0 |
| 32,768 | 800 | 250 or 251 | 0.15 | 4.2 |
| 65,536 | 1,600 | 501 or 502 | 0.30 | 8.7 |

The 8,192 row's count is measured: 62 at e7a521a602 and 63 at 6eed1f029a. The other counts are computed
by the rule above. The two right columns are derived. The last column is a line through two measured points (84.6 us at
1,792 cells and 88.1 us at 2,048, a layer), so the lower rows are far extrapolations. It matters because the masked
kernel reads every cell of the extent, while a CPU row list reads at most the 2,048 selected cells and a tail. Above
some fill, device form loses to the default host form. The line puts that near 90,000 cells. The expert price never sets
a limit in decode; this does.

**Rule.** `room = 256 * floor(min(n_ctx, wanted) / 256)`, with `wanted` = **8,192 cells** in the first version. The
planner takes the room before it places experts, as `hold_kv_context_room` does for contexts whose KV fits
(`ggml/src/ggml-sycl/unified-cache.cpp:40408`). If the KV is on the device already, there is no room. If the bytes
cannot be reserved, the context opens as today. 8,192 cells hold the 4,493-token gate prompt and a long answer for 62 or
63 triplets, 0.8 to 1.0 percent of those resident (measured: 62 of 7,465 at e7a521a602, 63 of 6,604 at 6eed1f029a). A
larger room waits for the prompt price, which is **not known** (condition 2).

Only `qwen4exp` asks for a room, and a plan with more than one KV stream gets none. The plan also gets none when the
load says that the context will split its streams, run without flash attention or use a K or V type other than F16
(`llama_model_params::kv_hint`, where a clear bit means "not known", and `flash_attn_type_hint`). The slots not yet held are placed in the KV zone model
before the layers, in the runtime-context transaction's count of the layers that fit. From the plan to the context that
allocates the slots, the room is not free KV room. `ggml_sycl_kv_capacity_live()` takes its bytes off the live KV
headroom, and the runtime-context transaction counts them as pending KV. Once the device holds the slots, the live
headroom already excludes them.

**Graph memory.** The device compute buffer is already reserved for the host form at the full context: 2,754.6 MiB
(measured). The whole short arm, prompts of 512 tokens included, needed 528.2 MiB at 2,048 cells (measured). The move
in reserves the largest step of a stay, a check batch of 4 rows with 4 outputs, over 8,192 cells. With the one-row
reserve of the first version the buffer did not grow (946.80 MiB before and after, measured). 4 rows should fit too
(inferred), and the allocator replaces a buffer only when it has to grow (`ggml/src/ggml-alloc.c:1016-1024`). So the
plan charges nothing extra, and K6 stops if the buffer grows.

**Attention scratch outside that buffer.** One-token decode (`fattn_esimd_f16`, `launch_fattn_vec_f16`) allocates
none. The one device allocation is the operand staging slot, made for a mask, sinks or relative-position operand that
is not USM (`ggml_sycl_fattn_operand_stage_reserve`, `ggml-sycl/fattn.cpp`): 16 KiB for the mask at 8,192 cells
(32 KiB in f32) and 32,768 B for the relative positions, in the RUNTIME zone, whose floor is 512 MiB. The host form
makes the same slot today. The opt-ins (`GGML_SYCL_PAGED_V2`, the packed-K sidecar, the XMX-v2 split) are not
charged.

### 8.6 Several turns

| Event | Cells | Bytes | Copies | Time at 23.8 GB/s |
|---|---|---:|---:|---:|
| First move in, or the first after a clear that drops the data or a K-shift | the whole room, 8,192 | 209.7 MB | 30 | 8.8 ms |
| 128 decode steps | none | 0 | 0 | 0 |
| Move back for the next prompt | 128, and cell 0 | 3.3 MB | 60 | 0.1 ms |
| Move in after a second prompt of 500 tokens, with no clear or shift since the move back | 500 | 12.8 MB | 30 | 0.5 ms |
| State save during decode | the cells of the stay | 25,600 B each | 60 | as above |

Derived. A copy is one run of cells in one tenant (K, V or indexer row) of one layer. The fixed cost of a copy is not
in the time; at the 16 us of a scheduler edge, 60 copies are 1 ms. The host memory is not pinned for the device, so
the real rate may be lower. A new context, `clear` with the data flag and a K-shift mark every cell of the room on the
host side. The next move in then copies the whole room, whatever the length of the prompt.

**The stay rule.** The first decode step after a prompt is slow in every arm (260 and 124 ms in the default arm, 192
and 96 in the device arm, measured), so a move in at that step adds no slow step. Leaving and coming back in the
middle of steady decode does: about 132 + 206 ms if a form change costs what a growth costs (inferred), which is 26
steps of gain. So: a stay shorter than 32 steps makes the next move in wait for 32 decode steps in a row. Otherwise the
first decode step moves in. A one-token batch and a check batch are both decode steps, so drafting keeps a stay, however
many drafts are rejected. A rejection removes cells, which moves nothing and copies nothing: the marks stay, and a
removed cell is copied like any other but read by no step. A draft of more than 3 tokens makes a longer batch, which
is not marked: it ends the stay.

This differs from rule 3 of the plan ("no automatic re-promotion in the initial version"). Without a move back in, the
gain ends at the first turn. The stay rule is the protection against ping-pong that rule 3 wanted. The plan text needs
that change.

### 8.7 Scope of the first version

**All ten layers and all tenants, or nothing.** The measured gain belongs to a step with one split. One layer in the
room removes one CPU island of ten and leaves the graph cut around the other nine, so it could show at most a tenth of
the gain, about 1.3 ms (inferred). That is inside the 1.7 ms by which the default arm moves between loads. One layer
is still useful as a correctness test, but not as a stop rule. The marks, the choke point and the moves do not depend
on the number of layers.

Not in the first version: a room that grows, a write-back, several streams, shared caches, more than one token in device
form, FP8 or transposed V. Check batches came later (8.3). The rest stays in host form.

### 8.8 Hazards and tests

The model is `kv_loan_test::room` in `ggml/src/ggml-sycl/tests/kv-loan-preflight.hpp`. The cases are `room_*` in
`test-kv-runtime-demotion.cpp`. Host memory only. Device steps wait in a queue until something drains it, so a copy
that starts too early reads old bytes. Every case compares the host bytes and what each step read with a second run
that never leaves host form.

| Rule | Hazard | Case |
|---|---|---|
| A | a host reader or writer that nobody taught about the room | `room_a_host_access` |
| B | a pooled row below the frontier is not brought back | `room_b_pool_row` |
| C | a failed step changed live rows and nobody marked them | `room_c_failed_step` |
| D | a row, pooled row, pool read or padded read past the room | `room_d_past_room` |
| E | a prompt batch runs in device form | `room_e_batch_shape` |
| F | the room keeps old rows after a removal and a new prompt, or a restore | `room_f_host_mark` |
| G | a copy fails and the authority or the marks have already changed | `room_g_partial_move`, each of the 18 copies in turn |
| H | a graph of the other form is reused | `room_h_graph_form` |
| I | the move back starts before the last step has run | `room_i_queued_work` |
| J | the room is released under a queued step or a recording | `room_j_release` |
| K | one layer has no slot and the others move | `room_k_all_layers` |
| L | the authority moves at every change of batch shape | `room_l_short_stay` |

`room_turns` checks the bytes and copies of the moves, and that decode copies nothing. The model starts with no marks,
so its first move in copies the prompt only. The real room starts with every cell marked. `room_random` runs 400 random
mixes of prompts, decode steps, removals, edits, state reads and failures against the host-only run. Each case failed
before any rule was written, and each of A to L fails again when only its own rule is off (`KRT_ROOM_OFF=<1 to 12>`).
The model proves the decision rules. It does not prove a device queue, a real graph or a lifetime.

### 8.9 What each later package implements

The expected gain is **4.9 to 12.9 ms a step** of 35.5 (14 to 36 percent). The upper end is measured, as the
difference of two arms. The device arm had a 2,048-cell context, so its prompt attention and compute buffer differed
too. The lower end is derived: 3.0 ms of attention with a warm cache (section 7) and 120 copies at 16 us. It counts
nothing for the single split. Both are for fills near 2,048 cells and against the masked host arm. Against the
row-list host arm the gain is not known.

| Package | Implements | Files | Test that fails first | Stops when |
|---|---|---|---|---|
| **K5** `0f3w` | The room: one slot a layer for K, V and indexer rows, taken by the planner before the experts, reserved through `unified_allocate_owner` and held as `mem_handle`. Named attention scratch | `unified-cache.cpp:40408`, `ggml-sycl.cpp:12284`, `kv-region-registry.hpp` | `test-kv-region-registry`: the n-th slot is refused, and no slot, claim or byte stays taken. `test-kv-runtime-demotion`: 8,192 cells cost 36 triplets in the test's modelled input (measured on the device: 62 or 63, 8.5) | host admission or the default plan changes by one byte with the room off |
| **K5b** `rs5a` | The accessor, the marks, the form in `apply()`, room tensors in the graph, `n_group` 0, the form in `can_reuse`, and both moves as plain tensor copies with the marks that choose the cells. Off by default. No slot claim and no queue order yet, so the switch stays off until K6 | `llama-kv-cache.{h,cpp}`, `llama-memory-hybrid-idx.{h,cpp}`, `models/qwen4exp.cpp` | `test-kv-cache` with a CPU buffer as the room: write in device form, then save the state. `test-qwen4-kpool` edge census: device form has no copy per layer and one split | an access to the bytes cannot go through the accessor, or a layer keeps a copy |
| **K6** `ov7m` | Slot claims and queue order for both moves over ten layers, the stay rule, the device graph reserved at the room size, the recordings dropped before release. Then the shadow and the measurement | `llama-memory-hybrid-idx.cpp`, `llama-context.cpp`, `ggml-sycl.cpp` | `test-sycl-replan-hooks`: a delayed step and a fault at the n-th copy, on a device | a condition of 8.10 fails |
| **K7** `mcgv` | Every row of the table in 8.2 driven on real caches: save, restore, clear, K-shift, removal, two contexts, both teardown orders, crossing the room size | `test-kv-cache`, `test-sycl-kv-view-resolution`, `test-kv-runtime-demotion` | each writer and reader during a stay, with the bytes compared | one of them sees or leaves bytes that differ from the host-only run |

The title of K6 ("a single layer") and rule 3 of the plan have to change with this verdict.

### 8.10 Verdict

**GO with conditions**, for K5 and K5b now and for K6 when their tests pass. Signed: `llama.cpp-5n7k` design review,
2026-12-23.

For: one accessor covers every reader and writer found, all 12 copies a layer go, a step of a running stay copies
nothing and waits for nothing, a failed move loses nothing, and 200 MiB cost 63 of 6,604 triplets at 6eed1f029a and 62
of 7,465 at e7a521a602 (measured; the review had derived 36). No fixed rule is bent: the host reservation at open stays
whole, prompt attention stays on the CPU, nothing is evicted, and the default does not change. Against: the full gain
rests on one pair of runs, the comparison with the row-list default is missing, and the prompt price is missing.

The verdict replaces the mirror of section 7. K5 removed its model and its `mirror_*` cases.

| # | Condition, measured by the lead | It fails when |
|---|---|---|
| 1 | Before K5: the default host arm with row lists against the masked arm, one load each | the row-list step is within 10 percent of 22.57 ms |
| 2 | With K5: prompt t/s with and without the room's 62 or 63 triplets, paired | the prompt loses more than the noise of the pair |
| 3 | Bit checks 1 and 2 of 8.4 | one bit differs |
| 4 | Shadow run, check 3 of 8.4 | the ruling of section 6 is not met, or one generated token differs |
| 5 | Scheduler splits, copies and replays of a decode step in the room | more than one split, one KV copy, or clearly more than one replay a step |
| 6 | Device compute buffer and unified-cache allocations after the open | the buffer grows, or a move allocates device memory |
| 7 | Paired interleaved runs against the fastest default host arm, moves included | the step is not more than 10 percent shorter |
| 8 | A fill near 8,192 cells, the same comparison | device form is slower; then the room is made smaller |
| 9 | The 4,493-token gate prompt, a second turn, and destroy with a queued step | text or bytes differ, or the kernel log is not clean |

Condition 2 compares the room on with the room off, so the prompt pays for the measured 62 or 63 triplets, about 1.7
times the 36 the review derived. `GGML_SYCL_KV_DECODE_ROOM_HOST=1` keeps those triplets displaced, so it does not
isolate this cost.

**On by default for Qwen4 (`llama.cpp-s3fq`), ruling of 2026-12-25.** The room is judged on quality, not on identical
tokens. This replaces "one generated token differs" in condition 4 and "text differs" in condition 9: by the letter both
fail, because 4 or 5 of 128 top choices differ from the default. Measured on the B70:

- Quality, `2a9fe92ff0`, 5,800 tokens of real text, one load an arm: the loss rose by 0.0022 nats a token, 90 %
  interval -0.0033 to +0.0077, limit 0.01. 3.6 % of the top choices differ. Both arms predict the text's own token in
  76.53 % of the positions.
- Speed, `9fa93ad48f`, 4,435-token prompt, two loads an arm in the order room, default, default, room: decode 41.6
  against 27.5 t/s. The prompt was not slower (334.8 and 326.6 against 306.3 and 322.3 t/s).

`GGML_SYCL_KV_DECODE_ROOM=0` gives the host form back.

Condition 5 counts replays as the MoE decode census does (`GGML_SYCL_MOE_IDS_COPY_TRACE=1`): one for each graph served
by replay, about 1 a step in the room (8.4). The `llama_kv_room` lines count something else and say so: the command
graphs submitted, one for each replayed segment of a split, so they read higher.
