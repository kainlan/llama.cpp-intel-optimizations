# SYCL cross-model state audit (llama.cpp-k7b0; parser census llama.cpp-1kx3)

## Status: closed by the W1 convergence pass

Every category-(c) suspect this document opened now has a disposition, and none
is UNHANDLED. **The authority for that result is
[`sycl-w1-convergence.md`](sycl-w1-convergence.md)** — read the disposition per
suspect, the cross-lane seam analysis, and the findings there rather than from a
tally repeated here, because a second copy of those counts is exactly what goes
stale. Two of its findings are deliberately carried by this census instead of
being re-litigated:

- **F1** (the layer-stream working set has no module-shutdown drop) was a code
  gap, not a census gap. It was tracked as `llama.cpp-rb2s` and is **closed**:
  the drop landed in `3b2bcfc43`. Reachability of the underlying defect remains
  unproven — the fix is gated by a source-contract clause, not by a behavioural
  test — so the gap is closed structurally rather than observationally.
- **F3** (the KV-tier load-boundary gap) is recorded below as a gap rather than
  as a census row, because it is not one. `sycl-kv-slice-sizing` case 11
  (`ggml/src/ggml-sycl/tests/test-kv-slice-sizing.cpp:403`) asserts
  non-inheritance across a sequential
  reconfiguration and a one-word `assign`→`resize` revert fires it — but it
  calls `configure_from_plan()` directly, with no `model_load_begin`/`end`
  bracket and no lifecycle registry. It therefore proves the **primitive**
  resets correctly and proves nothing about whether the production load path
  invokes that reconfiguration at all. Every other repaired subsystem has
  load-transaction-level coverage; this one has only primitive-level coverage.
  No static-storage row can express that, which is why it is written here.

When re-deriving any of this by tree-wide search, exclude the convergence doc
and this file from the results — both quote the symbol names they discuss, and
§1.1 of the convergence doc warns about precisely that self-match.

## Reproducible parser-grade static-storage census (llama.cpp-1kx3)

The generated inventory is
[`sycl-static-storage-inventory.csv`](sycl-static-storage-inventory.csv). Regenerate it from the
repository root with:

```sh
python3 -m pip install tree-sitter==0.25.2 tree-sitter-language-pack==1.8.1
python3 scripts/audit-sycl-static-storage.py --self-test
python3 scripts/audit-sycl-static-storage.py
python3 scripts/audit-sycl-static-storage.py --check
python3 scripts/audit-sycl-static-storage.py --check-classification
```

⚠️ Do not pipe either check into `tail`/`head`/etc: `$?` after a pipe reports
the last pipeline command's exit status, not the script's, so
`--check | tail` silently reads rc=0 even on a real rc=1 (stale or drifted) or
rc=2 (fail-closed rejection). Capture it directly (`--check; echo rc=$?`) or
read `${PIPESTATUS[0]}` (bash) if a pipe is unavoidable.

`--self-test` validates the parser logic against synthetic fixtures only. It
never reads the repository census inputs or the checked-in inventory, so it is
independent of source-tree and line-number drift (including running at a newer
integration HEAD). Generation is the refresh operation. Both checks parse the
current inputs and write nothing; they protect different things:

- `--check-classification` is the **staleness gate**, and the one the
  registered ctest `test-sycl-static-storage-audit` runs against the committed
  CSV (llama.cpp-6upb). It protects **which static-storage objects exist and
  how each is classified**: the multiset of rows projected to `file`, `scope`,
  `symbol`, `type`, `mutability`, `synchronization`, `owner_identity` and the
  category of `reset_teardown_disposition`. It is a multiset because one scope
  can hold several same-named, same-typed statics. An added, removed or
  reclassified object fails it (rc 1), and the message lists each added and
  removed projected row with its count; a reclassification shows as one of
  each.
- `--check` is the **regen verifier**: it requires the rendered census to match
  the checked-in CSV byte-for-byte, so it confirms that a regeneration was
  committed intact.

Line positions are **not** protected. The `line` column, the `L<n>:` cites and
excerpts in `writer_evidence`/`reader_evidence`, and the reset-candidate
excerpts after the disposition category are unscoped lexical evidence that
moves with any unrelated edit to an input. When the committed CSV differs from
a fresh render only there, `--check-classification` passes and prints a
`NOTE: ... line/evidence columns differ` line; regenerate whenever convenient.
Until llama.cpp-6upb the ctest ran the byte-exact `--check`, so almost every
SYCL edit failed ctest until an 8-28 minute regen. (Before llama.cpp-ldvb the
ctest only checked a freshly generated temp copy, so the committed CSV drifted
2,785 lines unnoticed.)

One residue of lexical evidence stays inside the classification: whether a row
has **any** reset candidate selects the disposition category, so adding or
removing a same-named `clear()`/`reset()`/`store(false)` elsewhere in the same
input can reclassify a row without touching its declaration. Review such a row and
regenerate; it is the unscoped scan being honest about what it saw.

A change that adds, removes or reclassifies a static in any of the seven inputs
must regenerate the CSV in the same change. The gate parses the **working
tree**, not a commit, so in a shared checkout an uncommitted edit that adds or
reclassifies a static (anyone's) turns it red until that edit is committed
together with a regenerated CSV. Do not treat a green self-test as evidence
that the inventory is current. Do not narrow the projected columns to make a
reclassification pass: they are what the census exists to protect.

The generator pins and checks the C++ grammar ABI 15 through
`tree_sitter_language_pack` 1.8.1 and `tree-sitter` 0.25.2; it fails on a
different installed version. It walks C++ `declaration` and
`field_declaration` nodes rather than matching declaration text. A narrow,
anchored spelling proof also recovers compiler-valid direct class member-pointer
declarations that grammar ABI 15 misparses as fields/functions with `ERROR`
children; any non-matching or ambiguous form still fails closed. Each declarator
in a multi-object declaration becomes its own row. Actual
function declarations are excluded by declarator binding shape, while
pointer/reference-to-function and pointer-to-member function/data objects
(including arrays) remain census objects. This is deliberately **not a general
C++ frontend**: alias handling is a bounded proof for the seven inputs listed
below. It records declaration positions and lexical namespace/class/function/
block identities, chooses the first nearest candidate and then its newest
visible declaration, and treats relevant ordinary-name hiding conservatively.
Relative qualified names search enclosing namespace prefixes before global
scope, while leading `::` remains absolute. Function and object alias chains
are accepted only when that bounded lookup proves them. Inline namespaces,
namespace aliases, alias templates, unsupported local/class alias interactions,
and unresolved hiding cause affected static declarations to fail closed rather
than emit a guessed row. A hazard dominates even when bounded lookup also finds
a visible ordinary alias, covering ambiguous inline-namespace injection. Object aliases carry compositional top-level binding cv
through chains and arrays, so arrays of aliased `const` pointer elements are
reported immutable.
The scope walk includes file and named-namespace objects, anonymous-namespace
objects without the `static` spelling, function-local `static`/`thread_local`
objects, and class/header static declarations.
Every row includes an initializer-free AST-derived type and top-level binding
mutability (so `const T *` and containers with const template arguments remain
mutable, while `T * const` is immutable), scope, synchronization, owner
identity, and evidence candidates. Writer, reader, and reset searches are
explicitly labeled **unscoped lexical candidates**: they do not resolve C++
bindings and therefore never establish lifecycle reset/teardown. An empty
candidate search is likewise not proof of no access.

At audited source commit `ae57e884f2a6be0f079ef386043cc2759de4fff2`, the
census emits **1,568 object rows**: 581 explicitly-static non-local objects,
106 non-local objects with implicit static storage duration, 874 function-local
static/thread-local objects, and 7 class static declarations. Per-file rows are 1,219
(`ggml-sycl.cpp`), 280 (`unified-cache.cpp`), 16 (`unified-cache.hpp`), 51
(`fattn.cpp`), and 2 (`layer-streaming.cpp`). The script prints SHA-256 for
every input so this result can be tied to exact source bytes.
`fattn-dpas.cpp` (the DPAS flash-attention kernels, llama.cpp-2szs) became the
sixth input after that commit. It adds 3 rows, its three namespace-scope
`constexpr` constants, and its 6 recovery nodes are all
`function-body-storage-proven`.
`kv-room-cost.hpp` (the KV context room's cost, llama.cpp-7fmt) became the
seventh input when the `PLACEMENT_*_DEFAULT` constants moved there from
`unified-cache.hpp`, so that the move kept them in the census. It adds 4 rows,
its four namespace-scope `constexpr` constants, and parses without recovery.

Regenerate from a **clean** tree. The census is bound to committed bytes: a
generation run reads the working tree, so uncommitted edits to any of the seven
inputs produce per-file SHA-256 values that name blobs reachable from nobody's
git history. When the checkout is dirty, extract the inputs at the audited
commit into a scratch tree and pass `--repo` at it.

The supplied **371 lexical candidate leads** are reconciled as leads, not as a
census: their artifact, source SHA, and extraction method were not supplied,
so a row-for-row comparison would be invented. Structurally, they expand in
both directions: multi-object declarations produce multiple object rows,
while static functions/prototypes are not storage objects; the parser also
adds the objects a column-zero lexical pass does not cover (at the audited
commit above: 106 implicit non-local objects, 874 function-local
static/thread-local objects, and 7 class statics). No comparison is made to the
historical 329 figure because it likewise lacks a source SHA and method.

### Parse coverage and fail-closed behavior

Tree-sitter reports 50 raw recovery/missing nodes in `ggml-sycl.cpp`, 10 in
`fattn.cpp`, 6 in `fattn-dpas.cpp` (all in function bodies), 5 in
`unified-cache.hpp`, and 2 in `unified-cache.cpp` (one function signature, one
function body); `layer-streaming.cpp` and `kv-room-cost.hpp` parse without recovery. The
`ggml-sycl.cpp` sites are
from nested preprocessor alternatives, declaration-prefix macros
(`GGML_API`, `__dpct_inline__`), conditional `else` arms, and formatting-macro
tokens such as `PRId64`; the `fattn.cpp` ones are dispatch macro invocations and a label
next to a conditional compilation boundary; the five `unified-cache.hpp` sites are
defaulted const-reference parameters, which grammar ABI 15 misparses.
These are **explicit raw-parser recovery sites**, not silently discarded
regions. Each of the 73 nodes must receive a structural proof category. In the
current inputs, 24 are confined to parsed function signature/storage spans,
41 are in parsed or unambiguously recovered function bodies, 5 are the
defaulted const-reference parameter shape, which is proved by an anchored
spelling match and fails closed on every near miss, and 3 are
preprocessor-condition non-declarations. The totals were 67 and 35 until 6e92e2e5e made
`fattn-dpas.cpp` an input and added its 6 function-body nodes. Recovered function
regions end at the lexically balanced closing brace (with comments and literals
masked); an oversized `ERROR` node's tail must independently consist of parsed
top-level constructs or the census fails. Parsed `function_definition` and `lambda_expression` nodes receive the same
check for every compound body containing recovery, even when the AST supplies a
non-missing closing delimiter: the body is lexically balanced
and any parser-owned tail must independently validate. This prevents recovery
from expanding the parsed body over a following valid file-scope declaration by
borrowing a brace from that declaration's initializer.
The same balanced bound controls scope attribution for recovered `ERROR`
functions, preventing later file-scope declarations from inheriting the
recovered function's scope. Only the signature span exempts a function's own
`static` storage-class marker. Body recovery is accepted only when every
`static`/`thread_local` marker in it independently belongs to a parsed
declaration; an unparsed marker fails the census. The 3 preprocessor-condition
sites are confined to `#if` condition lines, which cannot contain a declaration.
Structural preprocessor recovery spanning a conditional body is not exempt. Any
other namespace/file recovery is rejected because it could conceal an
implicit-static object of a user-defined type or direct-initialization spelling.
There are no declaration-type or spelling exemptions. The generator exits 2
without writing output when a recovery node or storage marker lacks proof.

`--self-test` covers nearest method/lambda scope, const pointee versus const
pointer, mutable containers/atomics, repeated names in different bindings,
initializer-free direct initialization, fail-closed namespace recovery,
multi-object declarations, and namespaced `extern` declaration versus
definition. Positive function-object fixtures verify names, initializer-free
types, scopes, and binding mutability for file/class/function/lambda function
pointers, a function reference, a function-pointer array, and file/class/local
pointer-to-member function/data objects and arrays, including exact direct
class-scope spellings recovered from the pinned grammar's `ERROR` shape. Const
pointer elements are recognized through array declarators, and all positive
const-array declarations include compiler-required `={}` initialization.
One compiler-valid positive fixture source is both parsed and passed to `g++
-std=c++17 -pedantic-errors -fsyntax-only`. It covers declaration-position
visibility, nearest relative and absolute qualified identities/chains, direct
function exclusion, and compositional cv-bearing object/array aliases. Exact
negative fixtures require fail-closed results for alias templates, inline
namespaces, namespace aliases, unsupported local/class aliases, ordinary-name
hiding, unresolved aliases, and invalid arrays of aliased function type.
Negative recovery fixtures also require rejection
of malformed recovery in a function body (`void f(){ static Widget x{; }`),
across a structural
preprocessor conditional (`#if X` / `Widget implicit_global{;` / `#endif`), and
in an oversized recovered-function `ERROR` tail containing a malformed implicit
global. The parsed-function recovery fixture
`static void recovered() { #wat x }\nWidget implicit_global{};` and the exact
wrong-close fixture `static void recovered() { x; x template #if X }\nWidget
implicit_global{};` must both fail closed rather than silently dropping the valid
global after assigning it local scope. Lambda coverage includes the exact
file-scope fixture `static auto recovered = [] { x; x template #if X }\nWidget
implicit_global{};`, its templated-lambda variant, and a nested-function lambda
wrong-close fixture; each must fail closed rather than letting a recovery-expanded
lambda compound hide static-storage declarations. A synthetic, brace-balanced
recovered-function fixture makes the pinned grammar produce one oversized `ERROR`
whose parser-owned tail contains valid file and named-namespace declarations. The
self-test proves the recovered region is non-empty, its lexical body end precedes the
`ERROR` end, both declarations are inside that tail, and their symbol/scope identities
remain file and named-namespace scope both normally and with unrelated lines prepended.
No self-test assertion selects declarations from live `ggml-sycl.cpp` by historical
line number; current-input changes are covered by generation and the two checks instead.

### Static high-risk highlights (no behavior changes in this census)

- ~~`bias_detect_flag`~~ — **eliminated, no longer a census row.** This was the
  highest-risk entry: a function-local `std::once_flag` whose `call_once`
  captured MoE expert-bias device pointers and host copies from the first graph
  that reached it, making it process-first semantic model state. The flag and
  the `g_moe_expert_biases` / `g_moe_bias_host_copies` maps it populated all
  have zero occurrences in live source, so the hazard is structurally gone
  rather than mitigated.
- `ggml-sycl.cpp:2171-2172` `g_moe_hybrid_init_success[]` and
  `g_moe_hybrid_init_done` are process-first MoE initialization/activation
  guards. Unscoped lexical access candidates are inventoried, but lifecycle
  reset is deliberately not inferred. They require binding-aware review.
- `ggml-sycl.cpp:61567` `tl_first_act` is thread-local pinned activation
  staging. It is reused through `ensure()` as bounded capacity storage and the
  current activation is copied before use. This is capacity retention, not by
  itself semantic cross-model state. Nearby `tl_first_tasks` has lexical
  resize/clear candidates, which require binding confirmation. The inventory
  keeps this distinction visible instead of labeling all TLS reuse a leak.
- `fattn.cpp:146-147`'s anonymous-namespace mutex and
  `g_packed_k_sidecars` are included despite lacking `static`; its erase and
  lookup lines are recorded only as unscoped lexical candidates.
  `layer-streaming.cpp:523`'s device-keyed `g_layer_managers` is also included;
  its retained per-manager model inventory remains a lifecycle-review item,
  not a claimed leak or claimed absence of teardown.

This task adds no resets or behavior changes and performs no build, GPU, or
model execution. The sections below preserve the earlier targeted/manual audit;
the generated census does not retroactively make their textual searches
binding-resolved evidence.

## Lifecycle-contract delta (39p5, docs-only)

The authoritative target lifecycle is now §12 of
[`sycl-canonical-memory-architecture.md`](../design/sycl-canonical-memory-architecture.md).
It requires explicit `ModelId`, `(slot, SlotGeneration)`, `LoadTxnId`,
`ContextId`, `(ContextId, SessionId, SessionResetEpoch)`, `(ContextId,
GraphEpoch)`, and `InvocationId` identities; abort-default nested transactions;
owner-targeted reset/teardown; lock ordering; and aggregate event-held
memory/execution leases. These are **target requirements**, not
names of current C++ APIs. The earlier audit language about a single structural
outer load reset describes current mitigation only and must not be read as proof
of a transaction or multi-model lifecycle.

### Current source-anchor check

Anchors below were checked against the source in this worktree on 2026-08-04.
Line numbers are review aids and may drift; the symbols/behaviors are the gate.

| Source anchor | Current behavior observed | Contract gap / child |
|---|---|---|
| `ggml-sycl.cpp:8986-9006` | process-global allocated/live bitmasks; 32 bare slots; conservative unattributed fallback | no `ModelId` or generation; foundation owner: `viu2` |
| `ggml-sycl.cpp:9029-9032` | “current” API returns process-global last-completed slot | not caller/model identity: `viu2` |
| `ggml-sycl.cpp:9041-9083` | teardown releases a bare slot, then clears graph replay leases on every device | not owner/epoch targeted: `1q72`, `o6jx` |
| `ggml-sycl.cpp:9093-9199` | atomic nesting depth; outer entry resets scratch/reserves slot; outer `false` preloads and publishes LIVE | no transaction ID or failure channel; clamp can turn protocol failure into completion: `viu2` |
| `ggml-sycl.cpp:9244-9273` | pending KV layer masks are per-device FIFO queues | foundation keys: `1q72`; focused pending-mask migration: `y36c` |
| `ggml-sycl.cpp:9736-10096` | planner/inventory/tier values are process-global current-load scratch | model/load foundation: `viu2`; reporting consumer: `x3ou` |
| `ggml-sycl.cpp:85621-85670` | context graph clear drops handles; teardown helper iterates every backend device because graph leases lack model identity | epoch/token foundation: `1q72`; backing: `32dg8.15.12`; teardown: `o6jx` |
| `unified-cache.hpp:1436-1457` | cache ownership and reclaim mode use bare 32-bit slot masks | identity: `viu2`; teardown consumer: `o6jx` |
| `unified-cache.cpp:11305-11394` | global registry persists thread-owned keyed `unique_lock` values and can erase/unlock cross-thread | `32dg8.15.12` exclusively owns deletion, logical generation/refcount reservation, and event backing |
| `unified-cache.cpp:13788-14012` | `g_moe_buffers_mutex` spans `unified_alloc`, fills, and final handle reset | lock/backing foundation: `32dg8.15.12`; focused MoE consumers use its API |
| `ggml-sycl.cpp:14726-14742`, `76070-76100` | pipeline and block-exec copy-queue registry mutexes construct queues under lock | queue/lock foundation: `32dg8.15.12` |
| `ggml-sycl.cpp:17122-17131` | backend-context device registry returns a raw context after unlocking | context owner: `1q72`; lock/backing protocol: `32dg8.15.12` |
| `common.hpp:4614-4615`, `ggml-sycl.cpp:32784-32791` | `control_host_allocs_mutex` protects a vector whose clear destroys `mem_handle`s while locked | extract primitive: `1q72`; outside-lock teardown: `o6jx`; rank/retention: `32dg8.15.12` |

Recheck these anchors without relying on a size-limited index:

```sh
awk 'NR>=8986 && NR<=9199 { print NR ":" $0 }' ggml/src/ggml-sycl/ggml-sycl.cpp
awk 'NR>=9238 && NR<=9275 { print NR ":" $0 }' ggml/src/ggml-sycl/ggml-sycl.cpp
awk 'NR>=9736 && NR<=10096 { print NR ":" $0 }' ggml/src/ggml-sycl/ggml-sycl.cpp
awk 'NR>=85621 && NR<=85670 { print NR ":" $0 }' ggml/src/ggml-sycl/ggml-sycl.cpp
awk 'NR>=1436 && NR<=1457 { print NR ":" $0 }' ggml/src/ggml-sycl/unified-cache.hpp
awk 'NR>=11305 && NR<=11394 { print NR ":" $0 }' ggml/src/ggml-sycl/unified-cache.cpp
awk 'NR>=13788 && NR<=14012 { print NR ":" $0 }' ggml/src/ggml-sycl/unified-cache.cpp
awk 'NR>=14726 && NR<=14742 || NR>=17122 && NR<=17131 || NR>=32784 && NR<=32791 || NR>=76070 && NR<=76100 { print NR ":" $0 }' ggml/src/ggml-sycl/ggml-sycl.cpp
awk 'NR>=4614 && NR<=4615 { print NR ":" $0 }' ggml/src/ggml-sycl/common.hpp
```

### Audit disposition by required identity

| State class | Required identity | Reset/teardown verdict |
|---|---|---|
| plan, tensor inventory, load diagnostics, temporary registrations | `LoadTxnId` until commit, then `ModelId` | rollback transaction only; never “clear current model” globally |
| bounded weight owner slot | `ModelId` + `(slot, SlotGeneration)` | remove exact owner; preserve shared entry and all live/event leases |
| KV/RUNTIME/SCRATCH/oneDNN/staging | `ContextId`; KV rows also `SessionId` | exact context/session only; whole-device reset must refuse |
| session reset | `(ContextId, SessionId, SessionResetEpoch)` | nonwrapping exact ticket; stale reset N cannot finish/reset N+1 |
| recorded/replayed graph and pointer tables | `(ContextId, GraphEpoch)` | retiring completion releases only old-epoch resources and cannot mutate current state |
| async kernel/copy lifetime | exact mem/backing handles plus copied `(device, ModelId, ContextId, GraphEpoch, InvocationId)` token | one context/epoch; each device is OPEN→SEALED→COMPLETE or QUARANTINED with registered producer/submit counts; no root release while OPEN |
| tier verdict | `LoadTxnId`/`ModelId` immutable report | reporting only; no placement, routing, reset, or teardown branch |
| planned load terms (compute, state; `g_planned_load_terms`, merged into `g_planned_compute_term_bytes`/`g_planned_state_term_bytes`) | `(slot, SlotGeneration)`, minted at `begin_outer` before the reserves run; the write needs the open `LoadTxnId`'s load-effect lease | decided in `llama.cpp-ihk6` (owner ruling 2026-10-10, owner-keyed): each owner keeps its own contribution per device and the device reads the max over live owners; rollback and slot release drop only that owner; the load-entry and last-model-out whole-table clears are removed |
| planned compute term's micro-batch (`g_planned_compute_term_n_ubatch`, the n_ubatch the load measured the compute term at; written at each inventory intake from the tensor inventory, where a load's early plan and late intake carry the same inventory and the store rule keeps an equal value, so the repeat changes nothing; read by the hold-spill fit) | none: process-global per device, deliberately not owner-keyed | kept across models by design and never reset on release: the first load's value stands while later loads name the same one, a load that names another while a load still holds a compute term on the device turns the record off with one WARN, and a load taken in while no load holds a term (the merged term is 0 bytes) replaces the record with its own value, even one turned off, so loads made one after another at different micro-batches each get their own credit. A load's early plan is taken in before its own term is reserved, so only earlier loads count as live there. That is safe because the record only decides which rung may be credited the compute room, and the room's bytes come from the owner-keyed planned compute term above: with no live owner the term merges to 0 bytes and a stale micro-batch credits nothing, and a disagreement only removes the credit, never grants one |
| planned dense scratch inputs (Q8_1 src1 bytes per token, f16 dequant weight and src1 maxima, `n_ubatch`, rejected-figure flags; terms of `g_planned_load_terms`, published into `g_planned_mmq_src1_*`, `g_planned_dequant_f16_*`, `g_planned_dense_scratch_n_ubatch` and `g_planned_dense_scratch_invalid`) | `(slot, SlotGeneration)`, the planned load terms' key; the load-time plan writes under the open `LoadTxnId`'s load-effect lease, the runtime re-plan under the published model's live-update lease | decided in `llama.cpp-45qo` (follow-up to `llama.cpp-ihk6`, same owner ruling): each owner keeps its own inputs per device and the device plans each buffer from the max of each input over the live owners whose figure for it was accepted, so a rejected owner contributes nothing, refuses only its own re-plan and has its context refused by name (`llama.cpp-kpjw`); an owner plans at the largest `n_ubatch` its live contexts last published, or the load's with none live; a re-plan replaces only that owner's inputs; rollback and slot release drop only that owner; the device-global `zone_dense_scratch_merge_input` merge, which kept the larger input while another backend context was live and replaced it when none was, is removed |
| planned per-context scratch beside the dense inputs (the host scatter bytes, the Qwen4 recurrent-layer bytes and the number of contexts the load counted; terms `HOST_SCATTER_BYTES`, `QWEN4_GDN_BYTES` and `DENSE_SCRATCH_CONTEXTS` of `g_planned_load_terms`) | `(slot, SlotGeneration)`, the planned load terms' key; a plan made outside a load (the dry run) stores the two byte figures under no owner, in `g_planned_moe_host_scatter_bytes` and `g_planned_qwen4_gdn_bytes`, and puts them back | decided in `llama.cpp-8873`: a context draws its own model's scratch, so the device holds each owner's plan times that owner's contexts, summed over the owners (`unified_cache_get_planned_scratch_totals`); a count or a figure taken over the device would give one model's contexts another model's buffers; rollback and slot release drop only that owner |

IDs/generations, including `InvocationId` and `SessionResetEpoch`, are checked
and nonwrapping. Slot 33 fails with typed `SLOT_EXHAUSTED` before LOADING and
without registry/planner/reset side effects; it cannot fall back to unattributed
ownership. Context, session, graph, reset-ABA, retiring completion, and aggregate
join-failure/quarantine behavior, including a fast terminal before final producer
registration/seal, are canonical §12.2-§12.3. H14 explicitly
distinguishes never-issued `SessionId`/`GraphEpoch` (`NOT_FOUND`) from stale,
previously-issued identities (`STALE_IDENTITY`).

The concrete ranks are lifecycle/ID (L1) → per-device execution registry (L2) →
model/context/session/graph (L3) → all listed cache metadata locks (L4) → all
listed zone/staging/pool/work locks (L5). The canonical exhaustive table now
includes `g_moe_buffers_mutex`,
`g_pipeline_copy_queue_mutex`, block-exec `copy_queue_mutex`, and
`g_backend_context_by_device_mutex`, and
`ggml_backend_sycl_context::control_host_allocs_mutex`, including their
allocation/queue/final-owner under-lock hazards. The oneDNN global lock registry is not ordered around the
keyed mutex: it is deleted. The surviving keyed mutex protects only brief
same-thread logical reservation/refcount transitions; cross-thread completion
acquires/releases that mutex on the completion thread itself. Global/transitional locks use a sentinel and cannot co-hold
a keyed same-rank lock. Completion C and diagnostics D are isolated. Every wait,
callback, blocking allocation/device operation, queue construction/destruction,
and final handle/token/backing destruction is forbidden under L1-L5/C/D;
H8/M7 must cover every operation/rank and each named lock alias.

### Child and final-census gates

| Child | Audit must prove |
|---|---|
| `viu2` | model/load registry foundation: ModelId, slots/generations, LoadTxnId, checked nesting/rollback |
| `1q72` | context/session/GraphEpoch foundation, InvocationId/device tokens, aggregate state, control extract API |
| `32dg8.15.12` | exclusive async backing/event payload, oneDNN logical reservations, exhaustive lock protocol; consumes `1q72` and `.15.13` |
| `tudj` | closed duplicate of `.15.12`; no path ownership or DAG edge |
| `o6jx` | owner-targeted model/context/session reset and teardown integration; consumes `32dg8.15.12` |
| `nn6z` | focused MoE discovery/popularity consumer only |
| `nlww` | focused MoE bias/activation consumer of `viu2`/`1q72`/`32dg8.15.12` only |
| `vbeb` | focused layer-stream manager consumer only |
| `y36c` | focused pending KV-mask consumer only |
| `x3ou` | focused diagnostics/reporting consumer of `viu2`/`1q72`/`32dg8.15.12`/`o6jx` only |
| `h5m4` | closed TLS-worker-reset gate revalidated by `1q72`/`o6jx`; no implementation ownership |
| `t5nq` | closed merged packed-K-sidecar event-teardown gate; live failpoint/retry/teardown matrix completed by `udpi` and strengthened by `32dg8.15.12`; `otry` revalidates after foundations |
| `otry` | exact direct deps: `nlww`, `h5m4`, `nn6z`, `y36c`, `vbeb`, `x3ou`, `t5nq`, `o6jx`; foundation/organizational edges are transitive |
| `hcyp` | closed merged prerequisite: self-test line-drift repair only; no census ownership |
| `jwy4` | after `otry` and `hcyp`, owns final audit script/fixtures, CSV, source hashes/count prose refresh together |
| `k7b0` | final closure blocked by `jwy4`; closed `awcp` is its other direct dependency |

Canonical §12.8 is authoritative. Foundation edges are `viu2 → 1q72`,
`{1q72, 32dg8.15.13} → 32dg8.15.12 → o6jx`; `.15.12` is the exclusive async
backing/event-lease/oneDNN/lock foundation and `tudj` is a closed duplicate.
Focused consumers retain only their subsystem scopes. The lifecycle
transitive-closure projection includes all foundations/focused children before
`otry`; it is not the live direct-edge list. Exact direct convergence edge:
`{nlww, h5m4, nn6z, y36c, vbeb, x3ou, t5nq, o6jx} → otry`; foundation and
organizational edges are transitive. Closed `h5m4` and closed `t5nq` are focused
proof gates, not foundation implementers. `t5nq`/`udpi` completed the live packed-K
matrix; `otry` revalidates those guarantees after foundations. Historical `.15.10` is superseded by `1q72`/`o6jx`; `.15.12/.13`,
`0qlw` and `2wv5` map to foundations without dual editing or cycles. Exact live
tail edges are `{otry, hcyp (closed)} → jwy4` and `{jwy4, awcp (closed)} →
k7b0`; final `k7b0` closure is blocked by `jwy4`. The exact H1-H14/G1-G4/G5a/G5b/G6-G7 commands, distinct B plus
shared-copy hash-pinned fixtures, same/multi-device UUID assertions, independent
M6 payload mutants plus dedicated early-COMPLETE-before-seal mutant, and
L1-L5/C/D M7 hooks (global-registry absence and cross-thread completion are
separate positive controls) are canonical §12.9. Multiple LIVE
models and sequential A→B→A are separate gates; neither proves overlapping
execution, which must serialize/reject through per-device aggregate roots.

**Census status (historical, pre-`jwy4`):** the checked-in inventory was then
the `5793f2ca1089eaf27203ee171c0d73d60a3e4c83` snapshot, and
`python3 scripts/audit-sycl-static-storage.py --check` reported it stale. `jwy4`
has since regenerated it; the current audited commit and counts are in the
census section above, and `test-sycl-static-storage-audit` now fails ctest
whenever `--check-classification` does (see the census section for what that
protects). `jwy4` ran, at final source HEAD:

```sh
python3 scripts/audit-sycl-static-storage.py --self-test
python3 scripts/audit-sycl-static-storage.py
python3 scripts/audit-sycl-static-storage.py --check
```

Closed prerequisite `hcyp` owns only the merged line-drift repair that makes
the existing self-test green. After both `hcyp` and `otry`, `jwy4` exclusively
owns final edits to `scripts/audit-sycl-static-storage.py`, its embedded/external
self-test fixtures, `docs/backend/sycl-static-storage-inventory.csv`, and this
document's source SHA-256/commit/count prose. It refreshes all four at one final
implementation HEAD, classifies every new mutable lifecycle row by
owner/synchronization/teardown, and leaves no unowned
model/context/session/graph/invocation state. A CSV-only refresh, a count without
reconciliation, or a green check against pre-implementation source does not
close `jwy4`; final `k7b0` closure is blocked by `jwy4`, while its other direct
dependency `awcp` is already closed.

---

`test-llama-archs` loads ~131 architectures back-to-back in **one process**.
Any file-scope static in the SYCL backend that describes "the model
currently being loaded" and is never reset between loads leaks into the
next model. The motivating example (`kv_tier_manager::per_layer_kv_bytes_`
using `resize()` instead of `assign()`, fixed in `8e2b65553`) corrupted KV
sizing for ten architectures while seven of them still printed `OK` — an
out-of-bounds write is only fatal when something else owns the memory you
land on. This document is the audit of every other file-scope static in
`ggml-sycl.cpp` and `unified-cache.{cpp,hpp}` for the same shape of bug.

Scope owned by this pass: `ggml/src/ggml-sycl/ggml-sycl.cpp`,
`ggml/src/ggml-sycl/unified-cache.{cpp,hpp}`, plus the new regression test
`ggml/src/ggml-sycl/tests/test-cross-model-weight-usage.cpp`.
`ggml/src/ggml-sycl/kv-tier-manager.cpp` (the original defect) and
`ggml/src/ggml-sycl/layer-streaming.cpp` (assessed below, not owned) are out
of scope for edits here.

## Methodology, and why the counts don't match the ticket's 241/88 exactly

The ticket's counts (241 in `ggml-sycl.cpp`, 88 in `unified-cache.cpp`) come
from an unstated counting method. A script-based extraction of top-level
(column-0) `static` **variable** declarations — distinguishing them from
`static` **function** definitions/prototypes by looking for a top-level `;`
or aggregate-init `{` with no unmatched `(` before it — lands close but not
exact:

| file | script count | ticket count |
|---|---:|---:|
| `ggml-sycl.cpp` | 228 | 241 |
| `unified-cache.cpp` | 26 (see caveat) | 88 |

The `ggml-sycl.cpp` gap (228 vs 241, ~5%) is consistent with the script
under-counting `static constexpr` array/struct initializers that span
multiple lines in ways the brace/paren balancer doesn't fully track, plus a
few macro-generated declarations. The `unified-cache.cpp` gap is larger and
the script's own weakest point: types with `(` in them (e.g.
`std::function<void()>`) get misclassified as function protos by the same
heuristic that correctly excludes real function protos. Rather than spend
further effort perfecting a regex-based C++ parser, this audit re-targeted
effort at the part that actually matters: **finding every static whose
write pattern matches the defect's actual shape**, not producing an exact
head count.

**That targeted method:** every top-level `static` container (`unordered_map`,
`map`, `vector`, `unordered_set`, `set`) in both files was checked
programmatically for whether `<name>.clear(` or `<name>.erase(` appears
anywhere in the same file. A container with neither is a candidate by
construction: something is being added to it (every one of these is written
via `.emplace()`/`.insert()`/`operator[]` somewhere) and nothing is ever
taking members back out — exactly the `resize()`-without-touching-existing-
elements shape, generalized from vectors to maps and sets. This is a
strictly narrower net than "every static," but it is the net shaped like the
bug this audit exists to find, and it is what actually caught the three
confirmed bugs below (none of which were on the ticket's suspect list).

## Category (a): immutable / const — safe by construction

17 `static constexpr` declarations in `ggml-sycl.cpp`, 3 in
`unified-cache.cpp` (sizes, magic thresholds, table data). Not individually
enumerated here; compiler-enforced immutability makes cross-model leakage
structurally impossible.

## Category (b): process/device-scoped, correctly so

- **23 + 6 `static std::mutex`/`std::shared_mutex`** in the two files.
  Synchronization primitives are process-lifetime by definition; not a
  leak class.
- **Config globals set once at startup or via explicit API, read on every
  op**: `g_unified_cache_budget*`, `g_cache_mode`, `g_scheduler_device_count`,
  `g_total_gpu_count` (`unified-cache.cpp`) and their siblings. These
  describe the *host*, not a model; resetting them per model load would be
  the bug, not the fix.
- **Device-indexed arrays/singletons** (`g_expert_prefetchers[...]`,
  `g_pinned_buffer_pools[...]`, `unified_cache_device_caches()`, etc.): scoped to the
  device slot, and the unified cache's own `mem_handle`-leased weight
  entries (ref-counted per model slot via `reset_model_weight_entries()`)
  are deliberately **not** touched by anything in this audit — per
  CLAUDE.md, another live model's lease is correct, not leaked, and
  `test-thread-safety` depends on that staying true.
- **`g_sycl_named_weight_cache_uuids`** (verified individually, ticket
  suspect): keyed by a signature string built from `name + type + ne +
  nbytes` — a pure function of the tensor's own identity. A stale entry
  from a different model is either identical (the same shape gets the same
  synthetic uuid across model reloads) or keyed differently (no collision
  possible). Not model-scoped state at all; correctly never cleared.

  ⚠️ **That argument alone does NOT establish safety, and the missing
  clause is the load-bearing one** (llama.cpp-otry, 2026-08-09). The uuid
  becomes `id.aux_id` for a weight with no GGUF identity
  (`ggml-sycl.cpp:12272-12278`). If `aux_id` were the only discriminator,
  "identical" would be the *harmful* case, not the harmless one: two
  different models each holding a `blk.0.ffn_gate.weight` of the same type
  and shape would resolve to one cache entry and read each other's bytes.
  The actual protection is in `cache_id_equal()`
  (`unified-cache-key.hpp:57-63`): when `has_gguf == false`, `model_id`
  **and** `name_hash` both participate in equality, and `cache_id_hash`
  hashes both on the same branch. Cross-model sharing is therefore
  impossible regardless of `aux_id`, and the uuid only discriminates
  *within* one model. Verdict unchanged — but do not re-derive it from the
  pure-function property alone, because that property is not what makes it
  safe.
- **`g_sycl_weight_identities_by_name`** (verified individually, adjacent
  to the above): every real write is `g_sycl_weight_identities_by_name[name]
  = identity;` — unconditional overwrite, not emplace-if-absent. Staleness
  for a name the current model doesn't have is simply never read. Safe by
  the opposite mechanism from the uuid cache (always-fresh instead of
  pure-function), but safe.
- **`g_runtime_alloc_registry`, `g_runtime_cohort_tier`,
  `g_runtime_reset_reclaimed_allocs`, `g_offload_pool_slots`**
  (`unified-cache.cpp`): all "maintained, no bare `.clear()`" in the systematic
  sweep, but all have paired `emplace`/`erase` at every insertion site checked —
  these track individual allocation lifetimes. Spot-checked, not exhaustively
  traced through every call path.
- **Historical correction — `g_onednn_scratch_locks` is non-conforming.** The
  earlier category grouped it with correctly-scoped allocator bookkeeping
  because its map entries had paired erase. That assessed key lifetime, not lock
  lifetime: it persists a thread-owned keyed `unique_lock` in a global registry,
  acquires another same-rank mutex to store it, and may erase/unlock on another
  thread. Canonical §12.5 supersedes that assessment and requires the map/global
  mutex to be deleted in favor of logical reservation generation/refcount state.
  That deletion has since landed: both `g_onednn_scratch_locks` and
  `g_onednn_scratch_lock_mutex` have zero occurrences in live source and no
  longer appear in the census.

## Category (c): model-scoped and leaking — found and fixed

All three fixes are wired into a single structural entry point,
`ggml_sycl_reset_model_load_scratch_state()`, called from
`ggml_backend_sycl_set_model_loading(true)`'s `depth == 0` branch — the one
place every model load passes through exactly once, before any of the
incoming model's tensors are inventoried. It in turn calls two satellite
resets (`ggml_sycl_reset_layer_map_state()`,
`ggml_sycl_reset_moe_phase_demotion_state()`) defined next to the state they
own, each taking that state's existing mutex.

### 1. `g_sycl_weight_usages` (ticket suspect, confirmed) — real bug

`ggml_backend_sycl_register_weight_usage()` only **emplaces** a name's usage
on first sight, and forces `UNKNOWN` on a **mismatch** against whatever is
already mapped — correct within one model's own tied-weight detection
(e.g. a legacy checkpoint tying `output.weight` to `token_embd.weight`).
Never clearing the map between models means a name a PREVIOUS, unrelated
model forced to `UNKNOWN` for its own reasons poisons a DIFFERENT model's
first, and only, registration of that same name: `it->second != mapped`
reads true against the stale `UNKNOWN`, so the new model's real
classification is silently discarded before it is ever used, corrupting
layout selection. Fixed by clearing the map (and its sibling warn-once
dedup set, `g_sycl_usage_unknown_once`) at the load boundary.

### 2. `g_layer_map_initialized` / `g_layer_on_cpu` / `g_layer_plan_forced` / `g_layer_classified` — real bug, found via the systematic sweep, not on the ticket's suspect list

`g_layer_map_initialized` is a double-checked-locking "run once" guard
around `build_layer_device_map()` / `seed_layer_plan_classification()`
(two call sites, both gated identically). It was set once and **never
reset**, making it a "run once per **process**" guard when its own callers'
logic assumes "run once per **model**": in a sequential sweep, only the
first-loaded model ever ran `build_layer_device_map()` (which correctly
does `g_layer_on_cpu.assign(max_layer + 1, false)` — full overwrite, not
`resize()`), so every architecture loaded after the first kept the first
model's per-layer CPU/GPU-offload placement decisions, sized to the first
model's layer count. A later model with fewer layers reads a previous
model's stale offload decision for any layer index the first model also
had; a later model with more layers silently never classifies the extra
layers (every read site bounds-checks against `.size()`, so this fails
quiet rather than crashing) — the same "OK but wrong" shape as the
motivating KV-sizing defect, this time in CPU-offload dispatch routing
rather than KV allocation. Fixed by resetting the atomic flag (the
load-bearing part) and clearing the three vectors (defense in depth; every
read site bounds-checks, so an empty vector between reset and the next
lazy rebuild reads as the correct cold-start "not yet classified").

Since `llama.cpp-7hcy` those globals are gone. Each backend context has its own
`ggml_sycl_layer_map`, seeded from the plan of the model it executes, and a load
boundary (`g_layer_map_generation`) makes the next use seed it again. Resetting
at the load boundary did not help two models that stay loaded together.

### 3. `g_moe_phase_tiled_demoted` / `g_moe_phase_i8_demoted` — real bug, found via the systematic sweep, low severity

Both are `unordered_set<const ggml_tensor *>`, insert-only, keyed by raw
tensor pointer — the exact anti-pattern CLAUDE.md's SYCL Memory Ownership
section names directly ("raw pointers are not ownership tokens... do not
use pointer addresses as cache keys"). Tensor object addresses are
allocator-owned and reused across model loads, so a new model's tensor that
happens to land at an address a previous model's tensor was demoted at
reads as already-demoted and skips a rematerialization attempt it never
actually failed. **Perf-only** (a missed optimization — the tensor stays on
SOA a step longer than necessary — not a wrong result), fixed opportunistically
because it was cheap and matches the documented anti-pattern exactly.

### Defense-in-depth (no confirmed live leak found, but structurally strengthened)

`g_placement_kv_info`,
`g_placement_envelope` / `g_placement_envelope_set`, `g_model_n_layer`,
`g_moe_n_experts_total` / `_used`, `g_moe_expert_total_bytes`,
`g_moe_expert_vram_reserve`, and the `g_tensor_inventory*` family (the ticket's
other suspects, `g_has_placement_plan` / `g_placement_plan`, have since been
eliminated outright — see `sycl-w1-convergence.md` §1.1): traced
field-by-field against `populate_inventory_globals()`, the real writer.
**Every field of every one of these is already overwritten unconditionally
on the normal path** — this is not the same bug as `g_sycl_weight_usages`
(insert-if-absent); it's plain assignment, every time, covering every
struct member. The risk is structural rather than observed: both callers of
`populate_inventory_globals()`
(`ggml_backend_sycl_compute_placement_plan_early()`,
`ggml_backend_sycl_set_tensor_inventory()`) return early — skipping the
writer entirely — when `backend`/`ctx`/`inventory` is null or malformed,
which would leave every field holding the previous model's values. Whether
any of the 131 architectures actually take that early-return path was not
established (would require tracing the llama-model-loader call sites per
architecture, out of scope for a static audit). Reset unconditionally at
the load boundary regardless, since the fix is nearly free and removes the
"every future writer must remember to cover every field" invariant this
family depended on.

## Category (d): flagged, not resolved — follow-up candidates

Found by the same systematic clear()/erase() sweep, but not individually
traced far enough to confirm or rule out a leak within this pass's time
budget. Listed with the read pattern that would need checking:

| symbol | file | key | risk note |
|---|---|---|---|
| `g_moe_layer_seq[GGML_SYCL_MAX_DEVICES]` | ggml-sycl.cpp:2176 | `int` (layer id) | per-device array of maps; stale sequence numbers for a layer id present in both an old and new model would need checking against whatever writes it during load |
| `g_expert_popularity` | ggml-sycl.cpp:2815 | `int64_t` | popularity/heuristic counter for expert prefetch; likely soft (biases a heuristic, doesn't gate correctness) but not confirmed |
| ~~`g_sycl_canonical_checksums`~~ | ggml-sycl.cpp:7960 | owner-scoped key | **RESOLVED (llama.cpp-x3ou).** It was category (c): bare-name key, never cleared, so a second model's capture overwrote the first's row and the compare reported `match=0` against byte-correct weights. Diagnostic-only — the sole read is a `GGML_LOG_INFO` line, no compute path reads it — and latent rather than benign, since `compare_remaining` defaults to 1 so the false verdict only surfaces once `GGML_SYCL_UNIFIED_COMPARE_LIMIT` is raised. Now keyed by `ggml_sycl_owner_name_key()` and erased per owner in `ggml_sycl_erase_weight_identities_for_owner()`. Gated by `canonical-checksum-owner-scope` and `canonical-checksum-source-contract` |
| `g_pending_kv_layer_masks[GGML_SYCL_MAX_DEVICES]` | ggml-sycl.cpp:11482 | n/a (deque) | uses `pop_front`/`pop_back`, not `clear`/`erase` — the sweep's `.clear(`/`.erase(` grep is a **false positive** here; likely a drained queue, not accumulating state. Re-verify with a positive-controlled probe before trusting either way |
| `g_moe_layer_ids_cache` | ggml-sycl.cpp:14734 | `int` (layer id), `thread_local` | `thread_local` does not help against a *sequential* single-thread sweep like test-llama-archs |
| ~~`g_moe_expert_biases`~~ / ~~`g_moe_bias_host_copies`~~ | — | — | **MOOT — symbols eliminated.** Both, and the `bias_detect_flag` `once_flag` that populated them, have zero occurrences in live source, so the stale-bias read this row describes is no longer reachable. Closed by removal, not by an audit of the read sites |
| `g_sycl_alloc_trace_entries` | ggml-sycl.cpp:35988 | tensor name | name suggests diagnostic/trace-only; not confirmed |

Recommended next step: for each row, find the read site(s), confirm whether
the read is gated by something equivalent to "this model actually wrote
this entry" (safe) or is a bare `find()`/`count()` against process lifetime
(same shape as the three confirmed bugs). The `g_pending_kv_layer_masks`
row should be re-run through the sweep with `pop_front`/`pop_back` added to
the maintenance-pattern check before it is trusted either way — as flagged,
it is exactly the kind of empty-probe result CLAUDE.md warns about.

## `fattn.cpp:g_packed_k_sidecars` (assessed, not owned, flagged by the lead)

The lead's gemma3n investigation flagged
`ggml/src/ggml-sycl/fattn.cpp:124`'s
`std::vector<std::unique_ptr<ggml_sycl_fattn_xmx_packed_k_sidecar_entry>>
g_packed_k_sidecars` as a suspect: zero `.clear()` calls, entries carrying a
raw `const void * k_base`. `fattn.cpp` is outside this pass's ownership
(`ggml-sycl.cpp` / `unified-cache.{cpp,hpp}` only), so this is assessment
only, not a fix — but the `.clear()`-only grep that raised it is the same
shape of empty probe this document warns about for `g_pending_kv_layer_masks`
above, so it was worth checking before passing the flag along as-is.

Reading the actual read/write/erase sites (`fattn.cpp:340-357`,
`430-470`, `553-566`) changes the picture:

- The correctness-determining lookup (both the cache-hit check and the
  insert-or-reuse check) keys on `entry->k_handle.valid() &&
  entry->k_handle_hash == params.K_handle_hash` — a `ggml_sycl::mem_handle`
  and its stable identity hash, i.e. exactly the mechanism CLAUDE.md
  prescribes in place of a raw pointer. `k_base` is stored on the entry but
  is not what a lookup matches against.
- There IS an erase path:
  `ggml_sycl_fattn_xmx_unregister_packed_k_range(ptr, size)` removes every
  entry whose `k_base` falls inside `[ptr, ptr+size)`. It is not dead code —
  it has a real caller: `tiered_kv_buffer_free()` in `ggml-sycl.cpp`
  (grep-verified with `cat | grep` per the oversize-file rule; `search_text`
  reports zero callers for this symbol because it silently skips
  `ggml-sycl.cpp`, which is exactly where the caller lives), invoked for
  every layer allocation on both the vmem-pool and non-vmem KV-buffer
  teardown paths. That is erase-on-free, wired to the actual KV buffer
  lifetime — the correct way to prevent the address-reuse aliasing this
  audit's other findings suffer from, not an instance of it.

**Assessment: likely not a leak**, on the strength of the above, but not
fully confirmed within this pass — two things weren't traced: (1) whether
`tiered_kv_buffer_free()` is the *only* teardown path for every KV buffer
across all 131 architectures (a KV buffer freed through a different code
path would skip the unregister call), and (2) the whole feature is gated
behind `ggml_sycl_fattn_xmx_sidecar_enabled()`
(`GGML_SYCL_PACKED_K_SIDECAR` or `GGML_SYCL_FA_FORCE_PATH=split-packed`),
neither of which the default `test-llama-archs` invocation sets — so this
code path is dormant in the sweep that motivates this whole audit, and any
residual risk only surfaces for someone running with that env var set.
Flagging both as open questions rather than asserting either way.

## `layer_stream_manager` host_ptr registry (assessed, not owned)

The ticket asked this audit to also assess
`ggml/src/ggml-sycl/layer-streaming.cpp:137-158`'s name-keyed `host_ptr`
registry. That file is outside this pass's ownership (not
`ggml-sycl.cpp`/`unified-cache.*`), so it was not edited. Flagging for
whoever owns that file to run the same check this audit ran everywhere
else: does the registry get cleared at the model-load boundary, or only
grow/overwrite by name for the process lifetime?

## The regression test

`ggml/src/ggml-sycl/tests/test-cross-model-weight-usage.cpp` (registered in
`ggml/src/ggml-sycl/CMakeLists.txt` as ctest `cross-model-weight-usage`)
loads two different "models" through one process via the real
`ggml_backend_sycl_set_model_loading()` boundary and
`ggml_backend_sycl_register_weight_usage()` /
`ggml_sycl_get_tensor_usage()`, and asserts model B's classification does
not inherit model A's stale state. Four checks: a positive control
(first-sight registration works), a precondition check (model A's own
tied-weight case really does force `UNKNOWN`), a negative control (a name
both models use consistently survives the reset either way), and the bug
check itself (model B's first, and only, registration of a name model A
had forced to `UNKNOWN` gets model B's own answer, not the stale one).

**Mutation that proves specificity**: commenting out
`g_sycl_weight_usages.clear();` inside
`ggml_sycl_reset_model_load_scratch_state()` makes check 4 fail
("model B's shared name gets its OWN usage, not model A's stale UNKNOWN")
and only check 4 — checks 1-3 stay green, including the negative control,
which is specifically there to demonstrate the mutation doesn't just break
the reset wholesale.

This test needs a real SYCL device (it exercises the real load boundary,
which calls into `ggml_sycl_info()`) — it was not run by this pass per the
"no GPU work" constraint. See the report to `main` for what to run.

---

## Merge-readiness cross-model outcomes (plan Task 18)

Two correctness investigations that this audit's subject matter — state that
outlives one model inside one process — produced during merge readiness. Both
are recorded with their **actual** disposition. Neither is a fix.

### gemma3n cross-model wrong answers (`llama.cpp-8t4s`) — closed NON-BLOCKING, not fixed

⚠️ **The underlying defect is ALIVE and LATENT at HEAD.** It is fenced by a
mutation-proven guard, and the trigger that historically evaded that guard is no
longer active. That is a materially different claim from "fixed", and the
difference is the whole reason this ticket carries a standing reopen rule.

#### What was observed, and where

All on the B70, `ONEAPI_DEVICE_SELECTOR=level_zero:0`:

| build | scenario | result |
|---|---|---|
| `4407acc83` (pre-81gx-fix) | 131-arch sweep | gemma3n **FAIL** `1.14e+00` |
| `d293bf2b3` (post-81gx-fix) | 131-arch sweep | gemma3n **FAIL** `1.14e+00` — bit-identical, all 413 rows matching |
| `d293bf2b3` | 2-arch (llama then gemma3n) | gemma3n **FAIL** `1.03e+00` |
| `1107a53b0` | full 130-arch sweep | gemma3n **OK** `7.57e-07`, 0 FAIL |
| `772798e91` (HEAD) | 2-arch, once, under `GPU.lock` | llama OK `8.72e-11` dense / `8.73e-11` MoE; gemma3n **OK** `1.75e-06` |
| `d293bf2b3` **rebuilt** in `/Apps/llama.cpp-sycl-history` | 2-arch, once | llama OK `2.95e-11`; gemma3n **OK** `6.23e-06` |

The last row is the decisive one: **the recorded failure does not reproduce at
its own SHA.** The ticket had pre-registered what that would mean before running
it — "passes ⇒ the failure is nondeterministic… reframe around an intermittent
defect" — so the conclusion is the pre-registered branch, not a post-hoc
rationalisation. One honest caveat travels with it: the rebuild sits at a
different absolute path, so its binary layout differs from the original, and the
original build directory is gone. A bit-identical rerun is impossible. That is
not a flaw in the experiment; it is the layout theory's own prediction.

#### The mechanism, and why "latent" is the right word

The `llama.cpp-81gx` guard is:

```cpp
if (operand->view_src != nullptr && !ggml_sycl_tensor_is_weight(operand))
```

Three facts, each measured rather than argued:

1. **The guard is load-bearing, proven by mutation.** Forcing
   `ggml_sycl_fusion_operand_view_offset_safe` to `return true` flips
   `-a gemma3n` from `OK (2.17e-06)` to `FAIL (7.04e-01)` in the *same build*.
2. **The defect it fences is alive at HEAD.** With the guard bypassed on a fresh
   build at `606e252b0`, gemma3n fails deterministically at `1.17e+00` in
   isolation — the same magnitude class as the historical `1.03`/`1.14`
   observations.
3. **The guard currently classifies correctly under cross-model state.** In the
   instrumented healthy 2-arch run at HEAD, every gemma3n unsafe view
   (corrected-N, `view_offs=16384`, 44 occurrences) logs `is_weight=0` and is
   refused.

Together those give a coherent account of the history: **guard evasion.**
`is_weight` flipping to 1 for gemma3n's graph-internal views once another model's
weights were resident skips the `view_offs` check entirely and reaches the defect
fact 2 proves is still there, at the observed magnitude. The intermittency lived
in the *trigger*, not in the kernel — once triggered, the defect is
deterministic. The trigger is plausibly closed by the W1 weight-usage/metadata/
teardown hardening (this document's own `g_sycl_weight_usages` fix among them),
but attribution to a specific commit is impossible now that the triggering state
cannot be reconstructed.

#### Standing rules

- **Never weaken the 81gx guard.** It is the only thing between a live defect and
  wrong answers.
- **STANDING REOPEN RULE:** any future gemma3n `FAIL` in any sweep reopens
  `llama.cpp-8t4s` immediately, and **the failing build directory must be
  preserved before anything else is run.** The last investigation was crippled
  precisely because the original binary was gone.
- Structural insurance is the A→B→A two-model test family in this document's
  scope plus `llama.cpp-4pwk` — a regression assertion that `is_weight` stays 0
  for graph-internal views under multi-model load.
- Recommended follow-up, filed at `qcql`'s closure: reshape the Case C unit test
  to gemma3n's exact view geometry (3D view, accumulated offset into a
  graph-internal tensor) so a unit test can actually go RED on this defect
  instead of relying on a 130-arch sweep to notice.

### Q4_0 coalesced DMMV wrong answers (`llama.cpp-szv8`) — RESOLVED 2026-08-08

**Status: closed, merged `a0026c257`.** The kernel is exonerated: there was never
a wrong answer. The test was auditing a kernel that never ran, and its "error"
was the by-design accuracy of the kernel that did — MMVQ's q8_1 activation
quantization — scored against a full-precision-activation oracle. The resolution
is at the end of this section; the investigation below is kept because its
retracted findings and sub-lessons are the reusable part.

The failure was real, deterministic and isolated: `test-dmmv-q4-0-coalesced`
reports `errors=55/116/229` with `max_rel 0.165/0.176/0.344` across three shapes,
bit-identical between runs and identical single-device (`level_zero:0`) and
dual-device (`level_zero:0,1`).

What the investigation has settled, and it is mostly about the *test*:

- **The slice-scale-base hypothesis is refuted.** The test fails on unsliced
  full-tensor dispatches, where the slice-vs-total distinction vanishes. (The
  underlying concern remains valid and latent for genuinely sliced dispatches.)
- **A real producer defect was found and fixed, and it was not what these runs
  hit.** `reorder_q4_0_aos_to_coalesced_kernel` derived its row stride from
  `ggml_sycl_q8_0_coalesced_row_quants_bytes()` — 32 quant bytes per block where
  Q4_0 has 16 — so rows landed at double offset and it wrote past a
  contract-sized allocation (modelled: 8448 out-of-bounds writes). Q4_0-only
  copy-paste; the Q8_0 and MXFP4 siblings were correct. Fixed in `9ec521735`.
- **An earlier "device wrote wrong bytes" finding is formally RETRACTED.** The
  `Coalesced layout check: FAILED (errors=11, first_bad=4)` evidence compared the
  tensor's own SoA storage against a coalesced expectation — instrumentation
  later printed `source=tensor-storage-fallback` and `NOT RUN` on all three
  shapes. Two sub-lessons worth keeping: `errors=11` was the loop's `break` cap,
  not a measurement (a floor read as a bounded subset), and the test **was not
  exercising the kernel its name claims** — the
  a-test-can-run-fully-and-miss-its-target class.
- **Attributability is now achieved and the numbers did not move.** After
  `szv8c` (`7be63714e`) rewired the test through the real staging bracket, the
  run reports `source=layout_ptr`, a distinct coalesced pointer, and
  `Coalesced layout check: PASSED` — and then fails *near-bit-identically* to the
  pre-fix run (`errors=55 max_rel=0.165479` vs `55 / 0.165480`;
  `116 / 0.176321` vs `116 / 0.176323`).

That coincidence was recorded here as the live, unexplained fact. **It is now
explained, and the explanation is that neither run executed a DMMV kernel.**

`ggml_sycl_mul_mat()`'s TG fast-path claims every batch=1 quantized dispatch
whose weight resolved non-AoS, dispatches MMVQ against that layout, and returns
upstream of both `GGML_SYCL_FORCE_DMMV` sites and of the override's kernel
choice. Two MMVQ variants read the same weight *values* through different
addressing and quantize the activation identically, so the pre- and post-`szv8c`
runs agreeing to six digits is the expected result rather than a coincidence
needing two different kernels to share an input-dependent error. The layout
override binds on materialization but not on kernel selection — which is why
every structural precondition passed while the named kernel never ran.

A host model of MMVQ's q8_1 arithmetic, written before the confirming run,
reproduced the measured GPU output to **seven significant figures**
(`gpu=-14.931747` vs `q8_1_mmvq=-14.931746`, against `dfloat=-14.980540`) and
scored `errors=0` at all three shapes. The fix was to the test: `GGML_SYCL_TG_FAST=0`
makes the forcing bind, and the gate now asserts kernel identity from the output
as an **oracle-fit ratio** (the dfloat oracle must fit ≥100× better than the
q8_1-MMVQ oracle), which widening a tolerance cannot satisfy. GREEN clears it by
4239–8150×.

Carried forward as `llama.cpp-erf1`: MMVQ is the production TG path for these
types and is documented as such in `docs/backend/sycl-perf-baselines.md`, and
`GGML_SYCL_MUL_MAT_ROUTE_TRACE=1` now names the kernel on the fast-path route
too, so a forced run can prove which kernel executed. Evidence: `szv8` comments
c-lsrd, c-8b04, c-0tp9, c-f9ab.
