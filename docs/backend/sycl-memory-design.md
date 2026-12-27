# SYCL Backend Memory Design (unified cache + mem_handle)

**This is the key design constraint of this fork's SYCL backend. Do not forget it.**

Every GPU, host-pinned, staging, scratch, graph-temporary, KV, oneDNN, and
weight-layout allocation in the SYCL backend flows through **one allocator**
(the unified cache) and is owned by **one lifetime token** (`mem_handle`). No
code in the backend calls `sycl::malloc_device` / `sycl::malloc_host` /
`sycl::free` directly, keys anything by a raw device pointer, or stores a raw
`void*` as the source of truth for an allocation.

This doc is the narrative onboarding for that design. The authoritative,
enforceable version — with the exact allowlist of permitted allocation and
pointer-resolution entry points, and the migration inventory of not-yet-compliant
sites — is
[`docs/design/sycl-canonical-memory-architecture.md`](../design/sycl-canonical-memory-architecture.md).
Code lives in `ggml/src/ggml-sycl/{unified-cache.hpp,unified-cache.cpp,mem-handle.hpp,mem-handle.cpp}`.

## Why

GPU memory on this hardware is scarce and multi-tiered (device VRAM → pinned
host → mmap). Weights, KV, and scratch compete for it, and the cache must be
free to **move an allocation between tiers** (evict a weight to host, promote it
back) at any time. If any consumer held a raw VRAM pointer, that move would
leave it dangling — `DEVICE_LOST` or silent corruption. So the invariant is:

> The cache owns **placement**. The handle owns **lifetime**. A raw pointer is
> only a **transient view**, resolved from a handle for one immediate use
> (a kernel submit, a oneDNN call, a scoped CPU access) and never stored.

## The three primitives

Every memory decision in the backend reduces to one of these three (see the
canonical contract §1 for the formal version):

1. **Planner** (`compute_placement_plan` → `placement_plan`) — the sole
   authority for *deciding where memory lives*. Runs once at model-load time and
   produces a plan covering dense weights, MoE experts, KV cache (per slot,
   where the layer that executes the slot lives), and oneDNN scratch, assigning
   each to a device and a VRAM zone.

2. **Unified cache** (`ggml_sycl::unified_cache`) — the sole *allocator and
   owner* of backend memory. Holds the tiered weight cache (device VRAM / pinned
   host / mmap, LRU eviction), the VRAM arena and its zones, the host pinned
   pool, and all runtime/scratch/KV allocations. Enforces the VRAM budget
   (`min(total*pct, free_at_init)` with the free reading rounded down to
   64 MiB, less the external headroom) and does ref-counted eviction. When
   room comes back is set by the next section, which states the design
   (lazily, on a miss, never at free time) and lists where today's code
   differs.

3. **`mem_handle`** (`ggml_sycl::mem_handle`) — the *ownership and lifetime
   token*. A lightweight, copyable, ref-counted handle that resolves to the
   current pointer on dereference. Holding a handle guarantees the backing
   allocation cannot be freed or evicted underneath you.

## Pre-allocate up front, reclaim lazily (owner ruling 2026-11-27, design approved 2026-11-28)

Under the design, the unified cache allocates everything it will use up front: the VRAM arena and its zones, the
host zones and the pinned pool. It gives memory back lazily. A freed cache entry hands back nothing and writes nothing
at the moment it is freed. Its room is reclaimed, and any write-back done, only when another allocation needs that
room. The owner stated this on 2026-11-27, after the decode-start probe found the submitting thread spending about
3.5 s reaping some 11000 retired expert entries right after one swap boundary. That was eager reclamation work on a
hot path, and nothing needed the room.

This section states the design. Today's code does not do it yet. Today only a KV or WEIGHT zone miss reclaims, and
only kept rooms, which no production caller keeps yet; no reader counts reclaimable room, and several paths reclaim
eagerly, at a free or at a cache call. "Today's code" at the end of this section lists each place where the code
differs.

The reclaim rule below governs cache entries (keyed weights and experts, which a later lookup of the same key can
revive) and queued deferred zone frees. A zone block that is neither goes back to its zone's free room when it is
released. That is not a reclaim: nothing is walked or waited on. A registered runtime allocation whose last handle drops
with no pending event is freed by `unified_free_record` ("C2 implementation: host SCRATCH/STAGING zones"). The oneDNN
Graph scratch is freed by `zone_free` when oneDNN calls its free, while the op that used it may still run; the one
in-order queue both run on orders its next user after that op ("oneDNN Graph allocations are a cache consumer too",
branch 1).

**Reclaim rule.** An entry's room may be reclaimed only when all three hold:
- no `mem_handle` refers to it;
- no event-held lease (canonical contract section 12.6) refers to it;
- its last command's completion event is complete, read without a wait.

Nothing else decides whether an entry is ready: not the time of the check, and not the thread that makes it. An entry
that fails any of the three is not ready and is skipped. It is never waited for, except by a model-scoped reclaim at a
model boundary, which waits the event of each deferred free queued when it reaches its last step ("Model-scoped
reclaim" below).

**On a run with queue profiling.** No read of an event's status is without a wait there. An event is read only with
the cache locks dropped, in one of two places. The first is a miss at an allowed site: a call that holds no cache
lock and is on no path a host task or a CPU expert job waits on. The second is the synchronize's boundary record,
after the synchronize's own device wait. The boundary record is planned and does not exist yet: it notes which queued
events the synchronize found complete. These reads, and a model-scoped reclaim's waits at a model boundary
("Model-scoped reclaim" below), are the exceptions to the rule that a reclaim, retire or free path never waits on the
host. Every other reclaim takes only completions already observed; that includes the synchronize's own deferred-free
walk, which frees only what the record observed. Cache teardown alone reads under the cache lock, and only after its
own device wait has completed every event, so each read returns at once.

**Cache teardown.** Cache teardown is `shutdown_resources`, `release_for_no_live_model` and `note_model_load_abort`.
It is not the weight-reclaim mode `MODEL_TEARDOWN` and not an arena teardown. Under the design it reclaims every ready
room after it has waited for the device; that is part of the design, not a deviation. Today `note_model_load_abort` does
not wait first ("A load abort reads events with no device wait" under "Today's code").
`shutdown_unified_cache()` also runs each cache's deferred-free walk (`process_deferred_frees_public()`) once before its
pre-teardown census, after draining that cache's queues, in every build: an entry the cache dropped or retired releases
its owner through a queued deferred free, whose control would otherwise read as live at the census. A free still behind
an incomplete event there (a failed drain, another queue's event, or a barrier the walk itself submits while
finalizing a retired entry) stays queued, and the census refuses on it, retryably.

**Model-scoped reclaim.** `reclaim_weight_entries` runs at model events, in three modes. It is part of the design, not
an eager reap. It first waits for the cache's queues and its event-held handles to drain, at a model boundary (another
live model's inference may still be running), and it never reclaims a leased entry or one a live model or a live buffer
owns. Last, holding none of the cache's own locks (`unified_cache_release_model_slot` still holds `g_cache_rw_mutex`
shared, and each production caller holds a `ggml_sycl_replan_token`), it waits the event of each deferred free queued
when it reaches that step (its own, another model's, and barriers on the compute queue included) and releases those
frees, so the room queued when it is called comes back in the same call. The frees stay queued while it waits, so every
room figure and a concurrent miss see them; a free with no event is left to the deferred walk. Like the drain before
it, that is a host wait at a model boundary, not a wait on a reclaim path that needs room. Its modes
(`weight_reclaim_mode`):
- `MODEL_TEARDOWN`, at a model free (`llama_model_free` reaches `unified_cache_release_model_slot`) and at a failed
  load's rollback: clears the model's ownership bit, unpins every attributed entry that no live model or live buffer
  owns, and reclaims each of those that is unleased. An untagged entry that no buffer owns is kept and stays pinned. An
  expert's key names the freed model's load (slot, slot generation and load transaction), and a weight with no GGUF
  identity, or from a GGUF split whose path the loader did not register (its file id is derived from the model), carries
  the model in its key, so no later lookup can ask for any of them. A dense weight read from a GGUF file whose path the
  loader registered is keyed by the file and its offset, not by the model, so a later load of the same file computes the
  same key; reclaiming it at the model free gives up that re-hit ("A model free reclaims dense weights a reload would
  hit again" under "Limits the lazy-reclaim plan leaves").
- `LOAD_BOUNDARY`, when a new load starts: reclaims only entries no live model owns. A live model's idle weights stay,
  and an untagged entry goes only when no model is live.
- `MID_LOAD_REPLAN`, inside one load: reclaims the entries the same load's earlier plan created (they are not tagged
  until the load ends), and any other unleased entry no live model owns, so the final plan lays the weight zone out
  again. The plan is the pre-allocation step, and the reason is fragmentation: keeping the early plan's entries and
  freeing them piecemeal leaves the zone unable to place later experts although enough bytes are free.
- `OPTIONAL_LAYOUT_YIELD` is not one of them: it reclaims only through `yield_optional_layouts_begin`.

**Life cycle, under the design.**
- **LIVE**: at least one handle or lease; the entry owns its room.
- **RECLAIMABLE**: the last handle and lease dropped. The entry keeps its identity, and a re-hit revives it with no
  copy. Its room is still held, but it is counted as reclaimable.
- **RECLAIMED**: the room has gone to a new allocation. The generation is bumped, so a stale handle resolves to null,
  never to the new tenant.

Terms:
- In the planned code a RECLAIMABLE entry is a revivable retire: `retired_revivable` on the entry, and a record in the
  retired-room list that owns its room. Both exist: `retire_expert_entry_exact` with
  `expert_retire_revival::REVIVABLE` keeps the device entry direct staging published, and the finalize that finds
  nothing holding it moves its block's owner into a record of the list (`retired_rooms_`, under its own
  `retired_room_mutex_`), where a pass or another retire's finalize leaves it. A KV or WEIGHT zone miss outside a graph
  compute may take the record (`reclaim_retired_room`); the entry then holds nothing, and the next finalize or a stage
  of its key erases it. `direct_stage_expert` for the same key and layout takes a room still listed back and revives
  the entry with no copy. A default retire of the key withdraws the mark and takes the room back, and the entry is then
  released as any retired entry is, never revived; a drop, a model-scoped reclaim and a cache teardown
  (`reclaim_scope::ALL_READY`) also take it back or release it, once, through its owner. An eviction passes a listed
  room by (`evict_one`). A room is listed only when its block is the entry's own whole WEIGHT zone block and its last
  write is recorded; any other marked entry is released as a default retire's is. No production caller asks for
  REVIVABLE yet. Otherwise only a loan's own rollback (`restore_expert_entry_at_locked`) un-retires an entry.
  "Retired" in one of those planned identifiers means RECLAIMABLE; in prose this document says RECLAIMABLE.
- RECLAIMABLE is not the terminal RETIRED of a graph epoch in canonical contract section 12.2, which is never
  resurrected.
- Today's `transition_to_retired_locked` sets this state's precursor, and it is reaped eagerly (see "Today's code").
- *Reap* (today's code): the deferred-free walk erases a ready retired entry and returns its room, or releases a ready
  deferred free. A revivable retire whose room the walk lists (the first term) is not reaped: the entry stays.
- *Retire*: mark an entry as no longer served while it keeps its room. *Finalize*: the pass that ends a retire; a
  revivable retire whose room it lists ends later, at a revive, a release of the entry, a teardown, or, after a zone
  miss took its room, at the next finalize or a stage of its key.
- *Re-hit*: a later lookup of the same key.

**Where reclaim happens, under the design.**
- Inside the cache's zone allocator, on a miss, for every VRAM zone (KV, WEIGHT, ONEDNN, RUNTIME and SCRATCH; KV and
  WEIGHT share one allocator group, so a miss in either reclaims both) and for the host zones. Staging buffers live in
  these zones; the host STAGING zone is one of them.
- The miss takes only the bytes the request is short of: first the group's deferred zone frees whose event is
  complete (room nobody can revive), then RECLAIMABLE entries oldest first, skipping entries that are not ready. Then
  the allocation is tried again.
- If there is still no room, the request is refused by name: the zone, the bytes asked, the reclaimable bytes still
  pending and the caller's site. It is never served from outside the placement plan.
- The reclaim of RECLAIMABLE rooms takes no cache lock. `zone_alloc` holds only its allocator group's mutex, and only
  while it allocates; the reclaim takes the retired-room list's own lock to choose and unlink the ready records, drops
  it, and then releases each room through its owner. The deferred-free half runs under the deferred-free queue's own
  mutex, as the existing walk does, and frees each zone block under it. Each release is a `zone_free` and
  bookkeeping, never a driver call, and neither half needs `rw_mutex_`, so a caller that holds it may still miss and
  reclaim.
- Under the design `ggml_backend_sycl_synchronize` reclaims no zone room. Its boundary pass completes evictions,
  finalizes retires (a revivable retire's room is listed as RECLAIMABLE; any other retire's room becomes a queued
  zone free) and releases the deferred frees no zone miss can take: owners outside the arena's zones and deferred
  host frees. A queued zone free and a RECLAIMABLE room wait for the miss that needs them. No entry and no queued zone
  free is reclaimed at a free: no walk outside a zone miss, a cache teardown or a model-scoped reclaim returns zone
  room.

**Free and reclaimable (owner clarification 2026-11-28).** Memory is one pool, reused. Under the design, for any
request the cache answers, per zone, two figures: how much is free (the allocator's free bytes), and how much could be
freed now without a wait (the zone's allocator group's deferred zone frees and RECLAIMABLE rooms whose rule above
holds). A third figure, pending, is what the group holds that is not ready yet; it is never counted as room. A reader
that decides placement or admission counts free plus reclaimable. A request that fits in free plus reclaimable room
reclaims its shortfall in the same call: the miss above, or, for a reader whose allocation follows, a reclaim before
it. Lazy freeing never stops a part of the system that needs memory now from getting it; it only means nothing is
freed before something needs it. Every zone answers free and reclaimable, and the rule covers every entry and every
queued zone free in every zone: a queued zone free has no identity a re-hit could revive, so the miss takes it before
a RECLAIMABLE room, but it is not freed at the boundary either. Logs, audits and dumps of the allocator's own state
keep the free figure alone.

**An immutable weight has a clean copy.**
- Evicting a weight whose host or file-mapped copy still exists needs no write-back.
- The lazy-reclaim plan (`docs/plans/2026-11-28-lazy-reclaim-unified-cache.md`) will therefore keep the clean
  host copy at admit as a RECLAIMABLE host entry, so that a later evict of that expert reuses it with no device-to-host
  copy.

**Today's code (as of 2026-11-28).** These are the places where the code differs from the design. The change that
fixes an item deletes it here and rewrites every passage that names it: search this file, the canonical contract and
`.claude/rules/sycl-backend.md` for the item's title, for "eager reap", and for the section titles "Pre-allocate up
front, reclaim lazily" and "Reclaim is lazy"; when the last item goes, delete the "today's code still reaps eagerly"
sentence in `CLAUDE.md`.
- *A miss reclaims only RECLAIMABLE rooms, and no reader counts a reclaimable figure.* A KV or WEIGHT miss in
  `unified_cache::zone_alloc` takes listed rooms that nothing else holds, oldest first, whose last write reads done
  with no wait (`reclaim_retired_room`), and tries again; it takes none while a graph computes, or when the free bytes
  and those rooms together are short of the request. It does not take the group's queued zone frees, and a miss in
  the ONEDNN, RUNTIME and SCRATCH zones and in the host zones' `pinned_chunk_pool::zone_alloc` reclaims nothing and
  returns null. No placement or admission reader counts reclaimable room. The two figures, the deferred-free half of
  the miss, a miss during a graph compute and the other zones' reclaim are the design, not today's code.
- *Eager full reap at synchronize.* `ggml_backend_sycl_synchronize` calls `process_deferred_frees_public()` whenever
  frees are pending. That call runs `process_deferred_frees_locked`: `finalize_retired_entries_locked` erases every
  ready retired entry and returns its room, except that it lists a revivable retire's room and keeps the entry, and
  the deferred walk releases every ready deferred free, zone blocks and zone-managed owners included, whether or not
  anything needs that room.
- *Eager reap at cache calls and retires.* With no graph computing, `ensure_cached`, `ensure_cached_alloc`,
  `allocate_slot`, `remove`, `evict` and `evict_and_flush` each run `process_deferred_frees_locked` before their own
  work. `retire_expert_entry_exact` and `finish_optional_layout_release` run `finalize_retired_entries_locked`, which
  lists a revivable retire's room rather than releasing it. So a remove and an expert retire reclaim at free time
  today. Outside the cache and besides the synchronize, three production paths call `process_deferred_frees_public()`,
  the same full walk: model preload (`ggml_sycl_preload_model_weights`), the between-context refill
  (`ggml_sycl_run_expert_bulk_refill_between_contexts`), and `ggml_sycl_reject_expert_publication`, which calls
  `retire_expert_entry_exact` and then the walk.
- *Write-back of clean weights on a named move's evict.* Each of these copies device bytes to fresh pinned host
  storage although a clean copy of the weight exists or existed:
  - The named move's evict (`loan_expert_triplet`) of an expert staged from a file mapping. The lazy-reclaim plan
    will evict such an expert by pointing it back at its mapping, with no copy.
  - The named move's evict (`loan_expert_triplet`) of an expert whose host copy was pinned, because the admit retired
    that copy. The lazy-reclaim plan will keep the admit's copy and revive it.
- *Mapped experts do not stage.* A layer whose placement plan left its experts mapped is decided for the CPU, and an
  admit refuses a mapped source ("host copy not pinned"). The 2026-11-28 amendment lets such experts bounce through
  pinned staging; that path is not built yet.
- *Raw device spill in `unified_alloc`.* With an arena active, a request that misses its zone (or names none) still
  reaches `unified_cache_malloc_device_tracked` behind the physical gate. The lazy-reclaim plan will make that exit
  refuse by name, except for the planned hold spill, which the lazy-reclaim plan will price.
- *Blocking checks in the deferred-free walk.* Reading an event's status on a queue created with profiling enabled
  blocks until a device-kernel command completes (`event_complete`'s comment; measured by
  `tests/test-sycl-event-status-blocking-probe.cpp`). `process_deferred_frees_locked`'s walks read readiness with
  `event_complete`; the host walk and the in-flight-unpin walk then call `wait_and_throw()` on an event they found
  complete. `finalize_retired_entries_locked` reads its entries' `ready_event` with a direct `get_info` status query,
  the same blocking query. Every caller holds the cache's `rw_mutex_`. Today the six cache calls run
  `process_deferred_frees_locked` only with no graph computing; the two retire sites run
  `finalize_retired_entries_locked`, and its status read, with no such check. The lazy-reclaim plan will replace
  these reads under the lock with observed completions (see "On a run with queue profiling").
- *A load abort reads events with no device wait.* `note_model_load_abort`, one of the three cache teardowns, runs
  `finalize_retired_entries_locked` under `rw_mutex_` without waiting for the device first, and none of the
  load-rollback sites that reach it through `ggml_sycl_abort_owner_effects_noexcept` waits either. Its status reads can
  find work still queued, and on a profiling run they block under the lock. The other two wait first:
  `shutdown_resources` drains every queue (`drain_all_queues_noexcept`) and `release_for_no_live_model` waits on a
  barrier over every queue (`submit_barrier_all().wait()`) before their walks. The module shutdown's pre-census walk
  (see "Cache teardown") drains every queue of its cache first too, but discards a failed drain's result.

**Limits the lazy-reclaim plan leaves.** These remain after the lazy-reclaim plan lands; each is a follow-up. When the
lazy-reclaim plan's last change lands, move these items under "Today's code".
- *A profiling run's miss.* After the lazy-reclaim plan, a profiling run's miss will reclaim only completions already
  observed; the allowed sites and the boundary record observe them. Those reads can hold their thread, and a miss
  elsewhere can refuse with ready room listed. A completion source that never blocks for profiling queues would
  remove both.
- *A profiling run's room figure.* After the lazy-reclaim plan, on such a run a listed room or a queued zone free will
  count as reclaimable only once an allowed site's miss or the boundary record has found its event complete. A
  planner may then read less room than on a run without profiling; the miss itself is not affected.
- *Write-back of transformed layouts.* After the lazy-reclaim plan, `evict_one`'s asynchronous device-to-host
  eviction of transformed layouts will still copy the device bytes into a host zone.
- *Host zones grow on demand.* The host zones and the pinned pool will still grow when a request does not fit
  (`unified_cache::host_zone_grow`, `unified_cache::grow_scratch_zone`, `pinned_chunk_pool::grow_zone`). Pre-sizing
  them is the load planner's job, and the lazy-reclaim plan does not change it.
- *A model free reclaims dense weights a reload would hit again.* The model-scoped reclaim at a model free reclaims a
  dense weight keyed by its GGUF file and offset, although a later load of the same file computes the same key and would
  hit it. Under the design such an entry would stay reclaimable until a zone miss needs its room. The loss exists only
  while the cache outlives the free, that is while another model stays live: with no live model the cache teardown
  reclaims every room anyway.

Until each item under "Today's code" is fixed, the sections below describe the mechanism as it runs today; those that
touch an item name it.

### A load plans the room the live models left (llama.cpp-3f0i)

Several models can be loaded at once, a target and its draft model for one. Every planner reads the room for a load's
weights and KV from one function, `unified_cache_kv_weight_capacity()`: the budget and the shared KV+weight zone, less
what the other live models hold in that zone. The load boundary (`unified_cache::begin_model_load`) takes that figure
after its reclaim and before the load allocates anything, so the load's own weights never count against it, and its
late pass and mid-load re-plan read the same room. The load's end, committed or not, clears it
(`unified_cache::end_model_load`). With no other model live the figure is 0 and every plan is the one a lone model
gets. It is all the zone holds, not a sum over the other models' entries: KV carries no model identity. Their optional
layout copies are in it too, since those yield to KV admission and never to a load's weights. It counts allocated bytes
only: a first model that has no context yet has not allocated its KV, so that planned KV is not counted.

Weights that do not fit go to the host in the planner's usual order. While another model holds part of the zone, a
plan whose charged host bytes (its host weights and host KV, an unlocked mapping's bytes not among them) exceed the
host budget is refused at the stage (`placement_plan_other_models_refusal`); with no other model's bytes in the zone an
over-budget host plan stays a warning of the host ledger. A planned weight the preload then cannot place (no room, no
owner, a rejected materialization) ends the load with an ERROR naming the figures, after the copies in flight have
finished, and the load's abort gives back what it staged. The other model stays loaded.

The boundary reclaim is eager today. When lazy reclaim replaces it, this figure must leave out the reclaimable room.

### The SCRATCH zone at a graph start, and what each arena zone used (llama.cpp-ni7y)

The zone plan says what the SCRATCH zone must hold: the larger of its default (`zone_scratch_default_bytes`: 128 MiB,
512 MiB for a load without flash attention, or `GGML_SYCL_COMPUTE_ARENA_MB`) and the non-FA attention raise, without the MoE batched MMVQ bound, whose
requests have a miss path. That one figure
sizes the zone and is what a graph start demands: the ensure stores it on every exit that leaves a zone holding it
(`zone_scratch_planned_next`: a rebuilt zone takes the plan's figure; a kept one the larger of the two, or its
capacity when the plan's figure is above it, as for a zone kept short of the non-FA estimate), and
`ggml_sycl_check_graph_scratch_headroom` aborts when the zone is built short of it or does not have it free
(`zone_scratch_graph_start`). Until 2026-12-25 the check demanded a constant 512 MB, so any smaller zone aborted the
first graph.

SCRATCH, RUNTIME and ONEDNN each keep a `zone_use` record under their allocator group's mutex: the used bytes at their
highest, the largest request placed and the largest missed, each with the purpose that asked (the request's
`zone_purpose`, else its cohort, else its call site). The cache logs one `[UNIFIED-CACHE] <ZONE> zone use:` WARN per
used zone at teardown. `llama-cli` drops WARN, so read it from a run with `-v` or from another tool.

### The SCRATCH default, and what a zone miss does (llama.cpp-ni7y)

The default is the room for the consumers no plan sizes: 128 MiB since 2026-12-25, 512 MiB before. Measured then, the
zone's high-water was 0.01 MB or less with no miss (Muse Glimmer 30B Q8_0 with and without its drafter on the B70,
Mistral 7B Q4_0 and the GPT-OSS 20B count gate on the B50). None of those runs is a MoE model on the batched MMVQ
experts. The non-FA attention consumer fills the zone: on the B50, Mistral with `-fa off -p 2048` reached 512 of 512 MB
with 22 live at the old size and 128 of 128 MB with 9 live at the new one (llama.cpp-auq8, c-gxxh). A plan
with a consumer holds at least that consumer's bytes: the non-FA estimate by `max`, the MoE bound plus the default, so
that the unplanned consumers keep their room while the expert ops hold theirs. A size `GGML_SYCL_COMPUTE_ARENA_MB`
names is used as the default and gets nothing added beside the bound.

The op temp pool (`ggml_sycl_pool_leg`) takes the zone, or else device memory outside the arena. Past both,
`ggml_sycl_pool_alloc` throws `ggml_sycl_fallback_error` and the graph compute returns `GGML_STATUS_FAILED`. It gives
no host-pinned memory: a GPU op does not read host memory.

The arena cannot be rebuilt once weights are live, and the 512 MiB default had covered three needs that arise then.
Each now takes less of the zone:

- **A MoE bound re-sized for a context's larger micro-batch.** The zone keeps the load's size, and an expert op whose
  scratch does not fit takes the miss path ("The SCRATCH zone and the MoE batched MMVQ scratch bound").
- **The non-FA attention need of a context.** The load does not know the context. It knows that flash attention is off
  when the caller says so ("A load without flash attention" below). The part the zone does not hold is device memory
  outside the arena. The runtime-context guard counts it: its reserve is `R` plus 512 MiB less the zone's capacity
  ("A non-tensor consumer").
- **A second model's load, or any later ensure while the arena is in use.** The zone is kept when it holds the
  floor, which is the arena size. A MoE bound takes the miss path for what does not fit, and a non-FA estimate above the zone, from the new
  model or from a context already accepted, does not refuse the load: the graph start then expects the capacity the
  zone holds, and one WARN names both figures. A zone below the floor still refuses.

**A load without flash attention** keeps the 512 MiB default (llama.cpp-ni7y): the guard's outside-arena reserve was
fitted with that zone, and a context that opened then must still open. On the B50 figures the guard admits 7424 tokens
with it and 3328 with a 128 MiB zone. `llama_model_params::flash_attn_type_hint` carries the setting to the load
(`common_model_params_to_llama`, `llama-bench`, the diffusion CLI, libmtmd's own layer loads;
`test-sycl-ctx-hint-default-source` checks every hand-built load), the placement envelope carries DISABLED for it and
for an architecture that forces flash attention off (`llm_arch_forces_flash_attn_off`), and the inventory publishes it
for the device ahead of the ensure that sizes the zones (`unified_cache_set_planned_flash_attn_off`). It raises the
default alone. The floor
stays the arena size (`ggml_sycl_compute_arena_bytes`, 128 MiB), which is also what the load reserves in the zone and
what the chunk-cap probe counts, so a second such load beside a live model keeps a 128 MiB zone and is not refused.
`GGML_SYCL_COMPUTE_ARENA_MB` wins over it.

The limit: AUTO that resolves off is not known at load. Such a context has the 128 MiB zone, and the guard counts what
the zone lacks, so on a card with no room outside the arena it is refused at a smaller context than an explicit
`-fa off` load is. A caller that does not set the hint is in the same position.

### A target's plan leaves room for the draft it starts with (llama.cpp-wr5u)

A draft model is loaded after its target, so a target planned alone can fill the zone and leave the draft on the host
(Glimmer 30B Q8_0 with DFlash-2 on the B70: 18.7 tokens a second against about 37 with the draft on the card). The
target is therefore told what is coming. `common_init_from_params` measures the draft without allocating it
(`common_draft_model_measure`) and passes its weights and context memory per device, with its layers and weight tensors,
to `ggml_backend_sycl_announce_draft_model`. The KV is measured as F16, whatever `-ctkd` and `-ctvd` say, because the
planner that places the draft charges F16 (`kv_layer_bytes_for_kind`), and each device named also gets what the draft's
load takes beyond its bytes: the KV fit's slack for its layers and one allocator block a weight. It measures without
making the draft's context (`common_measure_model_memory`, `llama_model_measure_memory_breakdown`): a DFlash or EAGLE-3
draft with no token embedding or output of its own reads them from the target, so it has no context before the target is
loaded. A weight buffer counts on the device its buffer type belongs to, also when the host can see it
(`common_measure_memory_figure`): SYCL binds a weight the card holds to `SYCL_Host` or `SYCL_Mapped`, and the cache puts
it on the card, so a rule that read host-visible as host announced the KV alone (measured on the B70: 50 MB of about
1540). Context memory on such a type stays host memory. The measure loads with `no_host`, so a layer kept on the CPU
binds a CPU buffer and not the GPU's host type. One INFO line prints the measured weights and context memory per device
and host. A weight the planner will keep on the host although its layer is on the card counts on the card, which is the
safe side. A draft's own token table counts as host: it is an input-layer tensor, which the load keeps on the CPU, so
under `no_host` it binds a CPU buffer. In a real load the draft's plan may still place that table on the card after the
layers, and the announced room does not include it. The figure leaves out the draft's compute buffers, which are not in
the zone the plan packs, and a memory that is the target's (gemma4-assistant) counts nothing. The announcement is taken
back after the target's first context, so the draft's own load does not subtract it. A measure that fails is one WARN
naming the first error, and the target loads as it would alone. Nothing is announced for an MTP draft inside the
target's own file (there is no separate draft model) or for a target with no device layers and no device named
(`-ngl 0`).

Where the announced figure can be off:

- Two cards: the no-alloc load of the draft splits its layers over the cards by free memory, and the real load fills the
  best dense device first, so the room can be kept on the card the draft does not load on (llama.cpp-1gu7).
- Another model already loaded: `ggml_backend_sycl_kv_layer_on_device_from_dev`, which says where a layer's KV goes,
  answers from the last published plan (the call names no model), so a draft layer's KV can be measured on the host and
  the figure can be low. The loader also asks that plan where each weight goes, by tensor name
  (`ggml_backend_sycl_planned_target_device`), so a draft weight whose name that model keeps on the host is measured as
  host too.
- `-ngld` and `-otd` change what the measure counts, and the draft's own plan does not read them, so with either one set
  the room can be too small.
- `examples/speculative` loads its draft with the target's cache types and micro-batch, not the draft's. Types that were
  not named are chosen again for the draft model, so a Qwen4 draft gets NVFP4 there.
- The target's own KV can differ from what the plan charges. The planner charges NVFP4 K and V at their size and every
  other type as F16, so with `-ctk` / `-ctv` q8_0 is charged too much and f32 too little. Classifier-free guidance doubles the sequences and makes the KV unified
  after the announcement. HY_V4_FLASH with split streams is made unified by the context. Recurrent state is not in this
  charge: the load's measure reserves it in the RUNTIME zone, and that measure runs at one sequence. None of these gives
  wrong tokens: the context places its own KV, and the draft gets less room, or the target keeps room it does not use.

The rule is `placement_plan_keep_draft_room()`, in one place for the single- and multi-device planners:

- The plan is first the one the target gets alone, with its KV charged as its context will open it (next point). Then
  weights that are only gathered from (`get_rows_only`, the token table) move to the host until the zone has the
  announced room free: the smallest one that covers what is short, else the largest, and again.
- A load is told the context's size and micro-batch and not the rest of its KV shape, so it planned one sequence. A
  context with more allocates a larger window KV, and the difference came out of the kept room (Glimmer 30B Q8_0 at
  `-c 16384 -np 4` on the B70: 244 MB of it). The announcement therefore also carries the sequences and the unified and
  full-window flags (`ggml_sycl_target_kv_shape`), and while it stands the target's plan charges its KV at them
  and at the micro-batch the caller named (`placement_open_target_context`); an INFO line at each plan says so
  (llama.cpp-ufix). Split streams are also padded as llama pads them, each sequence's share to 256 cells.
- Nothing else moves. A draft that costs the target a layer, a layer's KV or an expert is worse than one without room,
  so what the tables cannot free the draft does without. The room is kept beside the KV's allocation slack
  (`kv_alloc_slack_per_layer`, 64 KiB for each KV layer on the device): the planner charges a KV layer its bytes, and
  the context's fit asks for the slack too, so a room that took it would cost the target a layer's KV.
- A host that cannot take a moved table keeps it on the card. No table moves whose bytes would take `host_bytes` past
  the host budget (a pinned copy or a locked mapping counts there, an unlocked mapping does not), so the draft's room
  never makes a plan that neither side can hold beside another model. What that figure does not show, the pinned pool's
  whole chunks and the lazy tables' room, is checked on the finished plan: when it is over its host budget with the
  context's host-tier KV, or a lazy table refuses it (before the routed experts' pin is withdrawn for it), the planner
  makes the plan again with no room, and the draft does without.
- A draft that does not fit the kept room gets smaller attention scratch, where that keeps more on the card
  (llama.cpp-ufix). The ONEDNN zone holds the oneDNN Graph floor, which the DIRECT cap bounds (1 GiB on these cards),
  and the dispatcher splits every attention op into chunks of half the cap. Where the single-card plan keeps less than
  the announced bytes, the load rebuilds the arena for a cap of 512 MiB, then 256 MiB, plans again, and takes, of the
  three caps, the one that leaves the fewest of the target's bytes on the host: the weights a token computes with there,
  and the KV of the context it opens with (`placement_plan::target_host_read_bytes`; a gather-only table is not
  counted). The count is of bytes, not of time: a cap that brings a whole layer to the card and leaves the KV of many
  layers on the host is taken, and long prompts can then be slower than at a larger cap. The target comes first
  because a part of it on the CPU costs every token, drafted or not. Routed experts are
  not counted: an expert on the host is a planned placement that the host executes, and a few more experts on the card do
  not pay for what smaller scratch costs where the draft gains nothing. Among equals it takes the cap that keeps the whole
  draft, else the most whole draft layers on the card, a tie going to the larger cap (`zone_draft_scratch_cap`). A draft
  that fits at the default cap is left there, whatever the target has on the host. A draft that does not fit whole still
  gets 512 or
  768 MiB more of the card, and each layer there saves every drafted token its CPU time (B70, Glimmer 30B Q8_0 at
  `-c 16384 -np 4`: decode 36 / 27 / 22 t/s at 512 against 30 / 24 / 20 at 1024, with 525 MiB of the draft's weights
  still on the CPU). The layers are counted from the weights, at their mean size, because the draft's own plan gives
  weights the card before context (measured there: 4, 2 and 1 of its 5 layers on the CPU at 1024, 512 and 256, as the
  count says; 256 generated 14 to 22 % faster than 512, with no loss in prompt speed). A cap that brings nothing more of
  the target to the card and no whole layer of the draft is not taken, and the default stays. One WARN names the cap
  taken, what more of the target is on the card, the bytes of the draft still missing and about how many of its layers
  have their weights on the CPU; with none of them on the card it says that drafting can then be slower than no draft
  model. A load's early pass says nothing of the draft's room: the late pass plans the load again with its compute buffer
  measured. A cap that does not hold two rows of scores is not taken (32 heads at a
  context of 1M cells: 384 MiB). Every reader takes the cap from `unified_cache::onednn_graph_scratch_direct_cap()`: the
  zone floor, the chunking, the allocator's headroom and the context's fit check. It holds as long as anything points
  into the arena, so the draft's load and a second context keep it, and the next load into a free arena starts without
  it. Two cases keep it longer, at the cost of long prompts' speed only: a later two-card load resets it on its first
  card alone, and an arena that only the PP MoE ring holds keeps it until the ring goes. A trial rebuild whose teardown
  refuses before it frees anything ends the search, and the load goes on with the arena and the cap as they were. A plan
  at a smaller cap that asks for the RUNTIME zone to grow for a named micro-batch's ring is not taken: the stage grows
  that zone before this step, and nothing does after. `GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB` overrides the cap. Smaller
  scratch costs prompts of more than a few thousand tokens speed (B70, `llama-bench -n 0`, 14336 tokens: Mistral 7B
  -9.6 % at 256 and -2.4 % at 512, Glimmer 30B Q8_0 -1.2 % at 256; longer prompts were not measured). The two-card
  planner does not do this. What is kept is a plan's figure: tails at arena chunk ends, a fragmented shared zone and a
  larger micro-batch chosen later are not charged, so a tensor of the draft can still land on the CPU, and the draft's
  own load report shows it.
- The kept room is recorded on the plan (`placement_plan::draft_kept_for`). While the draft is announced, the pipeline
  ring decision, the dense second-copy headroom, a probe's KV fit and the prompt ring's admission leave it out. The
  plan's forecast of the context's host-tier KV (`kv_context_host_bytes`) counts the room as free, because the context's
  KV may take it. For a MoE target whose KV room was refused by cost, the smaller-scratch step therefore counts
  those bytes both for the target's KV and for the draft.
- Only the single-card planner holds a context room (`hold_kv_context_room`), so on two cards the context's KV can take
  the kept room.
- The draft's room may cost the target speed, never a context. So KV that grows at the context past what the load planned
  (more sequences or a larger micro-batch where no announcement carried them) is fitted against the whole live room, in
  a publish and in the dry run, and the `-c` hints quote that room. A layer's KV goes to the host only when the whole
  room does not hold it, as without a draft: a target layer's KV on the host costs CPU attention for every token, and a
  draft layer on the host costs less.
- The same holds for the prompt ring (`pp_moe_onednn_admit_ring_beside_draft`). It is admitted beside the kept room. A
  publish whose ring that refuses is admitted once more with the room free, and takes from it what the ring holds in the
  KV zone and the compute-buffer reserve it was admitted with, so a later read admits the same ring. A ring refused both
  times gets the refusal it gets without a draft. A probe keeps the room and leaves it out of the ring's admission. The
  load's refusal of an explicit `-ub` compares RUNTIME bytes only, so the kept room does not reach it.
- The automatic `-ub` asks about the room after the buffers exist. A probe cannot settle it: the ladder's probes run on
  a context whose KV is admitted, so they fit no KV (`kv_residency_needs_refit`), a dense model admits no ring, and a
  compute buffer the RUNTIME zone cannot hold still spills into the KV zone. So once a rung above the default has
  reserved its buffers, the trial asks `ggml_backend_sycl_planned_draft_room_fits`, and the rung loses with
  `the draft model's room` when the KV zone no longer holds it. The default rung is not asked, so the room never takes
  `-ub` below the default and never costs a context. A MoE model can lose the room at the default, on purpose: its
  publish at 512 may take the room for the ring, as above. A pinned `-ub`, and the default rung of a dense model, are
  not asked in the trial, so their compute buffers can take the draft's room. After the context's final reserve the
  question is asked once more, only to print one WARN when the room is gone: nothing is refused, lowered or retried.
- What the KV or the ring took is no longer kept (`ggml_sycl_draft_room_record`, one INFO line each), so nothing later
  subtracts it.
- One WARN names what was kept and which weights are on the host for it; a second one says when the host could not take
  them.

With no announcement every figure is the one a lone model gets.

### The zones are built for the draft too (llama.cpp-5ozz)

A zone is rebuilt only while nothing points into the arena, so the draft's load gets the zones the target left. The
announcement therefore also carries what that load will ask of them. While the draft is measured
(`ggml_backend_sycl_open_draft_measure`), the no-alloc load reports its tensor inventory to the backend
(`ggml_backend_sycl_record_draft_measure`), which derives the draft's dense scratch inputs, its oneDNN scratchpad pair
and its Graph-scratch shape. The dense inputs are stored in the planned-term table under an owner of their own
(`unified_cache_draft_terms_owner`, one slot beyond the model slots) and the pair and shape beside the announced bytes.
All of it goes with the announcement, so the draft's own load reads only its own figures.

- ONEDNN holds the larger of the two whole pairs and the larger Graph floor (`zone_onednn_plan_keep`).
- A context claims, draws and holds its own model's plan (`unified_cache_get_planned_context_dense_scratch`), and none
  of it can spill. The zone holds every model's plan once for each context of that model ("Every context of every
  model", below). The announced draft counts as a model with one context, and its set is held while the target opens. A
  DFlash draft without its own head or embeddings reads the target's, which its plan does not count: the graph entry
  then asks for more than the plan, and RUNTIME serves it or the graph is refused by name.
- Of the draft's load, RUNTIME is told the dense scratch alone. The draft's MoE, state and non-FA scratch terms (the
  last in SCRATCH) are not announced, so a draft that needs more of one than the target does meets zones sized
  without it.
- The micro-batch can still rise after the zones are built: the automatic `-ub` of the target's context is picked
  against them. The compute term then decides nothing. It is the one RUNTIME term with a second place (the arena's KV
  zone, `alloc_constraints::spill_to_kv_zone_before_raw`, then raw device memory when that is full), and the
  context-time fit already leaves it out, so a zone that cannot be rebuilt is kept when it holds everything else
  (`zone_arena_kept_runtime_need`), with a WARN once a load. Dense scratch that does not fit still refuses the load.
- The draft's compute buffers are not announced. They follow the same rule: RUNTIME, else the KV zone.

## Placement decides the executor (owner ruling, 2026-08-16 — do not drift)

The division of labour between the planner and the dispatcher is fixed, and it
runs in exactly one direction:

> **The planning pass decides where data lives. Inference then executes each op
> where its data already is.** A `mem_handle` can point at a specific GPU's VRAM
> or at system host pinned memory; if the operand is in a device's VRAM, that
> device runs the op — if it is in host pinned memory, the **CPU** runs the op.

Placement is chosen for fit and for where execution will be most optimal — e.g.
**dense weights fill VRAM first, before MoE experts are placed there** — and
that decision is made in the planning pass and revised only by the plan
transaction at a graph boundary (the loan, the refill and the named move,
below), which republishes the plan the next graph reads. The dispatcher never
re-litigates it at op time. Two symmetric failure modes are therefore forbidden:

- **No GPU "zero-copy" reads of host memory.** Feeding a host-pinned pointer to
  a GPU kernel is slower than CPU dispatch (measured: CPU AOS 18–30 GB/s vs GPU
  zero-copy 11.3 GB/s) and breaks the tier abstraction.
- **No weight streaming.** Copying host-resident weights into device scratch
  per dispatch so the GPU can run the op is the same violation paid twice — a
  PCIe copy *plus* scratch pressure. The answer to "this expert is
  host-resident" is CPU expert dispatch (the `CpuExpertPool` machinery, live in
  `ggml_sycl_mul_mat_id`), overlapped with GPU work via `sycl::depends_on`
  (~9.7 µs cross-device latency). If a VRAM-starved configuration is too slow on
  CPU, the fix is placement (budget, eviction priority), never a streaming path.

**Amendment, 2026-10-19.** The owner amended the "no weight streaming" bullet
above for prompt processing: *"Our unified cache is meant to intelligently
handle everything automatically, if it's faster to stream host pinned weights to
vram it should do that. No idea is too complicated for us to consider."* The
amendment lets a host-pinned expert be streamed to VRAM for a prompt when the
cost model says that is faster, and the unified cache is meant to decide
automatically. Which path runs today is set out under "Two regimes" in the
subsection below. The 2026-08-16 ruling still stands for where weights live.

**Amendment, 2026-11-28.** The owner extended the 2026-10-19 amendment to experts served from a file mapping: such an
expert may bounce through pinned staging into the prompt ring, as a host-pinned expert may be staged to VRAM for a
prompt. That path is not built yet: "Mapped experts do not stage" under "Today's code" in "Pre-allocate up front,
reclaim lazily". The 2026-08-16 ruling still stands for where weights live.

Scope boundary, so the rule is not over-applied: staging that converts the
*format* of **device-resident** data (e.g. on-device dequant of MXFP4 into an
f16 scratch for oneDNN) is not a placement violation — the bytes never cross the
host/device boundary. The rule governs *residency*, not layout conversion. Even
so, such conversion scratch belongs to planned zones (see "Path-scoped zone
sizing"), not ad-hoc per-dispatch transients.

Conformance is auditable, not aspirational: `llama.cpp-v4jk` tracks the standing
audit that no dispatch route can receive a host-resident operand and stage it to
device (the routes themselves carry no residency branch — the diversion must be
proven structural, upstream, where `requires_host_staging` and the HOST tier are
modelled).

**A gather-only embedding table goes to the host first (llama.cpp-c6g7).** A weight the loader marks gather-only
(`get_rows_only`: an input-layer table read by GET_ROWS, one row a token, or one of a DFlash-2 selector's two candidate
tables, a few rows a drafted token; never a tied `token_embd`, which is also the output head) costs a few KB copied per
token on the CPU, where a decoder layer on the CPU costs its whole compute. The single-device planner therefore places
it after the dense layers, their KV and the context's KV room: it takes the device only if it fits what they left. A
model that fits is planned as before, and a dense model short by less than the table keeps every layer on the device;
the two-card planner does not reorder. ggml-cpu runs the GET_ROWS because the plan says host. That is CPU work: its
output reaches the SYCL split as a `#` copy, and a dense model's context then records no command graph
(llama.cpp-f4sy). llama-context asks the scheduler's question about every table the graph gathers from
(`llama_context_gather_table_read_on_cpu`; the loader records each tensor whose kind its op table reads with
`GGML_OP_GET_ROWS`, so the list holds `per_layer_token_embd` and the selector's tables too), over every device the
scheduler is given, the target's included. It does not rely on the last published plan, which can miss such a table: a
load that maps no file drops a host table from the final plan, and a draft that reads its target's table has a plan of
its own. The room the table leaves stays free for a Q8_0 model; a Q4_0 model fills it with dense WOQ copies, which only
a context's KV admission can take back (a second model's load cannot, llama.cpp-wr5u).

### The executor cost model and the prefill ring (owner ruling 2026-10-19)

The 2026-08-16 ruling still decides where weights live. Placement assigns each
expert to a device or to host-pinned memory, and a prompt does not move that
assignment. The 2026-10-19 amendment governs how a host-resident expert is
computed, and the executor cost model decides that per layer.

**Decision unit.** The decision is made per layer per micro-batch.
`moe_exec_weigh` (`moe-exec-cost.hpp`) prices two options for the layer's
host-resident experts: `t_cpu`, computing them on the CPU where they live, and
`t_ring`, staging them through the prefill ring and computing them on the
device. `moe_exec_decision_log` prints one `[MOE-EXEC]` line when a layer's
recorded choice changes. The regimes below say what each choice does.

**Two regimes.** In decode, host-resident experts compute on the CPU. In prompt
processing, the path depends on `GGML_SYCL_MOE_EXEC`. Under `auto`, the default,
a layer's host-resident experts are staged through the ring when the cost model
chooses the ring. Under `ring`, they are staged on every layer the batched
executor claims whole, whatever the cost model prices. Under `cpu`, nothing is
staged. `moe_stream_stage_now` is the one predicate. Task 10
(llama.cpp-3460) lifted ruling c-3skf (llama.cpp-xod7), under which `auto` only
recorded the choice. The ring serves one consumer, the batched prompt executor
(llama.cpp-348c), and only a layer that executor claims whole. The ring's index
build asks the library claim once per (layer, role) and records the answer on
each host item: it stages as one AOS slot, and its consumer is the executor.
`moe_stream_executor_claims` holds for a layer when every host matrix of it is
such an item and a ring can exist. `begin_layer` gives a RING decision only to
such a layer, and `executor_claims` asks again once the ring is reserved. A
layer that the executor does not claim, or whose ring cannot exist, is decided
for the CPU. So is a layer the cost model prices for the CPU, a layer of a plan
that left its experts mapped (see "Mapped experts do not stage" under "Today's
code"), and every host layer under `GGML_SYCL_MOE_EXEC=cpu`. A prompt op of such
a layer whose experts are all on the host leaves the hybrid world: the retained
per-expert path runs it, with the host experts on its CPU island, grouped per
expert (`moe_pp_cpu_split_choose`). The op keeps the hybrid route, which runs
host rows one at a time from their host leases, when the island cannot run it: a
fused or chunked matrix, a type that needs its direct kernel, an expert the plan
does not place or places on another device, or a load that routes experts to a
second device. A mixed op, with experts on this device and on the host, is split
when the batched executor takes its device experts in their planned layout: the
executor runs those and the island runs the rest, one after the other. Otherwise
it keeps the hybrid route. The ring never serves some of a layer's host matrices
while the rest stay hybrid, so no staged copy is wasted on a layer that does not
run on the device. The `STAGED_RING` resolver route is kept, but the ring stages
nothing for it: every staged entry's consumer is the executor, so the resolver
counts a lookup as a handoff (`handed_off` on the trace line) when the executor
takes the weight, and as a CLAIMED refusal otherwise. Under `ring`, a prompt
that refused any entry logs one WARN (`report_staged_routes`).
`GGML_SYCL_MOE_EXEC_DECLINE_LAYER` (llama.cpp-ny6i) forces one layer off the
executor, with the reason `declined`, so a gate can prove the CPU island on a
layer the executor would claim.

**The ring.** The ring holds one executor window per region, not a layer. The
executor dequantizes a phase of one role (gate, up or down) at a time, and a
phase holds `G_plan` experts: the planned f16 weight slot over one expert's f16
bytes, halved when two fit (the executor's own two-buffer rule, capped by
`GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX`). `moe_stream_ring_size` is given
`window_slots`, the smaller of `G_plan` and the most host matrices one role of
one layer has (`role_items_max`), and sizes two regions of that many slots, each
slot one matrix of the largest streamable size. `host_matrices_per_layer_max`,
the slot need of the heaviest whole layer, sizes nothing; it selects the
ring-unavailable rule for a layer with no host matrix of a streamable type and appears in the ring-unavailable WARN
beside `window_slots`. The sizing refuses the ring,
leaving none, when its bytes exceed an eleventh of the device's expert bytes
counted with the bytes lent to the ring (`bytes > (resident_expert_bytes +
lent_bytes) / 11`). That is a tenth of what the device's expert set keeps once the
ring's own loan has left it, and it is the same before the loan and after it.
Every slot is AOS: the ring does no SOA staging and no reorder.

The windows are the epochs. `moe_stream_phase::window_begin` stages the window the
executor is about to dequantize, unless the previous call prefetched it, into the
current region, and then prefetches the next window into the other region, so
that copy overlaps this window's dequants. A layer's first window of a
micro-batch is *exposed*: no earlier window hides its copy, and no window
prefetches across layers. Reuse of a region is ordered on the device behind the
dequants of the window it last held (`window_done`, the region's read gate) and
behind the event that ended its previous use, chained through
`current_region_gate`, so the host never waits.

`moe_stream_ring::reserve` takes the ring's slots from the WEIGHT zone, one
allocation per slot. Each slot first calls `unified_cache_zone_allocate_owner`.
If the zone refuses, a second attempt goes through `unified_allocate_owner`, as
an `EXPERT_STAGING` allocation in the `moe_stream_ring` cohort that prefers the
WEIGHT zone and forbids a spill. Each resulting `alloc_owner` is wrapped with
`mem_handle::from_owned_alloc`, and `moe_stream_ring::acquire_slot` hands out
each slot as its own `mem_handle`, so no raw pointer is kept.

**The copy queue.** The ring copies on the cache's BCS queue
(`unified_cache::get_bcs_queue`, which falls back to the DMA queue and then to
the compute queue), and the load-time H2D probe times the same queue, so the rate
that prices the ring's copy term is the rate the ring sees. No Level Zero
copy-engine queue was built. The Task 4 spike (llama.cpp-efck, c-0cu6) timed a
64 MiB pinned copy on either cache queue at 2.5 to 3.5 ms while a one-work-group
or full-EU spin kernel held the compute queue for 89 to 131 ms, on both cards:
every row `overlap=yes` and `staged_h2d=0`. The corrected engine counters of a
later run (c-2oac) show the BCS class busy and the CCS class at 0 on five of eight
rows, for either queue: under the v2 Level Zero adapter the copies from either
queue already run on the blitter and overlap compute, so the
`GGML_SYCL_COPY_ENGINE` knob was descoped (llama.cpp-a64a).

**The planned room.** At default placement the routed experts fill the WEIGHT
zone, and a loan cannot fund a slot larger than every lendable matrix, so the
ring's room is planned and the loan is the fallback. The single-device planner
holds the room before it packs the routed experts (`hold_moe_stream_ring_room`,
the last term after the KV room and the PP-alternate charges). The room is the
ring's own size: `moe_stream_plan_ring_geometry`, which the phase and the fit
size the ring with, under the planned f16 weight slot, the executor's group cap
and nothing lent, over the host experts the pack is predicted to leave. Holding
the room can push more experts to the host and widen the ring, so the planner
packs again with the room held until the ring fits in it, for at most 8 rounds.
A run that has not settled by then holds the 8th round's ring, which no pack
with that room held was checked against; the line says so, the phase's ring can
then be larger, and the loan funds the rest. The room is held whole or not at
all. In a settled run it cannot exceed what is left, because with nothing left
for the experts the ring's cap refuses the ring first. In a run that has not
settled, a partial room would send every expert to the host for a ring the cap
then refuses. The room comes out of the WEIGHT zone's remaining bytes and
counts in the plan's `vram_bytes`, which the WOQ guard keeps free. It is
accounting, not an allocation: the ring still reserves its slots at each prompt
and releases them at its end. The runtime KV re-derivation keeps the room in
the plan's accounting (`refresh_kv_byte_totals`), and the oneDNN scratch ring's
budget room, which reads `vram_bytes`, leaves it alone. The runtime KV fit does
not: it reads the zone's live free bytes (`ggml_sycl_kv_capacity_live`), and
the ring holds no slots between prompts, so there the room counts as KV
headroom. KV has priority at runtime, as in the planner's order of dense
weights, then KV, then experts. A context whose KV exceeds the load plan's KV
plus its KV room therefore takes the ring's room. The prompt's reserve is then
refused, and the loan and the "reserve refused" line are what remain; no
plan-time line says why, and on Qwen3.8 the loan finds nothing to lend. The
room needs no padding: the ring allocates each slot at
`MOE_STREAM_RING_SLOT_ALIGN`, which is the zone allocator's 256-byte grain, the
slot is a multiple of it, and the allocator keeps no header in the zone. Only
the single-device planner holds a room. A multi-device plan holds none, so there
the ring still depends on the loan. One
`[SYCL-PLAN] MoE window ring room` line per placement pass that sizes a ring
names the room and the experts it displaced, as a WARN when it displaced any or
did not settle. None is held, with a WARN, when the eleventh-of-the-expert-bytes
cap above refuses the ring once the room is held, or when the room exceeds what
is left; the ring then needs the loan below. The staged-type mask the room is
sized over is the type half of the executor's staged claim: the mask and the
claim ask one helper, `ggml_sycl_moe_pp_batched_claims_staged_type`, and the
backend fills the mask, with the group cap, where it copies the inventory in.

**What "free for KV" holds at context open (llama.cpp-67su).** The figure in the KV re-placement line is the shared
zone's live free bytes, less a decode KV room that no context holds yet. It is not spare room. With Qwen4-35B Q8_0
on the B70 at the full context (run of `f69e79844f`, no decode room), its 87.2 MiB were three load-plan terms: the
72.25 MiB ring room above (68 slots of 1,114,112 B, allocated at each prompt), the 12.5 MiB of device KV charged at
the planning `n_ctx` of 512 (10 layers of 1,310,720 B, never allocated because this context's KV went to host), and
the 2.5 MiB the triplet pack left, less than one 3,342,336 B triplet. The same sum gives the 84.9 MiB of the decode
room run and the 85.9 MiB of the older 6,604-triplet run, with remainders of 0.1 and 1.2 MiB. The pack may not count
the ring room: the prompt's reserve would then be refused. It does not count the 12.5 MiB either, because the plan
is made before the context's shape is known.

**The loan and the refill.** A loan lends resident expert triplets to the ring
when the planned room is not held or falls short.
`moe_expert_loan_select` picks whole (gate, up, down) triplets from the
published plan. The cache copies each to pinned host storage and withdraws its
device copy, and the WEIGHT-zone bytes it frees are the ring's slots. The loan
and the refill are plan transactions: `ggml_sycl_expert_txn_run` runs them in
the LOAN and REFILL directions, and each one republishes the expert plan. A
loan originates in the prompt phase (llama.cpp-3460). The ring reserves its
slots one by one, so room a loan frees in holes a slot wide still funds it.
When the WEIGHT zone cannot give every slot, `moe_stream_ring::reserve` keeps
the slots it got and reports the shortfall: the bytes of the slots it still has
to allocate (llama.cpp-am87). `ring_ready()` asks for a loan through the op's
`request_loan` hook, which the backend wires to
`ggml_sycl_request_expert_loan`. `moe_stream_loan_size_post_loan` sizes the
request from the plan the loan would leave, not from the shortfall alone: lent
triplets become host matrices, which can widen the executor window and so the
ring. It selects the triplets a request takes, rebuilds the ring geometry with
them read as host, and repeats until the ring it sized for is the ring the loan
leaves, or a smaller one in the same slot size. The request then carries that
ring's bytes in that ring's slot size, less the slots the reserve already holds
while the slot size has not changed. The selector counts the whole slots each
lent matrix frees, so a triplet whose matrices are each below a slot is not lent
(llama.cpp-9x8t). When the sizing does not converge (the post-loan ring exceeds
the cap, does not grow in another slot size, or the sizing spends its bound of
G_plan + 1 steps), no loan is asked: the latch goes REFUSED for the rest of the
prompt, and the phase prints one WARN at every verbosity. A sized loan is asked
once per micro-batch, since the reserve latch stops later layers before the
reserve. The loan runs at the next graph boundary, and the next micro-batch's
reserve continues from the slots the refused one kept. The phase keeps that
partial ring only while a loan can still fund it. A loan the boundary runner
refuses stops the asking for the rest of the prompt, and from then on a refused
reserve gives its slots back at once, because mid-prompt runtime allocations
prefer the WEIGHT zone too. A BUSY refusal does not, because the runner re-posts
that request itself. The auto-ubatch fit's ring term,
`ggml_sycl_hold_ring_uncovered`, credits the planned room first: the room's
whole slots of the ring's slot size, and only on the device the plan holds it
for. A room that holds the whole ring charges nothing. Otherwise the term sizes
the same loan for the slots the room leaves short, as a short reserve's held
slots, and lends nothing: it charges the converged post-loan ring less the
room's slots that ring keeps and what the probe of that loan would lend
(`ggml_sycl_expert_loan_probe_bytes`). The room's slots count only while the
slot size has not changed, the sizer's own rule for a reserve's held slots
(`moe_stream_ring_slots_kept`). When the sizing does not converge, the term
charges the slots the room leaves short. The room sits inside the arena, and the
fit charges against free memory outside it, so the credit counts nothing twice.
When a runtime context's KV takes the room (above), the credit is too large and
the prompt's reserve and the loan decide. When a loan runs, the refill
runs at the decode boundary through `ggml_sycl_expert_refill_transaction_run`.
It re-admits lent triplets at most `GGML_SYCL_MOE_REFILL_PER_GRAPH` per decode
graph, copying each lent host copy back owner to owner on the copy queue, behind
its writes. A triplet that can never be prepared stays on the host, with one
WARN. A prompt whose ring never engaged used none of its loan, so the first
decode graph's boundary returns all of it in one refill transaction, whatever
`GGML_SYCL_MOE_REFILL_PER_GRAPH` says, and one WARN names that decode graph
(llama.cpp-i4ny). Each refill republishes the plan and forces a re-record, so
one per triplet was the cost. A context that ends with triplets still lent
owes them to the next context: its backend free marks the ledger and copies
nothing, and its refill report adds how many it owes. The next context's
first graph entry, before any MUL_MAT_ID, returns them in one transaction. A
process that exits after its last context pays nothing. The fit's
ring term charges the ring bytes that neither the room nor a loan would cover to
the rung's demand, so a rung that needs them is refused with a figure.

**The named move.** A third plan transaction moves named triplets between the
card and pinned host storage at a graph boundary.
`ggml_sycl_expert_move_transaction_run` takes a request listing (block, expert)
triplets to evict and to admit and runs the NAMED direction of
`ggml_sycl_expert_txn_run`, the loan's and the refill's body: lease, mint
outside the locks, inventory mutex, the cache's lock pair, plan flip, one CAS,
one publish and the unconditional epoch bump. It keeps no ledger. The evicts go
first in the one list the body runs. Each triplet is checked against the
published plan by `moe_expert_move_validate` ("incomplete triplet", "duplicate
triplet", "wrong device", "not on host" for an admit, "not on device" for an
evict, "layout") and moves whole or not at all. A refused triplet leaves the
others to move, and every triplet gets an outcome in its own list: moved, or
refused with its reason and a BUSY or REFUSED class. One list of final refusals
(`ggml_sycl_expert_move_refusal_is_final`) serves both cache bodies, and every
other refusal is BUSY. An exception inside the transaction propagates out of
the call, as the loan's and the refill's do, and the caller gets no outcome
list. The triplets moved before it are published first, as they would have
been without it, and stay published and resolvable, so the published plan, not
the outcome list, is then the record of what moved. A named move runs only
while nothing is lent: with a
loan outstanding the request is refused "loans outstanding", BUSY, because lent
triplets come back through the refill, which finds them by the ledger. An
admit's source is a whole pinned host copy that is a slice of a host zone. Whole
means its owner has the entry's base and the entry's size, so retiring the entry
gives back exactly its bytes; an owner wider than its entry may hold another
expert. A copy served in place from a file mapping, or one whose owner is wider
than its entry, is refused "host copy not pinned", REFUSED, and stays on the
host. A host expert served in place from the loader's `SYCL_Host` chunk under
`-lm none` is the second kind: its owner is the whole chunk. The first refusal
is "Mapped experts do not stage" under "Today's code" ("Pre-allocate up front,
reclaim lazily"). The second refusal stays a refusal: such an owner is not a
mapping, so the 2026-11-28 amendment does not cover it.
Today an admit also retires the host copy it moved from, so a later evict has to
copy the bytes back; the lazy-reclaim plan will keep that copy as a RECLAIMABLE
host entry so the evict writes nothing ("Write-back of clean weights on a named
move's evict" under "Today's code" in "Pre-allocate up front, reclaim lazily").

An evict is the loan's move under the named move's rules. The preparation mints
pinned host storage for the tensor's bytes per expert, and the loan's cache body
(`unified_cache::loan_expert_triplet`) copies those bytes from offset 0 of the
device entry and retires the entry. Its refusals are the loan's. REFUSED:
"host storage not pinned", "not resident", "not on device", "layout",
"shared storage" (a view into a bulk tensor's one allocation),
"device entry size", "host storage too small" and "host entry exists" (a live
entry under one of the host ids, another owner's, which the evict never
replaces). BUSY: "storage still referenced", "host entry retiring" (the retired
host entry a recent admit leaves until the deferred-free pass reaps it) and an
exhausted pinned pool. Each extra then drops its views of the withdrawn device
entry and remembers the host copy, as a loan's extras do. Every drop and
remember moves the tensor's storage generation, so a decode direct route that
served the block from a full-coverage table decides again and never serves it
from the old table, which names retired storage. The plan then places the expert
on the host, so a CPU job serves it, and that job takes the host record's copy
event as an input, so it never reads the pinned copy before the copy lands. An
evicted triplet comes back only through a later admit: it is in no ledger, so
the refill never re-admits it.

Today an evict's device bytes come back only when `finalize_retired_entries_locked`
reaps the entries it retired. A named move waits for nothing: the views it
dropped stay leased until the device queue passes a barrier, the background
worker then releases them, and a later deferred-free pass erases the entries and
returns their room to the WEIGHT zone. So an admit in the same call never gets
an evict's room: in a full zone the admit is BUSY "WEIGHT zone full" beside the
evict that moved, and moves at a later boundary, after the pass. That pass is the
eager reap of "Pre-allocate up front, reclaim lazily"; under the design the admit's
own `zone_alloc` miss, at a later boundary, reclaims the evict's entries once their
last command is complete, read without a wait, and no pass has to run first. The
same-call BUSY stays: the evict's views are leased until the device queue passes
its barrier, so no reclaim can take those rooms in the call that made them.

**An expert move's retires stay out of the eviction latch.** The cache's latch (`has_evictions_`) is set by the reap
of an entry the cache evicts, and it turns off graph replay and persistent TG until the next model load, to guard
pointers that nothing then replays. Two retires are left out of it. A named evict's device entries carry
`retired_by_expert_move`, which the loan body sets on each as it retires them and a restore clears; their reap leaves
the latch alone. A host copy never needed the mark: the latch is set only for a device entry that is not host
resident. The exemption is sound for four reasons, and it holds only while all four do:
- Every recording that may bake a moved expert's pointer is dropped before it replays. The move publishes its plan
  through the swap, and that publication bumps the exec-graph epoch. Each context compares the epoch at its next graph
  compute (`optional_layout_epoch`) and, when it differs, drops its whole-graph recording (`exec_graph`), its valid
  MoE segments and its block graphs. Those are the recordings that can name an expert's address.
- The keyed decode slots survive that bump, and they hold no expert's address. A keyed split records every
  `MUL_MAT_ID` as a direct boundary, outside its recorded segments, and that node resolves its experts at each call.
  "Every recording that may bake a pointer is dropped" is true only because of this: the slots the check leaves
  alone cannot bake one.
- Persistent TG never holds an expert's pointer. It refuses every graph with a `MUL_MAT_ID`, so it re-resolves nothing
  of an expert's between tokens.
- The reap does not run before the bump. The retired entries' leases go to the transaction, which drops them only
  after the publication that won its swap, so the deferred-free pass cannot erase an entry a recorded graph still
  names. A move whose publication does not run (a lost swap, an exception) sets the latch itself
  (`ggml_sycl_expert_move_latch_guard`), so the exemption is never unearned.
The mark is per retire, not per kind of entry: a pressure eviction, a drop or an async evict of an expert's device
entry outside a move still latches, which `test_expert_moves_leave_the_eviction_latch_clear` holds as its control.

**A kept room a zone miss takes stays out of the latch too.** The miss releases the room's owner
(`release_retired_room_owners`) and bumps the cache generation, so a stale handle resolves to null, but it does not
set `has_evictions_`; the finalize or the stage that later erases the entry, which then holds nothing
(`allocation_released_via_owner`), does not set it either. The latch would turn replay and persistent TG off for the
whole process at the first miss, for no pointer anything can still replay:
- A room is listed only when nothing holds its entry (in-use count zero), and a lease taken later goes through a
  revive, which takes the room back first. A recording that names the entry's block holds its lease, so it keeps the
  block off the list.
- A holder of the block's owner besides the record (a fill's copy record the retained store has not dropped yet)
  makes the miss skip that room: the pick takes a record only when the record holds the sole reference.
- The miss runs only outside graph compute's host call (the compute flag and the in-flight count), and it takes a
  room only once the fill's last write reads complete, with no wait. A reader that holds its entry until its kernel's
  event (`retired_room_record`'s rule) is not in flight when the room goes back. Three reads are outside that rule,
  and `retired_room_record` names them: a graph compute's read through a pointer it resolved with no lease, whose
  kernels can outlive the host call the gate covers; `ggml_sycl_retain_expert_entry_leases_until_event`, on a default
  path (the hybrid dispatch of `ggml_sycl_mul_mat_id`, which decode reaches with no opt-in, calls it), which
  re-resolves each lease after the kernels are queued and retains only those that resolve; and
  `ggml_sycl_get_data_ptr_slow`'s unified-cache arm, which keeps a pointer it took through `lookup()` with no lease.
  No production caller keeps a room yet; each must be ordered against the miss before one does.
- A teardown releases its listed rooms after its device drain, when no model is left to replay.
A miss that takes a kept room leaves the latch clear, and the finalize's release of a default retire still sets it,
which `lazy_miss_leaves_the_eviction_latch` holds as its control.

A move to the device needs a card the published plan uses. A publication gives a
card's cache the plan only while the plan places something there (an entry, a
layer, the KV or a layer block) and leaves every other card's cache without one,
and a copy to a card whose cache holds no plan is refused "plan not coherent",
BUSY, until a plan uses the card again. In a model's plan a card that runs a
block holds that block's dense weights, so evicts there never take the card out
of the plan. A card that holds nothing of the model but experts would leave the
plan with its last evict, and no admit could bring those experts back.

An expert's size is a fact of its tensor, never of a cache entry: the
transaction reads the tensor's bytes per expert (`nb[2]`), its type and its
width, and hands the three to the cache. The device copy is minted from the
WEIGHT zone through `ggml_sycl_device_expert_alloc` at the size direct
staging gives the member, `expert_triplet_member_bytes()`, never at the host
copy's size. A member's staged size is `staged_expert_bytes()`, for AOS
`aos_staged_weight_bytes(type, ncols, nb[2])`: a quantized weight gets a tail
that completes its last row to a multiple of `MATRIX_ROW_PADDING` columns,
which the quantized kernels may read. The size is asked of the layout, so a
layout that stages another way adds its own case in one place. The slot is
`expert_triplet_slot_bytes()` (`expert-slot.hpp`): the largest of the three
members' staged sizes, rounded to the TLSF grain. Every member of a triplet
that has a slot takes it, at the load, at a refill and at an admit, and the
planner charges it for each member. Members of one triplet need not stage
alike (a 640-column AOS down projection carries a tail its gate and up do
not), and the load stages each tensor's experts as one run, so a swap that
minted each member at its own size would split freed runs of the other size
and leave holes a few grains short of any member; at one size per triplet any
freed member's block holds any member. A triplet has a slot only where it is
nearly free: the padding, three slots less the members' grain-rounded sizes,
is at most 1/128 of those sizes. A triplet whose members differ by quant type
(a Q4_K gate and up beside a Q5_K down) would pad by 14% or more, so each of
its members keeps its own staged size everywhere, and the swap can still
fragment such a zone (a gate split from a freed down-sized block). Every
planner pass that re-lays out experts re-charges the triplets after it (the
single-device PP gate/up preparation, the triplet pack, the I8 down and gate/up
upgrades of a single-device plan, the I8 down upgrade of a multi-device plan,
and the multi-device layout passes; `placement_entries_recharge_expert_slots_on`): a
member moved into AOS is charged the slot its triplet now has, a triplet that
lost its slot charges its AOS members their own staged sizes again, and the
device totals move by each change. The charge resolves a triplet as the plan's
index does, each role's first entry, so a role planned twice is charged the slot
the load looks up. The load resolves the later entry by name too and stages it
as its member: a repeat with its member's layout and device is charged what the
load stages, and one in another layout or on another device is a known gap the
planner warns for (`placement_entries_repeats_off_their_member`). The
materialization reorder that follows the last charge keeps entries of one role
in plan order (a stable sort on the role alone), so the index's first entry is
still the one charged. The load stages each member at that size: a tensor whose
experts' triplets have a slot past their staged bytes is not bulk-staged, since
the bulk copy has one stride, and is staged expert by expert, so the loan's
selection reads it as not bulk and its experts can be lent
(`moe_loan_tensor_bulk_staged`); a DPAS promotion that rolls back restores an
AOS base at its triplet's slot. A host copy may be longer than the expert when
another writer padded it; a loan or an evict copies only the expert's bytes, so
the host copies they make hold exactly `nb[2]` and a padded device entry's tail
stays on the card. The copy moves exactly `nb[2]` bytes from the host copy's
offset 0 and never reads past them, so an expert that goes to the host and back
does not grow. A host copy shorter than `nb[2]` is refused "host copy size",
REFUSED. The cache requires the device size to equal
`expert_triplet_member_bytes()` and to be at least `nb[2]`. The tail is
zero-filled behind the copy on the same queue, the device entry is published
behind the fill, and the extra's record covers `nb[2]` bytes, as direct
staging's does, while the entry holds its whole allocation. The admit gives back
the whole host entry, all of its zone bytes. A Q4_0 expert 640 columns wide
gains 216 bytes. The first graph after the publish serves the admitted expert
from the card. The selected-ids pointer table (`ggml_sycl_update_moe_ptr_table`)
is built only outside graph recording: each of its callers checks the flag or
runs before a recording starts. It orders its upload behind the entry's ready
event on the context's in-order stream, so nothing waits on the host, and that
graph queues behind at most the admitted triplets' copy and fill. The decode
direct route (`ggml_sycl_moe_decode_direct_table`) keeps its decision per
storage generation, and the admit's device records bump the tensor's generation,
so the route decides again and serves a block the admit completed from its
full-coverage table. Outside recording, that table's upload
(`ggml_sycl_upload_moe_transient_ptr_table`) chains each slot's ready event in
the same way. The publish bumps the exec-graph epoch, so the first graph after
it is recorded again, and a recorded command cannot depend on an event outside
the graph: while a graph records, the direct route's upload chains no ready
event; it asks each slot's event for its status and refuses the table while a
slot's copy is still in flight.

The event-chained hybrid decode route's per-tensor record
(`ggml_sycl_moe_hybrid_decode_record_current`) is kept per storage generation
too, but a generation that only expert moves advanced does not rebuild it over
every expert. Every generation move goes through the extra's
`note_moe_storage_change()`, which also logs the expert it changed in a bounded
per-weight change log (`moe_storage_change_log`, 64 entries; an expert move
writes two or three notes per tensor, so about 21 to 32 moves; a cleared store
or a rewrite of the weight logs every expert). On such a
miss the lookup patches a copy of the held record over the experts the log names
since the held decision (`ggml_sycl_moe_hybrid_decode_record_patch`): it
resolves those alone, each takes its slot from the build's own slot rule, so a
moved expert runs where its data now is, and the copy gets a host-pinned table
of its own, because a table copy still on the queue reads the held table when it
runs. The replaced slots' leases and the held table are kept until the queue
passes a barrier behind the copy's publication (`retain_handles_until_event`);
nothing waits on the host. An expert move rewrites the placement plan without
moving the replan epoch, so the patch first asks the plan again through the
build's own plan rule
(`ggml_sycl_moe_hybrid_decode_record_plan_refusal`). A log that no longer
holds every move, a replan, another selected-row count, a plan that now
refuses the record or names the other all-host mode, a moved expert at or before
the one whose layouts gave the record its layout (the build's layout scan could
stop elsewhere), a moved expert that no longer fits the record (another layout,
a device expert in an all-host record, no host expert left), the build's frame
rule refusing the record (`ggml_sycl_moe_hybrid_decode_record_frame_refusal`:
more than one routable card, a tensor the MMID direct route runs), or a later
model's route-count table in the device's place builds the record again over
every expert. A level-2 `GGML_SYCL_MOE_HYBRID_RECORD_TRACE` line names the rule
that declined a patch. A patch or build that the expert storage moved under is
not served: the patch declines, the build ends as a retry, and the record's
leases wait for the queue as a replaced record's do. The check is defensive:
nothing in the lookup's own resolves or allocations moves the generation (an
expert move runs in a transaction that refuses while a graph computes, and
both resolves pass `allow_materialize=false`). It guards against an expert
move on another thread that overlaps the lookup: the graph-compute flag is one
process-wide flag, so a transaction that passed its check just before a graph
set it, or ran while another context's graph had cleared it, can overlap.
An expert loan's or evict's view drop
(`ggml_sycl_drop_lent_expert_views`) does not drop the record: it withdraws,
from a copy it publishes in the record's place, only the slots that lease the
entry it retired, retains their leases with the other views it drops, and notes
each of those experts, so the lookup after the move patches them. Until then the
copy is never served: its table still names the retired weight.

The named move bounds memory as follows. An evict mints its pinned host copy
before it retires the device copy, and mints it without growing the pinned host
WEIGHT zone (`ggml_sycl_host_expert_alloc_no_growth`): a decode boundary must not
take host memory the plan did not size. So a boundary evicts only as many
triplets as the zone has free room for; the rest are BUSY "host pinned pool
exhausted". A loan's host copy keeps the growing mint.
The admit returns each admitted triplet's pinned
host copy once that copy's last lease drains, so the experts' host pinned use
stays within the triplets not on the card times the triplet size. It mints its
device copies before it frees anything, so a boundary admits only as many
triplets as the WEIGHT zone has room for. A triplet the zone cannot hold is
refused "WEIGHT zone full", BUSY, after giving back what its other members
minted, and the plan the transaction publishes leaves it on the host; when no
triplet fits, nothing is published. The caller retries at a later boundary.
Planned headroom in the zone is the planner's job, not the transaction's.

Every copy a move publishes belongs to the models that owned the entry it
replaces. A model load's end tags what the load staged with its owners
(`owner_mask`, `owner_tagged`), and a moved copy is tagged by inheriting its
source's owners and tag. A model teardown never reclaims an untagged entry, so a
copy published after the load would otherwise outlive its model in the WEIGHT
zone or the pinned host zone. One helper, `inherit_entry_ownership`, copies the
owners and the tag, and copies the source's pending load only when the copy's
own stamp left none: a copy made outside any load takes the pending load, so
that load's end tags it, while a mover inside a load keeps that load's stamp,
since that load published the copy. An admit's or a refill's device entry
takes them from the host copy it withdraws, under the locks that re-check that
copy; a loan's or an evict's host copy takes them from the device entry the
loan retired, which the loan holds in place until its registrations return
(`register_host_expert_owned`'s `moved_from`). A registration whose
`moved_from` entry is gone refuses, with one WARN naming the key, before it
changes anything, so the loan's rollback puts the device entries back rather
than publish a copy no model owns.

**The swap driver** (`GGML_SYCL_MOE_SWAP=1`, opt-in) is the named move's one
production caller. At each synchronize after a graph, behind the refill, it asks
the swap policy (`moe-swap-policy.hpp`) which resident triplet of a block leaves
for which host triplet, from the route counters, and sends the answer through the
named move (`moe-swap-driver.hpp` holds the rules, as a pure function of what the
caller reads). One boundary sends one transaction at most: the evicts, and at the
next boundary their admits, since today an evict's device room comes back only when a
deferred-free pass reaps the entries it retired (the eager reap listed under "Pre-allocate
up front, reclaim lazily"; under the design the admit's own miss reclaims that room, with
no deferred-free pass first, and the admits still wait for the next boundary). The evict
batch is trimmed to
the room the host zone can hand out without growing
(`unified_cache::host_zone_no_growth_room`, read without a wait), the same figure
the evict's mint is refused past. The driver waits for nothing and holds no lock
across the policy step. On entry it checks once that no graph computes on any
device and none is in flight; the named move checks again only on its own entry.
Once two graph computes have overlapped, a latch nothing clears
(`g_sycl_graph_multithreaded`) turns every later boundary off. Its state is one
instance per device, keyed on the route table it reads, since that table is one
per device and shared by every context on the card. A transaction that throws
leaves its batch unsettled in that state, and the next boundary with no loans
outstanding settles each move from the plan the move published before it
rethrew; a loan's publication shows lent triplets off the card, so a boundary
with loans outstanding settles nothing.

A round is not free. Each accepted transaction publishes a plan, and a published
plan bumps the exec-graph epoch. A context reads the epoch at its next graph
compute and clears what it recorded only while it holds a whole-graph recording,
valid one-slot segments (a prompt records those) or block graphs. That clear also
retires the keyed decode slots, and each keyed split then runs direct once and
records once before it replays again. A keyed decode sets none of the three
again, so the first transaction after a prompt can cost that re-record, and the
later transactions of the same decode clear nothing: their keyed slots keep
replaying. That is sound because a keyed split keeps every `MUL_MAT_ID` out of
its recorded segments, and the direct node resolves its experts at each call.
That is the mechanism read from the code; no measured figure exists yet. The
second `[MOE-SWAP]` summary line puts the accepted transactions, evicts and
admits apart, beside the decode graphs they ran among, and the policy's margin
and decay are what keep rounds rare once the routing settles.

**Gates.** Three gates keep the rule enforceable.

- A staged slot has one consumer, the batched prompt executor, which reads it
  through the phase's `find()` after `window_begin` staged its window. The
  `STAGED_RING` resolver route returns CLAIMED for every staged entry, which the
  tally counts as a handoff when the executor takes the weight. No other
  path leads from a host-resident entry to the device.
  `tests/test-sycl-staged-ring-route-source.py` pins the route's single writer.
  `tests/test-sycl-moe-stream-enqueue-source.py` guards the copy path.

- Nothing allocates outside the unified cache. The ring's slots come only from
  the unified cache allocation calls named above, and the alloc-zone contract in
  § 3 of the canonical contract gates them.

- The `[MOE-EXEC]` log formats are pinned. The per-change layer line, the
  level-1 trace format and the teardown summary line each have one format
  string, and `tests/test-sycl-moe-exec-knobs-source.py` counts exactly one
  occurrence of each. The teardown summary is one line, printed by
  `ggml_sycl_moe_exec_log_report` at backend free.

The end-to-end numbers are in
[sycl-perf-baselines.md](sycl-perf-baselines.md): the "Record at 671279356"
subsection gives the window ring's measured prefill and decode, and the
"Attribution at 3eb28b301" subsection says where the remaining prefill time
goes. They are not restated here.

### Layout follows residency (owner ruling, 2026-08-16 — do not drift)

The companion rule to placement-decides-executor: **wherever a weight lives, it
is materialized in the optimal memory layout for the processor that executes on
it** — per device, not globally. Weights resident in B50 VRAM are arranged in
the optimal format for the B50's kernels; B70-resident weights in the optimal
format for the B70 (the two cards' capabilities differ — tile shapes, XMX
generation — so "optimal" is a per-device answer); host-pinned weights that the
CPU runs are arranged in the CPU's optimal format (AOS today, per the measured
CPU-AOS numbers above).

Three consequences, all enforceable:

- **The route layout follows the materialized layout, never the reverse.** A
  dispatch must consume what the cache actually materialized (or trigger the
  staging that re-materializes it) — it must never *advertise* a layout and then
  read differently-arranged bytes through it. The 2026-08-16 MMID NaN family
  (`llama.cpp-mn70`/`zoly`/`nkfc`) was exactly this drift: routes advertising
  SOA over AOS bytes with nothing reconciling them.
- **A layout may only be advertised if an executor kernel exists for that
  (type, layout) on that device** — the producer rule in `llama.cpp-nkfc`,
  anchored on the launcher roster.
- **"Fall back to AOS" is a correctness stopgap, not the design.** Where a
  type's optimal layout on a device has no matching indexed kernel yet (e.g.
  q6_K SOA/coalesced MMID today), the short-term fix is consistent AOS
  (materialization, advertisement, and kernel all agreeing); the design-conformant
  endgame is materializing the optimal layout *and* providing its kernel, the
  way MXFP4 already has layout-aware `_id` launchers. Track the gap; don't
  let the stopgap quietly become the architecture.

## The one allocation entry point

All runtime/scratch/staging/KV/compute allocation goes through a single
function:

```cpp
// ggml/src/ggml-sycl/unified-cache.hpp
mem_handle unified_allocate(const alloc_request & req);   // <-- use this

struct alloc_request {
    sycl::queue * queue  = nullptr;
    int           device = -1;
    size_t        size   = 0;
    bool          suppress_failure_log = false;
    alloc_intent  intent;                 // role/category/tier hints for routing
};
```

The cache reads `req.intent`, selects a tier (`alloc_tier`: DEVICE_VRAM /
pinned host / …) and a VRAM zone (`vram_zone_id`: KV, WEIGHT, ONEDNN, RUNTIME,
SCRATCH), performs the allocation (arena/zone TLSF sub-allocation or a raw
`sycl::malloc` *inside the cache implementation*), and hands back a
`mem_handle`. The handle's destructor releases the allocation — callers never
call a free function for handle-owned memory.

Typical call site (the pattern you'll see across `binbcast.cpp`, `cpy.cpp`,
`dmmv.cpp`, `convert.cpp`, `compute-buffer-manager.cpp`, `set_rows.cpp`, …):

```cpp
ggml_sycl::alloc_request req{ &stream, device, bytes, false, intent };
ggml_sycl::mem_handle owner = ggml_sycl::unified_allocate(req);   // owns the memory
void * ptr = owner.resolve().ptr;                                  // transient view for this submit
// ... enqueue kernel using ptr, with `owner` kept alive until the work is done ...
// no free() — ~mem_handle reclaims through the cache
```

The older `unified_alloc(req, &alloc_handle)` / `unified_free(handle)` pair
(explicit `alloc_handle`, manual free) still exists and backs the same
machinery; `unified_allocate` is the smart-pointer front that most callers
should use. `alloc_handle::as_mem_handle()` bridges the two.

### oneDNN Graph allocations are a cache consumer too (llama.cpp-gwno)

The primitive-API scratchpad (`gemm.hpp`'s `scratchpad_mode::user` +
`get_scratchpad_mem()`) already routed through `unified_alloc()` into the
ONEDNN VRAM zone. Until llama.cpp-gwno, the **Graph API** did not: the
compiled SDPA partition's ~12 MiB scratch/intermediate was allocated by
oneDNN's own default SYCL allocator (`sycl::aligned_alloc_device`) on every
`dnnl::graph::sycl_interop::execute()` — a real `zeMemAllocDevice`/
`xe_vm_bind` round trip, invisible to the unified cache's own traces, firing
35x per ubatch on the B70 pp512 and blocking the dispatch thread ~2.7 ms each
time (S4 root cause, `llama.cpp-jmc5` comment `c-uxch`).

The fix builds the oneDNN engine (`ggml_backend_sycl_context::make_engine()`,
`common.hpp`) with a `dnnl::graph::allocator`
(`dnnl::graph::sycl_interop::make_allocator()` +
`make_engine_with_allocator()`). Since `dnnl::graph::engine` is literally
`dnnl::engine`, one engine object backs both the primitive API and the Graph
API, so this one change reaches both. The allocator's two C callbacks
(`ggml_sycl::onednn_graph_sycl_malloc/free`, `unified-cache.cpp`) have no
user-data slot to carry a `this` — the oneDNN C API doesn't offer one — so
they resolve the owning `unified_cache` themselves from the `sycl::device`
oneDNN hands back (`ggml_sycl_get_device_id_from_device()`) and forward to
`unified_cache::onednn_graph_scratch_alloc/free()`.

Those two methods serve requests from the **same ONEDNN zone** the
primitive-API pair already uses (`zone_alloc`/`zone_free` — host-side TLSF
suballocation, no device syscall) rather than a separate reservation.

The free path resolves to one of **three branches**, not two — getting this
down to two once already cost most of the win, and a second gap (TP) closed
it back to three:

1. **Zone-backed, TP not active — reclaim immediately, no completion-event
   check at all.** oneDNN hands the free callback a completion event, and the
   compiled partition's kernels may still be reading the buffer when the
   callback fires (it is called at submission, not at completion), so a first
   version of this allocator gated every `free()` (and every `alloc()`'s
   opportunistic drain) on `event.get_info<command_execution_status>()`. That
   call **blocks** rather than polls on a profiling-enabled queue (every
   backend compute queue is one when the queues carry profiling:
   `GGML_SYCL_QUEUE_PROFILING=1` or a requested profiling diagnostic; see
   `get_dma_queue()`'s comment in `unified-cache.hpp`) — and the event this allocator receives always comes
   from that same compute queue. The result was that every `free()` became a
   synchronous wait for that op's device completion, undoing most of the
   host-time win the allocator existed to deliver (measured: attention host
   stage stuck at 52 ms/ubatch instead of the expected drop). The fix removes
   the event check for this branch entirely and reclaims synchronously,
   justified by construction rather than by a host wait: the *only* consumer
   of a Graph-scratch buffer is a `dnnl::graph::sycl_interop::execute()` call
   built on `stream_dnnl(qptr)`, where `qptr == ctx.stream()` — the same
   in-order compute queue for every SDPA call, every layer, every ubatch. A
   later `zone_alloc()` handing the same block to a new `execute()` submits
   that execute's kernels on the identical queue, so the device enforces
   "finish reading the old contents before writing the new ones" via plain
   in-order submission order — the same guarantee an event wait would have
   bought, already free. Confirmed on hardware: attention host stage
   52 → 12.3 ms/ubatch, pp512 +15%.

2. **Zone-backed, TP active — defer via `enqueue_deferred_zone_free()`.** The
   branch above rests on one assumption: every consumer stays on
   `ctx.stream()`. `ggml_backend_sycl_context::stream()` (`common.hpp`)
   breaks that assumption under Tensor Parallelism — it returns the TP
   shared-context queue *ahead of* the unified-cache queue whenever TP is
   enabled for the device, so the queue `dnnl::graph::sycl_interop::execute()`
   actually submits on is not necessarily the queue this allocator's
   `malloc()` callback bound the engine to. Immediate reclaim would then be a
   real race, not a documented-but-safe one, so this branch fails closed
   instead: `ggml_sycl_get_tp_queue(device) != nullptr` routes to
   `enqueue_deferred_zone_free()` (the zone-suballocation analog of
   `retain_handles_until_event()` — that call takes a `mem_handle`, which a
   zone suballocation does not have; `enqueue_deferred_zone_free()` is the
   same primitive `reserve_onednn_scratch`'s own `defer_published_zone_release`
   already uses for exactly this "zone pointer, need an event-gated release"
   shape), gated on the real completion event (or a fresh barrier if none was
   supplied).

3. **DIRECT-fallback — always event-deferred, via
   `retain_handles_until_event()`.** If the zone has no room (an under-sized
   plan, or the arena not yet active), the allocator falls back to a real
   `mem_handle`-owned `unified_alloc()`. Unlike either zone branch above,
   immediate reuse here is *not* backed by the in-order-queue argument (a
   released DIRECT block goes back to the unified cache's general pool, not
   straight into this allocator's own reuse loop, so nothing pins its next
   consumer to the same queue as its last one) — correctness-preserving, but
   it reintroduces the round trip this change exists to avoid, so it is
   logged once, not per-call.

`unified_cache_get_planned_onednn_scratchpad_bytes()` adds a flat,
env-tunable floor (`GGML_SYCL_ONEDNN_GRAPH_ZONE_MB`) on top of the
primitive-API estimate at planning time, additive since both can be
resident at once — that with-floor getter is deliberately distinct from
`unified_cache_get_planned_onednn_scratchpad_bytes_stored()` (the bare
primitive-API-pair value with no floor added): `reserve_onednn_scratch`'s own
growth guard must compare against the stored form, or the floor silently
absorbs the pair's growth signal (every caller of either getter states in a
comment which one it wants). **Default 64 MiB** (superseded by
llama.cpp-0oxf: the default is now shape-derived, see the next section),
not the 512 MiB the allocator shipped with initially: that number was
sized for many buffers concurrently outstanding across a ubatch, which
was only ever true while branch 1 above deferred reclaim on the
completion event — once reclaim is immediate, at most ~1 buffer is
outstanding at a time in the common case (TP excepted, branch 2).
Measured high-water (`onednn_graph_scratch_high_water_bytes()`,
logged once at cache teardown, at `GGML_LOG_WARN` — `GGML_LOG_INFO` is
dropped at default verbosity in every tool, see CLAUDE.md's "llama-bench
traps" section, so nothing lower than WARN would reach a normal run's log at
all): 12.0 MB on a B70 gemma4 pp512 run, 3.0 MB on a two-model
`GGML_SYCL_STRICT_LEASES=1` run. The old 512 MiB default was not just
wasteful — it was a landing blocker: a second model's load-time zone-growth
request could exceed what the arena can grow into while the first model's
leases are still live, aborting VRAM-arena sizing on a run that passes on
master (which never needs this zone to grow at all). There is still no
cheap way to derive an exact per-model floor from this call site (that would
need the same structural (type, ne) classification zone-sizing.hpp already
does for the primitive-API pair, extended to a new consumer this change does
not attempt), so it stays a flat floor rather than a formula. Superseded by
llama.cpp-0oxf: the default is now shape-derived; see the next section.
`GGML_SYCL_ONEDNN_CACHE_ALLOCATOR=0` opts out of the whole allocator (back to
oneDNN's default, for A/B).

### The DIRECT path must be bounded, and the ONEDNN zone floor is now shape-derived (llama.cpp-0oxf)

The flat 64 MiB floor above was still too small for a real workload: at
n_kv up to 8192 (a long-prompt Mistral 7B Q4_0 `llama-bench` run), every
oneDNN SDPA `execute()` requests a ~144 MB Graph scratch — the zone's 256 MB
default holds ~152 MB of primitive-API pair, so the request never fits, and
**every single call** (32 layers × 16 ubatches × however many reps) takes
branch 3, the DIRECT fallback, not just an occasional under-sized one. That
turned a rare escape hatch into the steady-state path for that workload, and
exposed a bug branch 3's own reasoning had not accounted for: its release is
"always event-deferred, via `retain_handles_until_event()`" — onto the shared
background drain worker (`mem-handle.cpp`'s `retained_handle_drain_loop`,
a single detached thread that pops one retained-handle record, waits on its
event, and repeats). Under host CPU contention that worker starves. DIRECT
buffers pile up (each one's bytes stay counted as used by the unified cache
until the worker's wait completes and the `mem_handle` destructs), the next
`unified_alloc()` eventually fails, and the pre-0oxf code responded by
returning `nullptr` **silently** (`req.suppress_failure_log = true`) —
oneDNN then executed the compiled SDPA partition against an invalid scratch
pointer: a GPU page fault (`Engine memory CAT error class=ccs`), an engine
reset, then `UR_RESULT_ERROR_OUT_OF_RESOURCES` and a segfault. Reproduced and
bisected on a B50 under synthetic host load (20 busy loops): 3/3 faults on
the unmodified path, 0/3 with `GGML_SYCL_ONEDNN_GRAPH_ZONE_MB=256` raised
enough that the request fit the zone and branch 3 was never taken at all.

Two changes close this, and neither one alone would have been enough — a
bigger zone floor helps the common case but the DIRECT path still exists for
whatever a floor formula under-estimates, and a bounded DIRECT path with no
floor improvement would just abort sooner on exactly the workload this
ticket reproduced on:

- **The ONEDNN zone floor is now shape-derived**, not flat, and NOT
  context-alone — an earlier version of this fix anchored the floor to
  `n_ctx` in isolation, which the ticket's own follow-up measurement (comment
  c-xcop) showed was the wrong model: the same 144 MB request appeared at
  n_kv 2048, 4096 AND 8192 on Mistral 7B Q4_0's default ubatch, but a
  *smaller* request at a smaller ubatch and the *same* n_kv — meaning
  `n_ubatch` drives the size just as much as `n_ctx` does. Tracing
  `build_and_compile_sdpa()` (`fattn-onednn.cpp`) explains why: the
  intermediate f32 tensors oneDNN's fused SDPA partition must materialize
  carry `score_dims = {batch, H_q, ncols, ne11}` (or the 5-D GQA equivalent),
  where `ncols` is the per-call query-row count (`key.ncols = active_params.ne01`,
  i.e. the ubatch) and `ne11` is the per-call KV length
  (`key.ne11 = active_params.ne11`) — every distinct `(ncols, ne11, H_q, ...)`
  combination compiles its OWN partition via `sdpa_partition_cache`, and each
  can request its own scratch the first time it executes.
  `onednn_graph_scratch_zone_floor_bytes_swa()` now computes, per
  attention window class (through the pure
  `zone_onednn_graph_scratch_floor_bytes()`, `zone-sizing.cpp`),
  `floor = max(64 MiB, min(1.5 x max(n_head_ctx_max x n_ctx,
  n_head_swa_max x min(n_ctx, n_swa + n_ubatch)) x n_ubatch x
  sizeof(f32), direct_cap))`, except that a `direct_cap` of 0 (what
  `GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB=0` sets) means no cap: the floor is
  then `max(64 MiB, 1.5 x ...)`, the formula unbounded, not 64 MiB. Here
  the `1.5x` factor covers ~5 SDPA scratch buffers measured concurrently
  in flight even on an idle host (the quantity the zone must actually
  hold is the PEAK OUTSTANDING size across whichever of those shapes are
  alive at once, not one request in isolation, and across whichever
  attention CLASS demands more, not their sum — the two classes' compiled
  partitions are never both outstanding for the same request).
  `n_head_ctx_max`/`n_head_swa_max` (max query-head count across layers
  eligible for the oneDNN SDPA route, split into non-SWA vs SWA) are
  threaded in from `hparams.n_head(il)`/`hparams.is_swa(il)` at
  `llama_model_sycl_populate_inventory()` (`src/llama-model.cpp`) through
  the `ggml_sycl_tensor_inventory.n_head_ctx_max`/`n_head_swa_max` ABI
  fields (llama.cpp-o3a0, appended at the end of the struct so every
  existing zero-init call site stays correct; these replace the earlier
  single `n_head_max` field), `placement_kv_info::n_head_ctx_max`/
  `n_head_swa_max`, and `placement_plan::planner_n_head_ctx_max`/
  `planner_n_head_swa_max`, mirroring how `n_ubatch`/`n_ctx` already flow
  through those same three layers. "Eligible" replicates
  `ggml_sycl_flash_attn_ext_onednn_plan()`'s D-based gate and its refusal
  of an op with attention sinks (`fattn-onednn.cpp`) since
  `llama-model.cpp` cannot include that SYCL-only source directly. A KV
  slot counts as having sinks when the weight layer that executes it
  (`llama_model::layer_phys`, so a looped model's repeated slots read
  their core layer) carries a sinks vector (`attn_sinks`, GPT-OSS) or a
  sinks projection (`attn_sink_proj`, Inkling 2, which hands its
  attention a sinks tensor on every layer); such slots are left out of
  both per-class maxima, so a model whose every layer has sinks plans the
  64 MiB minimum. The two copies are kept in sync by
  `test-sycl-onednn-graph-floor-eligibility-source.py`. Fed by
  `unified_cache_publish_planned_onednn_graph_scratch_shape()`, which
  records `unified_cache_plan_onednn_graph_scratch_shape()`'s answer from
  the load's KV info and envelope: once before a single-device stage sizes
  the arena zones, and again from the same inputs at the "oneDNN
  scratchpad:" planning step (`populate_host_zone_sizing()`,
  `unified-cache.cpp`), so the zone a plan packs against is sized for the
  shape that plan records. Fit to five Mistral 7B Q4_0 (n_head_ctx_max=32,
  no SWA layers, so the ctx term equals the old flat formula exactly)
  measurements spanning two independent axes (48/192/768 MB at ubatch
  512 and n_ctx 512/2048/8192; 96/48 MB at n_ctx 2048 and ubatch
  256/128) — all five still match to the exact byte; a sixth gemma4
  point (n_head_swa_max=8) did not match the FLAT formula this replaced
  (predicted 192 MB, measured 24 MB), but was explained rather than
  anomalous: gemma4's oneDNN-served attention layers are sliding-window,
  so their real `ne11` is `min(n_ctx, n_swa + n_ubatch)`, not `n_ctx`
  and not `min(n_ctx, n_swa)` either — a ubatch of `n_ubatch` queries
  against an `n_swa`-key sliding window spans `n_swa + n_ubatch` keys in
  total (the first query looks `n_swa` keys back, the last one
  `n_ubatch` further along), and the oneDNN SDPA scratch scales with
  that whole span. llama.cpp-o3a0 closed the flat-formula gap first,
  using `min(n_ctx, n_swa)` (`n_swa` alone) — GPU-verified WRONG on the
  B50 (`GGML_SYCL_DEBUG=1` probe of gemma4 E4B's own SWA layers): at
  `n_ubatch=512` the measured Graph-scratch requests were
  24.00/12.00 MB (high-water 24.0 MB), and at `n_ubatch=256` they were
  9.00/6.00/3.00 MB (high-water 9.0 MB). Solving
  `1.5 x 8 x n_ubatch x K x 4 B` for `K` gives exactly
  `K = n_swa + n_ubatch` both times against gemma4's real `n_swa=512`
  (1024 = 512+512; 768 = 512+256) — which also resolves this section's
  own historical 24 MB measurement exactly
  (`1.5 x 8 x 512 x (512+512) x 4 B == 24 MB`). The formula now uses
  `min(n_ctx, n_swa + n_ubatch)` and takes the max across classes, so
  gemma4 (at its real `n_swa=512`, `n_ubatch=512`) computes 24 MiB raw,
  clamped to 64 MiB, matching the probe exactly — an 8x reduction in
  modeled demand vs. the flat formula's 192 MB (still 3x after the
  64 MiB clamp).
  `direct_cap` is the DIRECT Graph-scratch cap, the one the dispatcher
  halves to split each oneDNN attention execute, so a split execute holds
  no more Graph scratch than the cap, unless one query row alone exceeds
  half of it (the one-row case of the `GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB`
  row), and the floor (with a nonzero cap and no ZONE_MB override) never
  reserves more than the larger of the cap and the 64 MiB minimum (a cap
  below 64 MiB, a budget under 256 MiB, leaves the minimum). The cap is
  1 GiB until the first successful
  `ensure_planned_arena_zones()` and `min(1 GiB, a quarter of the budget
  snapshot that ensure stores)` after it
  (`GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB` overrides both). A load beside an
  announced draft that does not fit holds the cap lower (see "A target's plan
  leaves room for the draft it starts with", llama.cpp-ufix). The snapshot
  does not rise while the arena is kept: an ensure whose zones already
  hold the plan, and one that keeps a short ONEDNN zone (next paragraph),
  store the lower of the snapshot held and the budget now (0 is unset),
  and only a rebuild stores the budget now, above or below the one held.
  Within one model's load the budget only falls anyway: its first sizing
  at the real shape runs before weights load, when the budget is largest.
  Across tenants of one cache it could rise, when another model on the
  device releases memory; a snapshot that followed it would raise the cap
  (while a quarter of the snapshot is below 1 GiB) and, for a shape whose
  formula exceeded the old cap, the floor of a zone that already serves
  that shape together with the DIRECT path, and so ask for a rebuild the
  shape does not need.

  **A kept ONEDNN zone.** The Graph floor is a reservation, not a
  requirement: what the zone cannot hold of it is served on the DIRECT
  path under the cap, and a runtime context whose Graph scratch does not
  fit outside the arena is refused by name at the context. So when
  `ensure_planned_arena_zones()` needs a rebuild that something live
  blocks, and the ONEDNN zone is the only zone short while it still holds
  the primitive-API pair (the larger of the pair planned and the pair
  already held in it, which has no DIRECT fallback), it keeps the zones as
  they are instead of refusing the load. It stores a zone plan whose Graph
  floor is what the zone holds beyond that pair, so the pair bound over
  the stored plan still admits the pair and the Graph room the context
  check reads is the zone's real room, and it logs one `[VRAM-ARENA]
  device N keeps its ONEDNN zone of ...` WARN per load and device (at
  every keep for a caller outside a staged load), naming the planned
  floor, the zone kept and the Graph room left. The plan's `[SYCL-PLAN]
  oneDNN Graph-scratch zone floor:` line and the DIRECT-failure ERROR still
  print the formula floor, and append `; the ONEDNN zone's stored plan
  holds only <X> MB of it as Graph room` whenever the stored plan holds
  less than that, read as the plan stands when the line prints (on a
  multi-device plan the zones are ensured after the floor line). A
  rebuild, which gives the load its whole floor, is preferred to a keep:
  when the arena's only holder is a PP MoE ring that a freed context left
  behind, the load stage's entry first releases the ring and asks again,
  and a short zone is kept only once that last resort is spent (the ring
  released with something else still holding, or the ring kept because a
  prefill's claim on a slot is held).
  A SCRATCH or RUNTIME shortfall, or an ONEDNN zone below the pair, is
  still the `REBUILD_HELD` refusal that names the holders. The zone plan a
  keep or the sufficient path stores is a description (the pair plan and
  the Graph floor) and moves no memory, so it is one more group of the
  terms a failed load puts back (`LOAD_PUBLISHED_GROUP_ZONE_PLAN`): while
  the stored plan still holds what the load left, the restore stores
  `zone_onednn_plan_keep_short(prior, prior, capacity now, held pair now)`
  on the device's cache under its zone-plan mutex, which is the prior plan
  exactly while the zone still holds it, and a smaller Graph floor when the
  zone was rebuilt smaller or a pair was reserved under the failed load's
  wider bound in between. A failed load therefore leaves the live model the
  Graph room it had. A live model's pair reserve whose zone ensure runs
  between the load's two passes stores outside the load's window, so the
  record notes its plan as another publisher's prior: a refused load's
  put-back is still sound (the floor is clamped to the zone as it is), but
  it keeps that reserved pair. The cap snapshot is not put back: it
  describes the arena as it stands, and a failed load that rebuilt the
  arena leaves the rebuilt arena in place, so the snapshot stored at that
  rebuild is the one that arena's cap is derived from.

  **Where the zone plan lives.** The plan is a member of the `unified_cache`
  that owns the zone (`unified_cache::onednn_zone_plan_`, under that cache's
  own `onednn_zone_plan_mutex_`, a leaf: each accessor takes it alone and
  takes nothing under it, so it may be taken under any lock), never a
  per-device store. The pair reserve, its refusal and the DIRECT-failure
  ERROR read their own cache's plan; the pair-bound and Graph-room accessors
  read the plan of the cache whose capacity they read; the published-terms
  snapshot and the plan's floor line, which hold only a device id, read the
  plan of that device's existing cache (none is created for them), and a
  failed load's restore puts the plan back on that cache, clamped to that
  cache's own zone. A per-device store let a second cache on one device, an
  arena reserved by hand in a test, be judged by the plan the device's own
  cache stored: its 8 MiB zone got a pair bound of 0 and every pair was
  refused. A cache whose zone `ensure_planned_arena_zones()` never sized
  holds the default plan (all figures zero), and a pair in that zone is
  bounded by the zone's capacity alone: nothing planned a Graph floor into
  it, and a Graph scratch the pair leaves no room for takes the DIRECT path
  under its cap.

  ⚠️ **This gemma4 example describes the formula's behavior for the
  `n_ctx` it is actually given at PLANNING time, which is NOT today's
  real runtime context by default.** The floor is computed once, at
  MODEL LOAD (`populate_host_zone_sizing()`), from
  `plan.planner_n_ctx = kv_info.n_ctx`; at that point `kv_info.n_ctx` is
  `llama_model_sycl_populate_inventory()`'s conservative
  `inventory.n_ctx = inventory.n_ubatch` default (both 512) -- not
  `-c 8192` or whatever a caller eventually requests. The placement
  envelope carries its own `n_ctx` field, but it is set to 0 at load
  (`llama_model_sycl_make_placement_envelope()`) and its only reader
  anywhere is a diagnostic log line
  (`compute_placement_plan()`'s "[PLACEMENT] envelope..." print) --
  unlike `n_ubatch`, which the envelope DOES feed into
  `planner_n_ubatch` when set (`envelope->n_ubatch`, a separate field),
  nothing today threads a real `n_ctx` into `planner_n_ctx` at all.
  `ggml_backend_sycl_set_runtime_context()` later updates
  `planner_n_ctx` and KV/VRAM accounting for the real context, but does
  NOT call `unified_cache_set_planned_onednn_graph_scratch_shape()`
  again, so the ONEDNN Graph-scratch shape (and this floor) stays frozen
  at its load-time value regardless. So the SWA window term only
  actually narrows (`n_swa + n_ubatch < n_ctx`) once the Graph-scratch
  shape is re-planned against the real context, which no code path
  does today --
  the 24 MiB/192 MiB comparison above is the formula's behavior at
  whatever `n_ctx` it is given, not what a default run computes today.
  Re-planning the Graph-scratch shape on a runtime context change is
  tracked separately (llama.cpp-fkpg); the `[SYCL-PLAN]` floor log line
  below prints the `n_ctx` it actually used, which is what makes this
  gap visible in a real log -- provided the run captures `GGML_LOG_INFO`
  output at all, which is dropped at default verbosity in every tool
  (`-v` on `llama-bench`, or a raised verbosity threshold elsewhere).
  `GGML_SYCL_ONEDNN_GRAPH_ZONE_MB` still always
  overrides the formula, unchanged from before. The planned zone (pair +
  floor) is further clamped to 25% of the device's available budget —
  floored at the primitive-API pair's own bare requirement, since that pair
  has no DIRECT-path fallback of its own and clamping below its needs would
  starve the GEMM path rather than just the Graph-scratch floor — logging a
  `[VRAM-ARENA]` `GGML_LOG_WARN` naming the shortfall once if this triggers;
  the DIRECT path (next bullet) absorbs whatever the clamp removes. The
  per-request debug print in `onednn_graph_scratch_alloc()`
  (`GGML_SYCL_DEBUG`) is now gated on "differs from the last size printed"
  rather than a first-64 count, so a long run correlating shapes against
  sizes never goes silent partway through. **Deliberate deviation from the
  fix spec's literal "debug print of every request size" wording:**
  printing truly per-call would flood the log for a
  workload that repeats one shape thousands of times (every ubatch at a
  stable KV length, across `-r N` benchmark reps), while the shape space
  this print actually needs to surface is small — one entry per distinct
  compiled-partition shape, not per call — so "per distinct size" is a
  deliberate, documented substitution for "per request", not an oversight.
- ⚠️ **The zone floor above cannot actually reach the DIRECT path's steady
  state, and this is not a bug to fix in the floor** — it is a fact about
  when the arena is built. Verification found that at `-p 8192 -ub 512` on
  Mistral Q4_0, requests still took the DIRECT path (`did NOT fit the ONEDNN
  zone`) despite the shape-derived floor, because the arena (and its ONEDNN
  zone) is sized at MODEL LOAD, where `n_ctx` is still the conservative `512`
  default — the real runtime `n_ctx` (from `llama_context` creation) arrives
  much later, and nothing re-plans the zone at that point.
  `arena_reserve()`'s own body proves why not: its `if (arena_base_) { ...;
  return true; }` branch, taken on every call once the arena already exists,
  ignores the `scratch_bytes`/`onednn_bytes`/`runtime_bytes` arguments it is
  passed entirely — it only calls `zone_reclaim()` on the KV/RUNTIME zones so
  a new context's allocations can reuse existing physical capacity. There is
  no path in this design that grows an existing zone. (KV does not have this
  problem for an unrelated reason: it is not a small fixed-size zone sized by
  a formula the way ONEDNN/SCRATCH/RUNTIME are — it draws from whatever
  headroom the arena's construction already set aside, so a different
  context's real KV need is satisfied by fresh suballocation into that same
  pre-existing space.) The only alternative — destroying and rebuilding the
  whole arena once the real `n_ctx` is known — is refused by
  `ensure_planned_arena_zones()`'s own live-allocation check the moment any
  weight is resident, which by runtime context creation time it always is.
  So for any model whose real `n_ctx`/`n_ubatch` shape needs more than the
  load-time floor provisioned, EVERY oneDNN SDPA call of that shape takes the
  DIRECT path — not an occasional one — making the path below's efficiency,
  not just its safety, load-bearing.
- **The DIRECT path itself is now bounded, REUSES freed buffers, and fails
  loudly instead of silently.** Given the previous bullet, a background
  wait-for-a-generic-drain-worker design (this fix's first iteration) just
  means repeatedly paying a `zeMemAllocDevice` round trip for buffers of the
  identical size, every single call. `onednn_graph_scratch_free()`'s DIRECT
  branch instead PARKS a freed buffer in a size-bucketed reuse pool
  (`onednn_graph_scratch_reuse_pool_`: `size -> {mem_handle, release event}`
  entries) instead of handing it to the shared background drain worker via
  `retain_handles_until_event()`, and `onednn_graph_scratch_alloc()` checks
  that pool for an entry of the EXACT requested size before ever falling to
  a fresh `unified_alloc()`. Which entries qualify depends on the queues.
  When the request and the entry's previous consumer are both on the cache's
  in-order queue and TP is inactive (the default), an entry qualifies while
  its release is still in flight (see the in-order reuse bullet below,
  llama.cpp-jwjz). Under TP, or for any other pairing of queues, only a
  completion-confirmed entry qualifies (see the completion-flag bullet below
  for what "confirmed" means). This serves the common
  case for free: SDPA calls of a fixed `(n_head, ncols, ne11)` shape repeat
  across `-r N` benchmark reps and across decode steps at a stable KV length.
  A pooled-but-idle entry's bytes stay charged against
  `onednn_graph_scratch_direct_outstanding_bytes_` (a SEPARATE ledger from
  the zone/DIRECT maps used for the high-water stat above, because those
  clear the moment `onednn_graph_scratch_free()` is *called*, whether or not
  the memory is actually released at all — under this redesign it may now
  live in the pool indefinitely) — it is still real resident VRAM, just idle
  — so the pool cannot grow without limit alongside fresh allocations; it
  competes with them for the same `GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB`
  headroom (default: min(1 GiB, 25% of `available_budget()` snapshotted the
  last time this device's arena was successfully planned — a snapshot, not a
  live read, so the cap does not shrink out from under the allocator as the
  arena's own zones consume the budget it was planned against). A request
  that cannot be served from the pool and would exceed the cap evicts (a REAL
  release, destructing the owned `mem_handle`) completed pool entries — of
  any size, including the requested size's own bucket (a same-size entry that
  is complete but fails this request's alignment is exactly the kind of entry
  this sweep can evict — bucket iteration order is otherwise unspecified),
  stopping as soon as it fits — preserving as much of the pool as possible —
  and waits (bounded, dropping its own mutex so `onednn_graph_scratch_free()`
  — potentially called from a different thread — can keep parking newly-freed
  entries this wait might evict on its very next poll) for an in-flight entry
  to complete if none are immediately evictable. A single request larger
  than the whole cap by itself is a separate early-out: the eviction sweep
  above still runs (a real release of anything it can evict), but the
  bounded wait is skipped entirely — logged once — since no amount of
  waiting could ever make it fit, and the allocation is then attempted
  directly, same as after a timed-out wait. If the wait times out, the
  allocator proceeds anyway rather than refusing a possibly one-off spike
  pre-emptively; `unified_alloc()` below is still checked. If that allocation
  genuinely fails even after one drain-and-retry, the allocator now logs the
  sizes (request, outstanding, cap, prior waits, zone capacity/used/floor)
  and `GGML_ABORT`s — it no longer returns a null scratch pointer to oneDNN
  under any circumstance. `onednn_graph_scratch_direct_wait_count()` and
  `onednn_graph_scratch_pool_hit_count()` report how often a run actually had
  to wait, and how often it was served from the pool instead, respectively.
- **The oneDNN SDPA execute is chunked to half the cap (llama.cpp-jwjz).**
  One SDPA execute asks for `H_q x rows x n_kv x 6` bytes of Graph scratch,
  1536 MB on Mistral at ubatch 2048 and n_kv 4096. That is above the 1 GiB
  cap, so it took the oversized early-out above once per layer.
  `ggml_sycl_flash_attn_ext_onednn()` now splits the op's query rows into
  executes whose scratch fits half of
  `unified_cache_onednn_graph_scratch_direct_cap_bytes()`, the cap this
  allocator enforces (`fattn-onednn-chunk.hpp`). A full chunk's buffer and
  the shorter last chunk's buffer then fit under the cap together, unless
  one query row alone exceeds half of it (the chunks are then one row each,
  and two of them can exceed the cap together), so each chunk goes through
  the bounded wait rather than the early-out. The
  early-out stays reachable when one query row alone exceeds the cap, and
  at a cap of 0.
- **Pool completion checks go through a host-visible flag written by a
  device marker kernel, not a direct SYCL event query, and not a
  host_task either (llama.cpp-c6ah).** `event_complete()`'s bare
  `command_execution_status` query BLOCKS rather than polls on any
  profiling-enabled queue, and, when the queues carry profiling
  (`GGML_SYCL_QUEUE_PROFILING=1` or a requested profiling diagnostic), every
  backend stream — including the one oneDNN's free callback supplies
  `release_event` on — is profiling-enabled (see that function's own
  comment). Querying
  `release_event` directly from the reuse pool therefore WAITS for an
  in-flight SDPA kernel to finish instead of skipping it, defeating the
  "park and skip in-flight entries" design; this bare-query block remains
  the fallback for an entry whose flag could not be armed. The first fix
  attempt armed a `host_task`, on a new, lazily-created
  `get_event_watch_queue()`, `depends_on()`-ing `release_event`. That was
  measured (both discrete cards, 2026-09-09) to have a fatal flaw no GPU
  test caught: SUBMITTING a host_task whose `depends_on()` names an event
  from ANOTHER queue BLOCKS THE SUBMITTING THREAD until that event
  completes — so `onednn_graph_scratch_free()` itself stalled for the
  parked SDPA kernel's full duration on every single park, worse than the
  blocking-query bug this design exists to fix. The shipped design instead
  arms a DEVICE MARKER KERNEL on that same watch queue —
  `depends_on(release_event)` then a `single_task` writing a per-park
  generation value into a slot of a small, fixed-capacity host-USM slab —
  because submitting a device kernel the same way does NOT block its
  submitting thread (measured, both cards). The slab is owned via the
  sanctioned allocation path (`unified_cache_malloc_host_tracked()` +
  `unified_cache_adopt_raw_host_allocation()` with `cache_backing=true`) as
  the SECOND of exactly two allowlisted `CACHE_BACKING` mints — the first is
  the cache's own staging buffer; see
  `docs/design/sycl-canonical-memory-architecture.md` §3.1. `CACHE_BACKING`
  is required here, not merely reused as a convenient existing pattern: the
  slab must survive destructive teardown the same way the staging buffer
  does, because a marker kernel already in flight can hold a raw pointer
  into a specific slot at the moment shutdown runs, and `EXTERNAL_EXACT`
  carries no exemption from the pre-teardown census's live-allocation
  refusal. It is sized once and never reallocated
  — growing it later could leave an in-flight marker kernel's already-held
  raw pointer writing through a dangling host pointer; a free list plus the
  per-park generation tag make
  a slot safe to hand to a different pooled entry once its previous
  occupant is popped or evicted. `onednn_graph_scratch_clear_pool_locked()`
  (llama.cpp-c6ah) PERMANENTLY retires the slot of any entry it finds
  armed but still incomplete when it runs — never returning that slot to
  the free list — because the stale occupant's own marker kernel could
  still fire afterward and overwrite a new occupant's already-complete
  generation; the running total is exposed both in the DIRECT pool
  summary line's `retired_flag_slots=%zu` field and via the
  `onednn_graph_scratch_flag_slot_retired_count()` accessor, and a
  process that eventually checks out every slot this way degrades to the
  blocking `event_complete()` fallback with a once-only WARN, the same
  fallback path an individual arming failure already uses. Every reader
  of a pool entry's completion —
  `onednn_graph_scratch_entry_usable_locked()`,
  `onednn_graph_scratch_evict_pool_until_fits_locked()`, and
  `onednn_graph_scratch_clear_pool_locked()` — goes through
  `onednn_graph_scratch_pool_entry_release_complete()`, which prefers this
  flag and falls back to the bare `event_complete()` query only when no flag
  could be armed for that entry (slab allocation failed, every slot was
  checked out, the marker-kernel submit threw, `get_event_watch_queue()`
  returned `nullptr`, or the entry's own release event was null). A
  test-only hook,
  `ggml_sycl_test_onednn_graph_scratch_force_blocking_pool_check()`, makes
  the park site skip arming the flag so a GPU test can demonstrate that
  fallback directly. Confirmed on hardware, both discrete cards this fork
  validates against (`tests/test-sycl-event-status-blocking-probe.cpp`,
  isolated from the pool allocator entirely): the blocking behavior is
  specific to a DEVICE-KERNEL-produced `release_event` on a
  profiling-enabled queue (B50: query time 118 ms against a 122 ms kernel;
  B70: 110 ms against 114 ms) — a host_task-produced event, or a
  device-kernel event on a non-profiling queue, both measured a few ms or
  less either way. Every real pool release event in production is
  device-kernel-produced (oneDNN's own free callback), matching the case
  that blocks when the queue carries profiling (`GGML_SYCL_QUEUE_PROFILING=1`
  or a requested profiling diagnostic).
- **Without TP, a parked entry is reused while its release is still in
  flight (llama.cpp-jwjz).** Every Graph-scratch consumer submits on the
  cache's own in-order queue when TP is inactive. That is the fact the
  ONEDNN zone free already relies on, and
  `onednn_graph_scratch_consumers_in_order()` is now the one predicate both
  read: TP inactive for the device, and the queue carries the `in_order`
  property. The decision is per request and per entry, not per cache.
  `onednn_graph_scratch_alloc()` tags the request in-order when its queue is
  the cache's queue and the predicate holds, and the buffer it hands out
  carries that tag into the pool when it is freed. Only when both tags hold
  does `onednn_graph_scratch_entry_usable_locked()` skip the completion
  query, so a same-size request gets the parked buffer back at once and its
  kernels queue behind the previous consumer's. A buffer last used on
  another queue, or a request from another queue, waits for the release as
  under TP. The oneDNN allocator callback always passes the cache's queue,
  so in production the predicate's TP check is what covers an execute on
  another queue. Gating reuse on
  completion made each oneDNN SDPA execute of a repeated shape allocate a
  second buffer, and the next one wait at the cap in 200 ms polls (Mistral
  `-d 8192` at ubatch 2048). Only reuse relaxes. Eviction, the per-size
  depth overflow and the pool clear still wait for completion, because they
  return the bytes to the general allocator, whose next owner may run on any
  queue. An early exit returns the entry's flag slot to the free list while
  its marker may still be pending. Each marker therefore also depends on its
  slot's previous marker (`onednn_graph_scratch_flag_slot_last_marker_`),
  so the out-of-order watch queue cannot leave an older generation in the
  slot. Under TP the pool keeps the completion-gated policy, and the device
  test forces that policy for its older properties through
  `onednn_graph_scratch_force_completion_gated_reuse_for_test()`.
- **The pool is bounded per size, and reclaimed at every point that could
  otherwise leave it stale.** Nothing but the byte cap bounds how many
  buffers of ONE size the pool could hold, so `onednn_graph_scratch_free()`
  also caps each size bucket at `onednn_graph_scratch_pool_depth_per_size()`
  entries (default **8**, env `GGML_SYCL_ONEDNN_GRAPH_POOL_DEPTH_PER_SIZE`)
  — a workload that walks many distinct sizes (a pp8192 run touches ~16
  distinct ne11-derived shapes) cannot grow the pool's footprint without
  limit just because each individual size stays under the byte cap; a size
  whose bucket is already at the depth limit releases the overflow buffer
  for real via the shared event-gated drain path instead of parking it.
  Because the pool is a `unified_cache` member (survives across contexts and
  models), it is reclaimed (real release of every entry,
  `onednn_graph_scratch_reclaim_pool()`) at four production points: cache
  teardown (`shutdown_resources()`); the point `arena_reserve()` reclaims the
  KV/RUNTIME zones for a new context; `ggml_backend_sycl_set_runtime_context()`
  (`ggml-sycl.cpp`) on every successful runtime `n_ctx`/`n_ubatch` update —
  unlike the context-reclaim site above, this one does not go through
  `arena_reserve()` at all; and, llama.cpp-me60,
  `shutdown_unified_cache()`'s own pre-teardown pass, once per live cache
  unless SYCL is already shutting down or that cache's queue context is already
  invalid (llama.cpp-3lgu), BEFORE that function's pre-teardown census: a
  parked DIRECT buffer keeps its own `EXTERNAL_EXACT` allocation control alive
  until reclaimed, and that census refuses shutdown while any such control
  survives, so this pass runs ahead of it rather than relying on
  `shutdown_resources()`'s own, later reclaim. The same pass also runs each
  cache's deferred-free walk, in every build (see "Cache teardown" under
  "Pre-allocate up front, reclaim lazily"). The runtime-context-update site
  reaches it through the free-function wrapper
  `unified_cache_reclaim_onednn_graph_scratch_pool()`; the context-reclaim and
  pre-census sites call the `onednn_graph_scratch_reclaim_pool()` member
  directly. Without the runtime-context-update site a pooled buffer sized for
  one context's shapes could sit on a 16 GB card holding up to the cap's worth
  of idle VRAM while the next model loads (`llama-bench` with several `-m`, a
  server switching models) or while the SAME model's context is resized to a
  different `n_ctx`. The four production sites do NOT all log in the same order
  relative to the clear: the context-reclaim, runtime-update, and pre-census
  sites share `reclaim_pool()`, which clears the pool and only then logs the
  summary; teardown instead logs the summary early, well before it actually
  clears the pool — see `docs/backend/sycl-env-vars.md`'s
  `GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB` row for the exact per-site ordering.
  Either way the line logged is `[UNIFIED-CACHE] oneDNN Graph scratch DIRECT
  pool summary (%s): hits=%zu misses=%zu evictions=%zu waits=%zu
  peak_pooled=%.1f MB retired_flag_slots=%zu (cumulative for this process, not
  just this reclaim)` (silent if the pool was never used), where `%s` is
  `"teardown"`, `"context reclaim"`, `"runtime context update"`, or `"module
  shutdown (pre-census)"`. Only the teardown call logs at
  `GGML_LOG_LEVEL_WARN`; the other three calls all log at
  `GGML_LOG_LEVEL_INFO`, which is dropped at default verbosity in every tool
  (see CLAUDE.md's "llama-bench traps" section) — so those three summaries are
  invisible in a normal run unless verbosity is raised. The summary call passes
  the enum `GGML_LOG_LEVEL_WARN` directly to `ggml_log_internal()` because its
  level is a runtime choice — WARN at teardown, INFO otherwise — which the
  level-baking `GGML_LOG_WARN`/`GGML_LOG_INFO` macros cannot express. The
  high-water line above it has a single fixed level and uses the
  `GGML_LOG_WARN` macro instead.

Two ALWAYS-compiled (not gated behind a `_TESTING` object-library variant —
see `ggml_sycl_test_onednn_graph_scratch_force_direct_alloc_fail()`/
`_suppress_abort()`'s declarations in `unified-cache.hpp`) test hooks let
`tests/test-sycl-onednn-graph-scratch-direct.cpp` drive the abort decision
deterministically without needing genuine VRAM exhaustion and without
crashing the test process — a fork()-based death-check was considered and
rejected: forking a process that has already touched the SYCL/Level-Zero
runtime is a documented hang hazard on this fork's development host
(CLAUDE.md's SYCL Device Selection section). The pool-reuse and
eviction/wait properties need no such hook: they are exercised directly by
freeing and re-requesting real DIRECT allocations at controlled sizes.
**Deliberate, stated deviation:** the fix spec's
"genuine exhaustion aborts loudly" property is exercised through this
forced-fail hook, not real VRAM exhaustion — the test never actually drains
a card's VRAM. This is a sound proxy for the property under test (the
allocator's response to a failed `unified_alloc()` does not depend on WHY it
failed), not a weaker substitute standing in for a stronger test that was
skipped; but it should not be mistaken for direct evidence that a real OOM on
this specific path aborts loudly on real hardware, only that the code path
reached when `unified_alloc()` returns failure does. Since the two setters
are gated behind `GGML_SYCL_ONEDNN_GRAPH_TEST_HOOKS=1` (set by this test's own
ctest registration, and by the test binary itself via `setenv()` so a bare,
non-ctest invocation does not silently no-op the hooks and false-fail), a
production process cannot reach this simulated path at all.

### The one sanctioned exception: `ensure_cached_alloc()` (test-only)

`unified_cache::ensure_cached_alloc()` is the single allocation path that
**deliberately allocates outside the arena** — it gates on
`used_ + size > budget_`, evicts, and then calls `sycl::malloc_device` directly.
It has **zero production callers**; all 34 call sites are under `tests/`.

This does not violate the entry-point rule above: the implementation lives
*inside* `unified-cache.cpp` and hands back cache-owned memory, which is exactly
what the canonical contract requires. What it provides that nothing else does is
a **fail-closed, device-only, budget-gated, entry-creating** allocation with
`src_size` independent of `alloc_size` — the shape the cache fixtures need to
drive eviction refusal and allocation failure deterministically.

It carried `[[deprecated("use unified_alloc()")]]` until `llama.cpp-og9dt`. That
advice was wrong and the attribute has been removed: `unified_alloc()` creates no
cache entry (so `is_cached`/`evict`/`used()` cannot see the allocation),
`ensure_cached()` falls back to host memory rather than failing when eviction is
impossible (inverting every "refused under pressure" assertion, and host-resident
entries do not charge `used_`), and `allocate_slot()` prefers the arena with no
budget gate at all. The seam is retained by decision, not by inertia — full
adjudication in `llama.cpp-og9dt` comment `c-4lcs`.

**Do not add a production caller.** The zero-production-caller state is the
enforcement mechanism — a convention, not a constraint, so it is worth checking
rather than assuming:

```bash
grep -rnE 'ensure_cached_alloc\(' ggml/src src common tools examples \
     --include='*.cpp' --include='*.hpp' --exclude-dir=tests
```

Expect **exactly two** lines — the declaration in `unified-cache.hpp` and the
definition in `unified-cache.cpp`. A third line is the violation signature, and
it names the offending file. Verified both directions: two lines today, three
with a deliberately injected caller. `--exclude-dir=tests` drops both `tests/`
and `ggml/src/ggml-sycl/tests/`, which are legitimate callers. The pattern is
literal, so read a third line rather than trusting it — a production-side
*comment* that spells the name with parens would also appear.

Do **not** substitute a bare `grep -rn ensure_cached_alloc ggml/ src/ …`. That
returns 14 lines (the implementation's diagnostic strings, comments, the check's
own text, and a historical planning doc under
`ggml/src/ggml-sycl/docs/`), so it reads as a violation when nothing is wrong.

## Owner-first allocation: `alloc_owner` under the handle

`unified_allocate()` returns a `mem_handle` and is still the right front door for
most call sites. But it has an ordering property that turned out to matter: the
memory exists first, and something wraps it afterwards. If the wrap is skipped,
forgotten, or fails, there is a live allocation with no owner, and the only
record of it is a raw pointer somewhere.

**`unified_allocate_owner()` inverts that order.** It allocates the intrusive
`alloc_owner_control` *before* the physical allocation, so an allocation can
never exist without an owner:

```cpp
ggml_sycl::alloc_request req{ &stream, device, bytes, false, intent };
ggml_sycl::allocation_result allocation = ggml_sycl::unified_allocate_owner(req);
if (!allocation) { /* allocation.error is a typed allocation_error, not a bool */ }
ggml_sycl::mem_handle h =
    ggml_sycl::mem_handle::from_owned_alloc(std::move(allocation.owner), GGML_LAYOUT_AOS);
```

This is now the dominant shape in the backend, not a niche one: **48 call sites
at `0b7b49e07`** (25 in `ggml-sycl.cpp`, 23 across `common.cpp`, `common.hpp`,
`fattn.cpp`, `vram-pool.cpp`, `unified-cache.cpp` and the private fixtures).

What the owner adds over a bare handle:

- **`alloc_owner` is move-only**; the copyable form is `shared_alloc_owner`, and
  `mem_handle::from_owned_alloc()` moves the owner in via
  `std::move(owner).into_shared()`. Handle copies and `slice()` views retain
  *that exact intrusive control* rather than allocating a second `shared_ptr`
  control block — so a slice of a buffer is a real lease on the buffer's
  allocation, not a pointer alias with a hopeful comment.
- **Release is coordinator-mediated and can be refused.** Dropping the last
  reference calls into the device's `allocation_release_coordinator`, which
  returns a `release_attempt` (`RELEASED` / `RETRY_SCHEDULED` / …). A refused
  final release is queued through a `retry_next_` pointer embedded in the
  control, so the retry path allocates nothing — which is what lets it work
  under the memory pressure that caused the refusal.
- **Failure is typed.** `allocation_result::error` distinguishes
  `INVALID_REQUEST`, `CONTROL_ALLOCATION_FAILED`, `PHYSICAL_ALLOCATION_FAILED`,
  `METADATA_PUBLICATION_FAILED`, `RELEASE_RETAINED` — so a caller can tell "the
  request was malformed" from "the device is out of memory" without logging.

Each owner is also stamped with an `allocation_control_class` before the
coordinator admits it: `CACHE_BACKING`, `CACHE_SUBALLOCATION`, or
`EXTERNAL_EXACT`. That classification is the enforceable part of the contract and
is specified in
`docs/design/sycl-canonical-memory-architecture.md` §3.1 — including why
`CACHE_BACKING` cannot be requested through any public field, and the two
distinct mechanisms that can mint it.

## Weights: cache-managed WEIGHT handles

Weights aren't allocated ad-hoc — they're materialized into the cache per the
placement plan and handed out as **WEIGHT-kind** `mem_handle`s keyed by
`ggml_sycl_cache_id` (tensor identity), not by pointer. A WEIGHT handle:

- **resolves lazily and re-resolves on staleness.** A single global generation
  counter is bumped whenever a pointer could have moved (evict, promote, flush).
  `resolve()` is a ~3 ns compare-and-return when the generation matches; on a
  miss it calls `resolve_slow()`, which re-queries the cache for the current
  location. This is what lets the cache migrate a weight VRAM↔host transparently.
- **holds a lease.** While the handle is alive it has incremented the cache
  entry's `in_use_count`. **Eviction may only remove entries with
  `in_use_count == 0`.** If the cache can't evict because leases are still held,
  that's a missing release to fix — never force eviction.

Other `mem_handle` kinds: `DIRECT` (raw pointer wrapper for buffers the cache
never moves — always returns its cached pointer), `ARENA_RUNTIME/SCRATCH/ONEDNN`
(views into fixed VRAM zones), and `CHUNK_LEASE` (a raw pointer plus a lease on
its backing arena chunk, so the chunk can't be `sycl::free`'d while the pointer
is in use).

### Optional layout copies yield to runtime KV (llama.cpp-jehw)

Weight reclaim has one authority, `weight_entry_reclaimable()`, and each
reclaim path names its purpose as a `weight_reclaim_mode`. Three modes reclaim
whole weights at model-load and teardown boundaries (`reset_model_weight_entries()`),
and there a live model's ownership (`owner_mask`) or a live buffer vetoes
reclaim even at `in_use_count == 0`. The fourth, `OPTIONAL_LAYOUT_YIELD`,
reclaims one physical layout of a tensor, not the tensor:

- **What it reclaims.** Only an entry marked `optional_layout`: a second
  physical layout staged beside the tensor's primary (today, a dense oneDNN
  WOQ copy). A primary is never reclaimable in this mode.
- **Why ownership does not veto it.** The tensor's owners, a live model or a
  live buffer, dispatch on the primary, which stays resident. Once the copy is
  gone, the route asks the cache and no longer offers the WOQ path, so the
  owner loses a faster PP route and keeps correctness. This holds for another
  loaded model's copies too.
- **What does veto it.** Any lease other than the cache's own direct-stage
  mirror, which the yield withdraws with the entry. A reader leases its copy
  through `unified_cache::acquire_layout_handle()` and keeps the lease until
  its work completes: `retain_handles_until_event()`, or the recording graph's
  sink for that graph's life. So a copy that is being read is not yieldable.
  The yield's queue barrier and the recorded-graph epoch drop are defence in
  depth behind that lease, not what makes the free correct.
- **Who calls it.** Only the optional-layout yield, at a context's KV
  admission. `reclaim_weight_entries()` refuses the mode, because it neither
  withdraws the mirror lease nor gates a free on readers.
- **Who picks.** The KV fit, not the cache. The transaction snapshots each
  device's copies with a copy of its KV zone
  (`unified_cache_optional_layouts_snapshot()`); the fit
  (`plan_runtime_kv_residency()`) models on it which copies let more of the
  device's layers land and hands them back as groups
  (`kv_optional_layout_yield`), each naming its copies by key and entry
  generation, never by pointer. A group frees one extent a layer needs whole,
  so the yield releases it whole or not at all: if any copy in it is no longer
  the yieldable copy the snapshot read, the group stays resident and the
  re-fit holds the KV to what the zone places without it.
- **Where it waits.** The KV admission transaction holds
  `g_tensor_inventory_mutex` (L1), and §12.5 of the canonical contract allows
  no wait and no destructor-running release under that lock. The yield is
  therefore split in two (`optional_layout_release`):
  - **Begin**, under the lock: check each group the fit picked against the
    live cache, retire the groups that are still whole, and submit the barrier
    that gates their frees. It picks nothing, waits on nothing and drops no
    handle. If the barrier cannot be submitted, no group is released and the
    transaction says so in its own WARN, apart from groups that were no longer
    yieldable.
  - **Finish**, with the lock released: wait on the barrier, reap the
    retained handles that still reference the copies' allocation owners
    (`release_retained_referencing()`, QUERY mode: a copy's fill retains its
    destination until the drain worker sees the fill complete, which can be
    long after it did), return the storage to its zone, and drop the
    withdrawn mirror handles. A copy counts as freed only when the yield's own
    reference to its owner turns out to be the last one and releasing it
    returns the bytes; one still referenced after the reap is a
    `[CONTEXT-PLAN-BUG]` (abort under `GGML_SYCL_STRICT_LEASES=1`).
  The transaction then takes the lock again. If a newer plan was published in
  between, the transaction reports busy, and the retired copies' room is there
  for the retry.
- **Beside the PP MoE oneDNN ring.** The KV fit reads
  `ggml_sycl_kv_capacity_live()`, which counts the ring's KV-zone slots as
  free: the ring is released and re-admitted after KV (llama.cpp-u1bb). The
  fit models the zone before that release, so it sees those slots as used.
  On a device holding both copies and ring slots, the fit therefore holds KV
  to fewer layers than the ring's room would take. The error is toward
  demotion, never toward a layer outside the arena. Only a MoE model whose
  dense weights are Q4_0 (the one WOQ type) has both.

## Where a weight's provenance comes from

A WEIGHT handle is keyed by `ggml_sycl_cache_id` — tensor identity, not pointer —
and that identity has to be *minted* by something. Today the only minting
occasion is a model load: `Registry::begin_outer()` issues a `ModelToken`, and
every weight identity row is filed under
`ggml_sycl_owner_name_key(owner, tensor_name)` so two loaded models cannot
collide on a shared tensor name. Everything downstream — expert cache keys,
residency reasons, ownership masks — reads that owner.

The consequence is easy to miss: **a tensor that never went through a model load
has no owner, so it cannot be admitted at all.** That is why ordinary backend
buffers (`test-backend-ops` cases, and anything else allocating through
`ggml_backend_sycl_buffer_type_alloc_buffer`) are refused rather than merely
slower.

### Buffer-scoped weight provenance

The fix adds a **second legitimate minting occasion — buffer allocation** — and
changes nothing else about the gates. Merged with the `llama.cpp-f8ws` lane
(2026-08-15); described here so the two mechanisms are not mistaken for one:

- **Minted at buffer allocation.** The buffer context already holds a unique
  per-allocation id (`managed_meta.id`, from the cache's own retention-identity
  counter). That id *seeds* a buffer owner; it cannot *be* the token, because
  `alloc_metadata` carries no model-identity field at all.
- **Namespaced by the top bit.** Buffer-scoped owner ids carry
  `1ull << 63`; the model `Registry` counts up from 1 and asserts the tag is
  clear, so the two id spaces are disjoint by enforcement rather than by
  assumption. Buffer owners take a sentinel slot outside the 32-slot model mask
  and so land in the *unattributed* ownership class — which is why the explicit
  drop below is load-bearing rather than belt-and-braces.
- **Consumed at `init_tensor`**, which already has the buffer context in scope:
  each tensor gets `extra->model_id` stamped and a row filed under
  `ggml_sycl_owner_name_key(buffer_owner, name)`, with a truthful synthetic
  parent identity (real byte offset within the buffer, real `ggml_nbytes`).
- **Dropped at buffer free via stored cache ids.** The buffer destructor **must
  not dereference tensors** — the `ggml_context` that owns them may already be
  gone (gallocr frees buffers first). So each tensor's `ggml_sycl_cache_id` is
  computed at registration time and stored on the buffer context as a plain
  vector; teardown drops by stored key and touches no tensor pointer. All the
  existing drop APIs are exact-key, so a stored key vector is required anyway.

No new reclamation mechanism is introduced: these are lookup-table erasures.
Memory release stays with `mem_handle` and the owner coordinator.

### The non-owning storage-handle route (merged)

There is a second, older answer for backend-buffer tensors that needs no cache
identity at all, and it is worth knowing because it is what the expert resolver
consults **first**.

`ggml_sycl_publish_backend_aos_expert_handles()` slices the buffer's own
`managed_handle` per expert — `ctx->managed_handle.slice(offset, expert_size)` —
validates every slice before publishing any of it (pointer matches the expected
address, on-device, correct layout, correct device, `has_stable_owner_identity()`
true), and stores the slices on the tensor's `extra`, keyed by
`moe_storage_handle_key(expert_id, layout)`. Publication is transactional: the
previous records are taken aside first and rolled back if any step throws, so a
partially installed prefix is not observable. It runs at the three points where
an AoS upload becomes complete — `set_tensor`, `buffer_cpy_tensor`, and the MMID
decode branch.

`ggml_sycl_resolve_moe_expert_route()` then tries
`ggml_sycl_try_moe_storage_handle_route()` for each candidate layout *before* it
forms any cache key; a hit returns `FOUND` and the unified cache is never
consulted. Two properties follow, and both are stronger than they look:

- **These slices are owning, but they are not cache entries.** Each is a real
  ref-counted lease on the buffer's allocation, so the bytes cannot go away
  underneath a kernel — and because the cache never learns of them, no eviction
  or free predicate can reach them either. "Non-owning" here means *the cache
  does not own them*, not that nobody does.
- **Layout discipline is structural.** The record key includes the layout, so a
  request for SOA, XMX or a packed layout **misses** rather than silently
  aliasing the AoS view.

## The tiered KV buffer owns the extras its init_tensor makes

The KV cache's buffer type (`ggml_backend_sycl_kv_buffer_type`, the tiered KV
buffer) gives a `ggml_tensor_extra_gpu` to two kinds of tensor, and keeps the
record of each in its own context:

- **Its own K and V tensors**, in the vmem branch and the per-layer remap
  branch of `tiered_kv_buffer_init_tensor`. `set_data_device` gives the extra
  a data handle made by `from_chunk_ptr`: when the layer is an arena chunk
  sub-allocation, a chunk lease (site `tensor_extra`) on that chunk; otherwise
  (a vmem, host-pinned or other non-arena layer) a direct handle. A refused
  arena rebuild prints its chunk leases by that site (the bullet "Something
  still points into the arena" under "Explicit micro-batch placement" lists
  the sites). The extra comes from
  `tiered_kv_buffer_own_extra`, which makes it and records it in
  `owned_extras` only when the tensor has none, so a second `init_tensor` on
  one tensor records nothing twice.
- **Views of those tensors**, in the view branch: kept in `view_extras`,
  shared within one graph build and released across a rebuild (the comments on
  `kv_view_extra_entry` give the rule).

`tiered_kv_buffer_free` releases both lists through `release_extra_gpu`, first
the views and then the buffer's own extras, before the vmem pool is destroyed
and before the layer owners are cleared, so every data handle drops before
the bytes it views. That runs when the context frees its KV cache, whatever
other models are live, and it reaps nothing: each record holds the reference
the extra was made with. Any other holder of such an extra takes its own
`retain_extra_gpu()`, and no other path frees or replaces one: every other
path that can reach one of these tensors sets an extra only when the tensor
has none. The list holds extras and never tensors. A tensor's `->extra` is a
view of a record, and it dangles after the free; nothing reads it, because
llama's KV cache frees the buffer and then the `ggml_context` that holds the
tensors.

The record is what ends these extras. Without it each K and V extra and its
data handle would outlive the buffer, the context and the model, two per
layer, and a chunk lease among them would keep the arena from being rebuilt
after the last model is released. Checks: `test-sycl-kv-owned-extras-source`
(the recording and the release order, with mutation witnesses) and the
extra-release case of `test-sycl-kv-view-extra-reuse` (the `tensor_extra`
lease count before the buffer, after init and after the free, on a device).

## Demoted KV lives on the HOST_CPU tier (Inkling Task 31a, `llama.cpp-ip6l`)

When the runtime-context transaction demotes full-attention KV layers to the host, `llama_kv_cache` allocates them in
`SYCL_KV_Host`, and `supports_op` declines every op with a `SYCL_KV_Host` operand (with `GGML_SYCL_ATTN_HOST_DISPATCH`
the backend's funnel runs those FA reads and SET_ROWS writes on the host instead), so the CPU writes and reads that KV
and no device kernel does. By "Placement decides the executor" that memory is the CPU's, so its tier is
`HOST_CPU`, not pinned USM. Pinning bought no device access, and the pinned pool's budget is a snapshot taken when the
cache was built (8 GB on the B70 and 22 GB on the B50 on 2026-12-02), which 28-33 GB of demoted KV does not fit. The
buft's `alloc_buffer` goes owner-first: its own builder (`ggml_sycl_kv_host_buft_intent`, role KV, lifetime CONTEXT,
cohort `kv_host_buffer`, `must_host_cpu`) and a request owned by the buffer's serial go through
`unified_allocate_owner`. That charges the host ledger at the mapping's size and maps one mlocked anonymous region,
and it never touches the pinned pool or a host zone. The buffer holds the `mem_handle` until its `free_buffer`
drops it, which credits the ledger, and the buffer-owned check then runs. Its `get_max_size` is the host chunk cap
alone (`GGML_SYCL_HOST_BUFFER_CHUNK_MB`, 2 GiB by default), not the KV zone's largest free block. The buffer still
reports `is_host` and keeps its own `.get_name`, so the KV decline and `llama-kv-cache.cpp` see no change. The memory
shows in `RssAnon` and `VmLck`, not in the GPU host-backing figure (`Shmem` plus the remainder). Planning that room
before any buffer is allocated is Task 31b. Each buffer logs one INFO line, `[SYCL] KV host buffer: <MB> MB on
HOST_CPU (device <d>, owner buffer/<serial>)`. Checks: `test-sycl-host-cpu-tier-kv-host-buft` (the binary's
`--kv-host-buft` mode: the intent, the request and its charge, credit and owner check, with no device opened) and the
KV clauses of `test-sycl-host-zone-config-source-contract`.

The runtime-context transaction plans that room before any KV buffer is allocated (Inkling Task 31b,
`llama.cpp-sfx0`). It reads the host ledger's room for a HOST_CPU charge once, before its inventory lock, through
`host_ledger_room()`: the stored budget less the committed bytes, less the growth of the pinned pools' share since the
budget's sample, each step saturating. The pinned pools charge no ledger bytes and the budget took off only the share
its sample read, so without that term a zone committed after the sample (the plan's host zones) would count as
room. It is never a fresh `MemAvailable` read, and not the yieldable bytes, since the KV charge does not
yield. The charge itself (`host_ledger_try_charge`) does not yet take off that growth; that is a ledger-wide follow-up.
The transaction adds back an admitted context's own host KV, which the ledger already counts, and hands the room
to both demotion passes as `host_room` (`kv_residency_input`, `kv_device_fit_input`, `kv_demotion_input`). The fit
holds every host-tier layer to that room, the layers the load put on the host tier and every device's demotions
together, each at its bytes plus `kv_host_alloc_slack_per_layer` (three 2 MiB pages: each buffer's mapping is charged
in whole pages). The demotion is the same with or without the room: a host tier larger than the room is a refusal,
not another residency. The refusal is an ERROR (INFO in a probe) naming the device (none when no device was fitted),
the context's whole KV, the share of it the host tier must take and the host room that takes, and the room the host
has, then "the largest context that fits is about -c N", the context `kv_largest_fitting_n_ctx()` finds
by re-running the same fit with every full-attention layer scaled to it (SWA layers held). It names that context and
applies nothing. Once the plan fits, `kv_host_bytes` and `host_bytes` carry the host-tier KV, like
`host_cpu_owned_bytes`. The pinned KV zone holds none of it: the load plan keeps that zone at its 64 MiB floor
(`placement_plan_host_zone_kv_size()`), and the KV refresh does not move it. The `KV overflow re-placed` WARN
ends its cause with "host room X MB of Y MB": the context's host-tier KV need and the room it was planned against.
The re-fit refuses before any optional layout copy is released when its first fit already overflows the room; after
the second fit (its copies released and some groups skipped) it can refuse with copies gone, which costs only their
prompt-processing speed, since the resident primary layout serves those tensors, and allocates no KV buffer.
Checks: the `t31b_*` cases of `test-kv-runtime-demotion`, arms (r) and (s) and legs K and Z of
`test-sycl-host-ledger`, the room arm of `test-sycl-lazy-lock-witness`, and the host-room refusal's text in
`test-sycl-kv-layer-sizing-source.py`.

## The rules that fall out of this

These are the practical do/don'ts (the CLAUDE.md "SYCL Memory Ownership" section
is the short form; this is the why):

- **Never store a raw `void*` from the cache.** It becomes dangling the moment
  the cache evicts to host. Hold a `mem_handle` and `resolve()` at point of use.
- **Never key a table by a raw device pointer.** Pointer tables and dispatch
  caches key on the handle's stable identity (`stable_identity_hash`), not the
  transient address. If a kernel ABI table must hold raw pointers, retain the
  corresponding handles for at least the lifetime of the queued work / graph.
- **Keep the handle alive until the work is done** — the CPU thread, SYCL event,
  command graph, or pointer table that uses the allocation must hold the handle
  (or an object that owns one) until it's finished. Async submission outlives the
  enclosing scope; a handle that dies too early frees live memory.
- **Never add forced eviction / forced reap / zone-reset to reclaim memory that
  still has a live handle.** A live allocation at cleanup means a leaked
  reference or stale owner — fix that, don't force the free.
- **Host-resident weights dispatch on CPU, not via GPU "zero-copy" — and not
  via per-dispatch staging copies either.** Feeding a host-pinned pointer to a
  GPU kernel is slower (measured 1.6–2.6×) *and* breaks the tier abstraction;
  streaming the weight into device scratch to dodge that is the same violation
  plus a copy. Let `resolve()` report residency and route accordingly. See
  "Placement decides the executor" above for the full rule and its scope.

### Pointer-table lease census

An MoE expert pointer table is a kernel ABI payload of raw device pointers, so the rule above applies to it: every
expert it names stays leased until each kernel that reads the table is done. The guard that keeps reclaim off while a
graph executes (`g_graph_compute_active`) may go only where that holds. This census grades, against the code, every
path that publishes or drops the leases of a weight extra's expert pointer table, and every kernel that reads expert
storage through a table of pointers, wherever the table is built: the extra's table, a record built from the extra's
leases (R11), or a host vector built from a route's own expert leases (R13). R3b, which took its experts' pointers
from the storage records, is removed. The secondary card's ring table (`ring.dev_ptrs`, which
`mmvq_submit_mxfp4_soa_batched` reads on the opt-in multi-GPU route, gs 89055-89084) is another table and outside
this census.

`tests/test-sycl-moe-ptr-table-lease-census-source.py` pins it. Any of these turns it red: a new lease-bag site; a new
function that returns a table, or a new call of one; a new function declared in a production header with a pointer-table
parameter (`const T * const *` or `const T * const name[]`, T a plain or qualified type name), or a new call of one,
those with no caller today included; a new `moe_ptrs_ptr(` site; a new dispatch-bundle snapshot or call of the cached
bundle, or one whose retain of its kind is gone; a table read or built in `mmvq.cpp`, or a call of the MMVQ entry (R1)
that is not behind its caller's null check, or an entry that no longer refuses a null table; R5d's block becoming
reachable; a break in R12's owner chain or in R13's; a new `return` or `throw` in R13's executor after its first repack;
in R2, R5a, R8, R9, R10 or R14, a `moe_ptr_table_bundle_hold` no longer declared directly before the dispatch, on the
weight whose table it reads, a hold statement that no longer hands each hold its dispatch's event (R2 and R8-R10: or a
barrier on `ctx.stream()`), a condition or an exit put before that statement, or a reader back on a snapshot of its own;
in R1, a hold no longer declared in the entry's own block directly before its compact-list build, a `return false;`,
`return true;`, `throw`, `goto` or `co_return` added between the hold and its hand-off (a `return` of a computed value
is not read), or a hand-off that no longer hands the hold, and the compact list's snapshot, one barrier in that block
after the kernel switch (a submission added after the hand-off is not read); a change to that hold's type (in
`common.hpp`), a new site of it in any production source or header of the backend (`ggml/src/ggml-sycl/`, its `tests/`
excluded), or a call of the cached bundle's getter there outside `ggml-sycl.cpp` other than the hold's; an R5a submit
that no longer returns its submitter's own event; a retain or snapshot added to one of R8-R10's dispatchers in
`mmvq.cpp`; a cached bundle that no longer takes the slots' handles; a new function that writes a slot, or a slot writer
that no longer drops the cached bundle; a change to R13's lease hold, whose row then needs a new grade; a setter that
can return or throw having dropped replaced leases (its restore guard and its reserve are pinned by text); in
`try_xmx_sorted_moe` (R3), a cache view, a read of the storage records' payload by expert or a per-expert dispatch (the
removed R3b), a refusal after the last fused attempt that is gone or followed by more work, or a failing exit that no
longer holds the batch's leases and the owned scratch behind its barrier before the scratch is released. The cover forms
read are a `retain_handles_until_event` call or a dispatch-bundle snapshot in the bodies of R8-R10's dispatchers,
whatever then holds the snapshot's handles; a catch, a drain, a retain, a publication with
`retain_handles_until_event_or_keep` or a `keep_handles_after_failed_wait` in R13's executor; and an object of R5b's
retention guard type in any function, or of `moe_ptr_table_bundle_hold` in any function of the backend's production
sources and headers. A cover in another form (a guard of another type, a wait, a `local_temps.add` of handles no
snapshot took) is not seen; the contract's LIMITS name these. Its `--self-test` proves each pin against a named mutant,
fails when a check has none, and proves that a re-alignment, a re-wrap, a comment or a log string does not trip it.

Line numbers are read at the commit that gave R5a the table's cached bundle (`llama.cpp-95je`), after the one that moved
R8, R9 and R10 onto it, on the merge of master ed597d4a0 into that branch. Under `ggml/`, the two commits change, from
the merge, only gs (the cached bundle's builder, a slot resize in P1, and R5a's and R8-R10's retains) and comments in
`common.hpp` and `keyed-handle-bag.hpp`. The R5f row is one exception: its four cites are read on the branch that added
the expert loan case's gated reader (`llama.cpp-k5bl`), after that branch merged master d89a769dd and then lengthened
the case. Row R13 and "R13's exits" are a second: they are read at the tip of the branch that adds R13's lease hold
(`llama.cpp-ll1y`). Row P3 is a third: it is read at the tip of the branch that adds the setter's restore guard
(`llama.cpp-4zsk`). Rows R5a, R8, R9 and R10 are a fourth: they are read at the tip of the branch that adds the decode
readers' bundle hold (`llama.cpp-xhqt`), except the hold type's own line. Rows P7, R1, R2 and R5c, and that line
(`common.hpp` 2469), are a fifth: they are read at the tip of the branch that adds the prompt readers' holds and moves
the type to `common.hpp` (`llama.cpp-9c1l`). Rows R3b and R14, the failing-exit sentences of row R3, and the two
paragraphs "Where a table's contents come from" and "A slot as a counted holder" give no line numbers: they name
functions and quote the code. The paragraphs are read at master d4afdf0442; row R3b and R3's failing-exit sentences at
the tip of the branch that removes R3b (`llama.cpp-qt6x`); row R14 at the tip of the branch that adds the fused decode
block (`llama.cpp-87g7`). Every other row keeps the numbers read at the anchor above. Cites are `gs` =
`ggml/src/ggml-sycl/ggml-sycl.cpp`, `uc`/`uh` = `unified-cache.cpp`/`.hpp`, `mw` = `moe-mmid-workspace.cpp`. Lines
drift: re-find each by its function.

**A barrier grade covers a reader only on the barrier's own queue.** A barrier with no wait list completes after every
command submitted to its queue before it, and orders nothing on another queue. Every one-queue barrier below (P3, P5,
R1, R3, R7, R11, the fallbacks of R2, R5c, R8, R9 and R10, and R14's hold destructors) goes on `ctx.stream()`
(`ggml_backend_sycl_context::stream()` in `common.hpp`: the device's execution queue, or its default queue before the
cache exists) or on `ggml_sycl_execution_queue_for_device(device)`, which is the same execution queue, and every reader
row submits its kernel on `ctx.stream()` (R12 through `exact_queue = ctx.stream()`, gs 97454). A reader moved to
another queue loses its barrier cover.

| # | Publication path | What holds the leases | Grade |
|---|---|---|---|
| P1 | `ggml_sycl_upload_moe_transient_ptr_table` (gs 74101-74324); every `moe_fusion_*` builder, `ggml_sycl_upload_moe_ptr_table_from_batch` and the retained variant funnel here | Each non-staged slot it is given holds its expert's handle (stored at gs 74229 unless the slot already held that entry) and a copy goes into `leases` (gs 74240), which the setter keeps in the extra's `moe_expert_ptrs_leases` (gs 74321) in place of the previous upload's. So the bag holds this upload's slots only, while each slot keeps the handle that the last upload to write it stored. Under graph recording the table's own handle goes to the graph sink (gs 74316-74320). | **Persistent lease** while published |
| P2 | `ggml_sycl_update_moe_ptr_table` (gs 76298-77375) | It empties every slot (gs 76438), then gives a lease per device expert (gs 76601) and the host-route lease (gs 77145) to the setter (gs 77358) | **Persistent lease** |
| P3 | Lease replacement in `ggml_sycl_set_moe_ptr_table_leases` (gs 74387-74424), with its restore guard `moe_lease_bag_restore_on_throw` (gs 74358-74378) | Under the bundle mutex, which it holds to the end, it first drops the cached bundle (gs 74398), then reserves room in the new leases' vector for the table's handle and for every old lease (gs 74402), before the append and before either arm. Outside recording it arms the restore guard, submits a barrier on the stream, takes the old bag and publishes it with `retain_handles_until_event_or_keep(old, barrier)`, then dismisses the guard (gs 74415-74422). That publication leaves the vector whole when it throws: the swap into the store (`mem-handle.cpp` 2981) is its last step. The stream is a `sycl::queue &`; both callers pass `ctx.stream()`. Before this census it was a pointer, and a null stream destroyed the old bag on the spot. | **Barrier on the stream** on every path that returns. On a throw from the barrier submit or the publication, **kept in the bag**: `moe_lease_bag_restore_on_throw` puts the old leases and the new ones back, in room reserved before anything left the bag. The bag over-holds until the next replacement retains it all behind that replacement's barrier. A throw from the lock, the reserve or the append comes before anything leaves the bag: the bag keeps the old leases, and the new ones are released with the setter's by-value parameter, into which both callers move theirs. In the update, whose guard then restores the old payload and the table's valid flag while the new payload's device copy may already be queued, that leaves a device table that can name experts no lease in the bag holds (as before this change, when the append could throw there). Not traced: whether anything queued before the setter, other than the table copy, reads through the new leases (the upload's ready-event dependencies) |
| P4 | Graph recording, in the setter (gs 74008-74017) | Copies of the new leases go to the graph sink (`retain_handles_until_event(..., sycl::event{})` under recording) | Graph lifetime |
| P5 | Expert move or evict: `ggml_sycl_drop_lent_expert_views` (gs 23098; contract comment gs 23080-23097) | The slot's handle (gs 23138-23140) and, under the bundle mutex, the bag's leases on the withdrawn entry (gs 23149-23151) are taken into `retained`, and the cached bundle is dropped (gs 23152-23154, or the stale mark at 23189-23191); the caller retains them behind a barrier on `ggml_sycl_execution_queue_for_device(device)` (gs 23661-23665), which is null only before the device has a cache, and a loan or evict runs on the cache | **Barrier on the execution queue** (the stream's queue) |
| P6 | Staged ring slots (gs 74221-74228) | `expert_handles[slot]` is cleared and no lease is taken. The ring's reservation and region gates cover the slot, and `ggml_sycl_moe_stream_release_payload` nulls it. | **None**: ring-owned, by design |
| P7 | Removed. A recording-time table write built from the experts' storage records sat in `ggml_sycl_mul_mat_id_vec_q` under `use_ptr_table && !retained_expert_ptrs`, with the update call (P2) in its other arm. Neither could run: the entry's one caller returns before the call when its upload gave it no table. The entry now refuses a null table before anything is queued and builds none (`llama.cpp-9c1l`) | | **Removed** |
| P8 | Retained upload: `ggml_sycl_upload_moe_retained_ptr_table_from_batch` (gs 74384-74414) | It publishes through `ggml_sycl_upload_moe_ptr_table_from_batch`, that is P1, and returns the extra's table handle and the batch's card operand leases (`role_leases`). Its consumers hold them: the prompt fusion executor's owner bundle (gs 95158-95188) and R12's private table owner. `ggml_sycl_retain_moe_terminal_bundle` (gs 74416-74442) is unused: no file calls it. | **Held by the consumer**, beside P1's leases |
| P9 | Optional-layout yield (uc 12928, 12953) | `readers_done = submit_barrier_all()` becomes each retired entry's `last_write_event` | Barrier on all queues |
| P10 | Phase-layout lease release: `ggml_sycl_release_moe_ptr_table_leases_for_layout` (gs 77707-77765); its callers are under the table | Under the bundle mutex, the bag's leases of that layout are taken out and the rest put back (gs 77721-77751), and the stale mark drops the cached bundle (gs 77752); after the lock both are destroyed (gs 77754-77755). What then frees the entries, and when, is in "P10's entry release" below. | **None** of its own. A queued kernel is covered only by a lease held elsewhere ("P10's callers and cover" below). |
| P11 | Load-time replan: `ggml_sycl_release_stale_materialization_handles` (gs 48077; the clear at 48098-48108), called by the S1 preload (gs 48490) | Under the bundle mutex the bag and the slots are taken and the cached bundle dropped (gs 48098-48105); all three are destroyed after the lock (gs 48106-48108) | None; it runs inside the model's own load, before that model computes a graph. |
| P12 | Extra teardown: `release_extra_gpu` (`common.cpp` 1532-1564) | Under the bundle mutex the cached bundle, the table handle, the slots and the bag are taken (`common.cpp` 1539-1556); all are destroyed after the lock (1557-1563) | None; the last reference to a weight's extra goes after the contexts that ran its model (`common.cpp` 1462-1463). |

**P10's callers and cover.** P10 is called by `ggml_sycl_release_moe_tensor_layout` (gs 77865), by the subset release
`ggml_sycl_release_moe_expert_layout_subset` (gs 77782) and by the tiled-target release in phase materialization (gs
78132). Among their callers is the prompt-down transient SOA release inside `ggml_sycl_mul_mat_id` (gs 100702, 102956).
A kernel queued before a P10 release is covered only by a lease held elsewhere: its own bundle hold (R1, R2, R5a,
R8-R10, R14) or bundle or operand retain (R3, R5b, R7); its own record (R11); its own owner (R12, and the prompt fusion
executor's owner bundle); the per-expert prompt path's own expert leases (R5c, which reads no table: its kernels read
each expert's own storage, and it retains those leases and a snapshot of the bag before its prompt-down release); or,
for the prompt-down release in the batched executor, the op's expert leases, which R13's repacks read on the WOQ arm and
the dequants on the f16 arm: they stay in `active_experts` across the release and are then retained to the done marker
(gs 102955-102957). An exception that unwinds the executor before that retain runs its lease hold, which retains them to
a barrier ("R13's exits" below).

**P10's entry release.** Once the bag lets go, `drop_expert_entries_for_tensor_layout` (uc 13065) drops each entry of
that layout whose in-use count is zero (uc 13116) and that is not still being filled, through
`release_entry_allocation_locked` (uc 17236-17304). Its arms, in order, decide when the memory can be reused:

- an entry with no pointer: nothing to free (uc 17238-17240);
- an entry already released through its owner, or a non-owning external host view: nothing is freed here (uc
  17242-17244);
- a `storage_owner` view: nothing is freed (uc 17246-17250); the base owner frees when its last view drops;
- an owner-backed entry (`direct_alloc_owner`) with a write event: the free is deferred on that event (uc 17259), which
  orders it after the entry's writer, not after a reader;
- an owner-backed entry without one: the free is deferred on `submit_barrier_all()` through
  `enqueue_deferred_free_behind_all_queues`, because `ensure_cached`'s entries record their copy only in
  `ready_event` and graph kernels read them through `lookup()` with no lease. The host fallback's owned copy is
  waited, so it records a complete write event and takes the bullet above;
- a host-resident entry: returned to the host zone or pool at once (uc 17265-17272);
- an arena-owned entry with no owner: returned to its zone at once (`zone_free(arena_zone)`, the WEIGHT zone by
  default) when it has no write event or `reclaim_event_ready_nonblocking` reads its last write done; otherwise queued
  behind that write (`enqueue_deferred_zone_free`). Only `allocate_slot` makes one, when its layout pool draws the
  slot from the arena; that entry records no write event, and only tests call `allocate_slot`;
- a layout-pool entry: only its budget charge is returned (uc 17281-17284); the pool block is not freed here;
- a `pool_allocated` or budget-charged entry that reaches this point has lost its owner, and each asserts (uc
  17286-17298);
- any other entry: no producer makes one (every published entry has an owner, a storage owner, a host, arena or
  layout-pool home, or owns nothing), so the last arm logs an ERROR and asserts. An entry of a new kind fails there
  rather than be freed behind a complete event under a reader that holds no lease. No free in `deferred_frees_` is a
  bare pointer: each names its owner (managed) or its zone, and the walk asserts on one with neither. A free with no
  event is one whose probe or barrier threw; the walk releases it at its next pass. The host list differs:
  `defer_host_free` queues a bare pointer, which the walk releases through a registry lookup or skips as not owned.

Phase materialization (`ggml_sycl_materialize_moe_tensor_phase_layout`, gs 78094) calls the release right before it
restages (gs 78231), stages on the cache's BCS queue (gs 78239), and turns the graph-compute gate off around its
staging (gs 78241-78255).

Test only: `ggml_sycl_retain_moe_ptr_table_leases_until_event` (gs 74026), whose callers are the private tests at gs
8731 and 8748; a private-test fixture's `drop_records` (gs 25024); and
`extra.weight().moe_expert_ptrs_leases[0].clear()` (gs 32589) in
`test_moe_ptr_table_dispatch_bundle_retains_table_compact_missing` (gs 32486).

**The cached bundle.** `ggml_sycl_get_cached_moe_ptr_table_dispatch_bundle` (gs 73957-73989) returns one shared,
immutable bundle per table and device. When none is cached it builds one under the table's bundle mutex (gs 73963):
the bag's leases and the table's own handle (a snapshot that compares no identities, gs 73973-73974), then the handle
of every slot that has one (gs 73975-73981). The slots are there because the bag holds the latest upload's slots only
(P1), while the full-local table that R5a, R5b, R8-R10 and R14 read is checked against the slots, never the bag: every
slot must hold a handle with identity that resolves on the card in the layout (`moe_fusion_full_local_ptr_table`, gs
74575-74589). A slot an earlier upload wrote is named by the table and leased by nothing in the bag. A slot the latest
upload wrote is held twice, one extra reference to what the bag keeps alive. A bundle with handles is cached (gs 73987),
so a reader's retain adds one reference to it, not a copy of each handle. An empty one is not cached; a null one comes
back only when the extra has no weight extension (gs 73959-73961); and `retain_shared_handles_until_event_or_keep` holds
nothing for either (`mem-handle.cpp` 3022-3028). Every writer of a slot drops the cached bundle, so the next reader
builds it from the slots as they are then. A drop moves the bundle out under the mutex and destroys it after the lock
(`common.hpp` 4051-4092); a kernel that retained it keeps its own reference.

| Slot writer | Slot write | Where it drops the cached bundle |
|---|---|---|
| P1 `ggml_sycl_upload_moe_transient_ptr_table` | resize (gs 74145; never taken: `ggml_sycl_ensure_moe_ptr_table`, called at gs 74136, leaves `n_experts` slots on every path that returns true, gs 74880-74881, 74933, 75006), staged clear (gs 74224), store (gs 74229), null-expert clear (gs 74278) | resize: gs 74146. The rest: the setter (gs 74321, dropping at 74005); a refusal or a throw after a write: the stale mark (gs 74162, 74180) |
| `ggml_sycl_ensure_moe_ptr_table` (gs 74858) | views of a new table (gs 74880-74881); new owners swapped in (gs 74933, 75006) | gs 74890; under the mutex at gs 74936 and 75009 |
| P2 `ggml_sycl_update_moe_ptr_table` | resize (gs 76375), empty all (gs 76438), store (gs 76594), restore on an exit before its commit (gs 76410) | gs 76379, 76444, the setter (gs 77358), 76413 |
| P5 `ggml_sycl_drop_lent_expert_views` | clear (gs 23140) | under the mutex (gs 23153) when the bag held the entry, else the stale mark (gs 23190) |
| P11 `ggml_sycl_release_stale_materialization_handles` | swap (gs 48102) | under the mutex (gs 48104) |
| `forget_moe_storage_handle_on_device` and `take_moe_storage_handle_on_device` (`common.hpp` 4343-4387, 4389-4435; called through the extra's wrappers, `common.hpp` 5051-5060). `forget_` is called by the expert move transaction `ggml_sycl_expert_txn_run` (gs 23572, on the host record, which leaves the slots alone; gs 23586), by `ggml_sycl_publish_backend_aos_expert_handles` on its rollback (gs 41155), by `ggml_sycl_invalidate_backend_weight_mutation` (gs 41180), by `ggml_sycl_preload_model_weights` (gs 50103, 50236) and by the whole-layout release below (gs 77880); `take_` by `ggml_sycl_publish_backend_aos_expert_handles` (gs 41143) and by the subset release below (gs 77804). The test-only calls (gs 25017-25018, 30081) are all `forget_`. | clear (`common.hpp` 4373, 4424) | the stale mark (`common.hpp` 4377, 4428) |
| P12 `release_extra_gpu` | swap (`common.cpp` 1546) | under the mutex (`common.cpp` 1541) |
| Private-test fixtures | gs 25025, 25354, 32262 | gs 25030, 25358; the extra at gs 32262 is new and has no bundle |

Each layout release drops the cached bundle before or with the slot clears: the whole-layout release through P10 (gs
77752) and then each slot's `forget_` (`common.hpp` 4377), the subset release through P10 and then each `take_`
(`common.hpp` 4428), both before their drop. The builder copies the slots under the bundle mutex, as it copied the bag,
and waits for no device work. Each copy takes the source handle's spinlock and, for a handle with an arena or host chunk
lease (an arena-resident expert's has one), `g_cache_rw_mutex` shared through `get_existing_unified_cache_for_device`
(`mem-handle.cpp` 1896-1953, `bump_chunk_lease_for_copy` at 1840; uc 19523-19531), the locks the bag's copies already
took there. A path that holds `g_cache_rw_mutex` exclusively must not take a bundle mutex; whether one does was not
traced. A host chunk lease's copy also takes the pinned pool's mutex (`pinned-pool.cpp` 1424), as the bag's copies did,
so a path that holds the pinned pool's mutex must not take a bundle mutex either; whether one does was not traced. Most
slot writes do not take the bundle mutex (the bag's writers do); that no slot write runs while a builder reads was not
traced. Nor was a second window: that no other thread writes a slot between a reader's call of the cached bundle's
getter, which R1, R2, R5a, R5b, R8-R10 and R14 make before their dispatch (R1: before its compact-list build), and the
dispatch's last read of the table, or the bundle that call built could miss an expert the dispatched kernel reads. For
R1, R2, R5a, R8-R10 and R14 the reader's own thread writes none before the dispatch returns: each hold directly precedes
its dispatch (R1's, its compact-list build), and neither the dispatchers nor the MMVQ entry write a slot. One it writes
after that, with the kernel still queued, changes nothing the kernel reads: every write of the table's contents (P1's
and P2's uploads and the in-place fill of `ggml_sycl_ensure_moe_ptr_table`) is queued on `ctx.stream()`, the in-order
stream the kernel is on, so it runs after the kernel; a table moved to a new allocation retires the old one behind a
barrier on that stream; and a slot cleared with no upload leaves the table naming what the bundle holds. Both premises
rest on slot writes running on the thread that runs the ops or at graph and model boundaries, the premise that
`ggml_sycl_drop_lent_expert_views` states for a loan and an evict (gs 23104-23105).

| # | Reader | Retention after its kernel | Grade |
|---|---|---|---|
| R1 | Prompt MMVQ entry, `ggml_sycl_mul_mat_id_vec_q` (`mmvq.cpp` 22053), called only by the retained MMVQ route of `ggml_sycl_mul_mat_id` (R7), which runs only when `ne12 != 1`: it dispatches the table that route uploaded from its admitted batch (`retained_expert_ptrs`), refuses a null one (`mmvq.cpp` 22189-22193), and reads or builds no table of its own (P7, removed). Its compact-list build (`mmvq.cpp` 22432) and its kernels read the table. It also runs under graph recording. These lines are read at the tip of the branch that adds the prompt readers' holds (`llama.cpp-9c1l`) | Before the compact-list build, `moe_ptr_table_bundle_hold` (`mmvq.cpp` 22402; the type at `common.hpp` 2469) takes the table's cached bundle (the bag's leases, the table's own handle and every slot's handle). After the kernels, one barrier on the stream (`table_done`, `mmvq.cpp` 22976) is handed to the hold (22977), which publishes a copy of the bundle with `retain_shared_handles_until_event_or_keep`, and a snapshot of the compact list and its missing flag (`ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle(..., used_compact_dispatch, used_compact_missing)`, which holds the bag's leases and the table's handle again) is retained to the same barrier (`mmvq.cpp` 22978-22985). The five refusals between the hold and the hand-off (`mmvq.cpp` 22453: a selected expert the table has no pointer for, which the compact build flags and a synchronous copy reads back; 22463: recording with no compact buffer; 22511: a Q8_0 SOA operand; 22558 and 22573: MXFP4 expert payloads), and any exception there, leave through the hold's destructor, which holds the bundle to a barrier on `ctx.stream()`; on those exits the compact list, the extra's own allocation (R4), is not retained. Under graph recording the publication goes to the recorded graph's retention. | **Barrier on the stream**, the slots' experts included, on every exit. When that barrier or the publication itself throws, **kept** (parked, or leaked), not released, unless not even the leak can be allocated (the hold's ERROR line says which). |
| R2 | Planned prompt batch in the non-hybrid arm of `ggml_sycl_mul_mat_id`: the table its upload from the retained batch returned (gs 101223-101225) goes to `mmvq_moe_batched_dispatch` (gs 101242-101246; R8's dispatcher), whose compact-list build and kernels read it and which hands back its completion event in `completion_event`. It runs with the opt-in cross-card expert path (`GGML_SYCL_MOE_MULTI_GPU=1`) active on more than one routable device, or with `GGML_SYCL_MOE_SINGLE_GPU_PP_PLANNED_BATCHED`, and never under graph recording. These lines are read at the tip of the branch that adds the prompt readers' holds (`llama.cpp-9c1l`) | Before the dispatch, `moe_ptr_table_bundle_hold` (gs 101241; the type at `common.hpp` 2469) takes the table's cached bundle. Right after the dispatch, whether or not it succeeded, a block (gs 101249-101253) hands the hold `table_done = completion_event_set ? completion_event : ctx.stream()->ext_oneapi_submit_barrier()`, and the hold publishes a copy of the bundle with `retain_shared_handles_until_event_or_keep`. A refused dispatch sets no event, so it pays one barrier: it may already have queued its compact-list build. On any exit that has not held it, an exception after the first submission included, its destructor holds the bundle to a barrier on `ctx.stream()`. Until `llama.cpp-9c1l`, a snapshot of the bag and the table's handle, retained on success only, held neither the slots' experts nor anything on a refusal. | **Event-bound** (barrier fallback), the slots' experts included, on every exit. On an exception, bound to a barrier on the stream. When that barrier or the publication itself throws, **kept** (parked, or leaked), not released, unless not even the leak can be allocated (the hold's ERROR line says which). |
| R3 | XMX MoE, `try_xmx_sorted_moe` (gs 85964; its fused kernels take that table at gs 86620, 86686 and 86738), which runs only with `GGML_SYCL_XMX_MOE_SORTED` set non-zero. Its per-expert fallback was R3b, removed: after its last fused attempt it refuses ("per-expert-fallback-removed") | On success, operand leases are retained to `stream->ext_oneapi_submit_barrier()` (gs 86536-86541) and owned scratch to `done` (gs 86146). Every failing return after the token sort was queued (it writes the owned scratch) goes through `fail_and_cleanup`, the scatter's failed wait included, some after a fused GEMM or the scatter; the scratch is all allocated before the sort, and a failed allocation frees what was allocated with no queued kernel still using it (the conversion before the sort waits, and the converted tokens' refusal waits on the write-position copy first). The function's work hold (`xmx_moe_work_hold`) takes a copy of the batch's operand leases when it is declared and of each scratch owner as `allocate_owned_scratch` makes it, so releasing a scratch buffer drops only the scratch vector's reference. `fail_and_cleanup` publishes the hold's copies with `retain_handles_until_event_or_keep` behind one `stream->ext_oneapi_submit_barrier()`, and only then releases the scratch. When that barrier or the publication throws, or an exception is thrown elsewhere in the function after the sort was queued (a launch, the Q8_0 fused GEMM's wait, the tile count's read-back), the hold's destructor keeps the copies with `keep_handles_after_failed_wait` (parked, or leaked) and logs at ERROR; the exception goes on to `ggml_sycl_mul_mat_id`'s handler. On a successful return the copies go with the hold at the end of the function, after the scatter's wait, or with no owned scratch to hold under the graph's buffers. Without the hold the scratch would go back to its SCRATCH zone at once (`unified_free_record`, `unified_cache_zone_free`, ordered after no event) while the work queued on it may still run. The table handle is a persistent prealloc on the extra, and its expert leases are P1's. | **Barrier on the stream**, on success and on every failing return; when that barrier throws, **kept**. On an exception from a launch or a wait, **kept** (parked, or leaked). Diagnostic opt-in |
| R3b | Removed. A per-expert fallback sat at the end of `try_xmx_sorted_moe`, reached only with `GGML_SYCL_XMX_MOE_SORTED` set, outside graph recording, when no fused or tiled kernel took the op. Each expert's GEMM took its pointer from `cache->get_view(...)`, which takes no lease, or from the storage records' payload (`expert_ptrs_host[e]`); it waited on the host once per expert and once at the end, and four of its failure exits could run after a GEMM was queued holding nothing of their own. It was diagnostic and slower than the fused paths before it, so it was deleted rather than given a hold. In its place the function refuses with "per-expert-fallback-removed" (through `reject_xmx`, which `GGML_SYCL_MOE_PATH_TRACE` prints) and leaves through `fail_and_cleanup` (R3's failing exits); the op goes on to the next route (`llama.cpp-qt6x`) | | **Removed** |
| R4 | Compact build on the direct route (`mmvq.cpp` 17975) | The compact handle is a persistent extra allocation (`common.hpp` 4540-4545) | Persistent |
| R5a | BF16 direct MoE, `ggml_sycl_mul_mat_id_bf16_direct` (gs 91373): the full-local AOS table from `ggml_sycl_moe_direct_ensure_aos_table` (gs 91399; gs 91252-91275) goes to `moe_bf16_direct_submit` (gs 91470), inside the kernel profiler's wrapper, whose `kernel_event` is the event the submitter hands out of its last launch (below). These lines are read at the tip of the branch that adds the decode readers' bundle hold (`llama.cpp-xhqt`) | Before the submit, `moe_ptr_table_bundle_hold` (the type at `common.hpp` 2469; R5a's hold at gs 91466) takes the table's cached bundle (the bag's leases, the table's own handle and every slot's handle). Right after the submit, whether or not it succeeded, the hold is handed `kernel_event` (gs 91475) and publishes a copy of the bundle with `retain_shared_handles_until_event_or_keep`. A refused submit enqueued nothing and left `kernel_event` default, already complete. On any exit that has not held it, an exception after the first submission included, its destructor holds the bundle to a barrier on `ctx.stream()`. On success, also a snapshot of the extra's dispatch bundle (gs 91441-91442: the bag's leases and the table's handle) and the ids' handle, retained with `retain_handles_until_event(retained, kernel_event)` (gs 91479); kept beside the cached bundle (below). That retain publishes by value, so a throw from it drops the snapshot's copies: the bag's leases and the table's handle stay under the held bundle, and the ids' handle is the ids tensor's own storage handle (`ggml_sycl_moe_ids_device_resident_ptr` resolves it through `ggml_sycl_find_tensor_storage_handle`), which only `~ggml_backend_sycl_buffer_context` frees, after a `wait_and_throw()` on its buffer's stream (a wait that throws is logged at WARN and the free goes on). Two premises, not traced: the buffer's stream is the queue the reader submits on (`ctx.stream()`), and a scoped stage publication of an ids tensor's `data_handle` is released only behind a wait. | **Event-bound** (its last launch's event), the slots' experts included, on every exit. On an exception, bound to a barrier on the stream. When that barrier or the publication itself throws, **kept** (parked, or leaked), not released, unless not even the leak can be allocated (the hold's ERROR line says which). |
| R5b | Resident decode, `ggml_sycl_mul_mat_id_nvfp4_resident_decode` (gs 91810): the full-local AOS table from `ggml_sycl_moe_direct_ensure_aos_table` (gs 91859) goes to `mmvq_submit_q1_nvfp4_aos_id_resident` (gs 91923) | The table's cached bundle (gs 91912-91914), retained with `retain_shared_handles_until_event_or_keep(retention.shared_bundle, kernel_event)` (gs 91930), and the ids' and Q8 scratch handles with `retain_handles_until_event_or_keep` (gs 91931). A guard of its own type (gs 91768-91796), armed before the quantize (gs 91922), drains the stream on an exit that did not publish them. | **Event-bound**, the slots' experts included |
| R5c | Prompt down dispatch of `ggml_sycl_mul_mat_id`'s per-expert prompt path: `retain_pp_dispatch_until_done` (gs 103544), run after the experts' dispatch (gs 104681) and in its `ggml_sycl_fallback_error` handler (gs 104732). It reads no table: each expert runs as `ggml_sycl_mul_mat` on a view of that expert's own storage (gs 104524), whose lease goes into `pp_gpu_leases` (gs 104538), and the loop's own kernels (gs 104211, 104461, 104615) copy activations and results. These lines are read at the tip of the branch that adds the prompt readers' holds (`llama.cpp-9c1l`) | `pp_gpu_leases`, and a snapshot of the extra's dispatch bundle (gs 103575-103576: the bag's leases and the table's handle), are retained to `prompt_down_dispatch_done_set ? prompt_down_dispatch_done : stream->ext_oneapi_submit_barrier()` (gs 103569-103582) before `release_prompt_down_soa_once(true)` (gs 103584), a P10 release of the transient SOA layout's leases | Not a table reader. **Event-bound** (barrier fallback): the experts' storage and the bag, ahead of its own P10 release. An exception other than `ggml_sycl_fallback_error` that leaves the path skips the retain: not traced (`llama.cpp-km62`). |
| R5d | Prompt batched dispatch in the dead `else` of `ggml_sycl_mul_mat_id`'s hybrid block: the table reads (gs 100300, 100318) and `mmvq_moe_batched_dispatch` (gs 100411) | None: the call passes no completion event, and the block retains no bundle | **Unreachable** ("Why R5d never runs" below). Made reachable, it needs its own bundle retain. |
| R5e | Preload probe (gs 79235): a boolean test of `moe_ptrs_ptr`, no kernel | | Not a reader |
| R5f | Private-test fixtures (gs 27721, 28744, 32896, 32905; the first is the loan case's gated reader) | | Test only |
| R6 | MoE join queue (uc 8860, 14473-14490; uh 4940-4946; gs 35151-35177) | It holds only host-task joins of CPU expert jobs; the header forbids device commands on it. The scatter that consumes a join runs on the stream. | Not a table reader; stream barriers order after the scatter |
| R7 | Kernels that read the table an upload returned, with no snapshot: the prompt grouped-down dispatch (gs 95618), the retained MMVQ route (gs 95909) and the hybrid arm's layout dispatch (gs 99666) | Their operand leases are retained behind a barrier on the stream (gs 95655, 95925, 99790), beside P1's table leases | **Barrier on the stream** |
| R8 | Decode direct route in `ggml_sycl_mul_mat_id` (gs 94623-94674). `ggml_sycl_moe_decode_direct_table` (gs 75213) returns the extra's table from `moe_fusion_full_local_ptr_table` (gs 74981) or, on a stamp miss or a rewritten table, from an upload (P1: `moe_fusion_build_full_local_ptr_table`, called by `ggml_sycl_moe_decode_direct_decide`, gs 75194). Its `mmvq_moe_batched_dispatch` (gs 94650-94653) hands back its completion event in `direct_event`. These lines are read at the tip of the branch that adds the decode readers' bundle hold (`llama.cpp-xhqt`) | Before the dispatch, `moe_ptr_table_bundle_hold` (gs 94649; the type at `common.hpp` 2469) takes the table's cached bundle (the bag's leases, the table's own handle and every slot's handle; no compact or missing list). Right after the dispatch, whether or not it succeeded, a block (gs 94656-94660) hands the hold `table_done = direct_event_set ? direct_event : ctx.stream()->ext_oneapi_submit_barrier()`, and the hold publishes a copy of the bundle with `retain_shared_handles_until_event_or_keep`. On any exit that has not held it, an exception after the first submission included, its destructor holds the bundle to a barrier on `ctx.stream()`. | **Event-bound** (barrier fallback), the slots' experts included, on every exit. On an exception, bound to a barrier on the stream. When that barrier or the publication itself throws, **kept** (parked, or leaked), not released, unless not even the leak can be allocated (the hold's ERROR line says which). |
| R9 | Decode pair GLU in `ggml_sycl_moe_decode_pair_dispatch` (entered from `ggml_sycl_mul_mat_id` by the one-row decode and by a pass of a few rows, `moe-rows-decode.hpp`): the gate and up tables from `moe_fusion_full_local_ptr_table` (gs 96797, 96800; re-queried at gs 96885, 96919) go to `mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa` (gs 97258; `mmvq.cpp` 19080). These lines are read at the tip of the branch that adds the decode readers' bundle hold (`llama.cpp-xhqt`) | Before the dispatch, after both tables' rebuilds and the S2 timing block, one `moe_ptr_table_bundle_hold` per table (gs 97256-97257; the type at `common.hpp` 2469) takes that table's cached bundle. After the dispatch and its timing block, whether or not it succeeded, a block (gs 97277-97282) hands both holds `table_done = glu_event_set ? glu_event : ctx.stream()->ext_oneapi_submit_barrier()`, and each publishes a copy of its bundle with `retain_shared_handles_until_event_or_keep`. On any exit that has not held it, an exception after the first submission included, its destructor holds the bundle to a barrier on `ctx.stream()`. The dispatcher's own retain in its opt-in prepack arm (below) holds the bags' leases too. | **Event-bound** (barrier fallback), the slots' experts included, on every exit. On an exception, bound to a barrier on the stream. When that barrier or the publication itself throws, **kept** (parked, or leaked), not released, unless not even the leak can be allocated (the hold's ERROR line says which). |
| R10 | Decode cached-Q8 down in `ggml_sycl_moe_decode_pair_dispatch`: the down table from `moe_fusion_full_local_ptr_table` (gs 97321; re-queried at 97376) goes to `mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4` (gs 97419; `mmvq.cpp` 20581-21263). These lines are read at the tip of the branch that adds the decode readers' bundle hold (`llama.cpp-xhqt`) | Before the dispatch, after the down table's rebuild, `moe_ptr_table_bundle_hold` (gs 97418; the type at `common.hpp` 2469) takes the table's cached bundle. Right after the dispatch, whether or not it succeeded, a block (gs 97426-97430) hands the hold `table_done = down_event_set ? down_event : ctx.stream()->ext_oneapi_submit_barrier()`, and the hold publishes a copy of the bundle with `retain_shared_handles_until_event_or_keep`. On any exit that has not held it, an exception after the first submission included, its destructor holds the bundle to a barrier on `ctx.stream()`. | **Event-bound** (barrier fallback), the slots' experts included, on every exit. On an exception, bound to a barrier on the stream. When that barrier or the publication itself throws, **kept** (parked, or leaked), not released, unless not even the leak can be allocated (the hold's ERROR line says which). |
| R11 | Hybrid decode event-chained route (`ggml_sycl_moe_hybrid_decode_event_chained`, gs 93010): the table of its own record (`moe_hybrid_decode_record`, gs 92254-92282), copied into planned scratch (gs 93217) and dispatched by `mmvq_moe_batched_dispatch` (gs 93223) | The record holds every expert's lease; a replaced or patched record's handles are retained behind a barrier on `ctx.stream()` (gs 92889, 92911, 92931, 92968) | **Barrier on the stream**, through its own record. Not the bag, so a P10 release does not touch it. |
| R12 | MMID direct route in `ggml_sycl_mul_mat_id`: the extra's table from `ggml_sycl_upload_moe_retained_ptr_table_from_batch(..., skip_host=true)` (gs 97415-97420) goes to `mmvq_submit_q1_nvfp4_aos_id_admitted` (gs 97619; `mmvq.cpp` 24584) | Its private table owner holds the table handle and each card operand's lease until the route's terminal host task releases its admission bundle ("R12's owner" below) | **Event-bound**, through its own owner; not the bag, so a P10 release does not touch it |
| R13 | Prompt oneDNN batched executor of `ggml_sycl_mul_mat_id` (the WOQ repacks and the f16 dequants): a host vector of the experts' pointers (gs 102507-102511) goes to the NVFP4, XMX_TILED or SOA batched repack (gs 102525, 102536, 102541), which copies it by value into kernel arguments (`convert.cpp` 2818-2821, 2686-2689, 2082-2085). On the f16 arm, each expert's pointer goes to its dequant, singly or in a batched launch: the batched dequant (`dequant_phase_batched`, gs 102671-102716) hands `ggml_sycl_dequant_batch_to_fp16` (gs 102701) up to 128 of them in a host array (`dequant_srcs`, gs 102683-102688), and the entry copies them by value into its kernel's arguments (`dequant_src_table`, `convert.cpp` 3139-3147, 3569-3576); no device table holds them. Until `llama.cpp-daee` that dequant read a device table of the pointers, `dequant_src_ptrs_dev`, filled once, or per phase when the window streamed. These lines are read at the tip of the branch that adds the executor's lease hold (`llama.cpp-ll1y`) | Each expert's route lease (a deferred expert's is its ring slot's handle, gs 102913), kept in `active_experts` and held by `lease_hold`, whose type is defined and whose object is declared right after the first-submission mark (gs 102338-102421). On success the leases are retained to the done marker. On any other exit, an exception included, they are retained to a barrier behind the submitted GEMMs ("R13's exits" below) | **Event-bound** on every exit, through the route's own expert leases; not the bag. When the barrier or the publication itself throws on an exception exit, **kept** (parked, or leaked), not released, unless not even the leak can be allocated (the hold's ERROR line says which); the scratch slot is then settled by the claim's own destructor, as it was before the hold |
| R14 | The Qwen4 fused decode MoE block, `ggml_sycl_qwen4_decode_moe_try` (`qwen4-decode-moe.cpp`; on unless `GGML_SYCL_QWEN4_FUSED_DECODE=0`): the gate, up and down tables from `ggml_sycl_moe_decode_direct_table` (R8's table source) go to the block's router, gate-up and down launches (`ggml_sycl::qwen4_moe::launch`), of which the last two read them. | Before the launches, one `moe_ptr_table_bundle_hold` per table (gate, up, down) takes that table's cached bundle. Right after the launches, each hold is handed the last launch's event and publishes a copy of its bundle with `retain_shared_handles_until_event_or_keep`. A launch that throws a `sycl::exception` after an earlier one was queued drains the queue inside `launch` (a host wait, on the throwing path alone, which covers the dense weights' leases too) and leaves through the holds' destructors, which hold each bundle to a barrier on `ctx.stream()`. | **Event-bound** (the last launch's event; the launches share one in-order stream), the slots' experts included, on every exit. On an exception, bound to a barrier on the stream. When that barrier or the publication itself throws, **kept** (parked, or leaked), not released, unless not even the leak can be allocated (the hold's ERROR line says which). |

**Why R5d never runs.** `const bool moe_hybrid_with_plan` is declared once (gs 97960). The outer
`if (moe_hybrid_with_plan) {` (gs 98239-100616) opens a second `if (moe_hybrid_with_plan) {` (gs 98246-99942), so that
`if`'s `} else {` ("Standard (non-hybrid) per-expert dispatch", gs 99942-100614) never runs.

**R9's prepack arm.** The pair GLU dispatcher retains the tables' leases only in its gate/up prepack arm (`mmvq.cpp`
19604-19649), taken only when `GGML_SYCL_MOE_GATEUP_PREPACK` is set non-zero (`mmvq.cpp` 1014-1016, read at 19466).
That retain (`mmvq.cpp` 19604-19614) holds the two tables' handles and leases among its handles, which the caller's
cached bundles also hold.

**R12's owner, traced to its release.**

1. `canonical_allocation_integration::bind` copies each card operand's lease into a counted owner, and `retain` does
   the same for the table handle (gs 97435-97446; `mem-handle.cpp` 1179-1217); `graph_private_table_owner::create`
   holds them all (gs 97448-97451).
2. `workspace_admission_authority_issuer::direct` (gs 97515; uc 578-610) moves the owner into the authority's state;
   `unified_cache_admit_moe_mmid_workspace` (gs 97525) moves that into the admitted bundle's `common_authority_` (mw
   1650), and the bundle moves into `completion->bundle` (gs 97536).
3. Before any kernel is submitted, `mark_possible_submit()` (gs 97565; mw 957-979) also parks the authority in each
   workspace slot's `quarantine_authority`.
4. On success, the host task submitted after `last` (the kernel, the output copy and the host scatter) calls
   `terminal_release()`, which releases only once the terminal armed with `last` is ready (mw 1011-1055), and then
   empties `completion->bundle` (gs 97678-97715).
5. On failure: before the mark no kernel exists, and the owner drops with the route's locals or inside the admission.
   After the mark, the catch drains the queue (gs 97737) before recovery (gs 97744). A refused release or a failed
   drain leaves the owner in the quarantined slots until `recover_quarantined` frees them (mw 1752).

**R13's exits, traced from the first submission to the retain.** The executor is the lambda `try_pp_onednn_f16_batched`
(gs 101635-103432); these lines are read at the tip of the branch that adds its lease hold (`llama.cpp-ll1y`).

1. The leases. MXFP4's WOQ arm reads no ring window (`pp_stream_windowed` needs `!pp_woq_arm || pp_woq_nvfp4`, gs
   101859-101861 at that tip, where it needed `!pp_woq_arm`; Inkling Task 29f2 (llama.cpp-8rmg)), so each of its
   experts is a card expert: the route's lease, a copy of the resolved operand's (gs 95064), moves into the expert (gs
   101959) and the expert into `active_experts` (gs 101977), a local of the lambda (gs 101816). On the f16 arm, and on
   NVFP4's windowed WOQ arm since Inkling Task 29f2 (llama.cpp-8rmg), a deferred expert, a host expert of an op that
   reads ring windows, takes its ring slot's handle as its lease in the phase loop (gs 102913). `active_experts` grows
   nowhere after the first submission.
2. The queue. Each repack is given `ctx.stream()` (gs 102526, 102538, 102543) and submits on it (`convert.cpp` 2106,
   2126, 2706, 2726, 2831; the shape-gate fallbacks pass it on, 2066 and 2675), after copying the vector by value into
   its kernel arguments (`convert.cpp` 2082-2085, 2686-2689, 2818-2821; the fallbacks' own copies at 1635-1638 and
   2351-2354). The dequants submit on `stream` too. The lambda's `stream` is that queue (gs 96471).
3. The hold. Right after the first-submission mark (gs 102338), the lambda defines `pp_onednn_batched_lease_hold`
   (gs 102350-102417) and declares `gemm_events` and then the hold, `lease_hold` (gs 102420-102421), before the first
   submission, the packed-row upload (gs 102425-102427). It is declared after `active_experts`, the scratch claim (gs
   102208) and `gemm_events`, so an unwind destroys it first, while all three still exist. Its constructor reserves
   room for every lease. `hold_until(event)` moves each valid lease into that room and publishes it with
   `retain_handles_until_event_or_keep`, which leaves the vector whole when it throws, and only then marks the leases
   held. `drain()` submits a barrier on `gemm_events` (a plain barrier when no GEMM was submitted), holds the leases
   to it, and then finishes the claim, whose marker follows the barrier on this queue. The barrier is a command on
   `stream`, an in-order queue, so it completes after every repack and dequant queued before it, those of a phase that
   throws before its GEMMs are submitted included; its wait list adds the GEMMs, which that order does not cover.
   Nothing in the hold waits.
4. Success. `done` (gs 103353) is `ggml_sycl_submit_marker` on that queue: a `single_task` on an in-order queue, else
   a barrier with no wait list (`common.hpp` 850-858). Either completes after every command queued before it there,
   the repacks and the dequants included. The claim records `done` (gs 103355). The prompt-down release (gs
   103358-103359) runs while `active_experts` still holds the leases, and `retain_expert_leases_until(done)` (gs
   103360, or 103373 when no release runs) forwards to `lease_hold.hold_until` (gs 102825-102827).
5. Failure and decline. An exception in the GEMM stage's try (gs 103008-103066) and a declined scratchpad (gs
   103072-103073) both go to `gemm_stage_failed`, which drains (gs 102846) before its throws (gs 102859, 102870) and
   its `return false` (gs 102872). The drain is `lease_hold.drain()` (gs 102832-102834). A barrier on `gemm_events`
   completes after each GEMM, each of which was submitted with `{ deps_in }` (gs 103034, 103043, 103053), a plain
   barrier submitted after the repacks and the phase's dequants (gs 103009). The deferred-expert declines (gs 102894,
   102901, 102906, then the phase loop's `return false` at 102966) drain the same way, on the f16 arm and on NVFP4's
   windowed WOQ arm, whose phase repacks the window's slots before its read gate; MXFP4's WOQ arm never takes them
   (Inkling Task 29f2 (llama.cpp-8rmg)). Once drained, a decline of a node the direct MMID route deferred re-enters
   that route instead of throwing (`pp_batched_drained`); the GEMM stage's failure still throws.
   The `Q8_0` staged-dot arm (`staged_dot`, added after those lines were read) has one more reader: `pp_q8_dot` takes a
   deferred expert's pointer by value into a plain kernel on the same stream, so `done` and the drain's barrier cover it
   too. On that arm `dequant_phase_batched` returns before any launch and leaves every expert to the per-expert loop.
6. The exception exit. Any other exception after the first submission unwinds through `lease_hold`'s destructor (gs
   102372-102391), which drains as step 5 does on any exit that has not held the leases. The calls that can throw there
   are many; among them a later launch of a repack or a dequant, the profile markers and the kernel profiler's record,
   the activation gather, the barrier after the GEMMs, the compare block's allocations and host calls, the log-entry
   copies, the scatter, the done marker, the releases, and the drain's own barrier and publication. When the barrier or
   the publication throws inside the destructor, its handler keeps the leases (`keep_handles_after_failed_wait` parks
   them, or leaks them when they cannot be parked; only when not even the leak can be allocated are they released with
   the hold) and says so at ERROR. It does not finish the claim: the claim's own destructor records its plain marker or
   releases the slot unused (gs 1951, 2012-2024), as it did before the hold. A throw from the success path's own
   publication leaves the leases in the hold's vector, not held, and the destructor drains again. The exception then
   goes on unchanged: a resource-exhaustion error reaches `ggml_sycl_mul_mat_id`'s handler (gs 104699), which runs the
   CPU fallback (gs 104709), and any other `sycl::exception` is a fatal exit there (gs 104729); the leases outlive the
   queued dequants and repacks either way, unless not even their leak could be allocated. An exception of another type,
   a `ggml_sycl_fallback_error` or a `std::bad_alloc` or `std::system_error` from a publication, passes that handler,
   which takes only `sycl::exception`, and reaches `ggml_sycl_compute_forward_impl`, which runs the node (gs 107878)
   inside its function-try-block: a `ggml_sycl_fallback_error` is rethrown there (gs 108145-108146) toward
   `ggml_backend_sycl_graph_compute`'s catch (gs 135360), which waits for the queue, clears the cached graphs and
   returns `GGML_STATUS_FAILED`; any other `std::exception` is rethrown while a graph is being recorded and is otherwise
   a fatal exit (gs 108177-108184).

R8, R9 and R10 submit on `ctx.stream()` (`mmvq.cpp` 17682, 19138, 20626), an in-order queue. The event each hands back
completes after its kernels that read the table: R8's is its last kernel's, or the join marker after its chunks
(`mmvq.cpp` 18839-18844); R9's is the Q8 artifact's publish, submitted with the kernel's event as a dependency, or else
the kernel's (`mmvq.cpp` 20268-20329, 20402-20407); R10's is its down kernel's, or the join marker after its chunks
(`mmvq.cpp` 21254-21259). R2 calls R8's dispatcher, so its `completion_event` is that same event. R1 submits its
compact-list build and its kernels on the entry's `stream`, `ctx.stream()`, and hands its hold one barrier on it after
them (row R1 cites the lines, at its own base). The pair GLU and cached-Q8 down dispatchers also run in the retained
prompt fusion executor (gs 95212, 95239). That caller passes P8's retained tables and holds their handles and role
leases in its owner bundle (gs 95158-95188) until its terminal event, so it is not a reader of the bag.

R5a submits on `ctx.stream()` too, through the kernel profiler's wrapper, which returns the event its lambda returns
(`sycl-kernel-profiler.hpp` 136-143; under `GGML_SYCL_KERNEL_PROFILE` it records that event first). The lambda returns
the submitter's `last`. The submitter launches the tokens in chunks, each after the one before it (`h.depends_on`,
`moe-bf16-direct.cpp` 50-51, 180-191), and hands out the last chunk's event (192), so `kernel_event` completes after
every launch that reads the table, on any queue. A refused submit returns false before its first launch (165-171, as
`moe-bf16-direct.hpp` 57-59 states) and leaves `kernel_event` default, which is complete: on that path the retain lets
the bundle go once the drain worker reaches it, and no kernel reads the table. R5a keeps its snapshot beside the
bundle. Every writer of the bag or of the table's handle drops the cached bundle today (the setter for P1 and P2, P5,
P10, P11, P12 and `ggml_sycl_ensure_moe_ptr_table`), so the bundle holds what the snapshot holds; but the pins hold only
the slots' writers to that, so the snapshot stays as the cover that does not rest on it, and it carries the ids' handle.

R8, R9 and R10, the default decode readers, held nothing of their own until `llama.cpp-95je` gave each its retain, and
R5a held only a snapshot of the bag and the table's handle. The extra holds the experts they read in three places, each
a counted `mem_handle`: the slot's handle in `moe_expert_handles`, "the canonical table view and lifetime source"
(`common.hpp` 4476-4477; stored at gs 74229); the expert's storage records (`moe_expert_storage_handles`); and the bag,
which holds only the latest upload's slots (gs 74240). `drop_expert_entries_for_tensor_layout` skips an entry whose
in-use count is not zero (uc 13116), so an entry stays while any of them holds it. Two layout releases empty all three
in place and then drop the entries, with no barrier:

- `ggml_sycl_release_moe_tensor_layout` (gs 77853): the bag through P10 (gs 77865), the slot and the records through
  `forget_moe_storage_handle_on_device` (gs 77880; `common.hpp` 4343-4387), then the drop (gs 77906);
- the subset release `ggml_sycl_release_moe_expert_layout_subset` (gs 77767): the bag through P10 (gs 77782), then
  `take_moe_storage_handle_on_device` (gs 77804; `common.hpp` 4389-4435), which empties the slot and moves the record
  into a loop local that dies before the drop (gs 77831).

The tiled-target release's own P10 call (gs 78132) strips only the bag: the slots and records still hold those experts.
Before the retains, a layout release that ran while one of these kernels was still queued left the experts it reads with
whatever order their entry's free has ("P10's entry release" above), all of them for R8-R10, those only a slot held for
R5a and for R1's and R2's successes, and all of them on R1's and R2's refusals after work that reads the table was
queued: an arena-owned entry goes back to its zone at once. Each of the four decode readers, and the prompt readers R1
and R2, now takes its table's cached bundle into a `moe_ptr_table_bundle_hold` before its dispatch (R1: before its
compact-list build). Right after the dispatch, whatever it reported, the hold publishes it to the dispatch's event, or,
for R2 and R8-R10, to a barrier on `ctx.stream()` when the dispatcher set none; R1 hands it one barrier on its stream
after its kernels. R14 takes its three tables' bundles before its first launch and publishes them to the last launch's
event. On every other exit, an exception or one of R1's refusals included, the hold's destructor publishes
it to a barrier on that stream (rows R1, R2, R5a, R8-R10, R14). The bundle holds the bag's leases, the table's own
handle and every slot's handle ("The cached bundle" above). The slots' handles are what make it every expert the table
names: the full-local table is checked against the slots, and a slot an earlier upload wrote has no lease in the bag.
Neither the dispatchers (`mmvq.cpp` names the slots once, a read at 1850; `moe-bf16-direct.cpp` not at all) nor the MMVQ
entry, nor anything between a hold's declaration and its dispatch writes a slot (the hold directly precedes the
dispatch, or R1's compact-list build), no other thread writes one there (a premise, not traced, named after the
slot-writer table above), and every slot writer drops the cached bundle, so the bundle a reader holds was built from the
slots its kernel's table was uploaded from. The one table write that was taken from the storage records, not the slots
(P7's), could not run and is removed. A record and its slot need not name the same entry, and do not always: what a
table names comes from the slots alone ("Where a table's contents come from" below). Each handle in the bundle is a
counted holder, so a drop that runs before the kernel is done skips the entries it holds (uc 13116), as long as nothing
resolves that handle in place after its entry was retired ("A slot as a counted holder" below). Whether a layout release
can run while one of those kernels is queued was not traced; if one does, the held bundle still holds every expert that
kernel's table names. R5d is still unreachable; made reachable, it needs its own bundle retain.

**Where a table's contents come from.** Read at master d4afdf0442, by function and quoted text:

1. The extra's device table (`moe_expert_ptrs_handle`) receives bytes in two ways only. One is a copy of the host
   payload, `ggml_sycl_copy_payload_to_handle_async(..., moe_expert_ptrs_handle[device], 0, ptr_payload.data(), ...)`,
   in P1 (tagged "moe_transient_ptr_table") and in P2 (tagged "moe_ptr_table_update"). The other is a zero fill in
   `ggml_sycl_ensure_moe_ptr_table`: `mem_fill_async` on the handle when the views are rebuilt at the same size, and
   `mem_fill_async` on a preallocated slice or `mem_fill` on a new allocation before either is swapped in. Every zero
   fill comes with new views from `ggml_sycl_build_moe_table_views`: each slot empty, each payload entry null. Outside
   these, only a private-test fixture (`ggml_sycl_q1_nvfp4_test_write_expert_slot`) writes a table.
2. Every writer of a payload entry writes, in the same step, the slot handle the pointer was resolved from, or clears
   both. P1 stores `expert_handles[slot] = handle;` and `ptr_payload[slot] = resolved.ptr;` from one
   `handle.resolve(device)`, or leaves both when the slot already holds that entry at that pointer (`same_entry`), and
   its null-expert arm clears both. P2 empties both vectors, and its `install_table_handle` stores a handle and the
   pointer that handle resolved to; its restore guard (`moe_ptr_table_update_guard`) writes back its saved copies of
   both vectors together. P5 (`ggml_sycl_drop_lent_expert_views`), `forget_moe_storage_handle_on_device` and
   `take_moe_storage_handle_on_device` clear a slot and null its pointer together. P11 swaps out the slots and the bag
   and marks the table invalid, and the next `ggml_sycl_ensure_moe_ptr_table` rebuilds both views with a zero fill,
   since their sizes no longer match.
3. A staged ring slot is the one exception, by design (P6): P1 clears its slot and records its pointer, and
   `ggml_sycl_moe_stream_release_payload` nulls that pointer, and marks the table stale, once the ring is given back. It
   nulls only an entry whose slot is empty.

So every non-null table entry outside the ring is the pointer of the entry its slot names, and the cached bundle takes
every slot. A record and its slot may name different entries: a slot that the route's cache fallback filled has no
record, and an expert moved to the card can keep a host record. Neither makes a table name an entry its slot does not.
Steps 1-3 were read. That no other function writes the payload or the table is inferred from the writers found by the
fields' names (`moe_expert_ptr_payload`, `moe_expert_ptrs_handle`, and the local references P1 and P2 bind to them).

**A slot as a counted holder.** A `mem_handle` keeps the count it took until it is destroyed or overwritten, or until
it is itself resolved after the cache generation has moved. That resolve goes through `resolve_slow`, which asks
`acquire_entry_lease` again; that refuses a retired entry, and the handle then drops its own count and answers null.
No production code resolves a slot in place: the full-local probe, the cached bundle's builder, `forget_` and `take_`
work on a copy. A copy of a slot whose entry was retired after a generation move answers null, so `forget_` and `take_`
leave that slot, its pointer and the table's valid flag alone, and the slot holds the entry until it is rewritten: an
over-hold, not a free. Resolved in place, and so dropping their hold on a retired entry, are the bag (P10's scan), the
storage records (`forget_`, `take_`, `remember_moe_storage_handle`, `resolve_moe_storage_record`), the batch's shared
operand leases (`make_moe_batch_view`), the cache's direct-stage mirror (`resolve_expert`), and the update's restore
guard (`release_old_layout`, on its saved copies). On an exit before `commit()` that guard writes those copies back
into the slots, so a slot whose entry had been retired would come back holding nothing beside its pointer. No path was
found that leaves a slot naming a retired device entry: P5 clears the slot by key when an expert moves or is evicted,
and the optional-layout yield (P9) skips an entry that a reader other than the cache's mirror leases
(`optional_layout_yieldable_locked`). The other retires (a rejected publication, the preload's, a load abort's, and the
host copies `copy_host_triplet_to_device` retires) were not traced for it. A revive (`unretire_entry_locked`) keeps the
entry, its key and its pointer and moves no generation. A slot that named the entry resolves to its pointer before the
retire; while the entry is kept, a copy answers that pointer until the cache generation moves and null after, while the
slot keeps its count; after the revive a copy answers the same pointer again. No reader's staleness check rests on a
generation move for unchanged bytes, and no production retire keeps an entry for a revive (only tests pass
`expert_retire_revival::REVIVABLE`).

R13 holds its leases on every exit through its lease hold, and R1, R2, R5a, R8-R10 and R14 hold their tables' bundles
through `moe_ptr_table_bundle_hold`, both with no host wait, where R5b's guard and R12's catch drain with a host wait.
R3 holds its batch's leases and its scratch behind a barrier on every failing return after its token sort was queued,
through its work hold, with no host wait added, and keeps them (parked, or leaked) when that barrier throws or an
exception leaves its function; R3b, its per-expert fallback, is removed.

## Epoch-refcounted transient zones (llama.cpp-2757 / iiff Option C)

**Background.** `llama.cpp-iiff` set out to delete the SYCL backend's bulk
zone resets (`unified_cache_zone_reset`, `unified_cache_host_zone_reset`,
`unified_cache_reset_scratch_pool`) outright, on the owner's ruling that
"memory is freed only when references reach zero; the zones should not reset
at all." `llama.cpp-37ba`'s audit (see its tracker comments) found that
mandate cannot be executed as a blanket removal: the Phase-0 escape
inventory's "0 live at reset" reading proves the *registry* is empty, not
that the *physical bytes* were ever individually returned to the allocator.
For a subset of zones — the VRAM scratch bump pool covered here, plus host
SCRATCH/STAGING and the oneDNN scratch pointers covered by later steps — the
codebase's own comments say outright that the bulk reset is the *only*
reclaim path (`return_scratch()`: "we don't actually free individual
allocations"; `unified_free_record()`: "SCRATCH/STAGING host zones:
reset-only by design — freed by host_zone_reset()"). Deleting the reset for
those zones without first giving them a real per-allocation release path
would not produce correctness — it would produce the exact unbounded memory
growth this document's "never add forced eviction ... to reclaim memory that
still has a live handle" rule exists to prevent, just approached from the
opposite direction (no reclaim at all, rather than reclaiming too eagerly).

**The design: keep the bump allocator, refcount the epoch, rewind on zero.**
Rather than replace the allocator or replace the reset, give each reset-only
zone (or pool) a small ring of equal-sized **regions**, and a **live-handle
counter per region** — the region's *epoch*:

- **Each region is sized at the caller's full requested capacity, not a
  fraction of it.** `reserve_scratch_pool(pool_bytes)` gives every region
  `pool_bytes` (total footprint = `kScratchPoolRegionCount × pool_bytes`),
  rather than splitting `pool_bytes` across the ring. This was a deliberate
  fix during step 1's review: `pool_bytes` is the sizing contract callers
  already plan and unit-test against as one epoch's full capacity (e.g.
  `unified_cache_reserve_moe_q8_1_scratch()`'s Q8_1 demand sizing) — dividing
  it by the region count would silently halve what a caller asked for the
  moment a production caller exists, turning "ring adds rotation headroom"
  into "ring steals half the requested capacity." The ring is *additional*
  memory bought for the ability to linger a still-live epoch, not a
  reslicing of the capacity the caller already sized for. The tradeoff is
  paid explicitly, as a larger real allocation, rather than paid silently as
  reduced usable capacity.
- The bump allocator itself is unchanged: allocation is still a lock-free
  `fetch_add` on an offset, same as before.
- Every allocation from a region increments that region's counter; every
  release (`return_scratch()` and its future host-zone/oneDNN equivalents)
  decrements it. This is the literal reading of the owner's ruling — "memory
  is freed only when references reach zero" — applied at **region
  granularity** rather than per-byte-range, which is exactly the *RC
  regions* pattern from Gay & Aiken (PLDI'01): a region is freed as a whole
  once its reference count returns to zero, giving O(1) release cost with no
  per-object bookkeeping. 4 bytes (or here, one `std::atomic` counter) per
  region is the whole overhead.
- At the point the old code called the bulk reset (still the same call
  site — see Migration below), the region's counter decides the outcome:
  - **counter == 0**: every allocation from this epoch was already
    released. Rewind the region's offset to 0 in place. This *is* the
    reset now — a consequence of the last release reaching zero, firing at
    the same instant the old unconditional reset used to fire, with
    identical behavior in the steady-state case (which the Phase-0 audit
    proved is the overwhelming majority: single-model workloads showed 0
    live at every measured boundary).
  - **counter != 0**: something outlived this epoch. The region is left
    **untouched** — any pointer still held into it stays valid, because
    nothing physically happened to its backing memory — and the *next*
    region in the ring becomes current for the new epoch. This is the
    **VMA linear-allocator pattern** (`vmaCreateVirtualBlock` release-all,
    or the simpler "linear pool" idiom): reset normally means "rewind to
    the start," but a still-referenced allocation forces a fresh pool
    instead of corrupting the old one.
  - **every region in the ring is still live**: refuse the rotation,
    loudly, in exactly the same style as the existing `host_zone_settle()`
    / `zone_settle()` "refusing ..." guards (named `host_zone_reset()` /
    `zone_reset()` before `llama.cpp-37ba`'s naming split) — never wrap
    onto a region that is still referenced, which would be reclaiming a
    live handle by another name.
- The assert-only Phase-0 audit machinery (`zone_reset_audit_*`,
  `zone_audit_site_visit`) is unchanged and is exactly what names the
  leaking site when a region lingers: the audit already distinguishes
  "visited and clean" from "visited and live," and a lingering region is
  visible in its `visits_with_live` / cohort inventory the same way a
  registry-based zone's live entries are. No new instrumentation is
  needed — the region counter *is* what the audit reads at that boundary.
- **Deferred GPU work — event-retained epochs.** A region can outlive its
  graph not because of a bug but because its last consumer is still an
  in-flight SYCL event (a kernel that hasn't completed, an async copy still
  draining). The existing `retain_handles_until_event()` mechanism is the
  hook for this: an epoch whose only remaining "release" is a pending event
  registers itself there instead of releasing synchronously, and the region
  decrements (and becomes reclaimable) when the event actually completes.
  This is the same shape as a GPU frame-arena recycled on a fence in a
  double/triple-buffered renderer — the region is a "frame," and it can't be
  reused until the GPU is provably done with it, which is exactly why the
  ring needs a *minimum* of two regions (current + linger) rather than one.

**The failure-mode inversion this produces is the point, not a side
effect.** The scheduled reset's failure mode was silent, forced
invalidation: it reclaimed a zone's memory on a clock, and a raw pointer
still aliasing that zone became a use-after-free the instant the reset fired
— the exact bug class (`llama.cpp-oze0`, `skgik`, `mqxer`, `FaultLevel=4`)
that motivated this epic in the first place. Under epoch refcounting, the
same escape produces the opposite failure mode: the memory is never
force-freed out from under a live pointer (it lingers), and the escape shows
up as a WARN in the audit/rotation-refusal path — a diagnosable alarm
instead of a silent corruption. This is strictly the tradeoff the parent
epic asks for: "an abort is a bad outcome that tells you; a leak is a bad
outcome that does not" — and epoch refcounting turns the leak into a *told*
outcome, because a lingering region is observable (it shows as still-live in
the audit) rather than truly unbounded and invisible growth.

**The policy generalizes; the implementation, deliberately, does not.** What
step 1 (below) actually validated is a *policy*: per-epoch live counter,
rewind-on-zero, rotate-on-live, refuse-on-exhaustion, never force-reclaim.
That policy applies unchanged to every reset-only population this epic
covers. `scratch_pool_region` — a contiguous ring of equal-sized regions
addressed by `off`, located by address-range membership in
`scratch_pool_region_of()` — is not that policy; it is one *shape* the
policy can take, and it is specific to a single contiguous bump-pool
allocation. The other two reset-only populations this document's migration
order covers have different shapes, and forcing them through
`scratch_pool_region`'s shape would be wrong, not just inconvenient:

- **Host SCRATCH/STAGING zones (step 2).** These are TLSF-arena-backed, with
  every allocation already individually registered — `host_zone_settle()`
  (named `host_zone_reset()` before `llama.cpp-37ba`'s rename; see "Why"
  above and the canonical contract) walks `g_runtime_alloc_registry`
  per zone, not a bump offset. There is no single contiguous span to carve
  into address-range regions and no `off` to rewind: the epoch tag belongs
  on the *registry record* for each allocation (an epoch id alongside the
  existing `alloc_id`/`cohort`/`role`/`category` fields), and "rewind" means
  something different for a TLSF allocator than it does for a bump pointer.
- **oneDNN scratch pointers (step 3).** `onednn_weights_scratch_` and
  `onednn_activations_scratch_` are exactly two named pointers, not a pool of
  interchangeable allocations at all. Epoch tracking here is a live count
  *per pointer* (or, equivalently, folding the same counter into the
  `mem_handle` these pointers should hold once converted off the raw-pointer
  pattern this document's earlier section already flags) — there is no ring
  to rotate through and no address-range lookup to perform.

A shared `epoch_region`-style struct is therefore **deliberately not
extracted** out of step 1's implementation. Sharing a struct across three
populations that disagree on "where do allocations live" and "how is an
allocation's region found" would either force two of the three into an
address-range model they do not have, or bloat the struct with fields only
one shape uses. What step 2 and step 3 inherit from step 1 is the *policy*
above, expressed in whatever data structure each zone's existing allocation
tracking already uses — not `scratch_pool_region` itself, and not a common
base type it should be refactored into.

**Migration order (each step lead-verified on hardware before the next).**
llama.cpp-37ba's per-symbol audit is the map of which reset-only populations
exist and how large their blast radius is if converted incorrectly;
these steps convert them from smallest/safest to largest/most load-bearing:

1. **VRAM scratch bump pool** (`llama.cpp-2757`, this doc's section origin) —
   `unified_cache::get_scratch()` / `return_scratch()` /
   `scratch_pool_epoch_boundary()` (named `reset_scratch_pool()` before
   `llama.cpp-37ba`'s rename) in `unified-cache.cpp`. Chosen first because it
   has no production caller
   today (only `tests/test-sycl-moe-q8-scratch.cpp` exercises it) — the
   mechanism is validated on the lowest-stakes zone before it is trusted with
   a zone that real inference traffic depends on.
2. **Host SCRATCH/STAGING zones** (`llama.cpp-lbm3`) — the zones
   `unified_free_record()` documents as "reset-only by design," with real
   production callers (MoE CPU-expert pools, staging buffers, `get_rows`
   indices). This is where the mechanism has to handle actual escape
   cohorts, not just a test harness.
3. **oneDNN scratch pointers** (`llama.cpp-67c2`) — `onednn_weights_scratch_`
   / `onednn_activations_scratch_`, which today are raw pointers managed
   entirely outside `mem_handle` (no registry entry at all), converted to
   real epoch-tracked handles so the existing `zone_boundary_check(vram_zone_id::ONEDNN)`
   call site (`zone_reset(vram_zone_id::ONEDNN)` before `llama.cpp-37ba`'s
   rename) in the scratch-reservation path stops being the *sole* reclaim
   mechanism for their own previous allocation.
4. **Reconcile the reset call sites** (`llama.cpp-37ba`) — originally planned
   as literal deletion of the reset functions, keeping only the boundary
   asserts. Executed instead as a per-symbol audit once steps 1–3 landed: see
   "Step 4: reconciling the reset call sites" below for what that audit
   found. Summary, because it changes what "done" means for this step: every
   remaining call site is *already* a provable no-op for the zones this epic
   targets (steps 1–3's own conversions made the reclaim happen elsewhere, so
   the call is now the assert Phase 3 asks for, not a scheduled reclaim) —
   there is nothing left to delete without also deleting the observability
   Phase 3 requires keeping. The zones with a call site that is *not* a
   no-op (KV, RUNTIME) were never in this epic's audited scope to begin with.

See [`docs/design/sycl-canonical-memory-architecture.md`](../design/sycl-canonical-memory-architecture.md)
for the enforceable allocator/pointer-resolution contract this mechanism
must continue to satisfy — in particular, a region's bump pointer is never
exposed as a stored raw pointer outside the immediate `get_scratch()` /
`return_scratch()` pair, matching the "raw pointer is only a transient view"
rule above.

### C2 implementation: host SCRATCH/STAGING zones (`llama.cpp-lbm3`)

Step 2 converts `unified_free_record()`'s "SCRATCH/STAGING host zones:
reset-only by design" fall-through — every SCRATCH allocation with
`role != EXPERT_STAGING` and every STAGING allocation with
`cohort != staging_buffer_pool` — the same defect class step 1 fixed for the
VRAM scratch bump pool, but on TLSF rather than a bump pointer. This
subsection settles the three design questions the ticket posed, and states
explicitly which parts of step 1's *implementation* (not its policy) do not
carry over, per the "policy generalizes; the implementation, deliberately,
does not" rule above.

**Q1 — what is "rewind" for a TLSF-backed zone, and is release batched or
immediate?** Immediate, per-record `host_zone_free()` at the instant a
`mem_handle` releases — not batched to "epoch death" the way a candidate
design might defer individual frees until a zone's last outstanding
allocation clears. The two options were weighed explicitly:

- **Per-record free at release** (chosen). Every SCRATCH/STAGING allocation
  now takes the same `host_zone_free()` path the WEIGHT/KV/EXPERT_STAGING/
  staging_buffer_pool carve-outs already used pre-C2 — the fix is simply
  widening that carve-out to cover the rest of the population, in a third
  `unified_free_record()` branch kept textually separate from the untouched
  carve-out — the existing WEIGHT/KV/EXPERT_STAGING-in-SCRATCH/
  staging_buffer_pool-in-STAGING code path is left exactly as it was, and the
  new population-widening logic lives entirely in its own branch alongside it,
  rather than folding the two together.
- **Batched-at-epoch-death** (rejected). This would mirror step 1 more
  literally — hold released allocations until a whole epoch's live count
  reaches zero, then free them as a group — preserving whatever locality
  bump-pointer-style batching buys.

The deciding fact is structural, not a performance tradeoff: **step 1's bump
pool needs batching/rotation because a live allocation blocks the *offset*
behind it** — rewinding while anything is still outstanding would hand out
already-referenced bytes again, so C1 opens a fresh region rather than touch
the live one. **TLSF has no such conflict.** A new `host_zone_alloc()` call
is satisfied from whatever the zone's free list currently holds, completely
independent of which allocations from which epochs are still outstanding
elsewhere in the same zone. There is no address range for a live allocation
to "block," so there is nothing for batching to protect. Given that, batching
only adds a deferred bookkeeping structure (which released-but-not-yet-freed
records belong to which epoch) with no corresponding benefit — and per
`llama.cpp-2757` comment `c-6ngo`, per-call TLSF free is ~350 ns, noise
against graph execution time, and these zones do not fragment under many
small frees (9 of 11 zone/capture pairs measured `largest_free`
`first == last == min`). Per-record free is simultaneously the purer literal
reading of "freed only when references reach zero" *and* the simpler
implementation — the two considerations point the same way.

One consequence follows directly: because release already reclaims
unconditionally, `host_zone_settle(zone)`'s prior bulk
`host_arena_->zone_reset(zone)` call is retired for SCRATCH/STAGING, not
merely gated. In the clean case (`live_allocations == 0`) there is nothing
left in the zone for a bulk reinitialization to reclaim — every byte was
already individually returned by the record that used to occupy it.
"Rewind-on-zero" for TLSF is therefore the empty action, not a rewritten
one: `host_zone_settle()`'s remaining job is exactly the refusal check it
already had (`live_allocations > 0` → refuse, unchanged), which is now its
*entire* job for these two zones, reached through `host_zone_boundary_check()`
(`llama.cpp-37ba`'s naming split). KV — the only other zone this function
resets — is unaffected: it was already in the individually-freeing carve-out
before this ticket, and still reaches a real `host_arena_->zone_reset(KV)`
call, through `host_zone_reclaim()`.

**Q2 — epoch granularity: per-zone or per-zone-per-graph?** Per-zone,
advancing at the same graph-boundary call sites step 1's regions rotate at
— `host_zone_settle(zone)` bumps a single monotonic `g_host_zone_epoch[zone]`
counter on every call, refused or clean, exactly mirroring where C1 opens a
new region. The counter is **global, not per-`unified_cache`-instance**,
because `host_zone_settle()`'s own live scan already has no device filter
(host zones are shared across devices in this codebase, unlike the VRAM
zones) — matching `g_runtime_alloc_registry`'s existing device-agnostic
scope rather than introducing a new per-device split the surrounding code
doesn't have.

Unlike step 1, this counter **does not gate anything**. C1's region epoch
decides which physical region is "current" for new allocations to land in;
TLSF allocation never routes by epoch at all (see Q1), so there is nothing
for the counter to decide. `alloc_handle::epoch_id`, stamped from the
counter at allocation time, exists purely so a stuck refusal can report how
many graph boundaries the offending allocation has survived
(`oldest live epoch=... boundaries stale=...` in the WARN) — a diagnostic
step 1's design doc asked for explicitly ("the epoch tag belongs on the
registry record... alongside the existing `alloc_id`/`cohort`/`role`/
`category` fields") that step 1 itself had no use for, since C1's regions
are identified by address range, not a stamped id. No new audit-structure
field was added: `zone_audit_live_entry`/`zone_audit_site_visit` are
untouched, matching this document's "no new instrumentation is needed"
guidance for the mechanism generally — the epoch age is text in the
existing refusal `GGML_LOG_WARN`, not a new structured/tested column.

**Q3 — how many concurrent epochs before refusal, and what bounds growth
while one lingers?** No bound is enforced, and none is needed, for a
structural reason rather than a policy choice: step 1's ring needed an
exhaustion refusal ("every region in the ring is still live") because a
bump pool has a *fixed number of interchangeable regions* and running out
of clean ones means the next allocation has nowhere to go. TLSF has no such
resource to exhaust — an allocation from a zone with ten lingering epochs
and an allocation from a zone with zero both resolve identically, against
whatever the free list currently holds. So "how many epochs can linger" is
answered the same way it always was pre-C1: by the zone's actual configured
capacity (`host_zone_grow`/budget), not by a ring size. A lingering epoch is
exactly a lingering `mem_handle` — the same condition this document's
ownership rules already require diagnosing and fixing at its source, not
capping. What C2 adds is that the (now epoch-attributed) refusal WARN makes
a stuck epoch's *age* directly legible, which the pre-C2 code — reporting
only a live count, with no notion of "since when" — could not.

**Event-retained epochs.** Traced rather than assumed: `mem-handle.cpp`'s
`retain_handles_until_event()` (both its background-drain-worker path and
its `graph_lifetime_retention_active()` command-graph path) defers only the
`mem_handle` vector's destruction — which is what eventually reaches
`unified_free_record()` — until the retained event completes or
`release_graph_retained_handles()` runs. Since C2's reclaim IS the
individual free (unlike C1, nothing is decremented separately from it —
see Q1), and that free only ever executes when the handle's real lifetime
ends, in-flight BCS DMA staging already respects the epoch correctly
through this existing machinery with no additional integration required
— there is no separate "epoch" state
for `retain_handles_until_event()` to know about or preserve.

**What this means for the shared `epoch_region`-style struct question.**
Step 1 already declared that no shared struct should be extracted across
the three populations. C2 reinforces why: it needed no ring, no
address-range lookup, and no rotation-refusal at all — three of C1's four
structural elements (region, `region_of()`, ring) don't exist here, and the
fourth (the live counter) exists in a different form (per-zone atomic plus
the pre-existing registry scan, not a `std::atomic<int64_t> live` per
region). The only thing step 2 inherited from step 1, as promised, was the
policy sentence, not any code.

### C3 implementation: oneDNN scratch pointers (`llama.cpp-67c2`)

Step 3 converts `onednn_weights_scratch_` / `onednn_activations_scratch_`
(`unified-cache.hpp`, alongside their `_size_`/`_owner_` siblings), the
reservation logic in `unified_cache::reserve_onednn_scratch()`
(`unified-cache.cpp`), and the two `zone_reset(vram_zone_id::ONEDNN)` call
sites (renamed to `zone_boundary_check(vram_zone_id::ONEDNN)` by
`llama.cpp-37ba` — one of the two was retired outright, see below) that used
to be that reservation's sole reclaim path for its own previous allocation.
**Mechanism name: point release** — distinct from C1's
*epoch decrement* (many interchangeable ring regions, address-range lookup)
and C2's *per-record free* (many independently-registered TLSF records). C3
has neither a ring nor a population: it is exactly two named pointers, each
with a live count of at most 1, so "the epoch" is simply "does this pointer
still reference the block this reservation itself allocated" — release is a
single named `zone_free()` on a single named pointer, not a lookup into
anything.

**The two cases behave completely differently, and only one needed a fix.**
`reserve_onednn_scratch()` places each buffer in one of two ways depending on
whether the pre-reserved VRAM arena's ONEDNN zone is large enough for the
request:

- **Arena-owned** (the common case): `zone_alloc(vram_zone_id::ONEDNN, ...)`
  sub-allocates from the ONEDNN TLSF zone and stores the raw pointer directly
  in `onednn_weights_scratch_` / `onednn_activations_scratch_` — no
  `mem_handle` at all. This was the defect: the *only* place that ever
  reclaimed these bytes was an unconditional `zone_reset(vram_zone_id::ONEDNN)`
  at the top of the reservation-replacement branch, which the code's own
  comment called reclaiming "any previous allocation" — i.e. the bulk-reset
  dependency this epic's C1/C2 sections describe, just with the reservation
  call site itself playing the role C1/C2's periodic graph-boundary reset
  played for their zones.
- **Direct** (grown outside the zone, when a path-scoped sizing predicate
  under-estimated the ONEDNN zone for this model): `allocate_direct_scratch()`
  calls `unified_alloc()` and wraps the result with
  `mem_handle::from_owned_alloc()`, storing the handle in
  `onednn_weights_scratch_owner_` / `onednn_activations_scratch_owner_`. This
  **was already correct** — verified by tracing `release_direct_scratch()`
  (the reservation-replacement cleanup for this case): assigning `owner = {}`
  drops the handle's `shared_ptr<alloc_handle>`, and since this cache field is
  the sole owner (`get_onednn_scratch()` hands callers the raw `void*`, never a
  handle copy), that drop is always the last reference, so
  `release_owned_alloc_handle()`'s `unified_free()` runs synchronously right
  there. No conversion needed for this case; the `_owner_` fields the ticket
  flagged for verification were already doing the job.

**The fix, scoped to the arena case only.** Before doing anything else —
before even reading `zone_capacity()` — `reserve_onednn_scratch()` now
individually `zone_free()`s whichever of the two OLD pointers is currently
arena-owned (`vram_owns(ptr)`), then nulls that field. A pointer that is
instead a DIRECT leftover from an earlier growth episode is left untouched by
this step — it is already a real lease, and the existing
`release_direct_scratch()` cleanup a few lines later (unchanged) still frees
it. On a partial failure (the weights half allocates but the activations
half does not, or vice versa), only the half that this attempt itself
allocated is freed — the old pair was already individually reclaimed up
front, so there is nothing else in the zone to touch.

**The point-release must run unconditionally, before the capacity check —
not inside the "zone is big enough" branch.** The first version of this step
put the release inside `if (total_needed <= zone_cap)`, after the
`total_needed > zone_cap` branch's `ensure_planned_arena_zones()` re-plan
attempt. Spec review caught the consequence: `ensure_planned_arena_zones()`'s
`has_live_scratch` refusal check of that time
(`onednn_weights_scratch_ != nullptr || onednn_activations_scratch_ != nullptr
|| ...`) treated a non-null pointer as still-live *regardless of who owns
it* — including the reservation's own predecessor, about to be replaced by
the very call that is checking. So on exactly the path that most needed the
fix — an existing arena reservation growing into a bigger one — the old
pointers were still set when the refusal check ran, the re-plan refused
itself every time, `total_needed <= zone_cap` stayed false after the
refusal, the point-release block was skipped entirely, and control fell
through to the shared direct-allocation cleanup further down. That cleanup's
arena-owned branch only nulled the fields (it predates this step and was
never in scope for the original design) — orphaning the TLSF bytes until
whole-arena teardown. Because the refusal predicate and the leak precondition
are the same non-null fields, **every growth attempt following a prior arena
reservation leaked**, and the in-place growth path had plausibly never
actually succeeded. The fix moves the point-release to the top of the
`arena_active()` branch, unconditional on the capacity check: this closes the
leak and, as a direct consequence, lets `ensure_planned_arena_zones()`
actually succeed when nothing else is live, since the reservation's own
predecessor no longer counts against itself. The shared direct-allocation
cleanup's arena-owned branch is now provably unreachable (whenever
`arena_active()` was true, the point-release already ran; whenever it is
false, `vram_owns()` is always false too, since it tests `arena_base_`, which
every `arena_destroy()` caller already required these fields null before
calling) — it is now an assert/log rather than a silent null, so a future
regression that reopens this leak announces itself instead of orphaning
memory quietly again. A CPU-only source-contract check
(`tests/test-sycl-zone-reset-audit-source.py`, "the oneDNN point-release
precedes the growth-path re-plan") pins the ordering the same way the
existing hook-before-early-return checks pin theirs, and is confirmed to fail
against the pre-fix commit.

The rebuild gate has since become exact: `arena_count_scratch_holders()` counts
a cache scratch buffer as a holder only when `vram_owns()` its pointer, and
`zone_arena_rebuild_allowed()` decides. An arena-owned predecessor still counts,
so the point-release above must still run first; a direct scratch outside the
arena no longer refuses a rebuild.

**Nothing else lives in the ONEDNN VRAM zone — grep-verified, not assumed.**
The only `zone_alloc(vram_zone_id::ONEDNN, ...)` call sites in the entire
backend are the four inside `reserve_onednn_scratch()` itself (two on the
sub-allocation path just described, two on a `use_arena_zone` growth path
that the surrounding code comment already documents as unreachable given the
function's current control flow). So, now that the release runs
unconditionally rather than only on the zone-was-big-enough path, freeing
exactly the two pointers this reservation previously handed out is a
*complete* reclaim of the zone on every path that reaches
`reserve_onednn_scratch()`'s arena branch, not only the ones where the zone
happened to already be big enough — there is no third occupant to enumerate
or worry about. This also explains the Phase-0 audit's one genuinely-moving
`zone_largest_free` reading (256 → 143.88 MB, no recovery across the captured
run): on Mistral, `onednn_reorder` — the largest oneDNN reorder buffer, see
"Path-scoped zone sizing" below — is 112.0 MB, and 256 − 112 ≈ 144 MB matches
the observed dip to the byte. The "occupancy" was always these two pointers;
nothing else was ever a candidate.

**The call site stays, but its role ends — mirroring C2's treatment of
`host_zone_boundary_check(SCRATCH|STAGING)`.** (`llama.cpp-37ba` later
renamed this call from `zone_reset(vram_zone_id::ONEDNN)` to
`zone_boundary_check(vram_zone_id::ONEDNN)`, matching the same-named
renaming/dispatch split it applied throughout this document — see this
document's "Step 4" subsection.) Unlike C1/C2, there is no *separate*
periodic reset call outside this function: the reservation-replacement
branch was always the only caller of this checkpoint in the codebase, so
there is no
graph-boundary checkpoint elsewhere to leave alone. The call is kept at the
same position, now placed *after* the point-release frees above it, so by
construction it can only ever observe an empty zone. This is deliberately not
deleted: the Phase-0 audit's `device-zone-reset/ONEDNN` cohort reads exactly
this call site, and dropping it would make the site silently stop being
visited rather than continuing to report a truthfully empty zone — the same
"retiring the reset must not retire the observability" rule C1/C2 already
follow. The second (former) call site — a bulk reset on partial
sub-allocation failure — is not retained in any form: it already had no
external observability to preserve (it existed purely as this function's own
cleanup), and the point release now performs that exact cleanup precisely
(`zone_free()` the half that was actually allocated) rather than
approximately (reset everything, including a still-good direct-scratch
sibling that was never at risk).

**In-flight safety — adjudicated from source, not assumed.** The concern was
whether the old bulk reset provided any delay ("wait for the current oneDNN
primitive to finish") that a same-instant individual free would lose. Tracing
the actual call chain (`acquire_onednn_pp_scratch` in `ggml-sycl.cpp` →
`unified_cache_get_onednn_scratch` → `acquire_onednn_scratch_reservation`,
which waits on `onednn_scratch_cv_` for `onednn_scratch_refcount_ == 0` before
handing a caller the buffer, and `release_onednn_scratch_reservation`, which
decrements it back to 0 when the caller's `onednn_pp_scratch_guard` goes out
of scope) shows that this CV/refcount pair is the *only* mechanism that ever
serializes a reservation against an in-flight consumer — and
**`reserve_onednn_scratch()` itself never consults it.** It takes
`onednn_scratch_mutex_` and reallocates unconditionally, whether the old
buffer's last CV-observed refcount was 0 or not, because a completely
separate call can enter `reserve_onednn_scratch()` through the same mutex
while another thread's reservation is still outstanding (the mutex is
released for the whole window between an `acquire` and its matching
`release`). **This is a pre-existing race, identical in the old bulk-reset
code and unchanged by this conversion** — the old `zone_reset()` was exactly
as immediate and exactly as unconditional as the new `zone_free()` calls,
gated by the same single mutex and nothing else. There was no delay to lose,
so no event-deferral was added: doing so here would be inventing a safety
property the code never had, on a hazard this step's scope does not cover.
The direct (non-arena) case carries the identical gap — `release_direct_scratch()`
frees synchronously with no event wait either, and always has. Filed as a
known pre-existing gap for a future ticket, not fixed here: closing it needs
`reserve_onednn_scratch()` to either take the CV wait itself or fold
replacement into the same critical section as acquisition, which is a
concurrency-control change to the reservation protocol, not a reclaim-path
change.

The growth-path leak fix (above) moves the point-release earlier within this
same function — to the top of the `arena_active()` branch instead of inside
the `total_needed <= zone_cap` branch — but this does not change the analysis
above. Both the old position and the new one are inside the single
`std::lock_guard<std::mutex> lock(onednn_scratch_mutex_);` that spans the
entire function body; moving the release earlier within that one critical
section neither adds a new lock nor consults the CV/refcount pair that was
already the only thing missing. The race described above is exactly as
present, and exactly as unchanged, at the new call site as it was at the old
one.

**The two graph-boundary drains, re-derived from source (carried from the
37ba gate adjudication, `c-634z`, citing `m72w`'s "two graph drains separated
by pool-retained release, not proven redundant").** The graph-boundary block
in `ggml_backend_sycl_graph_compute` (`ggml-sycl.cpp`, immediately before the
`unified_cache_scratch_pool_epoch_boundary` / `unified_cache_host_zone_boundary_check(STAGING)`
/ `unified_cache_host_zone_boundary_check(SCRATCH)` call sites C1/C2 target,
renamed by `llama.cpp-37ba` — see this document's "Step 4" subsection)
contains exactly this shape: `ggml_sycl_cpu_staging_drain()` (WEDGE-48330, waits on
`g_cpu_staging`'s host_task/compute completion events), then a pool-retained
release (`ggml_sycl_cpu_staging_release()`, which drops `g_cpu_staging`'s
leases back to the offload pool with **no wait of its own**), then a second
drain (`ggml_sycl_staging_pool().release_all_idle(...)`, whose own body calls
`drain_all()` — waiting on `staging_buffer_pool`'s BCS DMA events — before
releasing its slots). Re-derived with C1+C2+C3 landed: these two drains guard
two *different* structures (`g_cpu_staging`'s bank/slot array vs.
`staging_buffer_pool`'s slots), neither of which C1/C2/C3 touched — both sit
above the TLSF-zone reclaim layer those steps converted, as a caching layer
that reuses freed buffers rather than returning them to the zone on every
release. Since `ggml_sycl_cpu_staging_release()` performs no wait, the first
drain is load-bearing for it specifically, and remains so regardless of what
happens to the zone-level reset below. **Not proven redundant — confirmed,
not merely re-affirmed as unresolved.** Left in place; noted here for the
37ba finale rather than acted on in this step, per that ticket's scope.

### Step 4: reconciling the reset call sites (`llama.cpp-37ba`)

With C1, C2, and C3 landed, this step re-derived — per-symbol, from source,
not from the epic's original (pre-Option-C) framing — what was actually left
to remove. **The headline finding: nothing was literally deletable.** Every
remaining call site was either (a) already a pure liveness/audit checkpoint
that cannot force-reclaim a live handle, because C1/C2/C3 already made the
real reclaim happen elsewhere, or (b) a genuinely load-bearing on-demand
reclaim for a zone the epic never targeted. Deleting a call site would have
destroyed the audit's ability to notice a future regression at that
boundary, contradicting CLAUDE.md's "retiring the reset must not retire the
observability."

**Owner ruling: split by semantics rather than keep the old names.** An
earlier version of this section proposed keeping the three names and
reconciling the acceptance criterion's wording instead (a rename was judged
disproportionate — cosmetic gain, real risk, no implementer-side hardware
verification). The owner overruled that: acceptance criterion 1 is honored
*literally*, by making every name say what it does, splitting each dispatcher
by semantics so no symbol lies about which of the two things it does. Final
vocabulary, all landed:

| Old name | Zones | New name(s) |
|---|---|---|
| `unified_cache_reset_scratch_pool(device_id)` | VRAM scratch bump pool (C1) | `unified_cache_scratch_pool_epoch_boundary(device_id)` |
| `unified_cache_host_zone_reset(zone)` | SCRATCH/STAGING (liveness check) | `unified_cache_host_zone_boundary_check(zone)` |
| `unified_cache_host_zone_reset(zone)` | KV (real reclaim, out of scope) | `unified_cache_host_zone_reclaim(zone)` |
| `unified_cache::zone_reset(zone)` (private) | ONEDNN/SCRATCH (liveness check) | `unified_cache::zone_boundary_check(zone)` / `unified_cache_zone_boundary_check(device_id, zone)` |
| `unified_cache::zone_reset(zone)` (private) | KV/RUNTIME (real reclaim, out of scope) | `unified_cache::zone_reclaim(zone)` / `unified_cache_zone_reclaim(device_id, zone)` |

Each pair shares one private, genuinely-internal implementation
(`unified_cache::host_zone_settle(zone)` / `unified_cache::zone_settle(zone)`
— unchanged logic, renamed from `host_zone_reset()`/`zone_reset()`) that the
two truthfully-named callers dispatch into after an assert restricting which
zones each may pass:

- `host_zone_boundary_check(zone)` asserts `zone == SCRATCH || zone == STAGING`.
- `host_zone_reclaim(zone)` asserts `zone == KV`.
- `zone_boundary_check(zone)` asserts `zone == ONEDNN || zone == SCRATCH`.
- `zone_reclaim(zone)` asserts `zone == KV || zone == RUNTIME`.

**Internal TLSF-layer primitives kept their names, per the ruling's explicit
exemption** ("genuinely internal ... not reachable as backend policy" — the
criterion governs the backend's *policy surface*, not every private helper
that happens to contain the word "reset"): `pinned_chunk_pool::zone_reset()`
(`pinned-pool.hpp`/`.cpp`, the host-zone TLSF primitive `host_zone_settle()`
still calls via `host_arena_->zone_reset(zone)`) and
`scratch_pool_reset_regions()` (`unified-cache.hpp`). Neither is reachable
from `ggml-sycl.cpp` or any free-function wrapper; both are pure allocator
internals.

**Not renamed: the audit environment variable and the audit site-name
strings**, per the ruling's explicit exclusion. `GGML_SYCL_ZONE_RESET_AUDIT`
is an external interface referenced by every committed capture and every
piece of prior documentation — renaming it would break nothing at the type
level but would orphan every historical capture's instructions. The audit
site-name strings (`"device-zone-reset"`, `"host-zone-reset"`,
`"scratch-pool-reset"`, `"weight-reclaim"`, passed as the first argument to
`zone_audit_site_visit`) are baseline-comparison identifiers across captures
01–14 cited throughout this document and the tracker; renaming them would
silently break every prior-capture comparison that keys on those strings. Both
are stable historical identifiers now, independent of the current C++ function
names they originated from — read them as such, not as a naming
inconsistency.

**Per-symbol disposition (unchanged conclusions, now expressed with the new
names):**

- **`unified_cache_scratch_pool_epoch_boundary(device_id)`** (C1, VRAM
  scratch bump pool, `scratch_pool_*`). One production call site
  (`ggml-sycl.cpp`, graph boundary). Internally rewind-on-zero /
  rotate-on-live / refuse-on-exhaustion (C1) — the bulk-reclaim semantics
  were already gone from the *function*, not just hidden behind a guard.
  `get_scratch()`/`return_scratch()` still have zero other production
  callers (re-confirmed by grep), so in every measured production workload
  this call observes an empty pool and does nothing observable. No KV-style
  dual-purpose need existed for this symbol, so it took a single honest
  rename rather than a two-way split.
- **`unified_cache_host_zone_boundary_check(zone)`** / **`unified_cache_host_zone_reclaim(zone)`**
  (C2, host SCRATCH/STAGING vs. KV). Four production call sites: two at the
  graph boundary (`ggml-sycl.cpp`, STAGING/SCRATCH → `boundary_check`) and
  two inside `arena_reserve()` (`unified-cache.cpp`, context-switch: KV →
  `reclaim`, STAGING → `boundary_check`). Both dispatch into the shared
  `host_zone_settle(zone)`, whose `epoch_tracked` branch
  (`zone == SCRATCH || zone == STAGING`) still returns *before* reaching
  `host_arena_->zone_reset(zone)` — the real bulk call is reached only
  through `host_zone_reclaim()`, i.e. for KV.
- **`unified_cache::zone_boundary_check(vram_zone_id::ONEDNN)`** (C3,
  internal to `reserve_onednn_scratch()`) and
  **`unified_cache::zone_boundary_check(vram_zone_id::SCRATCH)`** (the
  pool_leg compute-arena checkpoint in `arena_reset()`, found by this step —
  see below). Both call sites, not externally wrapped for these two zones
  today (a free-function `unified_cache_zone_boundary_check(device_id, zone)`
  exists for future/test callers, but no production caller uses it).

**Out of the epic's scope, and always was — KV and RUNTIME.** The Phase-0/
Phase-1 audit inventory that drove C1–C3 covers exactly eight sites
(`device-zone-reset/{SCRATCH,ONEDNN}`, `host-zone-reset/{SCRATCH,STAGING}`,
`scratch-pool-reset/bump`, `weight-reclaim/{load-boundary,mid-load-replan,
model-teardown}` — matching the counts in every Phase-0 capture cited in the
C1–C3 subsections). No `device-zone-reset/KV`, `/RUNTIME`, `/WEIGHT`, or
`host-zone-reset/KV` row appears anywhere in that inventory: these zones were
never measured, never audited, and never part of C1/C2/C3's mandate.
Grep-verified they are also still genuinely load-bearing, not merely
unmeasured:

- **VRAM KV** (`unified_cache::zone_reclaim(vram_zone_id::KV)`, reached via
  `unified_cache_zone_reclaim(device_id, KV)`): called from `ggml-sycl.cpp`'s
  KV-buffer-type allocation fallback (device VRAM KV request exceeds
  `zone_available(KV)` → try a reclaim, then re-check) and from
  `arena_reserve()`'s context-switch path ("same model, new context —
  reclaim ephemeral zones so KV/runtime space from the previous context is
  reclaimable"). Both are on-demand reclaim triggered by an actual capacity
  need, not a scheduled sweep, and `zone_settle()`'s own
  shared-KV+WEIGHT-arena refusal guard (unaffected by C1–C3) still protects
  live weight entries.
- **VRAM RUNTIME** (`unified_cache::zone_reclaim(vram_zone_id::RUNTIME)`):
  same `arena_reserve()` context-switch call. RUNTIME allocations (ggml
  compute buffers) route through `unified_alloc()` with
  `prefer_vram_zone = RUNTIME` (`ggml-sycl.cpp`, `unified-cache.cpp`), which
  — unlike the internal `zone_alloc()`/`zone_free()` pairs C1/C3 replaced —
  registers into `g_runtime_alloc_registry`. So this zone's live-check is not
  vacuous-by-construction the way ONEDNN's was: it is a real, context-lifetime
  reclaim need, structurally the same shape as KV.
- **Host KV** (`unified_cache::host_zone_reclaim(host_zone_id::KV)`):
  `!epoch_tracked`, reaches the real `host_arena_->zone_reset(zone)`
  unconditionally when clean. Called from `arena_reserve()`'s context-switch
  path alongside host STAGING's `host_zone_boundary_check()`.
- **WEIGHT** (both VRAM and host): hard-refused unconditionally
  (`GGML_ASSERT(zone != host_zone_id::WEIGHT ...)` and `zone_settle()`'s own
  `zone == vram_zone_id::WEIGHT` early return, both predating this epic).
  Never actually resets; already in the epic's explicit KEEP list ("every
  `refusing ...` guard"). Neither `zone_boundary_check()` nor
  `zone_reclaim()`'s assert admits WEIGHT — a caller that tried would fail
  the assert before ever reaching `zone_settle()`'s own refusal.

**Recommendation, standing: KV, RUNTIME, and WEIGHT are out of
`llama.cpp-iiff`'s scope.** They are context/session-lifetime zones with a
genuine on-demand reclaim need at context-switch or capacity-pressure
boundaries, not reset-only zones whose sole reclaim path was a scheduled
sweep — the defect class this epic exists to fix. Converting them (if ever
warranted) is a different, future ticket, not a step of this one.

**A fourth, previously-unenumerated population — found, and already
compliant.** `unified_cache::arena_alloc()` / `arena_free()` / `arena_reset()`
(`unified-cache.cpp`) implement the "pool_leg" per-op compute scratch
allocator — a *different* mechanism from C1's `scratch_pool_*` bump pool,
sharing only the English word "scratch." Two modes:

- **`arena_active()` (the default, tested, documented configuration):**
  `arena_alloc()`/`arena_free()`/`arena_reset()` delegate directly to
  `zone_alloc(vram_zone_id::SCRATCH, ...)` / `zone_free(vram_zone_id::SCRATCH,
  ptr)` / `zone_boundary_check(vram_zone_id::SCRATCH)` — i.e. every pool_leg
  allocation already gets a real, individual TLSF free the moment its caller
  releases it (`arena_free()`'s arena-active branch calls `zone_free()`
  unconditionally; there is no watermark/no-op path in this mode). The
  boundary check in `arena_reset()` is therefore *already*, structurally, the
  same "checkpoint over a zone that individual frees already emptied"
  pattern C1–C3 established elsewhere — it was never touched by this epic
  and did not need to be: it arrived at the target state independently,
  because pool_leg was built on `zone_alloc`/`zone_free` from the start
  rather than a raw bump offset. This is also why it uses
  `zone_boundary_check()`, not `zone_reclaim()`, despite living in
  `arena_reset()`'s "reset" name.
- **`arena_active() == false` (fallback, non-default):** a raw atomic bump
  allocator (`compute_arena_off_`) with a genuine reset-only defect —
  `arena_free()`'s non-arena branch does watermark-only reclaim (only the
  block currently at the bump-pointer top is reclaimed; the code's own
  comment states "Non-watermark free: no-op (space reclaimed at
  arena_reset)"). This is architecturally the same defect class C1 fixed for
  `scratch_pool_*`, but it is a **different, unaudited, unconverted
  population** — never measured by Phase-0 (arena-active is the default, so
  none of the cited captures exercised this fallback), never in C1's scope
  (C1 explicitly targeted `scratch_pool_*`, not `compute_arena_`'s own
  allocator), and not touched here. **Flagged as a new finding for a future
  ticket**, not fixed as part of 37ba: fixing it would mean converting a
  fourth, previously-unknown population under a ticket scoped to closing out
  three known ones, and the non-arena-active configuration is not the
  production path this fork ships.

**Acceptance criterion 1 is now literally satisfied, machine-checked.**
`tests/test-sycl-zone-reset-audit-source.py`'s "the three old reset/boundary
dispatcher names have zero production call sites" check scans
`unified-cache.cpp`, `unified-cache.hpp`, `ggml-sycl.cpp`, and `common.cpp`
(the same four sources every other check in that file reads) for
`zone_reset`, `host_zone_reset`, and `reset_scratch_pool` — both the bare
member-function spellings and their `unified_cache_*` free-function wrapper
spellings — as real call/definition syntax (name immediately followed by
`(`), with a lookbehind exemption for the two internal TLSF primitives named
above. Comments never reach the scan at all (`strip_comments()` runs before
the check does), so the historical "named `host_zone_reset()` before
`llama.cpp-37ba`'s rename" narration scattered through this codebase for
readers' benefit does not trip it. Verified as a genuine positive control: a
mutant reintroducing a single stray `unified_cache_zone_reset(0, zone)` call
makes the check fail and print exactly which file and which old name
survived.

## Lifecycle identity and async lease boundary

**Target invariants (not current APIs or current behavior).** The enforceable
contract is canonical §12: `ModelId`, `(slot, SlotGeneration)`, `LoadTxnId`,
`ContextId`, `(ContextId, SessionId, SessionResetEpoch)`, `(ContextId,
GraphEpoch)`, and `InvocationId`. IDs never wrap; slot 33 fails before LOADING.
Loads abort by default on missing success, wrong txn, depth error, cancellation,
or failure. Reset/teardown uses exact typed tickets, including reset epochs that
prevent ABA.

Allocation identity, semantic owner, and asynchronous use are distinct. One
exclusive top-level token per device is copied into submits. Each invocation binds exactly one `ContextId`/`GraphEpoch` across its devices;
a cross-context/epoch submit fails before side effects. Lifecycle authority is
an aggregate with separate root retention and terminal-event sets per device.
Each device is OPEN while producers/submits register, SEALED only after
registration closes and every producer seals, then COMPLETE only when every
registered slot is terminal; uncertain submission becomes QUARANTINED. A fast
terminal while OPEN cannot release anything. Join creation failure drains known
events outside locks; quarantine retains roots/backing until quiescence is
proven. Same-owner reentrancy copies the exact InvocationId; busy/wait and
multi-device all-or-none rules remain explicit.

Every async pointer has a backing lifetime. Bare `DIRECT` requires a validated
owner/backing lease and ARENA handles retain arena/chunk generation. A retiring
`GraphEpoch` completion releases only old-epoch resources, never replacement
state. Locks follow exhaustive L1 lifecycle → L2 execution → L3 owner registries
→ L4 cache/queue registry → L5 allocator/work ordering; the canonical table
includes current oneDNN scratch, MoE buffer, pipeline/block copy-queue,
backend-context, and `control_host_allocs_mutex` locks. The target deletes the
oneDNN global `unique_lock` registry. Exclusive foundation owner
`32dg8.15.12` deletes it and freezes a logical
`{device, generation, reservation_id}` API: brief same-thread keyed-mutex
transitions increment/decrement reservation refcounts, while event payloads carry
only logical reservation/backing handles. Cross-thread completion takes/releases
the keyed mutex on that completion thread; no mutex ownership is retained. Global/transitional same-rank co-holding is forbidden and
completion/diagnostic locks C/D are isolated. No wait, blocking allocation/device
call, queue create/destroy, callback, or final handle/token/backing destruction
occurs under a listed lock. Tier verdicts are reporting-only.

**Current exceptions during migration.** Current code still has bare slot masks,
process-global load/planner scratch, device-only pending-KV FIFO,
`g_sycl_graph_compute_mutex`, graph cleanup without model/epoch attribution,
DIRECT/ARENA shapes without universal async backing retention, and void memory
ops without terminal events. Current oneDNN scratch keeps keyed locks in a
global same-rank registry, and current control-host cleanup clears owning
`mem_handle`s under its context mutex. The sole target teardown order is: begin
drain → wait for terminal context events outside locks → extract/move the control
batch under L4 → unlock → destroy batch → finish drain. These are
non-conformances to migrate, not licensed exceptions to preserve or descriptions
of supported concurrency.

Canonical §12.8-§12.10 assigns foundations only to `viu2` (model/load), `1q72`
(context/session/GraphEpoch/tokens), `32dg8.15.12` (exclusive async backing/event
leases/oneDNN/locks), and `o6jx` (owner-targeted teardown). Exact foundation
edges are `viu2 → 1q72` and `{1q72, 32dg8.15.13} → 32dg8.15.12 → o6jx`;
`tudj` is a closed duplicate with no ownership or edge. Existing focused IDs retain
their actual scopes: `nn6z` MoE discovery/popularity, `nlww` MoE bias/activation,
`vbeb` layer streaming, `y36c` pending KV masks, and `x3ou` diagnostics;
`x3ou` consumes `viu2`/`1q72`/`32dg8.15.12`/`o6jx`. Closed `h5m4` remains the
TLS-reset proof gate. `t5nq` is a closed merged packed-K-sidecar gate; `udpi`
completed its live GPU failpoint/retry/teardown matrix, and `32dg8.15.12`
strengthened consumer lifetime with leased snapshots. `otry`, not `t5nq`,
revalidates packed-K guarantees after foundations. “All
foundations/focused children → otry” is the lifecycle transitive-closure
projection, not the exact live edge list. Exact direct `otry` dependencies are
`nlww`, `h5m4`, `nn6z`, `y36c`, `vbeb`, `x3ou`, `t5nq`, and `o6jx`;
foundation/organizational edges are transitive. Exact tail edges are `{otry,
hcyp (closed)} → jwy4` and `{jwy4, awcp (closed)} → k7b0`; final `k7b0` closure
is blocked by `jwy4`. `{1q72, .15.13} → .15.12 → o6jx` is preserved. `jwy4`, not `hcyp`, owns the final script/fixtures/CSV/prose
census refresh. The census staleness gate is
`python3 scripts/audit-sycl-static-storage.py --check-classification`, which the
registered ctest `test-sycl-static-storage-audit` runs against the committed
`docs/backend/sycl-static-storage-inventory.csv`. It protects which static
objects exist and how each is classified, not their line positions (see
`sycl-cross-model-state-audit.md` for the projected columns); the byte-exact
`--check` stays as the regen verifier. It parses the working tree, so an
uncommitted edit that adds, removes or reclassifies a static turns it red. The fixed teardown order, H1-H14/G1-G7, fixtures, split
mutations, and lock controls remain canonical.

## The VRAM budget authority (llama.cpp-o3h1)

`GGML_SYCL_VRAM_BUDGET_PCT` — how much of a device's VRAM the unified cache
is allowed to claim — used to be parsed and turned into a byte budget
independently at **six** different sites: the placement planner
(`compute_vram_budget_for_plan`, `ggml-sycl.cpp`), the unified cache's own
construction (`create_cache_for_device`, `unified-cache.cpp` — the one that
actually fed `arena_reserve()`'s physical reservation size), `arena_reserve()`
itself (a *second*, independent external-headroom computation layered on top
of whatever budget its caller handed it), the multi-GPU placement path
(`dev_budget`, with **no** headroom subtraction at all), and two
diagnostic/introspection sites that defaulted the percentage to 90 while
every allocation-governing site defaulted to 100. Nothing forced any of these
to agree, and two of them provably didn't: a clean-device GPT-OSS run at the
default `GGML_SYCL_VRAM_BUDGET_PCT=100` failed deterministically with
`UR_RESULT_ERROR_OUT_OF_RESOURCES` inside `FLASH_ATTN_EXT`/`MUL_MAT_ID`
dispatch, because the placement planner's promise (how much VRAM it told
itself it could fill) and the arena's actual physical reservation (after its
own, separately-computed external headroom) diverged by exactly the headroom
amount the arena withheld — traced to exact log-line arithmetic on both
sides. This is the same *disagreeing-independent-computations* disease as the
`llama.cpp-ytr7` stale-literal bug, recurring at a larger scale.

**The fix is structural, not a bigger constant.** `compute_vram_budget_authority()`
(`unified-cache.cpp`, declared in `unified-cache.hpp`) is now the **only**
function that parses `GGML_SYCL_VRAM_BUDGET_PCT`, derives the host-unified-
adjusted device total, caps to pre-probe free VRAM (rounded down to a 64 MiB
grid, see below), and computes the external
headroom (via `unified_cache_max_external_headroom()`, itself a composition
of the arena's own device-proportional term and the oneDNN batched-pipeline-
aware floor from `vram-headroom.hpp`, conservatively assuming the pipeline
*is* planned since this authority runs before that flag is decided for the
current model). It returns a `vram_budget_authority` struct — `budget_pct`,
`base_mem`, `external_headroom`, `budget_bytes`, `free_floored` and
`free_reading` — and
`create_cache_for_device()` **publishes** that result onto the `unified_cache`
instance it constructs (`budget_pct()`, `external_headroom()`,
`authority_base_mem()` getters, alongside the pre-existing `base_budget()`).

**The free reading is floored to a 64 MiB grid (llama.cpp-h3t5).** The cap
used the driver's free figure as read when the cache was made. That figure
moves by under 0.1 MB between runs on an otherwise idle card, and on the B70
(total 32656 MiB, free 31947.9 or 31948.0 MiB, 2048 MiB headroom) the budget
it gave sat exactly on the arena's 2 MiB rounding step: the arena came out
29898 or 29900 MB, about three experts (0.88 MB each) moved between host and
device, and because placement decides the executor a different kernel
computed them and the generated text parted. Four Qwen3.8 runs gave two
outcomes, predicted 4 of 4 by the arena size. The authority now rounds the
reading down to `k_vram_budget_free_grid` (64 MiB, `unified-cache.cpp`)
before it caps the budget. A reading below one step is used as it is, since
0 means "no reading" to the cap and would switch it off. The cost is at most
one step of the card left out of the plan (12 MiB on the B70 at the readings
above, which floor to 31936 MiB); the gain is that jitter of size j crosses a
step with odds j/64 MiB instead of j/2 MiB. The struct carries the floored
figure as `free_floored` and the reading it came from as `free_reading` (the
cache hint's reading at init when there is one, else the caller's free
figure; both set by the authority only, so a budget read off a live cache
leaves them 0). The `[UNIFIED-CACHE] Device N budget authority:` line prints
`free=` from `free_reading` and `free_floored=` right after it, so the
megabytes left out are visible whichever reading was used. Host
cases: `run_vram_budget_free_floor_test` in `tests/test-sycl-layout-choice.cpp`.

Every other site now either calls `compute_vram_budget_authority()` directly
(only when no cache exists yet for the device in question — a defensive,
WARN-logged fallback, not the normal path) or reads the published values off
the live cache instance. Concretely: `arena_reserve()` no longer computes its
own external headroom at all — `budget_bytes` arrives already fully
headroom-adjusted by the authority, and a caller that already subtracted the
right amount must not have a second, independently-derived cap that can
disagree with it (that disagreement — `arena_reserve()`'s own
caller-reserved-headroom clamp collapsing toward a small value whenever
`budget_bytes` sat close to `device_total_vram` — is what actually produced
the error-40 failure above). `arena_reserve()` keeps only a passive sanity
floor (`alloc_size` may never exceed `device_total_vram` outright — a caller
bug, not a headroom policy question) and its pre-existing, unrelated
per-chunk-cap/N-chunk logic (a genuinely separate concern: the driver's
single-allocation hardware ceiling, not external headroom).

**The "only function that parses" claim above was false for a while and is
true again now.** `ggml_backend_sycl_device_get_memory` (`ggml-sycl.cpp`,
the public `ggml_backend_dev_t` device-memory-query vtable entry consumed
by `llama-model.cpp`/`arg.cpp`/`common.cpp` for params-fit) survived the
original consolidation as an uncounted **seventh** independent computation
— its own `getenv`+clamp+`max(256 MB, total/10)` headroom formula, gated
behind "only if the env var is explicitly set" (so at the common
unset-env-var default it reported the *raw*, unadjusted free VRAM to
params-fit, even though the cache was about to reserve headroom out of it
regardless). Found by the o3h1 spec review (`llama.cpp-o3h1` commit 6,
ticket comment c-53u5): measured disagreement with the authority on the
B70, 3265.6 MB vs 2048 MB headroom for the same budget percentage. Fixed
by folding it into the same reader *shape* `compute_vram_budget_for_plan`
already used — read `base_budget()` off the live cache; fall back to
`compute_vram_budget_authority()` only when no cache exists yet for the
device — and removing the "only if env var set" gate, since the authority
reserves headroom at any percentage, including the synthesized default.
This changes what params-fit sees at default settings — not a regression,
since the *cache* was always going to reserve that headroom; params-fit
had simply never been told about it before.

**Correction (spec re-review, same ticket comment c-53u5): the fallback
branch is silent, not "WARN-logged."** Commit 6's own commit message
described this fallback as WARN-logged by analogy with
`compute_vram_budget_for_plan`'s fallback branch, which does warn — but
the two branches are not the same case. `compute_vram_budget_for_plan`'s
fallback is reached only if the ordering invariant "caches are constructed
before placement-plan computation" is ever violated, which would be
anomalous and worth a WARN. `ggml_backend_sycl_device_get_memory`'s
fallback, by contrast, is the *expected, routine* path: device
enumeration and params-fit run before any model load creates a cache, so
hitting it is normal, not a violated invariant, and a WARN there would be
noise on every ordinary startup rather than a useful signal. The code is
correct as written (silent); this paragraph's earlier text and the commit
message for `299fd90c3` were wrong to describe it as warning — left
uncorrected in that commit's own message (git history is not rewritten),
fixed here.

This closes the single-authority half of the design the failure required.
The other half — making a still-insufficient budget a *handled* runtime
state instead of a crash, since no offline-chosen headroom constant can be
proven sufficient against an unqueried, driver/version/workload-dependent
kernel-submission requirement — lands in the same ticket's second commit:
investigation found the ggml-level evict/retry/tier-fallback machinery
already substantially exists (`unified_cache::ensure_cached()`'s weight-cache
eviction loop; `unified_alloc()`'s VRAM-pressure guard and zone-full
fallthrough for `RUNTIME`/`SCRATCH`/`KV` requests — the exact path
`FLASH_ATTN_EXT`/`MUL_MAT_ID` scratch buffers go through), correctly gated
off during `graph_compute_impl` (evicting VRAM a live kernel may still
reference is a `DEVICE_LOST` hazard, not a fix — see canonical contract §8.5).
The genuinely missing piece was narrower: a driver-internal kernel-submission
failure (§8.5) now triggers a per-op CPU-fallback recompute
(`ggml_sycl_cpu_fallback_graph`) instead of aborting, falling through to the
existing `ggml_sycl_fallback_error` → `GGML_STATUS_FAILED` clean-failure
contract if that also fails.

**That is not quite the whole terminal story, though — commit 4's
forced-pressure exercise (`6b5bfa8d6`, ticket comment c-s4na) found a third
outcome.** On this driver, a failed kernel submission can leave the *device
itself* hung (compute-runtime-internal behavior), and when it does, the CPU
fallback's own device→host staging copy queues behind that wedge and never
completes — so the "recompute via CPU" and "clean `GGML_STATUS_FAILED`"
paths above are both unreached. What actually terminates that case is the
pre-existing `[SYCL-WATCHDOG]` (`GGML_SYCL_OP_TIMEOUT_MS`), which performs
its designed bounded exit rather than leaving the process hung indefinitely
— the card was confirmed healthy afterward (no GT reset, no reboot), which
is the guarantee that matters. This is unreachable at honest budgets (the
authority above proves the condition doesn't arise by default); it is the
terminal floor only under deliberately hostile pressure. See canonical
contract §8.5 for the full three-outcome ladder — do not read this section
alone as implying transparent in-process recovery is always reached.

## Path-scoped zone sizing

`populate_host_zone_sizing` (`ggml/src/ggml-sycl/unified-cache.cpp`) once sized
every arena zone from a single global `max_tensor_bytes` — the largest tensor in
the model. Several consumers can never hold that tensor: the oneDNN matmul
scratchpad, its per-layer reorder buffer, the CPU quantization slots and the DMA
weight-stream staging pool all operate on per-layer weights, while the global
maximum is the vocabulary embedding or the LM head. Each consumer was therefore
over-provisioned by the difference, and two of those figures are summed a second
time into `host_zone_scratch_bytes`.

Measured (`docs/plans/2026-07-25-zone-sizing-findings.md`, Task 1): on GPT-OSS
20B MXFP4 the global maximum is `output.weight` at **586.8 MB** while the
largest per-layer weight is **134.5 MB**; on Mistral 7B Q4_0 it is
`output.weight` at **102.5 MB** against **31.5 MB**.

### The classifier is structural, never by name

`zone-sizing.hpp` classifies a tensor by how often its `(type, ne[0..3])` key
repeats in the inventory:

```
key  = (type, ne[0], ne[1], ne[2], ne[3])
zone_is_per_layer_weight(t)  <=>  t.has_shape && freq[key(t)] >= k_zone_per_layer_min_group   // 4
```

A per-layer weight family repeats once per block; the embedding and the LM head
are singletons, or a pair when they happen to share type and shape. **Names are
a diagnostic field only — no decision path may branch on one.** Tensor names are
a GGUF convention, not a guarantee, and a name predicate that matches nothing
fails *silently*: every maximum degrades back to the global one, which looks
exactly like the reclaim genuinely being zero. Task 1 made that concrete —
**there is no `lm_head` tensor in either reference model** (llama.cpp names the
LM head `output.weight`), so the originally-planned `lm_head` clause would have
matched nothing and nobody would have noticed.

The threshold, the histograms it was chosen from, and the `zone_*` (pure) versus
`zone_sizing_*` (global state or log output) naming contract are all documented
in `zone-sizing.hpp`; read it there rather than restating it here.

### The maxima

`zone_scoped_maxima(inventory)` returns:

| field | meaning |
|---|---|
| `any_tensor` | the legacy global maximum; use only when the path genuinely accepts any tensor |
| `onednn_eligible` | largest tensor that can be a oneDNN matmul reorder subject, **as stored** |
| `onednn_reorder` | largest oneDNN reorder buffer, i.e. that same eligible set **dequantized to f16** |
| `onednn_pp_src1_bytes_per_token` | widest f16 src1 row (bytes/token) of the eligible weights the PP scratch takes |
| `cpu_quant_eligible` | largest tensor the CPU quantization slots can hold |
| `dma_streamed` | largest tensor the host→device weight stream carries |

The per-token activation figures (this one, the Q8_1 `src1`, the dense f16 `src1` and the BF16 route's row) are bytes
per activation row, and a weight can run on more than one row per token. The Qwen4 and DeepSeek V4 MTP heads multiply
`nextn.eh_proj` over all `hc` streams of a token, so a load that asked for the MTP layers marks that weight with
`rows_per_token = hc` (`ggml_sycl_tensor_info`, set by libllama) and the inventory adapter multiplies each of its
figures by it (llama.cpp-1bx9). `test-sycl-layout-choice` pins the adapter.

#### Every context of every model (llama.cpp-8873)

Two loads put more than one set of scratch buffers in the RUNTIME zone. A draft model beside its target is a second
model with one context (llama.cpp-5ozz). An MTP head in the target's own file is a second context of the same model
(llama.cpp-9gah). One rule covers both: **a model's plan times that model's contexts, summed over the models.**

- *The contexts of a model* are what its load counted (`planned_load_term::DENSE_SCRATCH_CONTEXTS`, from
  `src/llama-load-measure.h`): 2 with an MTP head, else 1. A draft model in a file of its own counts as 1 even with
  a head: its load says that its one context is the MTP draft (`llama_model_params::ctx_type_hint`). A load that has
  not said counts as 1. Two models with one context each hold one set each, never two of the larger. On a device
  where an announced draft has dense inputs, the target counts as 1 even with a head of its own: the speculative code
  opens its context on the draft model, so the head's never opens. On a device where the draft has none, the target's
  head is still counted, and its set is held there though it never opens.
- *The plan of a context* is its own model's Q8_1 `src1` buffer, two f16 dequant buffers, host scatter scratch and
  Qwen4 recurrent-layer scratch (`unified_cache_get_planned_model_scratch`). The last two are terms of the model whose
  load placed them (`HOST_SCATTER_BYTES`, `QWEN4_GDN_BYTES`), and leave with it.
- *The totals* are `zone_model_scratch_totals`, read through `unified_cache_get_planned_scratch_totals`. The scatter and
  recurrent-layer totals are in the zone requirement whole. Of the dense buffers the requirement counts, half by half,
  the most one model asks for all of its contexts, and never less than each input's maximum over the models
  (`zone_requirement_dense_halves`). With one model that is the total, so a second context is in the requirement and is
  not added again.
- *The zone sizing* then raises the zone to the total where the requirement without its compute term leaves less
  (`zone_runtime_unspillable_bytes`). The compute term is not added to the total, because a compute buffer has a second
  place and a dense buffer has none. A kept zone is checked against the same figure.
- *The fit check* sizes one model at a micro-batch for all of its contexts (`zone_dense_scratch_bytes_at`), beside what
  the other models plan at theirs (`unified_cache_dense_scratch_runtime_fit`). The search for the largest `-ub` that
  fits uses the same two figures.
- *The hold* is the sum of what each open context has not drawn, and of the plans of the contexts a load counted and
  nobody has opened yet (`unified_cache_get_planned_unopened_held_bytes`). A model with no context open adds nothing
  to the second part: its load's zones are still being made. While a runtime-context transaction places its pools, its
  own context's part and what its own model has still to open are not held
  (`unified_cache_pause_planned_unopened_hold`). Every other model's stay held, the unopened contexts included.
- *An announced draft* has no context and no load yet, so it is a third part of the hold
  (`unified_cache_hold_announced_draft_scratch`), read from the terms its announcement stored. The target's first
  transaction sets it when it publishes, after its pools are placed and before its compute buffers; a later
  transaction finds it set and does not leave it out. A rung's fit is told of it before the first publish as after
  (`unified_cache_get_planned_scratch_hold_of_others`), and it goes when the announcement is withdrawn, after the
  target's first context.
- *What is drawn* is counted against the context's own model only (`ggml_sycl_scratch_drawn_by_others`). A context of
  another model with larger buffers is no share of this one's.

The announcement of a draft carries its dense inputs alone, so its scatter and recurrent-layer scratch are not known
until the draft itself loads.

A shape's count is taken over the whole model (`ggml_sycl_tensor_info::model_shape_count`,
`zone_tensor_desc::model_group_cardinality`), not over the tensors in hand. A late inventory holds only what stayed on
the device, and a draft with two of its five blocks on the CPU had three `ffn_down` weights left: under the per-layer
threshold, so their f16 copy was planned as a standing RUNTIME buffer of 273.0 MiB and the draft was refused
(llama.cpp-5ozz).

`onednn_pp_src1_bytes_per_token` counts only the rows the inventory adapter marks:
a quantized weight that is not an expert stack, of a type the oneDNN PP scratch is
enabled for and the PP admission serves. That is the set `acquire_onednn_pp_scratch`
supplies, so the activations half is sized from the ops that ask for it.

**`onednn_reorder` is not `onednn_eligible` times a constant, and it is not
bounded by `any_tensor`.** Both surprises are load-bearing:

- The oneDNN matmul weights reorder holds a **dequantized f16 copy**, so its size
  is the element count × 2 — a per-type expansion (Q4_0 3.56×, Q8_0 1.88×,
  MXFP4 3.76×), not one factor. Across a mixed-quantization model the largest
  *stored* eligible tensor and the largest *expanded* one are different tensors,
  so the maximum must be taken over the expanded sizes. Scaling the stored
  winner by its own factor under-sizes whenever a lower-bit-rate tensor with
  more elements exists — a worked case is Case 2b in
  `ggml/src/ggml-sycl/tests/test-zone-sizing.cpp` (23% under).
- It **legitimately exceeds `any_tensor`**. On Mistral 7B Q4_0 the largest tensor
  in the model is 102.5 MB and the largest reorder buffer is 112.0 MB. Do not
  add an `onednn_reorder <= any_tensor` assertion, budget clamp, or collapse
  check — it would fire on a healthy model. `is_monotonic` in the unit test
  deliberately omits it and says so.

The expansion is computed in `unified_cache_adapt_zone_inventory`, the only
party with ggml's type traits, and carried as `zone_tensor_desc::reorder_size`.
The classifier TU never derives it — that is the same rule that keeps it from
deriving a size from `ne`, and it matters for the same reason: `ne[2]` is the
expert count on MoE weights, so a 2-D-only product under-states a 3-D tensor
by 32×.

**Rule for adding a consumer:** pick the maximum matching your path. Reach for
`any_tensor` only when the path really does accept anything, and say why in a
comment — an unjustified `any_tensor` reintroduces exactly the over-provision
this exists to remove.

One consumer stays on the model-wide class, and its comment says why:
`s1_per_inflight_bytes` backs the S1 preload, which streams every tensor bound
for a device, the embeddings included. Narrowing it to a per-layer maximum
would be this bug in reverse. It leaves out only the one class the next
paragraph describes, a gather-only table the plan keeps on the host, which S1
never streams.

The MoE batched MMVQ scratch is a planned term of the device SCRATCH zone,
`placement_plan::moe_mmvq_scratch_bytes`. Each MUL_MAT_ID op that
`mmvq_moe_batched_dispatch` runs takes two buffers from that zone: a Q8_1 copy
of its activations (K padded to `QK8_1`; one row a token for gate, up and fused
gate_up, one row a routed slot for down) and an ids table (`n_tokens *
n_expert_used` int32). An MXFP4 op whose rows the dispatch groups on the device
also takes its grouping tables from the zone, per op: E expert ids, E + 1
offsets, one row entry a routed slot, two tables of E * ceil(slots / 16) chunks
and a counter, all int32 (`mmvq.cpp`, `mmvq_moe_*_device_grouped_*`), so the
bound counts them for every MXFP4 expert stack. The host-grouped XMX-tiled
path's tables are not counted: they are cached on the weight
(`moe_grouped_scratch`, allocated `persistent`), outside the zone. The dispatch
hands every such buffer to `retain_handles_until_event`
(`mem-handle.cpp`), whose detached drain thread drops them once the op's
completion event fires. Nothing makes a later op wait for that release: no
allocation waits on an earlier op's event, the zone's allocator reclaims
nothing when it is asked for room, and the host waits a prompt does run (the
routing-ids snapshot, once per ids tensor per graph; the scheduler's split
syncs) order device work, not the drain. Gate, up and down of one layer even
share one ids snapshot with no wait between them. So nothing bounds how many
ops hold their scratch at once, and the bound is every expert op's buffers
together (`zone_moe_mmvq_scratch_bytes`'s `graph` sum) at the micro-batch the
context runs. A measured high-water of one op's demand is the drain winning a
race, not a depth to plan on, and no host wait is added to force a depth of one
(every wait is event-chained). Each buffer is counted as the zone's allocator
places it (`zone_moe_mmvq_op_bytes`, test-zone-sizing Case 46): its request
rounded up to the 256-byte block grain, `k_zone_arena_alignment`, which
`unified-cache.cpp` asserts equals `tlsf_allocator::block_grain`. Every request
here asks an alignment of at most that grain, so `round_request` rounds by it. A
placed block costs nothing beyond the rounding: the allocator keeps its metadata
in host memory, so no header sits in the zone, and it splits a free block only
where a whole grain is left, which in a zone reserved in whole grains leaves
every block exactly its rounded request. The bound counts bytes, not where they
land, so a zone whose free bytes lie in pieces smaller than a buffer can still
miss it.

The zone is planned for the whole bound where it can be, because a request the
zone cannot place is a miss: an allocation no plan counted. While the card has
room outside the arena it is served from raw device memory there; on a card
with no headroom the allocation fails and the dispatch refuses the buffer by
name (`q8-scratch-alloc`, `ids-scratch-alloc`, `device-group-alloc`). What
happens next depends on the expert type:

- Q1_0 and NVFP4 have one executor on the card, this dispatch, in AOS layout
  (`moe-mmvq-tables.hpp` admits them in no other layout, and `ggml-sycl.cpp`
  gives the direct recipe only to the private route-testing build). The
  planner route ends the op with a named refusal
  (`ggml_sycl_moe_q1_nvfp4_refusal_text`, thrown as `ggml_sycl_fallback_error`),
  and the graph compute returns `GGML_STATUS_FAILED`
  (test-moe-q1-nvfp4-dispatch-refusal).
- Every other type the dispatch admits takes another route: the planner
  route's per-entry dispatch, or the route the batched dispatch was tried ahead
  of (decode-direct, hybrid decode, MXFP4 grouped down, planned PP).

The rule, `zone_scratch_zone_plan` (test-zone-sizing Cases 47 to 49): what the
zone must hold (`required`) is the larger of its default
(`GGML_SYCL_COMPUTE_ARENA_MB`, else 128 MiB, or 512 MiB for a load without flash
attention) and the non-FA attention raise,
which has no miss path; the zone is planned at the larger of that and the bound,
with the headroom for unplanned consumers on top (the default when the variable
names no size, 0 when it does; nothing for a plan with no bound), held to two
limits, `wanted = max(required, min(bound + headroom, quarter, required + room))`.
A limit that holds the bound but not the headroom drops headroom and names no
clamp (Case 58):

- `quarter` is a quarter of the available budget, the one figure the ensure
  also clamps the non-FA raise to, so that no SCRATCH raise for a consumer with
  a fallback starves the WEIGHT zone;
- `room` (`zone_arena_scratch_room`) is the most the arena's reserve accepts on
  top of `required` with the ONEDNN and RUNTIME zones as planned: every
  single-chunk and N-chunk check the reserve passes with `required` still
  passes. Without it the bound could make the reserve refuse a load the zone
  without it would have reserved (`RESERVE_FAILED`): a single chunk with no
  16 MiB left beside the tail, a tail plus 16 MiB that the per-chunk cap
  cannot hold, or weight chunks below 16 MiB. `arena_reserve` makes each of
  those checks through the zone-sizing functions the room is built from, so
  the two cannot disagree. It sums the tail once, with the same
  `zone_arena_tail_bytes` the room sums its tails with, and refuses a sum that
  wraps before either layout reads it.

Both limits apply to every expert type, the two with no fallback included. The
bound is a worst case, every expert op's buffers live at once, and far from
what a run holds: on the Qwen3.6-35B-A3B NVFP4 vehicle at 2048 rows the zone's
use line measured a high-water of 9.06 MB, one op's two buffers live, in a
727.5 MB zone. Refusing a load because the arena cannot hold that bound would
refuse a model that runs. A clamped zone still holds the quarter or the room,
and only a true miss beyond it, on a card with no room outside the arena, costs
anything: the dispatch refuses the buffer late and by name, a refusal that
never aborts and that for Q1_0 or NVFP4 is a failed compute. The route an op of
another type falls to then makes its own allocations.

Either limit can hold the zone below the bound; the ensure then logs one WARN
per bound figure, the line `zone_scratch_clamp_text` builds (test-zone-sizing
Case 50): the zone it plans, the bound, the limit that held it with the quarter
and the largest zone the reserve accepts, what the zone must hold, the miss
path (`k_zone_scratch_miss_path_text`, which the kept zone's WARN shares), and
what a user can do: the bound follows the micro-batch, so a smaller `-ub`
lowers it. A room of 0 is also what a zone the reserve refuses outright gets,
so the ensure asks `zone_arena_scratch_accepts` at `required` as well; when the
reserve refuses even that zone, the line says so instead of naming a zone it
accepts. The planner computes the bound at the context's micro-batch (the
load's planning micro-batch until a context names one) and publishes it, and
its plan line states only the bound: the ensure, which sees both limits, states
the zone it plans. The runtime context transaction re-sizes the bound at the
context's micro-batch, raises the published bound and asks for the zones again
when the zone is smaller. A context never lowers the published bound, but each load's
plan publishes its own figure (the late pass, another model's load, a non-MoE
model's 0), and a rebuild with nothing live sizes the zone to the plan as it
stands, smaller than before if the plan is: the zone is never shrunk while
anything is live. A rebuild that live allocations block keeps a zone that holds
what it must without the bound (`zone_scratch_kept_bytes`) and says so once per
wanted size at WARN. That is never a refusal and never a reset of a zone with
live handles: a request the kept zone cannot place takes the miss path above,
and the zone's use line at cache teardown (`zone_scratch_use_text`) counts it
as a miss, a placement the zone refused that its caller spilled to raw device
memory or refused (`reserve_persistent_scratch` and `unified_cache::arena_alloc`
refuse rather than spill), so a miss count above zero is how an under-sized
zone shows. On Qwen3.6-35B-A3B
NVFP4 one layer's three expert ops take 9312 bytes a row (gate 2336, up 2336,
down 4640) at a row count that is a multiple of 8, where every ids table is
whole grains and the rounding adds nothing: over 40 layers that is 181.9 MiB
at 512 rows, below the default, and 727.5 MiB at 2048 rows (41 layers, the
early plan's: 186.4 and 745.7 MiB). The bound passes the default between 1441
and 1442 rows (536770560 and 537139200 bytes, rounding included). A load plans
twice, from the file's tensors (the MTP block's experts included) and then from
the tensors it created, so each plan's line names its tensor count. The term this replaces, `moe_q8_workspace_bytes`
(`max_tensor_bytes / n_experts * 1.1 * n_expert_used`), had no reader and is
gone.

The host STAGING and SCRATCH zones, which hold only copies, leave out exactly
one class: a tensor the loader marked gather-only (`get_rows_only`) that has at
least one plan entry and none on a device. `plan.max_copied_tensor_bytes` is
`max_tensor_bytes` without those tensors; STAGING (`s1_per_inflight_bytes` and
the per-entry pair term), the SCRATCH fold and the commit floor in
`placement_plan_host_zone_commit_terms` read it, and `max_tensor_bytes` keeps
its meaning for every other reader. Such a table is read in place by the CPU:
S1-PRELOAD serves it from the mapping or a WEIGHT-zone copy, and no fill,
readback or CPU fallback copies it. Gather-only alone is not the test, because a
device-resident token embedding is gather-only and takes a staged fill. The rule
is the narrow one on purpose: `staging_buffer_pool` allocates with
`forbid_host_zone_growth`, so an under-sized STAGING zone is an abort at load,
not a slow path. On Qwen3.8-Flash-Next the left-out tensor is the 51,880.1 MiB
`per_layer_token_embd.weight`, which on a mapping load sized STAGING at
103,779.4 MB and SCRATCH at 52,362 MiB that nothing could use.

### There are TWO oneDNN sizing sites, not one

This is the trap most likely to waste a future change:

- `plan.onednn_scratchpad_bytes`, set in `populate_host_zone_sizing`, is the
  plan-level figure and the one the `[SYCL-PLAN]` line reports. **It does not
  size the VRAM ONEDNN zone.**
- The pair published in `populate_inventory_globals`
  (`ggml/src/ggml-sycl/ggml-sycl.cpp`) is what actually sizes it:
  `unified_cache_set_planned_onednn_scratchpad_pair` stores the two halves
  and writes their sum into `g_planned_onednn_scratchpad_bytes[device]`, which
  `ensure_planned_arena_zones` reads when it lays out the arena. The global
  `g_tensor_inventory_onednn_scratchpad_bytes` beside it holds the same sum
  for the `[SYCL-PLAN] inventory oneDNN scratchpad` log line only.

Both narrow through the same `unified_cache_adapt_zone_inventory` +
`zone_scoped_maxima` pair, and both take the pair from ONE definition,
`unified_cache_plan_onednn_pp_pair` (weights half `onednn_reorder`, activations
half `onednn_pp_src1_bytes_per_token × n_ubatch` at the Graph scratch shape's
micro-batch, through the pure `zone_onednn_pp_pair_plan`). The intake publishes
the pair's two halves with `unified_cache_set_planned_onednn_scratchpad_pair`
after the KV inputs give it the context shape.
`tests/test-sycl-onednn-pp-scratch-plan-source.py` fails when either site
leaves the shared definition. **A future consumer that changes only one of the
two will appear to work and change nothing** — the plan figure moves in the log
while the zone stays exactly as large as it was. Note the second site
lives in `ggml-sycl.cpp`, where codescout's index is blind; `search_text` for a
symbol there returns the `unified-cache.cpp` occurrences and silently omits it.
Verify with `cat ggml/src/ggml-sycl/ggml-sycl.cpp | grep -n '<pattern>'`.

`plan.onednn_reorder_bytes` is a third consumer of the same maxima — it is the
reorder buffer alone (no activations half) and feeds the minimum-zone-size sum
in `populate_host_zone_sizing`. It takes `onednn_reorder` for the same reason
the weights half does.

### What the narrowing actually reclaimed

Measured before/after (`57db1e693` → `b36bb603b`), Task 8. **VRAM and host are
separate budgets; never sum them.**

| budget | model | before | after |
|---|---|---:|---:|
| VRAM ONEDNN zone (both cards) | GPT-OSS 20B | 1173.6 MB | 268.9 MB |
| VRAM arena weight zone, B50 | GPT-OSS 20B | 13348.4 MB | 14253.1 MB |
| VRAM arena weight zone, B70 | GPT-OSS 20B | 29578.1 MB | 30482.9 MB |
| host SCRATCH zone | GPT-OSS 20B | 2644.1 MB | 1287.0 MB |
| host SCRATCH zone | Mistral 7B | 442.2 MB | 229.0 MB |

**Only the VRAM half converts into granted MoE layers.** The 904.7 MB the ONEDNN
zone gives up is picked up exactly by the arena weight zone, and on the B50 the
MoE down-i8 layout pass turns it into **4 more granted layers, 6/24 → 10/24** at
~261 MB per tensor. The B70 already granted all 24 in both builds, so there the
same 904.7 MB is idle headroom. The host SCRATCH reclaim (−1357.1 MB on GPT-OSS,
−213.2 MB on Mistral) is host memory and moves no VRAM budget at all.

`cpu_quant_buffer_bytes` shrinks too, but it has **no reader anywhere** — it is a
diagnostic figure, not a provision. Do not add it to a reclaim total.

Mistral reclaims **zero VRAM**, and that is the floor working rather than a
failure: both the before estimate (205.1 MB) and the after estimate (63.0 MB)
sit under the 256 MB ONEDNN zone floor, so the zone is 256 MB either way.

### When a predicate under-estimates

A request larger than the planned zone grows it **through the unified cache** —
never a direct allocation — and the existing refusal to rebuild the arena while
live leases are held is preserved, not routed around. A wrong predicate
therefore costs a reallocation, not a crash.

`reserve_onednn_scratch` reaches its growth path for two causes that are logged
distinctly and **must not be conflated**:

- `planned zone under-estimated` — the request exceeded the planned zone. This
  is a sizing defect, and the only case
  `zone_sizing_record_underestimate("onednn", …)` counts.
- `zone fragmented` — the zone was large enough but the sub-allocation failed
  anyway. An allocator condition; counting it would blame the predicate for
  something it did not do.

`GGML_SYCL_DEBUG=1` prints `[SYCL-PLAN] zone sizing coverage: onednn
observations=N underestimates=M` once per plan. The *observation* count is what
distinguishes "the path was never entered" from "the path was entered and the
predicate held" — both leave the under-estimate count at zero and they mean
opposite things.

**What to do when the warning fires:** identify the tensor whose structure
defeated the predicate, correct the predicate in `zone-sizing.cpp`, and add the
case to `ggml/src/ggml-sycl/tests/test-zone-sizing.cpp`. **Do not raise the
estimate back to `any_tensor` to silence it** — persistent growth is worse than
the original over-provision, but so is reinstating it.

### A non-tensor consumer: the non-FA batched mul_mat scratch floor

Every consumer above sizes from a maximum over the *tensor inventory* —
`zone_scoped_maxima()`'s classifier groups tensors by `(type, ne)`. The
non-flash-attention batched mul_mat scratch demand
(`unified_cache_nonfa_attn_scratch_demand_bytes()`, llama.cpp-oyfl) is
**not** that kind of consumer: nothing it needs is a weight tensor. When
flash attention is off, each layer's attention runs through
`ggml_sycl_mul_mat_batched_sycl()` (`ggml-sycl.cpp`) twice — KQ =
`mul_mat(K, Q)`, then KQV = `mul_mat(V, softmax(KQ))` — and both calls
stage their non-f16 operand into an f16 buffer via
`scoped_unified_queue_temp`, whose shape comes from
`ggml_sycl_transient_device_intent()` (`common.hpp`): on the calling
thread's COMPUTE path — not recording a command graph, the common case
for this dispatch — that sets `prefer_vram_zone = SCRATCH`; while
recording, it takes the GRAPH_TMP shape instead and does not name SCRATCH
at all. This formula models the COMPUTE-path demand. The
KQV call's staged operand is `kq_soft_max`, shaped
`[n_kv, n_ubatch, n_head]` — at long context this dwarfs the KQ call's
staged Q operand — so the formula keeps only that term:

```
demand = max(16 MiB, n_head * n_ubatch * n_ctx * sizeof(f16) * 3)
```

**Rule for adding a consumer, extended:** when the demand scales with
*runtime shape* rather than any tensor's byte size, do not force it through
`zone_tensor_desc`/`zone_scoped_maxima` — follow the pattern this consumer's
sibling, `onednn_graph_scratch_zone_floor_bytes()`, already established: a
free function taking the shape directly (`n_head`, `n_ubatch`, `n_ctx`),
fed by a `unified_cache_set_planned_*_shape()`/`get_planned_*_shape()` pair
of atomics (one triplet per consumer — the non-FA one is **not** a reuse of
the oneDNN triplet, because it is unconditional while the oneDNN one is
gated behind `GGML_SYCL_DNNL`), called from `populate_host_zone_sizing()`
right where `plan.planner_n_head_all_max/n_ubatch/n_ctx` are already known --
`planner_n_head_all_max` (llama.cpp-rqak) is the max query-head count over ALL
attention layers, distinct from the oneDNN-eligible-only
`planner_n_head_ctx_max`/`planner_n_head_swa_max` pair above, because this
guard's non-FA path runs on every attention layer regardless of oneDNN
eligibility.

**The c=3 concurrency factor is MEASURED from the llama.cpp-oyfl repro
log, not carried over by analogy.** An earlier version of this formula
copied the oneDNN floor's c=1.5 by analogy, and it under-covered the
repro: the log (session scratchpad `oyfl/fa_off-2026-09-07.log`) shows the
SCRATCH zone at 460.0 MB of its then 512 MB capacity immediately before the
failing request, whose own raw (no concurrency factor) demand at that
shape (n_head=32, n_ubatch=512, n_ctx=8192) is exactly 256 MiB — so the
real pressure was `460 + 256 = 716` MiB against a 256 MiB single-shot
request, a ratio of ~2.8x. c=3 clears that with a small margin. The
concurrency is not "one buffer plus headroom": `scoped_unified_queue_temp
::release()` (`ggml-sycl.cpp`) submits a marker event and keeps the handle
alive until it completes rather than freeing synchronously, and a
16-ubatch pp8192 run submits GPU work faster than each ubatch's release
event resolves, so several of the immediately preceding (smaller but
still substantial) ubatches' requests are typically still occupying the
zone when the largest one arrives. This is inferred from **one** repro's
zone-state snapshot, not fit to several independent hardware measurements
the way the oneDNN c=1.5 was (five captures, llama.cpp-0oxf comment
c-xcop).

**Two opposing pressures on this constant, both real.** Raise it only on
new hardware evidence (a real multi-point capture tracing SCRATCH_ZONE
occupancy across a whole pp8192 run) — never lower it without such
evidence, because lowering trades away the margin this check exists
to keep ahead of the abort it prevents. But raising it is not free
either: this is a headroom check, not a true worst-case model, so a
larger `c` also refuses **more** contexts that would actually have run
— trading false refusals for margin, on the same unvalidated single
snapshot. Neither direction is free; do not move this value without a
multi-point capture backing the move. `GGML_SYCL_NONFA_ATTN_SCRATCH_MB`
overrides the formula outright, so applying a future measurement needs
no code change.

**Where this can and cannot help, and why the automatic case is
llama.cpp-fkpg's scope, not this one's.** Like every zone above, the
SCRATCH zone is sized once, before the arena's single physical chunk is
allocated at model load — raising it later cannot resize that chunk.
`ensure_planned_arena_zones()` raises `scratch_zone` from this formula the
same way it raises `onednn_zone` and `runtime_zone` from theirs (bounded to
a quarter of the available budget, same reasoning as the oneDNN clamp), but
for the standard model-load flow this can never fire with the real shape:
`llama_model_sycl_make_placement_envelope()` (`llama-model.cpp`) hardcodes
`envelope.n_ctx = 0` unconditionally, so no caller's real `-c`/`-p` reaches
`plan.planner_n_ctx` before weights stream into the arena. Piping the real
context size back into pre-load sizing is llama.cpp-fkpg's scope — this
raise only takes effect automatically once that lands. `ggml_backend_sycl
_set_runtime_context()` also makes one opportunistic re-plan attempt with
the real runtime shape (`unified_cache_ensure_planned_arena_zones()`, the
same call `reserve_onednn_scratch()`'s own comment already documents as
succeeding only in "the rare case where the arena is still empty") —
cheap and harmless, but not expected to succeed once weights hold live
leases; its own log line only claims "raised" when the zone's capacity
actually grew, and otherwise reports only what was observed ("did not
raise the SCRATCH zone (... unchanged)") rather than naming a specific
cause this code never actually checked.

**An asymmetry between the two callers (llama.cpp-rqak), worth knowing
before touching either path.** An explicit `-fa 0` context goes through
the FULL transaction above and records its real runtime shape via
`unified_cache_set_planned_nonfa_attn_scratch_shape()` (restoring the
previous shape if the guard refuses); an AUTO context that resolves OFF
goes through `ggml_backend_sycl_recheck_runtime_context_flash_attn()`'s
narrow re-check instead, which deliberately records nothing (no replan, no
restore-on-refusal -- see its `allow_replan=false` call). So an
AUTO-resolved-OFF context is checked against whatever shape was recorded
earlier (at load time, or by a prior explicit `-fa 0` context), never its
own. This has no practical effect today, because the plan-time raise this
recorded shape feeds is already a no-op past model load for the reason
above -- weights hold live leases by the time any runtime-context call
happens, so there is nothing for a missed recording to have changed.

**The check is EMPIRICAL, not a modeled worst case, and has already been
revised once on new hardware evidence — read this before tightening or
loosening it.** A first draft of this predicate (llama.cpp-oyfl round 2)
reasoned from first principles that a SCRATCH-zone-capacity comparison
alone was insufficient: a zone overflow does not fail outright
(`unified_alloc()`, `unified-cache.cpp`, falls through to a raw device
allocation OUTSIDE the fixed arena when a preferred zone is full), and
that same outside-arena headroom is what the SYCL scheduler's own compute
buffer draws on when it regrows to the context's real `n_kv`
(`llama_context::graph_reserve()` reserves it at the KV cache's own
reserve-time `n_kv`, `llama_kv_cache::get_n_kv()`, sized from
currently-used cells — 0 at construction — not the real `n_ctx`; a
deliberate upstream design for graph-shape stability, not something to
change here). That draft modeled and summed every such term (compute
-buffer regrowth, SCRATCH overflow, oneDNN scratchpad) and compared the
sum against live free VRAM outside the arena, predicting the repro would
run once `GGML_SYCL_NONFA_ATTN_SCRATCH_MB=768` (the exact `c=3` demand)
eliminated the SCRATCH term (predicted available ~1334 MiB vs. ~1200 MiB
needed).

**Hardware measurement falsified that first model.** On the B50, the same
`-fa 0 -p 8192` repro with `GGML_SYCL_NONFA_ATTN_SCRATCH_MB=768` still
aborted (rc=134, staging-allocation failures, a VRAM-exhaustion line) — a
sweep across `768`/`1536` MiB zone sizes, `GGML_SYCL_VRAM_BUDGET_PCT=85`
(shrinking the arena to grow outside-arena headroom to ~4.0 GB), and an
explicit `GGML_SYCL_VRAM_ARENA_EXTERNAL_HEADROOM_MB=3072` override all
still aborted, each time with tens of MB free rather than the modeled
headroom. The B70 (default ~2 GB outside its arena, and again with
headroom raised to ~4.0 GB) aborted identically. So the non-FA `-p 8192`
prefill consumed roughly 2–4 GB **outside the fixed arena on both discrete
cards**, far beyond anything the compute-buffer/SCRATCH/oneDNN model
above accounted for, and no zone size or headroom override recovered it —
filed as **llama.cpp-k1ev**, an unidentified outside-arena consumer
specific to the non-FA path. On the pre-o3a0 tree this was read as also
falsifying the model's original motivating concern (a card with more
outside-arena headroom, e.g. the B70, would wrongly refuse a shape that
actually runs): both cards aborted at the same shape there, so the
zone-only check that shipped (llama.cpp-oyfl round 3) was not observed to
be more conservative than reality on either card measured so far, and it
was adopted as the refusal: refuse when `nonfa_demand >
zone_capacity(SCRATCH)`, labeled **"scratch-limited"**.

**That zone-capacity predicate was itself falsified on 2026-09-09, on the
tree merging llama.cpp-o3a0 + oyfl + rqak (`f594574bf`) — task
llama.cpp-pvjr.** A bracketing sweep with the guard disabled
(`GGML_SYCL_NONFA_ATTN_SCRATCH_MB=0`, so each shape runs or fails on its
own hardware merits, not the guard's opinion) on Mistral 7B Q4_0,
`-fa 0`, `n_ubatch=512`:

| card | `-p` | demand `d` | outcome |
|------|-----:|-----------:|---------|
| B50 (free 1627.3 MB) | 6144 | 576 MiB | ran clean |
| B50 | 7168 | 672 MiB | ran clean |
| B50 | 8192 | 768 MiB | **aborted** (VRAM exhausted, free=29 MB) |
| B70 (free 2045.2 MB) | 8192 | 768 MiB | ran clean |
| B70 | 11264 | 1056 MiB | ran clean |
| B70 | 12288 | 1152 MiB | 4 outside-arena staging failures, survived only on the scalar fallback |

`p6144`/`p7168` both exceed the then 512 MiB SCRATCH zone yet ran clean on
BOTH cards, and the B70 additionally ran `p8192` clean — all three would
have been wrongly refused by the zone-capacity predicate, which keys off
a resource (this one SCRATCH zone) unrelated to what actually runs out
(outside-arena VRAM on the card with less of it). The B70's own
outside-arena growth above `p6144` is now explained by visible terms: the
scheduler's compute buffer (the f32 KQ tensor, which doubles there as it
scales with `n_ctx`) plus the batched-F16 `src1` staging buffer (up to
~370 MB at `p12288`) plus oneDNN scratch overflow (~126 MB) sum to
almost exactly its measured outside-arena headroom at `p12288`. The B50
still carries an extra, unattributed ~0.1–0.9 GB over the measured range
— llama.cpp-k1ev's consumer, now bounded far tighter than the pre-o3a0
"2–4 GB on both cards" figure, and apparently absent on the B70 within
this range.

**The refusal predicate is now: refuse iff `demand + reserve > free`**,
with `free` the device's LIVE free memory at guard time
(`ggml_backend_sycl_get_device_memory()`, not the arena's stored
`external_headroom()`, so a `GGML_SYCL_VRAM_BUDGET_PCT` override or
another tenant on the card — e.g. ComfyUI holding VRAM on the B70 —
changes the answer honestly instead of going stale) and `reserve` the
EMPIRICAL constant
`unified_cache_nonfa_attn_outside_arena_reserve_bytes()` = **928 MiB**.
That figure is bracketed from the sweep above: the B50 bracket (`p7168`
clean, `p8192` refused) gives `859 < R <= 955` MiB; the B70 bracket
(`p11264` clean, `p12288` degraded — treated as refuse, since a caller
that wants that context to run should not silently get a
perf-degraded one instead) gives `893 < R <= 989` MiB; the intersection
is `893 < R <= 955` MiB, and `R = 928 MiB` was chosen near its middle —
margins at the four measured bracket points are 27–69 MB, i.e. at the
sweep's own 1024-token resolution, not exact. The sweep ran with a
512 MiB SCRATCH zone that held part of the staging, and the zone's floor is
now 128 MiB, so `reserve` is `R` plus 512 MiB less the zone's capacity
(`zone_nonfa_outside_reserve_bytes()`, llama.cpp-ni7y; a larger zone earns
nothing). No new sweep was run: on the B50 the non-flash-attention 2048 and
4096 token prompts already fail on master (llama.cpp-auq8). `R` absorbs the oneDNN
overflow, the `src1` staging buffer, and the B50's residual k1ev
consumption, all **only over the measured range**; a shape well beyond it
is refused conservatively rather than extrapolated.

The demand term `d` itself is unchanged — still `n_head * n_ubatch *
n_ctx * sizeof(f16) * 3` (6 bytes/element) — even though the B70's own
visible consumers above scale closer to ~10 bytes/element (the doubling
f32 KQ compute buffer on top of the f16 staging term). A single `R` does
not fit both cards at that higher slope (at 10 B/elem the B70 would need
a fixed term ≤ 203 MB while the B50 needs > 289 MB — no single value
satisfies both), which is itself the k1ev signature: the B50 carries an
outside-arena consumer the B70 does not. Keeping `d` at 6 B/element and
letting `R` absorb the difference is what makes one constant work for
both cards across the measured range.

The zone comparison is dropped from the refusal entirely — it is exactly
what over-refused `p6144`/`p7168` above. The opportunistic SCRATCH-zone
re-plan (`unified_cache_ensure_planned_arena_zones()`) is unchanged; it
still runs for its own INFO logging, but only on the full transaction
(`allow_replan=true`) — never on the narrow re-check, and not at all when
`GGML_SYCL_NONFA_ATTN_SCRATCH_MB=0`, since the explicit-0 skip returns
before either the re-plan or the fit/refuse decision. A refusal now
reports `needs` (= demand + reserve, broken out as `demand`/`reserve`),
`free`, and `over_by`, plus the largest-fitting `-c` at `capacity = free -
reserve` (`unified_cache_nonfa_attn_scratch_headroom_capacity_bytes()`,
labeled **"headroom-limited"**, replacing "scratch-limited" — it is
bounded by this device's own live outside-arena headroom, not a zone or a
whole-device guarantee). An explicit `GGML_SYCL_NONFA_ATTN_SCRATCH_MB=0`
skips the guard entirely, before any comparison — `0 + reserve` compared
against `free` would otherwise refuse any card with less than 928 MiB
free, which is not what "disable" means. The refusal still names `-fa
1`/`auto` or a smaller `-c` as the only remediations with hardware support
— it deliberately does **not** suggest `GGML_SYCL_NONFA_ATTN_SCRATCH_MB`,
since that variable only replaces the demand term `d`, not the reserve
or the headroom comparison; treat it as an experimentation knob for
investigating k1ev, not a user-facing fix. Do not reintroduce a
zone-capacity-only or compute-buffer-regrowth-only predicate without
new hardware evidence that k1ev's consumer is understood and bounded
— the reasoning behind each retired predicate was sound in isolation
and still wrong in practice, which is the whole lesson of this subsection.

### The flash-attention counterpart: oneDNN Graph scratch above the planned zone

With flash attention on, attention runs through oneDNN Graph SDPA, whose
scratch lives in the ONEDNN zone beside the primitive-API pair. The load sizes
that zone's Graph room for the shape it was told (the Graph floor above). A
later context can ask for more: a micro-batch the automatic micro-batch trial
probes above the planned one, a larger `-c` than the hint, or an API caller
that gave none. The part of its scratch above the room goes DIRECT
(`onednn_graph_scratch_alloc_direct_locked()`, `unified-cache.cpp`), which
names no zone and so draws raw device memory outside the arena, and which
aborts the process when the card has none left.

The runtime-context transaction therefore asks, right after the non-FA check
and before the dense scratch is re-planned
(`ggml_sycl_check_onednn_graph_scratch()`,
`ggml-sycl.cpp`), whether that part fits outside the arena. When the
context's Graph scratch (`zone_onednn_graph_scratch_floor_bytes()` at the
context's own shape and the DIRECT cap) exceeds the Graph room (the part of
the zone no other planned consumer may take), the part above the room, plus
the hold's worst-case spill
(`ggml_sycl_planned_scratch_hold_spill_bound()`, the figure the non-FA check
adds), must leave the 256 MiB driver headroom
(`kSyclArenaMinExternalHeadroomBytes`) of the free memory the non-FA check
compares with (`unified_cache_hold_free_before()`, the cache's ledger, not a
bare driver read). A scratch the room holds draws nothing outside the arena,
so it fits whatever the free memory and the spill are (the hold check judges
its own spill): a card already under the headroom still runs a micro-batch
the room holds, and a refusal there names the largest one. The arithmetic is
`zone_onednn_graph_uncovered_bytes()` and `zone_onednn_graph_fit_largest_ub()`
(`zone-sizing.cpp`, `test-zone-sizing` Case 24h).

The Graph room is the room no other planned consumer may take: the ONEDNN
zone's capacity less the most the pair admission lets the primitive-API pair
grow to (`unified_cache_get_onednn_pp_pair_bound()`: its plan, or the capacity
less the Graph floor when that is larger, from the plan the same cache stored
when it sized the zone). `unified_cache_get_onednn_graph_room()` returns it
from one read of the capacity, so an ensure that rebuilds the zone between
two reads cannot pair one capacity with the bound of another. It is not the
capacity less the pair's live plan: an op's pair admitted into the slack
above its plan is not given back, so room counted there could be taken from
under the context this check passed. Two draws nobody plans can still
take part of the room: the per-op primitive user scratchpads
(`allocate_onednn_scratchpad()`, `common.hpp`), which also prefer the ONEDNN
zone, and the pair's growth step, which holds the superseded pair and the new
one in the zone at once while the old one drains. A Graph request they crowd
out goes DIRECT; the check does not count them. The growth step is reached
only with a stored plan whose halves do not fit the pair bound (not a state
the arena builds from a consistent plan: it floors the zone at the bare
plan), with no planned pair stored, against a pair held from an earlier
stored plan of a zone that was kept, or when two admitted ops exceed the
plan in different halves of a zone with slack: the
admission refuses an op whose per-half maximum with the planned pair leaves
the bound (`zone_onednn_pp_scratch_planned`).

**Design choice: refuse only when the part above the zone does not fit
outside the arena.** Refusing every context whose Graph scratch exceeds the
zone was rejected: it would refuse Qwen at `-ub 2048`, which runs correctly
with the part above the zone served by the DIRECT path (at most the cap
outstanding), whenever the load's hint was smaller.

The check stands aside when flash attention is off (the non-FA check above
covers that path) and when the Graph allocator is disabled
(`GGML_SYCL_ONEDNN_CACHE_ALLOCATOR=0`). On a real transaction the optional
layout copies have already yielded by then, as for the non-FA refusal. It has
no side effect beyond the free-memory reading the non-FA check also takes, so
an auto-ubatch probe asks it too and the ladder sees the verdict a real context
would get. The refusal (`ggml_sycl_onednn_graph_scratch_advice()` writes its
last clause) names the load argument in which the refused shape exceeds the
shape the load published, and the largest power-of-two `-ub` whose part fits
as loaded. For a rung of the automatic micro-batch trial, the micro-batch
differs:

```
[SYCL-PLAN] runtime context update rejected: the oneDNN Graph attention scratch at n_ubatch=<N> n_ctx=<C>
(<D> MB, bounded by the <K> MB DIRECT cap) exceeds the <R> MB of the ONEDNN zone no other planned consumer may
take (the zone less the most the primitive-API pair may grow to), and the <U> MB above it, with the hold's <H> MB
worst-case spill, would leave device <d> under the 256.0 MB driver headroom (<F> MB free); the load planned the
zone for n_ubatch=<PN> n_ctx=<PC>; pass -ub <N> at load so the zone is planned for it, or run -ub <L>
```

The last clause names `-c <C>` when the context is the larger one, both
`-ub <N> and -c <C>` when both are, and neither when the shape is not above
the published one (the room is then smaller than the zone's plan for it, so
only `run -ub <L>` is offered). A device with no published shape says so and
names both. When no rung fits, `run -ub <L>` becomes `no -ub fits as loaded`.

The printed figures add up: `<U>` is `<D>` less `<R>`, and `<D>` is at most
`<K>` unless the 64 MiB minimum is larger. With the cap 0 (no cap) the
`, bounded by ... DIRECT cap` clause is left out and `<D>` is the formula.

A default command reaches this check. Without `-ub`, `common` gives the load
no micro-batch hint while its automatic micro-batch trial is on, so the load
plans the Graph room at its planning micro-batch, 512. The trial then probes
its rungs above 512 through this transaction in probe mode, and each such rung
asks for more than the room whenever the context is below the one at which
the DIRECT cap already binds at 512. Two device runs on the B50 (Mistral 7B
Q4_0, the Mistral gate prompt, no `-ub`):

- `-c 4096`, default cap: the room is 384 MB. Rungs 1024 and 2048 ask for
  more, the part above the room fits outside the arena, and both are
  admitted. The trial picks 2048, the same micro-batch as before this check.
- `-c 8192` with `GGML_SYCL_ONEDNN_GRAPH_DIRECT_CAP_MB=4096`: the room is
  768 MB. Rung 1024 (1536 MB, 768 MB above the room, 1556.1 MB free) is
  admitted. Rung 2048 (3072 MB, 2304 MB above the room) is refused at INFO,
  and the refusal names 1024. The trial runs 1024 and the output is right.

A probe refusal is logged at INFO and only lowers the trial's rung. With the
default cap the demand is at most 1 GiB, so a probe is refused only when the
free memory outside the arena is below the 256 MiB headroom plus the hold's
spill plus (1 GiB less the room). That condition, not a known default
command, is when a default configuration sees the refusal: Mistral on the B50
leaves about 1.5 GB outside the arena, so no default Mistral command does. A
context larger than the hint, or an API caller that names none, reaches the
check the same way. A context that auto flash attention later resolves to off was
judged with flash attention on here (the transaction runs before the
resolution) and is not re-asked by the narrow recheck.

### A context-time consumer: the PP MoE oneDNN ring above the RUNTIME zone

The PP MoE oneDNN scratch ring is one weight slot plus two slots that scale with
`n_ubatch` (activation, output), times the ring depth. On GPT-OSS 20B, while the
two slots were sized for a rectangle (below), it was 404.5 MB at `-ub 512` and
674.5 MB at `-ub 1024`. The RUNTIME zone is 512 MB. So on the B50 `-ub 1024` was
refused at the runtime-context update ("the RUNTIME zone has 505.3 MB available;
the largest -ub that fits is about 672", `llama.cpp-ibj0`), even with ~1.6 GB of
the shared KV/weight zone free. Sized for the packed scratch it is 235.2 MB at
`-ub 512` and 302.7 MB at `-ub 1024`.

**The MoE prompt ring.** The activation and output slots hold
`pp_moe_onednn_packed_rows_at(n_ubatch, n_expert, n_expert_used)` rows of one
scratch row each: one activation row is the widest expert's input width in half
floats, one output row its output width in floats. The loader sends the one-row
bytes and the two counts, and sizes no slot. `pp_moe_onednn_slots_at()` multiplies
them out and rounds each slot to 256 bytes; the load-time publish, the ring's
admission, the explicit micro-batch's room and the re-plan all size the slots
there. With `used = min(n_expert_used, n_expert)` and
`active = min(n_expert, n_ubatch * used)`, the bound is
`min(2 * n_ubatch * used + 63 * active, align64(n_ubatch) * active)`. The first
term holds because a GEMM group's members have at least half its head's rows, so
padding to the head at most doubles a member, and rounding a slot up to 64 rows
(`moe_pp_gemm_row_align`) adds at most 63 per expert; the second is the old
rectangle, every active expert padded to the busiest, which is smaller for very
few rows. The executor lays the scratch out with `moe_pp_pack_gemm_groups`
(`moe-pp-pack.hpp`), so the plan and the layout read one row alignment. The bound
assumes what MUL_MAT_ID routing gives, a row's picks being distinct experts. The
executor's admission refuses a request above the plan, so a routing outside that
assumption never overruns the slots: an SOA-claimed op takes the serialized MoE
route, and a tiled-claimed op fails its graph. The same refusal meets every
batched prompt MoE dispatch on a device whose publish could not size the ring. On
GPT-OSS 20B (32 experts, 4 used) `-ub 512` packs into 6,112 rows instead of the
rectangle's 16,384: slots of 33.6 MB and 67.1 MB instead of 90 MB and 180 MB.

**Which models plan a ring.** The loader sizes a ring for every MoE model, from
its gate, up, down and fused gate_up experts (`llama_sycl_is_moe_expert_weight_name`
in `src/llama-sycl-expert-names.h`). Two consumers plan it and claim its slots:
the batched prompt executor (its WOQ and f16 tables) and the MXFP4 SOA
per-expert staging. The load-time publish therefore plans no ring, weight slot
and depth 0, when no gate, up, down or gate_up expert has a type one of them runs
(`moe_pp_onednn_ring_serves_type` in `moe-mmvq-tables.hpp`, asked by
`ggml_sycl_inventory_ring_has_consumer`). It asks no runtime knob, so the ring a
load plans does not change with a knob that turns an executor off for one run.
A model with no ring logs "[SYCL-PLAN] no PP MoE oneDNN scratch ring on device N"
and no ring line.

A third claimant plans nothing: the BF16 grouped prompt arm of MUL_MAT_ID
(`ggml_sycl_mul_mat_id_bf16_grouped`, Task 24 of the Inkling plan below) claims a
slot of a ring the other two planned and writes no weight plane. It reads each
BF16 expert where it is loaded, uses only the slot's activation and output
planes, and is admitted on those two alone
(`pp_moe_onednn_admit_weightless_scratch` in `moe-scratch-admission.hpp`). BF16
is not a type the ring serves, so a model whose only MoE experts are BF16 plans
no ring, and there the arm declines every node quietly: the admission's
MISSING_PLAN is no WARN, the arm counts a `scratch_unplanned` decline before it
reads the ids, and the BF16 direct route runs the node.

Inkling 2 Mini plans one since its NVFP4 experts joined the executor's f16 table
(Task 21 of `docs/plans/2026-11-21-inkling2-mini-sycl-enable-profile-optimize.md`):
the MMID direct route steps aside for a prompt the executor claims while the ring
is planned (`moe_mmid_direct_defers_to_executor`). Its BF16 experts ride that
ring: a prompt node of at least 64 tokens runs on the BF16 grouped arm, and a
decode node, a shorter prompt node or a node the arm declines runs on the BF16
direct route. Its widest expert is the fused gate_up weight (K 2304,
N 2304, 128 experts, 8 used), so at `-ub 512` the ring is 558.6 MB: a 344.3 MB
weight slot (128 experts in the MXFP4 WOQ shape the loader sizes for), and
activation and output slots of 71.4 MB and 142.9 MB (16,256 packed rows of 4,608
and 9,216 bytes). Before the loader knew the fused name it sized the ring from
the down weight alone, 350.7 MB with a 172.1 MB weight slot, and then no consumer
claimed it: that demand sat in the RUNTIME zone beside the MMID device workspace,
which the zone's requirement does not count, and a second context at `-ub 128`
was refused for a ring nothing would claim. The weight slot still sits beside
that workspace, which the zone's requirement still does not count; what a second
context fits now has not been measured.

**A resident-only ring that displaces experts is dropped where that returns room
(Task 21, step 1d).**
The rule is the header comment of `moe-ring-consumer.hpp`: its clauses (a) to
(d), and where (d) fails. This section records how the load stage and the plan
dry run apply it and what was measured. The ring uses of a type come from
`moe_pp_ring_uses_of_type` in `moe-mmvq-tables.hpp`, read under the plan made
with the ring (`moe_pp_ring_uses_in_plan` in `moe-ring-consumer.hpp`), and
(b)'s other device route is the MMID direct route
(`moe_mmid_direct_route_runs_type`, Q1_0 and NVFP4). Task 29c (2026-11-30) made
NVFP4 a staged type, but its host experts run an immutable host recipe, so only
the prompt phase's window ring stages them, out of pinned memory. A plan that
holds that ring (a routed host expert left PINNED and window-ring room held,
`moe_pp_ring_plan_holds_window`; the default pinned load) gives NVFP4 its STAGED
use, and its ring is kept. A plan that holds none (`GGML_SYCL_MOE_PIN_HOST_EXPERTS=0`,
a plan with no ring room or over its host budget, any multi-device plan) stages
no NVFP4 host expert, so NVFP4 reaches the resident claim alone and the drop
set is NVFP4 again, as before Task 29c (Task 32a, llama.cpp-17my). Between Task
29c and Task 32a such a plan kept the ring silently: on the B50, with Inkling's
experts mapped, that cost 116 triplet groups of device room (2172 against 2288)
and about 3% of decode (llama.cpp-3x8s). The drop's re-plan publishes no ring
weight slot, so it holds no window-ring room and leaves its host experts mapped:
a drop cannot flip the pin decision back. A model whose IQ1_S, IQ1_M or IQ4_XS
experts, or whose pinned NVFP4 experts, overflow a card keeps the ring and pays
its room, which stages those host experts for prompts; a later context's
RUNTIME room for it is llama.cpp-0c4a (Task 29i). The measured paragraphs below
are from before Task 29c, on a mapped Inkling plan, which drops the ring again.

A ring that serves only resident layers serves a layer only when every expert
of the weight is on the card, and it stages no host expert. Its room comes out
of the weights, so on a card too small for the whole model it moves experts to
the host and buys nothing for them: on the B50 Inkling 2 Mini started its CPU
layers at 14 instead of 15, served 10774.6 MB of experts from the mapping
instead of 10215.0 MB, and ran pp 16.46 t/s and tg 6.56 t/s against 17.32 and
7.00 without the ring. The check is `moe_pp_ring_check_resident_only` in
`moe-ring-consumer.hpp`, asked through `ggml_sycl_plan_ring_resident_check`. It
counts an expert the plan does not place on a device as on the host, by the
plan's own convention (`placement_plan::expert_on_device`), a missing entry
included.

Where (a) to (c) hold, `ggml_sycl_stage_drop_displacing_ring` keeps what the
plan made with the ring published (`ggml_sycl_stage_ring_published`: the ring and
planner terms by `load_published_terms`, and the inventory's copy of the ring)
and reads the RUNTIME zone that plan holds (`ggml_sycl_ring_runtime_with_ring_bytes`,
below). It then publishes the device as a model with no ring consumer plans it
(the dense scratch at the planning shape, the ring as 0, the planner terms from
before the plans made with the ring) and reads the RUNTIME zone that needs; the
difference is the room the ring takes there (`moe_pp_ring_runtime_room`, 0 where
the zone needs no less). It reads the WEIGHT room the plan was packed against as
that plan's planner reads it (`ggml_sycl_ring_plan_weight_room`:
`unified_cache_kv_weight_capacity` at the budget the plan packed the device to),
0 where that planner reads no WEIGHT zone on the device: the device has no
active arena, or the plan is a multi-device one in GLOBAL cache mode, which packs
every device to its budget alone (`ggml_sycl_ring_planner_reads_zone`). Where
either figure is 0, a drop can return no room the planner sees
(`moe_pp_ring_drop_can_return_room`, the one predicate the plan dry run asks
too): the arena is asked nothing and the ring is kept. The early pass of the
Qwen3.6-35B NVFP4 load on the B50 is such a keep: another consumer sizes its
RUNTIME zone, 726.4 MB with the ring and without it. Otherwise the stage asks
the zones for the plan without the ring with the RUNTIME surplus given back
(below), and reads the WEIGHT room again. (d) holds only where it grew. A drop
therefore always means the ring gone, the arena rebuilt with a smaller RUNTIME
zone and a larger WEIGHT zone, and one more plan. That plan is final even if it
then holds every expert: its NVFP4 nodes take the MMID direct route, as before
Task 21. The WARN "[SYCL-PLAN] device N drops its PP MoE oneDNN scratch ring"
names the ring's MB, the host experts that caused it, the RUNTIME zone's new
size (read from the device's own arena, `ggml_sycl_ring_arena_runtime_zone_bytes`,
which creates no cache) and how much smaller it is, and the WEIGHT zone before
and after, and it says that the plan lines above it, from the plan made with the
ring, describe a plan that is not kept.

The WEIGHT zone is the measure, not the RUNTIME zone. A smaller RUNTIME zone
returns nothing to the weights where another zone takes the room: the SCRATCH
zone's MoE MMVQ bound is held to the room the reserve accepts beside RUNTIME
(`zone_arena_scratch_room`), so a plan without the ring can ask for a larger
SCRATCH zone, and a full rebuild would hand it the room RUNTIME gave up. The
give-back below never takes that rebuild, so the only rebuild a drop can cause
keeps SCRATCH and ONEDNN as built. The WEIGHT check still cannot be replaced by
"the give-back rebuilt the arena": that rebuild is a new reserve, and its layout
is the reserve's. An arena of several chunks is not rare here. The B70's is one
always: its runs reserve 30552 MB against a 29472 MB safe per-allocation cap
(`artifacts/perf-6ae16115c-longprompt/b70-mistral-pp8192-1.log`). A B50 reserve
made right after a destroy has fallen back to one: two chunks of the same total
whose WEIGHT zone is the tail chunk's 128 MiB KV share smaller, 11476.6 MB
against 11604.6 MB (`docs/backend/data/inkling2/t8b-lead-runs-0f4060d0f.txt`).
On the B70 a smaller RUNTIME zone shrinks the tail chunk and the WEIGHT zone
takes the room, as in one chunk. A B50 give-back whose rebuild falls back from
one chunk to two loses 128 MiB to the KV share for the ring's 47 MiB, so its
WEIGHT zone shrinks and the ring is kept. Only a tail chunk at its per-chunk cap,
where the KV share at its head would take the room, is dormant: the tail is the
zones beside WEIGHT and a KV share of at most 512 MiB
(`zone_arena_tail_chunk_bytes`, `zone_arena_tail_kv_reserve`), far below either
card's cap. The decision reads the WEIGHT room so it never has to know which
layout it got.

In every other case the ring is published again as it was
(`ggml_sycl_stage_ring_published::put_back`: the dense scratch re-planned at the
ring's micro-batch where it differs from the planning shape, then the ring's own
terms), and the plan made with it stands, with no second plan, unless the
give-back rebuilt the arena (below). Where no room returns, one INFO line,
"device N keeps its PP MoE oneDNN scratch ring ... a drop would give the weights
no room", gives the RUNTIME room and the WEIGHT room the plan packs against,
with the ring and without it. Where the plan read no WEIGHT room with the ring,
the line names why instead, through the reason the dry run's keep line names
too (`ggml_sycl_ring_no_weight_room_reason`): a multi-device plan in GLOBAL
cache mode reads no WEIGHT zone, or the device has no active arena or no budget
in the plan. Where the arena has live allocations and cannot be
rebuilt, one WARN says that the RUNTIME zone would need that much less without
the ring, that something points into the arena, and how many experts' worth of
room the ring displaces in this load (`moe_pp_ring_experts_worth`: the room over
the ring weights' mean expert size). A keep leaves no mark, so the next pass of
the load decides afresh on its own plan; a held keep can print its WARN at each
pass. Qwen3.6-35B NVFP4 on the B50 shows it: the early pass keeps the ring for
want of RUNTIME room, and the late pass, whose entry ensure sized the zone at
1147.4 MB with the ring, drops it and gives back 421.0 MB. The early keep leaves
nothing the late pass reads: it writes no mark, it puts back exactly what it
snapshotted, and with no room it asks the arena nothing. The late pass reads the
RUNTIME and WEIGHT figures of the arena its own entry ensure sized, and its drop
line's 421.0 MB less RUNTIME is the 421.0 MB more WEIGHT.

**Kept after a give-back.** Where the give-back rebuilt the arena and the WEIGHT
room did not grow (a rebuild that fell back from one chunk to several, above),
the ring is put back and the zones are asked for again with it
(`ggml_sycl_load_arena_options`, no give-back), so the arena holds the RUNTIME
zone the published ring needs before anything plans against it. That second
ensure is an ordinary rebuild for the plan made with the ring as published now,
not a restore of the arena the load had before the drop, and its layout is the
reserve's again: one chunk or several. So the stage reads the WEIGHT room once
more, and where it is less than the plan made with the ring was packed against
(`moe_pp_ring_kept_plan_again`) it answers `KEPT_PLAN_AGAIN`, and the caller
plans the device once more with the ring: a single-device plan with the
micro-batch's room where the candidate held it, a multi-device plan with every
device's budget read again. That plan is final, and the stage is not asked
again. A plan never stands against a WEIGHT zone smaller than the one it was
packed for: materialization refuses a planned expert the zone cannot hold
("[DIRECT-STAGE] WEIGHT zone full ... refusing unplanned host fallback"), and
the S1 preload then refuses the load ("[S1-PRELOAD] load refused: could not place ...").
A WARN, "device N keeps its PP MoE oneDNN scratch ring ... its arena was rebuilt
with a RUNTIME zone X MB smaller without it, but the WEIGHT room its plan packs
against did not grow", names the WEIGHT room with the ring, without it and after
the second ensure, and says whether the plan stands or is made again. What the
keep undoes: the published ring and planner terms, exactly, from the snapshot, a
RUNTIME zone large enough for them, and a plan packed against more WEIGHT room
than the zone holds. What it cannot undo: SCRATCH and ONEDNN zones a kept arena
held above that plan come back at the plan's sizes, the ONEDNN zone plan is
stored from the live plan alone, and the DIRECT Graph-scratch cap's snapshot is
taken again; WEIGHT room the two rebuilds lose to a change of layout stays lost
for the load, so the kept ring can leave the weights less room than a drop would
have; and a failed reserve or a refused teardown at that ensure refuses the
load, as any ensure of the stage does. `test-sycl-moe-ring-drop-source` (K1, S3)
pins the second ensure after the put-back, its refusal, the second WEIGHT read
and both callers' second plan; `test-sycl-moe-ring-consumer` pins
`moe_pp_ring_kept_plan_again` on the B50 fallback's figures; and
`test-sycl-load-zone-refusal-source` pins that both of the stage's ensures
refuse by name. A B50 reserve can take this path; no run has yet.

A drop holds for the rest of the load: the stage records every decision with
the load's transaction (`moe_pp_ring_drop_marks::record`), which marks the
device only for a drop, and the late pass publishes no ring before its entry
ensure (`ggml_sycl_stage_ring_dropped_by_this_load`). A direct planner entry has
no load transaction, so it marks nothing and decides afresh. A mark is keyed by
its load's transaction, and every load's is new, so a mark a failed or finished
load left is never read as a later load's. One mark per device is enough
because one load transaction is open at a time: the lifecycle registry refuses
a second begin while one is open (`LOAD_BUSY`, `Registry::begin_outer`), so a
second load is refused, never interleaved with the first, and no open load's
mark is overwritten.

The plan dry run asks the same decision
(`ggml_sycl_plan_dry_run_drop_displacing_ring`) on its own figures. It reads the
zone with the ring through the stage's own helper,
`ggml_sycl_ring_runtime_with_ring_bytes`: the planned zone no more than the
arena's RUNTIME zone where an arena is active, and with no arena the planned
zone with an unanswerable figure read as the floor the ensure keeps for it
(`moe_pp_ring_runtime_with_ring`). The dry run used to read that figure
uncapped, so an unanswerable zone (SIZE_MAX) with the ring read as about 1.8e13
MB of room and dropped the ring; it now reads no room and keeps it. The zone
without the ring is read after it publishes no ring and puts back the planner
terms from before its plan. It reads the WEIGHT room through the stage's helper
too, and asks the stage's predicate of both figures
(`moe_pp_ring_drop_can_return_room`), so where a load's stage would ask the
arena nothing the dry run keeps the ring too. It used to ask only whether the
plan's planner reads a WEIGHT zone, so a single-device plan on a device with no
active arena answered from the RUNTIME room and dropped the ring that a load,
reading no WEIGHT room there, keeps. Where a drop can return room it rebuilds no
arena and reads no holders, so it answers as a give-back nothing points into on
an arena whose layout it keeps, whose WEIGHT zone takes the whole room
(`moe_pp_ring_dry_run_answer`), and plans once more without the ring, against
the budget it planned the first with. A ring it keeps is put back and its plan
stands, with an INFO line that says why: a multi-device plan in GLOBAL cache
mode reads no WEIGHT zone, and a load reads none either; the device has no
active arena or no budget in the plan; or the ring takes no RUNTIME room. The
first two are the load stage's reason (`ggml_sycl_ring_no_weight_room_reason`).
A device with no active arena is where the dry run can differ from a load: a
load's entry ensure builds the arena before its stage asks, and that line says
so. It cannot see a plan without the
ring that would grow another zone, a rebuild that changes the arena's layout, or
a held arena, for which a load keeps the ring, and its drop line says so. Where
a load's give-back rebuilds RUNTIME smaller, the load's last plan can therefore
place more experts on the device than the dry run's does.

The plans that change are those where all four hold: every weight of the ring
is NVFP4, its NVFP4 experts overflow a card, the ring enlarges the zones beside
WEIGHT by room the WEIGHT zone takes back once the ring is gone, and nothing
points into the arena. Two are measured, both on the B50. Inkling 2 Mini: its
RUNTIME zone was rebuilt at 512.0 MB, and the final plan equals base's.
Qwen3.6-35B NVFP4: its early pass reads a RUNTIME zone of 726.4 MB with the ring
and without it (another consumer sizes it there), so it keeps the ring without
asking the arena; its late pass, whose zone holds 1147.4 MB with the ring, drops
it, rebuilds RUNTIME at 726.4 MB, and its final plan equals base's. A ring with a
STAGED or SOA_EXPERT use (Qwen's IQ4_NL, GPT-OSS's MXFP4) is unchanged by
construction.

What is verified, and on what. On the host, `test-sycl-moe-ring-consumer`
asks (a) to (c) on synthetic plans, every type class named, and (d) through the
functions the stage and the dry run call, in the stage's order, on the zone
figures the lead's B50 runs printed: the RUNTIME figures through the shared cap,
the WEIGHT room through the planner's own figure (`kv_weight_capacity`, the pure
part of `unified_cache_kv_weight_capacity`), or as none where the backend reads
no WEIGHT zone (the test stands in for that gate, which is
`ggml_sycl_ring_plan_weight_room`'s and which `test-sycl-moe-ring-drop-source`
pins and mutates), the shared predicate, each of
`moe_pp_ring_decide`'s three outcomes (`DROP`, `KEEP_HELD`,
`KEEP_NO_ROOM_RETURNS`) and the record each leaves
(`moe_pp_ring_drop_marks::record`): the Inkling drop, a give-back kept as built,
a rebuild that falls back to two chunks, held with and without room, a budget
below the WEIGHT zone, and no WEIGHT or no RUNTIME room, where the arena is not
asked; one Qwen B50 load whose early pass keeps, leaving no mark, and whose late
pass drops; the dry run's answer, a device with no active arena among it; the
second plan after a kept rebuild (`moe_pp_ring_kept_plan_again`); and the
experts' worth. Also on the host: the ring-use mask of every type by name and
both type sets (`test-sycl-moe-mmvq-tables` case 19); the zone rules
(`test-zone-sizing` Case 51); and the source contracts
(`test-sycl-moe-ring-drop-source`, which pins who calls the decision and the
predicate, in what order, through which getter, and whose mutants include a keep
that leaves the ring published as 0, a drop decided on the RUNTIME zone, an
uncapped dry run, a dry run that answers past the predicate, a creating cache
getter in the stage, a give-back that takes the ordinary rebuild, a kept rebuild
that never plans again, and a stage that defers to an earlier pass;
`test-sycl-onednn-zone-keep-source`; `test-sycl-onednn-pp-scratch-plan-source`,
whose mutant stores the live ONEDNN plan at a short give-back keep; and
`test-sycl-load-zone-refusal-source`). On the cards, the lead measured the
step 1d tree before the second spec review's fixes and before clause (d)
(69c4ea428, against base b44cb4b5f; driver 26.44; each run once;
`llama-completion` at `-c 8192`, seed 42, temp 0, on a real prompt: Inkling
4737 tokens then 254, Qwen 4485 then 127): the drop, the give-back rebuild, the
WARN and the late pass's republish on the B50, and the ring kept on the B70 and
on both cards. The figures are the lead's runs at 69c4ea428 in
`docs/backend/data/inkling2/t21-lead-rulings.md` on the Inkling branch. The
lead then ran the tree with (d) on the WEIGHT zone (f011d5d1f2, rows below):
the Inkling B50 drop and the Qwen B50 late-pass drop, each with its final plan
equal to base's. Not yet run on a card: the keep where SCRATCH would grow, the
keep after a give-back rebuild and the second plan it can take, the held arena,
the keep where a GLOBAL multi-device plan reads no WEIGHT zone, the ONEDNN plan
a short give-back keep no longer stores (these last three are the third spec
review's fixes, after f011d5d1f2), and the dry run's lines. Throughput has no
verdict for Inkling on the B50: builders were alive in both arms, and a clean
pair follows. No builder was alive in any Qwen arm at 69c4ea428.

Measured on the cards (69c4ea428, 2026-11-24; zero kernel fault lines in every
run):

- B50 (`level_zero:1`), Inkling 2 Mini (NVFP4): the ring dropped (558.6 MB): the
  plan with it left 908 experts of its 40 resident-only weights on the host;
  RUNTIME rebuilt at 512.0 MB, 46.6 MB less. The early pass served 9715.3 MB of
  experts from the mapping with the ring and 9668.3 MB without; the late pass's
  plan, the one kept, 10215.0 MB, as base; MoE layers on the CPU from layer 15 in
  both trees; text byte-equal to base; count gate passes; peak GPU host backing
  21 GiB (base 24 GiB).
- B70 (`level_zero:0`), Inkling 2 Mini (NVFP4): kept, no drop line; text
  byte-equal to the step 1 run at 87524b0d8; count gate passes; peak GPU host
  backing 21 GiB.
- Both cards (`level_zero:0,1`, `GGML_SYCL_MOE_MULTI_GPU=0`), Inkling 2 Mini
  (NVFP4): kept; text byte-equal to the B70 alone; count gate passes; peak GPU
  host backing 22 GiB.
- B70 (`level_zero:0`), Qwen3.6-35B NVFP4: kept; text differs from base inside
  the summary and reads right.

The same runs' throughput, prompt / decode in t/s:

| run | new (69c4ea428) | base (b44cb4b5f) |
|-----|-----------------|------------------|
| Inkling 2 Mini, B70 | 160.89 / 26.13 | not in this chain |
| Inkling 2 Mini, both cards | 160.92 / 25.80 | 91.29 / 26.02 |
| Inkling 2 Mini, B50 alone (not a speed verdict: builders alive) | 15.17 / 7.38 | 17.76 / 4.74 |
| Qwen3.6-35B NVFP4, B70 | 74.37 / 14.31 | 68.07 / 14.31 |

Why the B70 prompt gains 9% on Qwen3.6-35B NVFP4 and 75% on Inkling is not yet
known.

<!-- MEASURED: the lead's device chain on f011d5d1f2 filled these rows (correctness only: another session built
     through every arm). The fixes after it (a second plan after a kept give-back rebuild, the GLOBAL multi-device
     keep, the short give-back keep's ONEDNN store) are still to run. -->
Measured on the cards with (d) on the WEIGHT zone (f011d5d1f2 against base
b44cb4b5f, 2026-11-25, each run once; correctness only, since another session
built through every arm, so no throughput figure counts; the lead's record is
`docs/backend/data/inkling2/t21-lead-rulings.md`, section "The WEIGHT-zone rule
on the cards", on the Inkling branch):

- B50 (`level_zero:1`), Inkling 2 Mini (NVFP4): dropped: RUNTIME rebuilt at
  512.0 MB, 46.6 MB less, WEIGHT zone grew from 12579.9 MB to 12626.5 MB; final
  plan 10215.0 MB, as base; text byte-equal to base.
- B50 (`level_zero:1`), Qwen3.6-35B NVFP4: early pass kept (no room; INFO only).
  Late pass dropped: 12435 experts of its 120 resident-only weights on the host;
  RUNTIME rebuilt at 726.4 MB, 421.0 MB less, WEIGHT zone grew from 12164.6 MB to
  12585.6 MB. Plans 6827.6 MB (early, ring kept), 6994.7 MB (late, with the
  ring), 6572.8 MB after the drop, as base; text byte-equal to base.
- B70 (`level_zero:0`) and both cards, Inkling 2 Mini (NVFP4): kept, no drop
  line; text byte-equal to the 69c4ea428 run and to each other.
- B70 (`level_zero:0`), Qwen3.6-35B NVFP4, perplexity at `-c 2048 --chunks 6`:
  15.7449 +/- 0.6004 against base 15.7496 +/- 0.6006.

In both chains the B50 device tests `test-moe-pp-batched-dequant`,
`test-moe-q1-nvfp4-dispatch-refusal` and `test-moe-mixed-residency-q1-nvfp4`
pass, and so do the Mistral B70 and GPT-OSS B50 gates. The f011d5d1f2 chain
also passes the Inkling count gates on the B70, the B50 alone and both cards,
with zero kernel fault lines and peak GPU host backing at most 20 GiB.

**The RUNTIME give-back.** A sufficient arena is kept as built however much
larger its zones are, so a later, smaller plan beside a live one never shrinks
them. The ring decision is the one exception, and it asks only where the ring
takes RUNTIME room: it asks the ensure with
`zone_arena_ensure_options::give_back`, and an arena whose zones all hold the
plan and whose RUNTIME zone is larger (`zone_arena_runtime_surplus`) is rebuilt
with SCRATCH and ONEDNN as built and RUNTIME at the plan's
(`zone_arena_give_back_sizes`), when nothing points into it
(`zone_arena_rebuild_allowed`). A give-back asks for that surplus and nothing
else: an arena with none to give, or one whose plan without the ring needs
another zone larger than built, is kept as built, so a give-back never takes the
ordinary rebuild and never hands the room RUNTIME gives up to another zone. An
arena with live allocations is kept as built, its surplus with it, and marked
held; the ring is then put back and kept, since a drop would return nothing to
the experts in that load. Every end keeps the DIRECT Graph-scratch cap's snapshot
as a kept arena does, and the ONEDNN zone plan too, except a give-back kept as
built because its plan needs a zone larger than built: that changes nothing and
stores no ONEDNN plan, so the stored one stays the plan the zone was built or
kept with, not the live plan, which would describe room the zone does not hold.

**Why the RUNTIME zone is not grown at load (`llama.cpp-u1bb`).** Growing it at
model load looks natural and is wrong. The arena is one chunk with fixed zones,
`[shared KV+WEIGHT][ONEDNN][RUNTIME][SCRATCH]`, each with its own TLSF sized
when the arena is reserved. `ensure_planned_arena_zones()` resizes a zone only by
rebuilding an arena that holds nothing, and at context time the weights are
live. So a load-time growth G is subtracted from the shared zone for the
model's lifetime. The runtime-context transaction admits KV against that zone's
live free space (`unified_cache_kv_vram_available()`), and only then re-plans
the ring. Shrinking the ring then frees RUNTIME bytes, which KV cannot use. For
any G > 0 there is a `-c` whose KV fits in VRAM with the 512 MB zone and is
demoted to the host with the grown one. That is the micro-batch beating KV,
which the owner ruling forbids ("KV all-VRAM wins over a larger micro-batch").
The load knows only the context the caller says it will create
(`llama_model_params::n_ctx_hint`); a context created later can be larger (a
reused model, or a caller that named none), so no load-time amount is safe.

**The rule: decide at context time, after KV.** The transaction admits KV first.
`ggml_sycl_replan_pp_moe_onednn_ring()` then places and admits the ring for the
runtime `n_ubatch` through `pp_moe_onednn_admit_ring()`
(`moe-scratch-admission.cpp`, a pure function), unless the runtime `n_ubatch` is
no larger than the one the load sized it for, when it keeps the load's ring (see
"Every context of the load" under the explicit micro-batch placement below):

- The weight slot(s) stay in the RUNTIME zone. If they do not fit, no `-ub` fits.
- Each ubatch-scaled slot kind stays in the RUNTIME zone if it still fits there,
  larger kind first (with two kinds that keeps the most bytes in RUNTIME).
  Otherwise it goes to the shared KV/weight zone.
- The RUNTIME zone is counted without what the transaction still places there
  after the ring: the MoE MMID workspace pools, when this update materializes
  them. It materializes them only for a route that can run them, the predicate
  `load_end` and the context-bind hook already use, and only the pools the plan
  holds. The route is open in an ordinary build since 2026-11-22 (the
  `sycl-q1-nvfp4-admitted-device` oracle passed on the B70 and the B50), but
  the plan holds pools only for a model with Q1_0 or NVFP4 experts, so for any
  other model this is 0.
- The plan charges the MMID pools on the same fact. `plan_moe_mmid_workspaces()`
  plans them, and `vram_bytes` carries their device bytes, only when
  `ggml_sycl_moe_mmid_route_reachable_in_build()` holds (`llama.cpp-84ck`), and
  only from the experts whose type the route admits (`moe_type_needs_direct_kernel`:
  Q1_0, NVFP4). So a model without such an expert (GPT-OSS's MXFP4, any dense
  model) is charged no pool bytes. A pool rejected by the load
  plan (budget, geometry or owner) stays rejected: the runtime re-plan neither
  re-plans its demand nor asks the growth admission for it, so it cannot demote
  KV or refuse a context.
  A closed route (a test override) is not a rejection, and neither is a model
  without a Q1_0/NVFP4 expert. Its plan is valid and empty
  (`moe_mmid_workspace_valid` stays true, and no owner check runs or none is
  required), because each is a fact about the build or the model. A rejection is an outcome of one load
  plan for a route that could run, and the runtime keeps it rejected.
  `reject_moe_mmid_workspaces()` clears its workspaces, so the materialization
  wrapper returns `NOT_APPLICABLE` before the implementation's `INVALID` check
  is reached. A host staging-zone sizing overflow keeps the workspaces but
  marks the plan invalid, and that check refuses it.
- The RUNTIME zone is sized for the device pools the plan holds. A context
  allocates each owner's pool from that zone and holds it until its teardown.
  Both planners publish, per device, the device pools of the workspaces that
  device owns (`publish_moe_mmid_device_pool_term()`, after the host-side
  sizing, the last step that can reject them; 0 for a rejected plan or a device
  that owns none), and `unified_cache_get_planned_runtime_zone_requirement()`
  adds them, so the zone the experts are packed beside already holds them. A
  plan publishes after it packs, so the term reaches the zone at the load's next
  pass: the early pass publishes it, and the late pass's entry ensure sizes the
  zones from it before the late plan packs. The figure is the pools at the
  load's planning shape: `c = min(n_ctx, n_ubatch)` with the load's planning
  n_ctx of 512, so pools of at most 512 rows. A context whose micro-batch is
  above that grows its pools past the term (the runtime re-plan's growth tail),
  and that growth is not in the zone's plan.
  `vram_bytes` still carries the pools: no reader of it adds the zones to it, so
  counting the pools in both only makes those figures conservative.
- The KV-zone part may use only `headroom - reserve`. `headroom` is the device's
  KV capacity less the plan's device KV (with the allocator's per-layer slack).
  The capacity is `ggml_sycl_kv_capacity_live()`, the one number the KV re-fit
  and the all-VRAM `-c` hints also read: the live KV headroom
  (`unified_cache_kv_vram_available()`, read now, so after anything that yielded
  VRAM to KV), plus an admitted context's already-allocated KV, plus this
  device's ring slots in the KV zone, less the bytes of a planned decode KV
  room whose slots the device does not hold yet (section 8.5 of
  [sycl-kv-commits-with-fill.md](../design/sycl-kv-commits-with-fill.md)). A
  refusal names the largest `-ub` (multiple of 32) that fits, as before.

B50 GPT-OSS figures, with 370.8 MB of RUNTIME left after the weight slot:

| `-ub` | activation | output | goes to the KV zone |
|------:|-----------:|-------:|--------------------:|
|   512 |    33.6 MB |  67.1 MB | nothing |
|  1024 |    56.1 MB | 112.1 MB | nothing |
|  2048 |   101.1 MB | 202.1 MB | nothing |
|  3072 |   146.1 MB | 292.1 MB | activation, 146.1 MB |
|  4096 |   191.1 MB | 382.1 MB | output, 382.1 MB |

**KV wins, in both directions.** The ring never moves KV. It is admitted after KV
and refused rather than kept when it no longer fits. A later KV re-fit (a second
context, or a changed KV shape) counts this device's ring slots in the KV zone as
free, so the ring cannot be why KV is demoted. The re-fit then forces the ring to
be released and re-admitted after KV, even at an unchanged `n_ubatch`. The
all-VRAM `-c` hints count those slots as free too.

**Planned, charged, and inside the arena.** The planned placement is stored per
device next to the planned slot sizes. `reserve_pp_moe_onednn_scratch()` reads
it on every call, including the executor's per-dispatch re-reserve. It allocates
a flagged slot from the KV zone with `forbid_vram_zone_spill`, so a slot that
does not fit fails instead of spilling past the arena. The RUNTIME zone
requirement counts only the slots that live in RUNTIME. The transaction charges
the KV-zone bytes to the plan's `vram_bytes`, which the weight stager reserves
against. So the KV-zone part is admitted against the budget too: it must fit
what `vram_budget` leaves on the device once KV and the MMID pools are charged.
That room is read after the MMID budget check and before the charge, so the
published `vram_bytes` stays within `vram_budget`. A refused
re-plan restores the old placement with the old ring. A rollback of an accepted
one restores a ring that fit before, so it is not re-admitted against the
headroom. A rollback to an unchanged `n_ubatch` keeps a re-admitted placement:
it fits, but the published plan's charge is for the one before it until the next
transaction.

**What the ring holds is read from the ring.** The planned placement says where
the next reserve puts each slot. What the ring holds in the KV zone now comes
from its slots: each records the zone it was allocated from
(`unified_cache_get_pp_moe_onednn_kv_zone_bytes_held()`). The KV capacity, the
re-fit's forced re-admission and the `vram_bytes` charge all read that. The two
facts differ across a model load. The arena and the physical ring outlive a
model, and a load resets the planned placement to RUNTIME. So a load releases a
ring that still holds KV-zone bytes, because the reserve's "already sufficient"
path would otherwise keep it. The release is an effect of the load stage
(`ggml_sycl_release_stale_kv_zone_ring()`). A load runs the stage twice, an
early pass and then a late one, and within each the release runs only after
every refusal of that pass is decided: a pass refused before its effects does
not release the ring this way. The early pass's effects run before the late pass
decides, so a load refused in its late pass may already have released the ring
in its early pass. The entry ensure's last resort, below, is the one release a
pass makes before its last refusal. A slot claimed by an in-flight dispatch
refuses that release, and it is never forced. The ring is then kept, KV still
counts what it holds, and the next re-fit re-admits it.

**The load stage's two passes.** `ggml_backend_sycl_stage_load_inventory_plan()`
plans every device first. It configures a device's host zones, sets up its layer
streaming and releases its stale ring only after the last refusal of the pass,
early or late, is decided, so an early pass's effect (the stale ring's release)
comes before any refusal of the late pass. The decide pass publishes planning
state, which the abort of a refused load puts back, together with the two-card
MoE flag its planner sets (`g_moe_multi_gpu_active`). The decide pass is not
free of device effects. The planner's zone decision sizes the VRAM arena's
zones, and it may rebuild an arena nothing holds for larger zones, at the entry
ensure or at the micro-batch's grow leg. When no model is live, the refused
load's abort ends with the release of the last model (below), which tears that
arena down again unless something still holds it, and the next load's start
reserves the early arena; the end of the refused load reserves nothing. An arena
the refused load's own buffers still hold at its abort stays, and its release is
deferred to the next load's start, which runs it again before its reserve.
While a model is live, on this device or the other (liveness is
process-wide), a refused load keeps the rebuilt arena, or leaves the device
with no arena when the reserve after the teardown failed. A plan that needs the
secondary MoE devices also creates their shared queues and caches, which stay.
The effect pass then runs, device by device and each from
the snapshot that device staged: the stale ring's release, the layer streaming
the late pass decided on, and the late pass's host zones
(`ggml_sycl_configure_host_zones_for_plan()`). A load refused in its decide pass
therefore configures no device's host zones, which a later load configures from
its own plan. An effect can still end a load after an earlier device's effects
ran. The two candidate checks around each device's effects throw when the load's
owner or candidate changed, and an effect's own host allocation can throw (a
zone or pool that cannot be allocated falls back instead). The earlier device
then keeps its configured host zones, its released stale ring and, in a late
pass, the layer streaming its effects set up. The abort releases no layer
streaming, and a load whose abort cleans up keeps no model token, so no model
teardown releases it either: the working set stays until the next model's first
weight upload on that device displaces it (`register_host_ptr()`), or until the
process exits. A load whose abort fails keeps its token, and the teardown of
that token releases the working set by owner.

The one ring release in the decide pass is the entry ensure's last resort
(`ggml_sycl_ensure_load_arena_zones()`): when the plan's zones need a rebuild
and the ring's slot buffers are the arena's only holders
(`zone_arena_only_ring_holds()`), the ring is released and the zones are asked
for again. The premise is counted, not owned. The ring is the only holder when
nothing else points into the arena: no other allocation live in its zones, no
lease on its chunks, no other cache scratch buffer inside it. That says nothing
about who still uses the ring. A prefill's claim on one of its slots refuses the
release, and the load is refused as for any holder. A claim outlives its
prefill: it is let go when a later prefill takes that slot, when a context on
the device is freed (its backend drains the device's slots), or when it is
released unused. A context therefore loses the ring only while no claim on its
slots is held: before its first claim, when every claim was released unused, or
after a context on the device was freed. It reserves the ring again at its next
dispatch; that is the accepted cost of the last resort.

The release rests on the premise's precondition: no zone holds a live byte
beside the ring, so no context with weights or KV on that device can be
dispatching. The slot buffers' handles are let go inside the release, before
the second ensure counts the holders. A copy of a slot buffer's handle that
outlived its claim's count would keep that buffer allocated: the second ensure
counts it as a live allocation beside the ring, the rebuild is held, the load
is refused, and the arena is never rebuilt under the buffer, so a late copy is
never a use after free.

**Contiguity.** Each KV-zone slot is one allocation. So the whole KV-zone part
must also fit the zone's largest free block, read after the old ring is
released. That is a necessary check, not a guarantee. The TLSF allocator's
`largest_free_block()` is the exact size of the largest free block, and with two
or more KV-zone slots (ring depth above 1, or both kinds in the zone) the slots
still fit it together whenever their sum does: each is a multiple of the 256-byte
grain, a slot placed in that block is carved from its front (`split_block`) and
leaves the rest whole, and a slot placed elsewhere leaves the block untouched.
What the check cannot see is a change between the read and the reserve: another
KV-zone tenant can allocate in between, and the read is not taken under the
zone's allocator lock (llama.cpp-zvnh). Then the reserve
fails, and the refusal says the allocator could not place the slots rather than
naming the size it just refused. An automatic `-ub` then keeps its last
accepted size; an explicit one fails context creation.

**The compute-buffer reserve is a known gap, not a solved term.** Neither the
compute buffers nor the flash-attention K/V conversion buffers are in the
placement plan (`llama.cpp-zhcn`). When the ring fills RUNTIME, GPT-OSS's compute buffer (about 404 MiB at `-ub 512`)
misses it. A compute buffer that misses the RUNTIME zone is placed in the KV zone first
(`alloc_constraints::spill_to_kv_zone_before_raw`, set by the buffer allocator for scheduler compute buffers only;
`llama.cpp-kpjw`), and goes to raw device memory only when the KV zone cannot hold it whole. Before that change its RUNTIME
request, which does not forbid a spill, fell through to raw device memory outside the arena whenever the
physical-VRAM overcommit guard allowed that, and reached the KV zone ("Arena RUNTIME zone full, runtime buffer ...
allocated from KV zone") only when the guard refused (`llama.cpp-23mk`). `ggml-alloc` sizes
compute buffers from the graph at `graph_reserve`, which runs after the
transaction, and they are not in the plan's `vram_bytes`. So the transaction
cannot know their size. It holds back `k_pp_moe_ring_compute_reserve_bytes_per_row`
= 1 MiB per micro-batch row: the GPT-OSS figure (0.79 MiB per row) rounded up,
and scaled linearly with `n_ubatch` like the buffer. It keeps KV-zone room for
the case where the guard sends the buffer there. The reserve applies only when
part of the ring goes to the KV zone. The admission line names it at WARN:

```
[SYCL-PLAN] PP MoE oneDNN scratch ring for n_ubatch=3072 puts its activation slots (146.1 MB) in the shared
KV zone: <free> MB free there after KV, 3072.0 MB compute-buffer reserve (an estimate of 1.0 MB per
micro-batch row; compute buffers are not in the plan)
```

The honest fix is for the compute buffer to enter the plan. Until then the
reserve is a margin, not a measurement, and a model whose compute buffer grows
faster than 1 MiB per row can still find the KV zone short at `graph_reserve`.

Host tests: `ggml/src/ggml-sycl/tests/test-pp-moe-ring-admission.cpp` pins the
arithmetic. `tests/test-sycl-pp-moe-ring-kv-zone-source.py` pins the wiring, with
a mutation witness per check.

### Explicit micro-batch placement

An explicit `-ub` whose ring needs more RUNTIME zone than the load's planning
shape reserved is placed at load, the way KV that does not fit is re-placed
rather than refused. The caller names the micro-batch in
`llama_model_params::n_ubatch_hint`. Both `common` and `llama-bench` name none
for an automatic micro-batch, so the auto-ubatch trial is unchanged.
`llama-bench` names the micro-batch from `-b` and `-ub` alone, not clamped by
each test's context, and names none on a build without the SYCL backend. So
the prompt and generation tests of one `-b`/`-ub` pair share one model, and it
reloads the model only when the named micro-batch changes. It frees the model
before it loads the next one, and with no other model live that free is the
release of the last model: the arena is torn down, and the reload reserves the
early arena at its start and plans its zones as a fresh process would. So each
instance of a `-ub 2048,512` or `-ub 2048,auto` sweep plans its own zones. An
arena that something still holds is kept, and a kept arena keeps a zone that is
larger than a new plan needs: it rebuilds only a zone that is too small, never
to shrink one. A load that plans against such a zone (one a model still live in
the process grew, or one a refused load's buffers still held when it ended)
keeps fewer experts on the device than a fresh process would, and prints one
WARN line after its plan, when the live zone is larger than the zone the arena
reserves for its own plan (`zone_runtime_kept_above_plan()`):

```
[SYCL-PLAN] RUNTIME zone on device 0 holds <Z> MB where this plan requires <R> MB: an earlier load in this
process grew it, and the routed experts are planned against the grown zone
```

The first load of a process never prints it, and neither does a load after the
release of the last model, because its zone is the one its own plan sized.
Re-planning a zone that a live model's arena keeps is future work.

That reserved zone is one figure, from one function. The function
`zone_runtime_reserved_bytes()` takes the larger of the floor and the
requirement and rounds it up to the arena's 256-byte grain, with the addition
checked. The arena's reserve, the zone `ensure_planned_arena_zones()` plans,
the room the planner holds for an explicit micro-batch, the check above and its
WARN all ask it. So the zone a plan counts on and the zone the arena holds
cannot round apart.

The planner computes the RUNTIME room the ring and the dense scratch need at
that micro-batch (`pp_moe_onednn_explicit_ubatch_plan_room()`). It holds that
room as a named term on the routed-expert budget, at the start of the MoE block.
By then the dense weights, their KV and the KV context room are placed, so the
room never moves a dense layer or KV. That answers the objection above to
growing the zone at load: the requested context's KV room is now held first, so
KV still wins. The window ring's room is held after it, as the last term before
the expert pack. So the routed-expert budget the decision reads still counts
bytes that room may later hold. The decision cannot see them: the window ring's
room is sized over the pack it predicts, so it is held last, once every group's
charge is final, and this room is decided before that. The experts are packed
into the budget less the holds. The hold is the whole room both before and after
the zone grows, so the plan the load grows the zone for is the plan it keeps.
When the experts can give the room, the load grows the RUNTIME zone and plans
again. The experts that no longer fit go to the host tier, where the CPU runs
them. The first context after the load prints one WARN line, whatever
micro-batch that context runs, because the line names the micro-batch the load
placed (`placement_explicit_ubatch_announces()`). So a `-p` below `-ub` still
announces it. The plan that context publishes carries a mark, and every later
context's plan copies it, so a `-d` or `-fa` list that opens more contexts on
the same model does not print it again:

```
[SYCL-PLAN] PP MoE oneDNN scratch ring for n_ubatch=2048 needs <N> MB: it re-placed <X> MB of routed experts
to the host tier, from <K> layers: <D> triplets on the device, against <W> without its room, on device 0
```

The figures are net, as for the KV context room. The planner packs the experts
a second time with the hold added back, and the room moved the device bytes
that pack places beyond the real one. The layers are the ones where the real
pack keeps fewer triplets. Counting the triplets that fit the larger budget and
not the real one would over-state the cost: that budget can take a larger
triplet and then skip smaller ones the real pack placed. With triplets of
unequal size the device can keep as many triplets and still hold fewer bytes,
so the bytes, not the count, decide whether the line prints.

Every context of the load whose micro-batch is at or below the one the load
sized the ring for re-plans the ring for that micro-batch
(`pp_moe_onednn_context_ring_n_ubatch()`), so, while the live ring is the
load's and no KV re-fit re-admits it (llama.cpp-yj52), it keeps the load's
ring: the placed micro-batch, or the load's planning micro-batch when it placed
none. The load decided the ring's size, and a ring released for a smaller
context would have to be re-admitted by the next one, into a zone with no slack
beyond its terms. The zone keeps the bytes a smaller ring would free, and no
other tenant is planned into them, so keeping the ring costs no room. The
trade-off: a KV re-fit that re-admits a ring with slots in the KV zone
(`ring_readmit`) now re-admits it at the load's micro-batch rather than the
smaller context's own, so it asks for the larger ring's slots and can be
refused where the context's own ring would fit (llama.cpp-yj52). The load
records the micro-batch (`unified_cache_set_planned_pp_moe_onednn_load_n_ubatch()`)
beside the ring's planned one at its two ring publishes, the inventory intake
and `ggml_sycl_publish_load_ubatch_scratch()`; a context's re-plan moves only
the planned one. The record is a term of the ring's group in
`load_published_terms`, so a failed load puts it back and the last release
clears it. Task 29i, llama.cpp-0c4a (Inkling-2-Mini, B50,
`llama-bench -p 512 -n 128`): the rule held only for a placed micro-batch, so
the default plan's tg128 context released the load's 512 ring and asked
admission for a 128 ring against 1231.0 MB free less 792.7 MB of pending
terms. 184.5 MB of the zone were used by bytes no term names
(llama.cpp-tyol), so 438.3 MB were left where the load's sizing leaves
622.8 MB, and the 538.3 MB ring was refused (the load's own 619.3 MB ring would
have been refused too). `test-pp-moe-ring-admission` replays the refusal's
terms.

The context is refused only when moving every device-resident routed expert
would not free the room. The refusal names the largest `-ub` whose ring fits,
from `pp_moe_onednn_admit_ring()`'s slot arithmetic:

```
[SYCL-PLAN] runtime context update rejected: PP MoE oneDNN scratch ring for n_ubatch=<N> needs <R> MB, more
than the RUNTIME zone can hold with every device-resident expert re-placed to the host tier (<F> MB); the
largest -ub that fits is <L> (device=0)
```

The arena can fail to grow for three reasons, and each prints its own line first:

- **Something still points into the arena.** Zones are rebuilt only in an arena
  nothing points into: no zone byte allocated, no lease on a chunk, and no cache
  scratch buffer whose pointer the arena owns. A scratch buffer allocated outside
  the arena keeps its memory through a rebuild and does not count
  (`zone_arena_rebuild_allowed()` decides). Another live model's allocations are
  one cause; scratch an earlier model left in the arena, and handles that still
  lease a chunk, are others. When the ONEDNN zone's Graph floor is all the zones
  lack, the zones are kept as they are with a WARN ("A kept ONEDNN zone" above),
  and with no ERROR unless a PP MoE ring alone held the arena: the load's first
  ask, made before the ring's release, has then already printed the ERROR lines
  below and recorded the reject before the later ask keeps the zones. Otherwise
  `ensure_planned_arena_zones()` refuses the rebuild
  with an ERROR, names the holders on a second ERROR, prints the chunk leases by
  the site that took them on a WARN, and lists the live allocations of each zone
  with live bytes:

  ```
  [VRAM-ARENA] planned zones exceed active arena but live allocations prevent rebuild: need scratch=<S> MB
  oneDNN=<O> MB runtime=<R> MB; have scratch=<S0> MB oneDNN=<O0> MB runtime=<R0> MB; live_zone=<L> MB chunk_leases=<C>
  [VRAM-ARENA] live in the arena on device <D> (MB): <zone>=<MB> ...; deferred_in_arena=<n> (<MB> MB requested)
  device_release_retries=<n> device_live_controls=<n> retired_pending=<n> evictions_in_flight=<n>
  cache_scratch_in_arena=<n> (pp_moe_ring_slots=<n>) cache_scratch_outside=<n> live_beside_ring=<n>
  [VRAM-ARENA] chunk leases on device <D> by site: <site>=<n> <site>(copy)=<n> ... (sum <n> of <C>)
  [UNIFIED-ALLOC] live-zone-dump at arena-rebuild device=<D> zone=<z> used=<MB> MB ...
  ```

  `pp_moe_ring_slots` counts the PP MoE ring's slot buffers among the cache's
  scratch in the arena, and `live_beside_ring` the zone allocations that are not
  those slots, read from each allocator group's own record. When the ring's
  slots are the only holders (no other scratch, nothing beside the ring, no
  chunk lease), a model load's entry ensure releases the ring after these lines
  and asks for the zones again, with a WARN that says so; the ring is kept while
  a prefill's claim on one of its slots is still held, with a WARN that says so,
  and the load is refused as for any holder, unless the Graph floor was all the
  zones lacked: the entry then asks once more and the zones are kept short. The
  first ask, made before the release, keeps nothing ("A kept ONEDNN zone" above
  says why).

  The sites are `weight_snapshot`, `weight_resolve`, `chunk_view` (a handle made
  from a raw pointer for one use), `tensor_extra`, `expert_dispatch` and
  `untagged` (a direct caller of the lease API). `(copy)` counts the leases that
  copies of those handles took; a copy keeps the site of the handle it copies.
  The counts by site sum to the chunks' leases, up to a lease taken or dropped
  between the two reads. The tiered KV buffer's own K and V extras hold
  `tensor_extra` leases until the buffer is freed ("The tiered KV buffer owns
  the extras its init_tensor makes" above).

- **The tail chunk's cap.** The rebuilt arena's tail chunk holds the ONEDNN,
  RUNTIME and SCRATCH zones plus a minimum KV carve-out, and the device's
  per-allocation cap may be smaller than that sum. `arena_reserve()` then refuses
  with `[VRAM-ARENA] Per-chunk cap <P> MB too small to hold tail zones (<T> MB) +
  min KV (<K> MB); refusing reservation`.

- **The teardown refuses.** A rebuild tears the arena down first
  (`arena_destroy()`), and a teardown can refuse. What a refusal leaves depends
  on one fact: whether the teardown had freed a chunk when it refused.

  - *No chunk freed: the arena is as it was.* The causes are: the host cannot
    reserve the teardown's own bookkeeping (`HOST_STATE`), allocations are live
    in the arena (`LIVE_ALLOCATIONS`), a lease on an allocation does not end
    within the drain wait (`DRAIN_TIMEOUT`), a lease on the first chunk the
    teardown tries outlives its wait, which is the drain wait's timeout (5 s)
    (`LEASES_OUTSTANDING`), or the device refuses to free that chunk
    (`FIRST_FREE_FAILED`). The first two refuse before anything is closed. The
    other three refuse after the close, and put back what it changed while every
    allocator group lock is held. Each zone's generation is restored, and the
    authority the close retired is reopened at that generation and published
    again: the same object, so a handle minted before the attempt resolves to the
    same pointer and keeps its leases. Each group gets its state and epoch back. A
    settle the close interrupted is finished as the settle would finish it when
    its drains are empty and its group holds no allocation (allocators reset,
    replacements published, OPEN). Otherwise it is left RESETTING to its own wait;
    a group that holds an allocation there also logs an ERROR line, and its
    allocators are not reset under it. New allocations are admitted again, and a
    later load may retry.
  - *A chunk freed: the arena is partly freed and stays closed.* A freed chunk
    cannot be taken back, so once one is freed the teardown frees every chunk it
    can. It keeps a chunk the device refuses to free (`FREE_FAILED`) or one a
    lease still holds after its wait (`LEASES_OUTSTANDING_AFTER_FREE`). The groups
    stay CLOSING and the authorities stay retired. The recorded cause stays the
    first one that left the arena partly freed until a teardown frees the rest. A
    later teardown that refuses before it frees a further chunk puts back what its
    own close changed, and its lines say the arena is still partly freed and
    closed, as the earlier teardown left it.

  Every exit after the close releases the allocator group locks and wakes every
  thread waiting on a group's state, so a `zone_settle()` caller parked behind a
  settle the close interrupted returns, unless the teardown gives its group back
  RESETTING: then it waits for that settle, as it did before the teardown. Nothing in
  the teardown aborts, and nothing is reaped, evicted or reset to make a teardown
  succeed. The teardown never frees a chunk whose lease count it read as nonzero
  when its wait for that chunk ended. That read is the only check: a lease is
  taken without a lock, so a lease taken on a chunk after the teardown read its
  count as zero is not seen, and that chunk is freed. The teardown's own ERROR
  lines say what it did (`<T>` is the wait in ms):

  ```
  [VRAM-ARENA] chunk <i> of the arena on device <D> (<ptr>, <M> MB) still has <n> lease(s) after <T> ms, so it is
  not freed (no chunk was freed, the arena is as it was | this teardown freed no chunk, and an earlier one left the
  arena partly freed | chunks before it were freed, the arena is partly freed); leases on the arena by site:
  <site>=<n> ...
  [VRAM-ARENA] the teardown of the arena on device <D> freed no chunk (<cause>[ at chunk <i>]); the arena is as it
  was | the arena is still partly freed and closed to new allocations, as an earlier teardown left it
  [VRAM-ARENA] the teardown of the arena on device <D> freed <F> of its <N> chunk(s) (<M> MB) and then could not
  free chunk <i> (<cause>); the arena is partly freed and stays closed to new allocations
  ```

  The ensure then refuses with its own reason (`TEARDOWN_REFUSED`, the cause in
  `zone_arena_refusal::teardown`), no arena is reserved after it, and one ERROR
  line names the cause and what the teardown left:

  ```
  [VRAM-ARENA] the arena on device <D> could not be torn down (<cause>); it is as it was: need scratch=<S> MB
  oneDNN=<O> MB runtime=<R> MB
  [VRAM-ARENA] the arena on device <D> could not be torn down (<cause>); it is partly freed and stays closed to new
  allocations, and no arena is reserved over it: need scratch=<S> MB oneDNN=<O> MB runtime=<R> MB
  ```

  After a refusal that freed no chunk, the ensure binds the compute zone again,
  and the load's refusal names the remedy for its cause (free the models and
  contexts that hold the allocations, wait for the work on the device, free what
  holds a pointer into the chunk, or free host memory) and says to load again.
  After a partly freed arena, every later ensure on that device refuses for it
  before it tries a teardown, whatever the zones hold. The load's refusal says to
  load the model in a new process.

In each case the load keeps the planning shape: it re-publishes the ring and the
dense scratch at the load's own micro-batch, sizes the zones for them, and plans
without the room. So no expert leaves the device for a zone that did not grow.
After a teardown that left the arena partly freed and closed, that sizing refuses
the load too.

A plan that is tried and discarded publishes nothing. While a plan is computed
the planner publishes terms of its own: the MoE host scatter scratch for the
experts it moved to host, the fused Qwen4 recurrent-layer scratch (opt-in), the
MoE CONTROL requirement, the MoE MMID workspace's device pools, the MoE batched
MMVQ scratch bound, and the oneDNN Graph and
non-FA attention scratch shapes. The plan with the room is discarded here, so
before the zones are sized the load puts those terms back as they stood before
it planned with the room (`ggml_sycl::planner_published_terms` in
`unified-cache.hpp`, which the plan dry run restores through as well, and which
the `sycl-runtime-alloc` ctest (binary `test-sycl-runtime-alloc`, source
`ggml/src/ggml-sycl/tests/test-unified-runtime-alloc.cpp`) checks against the
cache's own state). The zones are then asked for what the entry check found
they hold, and the plan without the room publishes its own terms.
Without that restore, a plan that had moved experts to host left its host
scatter term published, and the fallback asked a RUNTIME zone that could not
grow for 90 KB more than it held and aborted.
One WARN line, at every verbosity, says the named micro-batch was not placed:

```
[SYCL-PLAN] PP MoE oneDNN scratch ring for n_ubatch=<N> needs <X> MB more RUNTIME zone, which the arena could
not reserve on device 0; the ring is re-planned when the context opens
```

The context then re-plans the ring as described above.
Only the single-device plan places. A multi-device plan makes no decision, so
its context keeps the context-time path.

A load whose zones cannot be had is refused, not aborted. Both zone checks of
the plan, the entry check and the fallback's after it put the discarded plan's
terms back, end the same way when the arena cannot grow to what the load needs:
after the lines above, one ERROR names the device, each zone's need and have,
the shortfall of each short zone, why the zones cannot grow and what to free.

```
[SYCL-PLAN] model load refused on device <D>: VRAM arena zones SCRATCH need <S> MB have <S0> MB, ONEDNN need
<O> MB have <O0> MB, RUNTIME need <R> MB have <R0> MB (<X> MB short); <B> MB of live allocations in its zones
hold the arena (the [VRAM-ARENA] lines above name them), so its zones cannot grow. Free the model or context they
belong to, then load this one again
```

A zone short by less than 0.1 MB prints its need, have and shortfall in KB, or
in bytes under 1 KB (`RUNTIME need 1835016.0 KB have 1835008.0 KB (8.0 KB
short)`), so a shortfall never reads `0.0 MB short`.

The clause after the zones names each kind of holder the rebuild gate refused
on, with its count, and the remedy follows from them. Live allocations in the
zones belong to a model or context, and freeing it lets the zones grow: the
line above. `<N> leases on its chunks` with nothing live in the zones outlived
what they point at, and `<M> of the cache's own scratch buffers` (the oneDNN
scratch pair and a persistent scratch) stay in the arena until
the cache is torn down at process exit. No free releases either, so the line
then says to load the model in a new process before any other on the device.
The cache's scratch decides the remedy whatever else holds the arena. The PP
MoE ring is the cache's too, but a load releases it when its slot buffers are
the arena's only holders and no prefill's claim on one of its slots is held. A
held claim keeps it, and the line then reads `Only the cache's PP MoE ring holds
it, and a prefill's claim on one of its slots keeps it: the claim outlives its
prefill until a context on device <D> is freed. Free the context that ran the
prefill, then load this one again`. Live bytes are a model's or a context's only
when the cache has no release of its own still to run: a free queued in the
arena, a release waiting for a retry, a retired entry not yet finalized and an
eviction in flight all keep zone bytes with no owner left. The refusal carries
those four counts, read where the ERROR line above prints them, and with any of
them the remedy reads `Some of those bytes may be releases the cache has not
finished (<counts>), which it finishes on its own. Load this one again; if it is
refused with the same bytes, free the model or context they belong to`.

When the arena could be rebuilt but the reserve failed (the tail chunk's cap),
the reason reads `the device could not reserve an arena with these zones. Free
VRAM on device <D>, then load this one again`. The rebuild destroyed the arena
before the reserve, so each zone's have is what the device has after the
failure (0.0 MB), and the reason names the arena it had: `, and the arena it had
(SCRATCH <S0> MB, ONEDNN <O0> MB, RUNTIME <R0> MB) was released for the rebuild`
before the remedy. A first reserve on the device released nothing and says
nothing about it. The line offers no smaller `-c`
or `-ub`: the load plans its zones at its fixed planning shape, ubatch 512 with
an `n_ctx` of one ubatch for the planner's terms, and the RUNTIME zone's
compute term is the one the load measured at `n_ctx_train` and ubatch 512
(below), so neither flag is the term that grew. The SCRATCH zone's MoE batched
MMVQ bound does follow the context's micro-batch, but it is held to what the
reserve accepts and a zone short of it alone is kept, so it never refuses a
load. Any term can be the one:
whatever holds the arena keeps the zones at the size an earlier load gave them,
and the device-wide terms the load publishes from its inventory before the
entry check (the PP MoE ring, the PP pipeline scratch) are this load's alone.
The planner's own terms (the MoE CONTROL requirement, the host scatter scratch,
the Qwen4 recurrent-layer scratch, the MoE MMID workspace's device pools) are
published by the plan after that
check, so the entry check reads them as they stand: the last plan's on the
device, or what an uncommitted load put back.

The stage returns `GGML_SYCL_LIFECYCLE_PLAN_REJECTED` from either pass, the
loader throws, and `llama_model_load` returns NULL, so the tool prints its own
load failure while the model that holds the arena keeps running. The refused
load puts back the device-wide planned terms it published
(`ggml_sycl::load_published_terms` in `unified-cache.hpp`: the PP pipeline
scratch, the ring with its KV-zone slots, row bytes, expert counts and
micro-batch, the oneDNN pair and its stored sum, and the planner's own terms),
and nothing another publisher wrote since. The terms carry no owner: a runtime
context of a live model publishes some of them while the load runs (its ring
when the micro-batch moves, its non-FA attention shape), and the oneDNN pair's
reserve raises the stored sum outside the inventory lock. The stage starts a
record per device once per load transaction, before its first device plans,
and each planner pass of the load notes into it what the pass changed, under
`g_tensor_inventory_mutex` (`ggml_sycl::load_published_record`). The abort of
the load's owner effects, which every failed stage and every uncommitted end
runs, takes that lock and puts a group of terms back only while it still holds
what the load published: a group another publisher wrote after the load keeps
that publisher's terms, and one the load wrote over goes back to them. The sum
goes back by compare-exchange, so a raise after the load's publish is kept. A
publisher that writes exactly what the load published cannot be told from the
load, and its group goes back with the load's. The abort drops the owner-keyed
terms as before. The compute term's micro-batch is not restored: every load
records 512. `test-zone-sizing` Case 38 pins the line,
`tests/test-sycl-load-zone-refusal-source.py` pins the wiring, that every term
the publish paths set is restored and that the restore keeps a later publish,
`load_record_keeps_a_later_publish` in the `sycl-runtime-alloc` ctest (binary
`test-sycl-runtime-alloc`) drives the record, and arm (e) of
`test-sycl-plan-dry-run` stages a refused load beside a live RUNTIME-zone
allocation.

**The release of the last model.** The per-device cache lives for the process,
but nothing in it stays sized for a model once no model is live. The model
release hook, when it drops the last model, and a failed load's abort, when no
model is live, run one step last (`ggml_sycl_release_last_model_effects()`),
after each has dropped and put back what its model published. The hook retires
the model's MoE mmid workspaces just before the step
(`unified_cache_retire_moe_mmid_workspaces()`): once no lease holds a workspace
pool, the registry's reference is what keeps its blob in the RUNTIME zone, so a
retire after the step left that blob to be read as a holder of an arena no model
uses. The hook runs only past the teardown's fail-closed gates, so a teardown
they refuse keeps its model's workspaces. A teardown the registry then fails to
finalize (`finalize_teardown()` not OK after the effects ran) has already
released the model's slot, weights and workspaces; the quarantine reaper retries
it, and the retry's retire finds nothing left. The step asks the
cache of each device the scheduler sees
(`ggml_backend_sycl_get_device_count()`). Each cache it asks gives back what it
sized for a model (`unified_cache::release_for_no_live_model()`): it waits once
for the device's queued work, then releases the PP MoE oneDNN ring and the
oneDNN scratchpad pair, reclaims the graph scratch, drops the MoE inference
buffers (below), drains the deferred frees, and tears the arena down when
nothing holds it. An arena nothing
holds is released, its device memory goes back to the card, and the next load's
start reserves the early arena from start values
(`ggml_sycl_load_start_reserve_released_arenas()`), which walks the same
devices. On a two-card host that shows the scheduler one device, device 1's
cache is built at a load's begin and neither walk reaches it, so its early arena
stays reserved after the last model's release. This is a known gap. A cache with
no arena at the release returns `EMPTIED` without marking an arena released
(`arena_released_`), so the next load's start reserves nothing there and that
load's entry ensure builds the arena. A start reserve that fails refuses that
load by name (`[SYCL] model load refused at its start: <reason>`), and the end
of a refused load reserves nothing. A device whose cache emptied then holds the
published terms a device no load has planned on reads
(`load_published_terms{}.restore()`, under `g_tensor_inventory_mutex`), so the
next load plans and builds as the first load of a process does, and the two-card
MoE flag goes back to its start once every cache it walks emptied. Nothing is
reaped or forced. A claimed ring slot, a reserved oneDNN pair or a held arena
keeps what it holds, its cache keeps the terms that describe it, and the step
names the holder at ERROR
(`[VRAM-ARENA] last release on device <D> (<site>): ...`). At a failed load's
abort, an arena the failed load's own buffers hold is a WARN: the arena stays,
and the cache marks its release deferred
(`unified_cache::last_release_deferred()`). The next load's start runs the same
step again, inside its transaction and before its reserve, asking only the
marked caches (`ggml_sycl_last_release_scope::DEFERRED_CACHES`). A cache that
empties clears its mark and gets its published terms back, and the start reserve
then reserves its early arena, so that load plans as the first load of a process
does. The start runs the step with a cause of its own
(`unified_cache_release_cause::LOAD_START`), which never sets the mark. A cache
whose arena something still holds keeps its mark and answers a WARN of its own
(site `load-start`): that load runs on the arena as it is, and a holder still
there once the failed model is freed is a leak. A start between the abort and
that free still finds the failed model's buffers, so the line is a WARN, and the
holders are named after it at WARN as well (`arena_report_holders()` logs its
holders line at the level its caller passes, ERROR at a refused rebuild and at a
model release). The next load's start asks again. `test-unified-runtime-alloc`
scores the start's lines on a hand-built cache, and `test-sycl-plan-dry-run` arm
(k) scores a load's begin through the backend, held and freed. Only a release
that empties the cache clears the mark, and a cache made fresh carries none, so
a process's first load tears nothing down. A cache the step does not ask keeps
its terms, and counts as emptied for the two-card MoE flag only when it holds no
arena; a start that asks no cache leaves the flag as it is. A teardown that
refuses is an ERROR with its cause. Liveness is process-wide, so a model live on
either card keeps every device's arena, and the entry ensure's last resort
(above) stays reachable for that case. The MoE inference buffers
(`moe_preallocate_inference_buffers()`: the expert pointer tables, the IDs
staging, the compact pointer list and its missing flag) are the RUNTIME zone's
planned MoE CONTROL term: sized from the plan's control layout, asked as a
device request in the RUNTIME zone that a miss refuses by name, and dropped here
(the block of the cache's own device), after the oneDNN pair and before the
drain. The non-owning views readers hold into three of them belong to the
model's extras and its contexts, gone once no model is live; the next MoE
model's first graph allocates its own. A second model loaded while the first is
live still shares the first one's block. `tests/test-sycl-last-release-source.py`
pins the wiring, `last_release_empties_the_arena` in the
`sycl-runtime-alloc-last-release-empties-the-arena` ctest (binary
`test-sycl-runtime-alloc`) drives the step, its refusals and a deferred release
on a hand-built cache, and arm (j) of `test-sycl-plan-dry-run` ends a refused
load with no model live (the stage's early failure hook refuses it after device
0 rebuilt its arena for the load) and checks that the next load's start reserves
the first arena's zones and that its early pass decides the zones the process's
first load of the same inventory decided, read by `main` before any arm.

The room does not grow for the compute buffers. The RUNTIME zone's fixed part
holds the compute term the load measured at the context and micro-batch the
caller told it (`n_ctx_train` and ubatch 512 where it told none), and the placed
micro-batch's ring and dense scratch sit beside it. So once the plan has placed
the micro-batch, the hold-spill fit credits rungs at or below that rung
(`placement_explicit_ubatch_compute_room()` and
`zone_hold_fit_rung_has_compute_room()`): a rung's own measured buffer when it
is no larger than the term, whole or nothing, and a rung without a record of its
own only when it is also at or below the micro-batch the term was measured at.
The term covers the buffers of that rung, and compute buffers grow with the
micro-batch, so a smaller rung needs no more; a rung between the measured rung
and a larger placed micro-batch can need more, and an unknown measured rung
credits no rung without a record. The rung whose own buffer the hold kept
outside the arena gets no credit; a rung above the room's rung gets none either.
Without the credit the fit charges the buffer as if the hold kept it out of the
zone. On the B70 with Qwen3.8 at `-ub 2048` that refused the context: 1993.8 MiB
of worst-case spill against 1946.2 MiB free outside the arena, although the zone
held the 1960 MiB buffer beside a term of about 2055 MiB. The 256 MiB driver
headroom is not added to the hold. It is free memory outside the arena, which
demoting experts does not change, and the fit still requires it there.

The credit can over-credit a rung whose compute buffers span several chunks,
because the fit compares the rung's largest single buffer with a term that is a
sum of per-chunk peaks, which the other chunks draw on too. A buffer larger than
the term at the placed micro-batch gets no credit, so the hold-spill refusal and
its largest `-ub` advice still answer that case.

Host tests: `test-pp-moe-ring-admission.cpp` pins the room and the decision,
`test-zone-sizing.cpp` pins the fit's credit (Case 24c at the placed rung, Case
24d's sweep of the credit rule over a room measured at its own rung, below it
and not at all, with a held-out rung, and Case 24i's B50 GPT-OSS refusal, which
names 512 where it named 256), and that a fit given no room, and every rung
above the room's rung, are judged as before, `tests/test-sycl-layout-choice.cpp`
pins the planner's choice, the bytes it moves and the compute room it gives the
fit, and `tests/test-sycl-explicit-ubatch-placement-source.py` pins the wiring,
the fit's credit and the placement, refusal and failed-growth lines, with a
mutant per claim.

### A context-time consumer: the planned dense scratch, reserved and re-planned (`llama.cpp-kpjw`)

The dense quantized `MUL_MAT` quantizes its F32 activations into one persistent Q8_1 src1 buffer per backend context
and device, and the dense f16 dequant arm uses two more (`llama.cpp-479i`). All three live in the RUNTIME zone with
the spill forbidden, sized by the planner. Three defects in how the plan met the runtime, found on a full B70
(Qwen3.6-27B, `llama-perplexity -c 512`, which is `n_ctx` 2048 with 4 sequences and `n_batch` 2048):

```
[SYCL-PLAN] auto n_ubatch=2048 for n_ctx=2048 n_batch=2048 (tried 512,1024,2048; ladder exhausted)
[MMQ-SRC1] graph refused before submission ... (planned 9.6 MB at the load-time n_ubatch, buffer holds 0.0 MB,
           zone has 0.3 MB free)   <- the text of the original failure; the message now says "runtime n_ubatch=N"
```

**D1: counted, not reserved.** The plan was folded into `unified_cache_get_planned_runtime_zone_requirement()`, so the
zone was sized for it, but nothing stopped another consumer taking the bytes first. The context's compute buffers ask
the same zone for room (`prefer_vram_zone = RUNTIME`, spill allowed), and at `n_ubatch` 2048 they filled it before the
first graph materialized the planned buffer. The rule now: **a spill-capable RUNTIME request leaves alone the bytes
the planned scratch still needs, and spills exactly as if the zone were full.** The held figure is
`zone_planned_scratch_hold_bytes()`: the whole plan of every buffer still short of it (the whole plan, not the
shortfall, because growth allocates the replacement while the old backing is live). A forbid-spill request is a planned
consumer itself (the ring, the planned scratch) and is the claimant the hold exists for, so it is never held back.
*Held back* means the hold is what keeps the request out: `hold > 0`, the zone alone could have served it
(`size <= free`), and the hold refuses it (`zone_runtime_alloc_held_back`, tested on the host). A request larger than the
zone's free bytes is an ordinary zone-full spill whatever the hold is, and keeps exactly its pre-kpjw path to the raw
exit and its raw-allocation gate. (The first version of the predicate was true for any request the zone could not
serve, so it refused ordinary spills the overcommit guard used to resolve by evicting, logged a false "held back ...
(hold 0.0 MB)" and inflated the counts; review r2 F1.)
The hold is per device, published by the context that owns the buffers
(`ggml_sycl_planned_scratch_hold_refresh()`) with that context recorded as its owner, is zero for a context whose
publish claimed its buffers (below) and otherwise falls as the graph-entry walks bring each buffer to its plan, and is
released by the same context's teardown (`unified_cache_release_planned_scratch_hold`
gives back only the caller's part, so one context going away cannot drop what another still needs). The device holds the
sum of what each context last set, since each has buffers of its own (`llama.cpp-5ozz`), and the plans of the contexts a
load counted and nobody has opened yet ("Every context of every model", above). The owner is a
monotonic context id minted at construction (`unified_cache_mint_planned_scratch_owner`), not the context's address,
which a later context can reuse. The hold bytes, owner, hold-spill counters and the largest-request mark are one
per-device record behind a mutex, so a set, a release and a take cannot interleave into a torn pair, and one context's
take of the spill counters leaves another context's alone. All three
buffers are held by one rule, from the first plan: a buffer short of its plan holds the whole plan, with no wait for a
first backing. An earlier version held the f16 buffers only once backed, on the argument that the default oneDNN PP route
serves Q8_0 from the ONEDNN zone; that reserved nothing for the first f16 draw, the one a full zone refuses, and the
argument was only half true. The f16 arm IS reached by the default route: a batch below the oneDNN PP floor (a short
prompt, the last chunk of a long one), `GGML_SYCL_ONEDNN_PP=0`, and any node the unified kernel declines at run time. The
GPU run on Qwen3.6-27B showed it (`cohort=mul-mat-dequant-f16-src0 uses=48`). Where the f16 arm is *unreachable* the plan
is zero, and then the hold, the fit check and the ring's pending RUNTIME demand all count nothing, because all three read
the same planned figures: a build without oneDNN or `GGML_SYCL_F16` plans no f16 bytes
(`ggml_sycl_dequant_f16_scratch_drawable()`), and a model with no weight the zone adapter claims has no f16 candidate
(the claimants are listed under "Who the dense f16 dequant plan covers" below). Where it is reachable all three count
it.

**Held is not placed, so the publish claims (`llama.cpp-8vq2`).** A byte count does not say whether the free bytes are
in one piece. B70, Muse Glimmer 1.5 30B Q4_K with its drafter, a 698.9 MB RUNTIME zone: the target's 155 MB compute
buffer was released and reserved again at 220 MB. 301.8 MB stayed free after it, more than the 282.8 MB hold, so the
hold let it in; the free bytes were a 155 MB hole and a 146.7 MB tail, the 253.5 MB f16 weight copy fit neither, and
every prompt failed. Under the pre-allocation ruling (2026-11-27) the runtime-context transaction therefore claims all
three dense buffers at their whole plan when it publishes (`ggml_sycl_dense_scratch_claim_plan`, through
`ggml_sycl_claim_planned_dense_scratch`), before any graph records and before the compute buffers are placed, as it has
claimed the Q8_1 buffer since `llama.cpp-g6yk`. A compute buffer that no free piece of the zone then holds takes the KV
zone (below). The same failure without a drafter: Qwen3.8-27B Q4_K_M with its image projector, 267.7 MB free in a
851.2 MB zone and no piece of the 170.0 MB weight copy. A claim made by a larger micro-batch rung that lost is given
back by the next publish, which takes the smaller block BEFORE it gives the larger one back
(`ggml_sycl_planned_scratch_replace`): a retired block is free only once its marker has passed and the drain has run.
Where no piece of the zone holds the smaller block beside the larger one, the larger one stays and serves, and a later
publish tries again. The context's teardown releases the claims. A claim the zone cannot meet is a WARN, and the hold
covers it: the hold's figure is the plan of every buffer still short of it, so it remains for a failed claim and for a
draft that is announced and not yet loaded, which has no context to claim from. It also remains for a backend context
that publishes no plan (an image projector's): its graph-entry walks hold the device's plan, which that context does not
claim (`llama.cpp-i46n`). The ring re-plan's pending demand leaves out what the context itself claimed at an earlier
publish, as it leaves out the other contexts' claims; a buffer short of its plan is pending whole, because growth takes
the new block while the old one is live. One accounting follows: claimed bytes are occupied, not held, so a compute
buffer they push out counts as a zone-full placement (`hold_spills_kv_zone_full`) and not as a hold spill. A raw one
(the KV zone full too) has a count of its own (`hold_spills_raw_zone_full`), and the realized check charges the rung for
it as for a hold spill.

A compute buffer that the RUNTIME zone will not serve lands in the arena's KV zone, not in raw device memory. The
zone is a fixed 512 MB by default (`GGML_SYCL_RUNTIME_ARENA_MB`, raised only to the planned PP/MoE/dense requirement),
it is built once, and it cannot be rebuilt once weights are live, so a 460-512 MB compute buffer plus the planned dense
scratch does not fit it and one of the two must live elsewhere; the planned consumers forbid spill, so the compute
buffer is the one that moves. It used to move to raw device memory outside the arena, which is where the driver headroom
lives (B50, Qwen PPL at auto-ub1024: a 461 MB buffer held back, 107.8 MB left against 256 MB, flash attention out of
resources). The buffer allocator now marks its request (`alloc_constraints::spill_to_kv_zone_before_raw`), and
`unified_alloc` places such a request, when the zone will not serve it (held back by the hold, or larger than every free
piece of the zone), in the KV zone before anything raw (`zone_runtime_spill_prefers_kv_zone`, host-tested). The test is
the zone's largest free piece and not its free bytes (`llama.cpp-8vq2`): with 239 MB free in pieces of 155 and 84 MB a
220 MB buffer counted as served, was refused by the allocator and went to raw device memory past a KV zone with room. An in-arena
placement is memory the arena already reserved, so it never reaches the raw-allocation gate at the raw exit (below) and
never evicts cached weights. Only that request class takes the path; a forbid-spill claimant is still refused, and any
other RUNTIME request keeps the previous spill path unchanged. Raw device memory is the last resort, taken only when the
KV zone cannot hold the buffer whole.

Only a scheduler compute buffer is marked. The same buffer type backs the model's WEIGHT tensors, which are allocated
during the model load, before any KV cache exists; one of them sent to the KV zone would take room this context's KV is
about to be placed in. The flag is therefore an explicit scheduler scope around the reserve and graph allocation (see the recorded-request paragraph below), and the buffer allocator's own
KV-zone and SCRATCH-zone fallback steps are skipped for a flagged request (`unified_alloc` already tried the KV zone for
it, counted; and a compute buffer in the SCRATCH zone is exactly what the graph-entry headroom check aborts on, so that
step must stay unreachable for this class). Only the unflagged class (a model load) takes those two steps, as before.

A compute buffer the RUNTIME zone did not serve is not silent, and is counted by where it landed: in the KV zone because
the hold kept it out (`unified_cache_note_planned_hold_spill`, in-arena), in the KV zone because the zone was simply full
(`unified_cache_note_zone_full_kv_placement`), or RAW (outside the arena, which is what eats the headroom), there
because the hold kept it out or because neither zone had room (`unified_cache_note_zone_full_raw_placement`). A raw
placement is counted at the raw exit once the allocation is made, so a spill the raw gate refuses is not one, and only
with an active arena. The first one of each kind per context is a WARN naming the requester tag and the bytes; the
counts are taken at teardown and printed as `hold_spills_raw` / `hold_spills_raw_zone_full` / `hold_spills_kv_zone` /
`hold_spills_kv_zone_full` (with bytes) in the `[SCRATCH-STATS]` line, whichever of the four is non-zero. The counters
restart at every publish, so the figures a finished context prints are its own and not the auto-ubatch ladder's (the
once-only WARN latches do not restart). Each flagged scheduler compute buffer also prints one line as it is allocated,
`[SCRATCH-STATS] device=D compute_buffer=<buffer type name> size=<MB> zone=<kv|runtime|...|raw|host-pinned> planned_compute_term=<MiB>` (`ggml_sycl_log_compute_buffer_landing`), so
a throughput difference between two builds can be attributed to where
a buffer physically sits. A buffer the arena placed is logged where it is placed; one nothing in the arena placed is
placed by the legacy path in the allocator, which logs the buffer it makes, so the line names the FINAL landing (raw
device memory, or host-pinned) and never `none` for a buffer that then lives somewhere. A raw
spill cannot evict weights: it meets the raw-allocation gate at `unified_alloc`'s raw exit (next paragraph), which with
an arena never evicts, and a hold-induced spill that does not fit is refused at ERROR instead of calling
`evict_and_flush` (trading a planned buffer's reservation for the model's own weights is not a trade the hold may make).

*The raw-allocation gate.* Device memory outside the arena is checked against the device's physical bytes, not against
zone counters, which say how full the arena is and not how much of the device is taken. The figure
(`zone-raw-gate.hpp`, host-tested by `test-zone-sizing` Case 35) is what fits outside the arena: the device total, less
the arena reservation (`arena_total_size()`; the reservation is committed whole when the arena is made, on one chunk or
N), less the raw device rows the runtime registry holds outside it (`unified_cache_raw_device_held_bytes`, a walk of
the registry), less the bytes in use outside this process's accounting when the device's first cache was made. That
last term is recorded once per device in `create_cache_for_device`, from the free and total reading that sizes the
first reserve, with no driver query of its own: the bytes the reading shows in use less the raw rows already
registered, 0 when the reading has no total or free figure. It is a snapshot; if another process frees memory later it
overstates what is taken and the gate refuses early, the safe direction, so it is never re-read. A device total of 0
means the total is unknown, and the gate then gates nothing. Two places ask it. `unified_alloc`'s one raw exit asks
`unified_alloc_raw_gate` before `unified_cache_malloc_device_tracked`; a request an arena zone serves never gets there.
With an arena active, a request that does not fit is refused by name and nothing is evicted: the plan placed the
weights, and a raw request the device has no room for is one the plan did not make room for. With no arena it evicts
what the request is short of (`evict_and_flush`), reads the figure again, and refuses if it still does not fit. The
device pool's new-chunk and pre-grow sites ask `unified_cache_raw_gate_admits` (`device-pool.hpp`) for their whole
backing size; pool growth is gated, not forbidden, and evicts nothing. The cache's own raw exit for its entries
(`ensure_cached`) does not ask the gate. A refusal is never an abort and never a fallback to another
tier: it is a WARN (DEBUG when the caller suppresses its failure log; ERROR for the hold-induced spill above) naming the
request, what fits, the device total, the arena, the raw rows outside the arena and the term outside this process's
accounting. The figure prints at INFO as `[RAW-GATE] device N: arena ... vs device ...` once per device per arena size,
so a line printed by a raw request before the arena was reserved is printed again after it is. Locks:
`g_cache_rw_mutex` (L4) for the cache lookup, then `g_runtime_alloc_mutex` (L5) for the walk, one at a time, except
that the first raw request on a device, whose lookup creates the cache, takes L5 under L4 exclusive for the
outside-accounting note (the L4-before-L5 order). Source pin: `tests/test-sycl-raw-gate-source.py`.

Only requests that leave through the raw driver exit reach the gate; on the default paths those are grow-only caches
and staging buffers, a handful per process. The registry walk is therefore paid beside a driver allocation, not per
token. A caller that reaches the gate per op is paying a driver allocation per op: that is the defect to fix at that
caller, not a reason to make the figure cheaper.

*One fit, asked three times (`llama.cpp-kpjw`).* Whether a rung's hold-induced spill leaves the driver its headroom is a
single fact, and it has a single function: `ggml_sycl_hold_spill_fit` (ggml-sycl.cpp), the composition of
`zone_hold_fit_inputs` and `zone_hold_fit` (zone-sizing.hpp, host-tested). It is asked by three callers and by nobody
else: the transaction-time check that F3 publishes through (`ggml_sycl_check_hold_spill_headroom`, and the non-FA check
and the oneDNN Graph scratch check, which count the same bound beside their own scratch), the realized check after a
rung's `sched_reserve()`
(`ggml_sycl_check_hold_spill_realized`), and the constructor's pinned-`-ub` check, which reaches the realized check
through `ggml_backend_sycl_planned_hold_spill_fits`. None of them keeps a formula, a free-memory read or a history of
its own. Before this, F3 estimated from a running high-water mark and the driver's reading, the realized check from
counted spills, and the printed advice from a third walk, so one card could be "fits" to one and "refused" to another
(B50, Qwen, pinned `-ub 1024`: the refusal named 512, F3 then refused 512).
The inputs are four facts and nothing else:
- *The plan* at the rung's `n_ubatch` for every context of the context's model (`zone_dense_scratch_bytes_at`), and the
  hold of the other models' contexts as it stands (`unified_cache_get_planned_scratch_hold_of_others`).
- *The rung's worst-case request.* The largest spill-capable scheduler compute request the rung itself made, kept per
  `n_ubatch` (`unified_cache_get_hold_rung_requests`) and kept across publishes, so a losing rung's request cannot
  decide another rung and no value carries history from one rung to the next. For a rung nothing has measured it is the
  largest recorded request scaled linearly to that `n_ubatch` (`zone_hold_scale_request`): the one estimate left, and
  it is only ever read for a rung that has no measurement of its own.
- *The KV room.* The largest free block of the KV zone net of the KV the transaction is about to place
  (`zone_kv_room_for_compute`; a buffer is indivisible, so the sum of the zone's free bytes is not room). A publish
  snapshots it (`unified_cache_begin_planned_hold_epoch`), and the realized check, which runs after the KV exists, asks
  over that same room.
- *The free memory.* One model of it: the unified cache's own ledger (`unified_cache_hold_free_before`), not a driver
  read, and the same figure for every asker: the realized check, the constructor's check, F3, the non-FA check, which
  used to compare its demand with a bare driver reading, and the oneDNN Graph scratch check. A WINDOW is the span between two publishes (a publish, or an
  epoch begin, opens one and forgets the last). Its baseline `cold` is what the card would show with nothing of the
  cache's held outside the arena, `driver_free + raw_held` per reading (`zone_hold_free_cold`), and is the MAXIMUM
  reading taken inside the window (`zone_hold_cold_update`): the driver's credit for a freed buffer lags, a lag only
  lowers a reading, so a later reading can only repair an earlier stale-low one. What persists is `raw_held` less the
  rung's own live scheduler compute buffers when the rung is live (`zone_hold_persistent_raw`), and
  `free_before = cold - persistent` (`zone_hold_free_before`). Which rows are the rung's own is decided by ORIGIN, not
  timing: a registry row carries `scheduler_compute`, set at registration from the request that made it (a spill-capable
  scheduler compute request), so a recurrent-state buffer made while a rung is live is held but never credited, and a
  compute buffer is credited only while LIVE. A RELEASING row is still held (it is in `raw_held`, in the baseline and in
  what persists) until its physical free happened and the row is gone: crediting it earlier would be a free the driver
  has not credited. The cache's own raw allocations are all registry rows, the cache-entry mallocs included
  (`unified_cache_adopt_raw_device_allocation`). Asking the same rung twice, with any history in between inside a window,
  therefore gives the same verdict.
The verdict is `zone_hold_spill_bound_fits(free_before, headroom, demand)`: the hold is blamed only when the card had its
headroom before the rung and the rung's demand takes it below, i.e. `free_before >= headroom && free_before - demand <
headroom`. A card that was short already (a full B70 with KB-scale spills) is not blamed, and a rung with no demand is
never refused. The demand (`zone_hold_fit_demand`) is `zone_hold_spill_raw_demand` of the worst-case spill: a request the
hold keeps out spills whole, so what the hold can push out of the zone is at most **the hold plus the rung's largest
spill-capable request**, and of that only the part the KV room cannot take is outside-arena demand. The KV room is
still an estimate before a context's KV exists, and the request term is exact only for a rung whose buffers have been
reserved; F3 asked before that is a lower bound for it, and the realized check, asked after the reserve over the same
function, is the backstop.
The two askers differ in what they pass, and in nothing else. The transaction passes the KV its plan adds
(`kv_pending`, zero of it is live for a first context; the KV this context already admitted is not pending), the rung is
not live yet, and the free memory is the card before this rung. The recheck inside `sched_reserve()` and the realized
check pass no pending KV and mark the rung live, so the rung's own outside-arena buffers are credited back to the ledger
before the evaluation (release-then-evaluate equals the pre-release fit, with the released bytes credited). A flash-attention
context, the default, asks the same live free-memory question without the non-FA reserve; the non-FA 928 MB reserve is not
added there, being the empirical outside-arena consumer of the non-FA path with no bearing on the hold's spill.
*Only a scheduler compute buffer is recorded.* The request record and the hold-spill counters are fed by requests the
unified-cache allocator was told are scheduler compute buffers, by an explicit scope (`ggml_backend_sycl_compute_alloc_scope`,
opened around `ggml_backend_sched_reserve` and `ggml_backend_sched_alloc_graph` in llama-context), not by the absence of a
model load. A recurrent-state buffer (`cache_r_l*` / `cache_s_l*`) is allocated from the same buffer type while no model
load is running; by the old test it counted as compute. On the B50, Qwen3.6-27B, that is the 461.3 MB landing the
auto-ubatch log printed before the first trial (the buffer is sized by sequences, not `n_ubatch`, and the log does not
print the rung it was made under): it was fed to the hold-spill counters and the request mark, it inflated every rung's
worst case, and it is not a compute buffer. State buffers now take the ordinary RUNTIME path and touch neither.

*The realized check, and the constructor's.* The auto-ubatch trial (`llama_context::sycl_select_auto_ubatch`) asks
`ggml_backend_sycl_planned_hold_spill_fits` from `try_candidate`, right after the candidate's `sched_reserve()` has
returned, for every rung, every flash-attention mode and the cached rung. It is not asked from the recheck inside
`sched_reserve()` alone: that recheck runs after a 1-token flash-attention probe reserve and before the worst-case pp/tg
reserves that make the large compute buffers, and only for the first rung under `auto_fa`, so it cannot see them. A
refusal makes the candidate lose with the stop reason "hold spill left no headroom" and the ladder lands lower.
A pinned `-ub` reserves once, in the context constructor, with nobody asking, and the transaction before it ran with this
context's KV not yet created. The constructor therefore asks the same entry after its reserve, whichever way it was
made (`llama_context_sycl_hold_spill_fits`), and a refusal is a context-init refusal by name: `the largest -ub that fits
is about N, a power of two, estimated by scaling` (the figure is an estimate for a rung nothing has measured). N is `zone_hold_fit_largest_ub` over the same inputs: the largest power of two the function
accepts, the smallest over the context's devices, so N passes the F3 publish and the next rung up does not (tested on
the B50 g7 numbers). A pinned `-ub 1024` on the B50 with Qwen is refused there, instead of reaching flash attention with
107.8 MB of headroom and hanging; a pinned `-ub 512` there fits, and passes with an oracle-equal perplexity.
The constructor's check is skipped when the trial already passed the same check for the sched the constructor is left
with (`sycl_hold_spill_validated_ub`, set by `try_candidate` for the rung and kept only when the settle step did not
re-reserve): the ladder's winner must not be overturned by a re-read. A pinned `-ub`, a trial that exited early, a
missing hook and a settle that re-reserved leave it 0 and the check runs. Not covered: a lazy re-reserve later on (an
adapter change, a toggled embeddings or causal mode) makes buffers nobody checks. The SYCL entry changed arity
(`largest_ub`); libllama and the backend library ship from one build, so there is no version gate, and an older library
called with the extra argument leaves `largest_ub` 0, which degrades the advice and not the verdict.
The ledger's limits, and the direction each errs, are stated where the baseline is read (`unified_cache_hold_free_before`).
Everything the registry does not hold is invisible to it: another tenant that arrives mid-window, the driver's own graph,
JIT and oneDNN allocations. Each of those errs toward ADMITTING a rung the card may no longer have room for (nothing is
subtracted), and the headroom the arena expects outside itself (256 MB) is the margin that absorbs them. A stale-low
first reading (load-time transients just freed) errs toward REFUSING, until a later reading in the window repairs it.
A weight loaded after the baseline is a registry row only if it is a raw cache allocation.

*A pinned `-ub` has an epoch too.* A pinned `-ub` publishes once, before the memory module exists, so the KV room its
epoch snapshotted predates the KV cache and the recurrent state. The constructor refreshes it
(`ggml_backend_sycl_planned_hold_epoch_refresh`, an exported entry looked up through the registry like the scope) before
`sched_reserve()`; the refresh moves only the KV room of the owner's own live epoch. The ladder publishes per rung, after
the KV exists, and begins its own epochs, so refreshing the construction-time one first changes nothing for it. This is
what makes a pinned `-ub 1024` on the B50 (Qwen) refuse at context init with the advised `N` instead of being admitted
and hanging at the first graph.

*Every allocation on the scheduler opens the compute scope.* `llama_context::sched_alloc_graph` and
`sched_reserve_graph` are the only callers of `ggml_backend_sched_alloc_graph` / `ggml_backend_sched_reserve` in
libllama; each opens `ggml_backend_sycl_compute_alloc_scope` around the call. The KV cache's K-shift graph goes through
`lctx->sched_alloc_graph` (the K-shift's compute buffer is a scheduler compute buffer like any other), and the
multimodal projector's scheduler, which allocates on the same buffer type, opens the same exported scope through the
registry (`mtmd_sycl_compute_scope`). `tests/test-sycl-hold-ledger-source.py` pins that no bare call remains anywhere in
`src/`, `tools/`, `common/` or `examples/`.

*Only a fit verdict lowers `-ub`.* A reserve that threw is a loss of the rung, but it starts or continues the descent
only when it threw `llama_auto_ubatch_fit_refusal`: the compute-buffer allocation failures and the non-FA recheck's
`PLAN_REJECTED`. A lifecycle result (`BUSY`, `STALE_IDENTITY`) or a memory module that would not initialize is no verdict
on the rung and never lowers `-ub`. `rung_fit_refused` is set from the exception's type, nowhere else for a throwing
reserve.

*The settle releases first, too.* The settle's republish of the winner runs after `release_rung_buffers()`, the same
lambda every rung's transaction runs after, so its F3 judges the card the realized check judged (the winner's own
buffers, not a loser's still alive). The per-rung record list is bounded (`kHoldRungRecordLimit`, a header constant the fit's buffer is `static_assert`ed against); a call that would record a rung beyond it is counted (`unified_cache_hold_rung_record_refusals`, a call count that only the host test reads) and the first one is logged, after the state mutex is released, never silently truncated.

*A rung does not pay for the buffers of the rung before it.* `try_candidate` releases the previous rung's compute
buffers (the scheduler, the reserve graph) before this rung's transaction. A rung that placed its buffers in the KV
zone leaves them there until the next `sched_reserve()` replaces them, and the transaction measures its KV capacity
against that zone's free bytes (`ggml_sycl_kv_capacity_live`), so without the release a smaller rung's buffers
depress the next, larger rung's KV capacity for room it is about to be given back. The live compute buffers are not
added back into the capacity: that would make every ordinary reserve look bigger than it is. The settle step already
re-reserves the winner whenever the last rung did not win, so the release costs one extra reserve only when a rung
loses at its probe.
Measured on the B50 (Qwen PPL, auto-ub1024): a 461 MB compute buffer was held back (zone free 512 MB, hold 75.6 MB),
spilled, left 107.8 MB against 256 MB, and flash attention then ran out of resources at the first graph; the
ladder had accepted the rung because nothing in its fit saw the spill.
A publish starts a new epoch (`unified_cache_begin_planned_hold_epoch`), so a losing rung's spills and largest-request
mark do not decide the next rung. The persisted auto-ubatch cache is not a hole here: a cached rung is re-validated
by the same per-candidate trial on every start (`try_candidate`), and one that now fails is reported as
"cached N refused" and the ladder runs from the bottom; only the rungs ABOVE a non-terminal cached value are
re-attempted ("resuming"), never trusted.
*An auto `-ub` does not turn a loadable model into an init failure (`llama.cpp-kpjw`).* The ladder only ascends from the
default, so a default that itself lost left nothing to settle on but the default, and the settle's transaction then
refused it (B50, Qwen3.6-27B, `-c 512`, auto: 512 spills a 495 MB compute buffer outside the arena, leaves 107.7 MB
against the 256 MB headroom, and the context died with `result=19` and no guidance). A smaller `-ub` is not a smaller
context: `n_ctx` and the KV placement are unchanged. When nothing at or above the default won, the default was itself a
rung the ladder asked about (as a ladder rung or as the cached value), and the loss that ended the ladder was a REAL FIT
REFUSAL, the trial continues DOWNWARD (`llama_auto_ubatch_descend`, `src/llama-auto-ubatch.h`: halve to a multiple of 64,
skip rungs above the cap, floor 64), settles on the first rung that fits and says so (`auto n_ubatch lowered from %u to
%u`). A real fit refusal is exactly one of: the probe ran and refused the candidate, the rung's compute buffers did not
fit, or its hold spill left no headroom (`rung_fit_refused`, set only at those three returns of `try_candidate`). A
lifecycle failure, a publish that threw or raced, a KV that would be demoted, a compute buffer that fell back to host
and a rung that took the draft model's room (llama.cpp-wr5u) are not fit refusals: they never lower `-ub` below the
default, and the walk ends at the first such loss at any of its rungs. The
continuation publishes below the default, so it marks the ring dirty and the settle republishes the rung it keeps. A
lowered result is not stored for itself (the lookup refuses any value under the ladder's first rung, so it could only be a
miss), except when a cached rung was just refused: the lowered value then overwrites that entry, so the refused value is
not paid for on every start; and a walk that found nothing stores nothing. A pinned `-ub` never reaches the trial and
still refuses by name.
A cached rung that fails its revalidation by a fit refusal is a loss this start already knows: the ascending ladder, which
ends at the first loss, stops AT that rung instead of asking it again.
*A refused settle is a named error, with no second walk.* The settle republishes the rung that won (or the default when
none did), and that publish is a fit check of its own. When it is refused the context fails by name: the refusal is
handed to the one hold-spill fit function (`ggml_backend_sycl_planned_hold_spill_fits`, the realized check's own entry).
If that function accepts the rung the settle was refused for another reason (a race, a model that went away) and the
refusal leaves as it came. If it refuses, the error carries the stop reason of the LAST rung asked, and the `-ub` that
function accepts, capped under every rung this start already lost (`llama_auto_ubatch_advice`: the answer stands under
the smallest refused rung, otherwise it is the largest power of two under it, and none under the floor), so the advice
never names a rung that was asked and refused (`no -ub from %u down to %u fits this context` when the continuation
ran, `%u does not fit this context` otherwise). B50, Qwen, `-c 512`, auto: with the compute-buffer scope and the one fit
function the settle no longer disagrees with the ladder's verdict, which is why the earlier settle descent
is gone: it papered over two predicates over one fact. The settle may skip its
re-prediction only when that agreement is guaranteed; today it still republishes, and that is where a disagreement would
show.

Two defects found on the way are tickets, not part of this change: the process hang after a graph fails with
"CPU fallback also failed" (`llama.cpp-8dd9`, inside the cleanup block of the `ggml_sycl_fallback_error` handler in
`ggml_backend_sycl_graph_compute`), and the f16 buffers never being planned for non-Q8_0 dense weights below the f16
route's floor (`llama.cpp-ejr2`).

*What an idle context keeps.* The claims hold the three buffers for the context's whole lifetime, also in a run that
never draws the f16 buffers: a decode-only run, and a run whose prompts all take the oneDNN PP route (which brings its
own copies from the ONEDNN zone). That is deliberate, because the first f16 draw is the one a full or fragmented zone
refuses, and it is bounded by the plan the zone is sized from. The hold persists only while a buffer is short of its
plan, including across a graph that counts no node for it (both walks refresh it on that exit, so it falls the moment
the buffers reach their plan by any route): a graph that counts no node proves nothing about the next graph. The hold
binds only spill-capable RUNTIME requests, and those spill (counted, warned about, refused if the device cannot take
them) rather than fail.

*Hold versus claim.* The hold is an aggregate byte bound, not a contiguity guarantee, and the planned buffers need
contiguous room each, which is why the claim is the reservation and the hold only covers what could not be claimed. A
claim can still be refused in a zone another context's buffers have fragmented or that is too small for every context
(a second model whose load could not rebuild a zone that was not empty). The publish then warns, the hold applies, and
the walk's `ensure_buffer` either places the buffer later or refuses the graph before submission, naming the zone's free
bytes.

*Plan inputs are per owner (llama.cpp-45qo).* The per-token and weight maxima and the `n_ubatch` are each model's own
terms in the planned load terms' owner table (`planned-load-terms.hpp`, canonical contract 12.4), keyed by the model's
slot and slot generation, which the load-time plan takes from the owner of the load effect the stage holds. A context
draws its own owner's plan, and the zone holds every owner's for all of its contexts ("Every context of every model",
above). The device's own figure for each buffer, from the largest of each input over the owners on it, is a floor of the
zone requirement, so a draft loaded beside a target does not shrink the target's plan, and a model live on another
device is no part of the merge. An owner's inputs leave with it,
at its load's rollback or its slot's release, so a model that unloads while another stays live leaves nothing behind.
(Until llama.cpp-45qo the inputs were device-global: `zone_dense_scratch_merge_input` kept the larger input while
another backend context was live and replaced it when none was, so a larger model's inputs outlived it beside a live
one, and a model loaded beside a live but contextless one shrank that one's plan.) The runtime re-plan changes only the
published model's own `n_ubatch`, so a draft context at a small `n_ubatch` does not shrink a live target's plan either.
A store validates its figure on the merge it will publish before it stores anything. A rejected (overflowing) figure
overwrites that owner's earlier inputs for the buffer with 0 and raises the owner's flag for it, keeping the owner's
`n_ubatch`.

*One model's overflow does not invalidate the plan of a model already running (llama.cpp-kpjw, kept per owner).* Each
buffer is sized from the owners whose figure for it was accepted (`planned_load_terms::merged_accepted`), so a rejected
owner contributes nothing to that buffer's plan, its `n_ubatch` included. The other owners' plans stay valid and
re-plannable. Only the rejected owner's own re-plan refuses while it is live, because its inputs for the buffer read 0
and re-deriving from them would plan nothing for a model that needs scratch. The published plan is marked invalid, and
the fit check refuses by name, only when the accepted owners' merged inputs cannot be sized. This replaced the first
owner-keyed form, in which any live owner's flag marked the device's plan invalid and refused every owner's re-plan
until the rejected owner dropped. That form undid the property llama.cpp-kpjw had pinned, by letting a model that
failed to plan stop a running model from re-planning at its runtime `n_ubatch`.

A model whose own figure was rejected has no dense scratch planned, and an overflowing figure must not become a small
plan that the other owners' figures carry through the fit check. So the runtime-context transaction refuses that
model's context by name (`unified_cache_planned_dense_scratch_owner_rejected`, a WARN naming the model's slot, slot
generation and the rejected half; INFO for a probe, which still refuses). It checks before the fit check, and again
after a re-plan that a rejection refused. A context the model has no room to record (below) is refused by name the
same way, before the fit check, rather than left out of the plan its buffers are sized from.

*A model plans at the largest `n_ubatch` its live contexts last published.* Each backend context records, in its
model's row, the `n_ubatch` it last published (keyed by its minted planned-scratch id, never an address), and the model
plans at the largest of those records (`planned_load_terms::planned_n_ubatch`). A context's own later publish replaces
its own record, and another context can only add or replace its own, so a second context created at `-ub 512` while a
first at `-ub 2048` is live does not shrink the plan the first context's buffers were sized from. The auto-ubatch
ladder is the case that rules out a latch: it publishes each rung for real, ascending, so a rung that passes the
transaction and then loses at `sched_reserve` or to the host fallback has already raised the plan. The settle
republishes the winner from the same context, which replaces that context's record, so the plan falls back to the
winner instead of holding the losing rung's f16 dequant and Q8_1 src1 bytes off the winner's compute buffers.

A context's record leaves when the context is destroyed, releasing its hold
(`unified_cache_release_planned_dense_scratch_context`), and the model is re-planned, so its plan may fall. With no
context live the model plans at its load's `n_ubatch` again (`DENSE_SCRATCH_LOAD_N_UBATCH`). The load's value is no
floor while a context is live: a context at `-ub 256` plans at 256, not at the load's 512. A model has room for
`planned_context_capacity` records per device; a context past that is refused by name. A transaction that rolls back
after its re-plan leaves the context's record until its next publish or its destruction, so the guard restores only
the hold. Each half's published `n_ubatch` is its own accepted owners' largest. A successful re-plan logs, at INFO, the
context's published `n_ubatch`, the model's planned `n_ubatch` and each half's (`[SYCL-PLAN] dense scratch re-planned
on device`), so a run scores the settle's published value against the plan's. Before this rule, the latch kept the
larger of the model's current and new values, the load's value included, which held the losing rung's plan after the
ladder settled lower and held a context running below the load's `n_ubatch` to the load's value.

**D2: the plan followed the load-time `n_ubatch`.** Auto-ubatch chooses the real one at context creation, after load.
The plan is a function of `n_ubatch` (`zone_dense_scratch_bytes_at()`), so the runtime-context transaction, the
same transaction that re-plans KV, the non-FA attention scratch and the PP MoE ring and that the auto-ubatch probe
runs, re-derives it from the inputs the load-time setters were given
(`unified_cache_replan_planned_dense_scratch()`). That is before any graph records, so it is not growth while
recording. The transaction refuses a rung whose plan the RUNTIME zone cannot hold *even when empty*
(`unified_cache_dense_scratch_runtime_fit()`, against zone capacity, not free space, because free space depends on which
compute buffers happen to be live) and names the largest `-ub` that fits, so the ladder keeps the last rung that fits
and an explicit `-ub` fails context creation with the arithmetic. The ring admission is told the figure as pending
RUNTIME demand and leaves it room. A probe changes nothing; a refused or rolled-back publish restores the hold
(`ggml_sycl_dense_scratch_txn_guard`), and leaves the context's published `n_ubatch` in its model's plan (above).

Why not make rung selection consult the plan separately: the probe *is* the transaction, so the ladder already asks
the one source. No edit to `src/llama-auto-ubatch.h` or the ladder is needed, and none was made.

**D3: the walk asked a different question than the dispatch.** The graph-entry walk asked `select()` which kernel
serves a node. `select()` cannot see the unified kernel's runtime decline (an operand pointer that does not resolve,
which a host-demoted KV vehicle produces, or `GGML_SYCL_UNIFIED_FORCE_LEGACY`); the dispatch answers that decline with
`select(allow_unified=false)` and lands on a legacy kernel that quantizes src1. So the walk counted no demand and the
buffer was grown in-op. Now the question is written once, `ggml_sycl_mul_mat_legacy_fallback_decision()`, and both the
dispatch and the walk (`ggml_sycl_mul_mat_src1_quantizing_route()`) ask it. A node the unified kernel then serves is
counted too, which costs nothing: its demand is bounded by the plan.

The f16 dequant walk asks the same route (`ggml_sycl_mul_mat_f16_dequant_route()`): both walks are built on one core,
`ggml_sycl_mul_mat_scratch_route()`, which asks the router and then, for a node the unified kernel took, the shared
fallback decision, and returns the verdict of `zone_route_draws_scratch()` (pure, host-tested) for the kernels that draw
the buffer in question (MMVQ/MMQ/XMX for Q8_1, the oneDNN legacy kernels for f16). A node the unified kernel declines and
a oneDNN legacy kernel then serves is therefore counted by the f16 walk rather than found by in-op growth. Each walk asks
once per multi-row node, so such a node costs the router two calls per walk; the walks run once per graph and the answer
is a table lookup, and a per-node cache would need per-graph storage on this path.

Host tests: `ggml/src/ggml-sycl/tests/test-zone-sizing.cpp` Case 14 pins the arithmetic and Case 15 the held-back branch,
the route after a decline and the merged inputs;
`tests/test-sycl-mmq-src1-plan-source.py` pins the wiring, with a mutation witness per check.

### Who the dense f16 dequant plan covers (`llama.cpp-gldu`, `llama.cpp-h9c8`)

The two f16 dequant buffers are sized from per-weight marks that `unified_cache_adapt_zone_inventory` sets; the plan is
the maximum over the marked weights, not a sum. The planner has no graph node, no batch and no resolved layout, so each
mark is a type-level claim built from the router's own type lists in `ggml/src/ggml-sycl/unified-types.hpp`, and each
claim has a router-side twin that asks the same function. A weight the router sends to the arm without a mark is still
found by the graph-entry walk, which grows the buffer inside the RUNTIME zone or refuses by name.

Since `llama.cpp-17wy` the marks of every type but Q8_0 come from one question,
`ggml_sycl_dense_planned_f16_from_rows` in `ggml/src/ggml-sycl/dense-route.hpp`: whether any route that may take this
weight reads the f16 slots, the routes behind one that may decline included. The dispatcher's readers ask the same
record. The oneDNN batch floor is left out, so a micro-batch below it keeps its reservation. A route named in
`GGML_SYCL_DENSE_ROUTE_OFF` asks for nothing: a weight that only that route would have unpacked loses its mark. The
Q8_0 marks do not read that variable.

| claimant | types | when marked | router side |
|---|---|---|---|
| Q8_0 (`llama.cpp-479i`) | Q8_0 | activations always; the weight copy unless the WoQ int8 arm serves the weight (`llama.cpp-ipk5`, below) | `ONEDNN_SOA` / `ONEDNN_COALESCED`, selected whatever `GGML_SYCL_ONEDNN_PP` says |
| unified kernel (`llama.cpp-8ony`) | Q4_0, MXFP4 | oneDNN PP type admission | the unified kernel's oneDNN f16 route |
| AOS claim (`llama.cpp-gldu`) | quantized types no MMQ, coalesced or unified kernel serves (the IQ family) | always | `ONEDNN_AOS`, the only PP route they have |
| MMQ claim (`llama.cpp-h9c8`) | Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | `GGML_SYCL_ONEDNN_PP_MMQ_TYPES` and the oneDNN PP type admission | `ggml_sycl_dense_f16_arm_serves_pp`, asked before `MMQ_AOS` and at `ONEDNN_SOA` |
| prompt routes (`q4-prompt.cpp`) | Q4_K, the FFN and attention shapes of a 6656-wide model | with the MMQ claim, which covers the same weights | `ggml_sycl_q4_prompt_takes`; a group that declines falls to the f16 arm |

All of them exclude expert stacks (`MUL_MAT_ID` keeps its own workspace). The AOS and MMQ claims also exclude the LM head
(`ggml_sycl_weight_is_output_head`): a completion runs it on one row per ubatch, so it never reaches the arm there, and
its f16 copy would size the whole plan. The MMQ claim alone is restricted to 2-D weights, because the arm converts an
SOA-resident weight only as a whole tensor and a 3-D dense operand is dispatched per plane on row slices.

**A Q8_0 weight the WoQ int8 arm serves has no f16 copy (`llama.cpp-ipk5`).** The oneDNN WoQ arm binds the stored
int8 plane, so only the activations of such a weight are converted to f16, and only they are planned and counted. One
rule says which weights it serves: `ggml_sycl_q8_0_woq_decline`, which is `zone_q8_0_woq_decline` (`zone-sizing.hpp`,
host-tested in `test-zone-sizing` Case 54) with the build and process facts filled in. It serves a 2-D weight that is
not an expert stack, with K a multiple of 32, in the SOA layout, in a build with oneDNN and `GGML_SYCL_F16`, with
`GGML_SYCL_Q8_ONEDNN_SOA` and `GGML_SYCL_ONEDNN_WOQ_Q8` on. Four places ask it:

- the planner, with the layout it plans for the device (`planner_default_device_layout`, SOA only where reordering is
  on and no `GGML_SYCL_LAYOUT_OVERRIDE` asks for another layout);
- the graph-entry walk, with the layout that is loaded, and then whether oneDNN builds the primitive for the node's
  shape (`DnnlGemmWrapper::woq_q8_0_prepare`, the cached primitive the dispatch takes next) and the context supplies
  its scratchpad. It submits nothing, and the scratchpad is 0 B for every matmul measured on Battlemage. It asks only
  for nodes with more than one row of activations. A creation that fails for a passing reason is not remembered: this
  graph counts the f16 copy and the next one asks again. Out of memory is always such a reason; a runtime error is one
  until it has come three times in a row;
- the dispatch arm, with the SOA plane in hand;
- the router, for 2 to 8 rows: the priority walk, `pick_kernel_for_layout` and the RMSNorm+MUL_MAT fusion, through
  `ggml_sycl_q8_0_woq_takes_rows`. A no keeps MMVQ. The served answer the walk and the router get first in a
  `graph_compute` call stands for the rest of that call, so the dispatch takes the route whose buffers were counted
  (llama.cpp-jn7l).

Every other Q8_0 weight keeps its full copy, planned and counted: a coalesced or AOS layout, either variable off, a
3-D weight. A node the walk finds unserved for a weight the planner took as served is counted too, and the walk grows
the buffer inside the RUNTIME zone or refuses the graph by name before anything is submitted. Two cases are left to run
time: oneDNN throws while it executes a primitive the walk saw ready, or another context's call replaced the cached
primitive after the walk and building it again fails. The f16 fallback then draws the src0 buffer, which the walk did
not size for that op; it grows inside the RUNTIME zone with a `[SCRATCH]` WARN, or aborts naming the plan when the zone
cannot hold it or a graph is being recorded.

A weight whose name gives the planner no usage takes the loader's layout rule (`planner_unnamed_dense_layout`,
`llama.cpp-2ca6`). The planner knows a weight's usage from its name, while the loader registers it from the
architecture's tensor list and can give a role the name does not show: the shared-expert FFN (`ffn_*_shexp`) is an FFN
there, an `attn_gate` an attention weight. For such a name the planner claims SOA or COALESCED only where
`layout_policy` gives the unnamed weight and an FFN weight the same layout, and answers AOS otherwise. For Q8_0 they
differ under `GGML_SYCL_Q8_DENSE_AOS=1`, and under `GGML_SYCL_Q8_DENSE_LAYOUT=coalesced` at a tile-aligned row width;
there the f16 copy stays planned, and it is a surplus where the loader did load SOA. At the default settings `test-sycl-layout-choice`
pins that an `attn_gate` and a `ffn_gate_shexp` Q8_0 weight plan no f16 copy, and its ctest
`sycl-layout-choice-q8-dense-aos` that they keep it under the AOS setting.

**A Q4_0 weight too large for the planned oneDNN PP pair has no f16 copy either (`llama.cpp-wr5u`).** The pair is
sized for the per-layer weight families, so a single dense weight can be larger than its weights half: a draft model's
`fc` (33280 x 6656) is 422.5 MiB in f16 against a half of 253.5 MiB. Such a product runs in chunks of output rows
through the pair: each chunk of weight rows is dequantized once, and multiplied against as many activation rows at a
time as the activations half holds, into its own columns of the destination, so neither half of the held pair grows.
One rule says which weights run this way, `zone_onednn_pp_chunk_plan` (`zone-sizing.hpp`, host-tested in
`test-zone-sizing`): not the ones whose whole copy passes the scratch's verdict, which keep the route they had.

The planner keeps the heaviest such singleton apart (`path_scoped_maxima::dequant_f16_chunked`) and counts it only
where the rule does not take it; a second, lighter one counts as before. It marks a weight only where the weight is
certain to be stored SOA (`ggml_sycl_q4_0_certain_soa`, decided by `zone_q4_0_certain_soa`, host-tested): no layout
override asks for another layout, and either its row does not tile or the name rule alone decides its layout at load. A
row tiles when its count of 32-value blocks is a multiple of `MMVQ_COALESCED_TILE_BLOCKS` (`WARP_SIZE`, 32 in this
build): the draft model's `fc` has 1040 blocks a row, so it does not. The loader registers no usage for the LM head or
for a draft model's `fc`, so there the rule's SOA answer holds at any row width, 20480 included. Any other name may be
registered FFN or attention, which is stored COALESCED where its row tiles (`ffn_*_shexp` is one the rule does not
know), so its copy stays counted. A Q4_0 output head is under the same rule: one certain to be stored SOA that does not
fit the pair runs in chunks and leaves the plan, although the head's copy is otherwise reserved whatever the output rows
are.

At run time the question about the weight is `ggml_sycl_q4_0_chunked_f16_weight`: the rule with the device's admission,
for a weight loaded SOA. No dense arm draws an f16 copy of such a weight. The graph-entry walk counts none, and the
legacy f16 arm refuses the op by name. The unified arm runs the chunked route for a 2-D F32 product of 2 or more rows
that the few-row `MMVQ_SOA` rule does not take and oneDNN PP admits. For any other product of that weight that reaches
the arm, and where the route declines (the scratch or oneDNN refuses), the unified ESIMD kernel computes the whole
output, or `MMQ_SOA` where that kernel is off; neither needs a copy of the weight. A decline that is not by rule warns
once a process. The route's dispatch floor is 2 rows, below the dense oneDNN floor, because the plan holds no copy of
the weight for any other f16 route to draw.

The MMQ claim is the one whose router twin can refuse a weight the plan reserved for, so its terms are composed in one
function, `mmq_dequant_f16_plan_claims`, which both sides call with the same head, expert, 2-D and dequant flags, and
its admission in another, `ggml_sycl_onednn_pp_mmq_types_admitted` (`GGML_SYCL_ONEDNN_PP_MMQ_TYPES` and the oneDNN PP
type admission), which both sides call too. The router asks the type list before either, so a type it does not name
pays for no name scan. The router then narrows it with what only it knows: the oneDNN PP candidate (batch at or above
`GGML_SYCL_ONEDNN_PP_MIN_BATCH`, the oneDNN PP and placement admissions), the node's accumulator precision (an op
`ggml_prec_set_acc` set to F32 keeps MMQ, because the arm's F32 branch would draw an unplanned f32 copy;
`llama.cpp-4bu9`), a weight in a row-split buffer (the arm's f16 branch converts a whole weight, and a split slice would
take the same F32 branch) or a tensor-parallel one (refused with it, as the BF16 route refuses both), and a converter
for the layout the weight is loaded in. `ggml_get_to_fp16_sycl_for_layout` returns no converter for a layout it has no
kernel for, so a weight in such a layout keeps MMQ rather than being dequantized as if it were AOS (`llama.cpp-pzu9`).
The arm takes the layout from the resolver and refuses by name a resolved layout it cannot convert; a weight the
resolver does not know is converted as AOS, which rests on the op handing over the plain buffer (`llama.cpp-imwa` would
refuse it by name). Mistral 7B Q4_K_M plans 112.0 MB of f16 weights (one `ffn_down`, 14336 x 4096) and 28 KB of f16
activations per token; a claimed head would have been 250 MB (`test-zone-sizing`, Case 14l).

**The src1 buffer's second consumer: the BF16 weight's oneDNN route.** The src1 buffer holds 16-bit activations of
either type. Above `SKINNY_MAX_COLS` (8) columns a dense BF16 `MUL_MAT` runs as a bf16 copy of its F32 activations,
rounded to nearest even into this buffer, and one oneDNN bf16 x bf16 -> f32 GEMM on the weight as it is placed
(`ggml_sycl_mul_mat_bf16_onednn`); the weight itself is not copied, so the src0 buffer is not involved. The adapter
marks a dense 2-D BF16 weight that is not an expert stack with its row of K x 2 bytes per token
(`zone_tensor_desc::bf16_onednn_src1_bytes_per_token`) under the route's own gate, the oneDNN PP type admission for
BF16, so `GGML_SYCL_ONEDNN_PP=0` turns the route and its mark off together. The fold keeps that maximum apart from the
f16 arm's (`path_scoped_maxima::bf16_onednn_src1_bytes_per_token`), because the two consumers are compiled under
different conditions: the f16 arm needs oneDNN and `GGML_SYCL_F16`, the route oneDNN only. The planned src1 row is the
wider of the two, each where its consumer is compiled in (`zone_dense_src1_planned_bytes_per_token`, host-tested in
`test-zone-sizing` Case 52), and the `[SYCL-PLAN] dense f16 dequant scratch` line prints both. The graph-entry walk
counts the route's copy with the executor's own questions (the native route predicate and
`ggml_sycl_mul_mat_bf16_onednn_takes`), apart from the f16 arm's demand, because the route has a next path and the f16
arm has none. When the RUNTIME zone cannot hold max(plan, demand), the walk holds max(plan, f16 demand) and lets the
route decline. It refuses the graph, naming the widest f16 op, only when an f16 op asked and the zone cannot hold
max(plan, f16 demand); with no f16 op asking, a buffer it cannot grow is left as it was
(`zone_walk_ensure_dense_buffer`, host-tested in `test-zone-sizing` Case 53). The route never grows the buffer: a
buffer shorter than its copy at dispatch (a node the walk did not predict, or one it capped) is a decline to the native
tiled kernel, loud as an op's growth of a planned buffer is. It warns once per device slot, on a flag of its own
(`planned_scratch_stats::route_declined_warned`) so that it and the growth WARN do not silence each other. A copy
wider than the plan counts an under-estimate against `mul-mat-dequant-f16-src1`; a copy within the plan is a zone
short of its plan, which the WARN names instead. The route also declines while a command graph is recorded and when
`gemm()` declines (a scratchpad, or a primitive oneDNN fails to create), which it asks with
`query_only` before its conversion, so such a decline writes nothing. The primitive cache (`gemm.hpp`) remembers per
descriptor and engine a shape that cannot be built: on an `unimplemented` or `invalid_arguments` status
(`ggml_sycl_dnnl_status_is_unbuildable`), or after three `runtime_error` failures in a row, since oneDNN also reports
a kernel generator running out of registers as one. `out_of_memory` is never remembered. Any failure not remembered
declines that call only and is asked again. The GEMM's scratchpad, if any, comes from the
ONEDNN zone through `gemm()`; on the Battlemage cards the primitive is `jit:gemm:any` with a 0 B scratchpad.

### A load-time consumer: the measured compute term (`llama.cpp-p6i0`)

The scheduler's compute buffer is a named RUNTIME consumer. Before p6i0 nobody planned it. The weight pack filled the
shared zone, and the buffer took whatever the allocator found. On the B70 with Qwen3.8 IQ3_XXS at `-ub 512` and no
`-c`, its 1543.1 MB chunk landed raw and its 512 MB chunk fit no tier, so the context was refused.

**How it is sized.** The load measures the compute buffer at three stages.

- At the **probe** stage, after `create_tensor` and before the late plan packs the weights, the loader measures C-hat
  over the weight stand-ins. It hands each SYCL device's per-chunk peaks to
  `ggml_backend_sycl_load_reserve_compute_term`.
- The backend sizes the term with `zone_compute_term_bytes`. Each chunk is rounded by the RUNTIME TLSF's own
  `round_request` at the alignment the buffer type requests (`GGML_SYCL_BUFFER_BASE_ALIGNMENT`), and the rounded
  chunks are summed. That is the allocator's grain and nothing more: there is no headroom in the term.
- `unified_cache_get_planned_runtime_zone_requirement` adds the term, with the overflow checked, so
  `ensure_planned_arena_zones` sizes RUNTIME for the buffer before `compute_placement_plan` packs the weights.
- The compute buffer is not the only thing the context puts in RUNTIME first. A hybrid or recurrent model's state
  (`cache_r_l*`, `cache_s_l*`) sits in the plain device buffer type, outside the compute scope, and the real context
  allocates it after the load and before the compute buffer. On the B70, Qwen3.8's 112.6 MiB of state took that room
  out of the term, so the 512 MB chunk landed raw beside a 2055.1 MiB term. So the probe also reads the context memory
  the measure placed on each device's plain buffer type (its no_alloc size, from `memory_breakdown`) and hands it to
  `ggml_backend_sycl_load_reserve_state_term` first. The backend sizes it as one allocation at the same grain and
  stores it as its own planned **state term**, which the requirement adds after the compute term. A device whose state
  is declined is not offered its compute term.
- At the **admitted** stage, right after the pack, the loader measures c(P) at the packed placement. It compares c(P)
  with C-hat in the reservation's units: both are sized by `ggml_backend_sycl_load_compute_term_bytes`, the reserve's
  own rule, not as raw sums. c(P) above C-hat, or a device with no probe bound, refuses the load as
  `compute-slot-exceeds-probe-bound`. Otherwise c(P) is recorded in the load's ledger, and the **late** check compares
  the final placement against it.
- One growth is admitted: the **KV-residency delta**. The probe re-fits the KV residency for the room left before the
  term is carved, and the admitted measure re-fits it after RUNTIME grew by the term and the weights were packed, so KV
  layers can move between device, host and CPU from one measure to the other, and the compute graph moves with them. A
  graph's peak is not monotone in placement, so C-hat cannot be proven to bound c(P) then. GPT-OSS on the B50 moved from
  3 device and 21 host KV layers at the probe to 1 and 23 at the admitted stage, and its 404.0 MiB term did not change.
  When the residencies differ, c(P) above C-hat is admitted and recorded, and the loader WARNs `compute slot on device
  N: admitted X MiB exceeds the probe bound by Y MiB because the KV residency moved`. That excess is not reserved,
  because the arena is already packed, so that part of the buffer can land outside RUNTIME. With the same residency on
  both sides, growth is still refused. A device the backend declined to reserve for is not compared and not recorded:
  its compute buffer stays unplanned, as before p6i0.
- A late check that matches prints one WARN per device and load:
  `[LOAD-PLAN] late check on device N: compute term equal (X MiB), early reservation stands`. A pass that printed
  nothing could not be told from a check that never ran.
- The state term is recorded in the same ledger under its own name, never added to c(P), so the late check still
  compares compute with compute. At the admitted stage each device whose state was reserved records the probe's state,
  the value the reservation holds (`ggml_backend_sycl_load_record_state_term`). The state's own reservation decides, not
  the compute term's: a state reserved beside a declined compute term is real RUNTIME memory the backend holds a term
  for, so it is recorded and late-checked like any other. The late check compares the late measure's state with it under
  the same rule (`ggml_backend_sycl_load_late_check_state`): larger refuses the load as `term state in zone RUNTIME`,
  smaller is admitted with the shrink WARN, and equal WARNs `late state check on device N: state term equal`. That
  catches a state that moves at the dev_layer sync, which can retier recurrent layers to the CPU. A late state with no
  record WARNs `late state check on device N: no state term was recorded`, because that state is allocated in RUNTIME
  unplanned. A device whose late state is zero is not asked, so a state that leaves a device entirely gives no shrink
  WARN. The loader prints `state term on device N` on its own line beside the compute-slot line.

**A load with no plan at a stage.** A stage measures only when the backend has a plan staged for it:
`llama_load_measure_run` asks `ggml_backend_sycl_measure_plan_staged`, which reads the install's own lookup, before it
builds the plan override, and a stage with none is unsupported, not refused. Three loads stage no probe plan. A model
built in memory with `llama_model_init_from_user` has an empty `weights_map`, and its weights exist only after
`create_tensor`, so the early pass has nothing to plan. A `no_alloc` load skips the early pass. A load with the VRAM
arena off stages an explicit no-plan row, which is no plan. Their probe is skipped with a WARN, so no compute or state
term is reserved and the admitted stage does not run. The late plan still places the in-memory model's weights, from
`ctx_map`, and its late check measures that plan and WARNs that no early compute term was recorded. A `no_alloc` load
stages no late plan and an arena-off load stages another no-plan row, so their late check is skipped with a WARN as
well. For all three the compute buffer is not planned at load.

**Invariant: every RUNTIME-first consumer at context time is named in the reserve.** The real context allocates
some memory in the RUNTIME zone first, after the load and before its compute buffer. Each such consumer needs a planned
term of its own, or it draws down the compute term and a compute chunk lands outside the zone. In the Qwen3.8 B70
trace, the RUNTIME allocations between the KV placement and the compute buffer were the recurrent state (the state
term) and the dense MMQ Q8_1 src1 scratch (`llama.cpp-g6yk`'s term). A new consumer of that kind must add its own term.
`tests/test-sycl-load-measure-source.py` pins the recurrent state at every hop, from `memory_breakdown` in the measure
through the probe reservation and the admitted record to the late check. A mutant that drops it at any hop fails.

**How it is drawn and dropped.**

- The compute buffer's first tier is already the RUNTIME zone, so the term is drawn by the path the buffer takes.
- The ring re-plan counts the term, and the state term, as pending RUNTIME demand, beside the dense scratch, so the
  ring does not take their room. A re-publish while they are live counts them twice, which is conservative.
- Each model owns its own compute and state term per device, keyed by its model slot and slot generation (canonical
  contract 12.4, `llama.cpp-ihk6`). The slot is reserved and its generation minted when the load transaction begins,
  before the reserves run, so a load in flight and the model it commits to have one key and nothing moves at commit.
  The reserve stores only while it holds the open transaction's load-effect lease.
- A device reads the merge: the largest term of the owners on it. A re-measure within one owner replaces that owner's
  term; it does not merge with itself.
- An owner's terms leave only by its own key: the load's rollback, or the slot's release at teardown. Each drop
  republishes the merge, so a model that stays live beside one that unloaded reads its own term again, not the larger
  one that left. There is no whole-table clear and none at the load entry.
- A newer generation of a slot that finds its predecessor's terms still standing removes them on every device, not only
  the one it reserves on, and WARNs once per device
  `[LOAD-PLAN] planned load terms of slot S generation G were still standing on device N`, because those are terms
  that a rollback or a release did not drop. A slot is reserved again only after its release, so an older generation's
  term on any device has no owner left to drop it.
- The `[SCRATCH-STATS] ... compute_buffer=` landing line ends with `planned_compute_term=<MiB>`. That is the positive
  control. A buffer that lands `zone=runtime` beside a nonzero term is the reservation at work. One that lands
  `zone=raw` beside a nonzero term is a reservation that did not hold it.

**The device next-n rows of an MTP head** (`llama.cpp-9gah`). The target context of a model with an MTP head allocates
`h_nextn_dev`, `n_embd_nextn` x (`n_batch` + `n_seq_max`) F32 values, in the RUNTIME zone after both contexts.

- A load that announces the head (`llama_model_params::load_mtp`) and whose compute term counts the draft context (the
  second one, or the only one under `ctx_type_hint`, where the draft model's load charges the rows the target draws)
  plans those bytes too, rounded to the zone's block grain. The batch and the sequence count come from
  `llama_model_params::n_batch_hint` and `n_seq_max_hint`, 0 meaning the context default, with the batch bounded by the
  measure's context size. `llama_h_nextn_dev_rows` is the one row count, read by the plan and by the allocation.
- The RUNTIME requirement adds the term after the state term, and the `Runtime zone raised` line prints it as
  `nextn_dev=`. A load that announces no head plans none.
- While no such buffer exists, the bytes are part of the hold that keeps other requests out of the room, and the ring
  re-plan leaves them. The buffer allocated inside `ggml_backend_sycl_planned_nextn_alloc_scope` draws them, and they are
  held again once it is freed.
- A context created with a larger batch or more sequences than the load was told allocates rows the term does not cover.

**What it costs, and where those bytes used to come from.** The compute buffer used to live raw, outside the arena,
in the external headroom. zhcn D9 found that on the B50 with GPT-OSS, and the B70 logs for Qwen3.8 show the same.
The external headroom is the driver's working memory, and it is kept whole and disjoint from this term. So the bytes
the buffer used to borrow now come out of the weight zone, which can tier weights to host. `llama.cpp-gpdj` is the
recovery path: it measures the driver's working set and sizes the headroom from it.

**Limits.**

- The term is measured at the context and micro-batch the caller tells the load (`n_ctx_hint`, padded like the
  context, and `n_ubatch_hint`), and at `n_ctx_train` and ubatch 512 where it tells none. A load whose model is
  reused for a later context keeps the term of the shape it was loaded for; llama-bench tells a shared load the largest
  context of the instances that reuse it (`bench_shared_load_n_ctx`). Without a named `-ub` the term is measured at 512, and above 512 it under-reserves, which
  is the **default** for a dense model: the auto ladder's cap is `min(n_batch, n_ctx)`, so with the default `n_batch`
  of 2048 a dense model's auto pick climbs to 2048. Mistral 7B Q4_0 measures a 112.0 MiB term at 512 and lands a
  448.0 MB compute buffer at the auto 2048, `zone=runtime`, in RUNTIME slack. Nothing keeps that true where the slack
  is smaller. The ladder's per-rung trial (`try_candidate`) does not consult the reserved RUNTIME room. It loses a rung
  only when the runtime-context transaction is busy or not the published model's, when the probe refuses the rung,
  when the rung would demote KV, when the candidate publish is refused, when the rung's compute buffers fail to
  allocate, when one falls back to host memory, or when the rung would leave the card under the driver headroom (the
  hold-spill fit). A compute buffer that does not fit RUNTIME takes the KV zone next, then raw device memory outside
  the arena, and the trial accepts both. So a dense auto pick above 512 can land `zone=raw`, in the external headroom.
  That is an open finding, not an invariant of this design, tracked as `llama.cpp-nkr8`. MoE models are capped at 512
  by the picker (`llama_auto_ubatch_moe_ceiling`), so their term is the auto pick's.
- Every load-time measure runs at `n_seq_max` 1. The probe, the admitted stage and the late check all build their
  measure context at the caller's context and micro-batch and take every other parameter from the defaults. The next-n
  rows above are the one term sized from the caller's sequence count. So the state term holds one sequence's state, and the late check compares one
  sequence's state with one sequence's state. A context with `-np` above 1 allocates about `n_seq_max` times that
  state, RUNTIME-first and before its compute buffer. The excess takes RUNTIME room from the compute term, and the
  buffer's last chunk can land `zone=raw`. The context constructor names it. Right after its memory exists, it compares
  each SYCL device's state with the planned state term the backend holds (`ggml_backend_sycl_planned_state_term`). The
  state is the memory's bytes for that device's buffer type. When the state is larger, it WARNs
  `[LOAD-PLAN] state term exceeded on device N` with `n_seq_max`, both sizes and the excess. A load that planned no
  state term at all (a model the measure cannot run, a backend without the load procs, or a declined reservation) gets
  its own line instead,
  `[LOAD-PLAN] state term not planned on device N`, which does not blame the one-sequence measure. It never refuses:
  `-np` is a normal user option, and a context the user asked for is placed and warned, never shrunk or refused.
  `tests/test-sycl-load-measure-source.py` pins the WARN and pins that neither the comparison nor its text helper
  refuses. The fix is to give the load's measure the caller's `n_seq_max`, as it has `-c` and `-ub`; the load receives it
  as `n_seq_max_hint`, which the measure does not use yet. It is tracked as `llama.cpp-0zyy`. The state is summed per buffer type, so a type holding several buffers can round up by
  one grain per extra buffer beyond the term.
- A second model whose term is larger than the live one's raises the RUNTIME requirement. The late zone rebuild is
  refused while the first model holds allocations, so that load reaches the abort in
  `compute_and_store_plan_for_inventory`. `llama.cpp-ouur` refuses it by name instead.
- This is a stepping stone. moua L6 retires two planned RUNTIME terms into the `FIRST_CONTEXT` head slot in the
  shared zone: the compute term and the recurrent-state term, which the RUNTIME requirement adds after it. Then only
  the bodies of `ggml_backend_sycl_load_reserve_compute_term` and `ggml_backend_sycl_load_reserve_state_term` change.

### Known limits (load-bearing — read before changing any of this)

1. **The ONEDNN scratchpad's two halves are both what the ops ask for, in f16.**
   The formula is `onednn_reorder + onednn_pp_src1_bytes_per_token × n_ubatch`
   (`unified_cache_plan_onednn_pp_pair`, pure arithmetic in
   `zone_onednn_pp_pair_plan`, test-zone-sizing Case 14m):

   - **The weights half is exact.** It is the f16 reorder buffer, and the size
     matches what the consumers request to the byte.
   - **The activations half is the micro-batch times the widest per-token figure** (a row, times the weight's
     `rows_per_token`). The real
     buffer is `src1 columns × K × sizeof(f16)` (both callers of
     `acquire_onednn_pp_scratch`), so the plan is `n_ubatch` rows of the widest
     f16 row of the weights the scratch takes, at the micro-batch the Graph
     floor sharing the zone is sized at (the context shape the load is told,
     else the planning micro-batch). Pair and floor are then sized for one shape
     at one zone ensure. The explicit micro-batch's publish of the dense
     RUNTIME scratch does not re-plan the pair: that micro-batch is the
     context's (`n_ubatch_context`, capped at `n_ctx`), the one the Graph shape
     already takes when the load is told the context, so the pair is planned at
     it before the entry ensure and a re-publish would write the same value.
     A context that later runs a wider micro-batch than the load planned cannot
     grow the zone. The admission (`zone_onednn_pp_scratch_planned`, which the
     op arm, `acquire_onednn_pp_scratch` and the graph-entry walk all ask)
     supplies an op only when its own pair fits the pair bound AND, whenever
     the planned pair itself fits the bound, its per-half maximum with the
     planned pair fits too. A planned (60, 40) MB pair at a 100 MB bound admits
     (6.2, 40) and refuses (0.1, 80), which fits the bound alone. A refused op
     draws the planned dequant buffers, which the walk sizes for it at graph
     entry. An admitted op is reserved (`zone_onednn_scratch_reserve_target`)
     at the per-component maximum of the planned, held and requested pairs,
     which never shrinks a half, so the held pair is not replaced inside a
     graph (test-zone-sizing Case 14n), except in the cases below. With a
     stored plan whose halves do not fit the pair bound the request alone is
     the rule; that is not a state the arena builds from a consistent plan,
     since it floors the zone at the bare plan. There, with no planned pair
     stored, against a pair held from an earlier stored plan of a zone that
     was kept, or when two admitted ops exceed the plan in different halves
     of a zone with slack above the plan, the target falls back to the
     held-and-requested merge and then to the request as asked, which
     replaces the held pair. The kept-zone case: a context holds (60, 40); a
     draft model's plan (100, 10) is kept because its bare plan is larger, so
     the bound becomes 110; its op (100, 10) is admitted, but
     max(held, planned) is (100, 40) = 140, so it is reserved as asked. From
     then on the holding context's own (60, 40) ops merge with the kept pair
     to (100, 40) = 140, exceed the bound of 110 and are refused at
     admission; on the routes that draw them they draw the f16 dequant
     buffers, which the graph-entry walk grows in the RUNTIME zone past their
     plan (pair-eligible weights get no dequant plan), and a graph is refused
     if RUNTIME cannot hold that growth.

   Until 2026-11-20 this half was `onednn_eligible`, the largest eligible weight
   *as stored*: a placeholder with no relation to a micro-batch. It covered
   Mistral at `-p 512` (31.5 MB against the 14.0 MB measured) and under-planned
   Qwen3.8 at `-ub 2048` (31.9 MB against the 40.0 MB the ops ask). Once the
   Graph floor followed the real context shape, the zone was exactly pair +
   floor, the pair bound was the plan, the ops' per-component maximum (60, 40)
   did not fit it, and `zone_onednn_scratch_reserve_target` replaced the held
   pair on nearly every op; the event-deferred releases of the superseded
   blocks filled the zone inside one graph (pp2048 373.81 → 241 t/s,
   `llama.cpp-hv5c`). The admission then still let through any op whose own
   pair fit the bound, so an op above a planned half replaced the held pair
   the same way; since 2026-11-20 it is refused unless it merges with the
   planned pair (`llama.cpp-w7sa`). **Do not substitute `onednn_reorder` for this half either**:
   it would over-provision ~78% on Mistral and push models past the floor.

   This replaces the earlier defect (`llama.cpp-2wgg`, fixed): the weights half
   used to read `onednn_eligible`, sizing a dequantized buffer from a quantized
   byte count. Mistral 7B Q4_0 planned **63.0 MB against a measured 126.0 MB
   peak** — exactly 2.00× under — and only the 256 MB floor kept it working.
   The classifier was picking the right tensor throughout; the multiplier
   applied to it ignored format expansion.

   **Three ratios were in play in the original report and they are not the same
   quantity.** If you find them quoted elsewhere, keep them apart: the *expansion*
   is 3.5556× (Q4_0's 4.5 bits/weight → f16's 16); the *sizing error* was 2.00×
   (126.0 / 63.0, weights and activations being live simultaneously — an earlier
   ~1.78× figure compared a single 112.x MB request against the plan and
   understated it); and *how much the floor can hide* is `256 MB / planned`, so
   it is model-dependent rather than a fixed factor.

   **The floor is no longer masking a known defect, but it is still a floor.**
   By the formula Mistral plans 126.0 MB at `n_ubatch=512` (112.0 + 28672 B/token
   × 512 = 14.0), its measured peak, still under 256 MB, so `underestimate_count`
   remains an insensitive instrument for this path on that model. Compare
   planned-vs-observed in the logs — `[SYCL-PLAN] oneDNN scratchpad` against
   `[UNIFIED-CACHE] Runtime breakdown … ONEDNN_ZONE` — rather than reading the
   counter. Reproduce with:

   ```bash
   ONEAPI_DEVICE_SELECTOR=level_zero:1 GGML_SYCL_DEBUG=1 GGML_SYCL_ARENA_PP_PROFILE=1 \
     ./build/bin/llama-bench -m …/mistral-7b-v0.1.Q4_0.gguf -p 512 -n 0 -r 1 -v
   ```

   `GGML_SYCL_ARENA_PP_PROFILE=1` adds `[ARENA-PP-ONEDNN] … reserve_req_mb=W/A`,
   the summed weights/activations requests — the only log that reports what was
   actually asked for.
2. **GPT-OSS never enters `reserve_onednn_scratch`** (observations = 0 on every
   run, including prompt processing) — its MoE work goes through a separate
   PP-MoE oneDNN ring. The grow path and its counters are exercised only by dense
   models, so a clean GPT-OSS run is not evidence the oneDNN predicate is right.
3. **`llama-bench` needs `-v`.** It installs a null log callback, so every
   `GGML_LOG_INFO` — all `[SYCL-PLAN]`, `[VRAM-ARENA]`, `[HOST-ARENA]` and
   `[MOE-LAYOUT]` lines — is silently discarded without it. An empty capture is
   indistinguishable from "the zone did not change"; this voided captures
   repeatedly while the work was being measured.
4. **`-p 0 -n 4` yields observations = 0 on every model and card.** A capture
   without prompt processing cannot detect an under-estimate at all. Use it for
   zone figures, never for coverage.

## See also

- [`docs/design/sycl-canonical-memory-architecture.md`](../design/sycl-canonical-memory-architecture.md)
  — enforceable contract: allocator allowlist, pointer-resolution allowlist,
  dispatch router, migration inventory.
- Source: `ggml/src/ggml-sycl/unified-cache.hpp` (allocator + planner types),
  `ggml/src/ggml-sycl/mem-handle.hpp` (handle kinds, resolution, lease
  semantics — the header comments are the primary spec).
- `ggml/src/ggml-sycl/zone-sizing.hpp` — the path-scoped sizing predicates,
  their threshold, and the `zone_*` / `zone_sizing_*` naming contract.
- `docs/plans/2026-07-25-zone-sizing-findings.md` — the measurements every byte
  figure in "Path-scoped zone sizing" above is quoted from (Tasks 1 and 8).
- `docs/plans/2026-07-25-sycl-path-scoped-zone-sizing.md` — the plan those tasks
  belong to; read its Amendments 1 and 2 first, as they supersede the body.
