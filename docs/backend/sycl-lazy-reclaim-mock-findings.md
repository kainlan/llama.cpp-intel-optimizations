# Host-only mock unified_cache for the lazy-reclaim cases: findings

Measured on 2026-11-28 on production code at master `9f4b7c0e3`, with the probe `tests/test-sycl-lazy-reclaim-mock.cpp`
added, registered as `test-sycl-lazy-reclaim-mock` (labels `sycl;hostonly;tdd`, `ONEAPI_DEVICE_SELECTOR=opencl:cpu`).
The probe is a real `unified_cache` on the OpenCL CPU device, made the way `tests/test-sycl-zone-exact-alloc.cpp` makes
it: a 320 MiB budget, 1 MiB compute and runtime arenas, `unified_cache_register_for_queue(0, q)` on a `cpu_selector_v`
queue. Nothing in it touches a GPU. Line numbers in production files are at `9f4b7c0e3`; line numbers in the probe are
at `99ac7f5c5`, its last change, a comment only: the logs quoted here were taken at `9a2acf0fa`. `uc` is
`ggml/src/ggml-sycl/unified-cache.cpp` and `uh` is `ggml/src/ggml-sycl/unified-cache.hpp`. A statement that comes from
reading code, not from a printed line, cites the line; an argument built from code also says "from reading".

Run commands, after `source /opt/intel/oneapi/setvars.sh --force`. The output blocks in Q1-Q7 are from the direct run
(the third command; the probe line-buffers its own stdout, tests/test-sycl-lazy-reclaim-mock.cpp:528); the lifetime
lines quoted in Q7 are from the fourth:
```bash
./scripts/sycl-build.sh test-sycl-lazy-reclaim-mock
ctest --test-dir build -R '^test-sycl-lazy-reclaim-mock$' -j 1 -V
ONEAPI_DEVICE_SELECTOR=opencl:cpu timeout 120 ./build/bin/test-sycl-lazy-reclaim-mock
GGML_SYCL_UNIFIED_ALLOC_LIFETIME_TRACE=1 ONEAPI_DEVICE_SELECTOR=opencl:cpu timeout 120 ./build/bin/test-sycl-lazy-reclaim-mock
```

## Verdict

The mock works. It reaches an active arena (Q1), stages an expert into the WEIGHT zone (Q2), holds the retired entry
while an event-bound lease is alive on an incomplete host_task event and finalizes it once the lease drops (Q3), and
gives the room back in the pass that finalizes it, with no further drain, once the retained store has dropped the
stage's own copy record (Q4). The retired-entry reclaim cases belong in this binary. Read "Where the mock differs from
a GPU run" before writing one: a stage into a full WEIGHT zone takes a raw device allocation unless the raw gate is
closed (Q7), and the backend reports no device in this process (item 5 of that section).

The host-fallback probe also found a defect in production code: with the source's owner still live, the pinned pool
handed out a registered host-pinned source's block after a host-fallback entry published in place over it was released;
from reading, that release frees the source's block (Q7, second source).

Since 2026-11-29 the host fallback copies every source into a pinned block the entry owns and publishes none in place;
the defect and the run-last rule below are history.

## The zone-exact test

`ctest --test-dir build -R '^test-sycl-zone-exact-alloc$' -V` was run once. It printed `all ok`, not `VOID`:
```
270: mock: arena 335544320 bytes, WEIGHT capacity 233832448, available 233832448
270: test-sycl-zone-exact-alloc: all ok
1/1 Test #270: test-sycl-zone-exact-alloc .......   Passed    1.03 sec
```

## Answers

**Q1. Does `make_mock` reach an active arena on opencl:cpu, or exit 77?** It reaches one. The probe printed:
```
[VRAM-ARENA] Reserved single chunk: 320.0 MB (scratch=16.0, runtime=1.0, oneDNN=80.0, shared KV+weight=223.0 MB)
mock: arena 335544320 bytes, WEIGHT capacity 233832448, available 233832448
```
It exits 0, not 77.

**Q2. Which branch of `direct_stage_expert` places the expert?** The zone branch. The probe printed:
```
  staged ptr=0x7f2247e00000 in_arena=1 zone_available 233832448 -> 233766912 raw_device_allocations=0
```
`vram_owns(ptr)` is true, the WEIGHT zone lost exactly the 65536 bytes staged, and no raw device allocation was counted
(`unified_cache_ext_alloc_count_for_testing`). From reading: a block in the arena with no raw allocation comes from
`unified_cache_zone_allocate_owner` at uc:10372-10382, so `direct_alloc_owner` holds a zone-exact owner; the
`unified_allocate_owner` branch is uc:10383-10403; the lines near uc 10000-10050 are `direct_stage_weight`'s copy of
these two branches (uc:10023-10032 and uc:10033-10051), not `direct_stage_expert`'s; and either branch stores its owner
in `entry.direct_alloc_owner` (uc:10705), so a reclaim that drops the owner reaches the zone through the owner's
release.

**Q3. Does retire, pass, open, drain, pass hold the entry and then finalize it?** Yes. The probe printed, in order:
```
  retire under a lease on an incomplete event: status=3 pending=1
  pass under the incomplete event: pending=1 zone_available=233766912
  event complete, lease drained, before a pass: pending=1 zone_available=233766912
  after one pass, no drain: pending=0 zone_available=233832448
```
From reading, `status=3` is `expert_retire_status::DEFERRED` (uh:4156). From reading, what holds the entry is its lease
count: the stage raises the entry's `in_use_count` when it hands out the lease (uc:10725), the probe passes that lease
to `retain_handles_until_event` (tests/test-sycl-lazy-reclaim-mock.cpp:263), and `finalize_retired_entries_locked`
(uc:17129-17213, reached from uc:17255) skips an entry whose count is not 0 (uc:17157); the walk never reads the gate's
event itself. The retired-key set stayed consistent: the probe checks `test_retired_index_consistent`
(tests/test-sycl-lazy-reclaim-mock.cpp:276 and :300), and the run printed `all ok`. Once the gate opened and
`drain_retained_handles(true)` dropped the lease (tests/test-sycl-lazy-reclaim-mock.cpp:280), the next pass finalized
the entry.

**Q4. Does the room come back in the same pass, or only after `drain_retained_handles`?** In the same pass that
finalizes the entry. Draining the lease alone gives nothing back: after the drain and before the pass, `pending=1` and
`zone_available=233766912`, and the probe asserts both figures there (tests/test-sycl-lazy-reclaim-mock.cpp:285-289).
From reading, no background thread calls the deferred-free walk in this process: the retained store's drain worker only
waits on a record's event and drops its handles (`retained_handle_drain_loop`,
ggml/src/ggml-sycl/mem-handle.cpp:284-389); the stage's lease is made by `from_weight_lease_locked` (uc:10728), which
delegates to `from_weight_lease_snapshot` (mem-handle.cpp:632) and takes an arena chunk lease there (it sets
`chunk_source_` to 2, mem-handle.cpp:714-725), so the lease's release lowers the entry's `in_use_count` and then the
chunk's lease counts through `arena_release_chunk_lease` (mem-handle.cpp:1460-1491, uc:32752-32768), counters only,
freeing nothing; the watchdog thread (`watchdog_thread_fn`, ggml/src/ggml-sycl/common.cpp:744) makes no cache call; and
the prefetch worker starts only on a `queue_layer_prefetch` call (uc:14577-14578), which the probe never makes. The walk
also runs at shutdown (`~unified_cache` calls `shutdown_resources` at uc:8450, which calls
`process_deferred_frees_public` at uc:8747), after the last case. Between the drain and the two reads before the pass
the main thread calls only `drain_retained_handles`, `retired_pending_count_for_test` and `zone_available`
(tests/test-sycl-lazy-reclaim-mock.cpp:280-289). The one pass then printed `pending=0 zone_available=233832448`, the
figure before the stage, and the probe asserts both figures right after that pass, before any drain
(tests/test-sycl-lazy-reclaim-mock.cpp:294-298). The case's teardown then drained the store and printed `settled:
pending=0 zone_available=233832448 graph-retained handles=0` (tests/test-sycl-lazy-reclaim-mock.cpp:219-223). From
reading, the room came back in one pass because the stage's write event, the event it returns (uc:10706, uc:10753), had
already completed: the probe waits on it before the retire (tests/test-sycl-lazy-reclaim-mock.cpp:252). In that pass,
the finalize calls `release_entry_allocation_locked` (uc:16851), which queues the owner with its write event (uc:16874);
the deferred walk in the same `process_deferred_frees_locked` call finds the event complete (uc:17266-17267) and drops
the queued owner, and the owner's release returns the block to the zone. Also from reading (the probe does not print
which branch ran): the queued entry is `managed`, not `zone_managed` (uc:16996-17000), and its pointer is in the arena,
so the walk takes the `is_arena` branch (uc:17280-17282), and the owner drops when `vector_compact_visit` destroys the
entry, not in the `entry.managed` branch at uc:17283-17286. The output shows the room back before the pass returns.
That also needed the stage's own copy record gone, and the probe's drain before the pass had dropped it: with no
`fill_fn`, `direct_stage_expert` fills through `mem_copy_async`, which keeps its destination handle, a copy of the
entry's owner, in the retained store until the copy's event, and the deferred-free pass does not drain that store. A
case that stages, waits for the fill, retires and runs one pass with no drain reads the WEIGHT zone one expert short
until the store's drain worker has run (the revivable-keep case before its stage helper drained: `keep: the pass did
not give the room back (got 233766912, want 233832448)`). So a reclaim that releases an owner can retry with no drain
between the two only once that record is gone; `reclaim_weight_entries` drains the store itself before its walk.

**Q5. Can the mock share a process with test-sycl-retained-reap?** From reading (no output decides this): they must not
share a process, and the mock is its own executable.
- retained-reap (tests/test-sycl-retained-reap.cpp) calls no `unified_cache` API at all (its owners come from
  `allocation_owner_test_create`, line 99), and its cases assert process-wide retained-store figures
  (`graph_retained_handle_count`, line 336; `retained_reap_backstop_incomplete`, line 497) and hold the store's single
  drain worker at test points (`retained_drain_test_hold`, line 158).
- The mock publishes its own records into that same process-wide store: the probe's lease goes through
  `retain_handles_until_event` (tests/test-sycl-lazy-reclaim-mock.cpp:263), and it drains the store with
  `drain_retained_handles` to settle each case (line 60). A mock case in that process would add records the worker is
  held on and drain records a retained-reap case is counting.
- retained-reap's strict cases re-run the binary through `popen` (`test_strict_aborts`,
  tests/test-sycl-retained-reap.cpp:642-644) with `GGML_SYCL_STRICT_LEASES=1`; each child would rebuild a 320 MiB arena
  and a host pool.

The retired-entry reclaim cases live in `test-sycl-lazy-reclaim-mock`. It copies only retained-reap's `gate`, renamed
`event_gate` (tests/test-sycl-lazy-reclaim-mock.cpp:67-91, from tests/test-sycl-retained-reap.cpp:121-147).

**Q6. What does the process print at shutdown?** The direct run, with line-buffered output, printed:
```
end: WEIGHT available 233832448 (start 233832448), retired pending 0, graph-retained handles 0
[VRAM-ARENA] Destroyed 1 chunk(s), released 320.0 MB
[SYCL] Pinned chunk pool destroyed, released 1 chunks
shutdown: returned 1, state clean 1, census ok 1: caches 0, active arenas 0, live arena chunks 0, shared-context queues 0
test-sycl-lazy-reclaim-mock: all ok
```
`shutdown_unified_cache()` returns true, `unified_cache_shutdown_state_clean()` is true, and the census
(`unified_cache_shutdown_owner_census_for_test`) counts no cache, active arena, live arena chunk or shared-context
queue. From reading, the census has no owner counter: it fills four counts, the four printed (uc:26395-26412). Also from
reading: `shutdown: returned 1` is what shows no owner outside the cache's own backing was live, because
`shutdown_unified_cache` refuses while any such allocation control survives (uc:26761-26764, "shutdown refused before
cache teardown: live external allocation control"), and `unified_cache_shutdown_state_clean` checks a snapshot of the
runtime allocation owners (uc:26372-26389). From reading, every owner gets an allocation control (uc:22364-22367), so
that covers the raw device owner of the full-zone case and the host-pinned owners of the host-fallback case. The probe
line-buffers its stdout (tests/test-sycl-lazy-reclaim-mock.cpp:528), and the `ctest -V` log prints these lines in the
same order; across the whole run the two logs differ only in the host budget figures, the addresses, and where the
`[SYCL] Watchdog started` line falls (a diff of the two, with ctest's `271: ` prefix and header lines removed).

**Q7. With the WEIGHT zone full, does `direct_stage_expert` take the host fallback?** Not by itself: it takes a raw
device allocation outside the arena. With the raw gate closed, it does. Two cases show both.

*Raw gate open.* The probe filled the zone with one zone-exact owner and printed:
```
  fill: 1 owners, zone_available=0
[RAW-GATE] device 0: arena 320.0 MB + raw outside the arena 0.0 MB + outside this process's accounting 0.0 MB + request 0.1 MB vs device 252839.4 MB
  staged ok=1 ptr=0x7f22c8400000 vram_owns=0 host_zones_configured=0 raw_device_allocations=1 entry_location=0 lease_on_device=1
  retire with no lease: status=2 pending=0
```
The raw gate's line compares the request with a 252839.4 MB device, the host's memory, and the stage made one raw device
allocation outside the arena (`vram_owns=0`); from reading, `entry_location=0` is `cache_location::DEVICE` (uh:4068).
From reading, the zone miss falls to the `unified_allocate_owner` branch (uc:10383-10403), which runs because the mock
has no placement plan (`coherent_cache_placement_plan_owner(this)->entries.empty()`, uc:10383); with a placement plan
the zone miss is refused by name instead (uc:10409-10430).

*Raw gate closed.* `unified_cache_test_set_raw_gate_device_total(0, cache->arena_total_size())`, an existing
private-testing seam, makes the raw gates read the arena's size as the whole device: the refused line below reads
`device 320.0 MB`. The probe sets it in a guard object (`raw_gate_closed`,
tests/test-sycl-lazy-reclaim-mock.cpp:353-362) whose destructor sets it back to 0, the driver's figure (uh:10904), on
every path out of the case. From reading, the branch the fallback then takes depends on the tier the registry gives the
source (`host_registration_tier`, uc:12787-12797: `query_location`, then the row that contains the pointer, read at
uc:10450), so the case stages two sources. It printed (from reading, `tier` 1 is HOST_PINNED and 2 UNREGISTERED, uh:8504
and uh:8507; `entry_location` 1 is `cache_location::HOST_PINNED`, uh:4069; `status=2` is WITHDRAWN, uh:4155):
```
  control host-pinned request before any stage: ptr=0x7f21c7e0e040 error=0
  source malloc_host: ptr=0x7f2310970000 tier=2 registry_row=(nil)+0
[RAW-GATE] device 0: a raw request from unified-cache.cpp:10384 of 0.1 MB needs device memory outside the arena and 0.0 MB fits there (device 320.0 MB - arena 320.0 MB - raw outside the arena 0.0 MB - outside this process's accounting 0.0 MB); refused
[DIRECT-STAGE] WEIGHT zone full (65536 bytes) — host arena fallback
  staged ok=1 ptr=0x7f21c7e1e040 in_place=0 vram_owns=0 raw_device_allocations=0 entry_location=1 staged_tier=1 staged_registry_row=0x7f21c7e1e040+65536 in_use=2 lease_on_device=0
  retire with no lease: status=2 pending=0; one pass: pending=0 published=0; source tier after=2 registry_row=(nil)+0
  source registered host-pinned: ptr=0x7f21c7dfe040 tier=1 registry_row=0x7f21c7dfe040+65536
[RAW-GATE] device 0: a raw request from unified-cache.cpp:10384 of 0.1 MB needs device memory outside the arena and 0.0 MB fits there (device 320.0 MB - arena 320.0 MB - raw outside the arena 0.0 MB - outside this process's accounting 0.0 MB); refused
[DIRECT-STAGE] WEIGHT zone full (65536 bytes) — host arena fallback
  staged ok=1 ptr=0x7f21c7dfe040 in_place=1 vram_owns=0 raw_device_allocations=0 entry_location=1 staged_tier=1 staged_registry_row=0x7f21c7dfe040+65536 in_use=2 lease_on_device=0
  retire with no lease: status=2 pending=0; one pass: pending=0 published=0; source tier after=1 registry_row=0x7f21c7dfe040+65536
  owner request after the in-place release, source owner live: ptr=(nil) error=4 miss=none
  pinned pool asked for the source's size, source owner live: ptr=0x7f21c7dfe040 is_source_block=1
```
- The raw gate refused (the `[RAW-GATE] ... refused` line), no raw device allocation was counted, and the stage reached
  the host fallback (the `[DIRECT-STAGE] ... host arena fallback` line; from reading, that branch starts at uc:10432).
- A `sycl::malloc_host` source is UNREGISTERED (`tier=2`), and the entry points at a new 65536-byte host-pinned
  allocation, not at the source (`in_place=0`): from reading, the pinned-copy branch (uc:10463-10488). The probe asserts
  that this source was copied (`staged.ptr != src`, tests/test-sycl-lazy-reclaim-mock.cpp:415-417). A run with
  `GGML_SYCL_UNIFIED_ALLOC_LIFETIME_TRACE=1` shows that allocation made at the stage (`alloc id=22 ... tier=host_pinned
  ... cohort=direct_stage_expert_host`) and released before the retire line prints (`release-begin ... id=22`). That the
  entry holds its owner is from reading (uc:10534). The retire line is printed after the pass with no drain before it
  (tests/test-sycl-lazy-reclaim-mock.cpp:421-433). The trace's `release-begin ... id=22` line carries the same thread id
  as the release of `id=17`, the case's zone fill, which the `zone_fill` destructor releases on the main thread
  (tests/test-sycl-lazy-reclaim-mock.cpp:195-199); the releases of `id=3` and `id=12` carry another thread's id. So the
  main thread released it inside the retire or the pass, not the retained store's drain worker. From reading: the
  retire's finalize queues the owner behind a barrier event (uc:16875) in `deferred_frees_` (pushed at uc:16986), not in
  the retained store, and the pass's deferred walk drops it once that event is complete (uc:17266, the `entry.managed`
  branch at uc:17283-17286, since the block is outside the arena).
- A source the registry holds as HOST_PINNED (the probe allocates it with `unified_allocate_owner`, `must_host_pinned`
  and `use_pinned_pool`, tests/test-sycl-lazy-reclaim-mock.cpp:452-462) takes the in-place branch: the entry points at
  the source itself (`in_place=1`), and the trace prints no allocation for it. That the entry holds no owner is from
  reading: uc:10457-10462 assign none, and uc:10534 stores the empty `host_alloc_owner`. No output shows it: from
  reading, the accessor that reads an entry's owner, `test_expert_host_entry_state`, looks up the key `{MOE_EXPERT, key,
  -1, -1}` (uc:17819), while a direct-stage key carries `expert_id = -1000 - layout` (uc:9796-9801), so it does not find
  this entry.
- `has_write_event` is not printed. From reading, both branches set it false (uc:10536), so the release queues the
  owner, if there is one, behind a barrier event rather than a write event.
- A retire with no lease withdraws and finalizes either entry inside the retire call (from reading: uc:11650; the
  printed `pending=0` comes before any pass). The probe asserts the entry was published before the retire, and after it
  the status WITHDRAWN and that the entry is gone (tests/test-sycl-lazy-reclaim-mock.cpp:414 and :434-437; the full-zone
  case at :333 and :343-345). From reading, the pass that follows has no retired entry left to finalize (its finalize
  call, uc:17255); only its deferred walk (uc:17266) can release that entry's queued owner, if it has one.

**Defect found: after the in-place entry is released, the pinned pool hands out the source's block while the source's
owner is live.** After the in-place entry was retired and finalized, with the source's owner still live and its registry
row still present (`source tier after=1 registry_row=0x7f21c7dfe040+65536`), the pinned pool handed the source's own
block to a new request (`is_source_block=1`). The same owner request that the control was served by before any stage now
fails with `error=4` (from reading, METADATA_PUBLICATION_FAILED, uh:9031-9035). No line shows the address that request
was given: the probe prints a null pointer and the trace prints nothing for a failed allocation. From reading: with no
host zones, a null pointer writes `ZONES_NOT_CONFIGURED` (uc:21703-21707), so `miss=none` says the pool returned a
pointer if the request reached uc:21706; the probe starts `miss` at NONE (tests/test-sycl-lazy-reclaim-mock.cpp:493), so
the line alone does not show that it did. Also from reading: `runtime_registry_claim_ptr_locked` refuses an address that
holds a live row (uc:2762-2769, called at uc:21811); `unified_free_record` gives the block back to the pool
(uc:21836-21838, then uc:20779-20783); and because the owner's metadata was already published, the failure maps to
METADATA_PUBLICATION_FAILED (uc:22403-22408). The output supports one inference: the trace shows the source (id=18) and
the held control (id=19) as the only 65536-byte host-pinned rows it printed as allocated and not yet released (it does
not print every allocation: id=1 is released at shutdown with no alloc line), so a refused publication means the pool
handed out the source's address. The cause, from reading: the in-place entry has no owner and is not marked
`non_owning_external_host` (uc:16857 checks it; the entry built at uc:10517-10536 does not set it), so
`release_entry_allocation_locked` reaches the host branch (uc:16880-16885) and calls `host_pool_free` on the source's
block (`host_zone_free(WEIGHT, ...)` when host zones are configured). For a retire with no lease this runs inside the
retire call, as above. From reading, production reaches the in-place branch only on a cache with no placement plan
(uc:10409-10430) whose raw device allocation also fails (uc:10383-10403), and only for a source the registry holds as
HOST_PINNED (uc:10457). The probe records this and asserts neither answer
(tests/test-sycl-lazy-reclaim-mock.cpp:488-490), so that a fix can turn the line into a check. Until it is fixed, the
host-fallback case runs last in the binary, and `run_case` fails any case run after it
(tests/test-sycl-lazy-reclaim-mock.cpp:212-217 and :546-548): from reading the case's cleanup
(tests/test-sycl-lazy-reclaim-mock.cpp:502-516), the pinned pool's free list is only consistent because the pool handed
back the source's own block, so a case added after it may run on a corrupted pool.

## Where the mock differs from a GPU run

Each item says what kind of case it could mislead.
1. **The device is the OpenCL CPU device.** Its device memory is host memory: the raw gate's line compares a request
   with a 252839.4 MB device, the host's RAM, and the raw allocation succeeded (Q7). A raw device allocation therefore
   succeeds whenever the host has the room. Misleads any case that expects a stage into a full zone to refuse or to fall
   back to the host, and any case about the raw device exit. Close the raw gate with
   `unified_cache_test_set_raw_gate_device_total` in a guard, as the host-fallback case does.
2. **There is no placement plan.** From reading, a zone miss takes the plan-less raw branch (uc:10383) instead of the
   named refusal (uc:10409-10430), and the placement and coherence checks run plan-less. Misleads any case that asserts
   a refusal by name or admission in plan mode: such a case must install a plan, or say that it covers the plan-less
   path only.
3. **The zones are small and grouped.** The startup log shows one 320 MiB chunk: a 1 MiB runtime zone, SCRATCH raised to
   16 MiB, oneDNN clamped to 80 MiB, and `shared KV+weight=223.0 MB`. From reading, SCRATCH starts at the compute
   arena's 1 MiB (uc:7955) and is raised when it is below a floor (uc:8002, uc:8021); oneDNN starts at 256 MiB (uc:8060)
   and is capped at a quarter of the available budget here (uc:8097-8111; the cap is the larger of that quarter and the
   plan's bare oneDNN pair); and KV and WEIGHT share one allocator (uc:30665). Misleads a per-allocator-group reclaim
   case that assumes KV and WEIGHT are separate, and any figure sized from a GPU arena.
4. **There are no host zones, but there is a pinned chunk pool.** The output shows `host_zones_configured=0`, and the
   first stage commits a 2 GiB pinned runtime chunk (`[SYCL] Allocated pinned runtime chunk 1 (size=2048.0 MB ...`).
   From reading, a host-resident release then goes to `host_pool_free`, not `host_zone_free` (uc:16880-16885). Misleads
   a case about a host-zone miss or about how the host WEIGHT zone is accounted.
5. **The backend reports no device.** `ggml_sycl_init` prints `SYCL: failed to initialize: ggml_sycl_init`, which, from
   reading, it prints only when its device count is 0 (ggml-sycl.cpp:39458-39459), and, from reading, every queue
   resolves to device 0 through the dpct fallback (uc:19102-19123). Misleads a multi-device or second-device case, and
   any path that reads the backend's device information (capabilities, free memory) or iterates over the device count.
6. **Graph compute is never active**: nothing in the test sets it, and from reading `process_deferred_frees_public`
   returns early only while it is (uc:17241). Misleads a case about the guard that skips the deferred-free walk while a
   graph executes: the mock cannot show the guarded behaviour.
7. **The test queue has no profiling**: it is made from `cpu_selector_v` with no property list
   (tests/test-sycl-lazy-reclaim-mock.cpp:531). Misleads a case about the fail-closed reclaim on a profiling run, or
   about what the synchronize's boundary observes there: such a case needs a queue made with profiling enabled.
8. **Events are CPU events.** The lease event comes from the `event_gate`'s host_task
   (tests/test-sycl-lazy-reclaim-mock.cpp:73). An owner-backed retire's free waits on its entry's last write, or, when
   the entry records no write, on a barrier on the cache's queues (`submit_barrier_all()`; at `9f4b7c0e3` every
   owner-backed or legacy free with no recorded write took that barrier, uc:16978 and uc:16952, while a host-resident
   or owner-less arena entry was returned at once). The writes and the barriers are submitted on the CPU queue
   (tests/test-sycl-lazy-reclaim-mock.cpp:531); neither is a Level Zero kernel or barrier event. Misleads any "not
   ready yet" case that relies on timing: hold readiness with the `event_gate`, never with time.
9. **The fixture is minimal.** A fake key (model id 4242, tests/test-sycl-lazy-reclaim-mock.cpp:123), AOS F32 layout, a
   plain copy (no fill function, no SoA or reorder fill) and no load transaction. Misleads a case about reviving an
   entry across layouts, SoA expert layouts, or the load-transaction stamp.
10. **The source comes from the test.** A `sycl::malloc_host` source is unregistered; a registered host-pinned source
    also passes the fallback's registered-row checks first. Since 2026-11-29 both are copied into a pinned block the
    entry owns; until then the registered source took another branch (Q7). Neither is a slice of a registered file
    mapping. Misleads a case about the host fallback unless it says which source tier it uses.
11. **`settle()` drains the retained store synchronously** (tests/test-sycl-lazy-reclaim-mock.cpp:59), where, from
    reading, production relies on the background drain worker (`retained_handle_drain_loop`, started at
    ggml/src/ggml-sycl/mem-handle.cpp:392), and on an optional-layout yield also on the synchronous reaper
    `release_retained_referencing`, which drops only records whose event is complete (Other observations). A case that
    reads a figure must not drain between the step it measures and the reading, as Q4 avoids doing; the probe calls
    `settle()` only in the case teardown, `run_case` (tests/test-sycl-lazy-reclaim-mock.cpp:220).

## Other observations

- The whole test runs in about one second.
- A drain that does not wait does nothing. From reading, `drain_retained_handles(false)` returns true at once and never
  touches the store (ggml/src/ggml-sycl/mem-handle.cpp:2480-2486). The store has two release paths: the background drain
  worker (`retained_handle_drain_loop`, mem-handle.cpp:284-389), and `release_retained_referencing`
  (mem-handle.cpp:2592), which takes matching records out of the queue synchronously (mem-handle.cpp:2635) and drops
  those whose event is complete, or every one when the caller passes `RETAINED_REAP_EVENTS_COMPLETE_BY_CALLER`, putting
  the rest back (mem-handle.cpp:2662-2668, :2732-2734, :2745-2760). It does not take a matching record the worker holds:
  it waits until the worker has dropped it, or counts it pending when a query caller finds its event incomplete
  (mem-handle.cpp:2640-2644, :2705-2717). The cache calls it with `RETAINED_REAP_QUERY_EVENT_STATUS` in
  `finish_optional_layout_release` (uc:12612-12617). The probe reaches neither except through
  `drain_retained_handles(true)` (tests/test-sycl-lazy-reclaim-mock.cpp:60, :280 and :480). A later case must not call
  `drain_retained_handles(false)` to flush the store: it flushes nothing. A lazy-reclaim case that needs a retained
  record gone synchronously has that reaper, and must say which of the two paths it relies on; the cache's own call
  never releases a record whose event is still running.

## Adding a case

- Write the case as a function `void(unified_cache *, sycl::queue &)` and call it from `main` through `run_case`, above
  the `host fallback dropped` case, which runs last: it leaves a queued deferred free for the module shutdown's
  pre-census pass, and `main` asserts one reaches it, so a case that runs a deferred-free pass after it fails that
  check.
- Take each key from `next_key()` (line 137), so no case meets another case's published or retired entry; stage with
  `stage_expert` (line 143), take a source from `host_source` (line 153) and fill the zone with `zone_fill` (line 175).
- To reach the host fallback, close the raw gate with a `raw_gate_closed` guard (line 353), and name the source tier the
  case stages from. Use one guard per case and do not nest them: the destructor writes 0, the driver's figure, not the
  value it found, because the seam has no getter (lines 349-352).
- Hold readiness with an `event_gate` (line 67), never with time; put the gate on a second queue when another owner must
  be released while a lease is held.
- Read and assert each figure right after the step it measures, before any drain; `run_case` settles the case and checks
  that it left no pending entry, no WEIGHT bytes and no graph-retained handle behind (lines 212-231).
- A stage's copy keeps the block's owner in the retained store until the store's drain worker drops it after the
  copy's event, and a deferred-free pass does not drain that store (Q4). A case that reads the room a pass gives back
  drains the store with `drain_retained_handles(true)` after the fill's wait and before the step it measures, as
  `stage_a_zone_expert` does; a drain there cannot hide that step's result. A model-scoped reclaim drains it itself.

## Where the cases live

Q1 and Q3 are yes, so the retired-entry reclaim cases are written on this binary, and `mem-handle-eviction` is not their
host. Q4 shows that a reclaim which releases an owner gets the room back synchronously, before its retry. A case that
needs the host fallback, for example one that retires a host-fallback entry, runs on the mock with the raw gate closed
as in Q7, and must name the source tier it stages from; since 2026-11-29 the fallback copies every source into a pinned
block the entry owns, so such a case may run anywhere above the last case.
