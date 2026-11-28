# Host-only mock unified_cache for the lazy-reclaim cases: findings

Measured on 2026-11-28 at master `9f4b7c0e3` with the probe `tests/test-sycl-lazy-reclaim-mock.cpp`, registered as
`test-sycl-lazy-reclaim-mock` (labels `sycl;hostonly;tdd`, `ONEAPI_DEVICE_SELECTOR=opencl:cpu`). The probe is a real
`unified_cache` on the OpenCL CPU device, made the way `tests/test-sycl-zone-exact-alloc.cpp` makes it: a 320 MiB
budget, 1 MiB compute and runtime arenas, `unified_cache_register_for_queue(0, q)` on a `cpu_selector_v` queue. Nothing
in it touches a GPU. Line numbers below are at `9f4b7c0e3`. `uc` is `ggml/src/ggml-sycl/unified-cache.cpp`. An answer
that comes from reading code, not from a printed line, says so.

Run commands:
```bash
./scripts/sycl-build.sh test-sycl-lazy-reclaim-mock
ctest --test-dir build -R '^test-sycl-lazy-reclaim-mock$' -V
```

## Verdict

The mock works. It reaches an active arena (Q1), stages an expert into the WEIGHT zone (Q2), holds the retired entry
while an event-bound lease is alive on an incomplete host_task event and finalizes it once the lease drops (Q3), and
gives the room back in the pass that finalizes it, with no further drain (Q4). The retired-entry reclaim cases belong
in this binary. Read "Where the mock differs from a GPU run" before writing one: a stage into a full WEIGHT zone takes a
raw device allocation unless the raw gate is closed (Q7), and the backend's device list is empty in this process.

The host-fallback probe also found a defect in production code: a host-fallback entry published in place over a
registered host-pinned source gives the source's block back to the pinned pool when it is released, while the source's
owner still holds it (Q7, second source).

## The zone-exact test

`ctest --test-dir build -R '^test-sycl-zone-exact-alloc$' -V` was run once. It printed `all ok`, not `VOID`:
```
mock: arena 335544320 bytes, WEIGHT capacity 233832448, available 233832448
test-sycl-zone-exact-alloc: all ok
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
  staged ptr=0x750c56800000 in_arena=1 zone_available 233832448 -> 233766912 raw_device_allocations=0
```
`vram_owns(ptr)` is true, the WEIGHT zone lost exactly the 65536 bytes staged, and no raw device allocation was counted
(`unified_cache_ext_alloc_count_for_testing`). The block comes from `unified_cache_zone_allocate_owner` at
uc:10372-10382, so `direct_alloc_owner` holds a zone-exact owner. The `unified_allocate_owner` branch is uc:10383-10403.
The lines near uc 10000-10050 are `direct_stage_weight`'s copy of these two branches (uc:10023-10032 and
uc:10033-10051), not `direct_stage_expert`'s. Either branch stores its owner in `entry.direct_alloc_owner` (uc:10705),
so a reclaim that drops the owner reaches the zone through the owner's release.

**Q3. Does retire, pass, open, drain, pass hold the entry and then finalize it?** Yes. The probe printed, in order:
```
  retire under a lease on an incomplete event: status=3 pending=1
  pass under the incomplete event: pending=1 zone_available=233766912
  non-waiting drain and a pass under the incomplete event: pending=1 zone_available=233766912
  event complete, lease drained, before a pass: pending=1 zone_available=233766912
  after one pass, no drain: pending=0 zone_available=233832448
```
`status=3` is `expert_retire_status::DEFERRED`. What holds the entry is its lease count: the lease that
`retain_handles_until_event` keeps in the retained store holds `in_use_count` above 0, and
`finalize_retired_entries_locked` (uc:17129-17213, reached from uc:17255) skips an entry whose count is not 0
(uc:17157). The walk never reads the gate's event itself. The third line is the control for the store's side: a drain
that does not wait (`drain_retained_handles(false)`) left the lease in the store while its event was incomplete, so the
next pass still found the entry leased. The retired-key set stayed consistent (`test_retired_index_consistent`). Once
the gate opened and `drain_retained_handles(true)` dropped the lease, the next pass finalized the entry.

**Q4. Does the room come back in the same pass, or only after `drain_retained_handles`?** In the same pass that
finalizes the entry. Draining the lease alone gives nothing back: after the drain and before the pass, `pending=1` and
`zone_available=233766912`. The one pass then printed `pending=0 zone_available=233832448`, the figure before the stage,
and a further drain changed nothing (`after a further drain: pending=0 zone_available=233832448`). The room came back in
one pass because the stage's write event had already completed: the probe waits on it before the retire. In that pass,
the finalize calls `release_entry_allocation_locked` (uc:16851), which queues the owner with its write event
(uc:16867-16876). The deferred walk in the same `process_deferred_frees_locked` call (uc:17266) finds the event complete
and drops the queued owner; the owner's release returns the block to the zone. From reading (the probe does not print
which branch ran): the queued entry is `managed`, not `zone_managed`, and its pointer is in the arena, so the walk takes
the `is_arena` branch (uc:17280-17282), and the owner drops when `vector_compact_visit` destroys the entry, not in the
`entry.managed` branch at uc:17283-17286. Either way the room is back before the pass returns, so a reclaim that
releases an owner can retry with no drain between the two.

**Q5. Can the mock share a process with test-sycl-retained-reap?** From reading (no output decides this): they must not
share a process, and the mock is its own executable.
- retained-reap registers no `unified_cache` at all (its owners come from `allocation_owner_test_create`), and its cases
  assert process-wide retained-store figures (`graph_retained_handle_count`, `retained_reap_backstop_incomplete`) and
  hold the store's single drain worker at test points (`retained_drain_test_hold`).
- The mock publishes its own records into that same process-wide store: the probe's lease goes through
  `retain_handles_until_event`, and it drains the store with `drain_retained_handles` to settle figures. A mock case in
  that process would add records the worker is held on and drain records a retained-reap case is counting.
- retained-reap's strict cases re-run the binary through `popen` (`test_strict_aborts`) with
  `GGML_SYCL_STRICT_LEASES=1`; each child would rebuild a 320 MiB arena and a host pool.

The retired-entry reclaim cases live in `test-sycl-lazy-reclaim-mock`. It copies only retained-reap's `gate`.

**Q6. What does the process print at shutdown?** With line-buffered output:
```
end: WEIGHT available 233832448 (start 233832448), retired pending 0, graph-retained handles 0
[VRAM-ARENA] Destroyed 1 chunk(s), released 320.0 MB
[SYCL] Pinned chunk pool destroyed, released 1 chunks
shutdown: returned 1, state clean 1, census ok 1: caches 0, active arenas 0, live arena chunks 0, shared-context queues 0
test-sycl-lazy-reclaim-mock: all ok
```
`shutdown_unified_cache()` returns true, `unified_cache_shutdown_state_clean()` is true, and the census
(`unified_cache_shutdown_owner_census_for_test`) counts no cache, active arena, live arena chunk or shared-context
queue.
The census has no owner counter. From reading: `shutdown: returned 1` is what shows no owner outside the cache's own
backing was live, because `shutdown_unified_cache` refuses while any such allocation control survives (uc:26761-26764,
"shutdown refused before cache teardown: live external allocation control"), and `unified_cache_shutdown_state_clean`
checks a snapshot of the runtime allocation owners (uc:26372-26389). That covers the raw device owner of the full-zone
case and the host-pinned owners of the host-fallback case. Under ctest the two bracketed lines appear earlier in the
log only because ctest's pipe buffers stdout and not stderr.

**Q7. With the WEIGHT zone full, does `direct_stage_expert` take the host fallback?** Not by itself: it takes a raw
device allocation outside the arena. With the raw gate closed, it does. Two cases show both.

*Raw gate open.* The probe filled the zone with one zone-exact owner and printed:
```
  fill: 1 owners, zone_available=0
[RAW-GATE] device 0: arena 320.0 MB + raw outside the arena 0.0 MB + outside this process's accounting 0.0 MB + request 0.1 MB vs device 252839.4 MB
  staged ok=1 ptr=0x750d0c200000 vram_owns=0 host_zones_configured=0 raw_device_allocations=1 entry_location=0 lease_on_device=1
  retire with no lease: status=2 pending=0
```
The zone miss falls to the `unified_allocate_owner` branch (uc:10383-10403), which runs because the mock has no
placement plan (`coherent_cache_placement_plan_owner(this)->entries.empty()`). On the CPU device the raw gate compares
the request with the host's memory, so the device allocation succeeds and the entry is `cache_location::DEVICE` (0)
outside the arena. With a placement plan the zone miss is refused by name instead (uc:10409-10430).

*Raw gate closed.* `unified_cache_test_set_raw_gate_device_total(0, cache->arena_total_size())`, an existing
private-testing seam, makes the raw gates read the arena's size as the whole device. The probe sets it in a guard object
(`raw_gate_closed`) whose destructor sets it back to 0, the driver's figure, on every path out of the case. The branch
the fallback then takes depends on the tier the registry gives the source (`host_registration_tier`, uc:12787-12797:
`query_location`, then the row that contains the pointer), so the case stages two sources. It printed (`tier` 1 is
HOST_PINNED, 2 UNREGISTERED; `entry_location` 1 is HOST_PINNED; `status=2` is WITHDRAWN):
```
  control host-pinned request before any stage: ptr=0x750bd680e040 error=0
  source malloc_host: ptr=0x750d24d57000 tier=2 registry_row=(nil)+0
[RAW-GATE] device 0: a raw request from unified-cache.cpp:10384 of 0.1 MB needs device memory outside the arena and 0.0 MB fits there (device 320.0 MB - arena 320.0 MB - raw outside the arena 0.0 MB - outside this process's accounting 0.0 MB); refused
[DIRECT-STAGE] WEIGHT zone full (65536 bytes) — host arena fallback
  staged ok=1 ptr=0x750bd681e040 in_place=0 vram_owns=0 raw_device_allocations=0 entry_location=1 staged_tier=1 staged_registry_row=0x750bd681e040+65536 in_use=2 lease_on_device=0
  retire with no lease: status=2 pending=0; one pass: pending=0 published=0; source tier after=2 registry_row=(nil)+0
  source registered host-pinned: ptr=0x750bd67fe040 tier=1 registry_row=0x750bd67fe040+65536
[RAW-GATE] device 0: a raw request from unified-cache.cpp:10384 of 0.1 MB needs device memory outside the arena and 0.0 MB fits there (device 320.0 MB - arena 320.0 MB - raw outside the arena 0.0 MB - outside this process's accounting 0.0 MB); refused
[DIRECT-STAGE] WEIGHT zone full (65536 bytes) — host arena fallback
  staged ok=1 ptr=0x750bd67fe040 in_place=1 vram_owns=0 raw_device_allocations=0 entry_location=1 staged_tier=1 staged_registry_row=0x750bd67fe040+65536 in_use=2 lease_on_device=0
  retire with no lease: status=2 pending=0; one pass: pending=0 published=0; source tier after=1 registry_row=0x750bd67fe040+65536
  owner request after the in-place release, source owner live: ptr=(nil) error=4 miss=none
  pinned pool asked for the source's size, source owner live: ptr=0x750bd67fe040 is_source_block=1
```
- The raw gate refused (the `[RAW-GATE] ... refused` line), no raw device allocation was counted, and the stage reached
  the host fallback (uc:10432).
- A `sycl::malloc_host` source is UNREGISTERED, so the fallback takes the pinned-copy branch (uc:10463-10488): the entry
  points at a new 65536-byte host-pinned allocation, not at the source (`in_place=0`), and holds its owner. A run with
  `GGML_SYCL_UNIFIED_ALLOC_LIFETIME_TRACE=1` shows that owner allocated at the stage (`alloc id=22 ...
  tier=host_pinned ... cohort=direct_stage_expert_host`) and released before the retire line prints (`release-begin
  ... id=22`). The print order cannot tell which call released it, because the retire line is printed after the pass
  and a drain. From reading: the retire's finalize queues the owner behind a barrier event (uc:16875), and the pass's
  deferred walk drops it once that event is complete (uc:17266, the `entry.managed` branch at uc:17283-17286, since
  the block is outside the arena).
- A source the registry holds as HOST_PINNED (the probe allocates it with `unified_allocate_owner`, `must_host_pinned`
  and `use_pinned_pool`) takes the in-place branch: the entry points at the source itself (`in_place=1`), and the trace
  prints no allocation for it. That the entry holds no owner is from reading: uc:10457-10462 assign none, and uc:10534
  stores the empty `host_alloc_owner`. No output shows it, because the accessor that reads an entry's owner,
  `test_expert_host_entry_state`, looks up the key `{MOE_EXPERT, key, -1, -1}` (uc:17819), while a direct-stage key
  carries `expert_id = -1000 - layout` (uc:9796-9801), so it does not find this entry.
- `has_write_event` is not printed; no accessor reads it. From reading, both branches set it false (uc:10536), so the
  release queues the owner, if there is one, behind a barrier event rather than a write event.
- A retire with no lease withdraws and finalizes either entry inside the retire call (from reading: uc:11650; the
  printed `pending=0` comes before any pass). The pass that follows only walks the deferred frees.

**Defect found: the in-place entry's release frees a block it does not own.** After the in-place entry was retired and
finalized, with the source's owner still live and its registry row still present (`source tier after=1
registry_row=0x750bd67fe040+65536`), the pinned pool handed the source's own block to a new request
(`is_source_block=1`). The same owner request that the control was served by before any stage now fails with
`error=4` (METADATA_PUBLICATION_FAILED). No line shows the address that request was given: the probe prints a null
pointer and the trace prints nothing for a failed allocation. From reading: the pool returned a pointer (`miss=none` is
written only when the pointer is not null, uc:21706-21707); `runtime_registry_claim_ptr_locked` refuses an address that
holds a live row (uc:2762-2769, called at uc:21811); `unified_free_record` gives the block back to the pool
(uc:21836-21838, then uc:20779-20783); and because the owner's metadata was already published, the failure maps to
METADATA_PUBLICATION_FAILED (uc:22403-22408). The output supports one inference: the only live 65536-byte pinned rows
were the source and the held control, so a refused publication means the pool handed out the source's address. The
cause, from reading: the in-place entry has no owner and is not marked `non_owning_external_host`, so
`release_entry_allocation_locked` reaches the host branch (uc:16880-16885) and calls `host_pool_free` on the source's
block (`host_zone_free(WEIGHT, ...)` when host zones are configured). For a retire with no lease this runs inside the
retire call, as above. Production reaches the in-place branch only on a
cache with no placement plan whose raw device allocation also fails. The probe records this and asserts neither
answer, so that a fix can turn the line into a check.

## Where the mock differs from a GPU run

Each item says what kind of case it could mislead.
1. **The device is the OpenCL CPU device.** Its device memory is host memory, and the raw gate compares a request with
   the host's RAM, so a raw device allocation always succeeds. Misleads any case that expects a stage into a full zone
   to refuse or to fall back to the host, and any case about the raw device exit. Close the raw gate with
   `unified_cache_test_set_raw_gate_device_total` in a guard, as the host-fallback case does.
2. **There is no placement plan.** A zone miss takes the plan-less raw branch instead of the named refusal, and the
   placement and coherence checks run plan-less. Misleads any case that asserts a refusal by name or admission in plan
   mode: such a case must install a plan, or say that it covers the plan-less path only.
3. **The zones are small and grouped.** One 320 MiB chunk: 1 MiB compute and runtime zones, SCRATCH raised to 16 MiB,
   oneDNN clamped to 80 MiB, and KV and WEIGHT sharing one 223 MiB allocator. Misleads a per-allocator-group reclaim
   case that assumes KV and WEIGHT are separate, and any figure sized from a GPU arena.
4. **There are no host zones, but there is a pinned chunk pool.** The first stage commits a 2 GiB pinned runtime chunk.
   A host-resident release goes to `host_pool_free`, not `host_zone_free`. Misleads a case about a host-zone miss or
   about how the host WEIGHT zone is accounted.
5. **The backend sees no device.** `ggml_sycl_init` prints `SYCL: failed to initialize: ggml_sycl_init`, which it prints
   only when its device count is 0 (ggml-sycl.cpp:39458-39459), and every queue resolves to device 0 through the dpct
   fallback (uc:19102-19123). Misleads a multi-device or second-device case, and any path that reads the backend's
   device information (capabilities, free memory) or iterates over the device count.
6. **Graph compute is never active**, so `process_deferred_frees_public` never returns early (uc:17241). Misleads a case
   about the guard that skips the deferred-free walk while a graph executes: the mock cannot show the guarded
   behaviour.
7. **The test queue has no profiling.** Misleads a case about the fail-closed reclaim on a profiling run, or about what
   the synchronize's boundary observes there: such a case needs a queue made with profiling enabled.
8. **Events complete on the CPU, quickly and in host order.** The lease event comes from a host_task, and the deferred
   frees' barriers complete on the CPU queue, unlike Level Zero kernel and barrier events. Misleads any "not ready yet"
   case that relies on timing: hold readiness with the `gate`, never with time.
9. **The fixture is minimal.** A fake key (model id 4242), AOS F32 layout, a plain copy (no fill function, no SoA or
   reorder fill) and no load transaction. Misleads a case about reviving an entry across layouts, SoA expert layouts, or
   the load-transaction stamp.
10. **The source comes from the test.** A `sycl::malloc_host` source is unregistered; a registered host-pinned source
    takes another branch of the host fallback (Q7). Neither is a slice of a registered file mapping. Misleads a case
    about the host fallback unless it says which source tier it uses.
11. **`settle()` drains the retained store synchronously**, where production relies on the drain worker. A case that
    reads a figure must not drain between the step it measures and the reading, as Q4 avoids doing.

## Other observations

- The whole test runs in about one second.
- A drain that does not wait leaves a lease whose event is incomplete in the retained store (Q3); a waiting drain
  (`drain_retained_handles(true)`) after the gate opens drops it.

## Where the cases live

Q1 and Q3 are yes, so the retired-entry reclaim cases are written on this binary, and `mem-handle-eviction` is not
their host. Q4 shows that a reclaim which releases an owner gets the room back synchronously, before its retry. A case
that needs the host fallback, for example one that retires a host-fallback entry, runs on the mock with the raw gate
closed as in Q7, and must name the source tier it stages from.
