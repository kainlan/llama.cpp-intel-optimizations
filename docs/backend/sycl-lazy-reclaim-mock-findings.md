# Host-only mock unified_cache for the lazy-reclaim cases: findings

Measured on 2026-11-28 at master `9f4b7c0e3` with the probe `tests/test-sycl-lazy-reclaim-mock.cpp`, registered as
`test-sycl-lazy-reclaim-mock` (labels `sycl;hostonly;tdd`, `ONEAPI_DEVICE_SELECTOR=opencl:cpu`). The probe is a real
`unified_cache` on the OpenCL CPU device, made the way `tests/test-sycl-zone-exact-alloc.cpp` makes it: a 320 MiB budget,
1 MiB compute and runtime arenas, `unified_cache_register_for_queue(0, q)` on a `cpu_selector_v` queue. Nothing in it
touches a GPU. Line numbers below are at `9f4b7c0e3`. `uc` is `ggml/src/ggml-sycl/unified-cache.cpp`.

Run commands:
```bash
./scripts/sycl-build.sh test-sycl-lazy-reclaim-mock
ctest --test-dir build -R '^test-sycl-lazy-reclaim-mock$' -V
```

## Verdict

The mock works. It reaches an active arena (Q1), stages an expert into the WEIGHT zone (Q2), holds the retired entry
while an event-bound lease is alive on an incomplete host_task event and finalizes it once the lease drops (Q3), and
gives the room back in the pass that finalizes it, with no further drain (Q4). The reclaim cases of the later tasks can
live in this binary. Two answers limit it: a stage into a full WEIGHT zone takes a raw device allocation outside the
arena, not the host fallback (Q7), and the backend's `ggml_sycl_init` finds no device in this process (see "Other
observations").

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
  staged ptr=0x78c593e00000 in_arena=1 zone_available 233832448 -> 233766912 raw_device_allocations=0
```
`vram_owns(ptr)` is true, the WEIGHT zone lost exactly the 65536 bytes staged, and no raw device allocation was counted
(`unified_cache_ext_alloc_count_for_testing`). The block comes from `unified_cache_zone_allocate_owner` at uc:10372-10382,
so `direct_alloc_owner` holds a zone-exact owner. The task's cites for this question (uc ~10000-10030 and uc:10033-10050)
are the same two branches in `direct_stage_weight`; in `direct_stage_expert` the zone branch is uc:10372-10382 and the
`unified_allocate_owner` branch uc:10383-10403. Either branch stores its owner in `entry.direct_alloc_owner`
(uc:10705), so a reclaim that drops the owner reaches the zone through the owner's release.

**Q3. Does retire, pass, open, drain, pass hold the entry and then finalize it?** Yes. The probe printed, in order:
```
  retire under a lease on an incomplete event: status=3 pending=1
  pass under the incomplete event: pending=1 zone_available=233766912
  event complete, lease drained, before a pass: pending=1 zone_available=233766912
  after one pass, no drain: pending=0 zone_available=233832448
```
`status=3` is `expert_retire_status::DEFERRED`. The pass under the incomplete host_task event kept the entry: the lease
held by `retain_handles_until_event` keeps `in_use_count` above 0, and `finalize_retired_entries_locked`
(uc:17129-17213, reached from uc:17255) skips such an entry at uc:17157. The retired-key set stayed consistent
(`test_retired_index_consistent`). Once the gate opened and `drain_retained_handles(true)` dropped the lease, the
next pass finalized it. The retired-entry bookkeeping runs on the mock and honours an incomplete host_task event.

**Q4. Does the room come back in the same pass, or only after `drain_retained_handles`?** In the same pass that
finalizes the entry. Draining the lease alone gives nothing back: after the drain and before the pass, `pending=1` and
`zone_available=233766912`. The one pass then printed `pending=0 zone_available=233832448`, the figure before the
stage, and a further drain changed nothing (`after a further drain: pending=0 zone_available=233832448`). The finalize
calls `release_entry_allocation_locked` (uc:16851), which queues the owner with its write event (uc:16867-16876). The
deferred walk in the same `process_deferred_frees_locked` call (uc:17266) finds the event complete and drops the
queued owner; the owner's release returns the block to the zone. From reading (the probe does not print which branch
ran): the queued entry is `managed`, not `zone_managed`, and its pointer is in the arena, so the walk takes the
`is_arena` branch (uc:17280-17282), and the owner drops when `vector_compact_visit` destroys the entry, not in the
`entry.managed` branch at uc:17283-17286. Either way the room is back before the pass returns. So a reclaim that
releases an owner can retry with no drain between the two.

**Q5. Can the mock share a process with test-sycl-retained-reap?** No. The mock is its own executable, so it never
shares one. It must not be folded into retained-reap:
- retained-reap registers no `unified_cache` at all (its owners come from `allocation_owner_test_create`), and its cases
  assert process-wide retained-store figures (`graph_retained_handle_count`, `retained_reap_backstop_incomplete`) and
  hold the store's single drain worker at test points (`retained_drain_test_hold`).
- The mock publishes its own records into that same process-wide store: the probe's lease goes through
  `retain_handles_until_event`, and it drains the store with `drain_retained_handles(true)` to settle figures. A mock
  case in that process would add records the worker is held on and drain records a retained-reap case is counting.
- retained-reap's strict cases re-run the binary through `popen` (`test_strict_aborts`) with `GGML_SYCL_STRICT_LEASES=1`;
  a child would rebuild a 320 MiB arena and a host pool in every child.

The reclaim cases live in `test-sycl-lazy-reclaim-mock`. It copies only retained-reap's `gate`.

**Q6. What does the process print at shutdown?** With line-buffered output:
```
end: WEIGHT available 233832448 (start 233832448), retired pending 0, graph-retained handles 0
[VRAM-ARENA] Destroyed 1 chunk(s), released 320.0 MB
[SYCL] Pinned chunk pool destroyed, released 1 chunks
shutdown: returned 1, state clean 1, census ok 1: caches 0, active arenas 0, live arena chunks 0, shared-context queues 0
test-sycl-lazy-reclaim-mock: all ok
```
`shutdown_unified_cache()` returns true, `unified_cache_shutdown_state_clean()` is true, and the census
(`unified_cache_shutdown_owner_census_for_test`) counts no cache, active arena, live arena chunk or shared-context queue.
Under ctest the two bracketed lines appear earlier in the log only because ctest's pipe buffers stdout and not stderr.

**Q7. With the WEIGHT zone full, does `direct_stage_expert` take the host fallback?** No. It takes a raw device
allocation outside the arena. The probe filled the zone with one zone-exact owner and printed:
```
  fill: 1 owners, zone_available=0
[RAW-GATE] device 0: arena 320.0 MB + raw outside the arena 0.0 MB + outside this process's accounting 0.0 MB + request 0.1 MB vs device 252839.4 MB
  staged ok=1 ptr=0x78c62c600000 vram_owns=0 host_zones_configured=0 raw_device_allocations=1 entry_location=0 lease_on_device=1
```
The zone miss falls to the `unified_allocate_owner` branch (uc:10383-10403), which runs because the mock has no
placement plan (`coherent_cache_placement_plan_owner(this)->entries.empty()`). On the CPU device the raw gate compares the
request with the host's memory, so the device allocation succeeds and the entry is `cache_location::DEVICE` (0) outside
the arena. The host fallback (uc:10515-10536, `direct_alloc_owner = host_alloc_owner`, `has_write_event = false`) is
reached only when that raw allocation also fails; with a placement plan the zone miss is refused by name instead
(uc:10409-10430). Host zones are not configured on the mock. So T6's RED 1 does not run on the mock as it stands: a case
that needs the host fallback must first make the raw device branch fail, or wait until that branch is a named refusal.

## Other observations

- `SYCL: failed to initialize: ggml_sycl_init` is printed once, between the retire and the first pass. Under
  `opencl:cpu` the backend's device list (ggml-sycl.cpp:39444-39460) holds no GPU, so `device_count` is 0. The cache
  paths the probe runs do not need it. A later case whose path reads `ggml_sycl_info()` device data will find none.
- The first stage commits a 2 GiB pinned runtime chunk on the host (`[SYCL] Allocated pinned runtime chunk 1 (size=2048.0
  MB, total=2.0 GB)`), released at shutdown. That is the cost of every run of this binary.
- The whole test runs in about one second.

## Where the later cases live

Q1 and Q3 are yes, so the T7-T9 reclaim cases are written on this binary, and `mem-handle-eviction` is not their host.
Q4 shows that a reclaim which releases an owner gets the room back synchronously, before its retry. Q7 is no: a case
that needs the host fallback cannot reach it on the mock while the raw device branch serves a full zone.
