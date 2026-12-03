# Spike: can a device expert be dropped to its file mapping?

A planned eviction mode would **drop** a clean device expert when it is evicted, not write it back to the host: if
the model file's mapping still holds exactly the bytes the device copy was staged from, the eviction loses nothing,
and the expert comes back later from the mapping through a pinned staging bounce. This spike answers two questions
before any of that is built:

- (a) Does a device AOS expert staged from the mapping still hold exactly the mapped file bytes when it is evicted?
  Which canonical models have device experts it applies to?
- (b) What does the bounce cost: a `memcpy` from the mapping into a pinned `EXPERT_STAGING` stage, then one H2D from
  the stage, with no host wait on an event between the two? Which thread should run it?

Status: **every planned arm has run once.** Lead runs:
- the GPT-OSS 20B B50 parity row, on a build of `5034b7549`;
- the Inkling-2-Mini B70 parity row and the `flip` control, on a build of `a86de6f4c` and again on a build of
  `6bee32d88`, which carries the current read path;
- the Qwen3.8 Flash B70 parity row and both bounce rows (B50 and B70), on a build of `6bee32d88`.

Nothing in the tables is an estimate. The scored lines, answer lines and runner records of every run are committed in
`docs/backend/data/lazy-reclaim/t12-parity/`, whose README names where the whole logs are kept.

## What reading already settles (part a, at staging time)

- An AOS expert staged with a null `fill_fn` takes the plain copy branch of `unified_cache::direct_stage_expert`: one
  `mem_copy_async` of `src_size` bytes from `src_ptr`, and the entry records `entry.src_ptr = src_ptr`. The device
  entry's size may be larger than `src_size` (`ggml_sycl_expert_stage_bytes` pads an AOS member to its triplet's
  slot), and that tail is zero-filled.
- S1-PRELOAD passes `tensor->data + e * nb[2]` as the source. On a load that maps its files (`-lm mmap`, or `-lm
  auto` on a discrete card, which resolves to mmap because the card reports `mmap_support`), the plan backs every
  weight `FILE_MAPPED` unless it names another backing, and a routed-expert tensor, which the plan does not index by
  name, gets that default. `select_weight_buft` then binds such a weight to the device's `SYCL_Mapped` buffer type
  (`GGML_SYCL_WEIGHTS_EVICTABLE` is on by default), device-planned ones included: the mapping is their staging
  source. So an expert tensor sits in a `SYCL_Mapped` buffer whose segments are mapped `PROT_READ`, `MAP_SHARED`,
  inside a `FILE_MAPPED` reservation that the buffer owns, and nothing in the process can write them. On a load that
  maps no file (`-lm none`) the tensor sits in `SYCL_Host` pinned memory instead, and there is no mapping to drop to.
- So at staging time the device bytes `[0, nb[2])` equal the file range. The expert's cache key carries that length
  as `ggml_sycl_cache_id::nbytes` (`nb[2]`), which is what the parity report compares.
- A re-admit of a dropped expert would read the same bytes again: the entry records `src_ptr`, and a re-stage passes
  the same `tensor->data + e * nb[2]`. Those are the bytes the report compares. (When this spike ran, no function
  named `expert_device_staged_from` existed and the source the cache knew was the entry's `src_ptr`. Direct staging
  now also records the source by its owner's control id, its offset in that owner's allocation and its verbatim byte
  count, and `unified_cache::expert_device_staged_from` answers from that record, never from an address.)

What reading cannot settle, and the device runs measure: that nothing writes those device bytes afterwards (a reorder
in place, a SoA conversion over the same storage, a requantisation), which device experts are individually owned,
and whether every such expert's source lies in a live `FILE_MAPPED` reservation.

### Which models keep their device experts AOS

The report compares only AOS experts. A device expert's layout comes from the planner's
`planner_default_device_layout` (`ggml/src/ggml-sycl/unified-cache.cpp`), which for a `MOE_EXPERT_WEIGHT` tries
`XMX_TILED_BUNDLE4` and `XMX_TILED` for MXFP4 first and otherwise takes `layout_policy::get_optimal`
(`ggml/src/ggml-sycl/common.hpp`, the `MOE_EXPERT_WEIGHT` branch and the default at its end). That policy returns SOA
for MXFP4 and Q8_0 experts on an XMX card, AOS for Q4_K, AOS for a type that is not quantized, and otherwise SOA only
for a type in `ggml_sycl_soa_reorder_supported_type` (`ggml/src/ggml-sycl/soa-reorder-types.hpp`: Q4_0, Q4_K, Q6_K,
Q8_0, MXFP4), AOS for the rest. By reading, per lead model:

- **GPT-OSS 20B MXFP4**: every routed expert is MXFP4, so its device experts are SOA or XMX-tiled, never AOS. The B50
  run measured exactly that: `not_aos=2304` of `device_experts=2304` (24 layers x 32 experts x 3 projections).
- **Qwen3.8 Flash-Next `exps-IQ4_NL`**: the loader prints `type iq4_nl: 144 tensors`
  (`docs/backend/data/lazy-reclaim/baseline-9f4b7c0e3/QS.err` line 80), which is 48 layers x the three `ffn_*_exps`
  tensors; everything else is Q8_0, BF16, F16 or F32. IQ4_NL is not on the reorder list, so its device experts are
  AOS: the report can compare them.
- **Inkling-2-Mini `UD-Q8_K_XL`** (the file name is not the expert type): the loader prints `type nvfp4: 40 tensors`
  and `type bf16: 330 tensors` (`docs/backend/data/inkling2/blockers-2026-11-21/b70-load.err` lines 66-68), and the
  plan inventory on line 204 of the same log shows `blk.20`-`blk.23` `ffn_gate_up_exps` and `ffn_down_exps` as type
  30 (BF16). So layers 0-19 hold NVFP4 experts (`ffn_gate_up_exps` and `ffn_down_exps`, 40 tensors) and layers 20-23
  hold BF16 ones. NVFP4 is not on the reorder list, and BF16 is not quantized, so both are AOS (the Inkling plan's
  refusal line, `docs/plans/2026-11-21-inkling2-mini-sycl-enable-profile-optimize.md` line 36, prints `layout=aos` for
  `blk.0.ffn_gate_up_exps.weight`): the report can compare them.

### What `not_aos` means for the drop

A non-AOS expert is not a copy of its mapped bytes. `unified_cache::direct_stage_expert` writes it with the staging
fill function (`fill_fn(queue, ptr, dst_size, src_ptr, src_size, fill_ctx, deps)`), which re-lays the mapped AOS
bytes out into the target layout. "Do the device bytes equal the mapped bytes?" is false by construction for such an
expert and says nothing about whether dropping it loses anything. The question for it is whether re-running the same
fill from the mapping reproduces the device bytes.

**This instrument cannot qualify or disqualify a `not_aos` expert for the drop.** A model whose device experts are
all `not_aos` (GPT-OSS on every card) gets no verdict from it, and the drop tasks may conclude nothing about such a
model from this spike. What would decide it is a layout-aware parity (a follow-up, not built here): for each mapped
`not_aos` expert, re-run its layout's staging fill from `src_ptr` into a scratch region of the entry's size,
allocated through the unified cache, and compare that region with the resident copy byte for byte, with the same
`flip` control. The cache entry records `src_ptr` and `layout` but not the fill function or its context
(`unified-cache.hpp`, the cache entry struct), so that follow-up must also say how a re-admit finds them.

## Instrument 1: the parity report

`unified_cache::report_expert_mapped_parity(slot)` (`ggml/src/ggml-sycl/unified-cache.cpp`), reached through
`ggml_backend_sycl_model_teardown_begin` (`ggml/src/ggml-sycl/ggml-sycl.cpp`). `llama_model`'s destructor
(`src/llama-model.cpp`) calls that hook for every SYCL model, **before** `pimpl.reset()` frees any of the model's
buffers. At that point:

- the model's device experts are still in the cache: the SYCL unload hook, which reclaims them, runs after
  `pimpl.reset()`;
- the mapping they were staged from is still live: it is the `FILE_MAPPED` reservation of the model's `SYCL_Mapped`
  buffer, which `sycl_mapped_buf_ctx::owner` holds until that buffer's free inside `pimpl.reset()`. It is not the
  loader's own `llama_mmap`: a weight the loader copies out of that mapping (into `SYCL_Host` or a CPU buffer) is
  staged from the copy, so its entry counts under `not_mapped`.

So the report runs once on every load that reaches model teardown, whether or not it has a `SYCL_Mapped` buffer, and
prints one line per device cache. Nothing else triggers it, so no expert is counted twice.

- `GGML_SYCL_EXPERT_MAPPED_PARITY` unset, empty or `0`: off. Only `1` and `flip` turn it on. Any other value prints
  one `[EXPERT-PARITY-IGNORED]` line naming the value, on raw stderr, and leaves it off; that tag is not the report's,
  so the line count below never counts it. The gate (`unified_cache_expert_mapped_parity_mode`) is read once per
  process. The hook reads it before it looks up any cache, so with the gate off a model teardown costs one read of a
  cached value and nothing else. The report reads the gate through the same function.
- `GGML_SYCL_EXPERT_MAPPED_PARITY=1`: for each of the slot's device `MOE_EXPERT` entries, under `direct_stage_mutex_`
  and `rw_mutex_` shared, it classifies the entry and, for one it can compare, copies out the source pointer, the
  compare length, the entry's ready and last-write events, a bulk allocation's `storage_owner` and a handle for the
  device bytes. With both locks dropped it reads each one back over the DMA queue into one pinned `EXPERT_STAGING`
  stage, waits, and `memcmp`s it with the mapping. Only a diagnostic run waits, at teardown, never a decode, reclaim
  or free path. When a graph is computing, or no pinned stage can be allocated, it reads nothing back, prints
  `[EXPERT-PARITY-SKIPPED]` with the cause, and still prints its line, with those experts under `unread`. A read-back
  that throws prints `[EXPERT-PARITY-FAILED]` and ends the process through the backend's fatal exit.
- Lifetime, and where each read starts:
  - For an entry with its own owner, the handle is a copy of its `direct_alloc_owner`, which keeps the allocation
    alive. Every function that gives a device entry a `direct_alloc_owner` makes that owner start at the entry:
    - `ensure_cached` and `ensure_cached_alloc`, each also on its realloc, adopt the raw allocation at the entry's
      own pointer (`from_legacy_owned_alloc(unified_cache_adopt_raw_device_allocation(...))`);
    - `direct_stage_weight`, `direct_stage_expert` and `allocate_slot` use the owner's own resolved pointer as the
      entry's;
    - `copy_host_triplet_to_device` publishes each member at its owner's base.

    The only other places that set the field to an owner publish host entries: `direct_stage_expert`'s host fallback
    (`HOST_PINNED` or `HOST_MMAP`) and `register_host_expert`. No publisher of a device entry with a wider owner is
    known. Nothing in the entry records that, though, so as a defence the report reads through a slice of the owner at
    the entry's offset within the owner's resolved view. `slice()` refuses a range past the owner's own size, and an
    owner of unknown size.
  - Every entry without its own `direct_alloc_owner` gets a handle made at its own address, and is read only when
    that handle is a chunk lease. Such entries are an arena range, a slot from the legacy layout pool (which
    `allocate_slot` uses only when the cache has no placement plan), or a member of a tensor-bulk stage
    (`direct_stage_expert_tensor`, which sets a `storage_owner` and no `direct_alloc_owner`). The lease keeps the
    chunk mapped but not the entry's range. If the entry is retired after the locks drop and its range reused, the
    read-back reads the new bytes and counts `differ`. It is never a use-after-free, because the chunk the lease
    holds outlives the read. Every such entry counts under `shared`. The converse does not hold: a slot
    `allocate_slot` takes from the arena's WEIGHT zone has its own owner and is read through a slice of it, yet it is
    marked `pool_allocated` and so also counts under `shared`.
  - An entry neither handle can read whole counts under `not_located` and is not read. That covers no resolved view,
    an extent of 0 (unknown), an extent short of the entry's bytes, or a handle that is not a chunk lease. So the
    copy's own range check (`require_resolved_range`, which aborts) is never reached with a range it would refuse.
  - The read-back is ordered after the events captured under the locks only, not after a write made later. A
    `differ` on an entry that owns its storage cannot be a reuse, so it is counted again as `differ_owned`.
- `GGML_SYCL_EXPERT_MAPPED_PARITY=flip`: the same, and one byte of the first read-back is flipped before its compare,
  so `differ >= 1`. A `flip` run that prints `differ=0` means the probe is broken. If the flipped expert owns its
  storage, the flip run also prints `differ_owned=1`; score `differ_owned` on the `=1` runs only.

The line goes straight to stderr, not through the log callback, so every tool prints it exactly once: `llama-cli`
sets its log threshold to `LOG_LEVEL_ERROR` (`tools/cli/cli.cpp`), and its log callback drops every `GGML_LOG_WARN`.
That is why the first device run printed no line at all.

```
[EXPERT-MAPPED-PARITY] device=N compared=C equal=E differ=D not_aos=A not_mapped=M shared=S bytes=B differ_owned=O slot=L device_experts=T no_source=X retired=R not_ready=Y unread=U not_located=Z recorded=V
```

The line partitions the slot's device experts (`MOE_EXPERT` entries on the device, not host-resident). Every device
expert lands in exactly one of eight counts, tested in this order:

**`device_experts = retired + not_ready + no_source + not_mapped + not_aos + not_located + compared + unread`** holds
on every line.

| field | meaning |
|-------|---------|
| `device_experts` | the slot's device experts on this device: the total the counts below partition |
| `retired` | retired entries |
| `not_ready` | entries in state `FAILED` or `EVICTING`, or with no device pointer |
| `no_source` | entries with no recorded source: the cache cannot name the bytes a re-admit would read |
| `not_mapped` | entries whose source does not lie wholly inside one live `FILE_MAPPED` reservation (a load that maps no file sources them from pinned memory) |
| `not_aos` | mapped entries whose layout is not AOS: the report does not compare them, and cannot qualify them for the drop (see "What `not_aos` means for the drop") |
| `not_located` | mapped AOS entries that no handle the report holds can read whole (see Lifetime above): not read. On a skipped run nothing is located, so such an entry counts under `unread` instead. Added after the recorded GPT-OSS and Inkling runs, whose builds printed no such field |
| `compared` | mapped AOS entries read back and compared |
| `unread` | mapped AOS entries not read back, because the report skipped (see `[EXPERT-PARITY-SKIPPED]`) |
| `equal` / `differ` | of `compared`, how many match the mapping byte for byte over the tensor's bytes per expert |
| `shared` | of `compared`, how many do not own their storage alone (the loan's own refusal: a storage owner shared with other entries, a pool slot, an owner that is not exactly the entry): the drop cannot give their room back on its own |
| `bytes` | the bytes compared |
| `differ_owned` | of `differ`, how many are on experts that own their storage (not `shared`): these cannot be a range reused after the copy-out. An attribution read, not the pass test |
| `recorded` | of `compared`, how many carry a source record from direct staging (the entry's `src_control_id`, `src_offset` and `src_verbatim_bytes`) that agrees with the source the report compared: a non-zero owner control id, the same offset from the reservation's base, and every compared byte verbatim. Outside the partition, and it decides nothing: it shows on a real load what the stages recorded, so a stage that recorded no owner, or another offset, reads as `recorded` below `compared`. Added after every run recorded under `docs/backend/data/lazy-reclaim/t12-parity/`, whose builds printed no such field |

One line per device cache covers every file of the model, so nothing is summed across files. The lead commands pin
one card, so a run prints one line.

## Instrument 2: the bounce probe

The `mapping_bounce_probe` case of `test-moe-expert-loan` (`test_expert_mapping_bounce_probe` in
`ggml/src/ggml-sycl/ggml-sycl.cpp`). It writes a 64 MiB file in the working directory (not `/tmp`, a tmpfs whose pages
are always resident) with `O_DIRECT`, so none of its pages is cached, and maps it with `unified_allocate_file_mapping`,
as `map_host_copy` does. (`posix_fadvise(DONTNEED)` would do the same, but the raw-mapping allowlist,
`tests/test-sycl-raw-mmap-allowlist-source.py`, keeps every page-advice call in the file-mapping wrappers.) A file
system that refuses `O_DIRECT` at open, or refuses or shortens a direct write, gets the whole file written again from
offset 0 without it, and the line reports `direct_write=0`. Then, per 4 MiB chunk (about one GPT-OSS 20B MXFP4 expert
member), it copies the chunk from the mapping into its own pinned `EXPERT_STAGING` stage
(`alloc_pinned_stage_handle_terminal`) and submits one `mem_copy_async` from the stage to a 4-slot device ring on the
cache's BCS queue: a cold pass, a warm pass, then the same H2Ds from the filled stages alone. The probe waits on the
H2D events only to time completion and to compare the bytes; the submit loop itself has no wait. It asserts only that
each ring slot holds the file's bytes of the last chunk sent to it.

```
[BOUNCE-PROBE] bytes=4194304 submit_us=… gbps=… direct_gbps=… staged_h2d_delta=… cold_us=… cold_gbps=… direct_submit_us=… alloc_us=… probed_gbps=… resident_before=R/T direct_write=0|1 chunks=16
```

| field | meaning |
|-------|---------|
| `submit_us` | mean `memcpy` + H2D submit per chunk on the submitting thread, pages warm |
| `gbps` | warm bounce rate, first `memcpy` to last H2D completion |
| `direct_gbps` | the same H2Ds from the filled stages, no `memcpy`: the pinned rate the bounce is held against |
| `staged_h2d_delta` | stage-to-device copies that took `mem_copy`'s staged branch; it must be 0 |
| `cold_us`, `cold_gbps` | the first pass, with none of the file's pages cached |
| `direct_submit_us` | mean H2D submit per chunk with no `memcpy`, so `submit_us - direct_submit_us` is the copy's share |
| `alloc_us` | mean time to allocate one stage, not inside `submit_us` |
| `probed_gbps` | the load-time pinned H2D probe (`ggml_sycl_h2d_probed_gbps`); 0 in the fixture, which loads no model |
| `resident_before`, `direct_write` | pages of the file resident (`mincore`) before the cold pass, and whether the whole file went out by the `O_DIRECT` write (0: it was written through the page cache): a cold figure counts only when `resident_before` is near 0 |

## Lead commands

Each run once (they load a model or touch a GPU), under `GPU.lock`, host backing sampled before and ~5 s after
(`source scripts/sycl-host-backing.sh; sycl_gpu_host_backing_gib`), no `-ngl`, and no `-c` except on the Inkling
command (below).

Parity, one `=1` run per model and card, plus the one `flip` run. On every one of them:

- `grep -c 'EXPERT-MAPPED-PARITY' <log>` must print 1 (one card, one line). No line means one of these, and
  nothing else:
  - the gate was off;
  - the process did not reach `llama_model`'s destructor;
  - the model holds no SYCL model token (`sycl_model_token.model_id == 0`), so the destructor calls no SYCL hook;
  - the lifecycle hooks are disabled (`llama_model_sycl_hooks_enabled`: `ggml_backend_device_backends_disabled()`,
    or a required hook missing from the backend's proc table), or `ggml_backend_sycl_model_teardown_begin` itself
    is missing;
  - no device has a unified cache, so there is no cache to print a line for;
  - a build with neither `GGML_USE_SYCL` nor `GGML_BACKEND_DL`, where the destructor compiles no SYCL teardown;
  - the report ended the process before its line: a read-back that throws prints `[EXPERT-PARITY-FAILED]` and exits
    through the backend's fatal exit. No other exit is in the report: every read is checked against its handle's
    resolved range before the copy, so the copy's own range abort cannot fire;
  - the gate held a value other than `1` or `flip`, which prints `[EXPERT-PARITY-IGNORED]` and leaves it off;
- `grep -c 'EXPERT-PARITY-SKIPPED' <log>` must print 0: a skip leaves experts under `unread`, not compared;
- `grep -c 'EXPERT-PARITY-FAILED' <log>` must print 0;
- the partition must hold. This prints `partition ok`, and anything else is a broken report (a line from a build that
  prints no `not_located` field reads it as 0):

```bash
grep 'EXPERT-MAPPED-PARITY' <log> | awk '{for(i=2;i<=NF;i++){split($i,kv,"=");v[kv[1]]=kv[2]} t=v["retired"]+v["not_ready"]+v["no_source"]+v["not_mapped"]+v["not_aos"]+v["not_located"]+v["compared"]+v["unread"]; print (t==v["device_experts"] ? "partition ok" : "PARTITION BROKEN")}'
```

On every `=1` run, then:

- the pass test: `grep 'EXPERT-MAPPED-PARITY' <log> | grep -c ' differ=[1-9]'` must print 0 (the leading space keeps
  it off `differ_owned=`);
- `differ_owned` is read for attribution only: on a failed run it says whether the differ can be a reused range.

What each arm should show. The expectations come from the code and the master baseline. Where a lead run has since
measured an arm, its bullet says so, and the figures are in the results table:

- **GPT-OSS 20B on the B50**, `-lm mmap`: a mapping load. Its expert tensors bind `SYCL_Mapped`, so its device
  experts are sourced from a `FILE_MAPPED` reservation and `not_mapped` should be near 0. Its experts are MXFP4, so
  every device expert is `not_aos` and `compared=0` (measured: see the parity table). It proves the line prints and
  partitions; it cannot host the `flip` control.
- **Qwen3.8 Flash on the B70**: the baseline command line (`docs/backend/data/lazy-reclaim/baseline-9f4b7c0e3/QS.err`)
  loads with `load_mode = mmap` under the default `-lm auto`, because a discrete card reports `mmap_support`. So
  `-lm mmap` changes nothing on that card. That load binds four `SYCL_Mapped` model buffers (`QS.err` 3655-3658) and
  reports `mapped sources=17565.0 MB`: those are the sources of its device weights (`weights=17568.5 MB device` on
  `QS.err` line 3568), dense ones included, and the device experts are among them. Its host experts are pinned copies
  (`pinned/host_cpu=52449.6 MB`, `mapped=0.0 MB`), and the line does not count host experts at all. Its experts are
  IQ4_NL, so its device experts are AOS and `compared >= 1` is expected. It is a single `=1` run. Measured: every
  device expert is compared and equal (see the parity table and the Qwen3.8 paragraph below it).
- **Inkling-2-Mini on the B70**, `-lm mmap`: a mapping load like the others. Its experts are NVFP4 and BF16, both
  AOS. Measured: every device expert is compared (see the parity table).
- A load with `-lm none` has no mapping: every device expert counts under `not_mapped`, and the line still prints.

```bash
GGML_SYCL_EXPERT_MAPPED_PARITY=1 ONEAPI_DEVICE_SELECTOR=level_zero:1 timeout 900 ./build/bin/llama-cli -m /models/gpt-oss-20b-mxfp4.gguf -lm mmap -st --simple-io --no-display-prompt --chat-template-kwargs '{"reasoning_effort":"medium"}' --reasoning-format none --reasoning-budget 0 -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 48 --seed 42 --temp 0 2>&1 | tee <log>
GGML_SYCL_EXPERT_MAPPED_PARITY=1 ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 900 ./build/bin/llama-cli -m /models/Qwen3.8-Flash-Next-GGUF/exps-IQ4_NL/Qwen3.8-Flash-Next-exps-IQ4_NL-00001-of-00006.gguf -lm mmap -st --simple-io --no-display-prompt -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 48 --seed 42 --temp 0 2>&1 | tee <log>
GGML_SYCL_EXPERT_MAPPED_PARITY=1 GGML_SYCL_MOE_MULTI_GPU=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 900 ./build/bin/llama-completion -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -lm mmap -c 8192 -no-cnv -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0 > <out> 2> <log>
```

The Inkling command is the canonical Inkling gate's form (`scripts/sycl-canonical-gates.sh`, `run_inkling` and its
comment), with `llama-completion` and `-no-cnv` for the reasons that comment gives. Its `-c 8192` is the gate's own
fixed context, not a context shrunk to fit: the model's default context is its 1,048,576-token training context,
which the load refuses by name on these cards. It writes stdout and stderr apart, as the gate does: in one merged
log the stderr lines land between the echoed prompt and its continuation, and the answer line no longer starts with
`1, 2, 3`. The parity line is on stderr (`<log>`); the answer is scored on `<out>` with the gate's test,
`grep -cE '^ ?1, 2, 3, 4, 5, 6, 7, 8, 9, 10' <out>`, which must print 1.

The positive control tests the instrument, not the model, so it runs once in all, on the cheapest model whose `=1`
arm showed `compared >= 1`: that was Inkling-2-Mini on the B70, run as the Inkling command above with
`GGML_SYCL_EXPERT_MAPPED_PARITY=flip`. It must print `differ=` >= 1 on a line with `compared=` >= 1. A `flip` arm with
`compared=0` measured nothing. GPT-OSS cannot host it, because every one of its device experts is `not_aos`. The
Qwen3.8 arm stays a single `=1` run.

The bounce, B50 (the registration pins `level_zero:1`); the line is `grep 'BOUNCE-PROBE' <log>`, and the run exits 0:

```bash
ctest --test-dir build -R '^sycl-moe-expert-loan$' -V 2>&1 | tee <log>
```

The bounce on the B70 is the same binary pinned there, with the registration's environment, run from the repository
root (an ext4 directory, so the cold pass is cold). It runs the whole loan suite on that card, which its registration
does not, so its exit code covers every case, not the probe alone: read the probe case's own `PASSED` line. A run with
no `[BOUNCE-PROBE]` line measured nothing (without `setvars.sh` the binary prints SKIP and exits 0):

```bash
source /opt/intel/oneapi/setvars.sh --force; ONEAPI_DEVICE_SELECTOR=level_zero:0 GGML_SYCL_STRICT_LEASES=1 timeout 300 ./build/bin/test-moe-expert-loan 2>&1 | tee <log>
```

The driver version for each row: `dpkg -l libze-intel-gpu1 | tail -1`.

## Results

### Parity (part a)

| model | card | build | device_experts | compared | equal | differ (pass: 0) | differ_owned (attribution) | not_aos | not_mapped | no_source / retired / not_ready / unread | not_located | shared | driver | verdict |
|-------|------|-------|----------------|----------|-------|------------------|----------------------------|---------|------------|------------------------------------------|-------------|--------|--------|---------|
| GPT-OSS 20B MXFP4 | B50 (`level_zero:1`) | `5034b7549` | 2304 | 0 | 0 | 0 | 0 | 2304 | 0 | 0 / 0 / 0 / 0 | not printed | 0 | 26.44.40734.10 | no verdict: every device expert is `not_aos` (see "What `not_aos` means for the drop") |
| Qwen3.8 Flash IQ4_NL | B70 (`level_zero:0`) | `6bee32d88` | 13983 | 13983 | 13983 | 0 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 0 | 26.44.40734.10 | qualifies: `compared - shared - differ_owned` = 13983 (bytes compared 12886732800) |
| Inkling-2-Mini UD-Q8_K_XL | B70 (`level_zero:0`) | `a86de6f4c` | 6144 | 6144 | 6144 | 0 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | not printed | 1024 | 26.44.40734.10 | qualifies: `compared - shared - differ_owned` = 5120 (bytes compared 19619905536) |
| Inkling-2-Mini UD-Q8_K_XL | B70 (`level_zero:0`) | `6bee32d88` | 6144 | 6144 | 6144 | 0 | 0 | 0 | 0 | 0 / 0 / 0 / 0 | 0 | 1024 | 26.44.40734.10 | qualifies: 5120, as at `a86de6f4c` |

What the older builds did differently. The builds of `5034b7549` and `a86de6f4c` read every source with one
`mem_copy_async(stage, 0, s.device, 0, s.bytes, ...)`:
- an entry with its own owner was read at offset 0 of that owner;
- an entry without one was read through whatever handle `make_copy_handle_for_raw_ptr` made at its address, a DIRECT
  handle included;
- the line had no `not_located` field.

The build of `6bee32d88` reads an owned entry through a slice of its owner at the entry's own offset, and an entry
without an owner only through a chunk lease that resolves at the entry's address with an extent covering its bytes.
For an owner that starts at its entry, which every known device publisher makes, the two owned reads are the same.
The wider-owner path has not been exercised by any run.

The new read rule's first run: on the `6bee32d88` Inkling line, `not_located=0` and `compared` equals
`device_experts`. So every one of the 1024 `shared` entries was read whole, and all 1024 were equal to the mapping.
Every entry without an owner of its own is among the `shared` ones, and is read only through a chunk lease at its own
address whose extent covers it; with nothing under `not_located`, every such entry of this model resolved that way.
The line does not say how many of the 1024 have no owner and how many have one. An entry with an owner also counts as
`shared` when it is a pool slot (an arena WEIGHT-zone slot from `allocate_slot`) or when its owner is not exactly its
own device-VRAM block (the reasons under "Why `shared=1024`" below), and such an entry is read through its owner. The
`6bee32d88` line is the `a86de6f4c` line with `not_located=0` added; every other field is the same.

The Qwen3.8 row, the one the plan's drop for this model waits on. The line says that every one of the 13983 device
experts on the B70 was AOS (`not_aos=0`), sourced from a live `FILE_MAPPED` reservation (`not_mapped=0`), read whole
(`not_located=0`, `unread=0`), and byte-equal to the mapping (`differ=0`), and that each owns its storage alone
(`shared=0`). So each of them, if dropped, could come back from the mapping with exactly these bytes, and the drop
would give its room back. Its 12886732800 compared bytes average 921600 bytes per expert. What the line does not say:
- it is the state at model teardown, at the end of this short run: equality at that moment. It says nothing of a
  later re-layout, requantisation or other write of an expert that a longer run or another workload could make;
- it covers the experts on the card in this placement only: the default placement on the B70, with `-lm mmap`. It
  says nothing about the host experts (the line does not count them), another card, or another placement;
- it is one run on one build.

GPT-OSS 20B B50 row:
- class: lead run, once, of a build of `5034b7549`, `=1`, `-lm mmap`;
- line and records: `docs/backend/data/lazy-reclaim/t12-parity/parity-gptoss-b50-5034b7549.line`, `.run` and
  `.chain.out`;
- the run: `CMD_RC=0`, the answer line on a line of its own (`parity-gptoss-b50-5034b7549.answer`), 0 kernel GPU
  lines, peak host backing 15.0 GiB, one `ninja` running when it started;
- the scoring: one line, `partition ok`, 0 `SKIPPED` and 0 `FAILED` lines, 0 ` differ=[1-9]` lines;
- driver: `26.44.40734.10-1~26.04~ppa2`, from the arm record (`.chain.out`).

Inkling-2-Mini B70 rows:
- class: lead runs, once each, of a build of `a86de6f4c` and of a build of `6bee32d88`, `=1`, `-lm mmap -c 8192`;
- line and records: `docs/backend/data/lazy-reclaim/t12-parity/parity-inkling-b70-<commit>.line`, `.answer`, `.run`
  and `.chain.out`;
- the runs: `CMD_RC=0`, 0 kernel GPU lines, peak host backing 13.7 GiB (`a86de6f4c`) and 13.3 GiB (`6bee32d88`);
- the streams: each run captured stdout and stderr into one log, not apart as the Inkling command above writes them.
  So the answer was not scored with the gate's regex: a stderr line follows `1, 2, 3, 4, 5,` on the same line, and
  the continuation `6, 7, 8, 9, 10,` stands on a line of its own. The `.answer` files hold both lines, so the digits
  do run through 10;
- the scoring: one line, `partition ok`, `equal + differ = compared`, 0 `SKIPPED` and 0 `FAILED` lines, 0
  ` differ=[1-9]` lines;
- driver: `26.44.40734.10-1~26.04~ppa2`, from the arm record (`.chain.out`);
- its 6144 device experts are 24 layers x 128 experts x 2 tensors (`ffn_gate_up_exps`, `ffn_down_exps`).

Qwen3.8 Flash B70 row:
- class: lead run, once, of a build of `6bee32d88`, `=1`, `-lm mmap`;
- line and records: `docs/backend/data/lazy-reclaim/t12-parity/parity-qwen-b70-6bee32d88.line`, `.answer`, `.run`
  and `.chain.out`;
- the run: `CMD_RC=0`, 0 kernel GPU lines, peak host backing 61.6 GiB;
- the answer: the model spent its `-n 48` tokens thinking, and the answer stops after `1`
  (`parity-qwen-b70-6bee32d88.answer`). The parity line is printed at model teardown, from the device and mapped
  bytes, and does not depend on the answer;
- the scoring: one line, `partition ok`, `equal + differ = compared`, 0 `SKIPPED` and 0 `FAILED` lines, 0
  ` differ=[1-9]` lines;
- driver: `26.44.40734.10-1~26.04~ppa2`, from the arm record (`.chain.out`).

Why `shared=1024` of 6144: a compared expert counts as `shared` when the cache entry does not own its storage alone.
That is, it has a `storage_owner` (storage it shares with other entries), it is a pool slot (`pool_allocated`), or its
`direct_alloc_owner` is not exactly the entry's own device-VRAM block. On a device expert, a `storage_owner` is set
when S1-PRELOAD stages a whole expert tensor into one allocation (`direct_stage_expert_tensor`).
`register_host_expert[_owned]` sets one too, but only on host entries (`HOST_PINNED` or `HOST_MMAP`), which the line
does not count. Each entry is still compared once, over its own bytes, however many members share the
allocation. The line does not say which 1024 entries they are, nor which of the three reasons applies to each, so
it does not say how many have an owner of their own. A bulk-staged tensor contributes all 128 of its experts, and
1024 is eight such tensors, but reading has not established that they are bulk-staged, or which eight.

Positive control (`flip`, on Inkling-2-Mini on the B70, the cheapest model whose `=1` arm showed `compared >= 1`):
- class: lead runs, once each, of a build of `a86de6f4c` and of a build of `6bee32d88`;
- line and records: `docs/backend/data/lazy-reclaim/t12-parity/flip-inkling-b70-<commit>.line`, `.answer`, `.run`
  and `.chain.out`;
- the runs: `CMD_RC=0`, 0 kernel GPU lines, peak host backing 13.9 GiB (`a86de6f4c`) and 13.3 GiB (`6bee32d88`);
- the streams: merged into one log, as in the `=1` runs, so the answer was not scored with the gate's regex (both
  answer lines are in the `.answer` files);
- driver: `26.44.40734.10-1~26.04~ppa2`, from the arm record (`.chain.out`);
- on both builds the line is that build's `=1` line with `equal=6143 differ=1` (`compared=6144`, `differ_owned=0`,
  so the flipped expert was a `shared` one), with the same partition. The control is met on the current read path:
  the compare path sees a one-byte difference.

### Bounce (part b)

| card | build | bytes | submit_us | direct_submit_us | gbps | direct_gbps | staged_h2d_delta | cold_us | cold_gbps | resident_before | direct_write | driver | binary rc |
|------|-------|-------|-----------|------------------|------|-------------|------------------|---------|-----------|-----------------|--------------|--------|-----------|
| B50 (`level_zero:1`) | `6bee32d88` | 4194304 | 412.2 | 3.3 | 9.94 | 26.50 | 0 | 2322.2 | 1.80 | 0/16384 | 1 | 26.44.40734.10 | 0 |
| B70 (`level_zero:0`) | `6bee32d88` | 4194304 | 405.0 | 3.4 | 10.11 | 26.02 | 0 | 2600.4 | 1.61 | 0/16384 | 1 | 26.44.40734.10 | 1: five other cases failed; the probe case passed |

Both rows:
- class: lead runs, once each, of a build of `6bee32d88`, with no `ninja` running when each started and a host load
  of 7.2 (B50) and 9.5 (B70). They are single runs under the host's permanent load: figures for orientation, not
  baselines;
- line and records: `docs/backend/data/lazy-reclaim/t12-parity/bounce-<card>-6bee32d88.line`, `.cases`, `.run` and
  `.chain.out`;
- `staged_h2d_delta=0` on both, as the decision rule requires, and `resident_before=0/16384` with `direct_write=1`,
  so the cold figures are cold;
- `alloc_us` was 1.7 (B50) and 1.4 (B70), and `probed_gbps` 0.00 on both, as in a fixture that loads no model.

The B50 row is the ctest registration's run (`sycl-moe-expert-loan`), which exited 0 with `ALL TESTS PASSED`. The B70
row is the same binary run by hand on the B70, which exited 1. Five of its 52 cases failed, each with a
`FAILED: the WEIGHT zone took ...` message about 1 MiB fillers stopping at 16384 (16 GiB), less than the B70's room:
- `refill_drops_an_unpreparable_triplet`;
- `refill_returns_a_partial_bulk_refills_leftovers_per_graph`;
- `refill_returns_a_refused_bulk_refills_loan_per_graph`;
- `admit_is_busy_while_lent_or_the_zone_is_full`;
- `evict_room_is_not_an_admit_in_the_same_call`.

Those cases are older than the bounce probe, they are not this spike's, and `llama.cpp-kkid` tracks all five. The
probe's own case printed `PASSED` (`bounce-b70-6bee32d88.cases`), so its line is a valid B70 measurement. The arm was
not a clean exit.

### Copy worker verdict

The candidates, and the rule that picks one:

- (i) the calling thread: `memcpy`, then an async H2D that depends on nothing but the H2D chain, with no host wait. The
  v1 for a swap boundary that moves a few triplets. This is what the probe measures.
- (ii) a `cpu_job_signal` host-signalled Level Zero event: the `memcpy` runs on a pool thread and the H2D depends on
  the signal. Its pool is per compute stream, and recycling a slot needs a flush event waited on host.
- (iii) a `host_task` on the BCS queue. Excluded unless the spike shows that `unified_cache_note_host_task` and the
  stall of the commands queued behind it are acceptable; this spike does not exercise it.

The rule, in bytes, from the bounce row's own figures:
- The probe's `submit_us` is per 4 MiB chunk (`bytes=4194304`). A window that moves `B` bytes costs the submitting
  thread about `submit_us x B / 4194304` µs. Experts are not chunks: the recorded Inkling line averages
  `bytes / compared` = 19619905536 / 6144, about 3.19 MB per entry.
- The calling thread (i) keeps up only if it submits a chunk faster than the link moves one. A chunk takes
  `4194304 / (direct_gbps x 1e3)` µs at the pinned rate (`gbps` is bytes per nanosecond, as the probe computes it).
  If `submit_us` is above that, the thread, not the link, bounds the bounce, and the stream phase must use (ii).
- Whether (i)'s submit time also fits inside a window's compute time needs a window time that this doc does not
  measure and no committed file it cites gives. That test belongs to the stream-phase task, which must measure the
  window first.

The rule applied to the two bounce rows:
- A chunk's link time at the pinned rate is `4194304 / (26.50 x 1e3)` = 158 µs on the B50 and
  `4194304 / (26.02 x 1e3)` = 161 µs on the B70. `submit_us` is 412.2 µs on the B50, 2.60 times its chunk time
  (412.2 / 158.3), and 405.0 µs on the B70, 2.51 times (405.0 / 161.2). So on both cards the submitting thread, not
  the link, bounds the bounce, and by this rule the stream phase must use (ii).
- The rows agree with that reading: `gbps` (9.94, 10.11) is close to `4194304 / submit_us` (10.2, 10.4 GB/s), and
  `submit_us - direct_submit_us` (408.9, 401.6 µs) is nearly all `memcpy`. The H2D submit alone is 3.3 and 3.4 µs.
- Scaled by bytes: an Inkling expert (3193344 bytes, from its line's `bytes / compared`) costs the submitting thread
  about 314 µs on the B50 and 308 µs on the B70. A Qwen3.8 expert (921600 bytes, from its line) costs about 89 µs on
  the B70.
- Cold, with none of the file's pages cached, a chunk took 2322.2 µs (B50) and 2600.4 µs (B70): 5.6 and 6.4 times the
  warm submit.

These are single runs under the permanent host load. They orient the stream-phase task; they are not baselines.

## Decision rules

- `differ == 0` on every model and card where `compared > 0` is the precondition for every drop task, scored with the
  ` differ=[1-9]` command above. If not, the drop is not built, whatever `shared` or `differ_owned` says. `shared`
  only says where to look: a `differ` on an entry without its own owner can be a range reused after the copy-out (see
  Lifetime above), and finding that out is the follow-up's work, not a pass.
- `differ_owned` is the attribution read, not the pass test. When it is above 0 on a `=1` run, that run's failure
  needs no follow-up to rule out a reused range: an expert that owns its storage cannot have been reused, so its
  device bytes really differ from the mapping.
- A model qualifies for the drop when its `compared - shared - differ_owned > 0`: it has device experts that match
  the mapping and own their storage alone, so dropping one gives its room back. Record in the parity table which
  models qualify. The measured rows read this way:
  - Inkling-2-Mini on the B70: every device expert was compared, with 0 `differ`, so 5120 of its 6144 qualify; its
    1024 `shared` experts match the mapping but cannot give their room back on their own;
  - Qwen3.8 Flash on the B70: every one of its 13983 device experts was compared, with 0 `differ` and 0 `shared`, so
    all 13983 qualify;
  - the first rule holds on every measured row with `compared > 0`: Inkling-2-Mini and Qwen3.8 Flash, both on the
    B70. Neither model was measured on the B50.
- `compared > 0` on at least one model and card, and a `flip` run with `compared >= 1` and `differ >= 1`, or the
  probe proves nothing. A model whose device experts are all
  `not_aos` (GPT-OSS) is neither qualified nor disqualified: the drop tasks may not drop its experts on this
  instrument's evidence, and only the layout-aware parity follow-up can decide it. If `compared == 0` with
  `not_aos > 0` on every model, no drop task is planned on this spike's evidence. `compared == 0` with most of
  `device_experts` under `not_mapped` means the experts were not sourced from a mapping on that load: check the
  load mode before reading anything else. `device_experts == 0` means the slot had no device experts at teardown:
  a report that ran after the reclaim, or a model with none on that card.
- `staged_h2d_delta` must be 0. If not, the mapped bounce routes its H2D through `mem_copy_direct_submit` with the stage
  as the source.

## Known limit

The mapping is `MAP_SHARED`, so it shows a later rewrite of the model file. A model file replaced on disk while the
model is loaded makes a dropped expert come back wrong. This spike records the limit; the drop does not guard it.
