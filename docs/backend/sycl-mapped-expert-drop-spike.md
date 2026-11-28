# Spike: can a device expert be dropped to its file mapping?

A planned eviction mode would **drop** a clean device expert when it is evicted, not write it back to the host: if
the model file's mapping still holds exactly the bytes the device copy was staged from, the eviction loses nothing,
and the expert comes back later from the mapping through a pinned staging bounce. This spike answers two questions
before any of that is built:

- (a) Does a device AOS expert staged from the mapping still hold exactly the mapped file bytes when it is evicted?
  Which canonical models have device experts it applies to?
- (b) What does the bounce cost: a `memcpy` from the mapping into a pinned `EXPERT_STAGING` stage, then one H2D from
  the stage, with no host wait on an event between the two? Which thread should run it?

Status: **the instruments are built; every measured cell below is lead run pending.** Nothing in the tables is an
estimate.

## What reading already settles (part a, at staging time)

- An AOS expert staged with a null `fill_fn` takes the plain copy branch of `unified_cache::direct_stage_expert`: one
  `mem_copy_async` of `src_size` bytes from `src_ptr`, and the entry records `entry.src_ptr = src_ptr`. The device
  entry's size may be larger than `src_size` (`ggml_sycl_expert_stage_bytes` pads an AOS member to its triplet's
  slot), and that tail is zero-filled.
- S1-PRELOAD passes `tensor->data + e * nb[2]` as the source. With `-lm mmap` the tensor sits in a `SYCL_Mapped`
  buffer whose segments are mapped `PROT_READ`, `MAP_SHARED`, so nothing in the process can write them.
- So at staging time the device bytes `[0, nb[2])` equal the file range. The expert's cache key carries that length
  as `ggml_sycl_cache_id::nbytes` (`nb[2]`), which is what the parity report compares.

What reading cannot settle, and the device runs measure: that nothing writes those device bytes afterwards (a reorder
in place, a SoA conversion over the same storage, a requantisation), which models keep their device experts AOS and
individually owned (`GGML_SYCL_UNIFIED_SOA` defaults on), and whether every such expert's source lies in a live
`FILE_MAPPED` reservation.

## Instrument 1: the parity report

`unified_cache::report_expert_mapped_parity(base, size)` (`ggml/src/ggml-sycl/unified-cache.cpp`), called from
`ggml_backend_sycl_mapped_buffer_free_buffer` (`ggml/src/ggml-sycl/ggml-sycl.cpp`) before the buffer's mapping owner is
released. `llama_model`'s destructor frees the model's buffers before the SYCL unload hook reclaims its cache entries,
so the device experts are still in the cache when it runs.

- `GGML_SYCL_EXPERT_MAPPED_PARITY` unset, empty or `0`: off. The buffer's free reads the gate
  (`unified_cache_expert_mapped_parity_mode`) before it looks up any cache, with the device recorded in the buffer at
  creation, so with the gate off a freed mapping costs one `getenv` and nothing else. The report reads the gate through
  the same function.
- `GGML_SYCL_EXPERT_MAPPED_PARITY=1`: for each live (not retired, not `FAILED` or `EVICTING`) device `MOE_EXPERT` entry,
  under `direct_stage_mutex_` and `rw_mutex_` shared, it copies out the source pointer, the compare length, the
  entry's ready and last-write events, a bulk allocation's `storage_owner` and a handle for the device bytes. With both
  locks dropped it reads each one back over the DMA queue into one pinned `EXPERT_STAGING` stage, waits, and
  `memcmp`s it with the mapping. The wait is a teardown diagnostic's. It prints `[EXPERT-PARITY-SKIPPED]` instead of
  a parity line, and counts none of that mapping's experts, when a graph is computing or when no pinned stage can be
  allocated for the read-back. A read-back that throws prints `[EXPERT-PARITY-FAILED]` and ends the process through
  the backend's fatal exit.
- Lifetime: for an entry with its own owner the handle is a copy of its `direct_alloc_owner`, which keeps the
  allocation alive. Every entry without its own `direct_alloc_owner` (an arena range, a pool slot, a bulk
  allocation's member) gets a chunk lease, which keeps the chunk mapped but not the entry's range: if the entry is
  retired after the locks drop and its range reused, the read-back reads the new bytes and counts `differ`, never a
  use-after-free. Every such entry counts under `shared`. The read-back is ordered after the events captured under
  the locks only, not after a write made later. A `differ` on an entry that owns its storage cannot be a reuse, so it
  is counted again as `differ_owned`.
- `GGML_SYCL_EXPERT_MAPPED_PARITY=flip`: the same, and one byte of the first read-back is flipped before its compare,
  so `differ >= 1`. A `flip` run that prints `differ=0` means the probe is broken. If the flipped expert owns its
  storage, the flip run also prints `differ_owned=1`; score `differ_owned` on the `=1` runs only.

It prints one WARN line per freed mapping:

```
[EXPERT-MAPPED-PARITY] device=N compared=C equal=E differ=D not_aos=A not_mapped=M shared=S bytes=B differ_owned=O
```

| field | meaning |
|-------|---------|
| `compared` | AOS device experts whose source lies in this mapping, read back and compared |
| `equal` / `differ` | of those, how many match the mapping byte for byte over the tensor's bytes per expert |
| `not_aos` | device experts whose source lies in this mapping but whose layout is not AOS: the drop does not apply |
| `not_mapped` | device experts whose source lies in no live `FILE_MAPPED` reservation, or runs past this one's end; read it from the run's first line |
| `shared` | of `compared`, how many do not own their storage alone (the loan's own refusal: a bulk allocation, a pool slot, an owner that is not exactly the entry): the drop cannot give their room back on its own |
| `bytes` | the bytes compared |
| `differ_owned` | of `differ`, how many are on experts that own their storage (not `shared`): these cannot be a range reused after the copy-out. An attribution read, not the pass test |

A multi-file model (Qwen3.8 Flash has six) frees one mapping per file and prints one line per file. An expert is
attributed to the mapping its source lies in, so **sum** `compared`, `equal`, `differ`, `not_aos`, `shared`, `bytes`
and `differ_owned` over the lines. Read `not_mapped` from the run's **first** `[EXPERT-MAPPED-PARITY]` line, and do
not sum it: a file's reservation is released when its buffer is freed, and a device expert does not hold its
mapping, so every device expert of a file already freed counts as not mapped on each later line. On the first line
every mapping is still live, so its `not_mapped` counts only the experts whose source no mapping ever held.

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
(`source scripts/sycl-host-backing.sh; sycl_gpu_host_backing_gib`), no `-c`, no `-ngl`.

Parity, one run per model and card. The lines to read are `grep 'EXPERT-MAPPED-PARITY' <log>` (`grep -c` >= 1). On
every `=1` run:

- the pass test: `grep 'EXPERT-MAPPED-PARITY' <log> | grep -c ' differ=[1-9]'` must print 0 (the leading space keeps
  it off `differ_owned=`);
- `grep -c 'EXPERT-PARITY-SKIPPED' <log>` must print 0: a skipped line means that mapping's experts were not counted;
- `grep -c 'EXPERT-PARITY-FAILED' <log>` must print 0;
- `differ_owned` is then read for attribution only: on a failed run it says whether the differ can be a reused range.


```bash
GGML_SYCL_EXPERT_MAPPED_PARITY=1 ONEAPI_DEVICE_SELECTOR=level_zero:1 timeout 900 ./build/bin/llama-cli -m /models/gpt-oss-20b-mxfp4.gguf -lm mmap -st --simple-io --no-display-prompt --chat-template-kwargs '{"reasoning_effort":"medium"}' --reasoning-format none --reasoning-budget 0 -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 48 --seed 42 --temp 0 2>&1 | tee <log>
GGML_SYCL_EXPERT_MAPPED_PARITY=1 ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 900 ./build/bin/llama-cli -m /models/Qwen3.8-Flash-Next-GGUF/exps-IQ4_NL/Qwen3.8-Flash-Next-exps-IQ4_NL-00001-of-00006.gguf -lm mmap -st --simple-io --no-display-prompt -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 48 --seed 42 --temp 0 2>&1 | tee <log>
GGML_SYCL_EXPERT_MAPPED_PARITY=1 ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 900 ./build/bin/llama-cli -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -lm mmap -st --simple-io --no-display-prompt -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 48 --seed 42 --temp 0 2>&1 | tee <log>
```

The positive control, one run in total: the GPT-OSS B50 command with `GGML_SYCL_EXPERT_MAPPED_PARITY=flip`. It must
print `differ=` >= 1 on a line with `compared=` >= 1.

The bounce, B50 (the registration pins `level_zero:1`); the line is `grep 'BOUNCE-PROBE' <log>`, and the run exits 0:

```bash
ctest --test-dir build -R '^sycl-moe-expert-loan$' -V 2>&1 | tee <log>
```

The bounce on the B70 is the same binary pinned there, with the registration's environment, run from the repository
root (an ext4 directory, so the cold pass is cold). It runs the whole loan suite on that card, which its registration
does not; whether to run it is the lead's call, and without it the B70 bounce row stays empty. A run with no
`[BOUNCE-PROBE]` line measured nothing (without `setvars.sh` the binary prints SKIP and exits 0):

```bash
source /opt/intel/oneapi/setvars.sh --force; ONEAPI_DEVICE_SELECTOR=level_zero:0 GGML_SYCL_STRICT_LEASES=1 timeout 300 ./build/bin/test-moe-expert-loan 2>&1 | tee <log>
```

The driver version for each row: `dpkg -l libze-intel-gpu1 | tail -1`.

## Results

### Parity (part a)

| model | card | compared | equal | differ (pass: 0) | differ_owned (attribution) | not_aos | not_mapped | shared | driver | verdict |
|-------|------|----------|-------|--------|--------------|---------|------------|--------|--------|---------|
| GPT-OSS 20B MXFP4 | B50 (`level_zero:1`) | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending |
| Qwen3.8 Flash IQ4_NL | B70 (`level_zero:0`) | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending |
| Inkling-2-Mini UD-Q8_K_XL | B70 (`level_zero:0`) | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending |

Positive control (`flip`, GPT-OSS 20B on the B50): compared lead run pending, differ lead run pending.

### Bounce (part b)

| card | bytes | submit_us | gbps | direct_gbps | staged_h2d_delta | cold_us | cold_gbps | resident_before | driver |
|------|-------|-----------|------|-------------|------------------|---------|-----------|-----------------|--------|
| B50 (`level_zero:1`) | 4194304 | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending |
| B70 (`level_zero:0`) | 4194304 | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending | lead run pending |

### Copy worker verdict

Lead run pending. The candidates, and the rule that picks one:

- (i) the calling thread: `memcpy`, then an async H2D that depends on nothing but the H2D chain, with no host wait. The
  v1 for a swap boundary that moves a few triplets. This is what the probe measures.
- (ii) a `cpu_job_signal` host-signalled Level Zero event: the `memcpy` runs on a pool thread and the H2D depends on
  the signal. Its pool is per compute stream, and recycling a slot needs a flush event waited on host.
- (iii) a `host_task` on the BCS queue. Excluded unless the spike shows that `unified_cache_note_host_task` and the
  stall of the commands queued behind it are acceptable; this spike does not exercise it.

If (i)'s submit time per window (`submit_us` x the experts the window moves) exceeds the window's compute time, the
stream phase must use (ii).

## Decision rules

- `differ == 0` on every model and card where `compared > 0` is the precondition for every drop task, scored with the
  ` differ=[1-9]` command above. If not, the drop is not built, whatever `shared` or `differ_owned` says. `shared`
  only says where to look: a `differ` on an entry without its own owner can be a range reused after the copy-out (see
  Lifetime above), and finding that out is the follow-up's work, not a pass.
- `differ_owned` is the attribution read, not the pass test. When it is above 0 on a `=1` run, that run's failure
  needs no follow-up to rule out a reused range: an expert that owns its storage cannot have been reused, so its
  device bytes really differ from the mapping.
- A model qualifies for the drop when its summed `compared - shared - differ_owned > 0`: it has device experts that
  match the mapping and own their storage alone, so dropping one gives its room back. Record in the parity table
  which models qualify.
- `compared > 0` on at least one model and card, or the probe proves nothing. `compared == 0` with `not_aos > 0`
  everywhere means the drop never applies, and no further drop task is planned. `compared == 0` with the summed
  counts and the first line's `not_mapped` all 0 means the hook ran after the device entries were gone: move it to a
  point where both the entries and the mapping are live, and run again. (A later line's `not_mapped` can be above 0
  even then, from an earlier file's released mapping, so it does not count against this rule.)
- `staged_h2d_delta` must be 0. If not, the mapped bounce routes its H2D through `mem_copy_direct_submit` with the stage
  as the source.

## Known limit

The mapping is `MAP_SHARED`, so it shows a later rewrite of the model file. A model file replaced on disk while the
model is loaded makes a dropped expert come back wrong. This spike records the limit; the drop does not guard it.
