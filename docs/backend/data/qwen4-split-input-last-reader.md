# Last reader of each Qwen4 decode split input (C1, `llama.cpp-9u0w`)

Identification for C2 (`llama.cpp-h2gj`). Nothing here changes a fence, a wait or a copy. Each statement is
marked **code** (read from source at the file:line given), **archive** (seen in
`q4r-ple-8d264ae8b0/ple-replay/transfers.json`, decode graph 10) or **UNKNOWN**. The join
`.codescout/measurements/q4r-c1-join-8d264ae8b0.json` keeps `last_use_ns`, `producer_completion_ns` and
`device_ns` null: the archive has no stamp of the last read or of the producer's completion, so those stay
UNKNOWN. Wall figures are upper bounds from the C1 comments (`llama.cpp-9u0w` c-gx1q, c-j0rg), trace overhead
included, never savings. Line numbers are those of `ad5cbb6e10`.

## How the scheduler makes and guards a copy

- **One copy per (source, backend), shared by every later reader.** `ggml/src/ggml-backend.cpp:2717-2765`: the
  copy is made once, and every later node on that backend that reads the same source is rewritten to it. So
  "last reader" means the last node on the split backend in graph order, not the first split's. (code)
- **The copy is a graph node of its split**, so the allocator may reuse its backing after the last reader.
  (code, `ggml-backend.cpp` split graph build) The cross-graph guard is the end of `llama_decode`: the next
  graph is not planned until `graph_compute` has returned and the scheduler is synchronized
  (`src/llama-context.cpp:4748`, `:7596`). Reuse of the copy backing inside one graph beyond the last reader
  is UNKNOWN: not traced through the allocator.
- **Overwrite protection today, per copy** (`ggml-backend.cpp:3112-3180`, `ggml_backend_sched_copy_input`):
  1. `slot_reuse`: the split backend is drained before the copy is overwritten (`events` are NULL when the
     scheduler is not parallel, so this is a queue sync, not an event wait). (code)
  2. `cpy_tensor_async` is NULL for the CPU backend (`ggml-cpu.cpp:202`) and for SYCL
     (`ggml-sycl.cpp:137935`, the entry is commented out), so the copy takes the `sync` fallback:
     `copy_src` (producer backend drained), `copy_dst` (consumer backend drained), blocking
     `ggml_backend_tensor_copy`. (code) All 24 SET_ROWS legs and all 160 k-pool H2D legs in the archive are mode
     `sync`. (archive)
  3. A split with no inputs syncs the previous backend first (`split_reuse`, `ggml-backend.cpp:3306-3312`). (code)
- **Completion proof for a SYCL producer** is `copy_src` -> `ggml_backend_sycl_synchronize`
  (`ggml-sycl.cpp:110894`): it waits for the stream, then throws asynchronous exceptions. The D2H itself is a
  `get_tensor` that waits again. (code)
- **Completion proof for a CPU producer** is the return of its split: `ggml_backend_cpu_graph_compute` is
  synchronous. (code, `ggml-cpu.cpp:172`)
- **Where a late producer error surfaces.** A failed SYCL drain latches the failure
  (`ggml_sycl_async_failure_record`) and logs `[SYCL-ASYNC-FAILURE]`, but `synchronize` returns void: the copy
  and the CPU consumer in the same split still run on invalid data. The next `ggml_backend_sycl_graph_compute`
  is refused, `compute_splits` returns `GGML_STATUS_FAILED`, and `llama_decode` returns -3
  (`llama-context.cpp:7596-7599`). A lost device ends the process. (code) A CPU producer cannot fail late: its
  status returns from `compute_splits` at once. (code)

## Per-site table (decode, layer 3 shown; the shape repeats every 10 splits)

| Input copy | Source (backend) | Readers in graph order | Last reader | Completion proof today | Archive size and mode |
| --- | --- | --- | --- | --- | --- |
| SET_ROWS source `_(reshaped)_(view)` (index-K cache write) | `concat(k_raw, zero)` reshaped, SYCL0, `qwen4exp.cpp:1047-1052` | the one view `cpy_k` makes (`llama-kv-cache.cpp:1771-1803`) | SET_ROWS into `cache_idx_k_lN`, CPU, same split (code) | `copy_src` SYCL sync, then blocking D2H | 1,024 B, `sync` (archive) |
| k-pool member views, 4 per layer | CPU `gather_key_gate` rows reshaped to `[128,4,count]`, `qwen4-kpool.h` | each view read once: slice 0 by `ggml_cont`, slices 1-3 by the ADD chain (code) | the ADD or CONT on SYCL0 in the next split (code) | CPU split return, then `slot_reuse` and `copy_dst` SYCL syncs per edge | 4 x 512 B, `sync` (archive) |
| `indexer_pool_k_new` | SYCL0, `qwen4exp.cpp:1066` | only `kpool_cache.scatter_pooled` (code, `:1070`) | the CPU SET_ROWS into the pooled view of `cache_idx_k` | `copy_src` SYCL sync | 512 B D2H (archive) |
| `indexer_k` | CPU `gather_pooled`, `qwen4exp.cpp:1073` | only `ggml_lightning_indexer` (code, `build_qsa_mask`) | the indexer on SYCL0 | CPU split return, two SYCL syncs | 229,376 B H2D (archive) |
| `Kcur` view | SYCL0 (rope output) | only the `cpy_k` SET_ROWS into `cache_k_lN` (code); the attention reads the cache | that SET_ROWS, CPU | `copy_src` SYCL sync | 2,048 B D2H (archive) |
| `Vcur` view | SYCL0 | only the `cpy_v` SET_ROWS into `cache_v_lN` (code, `llama-kv-cache.cpp:1838`) | that SET_ROWS, CPU | `copy_src` SYCL sync | 2,048 B D2H (archive) |
| `kq_mask_qsa` | SYCL0, `qwen4exp.cpp:1285-1300` | only `build_attn_mha` (code) | the attention node on CPU | `copy_src` SYCL sync | 3,584 B D2H (archive) |
| `attn_pregate` | CPU attention, `qwen4exp.cpp:1387` | one reshape feeding `ggml_mul` with the gate sigmoid (code) | that MUL on SYCL0 | CPU split return, two SYCL syncs | 16,384 B H2D (archive) |

The six SET_ROWS sites are layers 3, 7, 11, 15, 19 and 23. Layers 27, 31, 35 and 39 have the same shape.
Every row above has one reader of the copy; no node later than that reader on the same backend reads it
(code, by reading the builders). `tests/test-qwen4-kpool.cpp` `check_layout` pins one view per k-pool slice and
`check_split` pins the number of scheduler inputs, so a second reader of a k-pool view breaks that test (RED
run: an extra reader of slice 0 in `qwen4_kpool_mean` aborted `check_split` at its input-count assert). No
test pins the other rows: that is UNKNOWN beyond this reading.

## C2 list

Wall figures are upper bounds (trace overhead included), not savings. Prompt shares are outside this list.

| Site | Class | Reason | Wall ceiling, decode |
| --- | --- | --- | --- |
| SET_ROWS source into `cache_idx_k_lN`, `Kcur`, `Vcur` | **needs an event instead of a host wait** | Consumer is a CPU op on host memory, the producer a SYCL kernel, and `cpy_tensor_async` is NULL, so the wait cannot be dropped without a producer event the CPU split can wait on. Single reader, so the copy needs no later fence. | six SET_ROWS ~116 ms; all ten 228.4 ms (128.7 ms of it in scheduler syncs); `Kcur` 129.0; `Vcur` 73.8 |
| `indexer_pool_k_new` | needs an event | Same shape: SYCL producer, CPU scatter, single reader. | 96.7 ms |
| `kq_mask_qsa` | needs an event | Same shape into the CPU attention. | 81.3 ms |
| k-pool member views (4 x 512 B) | **elision possible in principle** | One CPU source, four read-once views of one dense buffer. The packed path (`qwen4_pack_kpool`, `count <= 129`; the switch was removed on 2026-12-23 in `llama.cpp-afvr`, and `LLAMA_QWEN4_KPOOL_CPU` replaces it, on by default since 2026-12-24) sends one transfer in place of four; the archive shows four, so it was not on. Removing the transfer itself needs an addressable CPU buffer for the device, which placement forbids (no GPU reads of host memory). | 344.6 ms |
| `indexer_k`, `attn_pregate` | **leave alone** until the per-edge host cost is priced | Real bytes (229,376 or 262,144 B, and 16,384 B) from a CPU producer, so there is no producer event to wait for. The time is mostly neither a recorded wait nor explained by the bytes, see below. | 131.3 and 100.6 ms |

## What an event could reach, and what it could not

Host edge time of the traced decode (**archive**, 127 steps, 16,764 edges, 7,424.4 ms of decode):

| Part | ms | Share of the edges | Share of decode |
| --- | --- | --- | --- |
| All edges | 1,249.9 | 100% | 16.8% |
| Inside any recorded wait | 424.8 | 34.0% | 5.7% |
| of which `copy_src`, the wait for the producer | 198.7 | 15.9% | 2.7% |
| Outside every recorded wait | 825.1 | 66.0% | 11.1% |

The time per edge hardly follows the bytes: 104.5 us for 4 B (`inp_tokens`), 67.8 for 512 B (k-pool view), 79.2 for
16,384 B (`attn_pregate`), 104.4 for 262,144 B (`indexer_k`). About 49 us per edge lies outside every recorded wait.
This run had `GGML_SYCL_MOE_IDS_COPY_TRACE=5`, which prints several lines per edge, so an unknown part of it is the
trace itself. Consequences for C2:

- Replacing the producer wait with an event can reach at most the 198.7 ms of `copy_src`, and only where the CPU split
  has other work to do in the meantime.
- Fewer edges removes the fixed cost as well. That favours packing the k-pool views (three of four edges).
- Price the fixed cost per edge without the per-edge trace before changing any wait.

Held back from every row: `last_use_ns`, `producer_completion_ns` (UNKNOWN), and any claim about the DMA cost
(`copy_src` is host time inside the wait, not DMA time).
