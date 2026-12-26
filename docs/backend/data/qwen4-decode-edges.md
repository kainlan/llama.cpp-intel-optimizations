# Which Qwen4 decode scheduler copies can be removed (`llama.cpp-h2gj`)

Scoping only: nothing here changes production code, a default or a fence. Each statement carries one mark.
**archive** is `q4r-ple-8d264ae8b0/ple-replay/transfers.json` (decode graphs 10 to 132, 127 steps, B70, trace
overhead included, never a saving). **code** is read at the file and line given, tree `2bac52ead7`.
**measured** is a device figure from `llama.cpp-afvr` / `llama.cpp-vmox` (one pair each, packing off first both
times). **host** is `tests/test-qwen4-kpool.cpp` `check_edge_census`, the real scheduler with stand-in backends, which
counts copies and splits and runs no kernel. **inferred** is reasoning no run has checked.

## Device result: an edge costs about 16 us, not 60 to 96 (2026-12-23)

P5 ran on the B70 at `87f6604b57`, 128 predictions, one load per arm, new arm first, on a quiet host. Logits are
byte-identical to the accepted run with graph replay on, and to the plain replay-off run with it off (128 of 128 rows
each). The pin acts: the waits counted under `B8` fall from 192 to 132 a step. Their total time does not: 6.43 against
6.47 ms. The step gets 0.48 ms shorter (paired median, 65% of 127 steps), 1.6% over the 127 steps.

| arm, replay on | median step ms (steps 30 to 125) | `B8` waits | `B8` ms |
| --- | ---: | ---: | ---: |
| default, `31dae81e77` | 36.59 | 192 | 6.39 |
| default, `6b47c83032` | 36.04 | 192 | 6.45 |
| default, `87f6604b57` | 34.90 | 192 | 6.47 |
| packing, `31dae81e77` | 34.26 | 132 | 6.40 |
| P5, `87f6604b57` | 34.32 | 132 | 6.43 |

Every arm in the table ran with the same settings: `-t 4 -tb 16`, the default context, `LLAMA_KV_ROWS_DISABLE=1` (the
masked attention form), `LLAMA_QWEN4_PLE_IM2COL=1`, `LLAMA_QWEN4_PLE_OVERLAP=1`, `GGML_SYCL_F16_DOT4=tiled`,
`GGML_SYCL_CPU_Q8_ROW_GROUPS=1`, `GGML_CPU_FA_F16_ROWS=1`, `GGML_SYCL_MOE_PP_Q8_0_HYBRID=1`,
`GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED=1`, `GGML_SYCL_Q4R_PLACEMENT=1`, `GGML_SYCL_MOE_IDS_COPY_TRACE=1`. None of these is a
default, so 34.90 ms is not the step time of an unconfigured run.

The default alone moves by 1.7 ms between loads, so the 2.42 ms that one pair gave to packing was mostly the slow
default load beside it. Packing and P5 end at the same step time. The quiet pair gives 0.48/30 = 16 us an edge, and even
that is one pair. **Every ceiling below was computed with 60 to 96 us and is about five times too high.**

Decisions (`llama.cpp-h2gj`): P5 stays as an opt-in and replaces packing (since 2026-12-24 it is the default, see the P5
section). P1 (20 edges, about 0.3 ms, 31 MB more host
compute buffer at a 512-token micro-batch) and P2 (23 exposed edges, about 0.4 ms, not bit exact) are not admitted, and
neither are P3, P4 and P7. P1 is written but not built (branch `q4r-gbfv`, `1880c12fcf`). Data:
`qwen4-b70-kpool-cpu-87f6604b57.tsv`.

## Price of one edge (superseded by the result above)

Packing the k-pool views removed about 30 of 132 copies a step. It saved 2.42 ms a step with graph replay on and 1.79 ms
with it off (**measured**). That is 60 to 96 us per edge (1.79/30 to 2.88/30), whatever the bytes: the archive shows
104 us for 4 B and 104 us for 262,144 B. A decode step is 58.5 ms traced (7,424 ms / 127), the 132 edges 9.84 ms of it
(**archive**), so every number below is a **ceiling**: edges removed times 60 to 96 us.

## 1. Every input copy of one steady decode step

The archive has 132 scheduler inputs in every decode graph (127 graphs, 16,764 edges, the sum is exact). All ten
attention layers (3, 7, ..., 39) have their KV on the host: the run is at the implicit 1,048,576 context, so **there is
no device-KV layer in the archive**. The packing was off, so the k-pool views are four copies. Source and destination
are backends: D2H is `SYCL0` to `CPU`, H2D the reverse.

Per attention layer, ten layers, twelve copies each (120):

| # | Source tensor (role) | Dir | Bytes | Reader | Why the boundary exists | us/edge | Mode |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| 1 | `concat(k_raw, 0)` reshaped (new raw indexer key row) | D2H | 1,024 | `SET_ROWS` into `cache_idx_k_lN` | the indexer key cache is a host tier tensor | 179.8 | sync |
| 2-5 | four slices of the gathered raw rows (k-pool members) | H2D | 4 x 512 | cont / ADD chain of the pooling mean | the gather reads host rows; the mean runs on the device only because the next op, the norm, has a device weight (code, scheduler expand pass) | 67.8 | sync |
| 6 | `indexer_pool_k_new` | D2H | 512 | `scatter_pooled` `SET_ROWS` | pooled keys live in the host cache row | 76.2 | sync |
| 7 | `Kcur` view | D2H | 2,048 | `SET_ROWS` into `cache_k_lN` | the attention KV is host tier | 101.5 | sync |
| 8 | `Vcur` view | D2H | 2,048 | `SET_ROWS` into `cache_v_lN` | same | 58.1 | sync |
| 9 | `indexer_k` (every pooled key, `gather_pooled`) | H2D | 229,376 to 262,144 | `ggml_lightning_indexer` | the indexer runs on the device because its query is computed there (device weights); a CPU kernel exists (`ops.cpp:13212`, `ggml-cpu.c:2297`), so this boundary is a placement choice, not a missing kernel | 99 to 104 | sync |
| 10 | `Qcur` permuted copy | D2H | 8,192 | CPU attention | the attention runs on the CPU, where the KV is | 2.2 | prefetch |
| 11 | `kq_mask_qsa` (`n_kv` F16) | D2H | 3,584 to 4,096 | CPU attention | same; made on the device by the indexer | 60 to 65 | sync |
| 12 | `attn_pregate` | H2D | 16,384 | `MUL` with the gate sigmoid | the next op is device | 79.2 | sync |

Once per step, twelve more (12): `inp_tokens` 4 B (104.5 us), `inp_mixed_tokens` 4, `inp_mixed_embd` 8,192 and
`inp_mixed_slots` 8 (alias, 0.1 us, no transfer), `rs_s_copy` 0 B (7.4 us), `ple_embd` 8,192 B (77.9), `leaf_98`,
`inp_pos` 16 B, `leaf_9` 896, `leaf_8` 7,168, `leaf_10` 12, `out_ids` 4 (user inputs, 43 to 62 us each). All are H2D
from a graph input that the scheduler keeps on the CPU. That is 120 + 12 = **132, nothing unattributed**. By mode:
112 sync, 10 prefetch, 7 user, 3 alias (**archive**).

After packing (the removed `LLAMA_QWEN4_PACK_KPOOL=1`, removed 2026-12-23 in `llama.cpp-afvr`; `LLAMA_QWEN4_KPOOL_CPU=1` replaces it with the same 30 copies removed, bit exact, no re-plan, the same step time) rows 2-5 become one copy: nine a layer, **102**
(**measured**: about 30 fewer). Per step the traced edge time is 9.84 ms: SET_ROWS source 1.80, k-pool 2.71, `Kcur`
1.02, `indexer_k` 1.03, `attn_pregate` 0.79, `indexer_pool_k_new` 0.76, `kq_mask` 0.64, `Vcur` 0.58, the twelve per-step
inputs 0.48, `Qcur` 0.02.

**Layer classes, as they show in the archive.**

| Class | Layers | Scheduler copies | Note |
| --- | ---: | ---: | --- |
| host-KV attention | 10 | 12 each (9 after packing) | all of the table above |
| device-KV attention | 0 at this context | would be 0 for K, V, the indexer cache and the attention | its K/V `SET_ROWS`, the indexer cache and the attention all run on the device; it is the case the K1 plan prices, not an edge class |
| non-attention (recurrent) | 30 | 0 | every op stays on `SYCL0` |
| host expert layer | 15 (45 of 120 id requests are `chain`) | 0 | not scheduler copies: the expert ids and results cross through backend legs (`ggml-sycl.cpp:94878..94941`, `:37949`, `:37951` in the archived build, 168 legs a step, plus 34 small ones in `common.hpp`). **UNKNOWN** which of them a scheduler change could ever reach; they are not in the 132 |

Moving the decode attention of the ten host-KV layers to the GPU would remove rows 1, 6-12 (and change 2-5) of the
table, 8 of 9 copies a layer after packing. That waits for `llama.cpp-tlsj`; it is not designed here.

## 2. Can it vanish? The rule that makes each case correct

Two facts of the scheduler decide most of it (code, `ggml/src/ggml-backend.cpp`):

- A copy is made **per source tensor**, views included (`ggml_backend_sched_split_graph`, `hash_id(src)`,
  `:2711-2765`): four views of one device tensor read on the CPU are four copies. One copy needs **one dense source
  tensor and an op on the consumer's side that reads it**: that is why packing adds a `CONT` on the device.
- Ops without a backend get one from their neighbours, GPU first: the expand passes skip the CPU as a source
  (`ggml_backend_sched_split_graph` passes 2-3). Pin an op with `ggml_backend_sched_set_tensor_backend` to place it; every
  op of a chain needs its own pin. `build_attn_mha` already does this for the CPU attention (`llama-graph.cpp:3541`).

| Class | (a) one dense source | (b) producer on the consumer's side | (c) already copied | (d) avoid the split by node order |
| --- | --- | --- | --- | --- |
| 1 raw key row, 7 `Kcur`, 8 `Vcur` | **yes**: three D2H, one SYCL split to one CPU split, 1,024 + 2,048 + 2,048 B | no: the projections are device weights | no | the producers are in different SYCL splits today (inferred), see P1 |
| 2-5 k-pool members | yes (packing) | **yes**: the rows are host data and the four adds and the scale are exact IEEE operations; pinned to the CPU the mean is one copy of 512 B | no | no |
| 6 `indexer_pool_k_new` | no | no: rope and norm weights are device, and CPU and SYCL do not round alike | 3 of 4 steps it is dead work, see P3 | no |
| 9 `indexer_k` | no | **yes**: the pooled keys are host data, `lightning_indexer` and `top_k_mask` have CPU kernels (`ggml-cpu.c:2297`, `:2313`); run them where the keys are and neither the keys nor the mask cross. Not bit equal to the device kernel by construction (reduction order); the selected set is the same while every complete pool is kept (below 2,048 tokens) | yes, m2v2: 473 distinct rows against 58,055 published | no |
| 10 `Qcur` | no | no | already hidden by the prefetch (2.2 us) | no |
| 11 `kq_mask` | with 10 only, which would lose the prefetch | follows row 9: built on the CPU it needs no copy | no | no |
| 12 `attn_pregate` | no | no (gate is a device activation) | no | no |
| per-step inputs | **yes**: seven user copies of one host-built block | n/a | n/a | n/a |

The invariants each answer relies on, and what breaks them:

- *Bit equality.* Copies, views and conts keep bytes. The k-pool mean is `((a+b)+c)+d` then `* 0.25`: five single IEEE
  operations, the same on the CPU and the device if neither contracts (inferred; the device run must pin it, as
  `llama.cpp-vmox` did for packing). A norm, a rope, a `softmax` or a matmul moved across backends is **not** bit
  equal. That bars every (b) move except the mean, and the indexer (P2), whose scores differ but whose selected set does
  not while every complete pool is kept.
- *Host tier ownership.* `SET_ROWS` into a host cache must stay on the CPU (placement rule, plan line 40 "preserve CPU
  KV locality"). Packing the sources never moves the cache.
- *Re-plan.* A node set that differs between the reserve and the decode graph re-plans (`llama.cpp-vmox`: the k-pool
  packing re-planned at its first decode graph and at two rebuilds, and the replay history moved the logits). A change
  must build the **same nodes** for the prompt reserve and for decode, and must pass the replay-off control.
- *Lifetime.* A packed copy has one reader set (rows 1, 7, 8 read it through three views of one CPU `CONT`); the
  producer completion proof stays the `copy_src` drain of the one transfer (`ggml-backend.cpp:3112-3180`).

## 3. Ranked list (edges removed per decode step, then risk)

Baseline 102 (after packing) unless noted. "Ceiling" is edges times 60 to 96 us, a ceiling and not a prediction.

| Rank | Candidate | Copies / step | Re-plans decode? | Risk | Ceiling per step |
| --- | --- | ---: | --- | --- | ---: |
| 1 | **P2** indexer, top-k and mask on the CPU (rows 9, 11; the three `leaf_8/9/10` inputs lose their consumer) | -13 copies, **-23 exposed** (rows 9 and 11 are sync copies, the new query copy is a prefetch like `Qcur`) | no (same nodes in every shape; host-checked) | medium-high: not bit equal, CPU cost grows with the pool count | 1.4 to 2.2 ms |
| 2 | **P5** k-pool mean on the CPU, instead of packing | -30 against the plain 132, 0 against packing | no (host-checked) | low | 1.8 to 2.4 ms, **already measured as packing's price** |
| 3 | **P1** pack the three host cache writers (rows 1, 7, 8), one CPU `CONT`, producers in one split | -20 | no, if built for every `n_tokens` | medium | 1.2 to 1.9 ms |
| 4 | **P3** skip the pooling chain on the 3 of 4 steps that pool nothing | -15 average (-37.5 against plain) | **yes** unless a stable-allocation `ggml_build_forward_select`; replay history risk | high | 0.9 to 1.4 ms average |
| 5 | **P4** one host block for the user inputs (3 of the 7 vanish with P2) | -6 (-3 with P2) | no | medium (shared `llm_graph_input_*`) | 0.36 to 0.58 ms |
| 6 | **P7** expand the pooled-key gather before the indexer query | 0 copies, -20 splits | no | low | unpriced overlap |

P2, P5, P1 and P7 together: 6 copies a layer (host census) and 9 once per step, **69 a step against 132**. The ceilings
do not add (the CPU does more serial work between the copies, and the measured price is of one change at a time), but 63
edges at 60 to 96 us is the outer bound: 3.8 to 6.0 ms of a 58.5 ms step.

Not candidates: anything that moves a weight or a KV cache; the norm, rope, `softmax` or matmul of the pooled chain (device
weights, and not bit equal on the CPU).

### Host census of the same layer (`check_edge_census`)

`tests/test-qwen4-kpool.cpp` builds one attention layer of one decode step with the real scheduler and stand-in
backends: every op is pinned where the archive has it, the k-pool reduction is left to the scheduler like the model,
and the test counts the copies the scheduler makes (**host**: counts only, no kernel runs, so no claim about bits or
time). Reserve at 512 pools, then plan the decode graph with `count` pools:

| Mode | Copies a layer | Splits (skeleton) | Re-plans at count 1 / 129 / 512 | Bytes at 512 pools |
| --- | ---: | ---: | --- | ---: |
| plain (the archive) | 12 | 15 | 0 / 0 / 0 | 4,687,746 |
| pack (`=1`) | 9 | 15 | **1 / 1** / 0 (above 129 it has the plain graph: 12 copies) | 4,687,746 |
| `kpool_cpu` (P5, `LLAMA_QWEN4_KPOOL_CPU=1`) | 9 | 15 | 0 / 0 / 0 | 761,730 |
| `kpool_cpu` + pack | 9 | 15 | 0 / 0 / 0 (the pin wins: the packing is not built on a host layer) | 761,730 |
| `kv_pack` (P1) | 10 | 11 | 0 / 0 / 0 | 4,687,746 |
| `reorder` (P7) | 12 | 13 | 0 / 0 / 0 | 4,687,746 |
| `kpool_cpu` + `kv_pack` + `reorder` | 7 | 9 | 0 / 0 / 0 | 761,730 |
| `idx_cpu` (P2) | 11 | 13 | 0 / 0 / 0 | 4,457,986 (at 1 pool 10,242 against 240,002: the 229,376 B keys are gone) |
| all four | 6 | 9 | 0 / 0 / 0 | 531,970 |

So 12 to 9 for the mean (P5), 12 to 10 for the three writers (P1), 12 to 11 for the indexer (P2: two copies go, the
query copy comes; the census does not model the prefetch that makes that one cheap), 12 to 7 for P5 and P1 together, 12 to
6 for all. From the 102 after packing, P5 with P1 is 82. The packing's re-plan (1 at the first decode graph, as the vmox host test and the device log show) is
reproduced, and the CPU reduction has none, because it builds the same nodes whatever the count.

## 4. Designs

### P2, the indexer on the CPU (the largest new cut, and the end of m2v2)

Why it is correct by the placement rule: the pooled keys are host tier data (`gather_pooled` reads the host cache), the
CPU has the kernels (`GGML_OP_LIGHTNING_INDEXER` and `GGML_OP_TOP_K_MASK` in `ggml-cpu.c`), and the CPU already runs the
attention that reads the mask. Today the keys go up (229,376 B a layer, growing with the pool count) and the mask comes
down (`n_kv` F16) for no reason but that the query is computed on the device. Only the indexer query (`iq`, device
weights) crosses, down, like `Qcur`, and the scheduler can prefetch it (`ggml_backend_sched_prefetch_inputs`) when it is
produced in an earlier SYCL split.

- Files: `src/models/qwen4exp.cpp` (`build_qsa_mask`: pin `ggml_lightning_indexer`, `ggml_top_k`, the mask op and its
  `ggml_fill` operands to `backend_cpu`; `iq` and its rope stay on the device). Check `llama-context.cpp`'s probe of
  `LLM_FUSED_OP_TOP_K_MASK` still passes with the op on the CPU (not read; the probe may test the device only). No SYCL
  file, no new op.
- Cost it adds: the CPU runs `n_pool x n_idx_h x 128` multiply-adds and a top-k over the pools per layer. At 448 pools
  that is small (inferred, under 50 us). At the capacity (262,144 pools) the CPU top-k cost is **not read** and can
  decide the whole change: do not claim a long-context win from this archive.
- Numbers: the CPU kernels sum in a different order from the device kernel, so scores are not bit equal. The selected set
  is: below 2,048 tokens `indexer_top_k` keeps every complete pool (`llama.cpp-vmox`), so the mask over `n_kv` cells is
  the same and the attention sums in cell order. Above 2,048 tokens ties can change the set: no bit claim there, a
  selection-agreement or quality gate is needed (inferred). The row-list path (`qsa_top_k_rows`, pick order) is **not**
  order stable and is not what decode uses.
- Re-plan: the same nodes in the prompt reserve and in decode (host census `idx_cpu`: 0 re-plans at every count).
- Host test that fails first: `check_edge_census` `idx_cpu`: 11 copies (plain 12) and the key bytes gone (10,242 against
  240,002 B at one pool). The stand-in device runs the CPU kernels, so a host run **cannot** show the device kernel's
  numbers: do not read an equal hash there as evidence.
- Lead measures once: the vmox protocol. Replay off on both arms first (logits against the plain arm, 128 rows: byte equal
  is the claim below 2,048 tokens), then the replay-on speed pair, interleaved. Ceiling: 23 exposed copies at 60 to 96 us,
  1.4 to 2.2 ms a step (2.4 to 3.8% of a 58.5 ms traced step), plus nothing the archive can price for the bytes at this
  context.

### P5, the k-pool mean on the CPU (instead of packing)

**Implemented, on by default since 2026-12-24** (`llama.cpp-26ub`, default in `llama.cpp-9gah`);
`LLAMA_QWEN4_KPOOL_CPU=0` turns it off. The device reduction of a host key cache kept four strided views of the row block
in the compute buffer, which made the MTP draft context too large for a B70 that holds the target. `qwen4_kpool_reduce` in `src/models/qwen4-kpool.h`
is the one entry: `build_qsa_sel` and `check_edge_census` both call it. A layer takes the pin only when the cache tensor
its `get_rows` reads has a host buffer (`ggml_backend_buffer_is_host`); the environment, the layer number and the context
size decide nothing, and a device-KV layer, or a cache without a buffer, builds the plain graph. The helper pins exactly the five ops (cont of the first slice, three adds, scale) and builds the nodes of the
unpacked reduction at every pool count, so the reserve and every decode graph have the same nodes. The
packing switch it once won over was removed on 2026-12-23 (`llama.cpp-afvr`), so a device-KV layer builds the plain graph.

The load plan counts the draft context too (`llama.cpp-9gah`): when the load carries an MTP head, each load-time measure
runs a second time as an MTP context at the same shape and adds that context's compute buffer chunks and state to the
target's (`llama_load_measure_count_draft`, `src/llama-load-measure.h`). Without a head the plan is as before. A draft
the measure cannot take keeps the target's term, with a `[LOAD-PLAN]` WARN.

Two more figures follow the second context. The state term is measured at the rollback sequences the caller will create
its contexts with (`llama_model_params::n_rs_seq_hint`). Each context claims its own dense Q8_1 and f16 dequant scratch
and its own host scatter scratch, and with `GGML_SYCL_QWEN4_FUSED_DECODE=2` its own recurrent-layer scratch, so the
RUNTIME zone plans those once for each context the load counted on the device (`DENSE_SCRATCH_CONTEXTS`,
`src/llama-load-measure.h` to `ggml_backend_sycl_load_reserve_compute_term`; a second model's own plan is counted beside
it, `docs/backend/sycl-memory-design.md`, "Every context of every model"), and the hold covers the shares no context
has drawn yet (`ggml_sycl_planned_scratch_hold_refresh`). The plan assumes the contexts of a device run one at a time
(canonical contract section 5).

Why it is correct (code): the pooled keys are `((r0 + r1) + r2) + r3`, scaled by `1/4` (`qwen4_kpool_mean`,
`qwen4-kpool.h`). The rows come from `gather_key_gate`, a `get_rows` of the host cache, so they are host data. The
reduction sits on the device only because the next op, `build_norm` with `index_k_norm`, has a device weight and the
scheduler fills unassigned ops from the GPU side. Pin `CONT`, the three `ADD` and the `SCALE` to the CPU backend and the
scheduler makes one copy: the mean, 128 x count floats (512 B at decode), where packing sends 4 x 512 B in one copy plus a
device `CONT`. The norm, rope and the scatter stay as they are.

- Files: `src/models/qwen4exp.cpp` (`build_qsa_sel`: after `qwen4_kpool_mean`, pin each op of the reduction with
  `ggml_backend_sched_set_tensor_backend(sched, op, backend_cpu)`; the scheduler and the CPU backend are members of
  `llm_graph_context`, see `llama-graph.cpp:3541`), `src/models/qwen4-kpool.h` (a helper that returns the ops to pin).
  No SYCL file.
- No gate on the count: the same nodes in the prompt reserve and in decode, so **no decode re-plan** (host: `replans`
  in the census below), and no `count <= 129` device buffer to size. It also sends a quarter of the bytes at prompt time
  (the plain graph copies four strided views, nearly the whole row block each: `check_split` pins
  `bytes == 4 * row * (4 * count - 3)`).
- Invariant that breaks it: a quantized or non-F32 `rows` (the pack gate already requires F32), or a CPU add that
  contracts or flushes denormals differently from the device. Inferred, not measured: five single IEEE operations.
- Host test that fails first: `check_edge_census` `kpool_cpu`, which must show 9 inputs for the layer (plain shows 12) and
  `replans == 0` after a reserve at 512 pools; then `check_math` extended with the CPU-pinned chain against the plain one
  (`memcmp`, already the shape of the packing test).
- Lead measures once: the vmox protocol, one load per arm, **replay off on both arms first** (128 of 128 rows byte
  equal to the plain run is the bit claim), then the replay-on speed pair. Packing off first was the order twice; use
  an interleaved order for the new pair.
- Ceiling: the same 30 edges as packing, 1.79 to 2.42 ms a step measured for packing (3 to 4% of a 58.5 ms step). A
  ceiling for this change, not a prediction: the CPU adds are new work on the critical CPU split (about 128 x 4 floats,
  inferred under 5 us).

### P1, pack the three host cache write sources

Rows 1, 7 and 8 are three D2H copies from `SYCL0` into CPU `SET_ROWS` of three host caches, all small (1,024, 2,048,
2,048 B), all of one token, all read by a `SET_ROWS` only (**code**, every row of `qwen4-split-input-last-reader.md`
has one reader). The rule is (a): one dense source on the device, one transfer, and one op on the CPU side that reads it
(a `CONT` pinned to the CPU) so that the three consumers read views of the CPU copy, not of the device tensor.

- Files: `src/models/qwen4exp.cpp` (`build_layer_attn`: compute Q/K/V before `build_qsa_sel`, build the flat sections
  `[idx row | K | V]` with `ggml_concat` on 1-D reshapes so every view stays contiguous at any `n_tokens`, `CONT` pinned
  to the CPU, pass views to `cpy_k` / `cpy_v` and to the indexer `cpy_k`). The same function moves the three producers
  into one SYCL split and the three writers into one CPU split.
- Build it for every `n_tokens`. A pack that exists only below some count makes the decode graph differ from the last
  (prompt) reserve and re-plans, which `llama.cpp-vmox` showed moves the logits through the replay history.
- Cost it adds: one device `concat` and one host `memcpy` of 5 KB a layer at decode, 2.6 MB a layer at prompt time
  (inferred; the prompt bytes on the link stay equal).
- Invariant that breaks it: the cache write order and the host cache locality are unchanged, but the K cache rotation
  (`self_k_rot`) must happen before the concat, or the cache gets unrotated values; a second reader of a packed view
  would not break correctness but would defeat the pack.
- Host test that fails first: `check_edge_census` `kv_pack`: 10 inputs for the layer (plain 12) and fewer splits, and
  `check_math`-style `memcmp` of the three views against the three source tensors.
- Lead measures once, with P5 in the same build if P5 passed (replay off pair first, then replay on). Ceiling: 20 edges,
  1.2 to 1.9 ms a step.

## 5. Not designed: P3, P4, P7

- **P3, the pooling chain runs on every step but is real work on one in four.** `n_new_g >= 1` always
  (`llama-memory-hybrid-idx.cpp:825`) and a ubatch that completes no pool gets padded entries that re-pool a cell
  whose pooled slot is never read (`:1005-1018`, the host test models the same with `done`). A pool completes when
  `(p + 1) % 4 == 0`. So 3 of 4 decode steps copy 4 (or 1 packed) rows up and one pooled row down per layer for
  nothing. A static skip means a different graph each step and a re-plan; `ggml_build_forward_select` keeps the
  allocation (`ggml-alloc.c:903`, `ggml-backend.cpp:2755`) but the selection is fixed at graph build, so the graph is
  rebuilt when it flips (`llm_graph_input_kpool::can_reuse`) and the replay recording would alternate between two shapes
  (inferred). It also changes cache bytes (the padded cell's pooled slot is no longer written). Highest count after
  P5/P1, highest risk. Do not start before P5 and P1 are priced.
- **P4, the seven user inputs** (`inp_tokens`, `inp_pos`, `leaf_98`, `leaf_8/9/10`, `out_ids`) each cost a
  `user_input` drain and a blocking copy, 43 to 104 us traced. One host block of I32 with views would be one edge, but
  `inp_pos`, `inp_tokens` and `out_ids` belong to shared `llm_graph_input_*` classes. A Qwen4-only fused input class
  is the smallest form. Ceiling 0.36 to 0.58 ms.
- **P7, node order.** The splits that have no input are `S6` (SYCL) and `C7` (CPU) in the archive: each layer shows
  `CPU(3) SYCL(0 inputs) CPU(0 inputs) SYCL(indexer)` (**archive**, splits 6, 7). By the order of the
  `ggml_build_forward_expand` calls they are the indexer query projection (`build_qsa_mask` reads `q` before the
  pooled keys) and `gather_pooled` (inferred). A `split_reuse` drain runs at each (`ggml-backend.cpp:3305-3312`). Expanding
  `gather_pooled` before the query would let the CPU gather share the CPU split of the K/V write and overlap the query
  kernels. No copy changes: it is a split and a fence change, which the plan lets stand only if it comes from the
  order of nodes and not from removing a fence.

## 6. `llama.cpp-m2v2`

**Covered by P2, and by nothing else in this list. Do not implement it on its own; close it as not admitted unless P2
is rejected.**

m2v2 asks to bound the repeated H2D of `indexer_k`. The copy count is one a layer whatever is done to it, so edge removal
alone does not touch it, and its byte share of the edge time is small at this size: 229,376 B (99.2 us) against 512 B
(67.8 us) is 31 us, so at most 0.31 ms a step of the 1.03 ms the ten edges take (**archive**, trace inflated). The only
form that bounds the bytes while the indexer stays on the device is a device-resident copy of the pooled keys that
survives between steps. That is a new planner-owned allocation (about 128 MiB a layer at the 1,048,576 capacity,
262,144 pools x 512 B, 1.25 GiB for ten layers, inferred), with generation, sequence-edit and state-restore
invalidation, and m2v2 itself forbids unplanned memory. P2 removes the whole transfer instead: the keys are never
published, so there is nothing to bound, and the mask copy goes with it. If P2 is rejected (CPU cost at long context, or
the quality gate above 2,048 tokens), m2v2 is a K4-class admission and stays closed until a mirror is planned.

## What is measured and what is not

| Statement | Mark |
| --- | --- |
| 132 edges a step, the table of section 1, the per-edge times | archive |
| 30 edges and 2.42 / 1.79 ms for packing | measured (one pair each, packing off first) |
| 60 to 96 us an edge, every ceiling in section 3 | inferred from the line above |
| the copy is per source tensor, ops need a pin to be placed | code and host |
| the k-pool mean on the CPU is bit equal to the device one | inferred, needs the replay-off pair |
| the CPU indexer selects the same set below 2,048 tokens; the CPU top-k cost at capacity | inferred from vmox; not read |
| P1 / P2 / P5 copy counts and re-plans | host (`check_edge_census`), stand-in backends |
| P1 / P7 split structure on the real graph | inferred from node order, host census gives the shape |
| 3 of 4 steps pool nothing | code and the host model |
| m2v2 byte share of the edge time | archive, trace inflated |
