# Qwen4 B70: one prompt at three CPU/GPU splits (H1b `llama.cpp-csxv`, H4 `llama.cpp-qgjy`, D1 `llama.cpp-idae`)

One fixed-prefix load on the B70 at `92dad2ddb1`, 2026-12-23, Qwen4-35B-A3B Q8_0, 1,766-token prompt, 128 steps, guard
VALID, kernel log clean. It carried three diagnostics at once: the rotated split, the window timeline and the decode
census. It is a timing run. The split changes output bits by design, so its logits are not a correctness result.

| Unit | Verdict |
| --- | --- |
| H2 `llama.cpp-fpqc`, a better split than 67% | **Not admitted.** 67% beat 50% and 80%, and no modelled boundary gains more than the fit's own error |
| H3 `llama.cpp-o5mi`, smaller CPU payloads | **Not admitted**, by the rule fixed before the run: it depends on H2 |
| H5 `llama.cpp-vj8w`, earlier window refill | **Not admitted.** No window's copy ended after its reader could start |
| D2 `llama.cpp-9lo7`, redundant decode host work | **Admitted, small.** Two of three expert-ID copies per hybrid layer are redundant, at most 110 ms of traced decode |

## The split (H1b)

`GGML_SYCL_MOE_Q8_SPLIT_PCT=50,67,80` rotated the GPU share of the rows over layers 26-38 and the four micro-batches, so
52 layer-batches ran, 48 of them with an end stamp, at three shares. All 52 boundaries equal the ones the archived route
capture predicts, and the gate, up and down projections of each layer-batch used the same one. Data: [`qwen4-b70-split-sweep.tsv`](qwen4-b70-split-sweep.tsv), from the log through
[`qwen4-b70-split-sweep-parse.py`](qwen4-b70-split-sweep-parse.py) `--split-ordinal`.

Two limits of this run. At `92dad2ddb1` the rotation counted scheduler splits, not micro-batches, so the `batch` column
is a split ordinal; the shares still came out as 17, 17 and 18 layer-batches. And the census ran in the same process,
which `docs/backend/sycl-env-vars.md` advises against for a timing run: its cost falls on every share alike, but the
absolute times include it.

Compared with 67%, in the 27 full layer-batches without host KV attention (layer and micro-batch effects removed):

| Share on the GPU | Mean wall | Against 67% |
| ---: | ---: | ---: |
| 50% | 43.05 ms | 7.99 ± 0.71 ms slower |
| 67% | 35.06 ms | |
| 80% | 37.17 ms | 2.11 ± 0.71 ms slower |

The 230-token tail has three layers at each share: 25.7, 20.4 and 24.5 ms. Same order.

Between the three shares there is only a model: `wall = c + max(a * CPU rows, b * GPU experts + g * GPU rows)`, fitted by
[`qwen4-b70-split-sweep-fit.py`](qwen4-b70-split-sweep-fit.py) ([output](qwen4-b70-split-sweep-fit.txt)).

- Held-out-layer error: 2.49 ms at 512 tokens, 1.52 ms at 230.
- Best boundary of each layer-batch, chosen with hindsight: 0.65 ms better on average, 2.13 ms at most. In total
  33.6 ms, 0.7% of the 5,158 ms baseline prompt. A real policy would get less.
- Every other fixed share the fit prices (60, 64, 70, 72, 74, 76%) is slower than 67%.

The rule set before the run was: admit H2 only if some boundary beats 67% by more than the held-out error. None does.
The fit leaves 3.23 ms unexplained per layer-batch, so gains below that cannot be excluded, only called unproven.

## The prompt ring (H4)

`GGML_SYCL_MOE_EXEC_TRACE=2` stamped all 228 windows of the staged layers.

- 5.87 GB copied in 255.8 ms of copy time, 22.9 GB/s while copying.
- Exposed copy time, the part of a copy that ended after the compute queue had reached its reader: **0 in all 228
  windows**. The copy was done 0.04 ms (minimum) to 13.6 ms (maximum) before that, 2.9 ms median for the first phase of a
  projection and 6.4 ms for later phases.
- Zero is a possible reading and not a property of the stamp: the reader's mark is submitted to the compute queue without
  a dependency on the copy, and `test-moe-stream-phase` checks non-zero cases.
- The wait of a refill for the region's previous readers was 0 in the 226 windows that report one.
- `exposed=1` in 52 window lines is another thing: the window was not staged ahead when the host asked for it. The host
  submits far ahead of the device, so none of the 52 delayed the device.

Refilling earlier cannot shorten this prompt.

## The decode census (D1)

`GGML_SYCL_MOE_IDS_COPY_TRACE=1`, 127 decode steps, 5,638 ms. The census counted
15,246 one-row entries and the graphs held 15,246 such nodes, so none was missed or counted twice unless both errors cancel.
(`consistent=1` in the log proves nothing: at this commit it could not read 0.) Six entries belong to the last layer of
the warm-up and prompt graphs, which also has one row.

| Path | Entries | Submit time | Expert-ID copies to the host |
| --- | ---: | ---: | ---: |
| `direct_resident`: all experts on the device | 9,525 | 857.5 ms | 0 |
| `hybrid_chained`: CPU job chained behind the device | 5,721 | 524.0 ms | 5,721, none waited for |

D2 (`llama.cpp-9lo7`) now makes one copy per hybrid layer and lets the other two projections read it. The same census on
`31dae81e77` (B70, one load) counts 5,721 entries and **1,907** copies, and the logits are byte-identical to the accepted
run. What it saves in time was not measured on its own.

- Recorded waits: 700.4 ms, 12.4% of decode, 345.4 ms of it asleep on the CPU-job gate.
- 5,500 of the 5,721 CPU jobs were unfinished when the submitting thread queued the join. That thread runs ahead of the
  device, so this only bounds the joins the device may have waited at. It does not show that it waited. The part known to
  be blocked on CPU jobs is the 345.4 ms of gate sleep, 6.1% of decode. Whether CPU experts limit the rest stays open.
- No entry fell back to the retained route during decode.
- The gate, up and down projections of a layer route by the same IDs, but each copied them in this run. So 3,814 of the 5,721 copies
  are redundant. In the archived trace `q4r-ple-8d264ae8b0` these copies cost 165.5 ms of host time (median 21.6 us), so
  sharing one per layer can save at most 110 ms of that run's 7,424 ms decode, 1.5%, trace overhead included. The CPU job
  overwrites its ID rows with flags, so a shared copy needs its own buffer, as the shared activation row has.
