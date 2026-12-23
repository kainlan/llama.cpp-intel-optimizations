# Qwen4 B70 CPU/GPU split oracle (llama.cpp-d361, wave 2 unit H1)

Verdict: **NOT ADMITTED** for H2 (llama.cpp-fpqc). No production path changed.

What exists: `moe_split_oracle` in `ggml/src/ggml-sycl/moe-stream-plan.hpp` prices every whole-expert prefix of one
host-backed layer-batch, in the existing descending-reuse order, as
`prep + max(device path incl. exposed staging, host path incl. its input) + unhidden return and scatter`, with the
staging, CPU-input and CPU-result transfers serialized on one queue when `shared_copy_queue` is set. It charges 3 unique
staged matrices per expert, padded GEMM rows, input and output bytes, and a longest-first packing of the CPU experts
onto the real worker count. Unknown, zero, negative or non-finite rates, bad ids or shapes keep the 67% plan; a tie
keeps the 67% boundary, then the smaller k. Host-only tests: `test-moe-stream-phase` (`test_split_oracle_*`).
Reproduce the numbers below: `python3 -I docs/backend/data/qwen4-b70-split-oracle.py` (output in the `.txt`).

## What is measured and what is assumed

| quantity | status | value or range |
|---|---|---|
| routes, 67% prefix, GPU/CPU rows, staged matrices (3e) | measured, reproduces the logged `[MOE-Q8-HYBRID]` lines for layers 26..37 | 442z `prompt-routes.bin`; batches 512, 512, 512, 230 |
| layer wall (gate to gate, prompt) | measured, 48 layer-batches (layers 26..37; layer 38 has no wall) | 22-68 ms; layers 26, 30, 34 are 17-19 ms higher (host-KV attention) |
| link bandwidth for staging and returns | assumed | 19 GB/s (a wide-CI fit of the wall, not a copy rate) to 31.5 GB/s (negotiated Gen5 x8, not a copy rate) |
| staging copy time | **not measured**: the 4,959 staging copies carry no device stamps | covered by the link range and `stage_hidden` 0-0.9 |
| device dot cost per staged matrix | **not measured**: oneDNN events stamp completion only | `dev_matrix_us` 0-160 (the completion-only mean is 162 us) |
| device GEMM rate | assumed | 3,000-10,000 GFLOP/s |
| CPU per-row rate | assumed; not identifiable (all archived layer-batches sit at the 67% boundary, so the wall has no slope along k) | 10-60 GFLOP/s per worker x 16 workers; the CPU job union (about 19 ms per layer-batch for about 1,330 rows) implies about 27 |
| CPU weight bandwidth | measured aggregate 192.5 GB/s | 12 GB/s per worker |
| row padding, hidden staging, hidden return, shared queue | assumed | 1-16; 0-0.9; 0-0.5; on/off |

## Held-out error

Wall model `wall = a*s + b*s*[attn layer] + c*(3e)` with `s = tokens/512`, fit leave-one-layer-out over layers 26..37
(every layer is held out once, all four batches of it):

| set | n | MAE | RMSE | MAPE |
|---|---|---|---|---|
| 512-token batches | 36 | 4.4 ms | 5.5 ms | 10.6% |
| 230-token tail | 12 | 5.2 ms | 7.3 ms | 15.1% |

The slope along k (the CPU per-row cost) is not identifiable from the archive, so this fit validates the staging
term only, to within these errors. That error is the margin a boundary must beat.

## Result

Over 384 assumed-rate points x 48 layer-batches, 240 points are admissible (the predicted 67% finish never exceeds
the observed layer wall). Gains swing with the assumed CPU rate: at slow assumed CPU rates every boundary beats 67%
by tens of ms, which contradicts the wall, and those points are rejected. Among admissible points no majority of
full batches (at most 3 of 36) and at most 3 of 12 tail batches clear the margin; no admissible point explains 70%
or more of the median layer wall, so no rate set is calibrated against the archive. The largest admissible median
gain is 17 ms at an assumed 31.5 GB/s link, 27.5 GFLOP/s per worker, 90% hidden staging and a separate copy queue,
but there the 67% finish explains only half of the wall.

So: on the archived routes no boundary beats the 67% rule by more than the oracle's own held-out error, for full
batches or the tail, on any rate set the archive allows. It does not show the 67% rule is optimal; it shows the
archive cannot tell. An admission needs measured rates first: device-stamped staging copies, a per-job CPU prompt
rate, and a layer-batch run at a boundary other than 67% (to give the wall a slope along k).

Proposed roofline text (not edited here): "Whole-expert boundary choice other than 67% is unproven: the archive has
no layer-batch off the 67% boundary and no device-stamped staging copy, so the split oracle (llama.cpp-d361) cannot
separate CPU and link rates."
