# Qwen4 on the B70: which stage limits a resident prompt layer-batch (llama.cpp-66tw, G2)

The command, the output and the decision table below were fixed before the run. The result comes first.

## Result, 2026-12-23

One run at `1460d488c1` on the B70, rc 0, kernel log clean ([lines](qwen4-b70-stage-profile-1460d488c1.txt)).
**Admitted: one change to the batched Q8_0 SOA dequant kernel.**

| Stage, 100 layer-batches | ms | Share of the chain |
| --- | ---: | ---: |
| Dequant to FP16 | 762.5 | 75% |
| GEMM | 229.7 | 23% |
| Gather and scatter | 19.3 | 2% |
| Submission | 2.1 | 0% |
| Chain, run together | 1,013.6 | |

- The replay is sound where it can be checked: the traced prompt stamped 774.5 ms for the same dequants, 1.6% away.
- The dequant moves 219-227 GB/s (source read plus FP16 written) on a card specified at 608 GB/s. The kernel runs one
  work-item per weight, each with its own byte read, scale read and half write.
- At 80% of the card's bandwidth the same bytes would take about 350 ms, so the ceiling is about 410 ms of the 5,158 ms
  prompt, 8%. That is a bound, not a forecast.
- 918.6 of the 1,932.2 ms traced in these layers lie outside this chain (attention, routing, joins).

## Question

For layers 0-24 of the 1,766-token Qwen4 prompt (100 layer-batches, 1,932.2 ms of the 5,157.7 ms prompt, about
19 ms each), is the time limited by the batched Q8_0 dequantisation, the oneDNN GEMM, the gather and scatter of
activations, or submission? G1 (llama.cpp-8fd5) left GEMM service unpriced.

## Command (lead only, one run, B70 only, loads no model)

```bash
source /opt/intel/oneapi/setvars.sh --force
# GPU.lock protocol first; wait for GPU host backing < 30 GiB (CLAUDE.md, Running Tests).
ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 120 ./build/bin/test-moe-pp-batched-dequant \
  --stage-profile /Apps/llama.cpp/.codescout/measurements/tp42-fayu/probe/prompt-routes.bin \
  2> stage-profile.log; echo rc=$?
grep -E '^STAGE_(PROFILE|LAYER|TOTALS|VERDICT)' stage-profile.log
```

Uses under 2 GiB of VRAM (about 285 MB of weights, 150 MB of half buffers, 140 MB of activation and output, the rest
small), all through `unified_allocate`. Exit 0 on a verdict (admitting or closing), 1 on a failed check, 77 without a
GPU. `--group-experts N` (default 34, at most the batch maximum) sets the phase size. 34 is production's: 1,428 of the
1,764 resident dequant launches in `q4r-ple-8d264ae8b0/ple-replay/raw.json` write 71,303,168 B, 34 experts at FP16. The
archive does not name the buffer count; the replay uses two.

## Output

- `STAGE_PROFILE shape=<min|median|max|tail> layer= micro= tokens= role=<gu|down> times= stage=<dequant|gemm|gather|scatter|chain> experts= routed= packed= groups= phases= group_experts= service_ms= intercept_ms= submit_ms= event_ms= [completion_only=1] rate= unit=`
  one line per sampled shape, role and stage. `service_ms` is the slope (t6 - t2) / 4 of host wall time over
  repeated runs from an idle queue; `intercept_ms` is the one-off launch cost; `submit_ms` is the host time to
  return from the submits of one repetition; `event_ms` is -1 unless the queue is profiled.
- `STAGE_LAYER` one line per shape: the stage times of one layer-batch (gu counted twice, down once) and the GEMM rate.
- `STAGE_TOTALS` the five stages scaled to the 100 layer-batches, `submission_ms` = max(0, chain - sum of alone stages),
  `traced_ms` the 1,932.2 ms reference, `unexplained_ms` = traced - chain, `dequant_traced_ms` 774.5, and the GEMM
  rate range.
- `STAGE_VERDICT limiting= follow_up= admitted= reason=`.

Shapes (fixed by the capture): smallest, median, largest 512-token micro-batch by packed rows (10,240 / 14,208 /
17,152 rows) and the median 230-token tail (9,856). Routed rows are 4,096 per full shape and 1,840 for the tail, so
padding is about 2.5-4.2x.

## The dequant kernel

The admitted follow-up replaced the kernel that handles one weight per work-item. Five sub-group variants were compared
with it once per card at `3e3c44a81c`. The rule was fixed before the run: a variant wins only if it takes at most 85% of
the reference's time on every timed shape. Every variant was bit-exact, over all 65,536 scale patterns with random
quant bytes, and none wrote outside its output.

| Launch of 34 experts x 1,048,576 weights | B70 | B50 |
|---|---:|---:|
| reference | 0.476 ms | 1.094 ms |
| `sg16_block` (adopted) | 0.254 ms (53%) | 0.633 ms (58%) |
| `sg32_block` | 0.266 ms | 0.649 ms |
| `sg16_block_x2` | 0.280 ms | 0.705 ms |
| `sg32_block_x2` | 0.280 ms | 0.690 ms |
| `sg16_vec` | 0.343 ms | 0.921 ms |

`sg16_block` also met the rule on the 8-expert and 1-expert launches, but those outputs are small enough to stay in
cache: some rates there exceed the card's memory bandwidth, so only the 34-expert row prices the prompt. Its
ratio applied to the traced 774.5 ms gives a saving of about 360 ms of the 5,158 ms prompt.

**After the change** (`31dae81e77`, B70). The same stage profile prices dequant at 365.6 ms (was 762.5) and the whole
chain at 613.2 ms (was 1,013.6). Its verdict line now says `reconcile_dequant`, as it must: the trace it compares with
ran the old kernel. A Qwen4 load gave logits byte-identical to the accepted run, with no launch on the fallback kernel.
Its prompt took 5,074 ms against 5,241 ms in the accepted run at `cc46f6db33`. Those are two processes on two trees and
one sample each, so the 400 ms seen in the chain is **not** shown for the whole prompt.

Only the reference and `sg16_block` remain in the code (`ggml/src/ggml-sycl/dequant-q8-soa-plan.hpp`). Raw figures:
`qwen4-b70-dequant-variants-3e3c44a81c.txt`. Command, on either card: `test-moe-pp-batched-dequant --dequant-variants`.

## Decision table

Bar: a follow-up must be worth at least 5% of the prompt wall, 257.9 ms, as an upper bound (the stage's whole
scaled total, or for padding the time spent on padded rows).

Closing checks, in order, before any stage is named:

| Check | Fails when | Result |
|---|---|---|
| reconcile_dequant | scaled dequant differs by more than 30% from the 774.5 ms the traced prompt stamped for the same layers | closed, not admitted: sampled shapes or plan do not match |
| reconcile_chain | scaled chain is over 130% of the traced 1,932.2 ms | closed, not admitted: those layers contain the chain |
| overlap | sum of alone stages exceeds 130% of the chain | closed, not admitted: stages not additive |
| gemm_scaling | GEMM GFLOP/s max/min over 2 | closed, not admitted: GEMM time does not follow its work |

A chain below 1,932.2 ms is no failure: the traced layer time also holds attention, routing and joins.
`unexplained_ms` in `STAGE_TOTALS` is that rest. No kernel in this chain can reduce it.

Then the limiting stage is the largest of dequant, gemm, copy (gather + scatter), submission:

| Limiting | Largest below 257.9 ms | Result |
|---|---|---|
| any | yes | none, closed: below_bar |
| submission | no | none, not admitted (not a resident-GPU stage) |
| dequant | no | admitted: `dequant_kernel` (one kernel change) |
| copy | no | admitted: `packing_change` (fuse or remove the gather/scatter) |
| gemm | no, and gemm x (1 - routed/packed) >= 257.9 ms | admitted: `less_padding` |
| gemm | no, padding below the bar, best rate >= 80% of 183,500 GFLOP/s (dense FP16 XMX peak of one B70) | none: `gemm_at_peak`, not admitted |
| gemm | no, padding below the bar, best rate below 80% of peak | admitted: `packing_change` (code `gemm_below_peak`) |

Host-tested in `ggml/src/ggml-sycl/tests/test-moe-pp-pack.cpp` (`test_stage_classify`, `test_stage_real_prompt`).

## Method and caveats

- Weights are one generated set of 256 distinct Q8_0 SOA experts shared by both roles, activations are zero and
  random; timing does not depend on values, but a compression or caching effect would be invisible.
- The routing, packed layout and row table are the capture's own; dequant and GEMM are the executor's calls
  (`ggml_sycl_dequant_batch_to_fp16`, `DnnlGemmWrapper::gemm_batch_strided`).
- Gather and scatter are labelled mirrors of `k_copy_src1_to_packed_f16` and `k_copy_dst_from_packed`; a change
  to those kernels is not seen until the mirror follows.
- Slope timing, not event timing: oneDNN events are completion-only stamps (marked `completion_only=1`).
- A stage whose `submit_ms` is at least 0.8 x `service_ms` is submit-bound; read its service as a lower bound.
- Chain order is the executor's: gather, then per phase dequant and its GEMM groups, then scatter, on one in-order
  queue. Cross-phase overlap with other work (prompt ring, attention) is not modelled.
- Four samples scale to 100 layer-batches by interpolating over the stage's own key (experts for dequant, packed
  rows for GEMM and chain, routed rows for the copies); the tail scales by key ratio.
