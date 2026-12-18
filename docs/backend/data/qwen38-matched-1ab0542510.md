# Qwen3.8 Flash Next on Arc B70: matched placement survey, 2026-12-17

**Keep the defaults.** At 127 decode steps, swapping more than quadrupled the device hit rate but
increased decode time by 1.89 s versus spread alone. This is a single observation per configuration,
not a release benchmark. The longer responses diverged before EOS, so they cannot establish a crossover.

## Short prompt: 349 input tokens, cap 128, 127 timed decode steps

[Selected records](qwen38-short-1ab0542510.txt). All three outputs matched byte for byte (609 bytes,
prompt excluded). Same output at the cap, not an EOS or independent accuracy test. Wall is the
completion tool's total excluding load. Hit is the model-wide decode estimate; default includes nine
fully resident blocks missing from the partial-block counters. Using only the latter would give 0.2%.

| Mode | Load s | Prompt t/s | Decode t/s | Decode ms/step | Wall s | Hit | Device slots | Peak backing GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D default | 309.53 | 131.58 | 12.18 | 82.10 | 13.12 | 18.9% | 4,661 | 60.53 |
| S spread | 196.54 | 146.10 | 12.68 | 78.85 | 12.44 | 18.8% | 4,682 | 72.40 |
| X spread + swap | 175.21 | 152.51 | 10.67 | 93.70 | 14.31 | 76.2% | 4,682 | 72.53 |

- **Compare S with X for swapping.** Same 97–98 slots per block, 47 ring decisions, 576 windows,
  24,690 MiB streamed, no misses. Host-routed pairs fell from 49,528 to 14,484 of 60,980. X recorded
  32 evict and 32 admit transactions, 1.233 s total reported cost, none refused or unsettled. This is
  not a critical-path measurement: do not subtract it from wall time. Startup, steady and tail costs
  are not separately timed. A routed pair is not a CPU job; a mixed block can still require host work.
- **Spread changes memory even without swapping.** Both S and X reserve 12,951,985,152 bytes of host
  WEIGHT headroom (`unified-cache.cpp:38490`). Load-end pinned pool 68 vs 56 GiB, although host expert
  copies use 51.23 vs 51.28 GiB. D also has 21 fewer device slots and streams 23,959 MiB in 453 windows.
  Do not attribute D vs S differences solely to order. The short D/S decode gap is small and unreplicated.
- **Keep load separate.** Device-wide SSD reads were 119.62 / 68.44 / 68.44 GiB in launch order. Cache
  state was not controlled. The 50.66 GiB token embedding table stayed on STORAGE with a locked 2 GiB
  cache. All three saw over 7,400 misses but zero evictions. Miss counts are not physical disk reads.
- All plans held all 12 full-attention layers (7,665 MiB) and 136 ring slots. All three logged a
  `SYCL-ZERO-ALLOC-CHECK` warning of +87.3 MB in PP. Guard validity does not certify allocation stability.

## Deep prompt: 4,065 input tokens, cap 640, no matched decode result

[Selected records](qwen38-deep-1ab0542510.txt). All three guards passed, with no sampled builders.
Each response reached `[end of text]` early. These are individual observations, **not a speed ranking**.
The timings include different token sequences and workloads. Do not truncate the aggregate times to the
shortest step count or combine these points with the short prompt to fit a break-even curve.

| Mode | Load s | Prompt t/s | Timed decode steps | Decode ms/step | Hit | Streamed MiB / windows | Peak backing GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 174.38 | 202.84 | 309 | 76.26 | 19.0% | 212,189 / 4,041 | 60.62 |
| S | 177.53 | 211.53 | 304 | 78.63 | 20.7% | 220,313 / 5,178 | 72.61 |
| X | 175.56 | 211.97 | 305 | 86.90 | 73.6% | 220,313 / 5,178 | 72.57 |

The first 669 stdout bytes match across all three. In the third bullet D starts `Prefill Ring for Host
Experts` where S and X start `Intelligent Prefill Ring`. S and X share 1,305 bytes, then S continues
`resolved from handles` and X `for immediate kernel submission`. The exact common token count, logit
margins and timing of those token boundaries are unknown. The differences are coherent but do not prove
numerical equivalence or corruption. `llama.cpp-9ob1` tracks a fixed-prefix investigation. The earlier
`h3t5` reproducibility fix tested a fixed plan, not arithmetic across placements.

Device slot counts and KV placement were as in the short arms. X reported 154 transactions, 77 each way,
1.868 s aggregate cost and zero unsettled moves. No PLE evictions or ring misses in any arm. All reported
+100.1 MB in the PP allocation check. The system's 8 GiB OS swap was nearly full during X, distinct from
MoE swaps. The sampler saw no swapped pages for the completion process. This does not exclude system
memory pressure. No service changes, cache flushing or forced EOS suppression.

## Reproduction and limits

`llama.cpp-rq4e`, [single-arm protocol and safety gates](../../plans/2026-12-17-sycl-qwen-placement-review.md#measurement-contract).
Build `1ab0542510`, checkout `9091ad45a6` (no intervening inference changes), Linux 7.1.2,
Intel driver 26.44.40734.11, B70 `0000:04:00.0`. `llama-completion` SHA-256
`a2cf1e336ed553abf8069e30f64349d9052b180813fcbe12fb06d211324ff2c2`.
Six-shard `Q38` from the protocol, first shard SHA-256 only
`26abdeb926cde7b646b64ac721ca25dc048b48b5c79d27a5034b45dbfd75c0bc`.
[Short fixture](lazy-reclaim/attrib-prompt.txt) SHA-256
`7989c9c275cd8fd330a63e16285845cce24f63d3bffbcfed828778ae3870ff45`.

Use `MODEL=$Q38 PROMPT=$D/attrib-prompt.txt N=128 CARD=0 arm` under the protocol, not a loop.
For the longer survey substitute [deep-prompt.txt](lazy-reclaim/deep-prompt.txt) and `N=640`;
fixture SHA-256 `2a541a51c4e4884e5975f690583bb5f66e23d8f6de7da4620c0f881097eaaa44`.
D unsets both switches; S sets `GGML_SYCL_MOE_SPREAD_PLACEMENT=1`; X adds `GGML_SYCL_MOE_SWAP=1`.
Seed 42, temperature 0, no conversation, no prompt echo. No context or batch overrides:
262,144 context, batch 2,048, automatic micro-batch 512. No repeated model loads of a test.

The guard wrapped a sampler launching the same completion command with stdout separate. Full-boot
preflight before and after, guard VALID, rc 0. Samples about every 0.53 s: `bk` system GPU host backing
(100 GiB stop), `ssd` cumulative sdb reads, `vram` cgroup device use, process RSS, locked and swapped
memory, `io` process read bytes. Do not sum overlapping counters. Post backing after 5 s. Phase boundaries
use nearest samples to generation start, PP-to-TG and final eval log timestamps. CPU estimates use
100 Hz tick deltas, excluding idle and iowait; other includes VM but excludes the completion process.
No sampled builders in the short runs. No claim that the machine was completely idle.
