# What decode gains when the KV of all ten attention layers is on the B70 (`llama.cpp-0f3w`)

Measured 2026-12-23 on the B70 (`level_zero:0`), tree `d507621441`, one model load per arm, no build running beside it,
kernel log clean. Model: Qwen4-35B-A3B-Unbound v1.2 Q8_0. Vehicle: `test-fixed-prefix`, 1,766 prompt tokens, then 128
forced predictions (the same tokens in every arm), `-ub 512`. The other settings are in
[decode edges](qwen4-decode-edges.md). The default arm's logits are byte-identical to the accepted run. The logits of
the two short arms differ from it, as expected: their attention runs on the GPU.

| Arm | Context (cells) | `GGML_SYCL_VRAM_BUDGET_PCT` | KV layers on the device | Expert triplets on the device | Decode step, ms: median (quartiles) | Decode t/s | Prompt t/s | Segment replays, whole run | CPU expert jobs a step | CPU expert compute, ms a step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default | default (1,048,576) | 100 | 0 | 6,604 | 35.51 (34.73 to 36.59) | 25.55 | 349.90 | 5,105 | 45 | 5.56 |
| default, row lists | default (1,048,576) | 100 | 0 | 6,610 | 35.66 (34.89 to 36.65) | 25.53 | 281.41 | 5,105 | 45 | 5.50 |
| short | 2,048 | 100 | 10 | 7,549 | 22.07 (21.66 to 22.71) | 38.50 | 429.81 | 122 | 33 | 4.23 |
| short, budget 90 | 2,048 | 90 | 10 | 6,750 | 22.57 (22.25 to 22.96) | 38.25 | 490.44 | 122 | 42 | 5.00 |

- **Row lists do not change the decode step.** `default, row lists` is the default arm with `LLAMA_KV_ROWS_DISABLE` unset,
  the form a user gets: tree `ad450c5dfb` (docs and tests only since `d507621441`), one load, 2026-12-23. Its step is
  35.66 ms against 35.51 with masks, inside the 1.7 ms between loads. Its logits differ from the accepted masked run,
  which shows that the lists were in use. Its prompt is slower, 281 against 350 t/s (one load each). Condition 1 of
  design 8.10 passes: the limit was 24.83 ms.
- **KV on the device: 12.94 ms a step** (35.51 - 22.57, 36 percent), at nearly the same expert count (6,750 against
  6,604).
- **Experts: 0.50 ms for 799 triplets**, about 0.0006 ms for one triplet of 3,342,336 B. It is one pair, and 0.50 ms is
  below the 1.7 ms by which the default arm has moved between loads, so read it as "small", not as a price list.
- The KV of 2,048 cells is 37.5 MB. The compute buffer is 528.2 MiB at 2,048 cells and 2,754.6 MiB at the default
  context. That difference, not the KV, displaces most of the 945 triplets between the first two arms.
- The default graph is replayed in about 40 segments a step, the short one in about one. The fixture's attention time
  alone predicts 3.5 to 3.9 ms ([data](qwen4-decode-attn-time-73de8ae399.txt)), so most of the 12.94 ms comes with the
  segments, copies and waits around the host layers. That last split is inferred, not measured.

Not a proposal to shorten the context. The short arm is a ceiling: it also runs the prompt attention on the GPU, which
the ruling in [the design](../../design/sycl-kv-commits-with-fill.md) section 6 does not allow for the default context.

Step times, ms, in order:

```
default: 260.35 124.19 36.96 34.68 37.18 35.88 33.50 34.76 36.05 34.67 34.00 35.12 36.80 36.30 37.20 35.77 37.20 35.78 36.29 37.73 35.49 35.85 35.46 35.18 36.82 97.93 96.54 43.89 35.99 35.50 36.15 37.77 36.56 37.05 35.14 36.16 35.51 35.25 34.59 35.19 35.50 36.95 36.50 35.78 38.00 37.34 34.73 34.37 36.78 35.35 36.30 36.78 35.69 34.88 33.05 33.41 37.16 34.59 37.58 34.27 36.89 35.32 35.14 36.41 38.70 34.40 35.16 35.58 34.93 36.58 36.59 35.06 35.62 34.53 34.85 36.02 34.56 35.71 34.21 35.84 34.30 34.40 34.23 34.05 34.41 34.80 33.70 35.12 34.13 35.61 34.61 34.74 37.68 35.48 34.60 34.45 34.83 33.73 35.20 34.78 33.85 33.80 35.65 35.30 37.05 37.15 35.82 35.86 38.20 35.41 35.21 37.03 36.06 33.69 34.19 36.27 40.72 36.31 40.82 37.17 34.73 34.98 35.96 34.12 35.63 35.35 34.43
default, row lists: 246.26 135.56 36.04 36.60 34.60 35.82 36.47 34.65 35.21 36.97 33.85 34.84 35.40 34.24 37.10 34.40 34.18 35.00 33.43 34.66 36.12 35.20 34.86 34.41 36.78 95.60 92.33 41.49 35.37 34.08 34.86 36.73 35.61 34.14 36.44 34.42 36.45 35.17 35.41 36.71 37.36 36.58 35.57 35.88 36.41 35.34 35.64 35.28 34.54 35.91 33.65 37.16 40.02 34.49 36.26 39.30 36.98 35.53 35.20 34.86 35.66 33.36 33.11 36.05 36.65 35.95 36.08 34.89 35.76 34.92 34.92 36.21 34.32 34.51 35.12 37.35 34.91 34.78 37.08 35.43 35.86 36.39 36.32 37.13 35.74 35.77 34.75 36.01 36.93 38.17 36.85 37.25 42.03 39.39 38.07 37.29 36.53 36.53 36.21 37.10 34.91 35.66 34.37 34.90 34.19 35.09 35.06 36.56 34.56 35.25 37.49 35.49 33.99 36.82 37.22 36.56 35.46 35.55 33.81 34.74 35.98 35.94 35.15 35.28 37.24 36.12 35.31
short: 213.47 88.45 22.14 23.18 22.07 23.70 22.05 21.70 23.08 22.51 21.84 21.62 22.16 21.76 21.00 20.82 21.86 22.68 22.53 23.00 22.88 21.76 21.59 22.18 22.17 101.26 102.10 76.03 22.62 21.49 20.89 21.83 21.89 21.77 22.38 21.55 22.45 22.31 22.41 22.07 22.29 21.89 28.54 23.40 23.31 24.17 24.20 22.18 23.44 22.39 21.92 22.09 22.14 23.91 21.37 26.13 23.25 22.07 24.56 23.90 22.86 25.28 21.62 22.48 22.11 23.69 22.18 21.55 21.81 23.14 21.89 21.83 21.91 21.62 21.25 21.00 21.27 22.23 22.07 22.39 21.74 22.85 21.96 21.94 22.40 22.24 21.23 21.58 22.95 21.84 22.11 21.66 21.98 21.83 21.53 21.45 21.15 22.04 22.74 22.31 26.27 21.64 20.92 21.62 22.02 22.40 21.80 22.26 22.76 23.85 22.07 20.98 20.70 20.88 20.93 21.89 22.07 21.39 21.53 21.99 22.43 22.71 22.27 21.86 21.22 21.43 20.97
short, budget 90: 191.57 95.78 24.69 22.85 23.06 22.64 22.51 21.81 23.76 23.01 22.57 23.92 23.62 22.57 22.45 22.77 22.89 22.76 24.00 23.67 23.57 22.58 22.40 23.20 22.73 96.64 95.26 81.55 23.30 22.28 21.61 23.51 22.85 22.34 23.03 22.89 22.61 22.67 23.21 22.55 23.03 22.74 23.13 22.82 24.78 22.81 22.38 23.13 23.08 22.94 22.59 22.58 22.29 21.49 21.62 21.90 23.64 22.66 22.51 22.42 21.88 21.42 21.72 22.48 22.55 22.42 22.31 21.80 22.35 24.10 21.85 22.04 22.34 21.90 21.86 21.66 21.56 22.21 22.72 22.68 22.29 22.93 22.52 22.84 23.29 22.43 21.94 21.60 21.48 22.18 22.51 22.72 22.50 22.21 22.45 22.31 21.74 21.90 23.38 22.56 26.47 22.18 21.33 22.45 22.25 22.79 22.16 22.61 22.57 22.60 22.53 21.91 22.48 22.38 22.92 22.79 22.87 23.47 21.69 22.23 22.67 22.96 22.98 22.54 22.16 21.55 22.66
```
