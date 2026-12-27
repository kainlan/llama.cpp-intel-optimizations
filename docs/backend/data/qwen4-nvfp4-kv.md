# Does an NVFP4 KV cache keep Qwen4's quality? (llama.cpp-cuo6)

Question: with Qwen4-35B-A3B Q8_0, does `-ctk nvfp4 -ctv nvfp4` lose quality against an F16 KV cache? It is
answered on the CPU backend, before any NVFP4 KV kernel is written.

## Bar

At 2K and at 32K context, each over at least 20,000 scored tokens:

- the upper 95% bound of the paired increase in negative log-likelihood (NLL) against F16 is at most
  0.01 nats per token;
- long-context recall is no lower than F16's (32K only, at least 40 recall items).

`scripts/kv-type-quality.py compare` prints one of `PASS`, `FAIL`, `NOT-SHOWN` (the mean is within the bar
and the bound is not) or `INCONCLUSIVE` (too few tokens or recall items, or F16 itself recalls under half).

## Method

- Vehicle: `llama-perplexity --save-all-logits`, with no C++ change. It scores the second half of each window.
  Each run of an arm is one model load.
- Corpus: `docs/backend` and `docs/design` markdown at commit `7f6cba97b3`, first 600,000 characters, with a
  planted five-digit access code every 1,600 characters and a line repeating it 28,000 characters (about 8K
  tokens) later. `kv-type-quality.py corpus` rebuilds it: 642,205 bytes, sha256
  `3c65faee685b0886aedb3092ef40f0c5412ea3877f175de47bec746f3558d6f2`.
- Recall: a repeated code counts as recalled when the top token is right for all five digits. Every planted
  digit is left out of the NLL statistic.
- Pairing: every arm is compared token by token with a full F16 run reduced the same way. The second F16 run
  (`f16-repeat`) is the zero control: its row must show about zero, and whatever it does not show as zero is
  the floor of the comparison. No perplexity figure from a `--kl-divergence-base` file is used.
- Bound: bootstrap over blocks of 256 and of 1,024 consecutive scored tokens (and whole windows when there
  are at least 8), 10,000 resamples, the widest of the bounds. Neighbouring tokens share their text and
  history, so resampling single tokens would give a bound that is too narrow.
- The logits file floors log-probabilities 16 nats below the top one. The exact perplexity each run prints
  corrects for it: the bound grows by any amount by which the exact increase exceeds the file's.

## What the CPU result can and cannot say

- **Attention rounding.** When K is quantized, ggml-cpu's one-chunk flash attention rounds the query to
  Q8_0, and a GPU kernel would not. The default pair includes that rounding. The `mask` pair
  (`LLAMA_KV_ROWS_DISABLE=1`) selects the same cells through a mask, which takes the tiled attention that
  keeps the query in F32, so it measures the storage error alone. The `mask` NVFP4 row is the verdict on
  storage; the default rows are what a CPU user gets.
- **Indexer keys are quantized too.** `-ctk` also types the sparse-attention indexer's raw and pooled keys,
  which the plan keeps in F16. No flag separates them. A pass is therefore conservative, and a failure may
  come from the indexer and not from the attention cache.
- **Not covered.** GPU kernel arithmetic, and any layout or kernel that does not exist yet.

## Run

CPU-only build (no SYCL), then the arms, detached, from the lead session:

```bash
cmake -S . -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL=OFF
cmake --build <build> --target llama-perplexity llama-tokenize
scripts/kv-type-quality-run.sh --build-dir <build> --out <dir> --dry-run
nohup setsid scripts/kv-type-quality-run.sh --build-dir <build> --out <dir> > <dir>.log 2>&1 &
```

| arms per context | rows path | reference |
|---|---|---|
| `f16`, `f16-repeat`, `q8_0`, `nvfp4` | on (default) | `f16` |
| `f16-mask`, `nvfp4-mask` | off | `f16-mask` |

That is 12 model loads. 2K is 24 windows (24,552 scored tokens), 32K is 2 windows (32,766).

Cost: a raw logits file is about 0.5 MB per scored token (vocabulary 248,320): about 12 GB per arm at 2K and
16 GB at 32K. The script keeps at most two at a time (about 33 GB) and requires 40 GiB free. A 32K arm holds
about 16 GB of logits in memory beside the 60 GB model. With 16 threads at low
priority an arm took 12 to 58 minutes at 2K and 32 to 80 at 32K, pauses for other measurements included.

## Results

**PASS at 2K and at 32K: package 10 may start.** Measured on 2026-12-24 and 2026-12-25 on the CPU backend, one load an
arm, archive `measurements/q4i-cuo6-kvq` (binaries in `bins.sha256`). The repeated F16 arm equals the first in every
scored token, so the floor of the comparison is zero.

| context | arm | NLL increase (nats/token) | upper 95% | mean KL | recall (arm / F16 / items) | verdict |
|---|---|---|---|---|---|---|
| 2K | f16-repeat | 0.0000 | 0.0000 | 0.0000 | - | PASS |
| 2K | q8_0 | 0.0005 | 0.0041 | 0.0184 | - | PASS |
| 2K | nvfp4 | 0.0004 | 0.0041 | 0.0291 | - | PASS |
| 2K | nvfp4-mask | 0.0007 | 0.0038 | 0.0290 | - | PASS |
| 32K | f16-repeat | 0.0000 | 0.0000 | 0.0000 | 64 / 64 / 65 | PASS |
| 32K | q8_0 | 0.0009 | 0.0031 | 0.0118 | 64 / 64 / 65 | PASS |
| 32K | nvfp4 | 0.0029 | 0.0058 | 0.0213 | 64 / 64 / 65 | PASS |
| 32K | nvfp4-mask | 0.0023 | 0.0047 | 0.0216 | 64 / 64 / 65 | PASS |

The `mask` rows are compared with `f16-mask`, the others with `f16`. The storage error alone is the `mask` row: 0.0023
nats a token at 32K, under a quarter of the bar. NVFP4 loses more than Q8_0 at 32K (0.0029 against 0.0009). The scored
text is this repository's own English markdown and nothing longer than 32K was scored: other text and deeper contexts
are not measured.

### On the B70, with the shipped default (llama.cpp-9bww)

**First run: 2K PASS; 32K FAIL, on recall by one item; the loss is within the bar. The larger run below passes.**
Measured on 2026-12-26 at `64510593d0`, SYCL build, `level_zero:0`, same corpus and scorer, one load an arm: no `-ctk`
(NVFP4 K and V, F16 indexer) against `-ctk f16 -ctv f16`. Archive `measurements/q4i-9bww-64510593d0/quality`.

| context | NLL increase (nats/token) | upper 95% | mean KL | recall (arm / F16 / items) | verdict |
|---|---|---|---|---|---|
| 2K | -0.0032 | 0.0009 | 0.0284 | - | PASS |
| 32K | 0.0045 | 0.0067 | 0.0191 | 64 / 65 / 65 | FAIL |

The missed item is code 87799 at cell 17,250 of the first window, on its first digit. The other four digits are right
in both arms. Every CPU arm above, F16 included, misses the same item. Probability of the right first digit:

| B70 F16 | B70 NVFP4 | CPU F16 | CPU F16, mask | CPU Q8_0 | CPU NVFP4 | CPU NVFP4, mask |
|---|---|---|---|---|---|---|
| 0.561 | 0.159 | 0.008 | 0.451 | 0.007 | 0.016 | 0.001 |

So this item does not separate the KV types on the CPU. That explains the miss; it does not change the verdict. There
is no repeated F16 arm on the B70, and one item of 65 is one run of each arm. `llama-perplexity` runs the prompt path
only, so decode is not covered here.

**Larger recall run: PASS.** Asked for by the owner on 2026-12-26 and run that night at `c3f7ce8f4b` (same code as
`0970011dac`), B70, one load an arm and file. The corpus is the docs text of `7f6cba97b3` after the first 600,000
characters, so nothing the first run scored, with a code every 300 characters: four 32K windows, 534 recall items. The rule
was written down before the run (llama.cpp-9bww): the upper 95% bound of the paired drop in recall (Tango score interval) is
at most 1 percentage point, and the loss bar is the one above.

| context | NLL increase (nats/token) | upper 95% | recall (arm / F16 / items) | drop, upper 95% | verdict |
|---|---|---|---|---|---|
| 32K | 0.0026 | 0.0044 | 533 / 533 / 534 | 0.50 points | PASS |

Both arms miss the same item, so the plan's stricter bar (not one item lower) is met too. By the same interval the first
run's 65 items allowed a drop of up to 6.6 points: they were too few to tell the two caches apart. The two runs are not
pooled. Archive `measurements/q4i-9bww-c3f7ce8f4b/recall2`.

## What SYCL does with an NVFP4 KV cache (llama.cpp-o6kh)

Default for Qwen4 (llama.cpp-9bww): with neither `-ctk` nor `-ctv`, the common tools give a `qwen4exp` model NVFP4 for
K and V when the KV is on a SYCL device, flash attention is not disabled, the split is not `-sm tensor` and the head
size is a multiple of 64, and say so at WARN. Naming either flag turns the default off, and the one not named is F16,
so `-ctk f16` alone gives an F16 cache. A draft or MTP context is F16 unless `-ctkd`/`-ctvd` say otherwise;
`examples/speculative` alone chooses the draft's types as it does the target's. `llama-bench`, which has its own
`-ctk`, and the library API stay F16. `common_params_kv_cache_types` (`common/common.cpp`) is the one place that
decides, and `tests/test-kv-type-default.cpp` pins it. A session saved with an F16 cache is restored with `-ctk f16`.

| piece | behaviour |
|---|---|
| size | K and V of 512 values are 288 bytes each: 576 bytes a layer and cell against 2,048 in F16 |
| indexer | its raw and pooled keys stay F16 on `qwen4exp` whatever `-ctk` says (`llama_kv_idx_type`) |
| K and V types | the card's row-list attention and the decode room take K and V of one type, both F16 or both NVFP4 |
| card write | `SET_ROWS` F32 to NVFP4, with the codec of `ggml/src/ggml-sycl/nvfp4-row.hpp` |
| card read | the row-list attention decodes the 64-value blocks in registers |
| prompt attention | stays on the CPU and reads NVFP4 there |
| planner | at load, `llama_model_params::kv_hint` (the common tools set `LLAMA_KV_HINT_NVFP4` for K and V both NVFP4) sizes the KV and the decode room; at context open llama names the types with `ggml_backend_sycl_set_context_kv_types`. NVFP4 K and V are counted in blocks, every other type as F16. The load measurement builds its graph with the same types |
| rotation | ggml counts NVFP4 as quantized, so the Hadamard K/V rotation is on. A layer on a device with K and V in host memory has a copy of its matrices on that device, so that the rotations run there (`tests/test-llama-fused-kv-rows.cpp`) |
| saved state | a state restores into the types it was saved with; otherwise the refusal names both types and the option to set |

The results above were measured with the rotation on, and on the CPU backend.

`tests/test-sycl-kv-nvfp4-plan.cpp` compiles the codec for the host and compares it with `quantize_row_nvfp4_ref`,
which is what the CPU backend writes with. `ggml/src/ggml-sycl/tests/test-sycl-kv-nvfp4.cpp` compares the bytes and
the attention output of the card with the CPU's. It needs a GPU and runs by hand:

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:0 <build>/bin/test-sycl-kv-nvfp4
ONEAPI_DEVICE_SELECTOR=level_zero:1 <build>/bin/test-sycl-kv-nvfp4
```
