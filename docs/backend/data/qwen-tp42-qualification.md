# Qwen qualification after the first B70 experiments

Follow-up to [the first diagnostics](qwen-tp42-b70.md) under the
[Dec 18 experiment contract](../../plans/2026-12-18-sycl-qwen-critical-path.md). A numerical
mismatch excludes the pair from latency scoring. Opt-in switches are not production defaults.

## Cross-card Qwen4 (yky5): different predictions

Same 44fac3038b binary, model and greedy input on B70 then B50, with one load per card.
Used the [plain fixed-prefix protocol](../fixed-prefix.md) with neither optimization, spread nor swap
enabled. 4065 tokens of `lazy-reclaim/deep-prompt.txt`, 64 predictions (no EOG), context 1048576,
batch 2048, ubatch 512. Both guards VALID, inner and outer exits zero. Both demoted 10 KV layers,
but placement differed:

| Card | Device triplets | Ring / CPU layer-batches | Peak sampled host backing GiB |
| --- | ---: | ---: | ---: |
| B70 | 6604 | 0 / 126 | 23.71 |
| B50 | 1695 | 0 / 297 | 40.50 |

The B50 was fed the B70's token IDs even after a disagreement. Logits first differed on prediction 0
(max absolute delta 3.157647, RMS 0.880716). The top token changed at zero-based steps 2, 4, 7, 16,
21, 36, 37 and 58. At the first flip (last input position 4066) B70 ranked 2497 over 22098,
15.10805 vs 14.59737; B50 ranked 1835 over 2497, 14.64533 vs 14.58080. This is not a matched
placement and plain mode does not localize a layer. Do not infer a card defect or score speed.

SHA-256:

```
2a541a51c4e4884e5975f690583bb5f66e23d8f6de7da4620c0f881097eaaa44  deep-prompt.txt
dbc656b7427c9c65ecbf3795840752a23a1a5be1ce31e96b3d174e384da526be  test-fixed-prefix
a4df912582fb1b3c3776be158d7d7a851ae6d6b356a5f653b4331383520f2886  libggml-sycl.so
7c0570bebfe53bdd130a2b1fd13ac6357c6e0c47c4af061f4ca3ed36e74826c6  B70 rows.bin
1792f14326883ba9adb1a26db0276d46c78bba9b76dccefd4fe207b3f1b8c84a  B50 rows.bin
```

## Qwen3.8 IQ4_NL: first divergence (9ob1)

B70, same deep input and 44fac3038b backend, f67459e2b6 probe, `layers` on both arms.
Default context 262144, batch 2048, ubatch 512, four threads, warmup on, 4065 input tokens,
296 predictions to reference EOG (cap 640). No swap. Both VALID, exits zero; comparison exit 1.

| Placement | Device triplets | Ring / CPU layer-batches | Peak sampled backing GiB | Startup s | First logits s | 32 / 128 predictions s | Later median / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 4661 | 0 / 342 | 66.25 | 295.713 | 34.929 | 39.133 / 49.153 | 100.823 / 115.446 |
| Spread | 4682 | 8 / 415 | 76.63 | 298.924 | 38.777 | 43.299 / 54.787 | 119.777 / 141.308 |

These are instrumented diagnostics, not speed evidence. Spread reported failed segmented
recording and per-op fallback. No 512 sample. The prompt's first rank change in token-major
order swaps 339 and 252 at position 0, layer 14. The first set change is layer 40 at the
same position: 4 becomes 270. On the last input (4064), residuals first differ at layer 1
(max 2.42e-5, RMS 4.66e-6), ranking at layer 8 and set at layer 16 (28 becomes 272).
The first logit row differs by max 1.06246, RMS 0.20639, yet both predict 271. Only steps
140 and 201 disagree on argmax. At 140 (input 4204), default chooses 1037 over 28999
(19.61251 vs 19.55232); spread reverses them (19.69135 vs 19.40966). A first observed
residual is not proof of the responsible kernel. Both runs retained all 7665 MiB of device
KV room; the 12352 MiB host headroom on spread is reserved even with swap disabled.

## Past-only swap simulation (idor)

`python3 scripts/replay-sycl-moe-swap.py HIST38 --spread-slots 4682 --triplet-bytes 2764800
--prompt-gate 1.85 --period 16 --cap 16 --startup-cap 96` on the **default reference** routes,
not the divergent candidate. Use the final spread plan's 26 x 98 and 22 x 97 slots for all
policies, and the earlier Shift K as a model input. Each triplet carries 2764800 payload
bytes; pinned capacity charges 2766336. Skip 4063 cropped final-layer rows. Prediction 0
is prefill, not a decode; 295 actual decode steps. Host jobs count layer-steps with a miss.

| Policy | Hits at 32 / 128 / 295 | Host jobs at 32 / 128 / 295 | Startup evictions | Final evictions / admits | Peak transient payload MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| No moves | 3129 / 12818 / 29357 | 1536 / 6144 / 14160 | 0 | 0 / 0 | 0 |
| Prompt then freeze | 6309 / 35613 / 86841 | 1491 / 5744 / 13058 | 3655 | 3655 / 3655 | 9637.2 |
| Capped | 3724 / 17887 / 48429 | 1536 / 6144 / 14146 | 96 | 384 / 384 | 253.1 |
| Current | 6437 / 40551 / 104127 | 1487 / 5233 / 11168 | 3634 | 7263 / 7263 | 9581.8 |

The cap eliminates only 14 of 14160 host jobs despite 19072 extra hits. Current eliminates
2992 at the expense of 7263 transfers each way. No migration completion, remap time, physical
peak or end-to-end benefit can be inferred from route replay. Keep swap off.

## Isolated numerical and conversion tests

B70, integrated SYCL library SHA-256 `51e34041dba8e64d7fb93b768f03955bcdc1d12867c8f3e7752d0ff3b29afe94`.
`test-sycl-f16-dot4` with profiling, direct legacy `--write-reference`, direct `batched`
and graph-enabled `1` with `--check-reference`. All guards VALID. Only batched matched
legacy bit for bit across both bindings, both decode widths, T=7/230/512 and the explicit
precision control. 35 strided calls and 85 control calls vs 186330 legacy calls. Fifth pass
on replacement buffers took 105 / 114 us at 8192 / 10240 channels. Profiling skews the loop;
these are not application speedups. Mode `1` failed (exit 1) despite three replays per
binding: on the fifth pass with replacement buffers, 558 of 8192 and 718 of 10240
results differed bitwise. At index 0
it returned 1 instead of `0x1.000004p+0` on the first binding.

`test-moe-pp-batched-dequant --iq4-nl-bench` VALID, both exits zero. The existing grouped
converter passed CPU parity with guards, reversed pointer tables and offsets. Two observations
per route, ABBA, five groups each. For 68 experts and 222822400 scratch bytes, gate/up
2560x640 took 1.61–1.81 ms grouped vs 2.21–2.36 ms singly; down 640x2560 took 1.61–1.69
vs 2.21–2.24 ms. One launch instead of 68. The 96x3 tail took two launches for 129 experts.
No staging, GEMM or prompt wall time is included. Keep grouping enabled.

B70 Mistral counted through 10 and B50 GPT-OSS gave exactly one answer line with the embedded
template, medium effort and zero budget. Both guards VALID, all exits zero, DOT4 `batched`,
late claim and SOA enabled. Controls do not establish Qwen parity.
