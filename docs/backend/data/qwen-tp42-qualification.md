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
