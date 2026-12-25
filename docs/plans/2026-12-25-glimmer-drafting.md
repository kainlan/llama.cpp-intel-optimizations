# Glimmer Q8 on the B70: more tokens per target pass

Date: 2026-12-25. Epic: llama.cpp-bskz. Follows `2026-12-24-glimmer-b70-q8.md`.

The user asked to take over the useful work of https://nanowire.sh/logs/muse-glimmer-arc-pro-b70/ (one Arc Pro B70, the
B-Line engine, Meta's INT4 weights). This page says what applies to us, what does not, and in which order we build it.
Sources: B-Line's code (Apache 2.0), our own code and logs, papers and upstream pull requests. Figures are marked as
measured here, claimed by an author, or estimated.

## Where we are

Muse Glimmer 1.5 30B Q8_0 with the DFlash-2 drafter (Q4_0), `--spec-draft-n-max 7`, greedy, default settings, one run each
at e474922a9f: 38.3 t/s on code, 26.0 t/s on prose. That is 3.0 and 2.0 tokens per round. The usual round is about 76 ms:
2.5 ms feature pass, 12.2 ms draft, 61 ms target pass with sampling.

"acc per pos" in the server's print is cumulative. On code it reads .70 .45 .33 .19 .14 .11 .08. The chance at each
position, given the ones before it, is about flat: .70 .65 .73 .57 .75 .80 .82.

## Rule for all of it

The target checks every token, and we accept a drafted token only when it is the one the target itself picked. That keeps
the output distribution exactly the target's, greedy and sampled, for a chain, a tree or a copied run. Rejection tests
between drafter and target probabilities are not needed and are not planned for trees. Texts can still differ from a run
without a drafter where two tokens are nearly tied, because a pass of another width rounds differently. A test that finds
a difference must show such a near-tie.

## What we build, in order

| Step | Task | Gain | State |
|---|---|---|---|
| Rank log: where the target's token stood in the drafter's candidates | d9ds | decides the tree | being built |
| Target pass time at 1 to 96 rows | thsq | decides tree and copy width | being built |
| Drop the unused logits copy (6.5 MB a round) | c0a4 | about 1 % (estimate) | being built |
| Reserve only the output rows the drafter asks for | wu1o | about 390 MiB of VRAM (from the code) | next |
| Copy lookup beside the drafter | aiv7 | large on file edits, none on new text | being built |
| DBlaze-P8 drafter | ls16 | 2 to 7 % more tokens a step (author's claim) | waits for the user's yes to the download |
| Candidate tree, 16 to 24 rows | d9ds | code +6 to +25 %, prose +12 to +40 % (estimate) | after the two measurements |
| Drafting at temperature above 0 | kyiu | not known | measure first |
| Few-row Q8_0 kernel at the memory rate, f16 activations | r0gq | up to 8 % of a round (estimate) | probe first |
| Prompt at `-ub 1024` | c2ws | up to 16 % (extrapolated) | measure first |
| One primitive cache entry per engine | e0mp | not known | count creations first |
| Follow-up turns after a long first one | ddda | not known | measure first |

## The candidate tree

**Go or stop.** Build it only if the target's token is the drafter's second choice in about 30 % or more of the misses, or
if a replay of logged rounds shows +10 % or more, and if the pass time stays flat to 24 rows. An 8-row tree is not worth
building for code. The drafter's block stays at 8 rows; a 16-row block costs 6.5 ms more here and lost on code.

**Building it.** Best first by the product of the probabilities along the path (DDTree, https://arxiv.org/abs/2604.12989),
which is the best tree of N nodes for that score. Two papers find the best size at about 32 nodes on their hardware
(https://arxiv.org/abs/2607.08642, https://arxiv.org/abs/2611.12356). The selector is overconfident away from its greedy
path: the second paper measured its first choice right 89 % of the time on that path and 18 % just after a fork. The
lattice holds only the top 16, so the score is normalised over those; a constant factor for the missing mass gained
nothing clear in the replay at 16 rows (d9ds). A temperature above 1 flattens the score (B-Line uses 1.4). In the replay 2
was best on prose, and 1.4 and 2 were about equal on code. Keep the number of rows fixed, because a new row count costs about 50 ms the first time.

**Checking it.** Every row stays in the slot's own sequence. The batch gets an optional parent index per row; the mask
hides rows of the current batch that are not ancestors, and a row's position is its depth. Rejected rows are removed by
cell, because a range of positions cannot tell siblings apart. Branches as sequences are the wrong tool here: the
sliding-window cache grows with the number of sequences (about 1.3 GB for 16, estimate), and tagging the prefix is slow at
long context. The drafter gets the target's features for the accepted path only.

**Upstream.** Tree checking is open there as LiteTree (pull requests 35095 to 35098, 2026-12-18): parent indices in the
batch, CPU and CUDA, one slot. Read it before writing the batch part and use the same shape of interface where it fits, so
that a later sync does not collide.

## Copy lookup

An index over the tokens seen offers a long copied run; the target checks it in one pass. B-Line lets a match win outright,
with a longer match needed when cold, a length that grows after good rounds, and a pause after bad ones. LinearSpec
(https://arxiv.org/abs/2612.02985) found that an ungated lookup loses accepted length, and gates it by agreement with the
drafter's first three tokens. We build the first form, because it saves the drafter's pass, and measure it on an edit prompt
and on ordinary text. If ordinary text loses speed, add the gate.

## Upstream changes to read

- 35740: separate graph slots for the drafter's feature pass and its draft pass (author's claim: +3 %).
- 33487: SYCL flash attention on `kv_rows`, B70 with this model and drafter (author's claim: -10 % wall time).
- 33537: smaller output reserve for a drafter, the same fault as llama.cpp-wu1o.
- Issue 170 of z-lab/dflash: 3 accepted tokens in llama.cpp against 5.5 in vLLM with the same drafter, cause unknown. If our
  acceptance is low for the same reason, that is worth more than a tree. See "Open questions".

## What we do not take

- **Separate compute buffers:** a SYCL context never shares them (`llama_context::sched_shareable`).
- **Paged KV and a map of recorded graphs:** they cure a freeze that we do not have with the drafter. Passes of more than
  one row are never recorded.
- **The cliff past 16 rows:** it belongs to upstream's fused gate/up kernel, which is not in our tree and rounds activations
  to 8 bits.
- **int8 KV:** it rounds values, so it is not lossless, and KV takes 149.5 MiB at 4K.
- **Sparse attention and INT4 weights:** both change the output.
- **The zero-point kernel:** Q8_0 has no zero point. Only its way of reading memory carries over (r0gq).
- **`SYCL_CACHE_PERSISTENT=1`:** reported to crash with oneAPI 2026.2.

## Open questions

1. Answered (llama.cpp-lgwc): we lose no accepted tokens by running on the card. By reading, our DFlash-2 path matches the
   authors' code, vLLM, SGLang and B-Line in every step. Measured on the B70 along the text of a CPU run (upstream pull
   request 35740's prompt, `n-max` 3), at the 91 positions where the CPU run drafted, the CPU accepts 1.48 tokens and the
   card 1.49. Whole runs differ (2.79 tokens a round on the CPU, 2.30 on the card) because the two texts part early. The
   drafter's 8-bit activations cost nothing measurable, and neither does reuse of the prompt cache (llama.cpp-lj5z). The
   5.66 on HumanEval that an earlier version of this page compared with belongs to another pair: Glimmer 1.0 with
   incoai's drafter, at block 16. Not measured: a Q8_0 or BF16 drafter (llama.cpp-ls16).
2. How much of the last 5 ms of the target pass is launch gaps, logits readback or primitive creation?
3. Does a replaced oneDNN primitive cost microseconds or milliseconds (e0mp)?
