# Glimmer on the B70: fast by default, configured by the backend

> **For Claude:** Execute this plan with team-driven-development (invoke `codescout-toolkit:team-driven-development` with
> the Skill tool); it is the only execution path.

Date: 2026-12-26. Epic: llama.cpp-bskz. Status: **approved by the user on 2026-12-26** (ruling 8).
Follows `2026-12-24-glimmer-b70-q8.md` and `2026-12-25-glimmer-drafting.md`.

**Outcome:** `llama-server -m <Glimmer file>` gives the best speed this machine can reach for that file, with no
environment variable and no drafting flag. The backend and the server work out the kernels, the memory plan, the drafter
and the draft length themselves, and say in the log what they chose and why.

**Proven baseline** (B70, driver 26.44, master e56eef5e91; `.codescout/scratch/arc-compare`):

| | Decode, no drafter | Decode, drafter | First token, short prompt | 3414-token prompt |
|---|---:|---:|---:|---:|
| intel-arc-inference-server, INT4 | 36.8 t/s | 105 t/s | 0.17 s | 2.0 s (1.03 s in its int8 mode) |
| ours, Q4_K | 31-32 t/s | 21 t/s | 0.29 s | 2.3-2.6 s (1.97 s on a quieter host) |
| ours, Q8_0 | 18.5 t/s | 41-42 t/s (49 on a quieter host) | 0.43 s | 2.8 s |

Both servers accept the same number of tokens per pass (3.73 theirs, 3.78 ours on Q8_0). The gap is the time of a round.
Our Q4_K file holds the same 4-bit codes as Meta's INT4 release, so the two rows compare the same weights.

**Hard requirements:**
R1. A Q4_K pass of 1 to 63 rows reads each weight once, and its arithmetic is exact in the weights.
R2. No kernel that rounds activations to 8 bits becomes a default before the user has seen its quality numbers. Q8_0 must not lose quality.
R3. One function decides which kernel serves a dense product. The dispatcher, the fusions, the op-support answer and the memory planner all ask it.
R4. Every buffer a chosen kernel needs is planned at load, owned by a `mem_handle` or `alloc_owner`, and given back with its owner. Memory that no chosen kernel needs is not reserved.
R5. The host does no work in a drafting round that the card can do, and waits only for data it reads.
R14. Q4_K with its drafter decodes at the reference server's speed, 105 t/s, on the same prompts, card and day.
R13. Submitting a pass costs the processor less time than the card needs to run it, on Q8_0 and Q4_K, also on a loaded host.
R6. The drafter's call costs no more than its kernels need. Target: 6 ms, from 12.3.
R7. The server picks the draft length, "do not draft" included, from measured pass times and the acceptance it sees.
R8. A drafter is found, checked, placed and announced without a flag. An explicit flag always wins.
R9. The prompt path uses the int8 units where R2 allows it, and the first request is as fast as the second.
R10. The change adds no user-facing variable, and the number of `GGML_SYCL_*` names goes down.
R11. Mistral, GPT-OSS, Gemma 4 and Qwen keep their correctness gates and their baselines on both cards.
R12. The whole outcome is shown with the plain command on the B70, for Q4_K and Q8_0.

**Implementation choices:** see "Design". They can change when a measurement says so; the requirements cannot.

**Fact ledger:**
- Documented guarantee: Xe2 does 4096 int8, 2048 f16 and 1024 non-XMX int8 operations per clock and Xe core
  ([Intel slides](https://cdrdv2-public.intel.com/824434/2024_Intel_Tech%20Tour%20TW_Xe2%20and%20Lunar%20Lakes%20GPU.pdf)).
  int8 x int4 runs at the int8 rate, not twice as fast. So 4-bit weights save bandwidth, not arithmetic.
- Observed: every block of the 418 Q4_K tensors in our file has one scale and one minimum. Mistral Q4_K_M does not.
- Observed: the probe kernel 5785de3629 matches its reference bit for bit in 36 of 36 cases. Its products for a 16-row pass add up
  to about 37 ms. A whole 16-row pass takes 253 ms today.
- Observed: one Q8_0 round, in ms: target submit 55.7 and wait 5.3, drafter submit 6.3 and wait 3.7, feature pass 0.9.
- Observed: a pass of two or more rows is never recorded, ends in a blocking wait, and copies 16 x 202048 floats (12.9 MB) to
  the host (`llama-context.cpp:6519`).
- Observed: the source reads 708 `GGML_SYCL_*` names: about 250 diagnostics, 144 opt-ins, 117 tuning numbers, and at least 2 dead.
- Inferred: two f16 buffers (273 MB on Q4_K, 71.5 MB on Q8_0) are needed only by kernels this plan replaces.
- Observed, Q8_0: a thread sample of 4 s of drafted decode shows the submitting thread busy for about 50 ms of an 85 ms round. Over half of
  that is our own bookkeeping (heap, handles, locks, name lookups); driver, SYCL runtime and oneDNN take about 13 ms. One run on a
  loaded host, on efficiency cores (`.codescout/scratch/round-anatomy/perf4.data`).
- Observed, Q4_K with the new kernel (85ea42531c), 16 rows: the same thread waits for the card 82 % of the time, on a quieter host. A pass
  takes 63 ms, of which the products take about 50. So here the card is the limit. The probe suggested 37 ms for the products.
- Observed, ms per pass, old path against new kernel: 1 row 32.6 / 46.7, 2 rows 46.8 / 47.2, 4 rows 81.8 / 48.2, 8 rows 149 / 50.3,
  16 rows 253 / 63.3, 32 rows 264 / 73.7 (`.codescout/scratch/int4-rows-logs/r2`, one run each).
- Untested: what int8 activations with one scale per token do to the quality of our Q4_K file.
- Untested: whether a drafter file names its target well enough to be matched without a flag.

**Critical sources:** the two earlier plans; `docs/backend/sycl-memory-design.md`;
`docs/design/sycl-canonical-memory-architecture.md`; the documentation of intel-arc-inference-server (its program was run in a
sandbox; its code is AGPL and was not copied or disassembled).

**Review gate:** none (dashboard reviews are not set up in this repository).

**Rulings:**
1. [2026-12-26] What to do about the gap: "We should plan out and research all of this, following our unified memory
   architecture in the syscl backend and the design goal that all of this is automatically configured and the best without a
   bunch of user variables to get performance better".
2. [2026-12-23] Prompt kernels may round activations to 8 bits by default where the CPU backend does the same. Q8 must not lose
   quality.
3. [2026-08-16, 2026-09-18] Placement decides the executor. The loaded layout decides the kernel. One layout per weight.
4. [2026-11-24] The context is never shrunk to make something fit.
5. [2026-11-27, 2026-11-28] Memory is allocated up front and reclaimed lazily, inside the request that needs it.
6. [2026-10-17] No layer-count flag (`-ngl`) in any gate, script or fix.
7. [2026-12-23] Sonnet implements, Opus reviews, Fable only when the user asks.
8. [2026-12-26] Build the rest of the plan as written, or change it first? "yes do the rest of it". The two quality decisions
   (packages 2 and 8) stay with the user.
9. [2026-12-26] The speed goal: "we should be able to match the 105 reference server too". It is requirement R14.

---

## Design

### 1. One route record for dense products

Today a dense product's kernel comes from a priority list (`k_mul_mat_priority`), a capability table, several fused paths with
their own conditions, and an op-support function apart from all of them. The planner reserves memory from the weight type alone. That is why
273 MB stay reserved for kernels that a faster path has replaced, and why each new kernel brought its own variable.

The new form is one list of routes in a header without SYCL calls, so host tests can check it:

- **Input facts:** weight type, loaded layout, the one-scale fact, K, N, row count, activation type, whether the graph may be
  recorded, and what the device can do. Facts name capabilities (ESIMD, 2D block loads, int8 XMX), never a card or a model.
- **Each route states:** which facts it accepts, what scratch it needs (bytes, zone, owner), whether it is exact or rounds
  activations, and whether it can go into a command graph.
- **Pick:** the first route that accepts. The old selection is the last entry, so an uncovered product behaves as today.
- **All readers ask it:** dispatcher, RMSNorm fusion, op support, the planner's scratch claim and the draft's room estimate.
- **At load** one log line per weight group names its route for 1, 2-63, 64-512 and more rows.
- **One debug variable** switches routes off by name for bisecting. It replaces the per-kernel switches of the routes that move in.

Amended when the record landed (llama.cpp-17wy): the load line says, per weight group, whether the plan reserves the
f16 slots, not a route per row range; a route states which buffer it reads, and the zone plan sizes it; the record has
no field for rounding or for recording, which are added when a reader needs them; op support asks no reader, since
every route declines to a later one.

I looked at two other forms. Another variable per kernel is the least work, but it is what the user asked us to stop. Moving every
kernel of the backend at once would touch all models before anything gets faster. So only the dense routes this plan touches
move now.

### 2. Facts about a weight are found at load

The one-scale fact is computed from the host bytes while they are uploaded, and kept in `ggml_tensor_extra_gpu` beside the
layout. `set_tensor` clears it. A block that breaks the rule ends the scan, and that weight keeps the general path. The weight
is neither copied nor reordered, so the one-layout rule holds.

### 3. Memory

| Buffer | Zone and owner | When planned | When it does not fit |
|---|---|---|---|
| Rounded activations, up to 63 rows (about 1.3 MB per product) | RUNTIME, the context's slot record | at load, from the route's own figure | the exact route runs, named once in the log |
| Rounded activations, prompt | RUNTIME, same record | same | same |
| f16 weight and activation copies | RUNTIME | only if a route picked for some weight and row count asks for them | as today |
| Drafter weights and KV | WEIGHT and KV, the drafter's own load | room kept in the target's plan, after the target's KV | no drafter, with the reason in the log |
| Recorded passes (package 12) | the context's graph slots, keyed by row count and epoch | a new term in the plan | that row count is submitted directly |

About 230 MB can go to KV or to the drafter on Q4_K (estimate). This holds only when all row counts, micro-batches above 512 rows, the drafter's Q4_0
weights and the B50 are covered by a route that needs no copy. The record answers that per weight, so there is no guess.

### 4. What happens in a round

| Step | Today, Q8_0 | Change |
|---|---|---|
| Target pass, 16 rows | 61 ms | Q4_K: the new kernel. Q8_0: near its memory floor of 46.3 ms already |
| Logits | 12.9 MB to the host, sampled there | greedy: the best token per row is chosen on the card, 64 bytes come back. Sampling with a temperature: the top candidates come back. Grammar, logit bias and token probabilities keep the full copy |
| Feature pass | the host waits for it | submitted without a wait; the draft call follows it in the queue |
| Draft call | 12.3 ms, against a floor of 4.5 | profile it, then fix the largest item first |
| Submission, all passes | about 50 ms of processor time, beside the card's work | see below |

**The kernel comes first, submission second.** On Q4_K the thread that feeds the card needs about 11 ms of a 63 ms pass, so faster submission
gives little until the kernel is faster. On Q8_0 it is busy for about 50 ms of an 85 ms round on a loaded host, close enough to the card's
time that any delay shows. Over half of that is our own bookkeeping, repeated for every node of every pass although nothing changed: handles
are taken and released, weights are looked up in maps keyed by name, variables are read again, small objects are allocated and freed. The
cure that fits the memory design is to resolve a graph once and keep the result, with the handles it holds, while the same graph and plan are
in force. A new plan, a freed handle or a changed graph drops it. This helps every model and also the oneDNN passes, which cannot be recorded. Recording comes after
it, and only if it still pays.

### 5. Draft length

Before each round the server picks k, the number of drafted tokens, to get the largest

    (1 + p1 + p1*p2 + ... + p1*...*pk) / (t_draft + t_verify(k + 1))

where k = 0 means no draft, with `t_draft` = 0.

- `p_i` is the measured chance that position i is accepted, given the ones before it, for this slot.
- `t_verify` comes from a table of time per row count: 1, 8 and 16 rows, and the same for the drafter. The server measures it at load, on the
  passes that also warm up the kernels, so the first request no longer pays for that.
- The table is fixed for the life of the process and stored with the existing tuning cache, keyed by device, driver, build,
  both model files, context and micro-batch. A later start reads it.
- Choices depend only on the table and on token counts, never on the clock. The same table and the same prompt give the same text.
- Few row counts, because a new row count rebuilds the graph (llama.cpp-lre8 measures 75 to 110 ms on Qwen).
- The drafter's block has a fixed size, and only the number of tokens to verify changes. A drafter that can make a tree runs
  min(trained block, 8) rows: a chain of up to 7, and a tree of 15 for 16 target rows. Other drafters run their trained block.
  Amended 2026-12-27 after a run on the B70 (llama.cpp-lvqj): Glimmer's drafter has a trained block of 16. At that size the automatic mode
  gave 30.2 t/s on Q8_0, against 57.4 for the fixed chain of 7 with a tree of 15, and it never offered the tree.
- After switching drafting off, the server tries one drafted round again after 32 tokens, then after 64, 128 and at most 256.
  Amended 2026-12-27 (llama.cpp-lvqj, review round 3): without a limit, a long stretch that does not draft kept drafting off for about as long
  again. In a simulation with the B70's Q8_0 times, good text after 3000 bad tokens ran at 0.44 of the best fixed length, with the limit at 0.83.

A fixed length per model would be simpler, but it is wrong on another card, with more slots, or on text that drafts badly: chain drafting on
Q4_K gives 21 t/s where no draft gives 31. A controller that times every round would react to other programs on the host
and change the text from run to run.

### 6. Finding and placing the drafter

Order: an explicit `-md` or `--spec-type`; a head inside the target file; a drafter file in the target's directory; none. A file in
the directory counts only if its architecture is a drafter's, and its embedding width, vocabulary and layer references match the target.
Two matching files: the server takes neither and names both.

A drafter found this way is used only if it fits whole on a card beside the target and the full requested context. One that lands
partly on the CPU gave 5 to 14 t/s where no draft gives 18. An explicit `-md` still loads as the user asked, with a warning.

### 7. What this should give

Estimates, for a round with 3.7 accepted tokens. None is measured.

| After | Q4_K round | Q4_K | Q8_0 round | Q8_0 |
|---|---:|---:|---:|---:|
| today | about 140 ms (chain of 5, 2.9 tokens) | 21 t/s | 79 ms | 49 t/s |
| packages 1 and 2, kernel as it is | about 79 ms | about 47 t/s | 79 ms | 49 t/s |
| package 1 at the probe's rate | about 66 ms | about 56 t/s | 79 ms | 49 t/s |
| packages 4, 5 and 9 | about 52 ms | about 71 t/s | 70 ms | about 54 t/s |
| reference server | 35 ms | 105 t/s | | |

**The budget for 105 t/s (R14).** Card, weights and accepted tokens per pass are the same as the reference's, so only the time of a round
differs. 3.73 tokens at 105 t/s is a round of 35.5 ms.

| Part of a round, 16 rows | Reference | Ours now | Budget | Package |
|---|---:|---:|---:|---|
| Matrix products of the target | | 50 ms | 25 ms: 14.9 GB at the 590 GB/s the probe reached on its best shape | 1 |
| Attention, norms, copies, rounding | | about 7 ms | 4 ms | 1, 5 |
| Gaps between launches | | about 6 ms | 1 ms | 9, 12 |
| Whole target pass | 28 to 33 ms | 63 ms | 30 ms | |
| Draft call | 5.5 ms | 12.3 ms | 5 ms, beside its 4.5 ms floor with the Q8_0 head; a 4-bit head lowers the floor | 5 |
| Feature pass, sampling, commit | in the above | about 4 ms | 0.5 ms | 4 |

**Measured 2026-12-26, after this budget was written** (llama.cpp-54rz, c-rwny): the 590 GB/s came from reading one 15 MB weight again and again, probably
from the card's cache. Over distinct weights the probe's kernel has reached at most 484 GB/s, so the products would take about 37 ms at its rates, not 25,
and take about 50 ms at the backend's. Both ran with the same split and prefetch, so the cause is the kernel program or its build; it is not found yet.
Joining the products that read one activation into one launch is estimated to bring about 33 ms. Q8_0 through oneDNN reads distinct weights at 549 to
587 GB/s on this card, so the memory allows more than this kernel gets yet. Closing that difference belongs to package 1.
**Later the same day:** the difference between probe and backend was a 64-bit division in the kernel. Without it, and with one activation scale per 256
columns, the best measured rates are 478 to 543 GB/s on the large weights, about 32 ms of products for 16 rows. One launch for a whole group gains under 1 ms.

The budget has no slack at 16 rows. Two things give some: rounds with fewer rows where the draft is weak (the reference checks 4 rows in 27.9 ms),
and better drafts per row (package 6). Each package reports its line of this table, and one that misses it says what holds it. The run is not done while R14
is open: if every package lands and the round is still too long, the largest line left gets the next package.

---

## Workpackages and Team Topology

**Tasks:** 1 = llama.cpp-54rz, 2 = llama.cpp-mshx, 3 = llama.cpp-17wy, 4 = llama.cpp-pd2e, 5 = llama.cpp-c4p4, 6 = llama.cpp-lvqj, 7 = llama.cpp-4d2f, 8 = llama.cpp-6q3l, 9 = llama.cpp-w2tj, 10 = llama.cpp-8i02, 11 = llama.cpp-fy5s, 12 = llama.cpp-78he, 4b = llama.cpp-1eno. Plan completion: llama.cpp-q8pf.

**Widest wave:** 3 tasks at once.
**Review plan:** one Opus review and one tester on the integrated diff of each wave. Package 3 (memory claims) and package 4 (waits and
lifetime) get their own Opus review first.
**Build mode:** per-lane gates in each lane's own worktree. All card runs are the lead's, one at a time under `GPU.lock`.

### Parallel Tracks

| Track | Workpackages | Description | Shared resource constraints |
|-------|--------------|-------------|-----------------------------|
| A | 1, 3, 9, 8, 12 | kernels, routes, memory, submission | `ggml-sycl.cpp`, one lane at a time |
| B | 2, 11 | quality and qualification, lead only | the B70 |
| C | 4, 5 | the round | server and context code, then `ggml-sycl.cpp` after 9 |
| D | 6, 7 | automatic drafting | `common/`, after the Qwen session's package 8 |
| E | 10 | variables and docs | last |

### Dependency Graph

```dot
digraph dependencies {
    rankdir=LR;
    1 -> 2;
    1 -> 3;
    3 -> 5;
    3 -> 7;
    3 -> 8;
    2 -> 8;
    4 -> 6;
    4 -> 11;
    6 -> 7;
    3 -> 9;
    4 -> 12;
    9 -> 12;
    12 -> 11;
    3 -> 10;
    2 -> 11;
    5 -> 11;
    7 -> 11;
    8 -> 11;
    9 -> 11;
    10 -> 11;
}
```

### File Ownership Map

| File/Directory | Owner package | Conflict/Risk |
|----------------|---------------|---------------|
| `ggml/src/ggml-sycl/q4-int4-*` | 1 | new files |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | 1, then 3, 9, 5, 8, 12 | hot file, serial in that order; the Qwen session edits it too |
| `ggml/src/ggml-sycl/dense-route.hpp` (new) | 3, then 5 and 8 add entries | hot contract; readers: 5, 7, 8, 9, 12 |
| `ggml/src/ggml-sycl/zone-sizing.hpp`, planner claims | 3 | the draft's room depends on it |
| `src/llama-context.cpp` | 4 | shared with upstream; keep the change small |
| `tools/server/server-context.cpp` | 4 (verification), then 6 | not touched before the Qwen session's package 8 lands or is dropped |
| `common/speculative.*`, `common/arg.cpp`, `common/common.*` | 6, then 7 | same condition |
| `ggml/src/ggml-sycl/tuning-cache-io.hpp` | 6 | file version rises by one |
| `docs/backend/sycl-env-vars.md`, `tests/CMakeLists.txt` | each package hands its lines to the lead | append-only |

**Merge order:** 1, 3, 4, 9, 5, 6, 7, 8, 12, 10. The Qwen session (reach it by its name) is told before each merge that touches a
shared file.

### Package 1: A Q4_K pass of a few rows reads the weights once

**Task:** llama.cpp-54rz, in progress on `glimmer/int4-rows`. **Depends on:** none.
**Output:** the kernel, the one-scale fact on the weight, one predicate. Off by default.
**Task level:** hardest (ESIMD kernel). **Expected review rounds:** 2.
**Requirements:** R1
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R 'test-sycl-q4-int4' --output-on-failure` passes, a block with two scales is refused, and one changed weight code is seen.
- [ ] On the B70, `test-sycl-q4-k-int4-rows-backend` matches the reference bit for bit at 1, 2, 8, 15, 16, 24 and 63 rows.
- [ ] `llama-batched-bench` at 8 and 16 rows takes under 45 and 52 ms a pass (149 and 253 on master, 50 and 63 now). The budget line is 25 ms of products at 16 rows; a joint gate-and-up kernel follows if one kernel per product cannot reach it.
- [ ] No row count is slower than on master: `llama-batched-bench -npl 1,2,3,4,8,12,16,24,32`. One row stays on today's kernel unless the new one beats it.
- [ ] With the switch off, `llama-server` gives the same tokens as master.
**Gate:** the first line above. **Risk:** the gate and up product (57 % of the time) runs at 431 GB/s where others reach 589.

### Package 2: Does rounding activations cost quality on this file

**Depends on:** 1. **Output:** a table for the user, then the default. Lead only, no code beyond a diagnostic build.
**Task level:** bounded. **Requirements:** R2
**Arms:** exact f16; today's default; int8 with one scale per token (what Meta trained for); the CPU backend; a repeat of the exact arm.
A 6-bit arm must fail, or the test proves nothing.
**Acceptance Criteria:**
- [ ] `llama-perplexity` on three texts, one of them from outside this repository: the new arm is no further from the exact arm than the CPU backend is.
- [ ] MANUAL user: has seen the table and said yes before the default changes.
**Stop rule:** if it fails, the kernel stays off, and f16 activations with the same weight reading are tried once.
**First result 2026-12-26:** one scale per token fails on text 1: KL 0.0245 against exact f16, same top token 92.1 %, perplexity up 1.2 %; the 6-bit control has
0.0137. Meta's recipe names this rounding for these weights, so the f16 path is not strictly the truth for this file, but the higher perplexity points the same
way. Before f16 is tried, the kernel moves to one scale per 256 columns, the CPU backend's rule for Q4_K: fake rounding with it had KL 0.0024 and an unchanged
perplexity on the same text.

### Package 3: The route record, and memory planned from it

**Depends on:** 1. **Output:** `dense-route.hpp` (hot contract). **Task level:** hardest (lifetime, planner).
**Expected review rounds:** 3. **Requirements:** R3, R4
**Acceptance Criteria:**
- [ ] A host test, `test-sycl-dense-route`, walks every route over weight type, layout, rows and device capability, and pins today's choice for each product this plan does not change.
- [ ] A source gate, `test-sycl-dense-route-readers-source.py`, fails when the dispatcher, fusion, op support or planner decides without the record.
- [ ] `test-sycl-alloc-policy.sh` and the zone sizing tests pass.
- [ ] The load log of Q4_K with its drafter shows the f16 slots gone, or names the weight that still needs them: `grep 'dense route' <log>`.
- [ ] Mistral and GPT-OSS completion gates pass on both cards: `scripts/sycl-canonical-gates.sh`.
**Risk:** the present int8 prompt path uses both f16 slots as scratch, so it needs its own planned scratch first.
**From the Qwen session (2026-12-26):** Qwen4 has dense weights too, so its scratch and its number of experts on the card can change. Compare its load log before and
after, and ask that session for a timed run before the merge.

### Package 4: The host's part of a round

**Depends on:** none. **Task level:** hardest (waits and lifetime). **Expected review rounds:** 3. **Requirements:** R5
**Scope:** choose the best token per row on the card when nothing asks for the full logits; submit the feature pass and the draft without waits in
between, with events and retained handles. Check upstream pull request 33586 and our backend sampling code before writing anything new.
**Acceptance Criteria:**
- [ ] A server test in `tools/server/tests/unit/test_speculative.py` gives the same greedy tokens with and without verification on the card, and the full copy for grammar, bias and token probabilities.
- [ ] `GGML_SYCL_PHASE_TIMING=1` shows waits only for the two results a round reads (the target's tokens and the drafter's lattice). Amended 2026-12-26: one wait is
  impossible. Token choice on the card is llama.cpp-pd2e; the drains in between are llama.cpp-1eno (4b), which waits for it.
- [ ] A paired A/B with `llama-server` on the B70 shows a shorter round.

### Package 5: The draft call

**Depends on:** 3. **Task level:** bounded. **Requirements:** R6
**First step:** a kernel profile of the 8-row draft call. Candidates, in the order the reading suggests: the Q4_0 products and the target's
output head at 8 rows, `top_k` (about 1 ms), the convolution that expands into about 240 launches (llama.cpp-c0a4).
**Acceptance Criteria:**
- [ ] The lattice of `test-server-draft-tree` keeps its values, or the change is shown to be rounding only.
- [ ] The server's draft time per call is at most 6 ms in `llama-server -lv 4`, or the profile shows what holds it above.
**Stop rule:** two attempts on one item without a gain, then the next item.

### Package 6: The draft length follows the measured times

**Depends on:** 4, and the Qwen session's package 8 landing. **Task level:** bounded. **Expected review rounds:** 2.
**Requirements:** R7
**Acceptance Criteria:**
- [ ] A host test, `test-spec-length`, feeds time tables and acceptance histories and checks k, including k = 0, the retry after 32, 64 and 128 tokens, and several slots.
- [ ] The same prompt with the same stored table gives the same tokens twice in `test_speculative.py`.
- [ ] A second start reads the table: `grep 'pass times' <log>` names the cache file. Another build or driver measures again.
- [ ] On the B70, over the eight prompts of `cmp.py`, the automatic length is within 3 % of the best fixed length for Q4_K and for Q8_0, and never below no draft.
**Risk:** a table measured beside a running build. Each entry is the smallest of several passes, and the log prints the table.
**From the Qwen session (2026-12-26):** llama.cpp-lre8 is meant to lower the cost of a new row count. Do not fix the set of row counts before it is measured.

### Package 7: The drafter without a flag

**Depends on:** 3, 6. **Task level:** bounded. **Requirements:** R8
**First step:** list the metadata of the drafter files we have, and settle which fields prove the match.
**Acceptance Criteria:**
- [ ] A host test, `test-spec-default`, covers no file, one match, a drafter for another model, two matches, an explicit `-md` and `--spec-type none`.
- [ ] On the B70, `llama-server -m <Q8_0 file>` drafts at `-c 4096`, and at a context where the drafter has no room it runs without one, names the reason, and keeps the whole context.
- [ ] Plan and room figures for the drafter agree with what it takes: `test-sycl-draft-room-source.py` and the load log.
**From the Qwen session (2026-12-26):** extend its `tests/test-spec-default.cpp` (branch q4i-17ri), do not add a second file of that name. Size the drafter's KV
through the shared sizing function (branch q4i-o6kh), never assume F16.

### Package 8: The prompt

**Depends on:** 2, 3. **Task:** a new one for Q4_K. Q8_0: llama.cpp-zaig, closed without a gain. **Task level:** hardest (kernels).
**Requirements:** R9
**Scope:** Q4_K: the one-scale form for 64 to 512 rows. It is exact in the weights, where today's int8 path re-rounds them, and it adds the attention
products. Q8_0: no int8 FFN product. Amended 2026-12-26 after the probe on the B70: with one scale per 32 columns, 512 rows of gate or up take 1.36 to
1.81 ms, against 1.12 ms today and a bar of 0.80 ms; the conversion from int32 to float takes up to half of it. Both: the 4-row tail that the server
splits off for its checkpoint, and the 100 ms the first request pays.
**Acceptance Criteria:**
- [ ] Kernel tests match their reference bit for bit: `ctest --test-dir build -R 'q4-int4' --output-on-failure`.
- [ ] `llama-perplexity` passes the bar of package 2 for each arm.
- [ ] `llama-bench -p 512` and a 3414-token request improve in a paired A/B, and the first request is within 10 % of the second.
**Estimate:** Q4_K about 12 ms of 213 per 512 rows. Q8_0: nothing from the FFN products (was 60 ms of 277).

### Package 9: Submitting a pass costs less

**Depends on:** 3. **Task level:** hardest (lifetime of handles and of what is kept). **Expected review rounds:** 3.
**Requirements:** R13
**First step:** thread samples with call chains of drafted Q4_K and Q8_0 runs on the same host load, so that each cost has a caller. Then the
largest caller first. If the thread waits for the card most of the time in both, this package closes with the figures. Reading and the sample suggest: weight lookups by name, variables read inside a pass, handles taken and dropped per node,
temporary objects per launch.
**Acceptance Criteria:**
- [ ] The processor time of a round outside waits, from `perf record` as in `perfrun4.sh`, falls by at least half on Q8_0.
- [ ] `test-sycl-graph-retention-scope` and the handle eviction gates pass, and a test shows that a new plan, a freed handle and a changed graph each drop what was kept.
- [ ] Mistral, GPT-OSS and the Qwen acceptance script give the same tokens as before: `scripts/sycl-canonical-gates.sh`.
- [ ] A paired A/B with `llama-server` on the B70 for Q4_K and Q8_0.
**Risk:** anything kept past the life of its handle is a use after free. What is kept holds the handles, never bare pointers.
**From the Qwen session (2026-12-26):** branch q4i-lre8 (290ceda873) reuses compute extras and edits the same handles. Start from a master that has it, or read it first.

### Package 12: Recorded passes for a few fixed row counts

**Depends on:** 4, 9. **Task level:** hardest (lifetime of recorded graphs). **Expected review rounds:** 3.
**Requirements:** none of its own. It is the second step toward the goal of package 9.
**Go if** after package 9 the card still idles between launches for more than 1 ms a pass, the budget of R14. Otherwise it closes with the figures. It
serves only passes whose routes can all be recorded; the Q8_0 pass uses oneDNN and would first need its own kernel (llama.cpp-r0gq).
**Acceptance Criteria:**
- [ ] `test-sycl-graph-retention-scope` passes with one graph per row count, and a new plan drops them.
- [ ] Tokens equal those with `GGML_SYCL_DISABLE_GRAPH=1` over a run that changes row counts.
- [ ] A paired A/B with `llama-server` shows a shorter pass. If it does not, the code does not land.

### Package 10: Fewer variables, true documentation

**Depends on:** 3. **Task level:** mechanical. **Requirements:** R10
**Acceptance Criteria:**
- [ ] A gate, `test-sycl-env-census.py`, holds the number of names and fails when it rises.
- [ ] The two dead names are gone, and so are the switches of the routes in the record: `grep -c` in the census.
- [ ] `docs/backend/sycl-env-vars.md` lists every name left, by class. Each remaining opt-in names the gate that would make it a default, or has a task to delete it.

### Package 11: Everything on, plain command

**Depends on:** all. Lead only. **Task level:** bounded. **Requirements:** R11, R12, R14
**Acceptance Criteria:**
- [ ] Q4_K with its drafter reaches at least 105 t/s, or the reference's figure of the same session, over the eight prompts of `cmp.py`.
- [ ] `env -u` of every `GGML_SYCL_*` name, then `llama-server -m <file>` for Q4_K and Q8_0: `cmp.py` against the reference server, two runs each in mirrored order.
- [ ] A prompt of real text above 8000 tokens on both files, answers read by the lead: `cmp.py`.
- [ ] `scripts/sycl-canonical-gates.sh` on both cards, the Gemma 4 gate, and the Qwen session's own acceptance script.
- [ ] No kernel fault: `journalctl -k`.

## Early End-to-End Slice

Package 1 with its switch on: Q4_K with the drafter and tree 15 on the B70, over the eight prompts of `cmp.py`. Expected: 47 to 56 t/s, from 21.
Below 40 t/s, stop: the estimate of what surrounds the kernel is wrong, and packages 9 and 4 come before all others.

## Not in this plan

- 4-bit KV. The reference server uses it, but it rounds stored values and our KV fits at the contexts in use.
- The other opt-ins (about 140). Package 10 lists them and files tasks. Turning each on needs its own gate on its own models.
- Two cards for one Glimmer. No direct path exists between them.
- MoE routes. The record is made so that they can move in later.

## Final Validation

**Environment:** this host, B70 and B50, driver read at the time of the run. **Agent-run steps:** package 11.
**User-run steps:** the two quality decisions (packages 2 and 8). **Release parent:** llama.cpp-bskz, which every task of this plan blocks.
**Discovered-work budget:** about 0.6 of a lane per planned lane.
