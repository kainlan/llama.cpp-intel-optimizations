# Qwen4 on the B70: 100+ t/s decode and a 10,000 t/s prompt

> **For Pi:** Use the installed `team-driven-development` skill with native `subagent` calls. Execution is paused until the user resumes it. See the Pi dispatch rules below before claiming work.

**Outcome:** Qwen4-35B-A3B Q8_0 on one Arc Pro B70, at the default context and with no flags, writes 100 or more tokens a
second and reads a prompt at 10,000 tokens a second, with no measured loss of quality.

**Proven baseline** (`ee7560b748`, 2026-12-27, driver 26.44, 4,435-token text): decode 23.1 to 23.7 ms a token (about 43 t/s),
prompt 2.36 to 2.46 ms a token (about 415 t/s). Drafting is opt-in: 1.08x on code, slower on chat and on a long prompt.
Mistral 7B and GPT-OSS 20B keep their figures in [sycl-perf-baselines.md](../backend/sycl-perf-baselines.md).

**Hard requirements:**
R1. Decode reaches 100 t/s or more on the B70 at the default context. Drafting counts. Plain decode is reported beside it.
R2. The prompt reaches 10,000 t/s on the 4,435-token text, first request included.
R3. Placement by use is proven across texts, before a planner change is written.
R4. A decode step and a prompt batch are each split into named parts that add up to at least 90% of the wall time.
R5. A micro-batch above 512 rows does not fault the card.
R6. The planner puts the most-used experts on the card, from a stored profile, and the same profile gives the same placement.
R7. A decode layer with a few host experts keeps the fused path for the experts on the card.
R8. A prompt layer with a few host experts costs at most 15% more than a fully resident one.
R9. When host memory allows, engram rows come from RAM, filled from the SSD in the background.
R10. A replayed decode step runs the MoE block and the attention from recorded graphs.
R11. The small operations of a decode step take at most 2.5 ms of device time.
R12. Drafting is on by default only when it is not slower than plain decode on any of the four test prompts.
R13. The prompt's experts are multiplied on the INT8 units without expanding the weights to F16.
R14. Micro-batches of 1,024 to 4,096 rows are planned, admitted and chosen automatically for this model.
R15. Prompt attention runs on the card while the prompt fits the KV room.
R16. The prompt graph waits for the host at most once a micro-batch, and its small operations are fused.
R17. No loss of quality, by the bars below, for the combination that ships.
R18. Other models keep their correctness gates and their baselines on both cards.

**Quality bars** (as in the 2026-12-24 plan): the upper 95% bound of the paired increase in loss is at most 0.01 nats a token
over at least 20,000 tokens, and 0.005 for drafted text. The recall set scores no lower than today (533 of 534).

**Fact ledger:**

- Documented guarantee: the B70 has 608 GB/s of memory bandwidth and 367 INT8 TOPS
  ([datasheet](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2026-03/datasheet-b70-gpu.pdf)).
- Observed, decode: the weight kernels already read at 414 to 455 GB/s (68 to 75%), as Mistral does. In the ledger run
  (`e67205b602`, graph replay off) they took about 7.7 of 13.4 ms of device time; small operations took the other 5.7. CPU
  expert compute was 5.0 ms a step. With the KV room on there is one scheduler split and about 51 recorded graphs, 65 to 75
  direct boundaries and 28 direct segments a step.
- Observed, drafting (`fae10baf3e`): check batches of 2, 3 and 4 tokens took 46, 57 and 66 ms against 22.8 for one token;
  later, 4 rows cost about 3.1 steps. Accepted by position at length 3: code 0.93, 0.85, 0.78; chat 0.63, 0.36, 0.22.
- Observed, prompt: Glimmer 30B Q4_K reaches 2,401 t/s, about 119 TOPS, with INT8 activations. Mistral 7B Q8_0 reaches 6,140
  t/s, about 87 TOPS. This prompt at 10,000 t/s needs 55. Today it does 2.3.
- Observed, prompt route: expert weights are expanded to F16, then multiplied F16 by F16. Route ids are read back every layer.
  Attention of the ten sparse layers runs on the CPU. The one mixed layer cost 74 ms a batch against 19 for a resident one
  (`llama.cpp-zdj5`).
- Observed, engrams: 70% of the lookups of one run missed the 2 GiB row cache. The file is on a USB SSD that gives 52,500
  random 4 KiB reads a second. The host has 246 GiB of RAM; 198 were available.
- Inferred, placement: 7,510 of 10,240 expert triplets are on the card, whole layers first, so about 27% of a token's experts
  run on the CPU. Chosen by use on the first half of one code prompt, the same count leaves 2.1% on the second half.
- Inferred, prompt limits at 10,000 t/s: re-reading the experts for each 512-row batch caps the speed at about 10,800 t/s at
  full bandwidth and 8,000 at 450 GB/s. The USB SSD caps it near 4,300 t/s. Staging today's host experts over PCIe caps it
  near 2,500 t/s.
- Inferred, check batches: 1, 2, 3 and 4 rows touch 320, 505, 674 and 810 triplets, so their weights need 7.9, 9.3, 10.5 and
  11.5 ms at 455 GB/s. Everything above that in the measured 46 to 66 ms can in principle go.
- Untested: use-ranked placement on another text than it was learned from; the activation traffic of the prompt's small
  operations, which may itself be a wall at 10,000 t/s; whether oneDNN takes a scale per expert for s8 weights in one batch.

**Critical sources:** our own kernels are the primary evidence: `woq_gemm_q8_0` and `woq_gemm_batch_mxfp4` in
`ggml/src/ggml-sycl/gemm.hpp`, and the INT8 kernel in `q4-int8-prompt.cpp`. The
[oneDNN matmul guide](https://uxlfoundation.github.io/oneDNN/dev_guide_matmul.html) does not settle per-batch scales for s8
weights, and the [XMX guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/current/programming-intel-xmx-using-sycl-joint-matrix.html)
leaves the Xe2 tile shapes to a device query. Package 11 answers both on the card.

**What this should give** (estimates, not promises; each checkpoint replaces its row with a measurement):

| Decode, ms a token | weights | small operations | CPU experts | launches, waits, rest | total | t/s |
|---|---:|---:|---:|---:|---:|---:|
| today (parts estimated, total measured) | 7.3 | 4.9 | 5.0 | 6.0 | 23.2 | 43 |
| after 4, 5, 6: experts by use | 7.9 | 4.9 | 1.0 | 5.0 | 18.8 | 53 |
| after 8, 9: fewer launches | 7.9 | 2.5 | 1.0 | 2.0 | 13.4 | 75 |
| after 10, three drafts, code | 11.5 | 4.0 | 2.0 | 2.0, drafts 6.0 | 25.5 for 3.56 tokens | 140 |
| after 10, one draft, chat | 9.3 | 3.0 | 1.3 | 2.0, draft 2.0 | 17.6 for 1.67 tokens | 95 |

So plain decode alone is not expected to reach 100 t/s. Drafting has to, and chat is the hard case.

| Prompt checkpoint | t/s to pass | What has to be true |
|---|---:|---|
| P-A, after 6 and 7 | 800 | host experts and engrams no longer hold the prompt |
| P-B, after 11 | 2,000 | no F16 expansion of the experts |
| P-C, after 12 and 13 | 5,000 | wide batches, attention on the card |
| P-D, after 14 | 10,000 | one host wait a batch, small operations fused |

A missed checkpoint stops the packages after it until the ledger of package 2 is taken again and the user has the figures.

**Implementation choices:**

- **Drafting carries decode past 100 t/s.** Plain decode needs 3.6 GB a token, which is 7.9 ms at the bandwidth our best
  kernels reach. That leaves 2 ms for everything else.
- **Rank experts at load, do not swap them while running.** The planner already takes ranks; only a source is missing. Swapping
  (`GGML_SYCL_MOE_SWAP`, `llama.cpp-3kp7`) stays opt-in and is the fallback if package 1 shows that texts differ too much.
- **Reuse before writing.** Package 11 first tries the batched weight-only GEMM that MXFP4 has, then the INT8 kernel of Glimmer.
- **Existing tasks are used where they exist:** `llama.cpp-5ufa`, `ve38`, `zdj5`, `cjlv`, `ohkx`, `5wyh`.

**Dashboard review:** not required. Execution QA is required as described below.

**Rulings:**

1. [2026-12-27] Goal: "fully plan out the 100+ tps target", then "And our 10000 pp speed".
2. [2026-12-27] Memory use: "putting as much as we can in vram, system ram and reading engrams off the ssds".
3. Standing: placement decides the executor; no GPU reads of host memory; no weight streaming in decode; full host reservation of
   the KV; never shrink the context; Q8 must not lose quality (2026-12-23); prompt kernels may round activations to 8 bits where
   the CPU backend does (2026-12-23).
4. Standing, 2026-12-24 plan: drafting is opt-in for Qwen4 (its ruling 7); prompt attention stays on the CPU (its ruling 2).
5. [2026-12-27] May the engram table use up to 20 GB of RAM when that much is free, with the SSD as source and fallback? Yes.
   This narrows ruling 2. Package 7.
6. [2026-12-27] May prompt attention run on the card while the prompt fits the KV room? Yes. This replaces "prompt attention
   stays on the CPU" in ruling 4 for those prompts. Package 13.
7. [2026-12-27] May drafting become the default for Qwen4 once it is no slower on any test prompt (R12)? Yes. This replaces
   "opt-in" in ruling 4 when R12 is met. Package 10.
8. [2026-12-27] Approved first wave: 1, 2, 3 and 7. The later pause for the model switch takes precedence over starting it.

---

## Workpackages and Team Topology

**Branch:** `q4s-speed`, from master after `llama.cpp-8vq2` lands.
**First wave:** 1, 2, 3 and 7 are workstreams, not four simultaneous writes. Apply the integration slice below.
**Build mode:** batch. The lead owns integration, locks, every GPU or model run and every CTest sweep. One run at a time,
preflight first, one load per arm. Agree timed runs with Glimmer; no build or indexer may run alongside them.
Workers may build and run focused host-only tests; hand device checks to the lead, including during QA.

### Pi dispatch rules

Checked against Pi 1.12.0 and CodeScout Toolkit 2.15.2 (`team-planning`, `team-driven-development`, built-in roles).
The lead is **Astra** (`openai-codex/gpt-6.3-astra`). The lead's model does not select child models. At handoff all three
tiers were unresolved. Use four **plan-local** model pins across Pi's three tiers. For mechanical work choose by role:
Luna for exploration, bookkeeping and simple test runs; Terra for routine implementation and standard QA.

| Tier | Explicit `model` | Default roles and thinking |
|---|---|---|
| mechanical | `openai-codex/gpt-6-luna` | `explorer`, `worker-mechanical` (low) |
| mechanical | `openai-codex/gpt-6.1-terra` | `implementer`, `tester` (high) |
| bounded | `openai-codex/gpt-6.2-sol` | `implementer-deep`, `tester-deep`, `reviewer`, `worker-bounded` (high) |
| hardest | `openai-codex/gpt-6.3-astra` | `reviewer-deep` (high); `implementer-max`, `tester-max`, `reviewer-max`, `worker-hardest` (xhigh) |

Check `pi --list-models openai-codex`, `agent_define` (list) and `/codescout-setup --show` at resume. Pass the role,
effective tier and full model ID on **each** launch. A named risk override takes precedence over the role default.
For example, standard QA uses `role: tester`, `tier: mechanical`, `model: openai-codex/gpt-6.1-terra`.
Verify the returned model, tier and
`modelSource: explicit`; stop a mismatched launch. No silent fallback. Use named background agents directly, not via
codemode. Use a script instead of an agent when it settles the question. Generic workers are only for jobs with no
matching role; use `worker-mechanical` for delegated bookkeeping, never `worker-hardest`.

| Package or slice | Implementation route |
|---|---|
| 1, 15 | Terra `implementer` for fixed scripts or reporting only. The lead runs qualification and decides pass/fail. |
| 2, 7, 10 | Sol `implementer-deep` for measurement design, host-tier policy or drafting cost. |
| 3, 4, 5, 6, 8, 9, 11, 12, 13, 14; 7 fill/unload | Astra `implementer-deep` with explicit `tier: hardest` (high) for the named risk only. |

A package tier applies to its risk-bearing work, not every edit. Separate fixed fixtures, wiring and reports for Terra
where independently testable; aim for 70% mechanical leaves without downgrading risks. For 3, start with a read-only
mapping/lease investigation on Astra (`explorer`, override tier to `hardest` and thinking to `high`); no repair until
the site and reproducer are pinned. This is a tier override, **not** permission to use `-max`.

**Dispatch gate:** Recheck the Glimmer landing, disk space, baseline and user scope. Use `/Apps/llama.cpp` as tracker
root. Freeze the approved request separately from the plan. Before dispatch, follow `team-planning`'s serial checkpoints:
map requirements to owned tests; split by lifecycle and authority, at most four files and ten minutes per focused check
(including tests). Measure unknowns in a bounded spike. Give each independent leaf a tracker ID; keep each package as
its join. At minimum split 4, 7, 9 and 11. For 7 separate admission/fallback, fill/cancellation and gather/publication;
check the byte budget before allocating. Serialize shared writes with tracker edges in the hot-file order, including 3
if needed. Validate actual edges (including closed tasks), external blockers and each slice with `check-leaves.mjs` in
managed scratch. Record the pass, IDs and base SHA on the join; stale or missing proof blocks dispatch.

**Handoff and QA:** Follow `team-driven-development`'s plan-run and handoff references. Start a whole-plan run only on whole-plan authorization. Only the execution owner claims.
Freeze scope, base, attempt, acceptance IDs, gates, ownership, tier reason and model source. Verify the returned revision,
receipts and `check-handoff.mjs` before QA. Record timings and retries under the same ID. Review the green integrated
feature with one fresh `tester` on a frozen SHA. A simple Luna check does not replace this QA round. Also isolate the high-risk checks for 4, 5, 12 and 13. No separate
review round for text/test-only changes. Use a read-only `reviewer` only on request or for a named question a run
cannot answer. Only a reproduced HIGH starts a fresh `implementer-deep` fix and `tester-deep` re-test (plus
`reviewer-deep` if previously used). Keep named risk tiers on fixes and QA (e.g. `tester-deep` with `tier: hardest` for lease safety). Follow `references/feature-review.md`
for stop rules (three rounds at most) and before any `-max`: at most one per feature round, with specific evidence
that deep is insufficient and an explicit stop point.

### Parallel Tracks

| Track | Workpackages | Description | Shared resource constraints |
|-------|--------------|-------------|-----------------------------|
| A | 1, 4, 5, 6 | Experts by use | B70 through the lead; planner; `ggml-sycl.cpp` |
| B | 2, 8, 9, 10 | Decode launches and drafting | B70 through the lead; `ggml-sycl.cpp` |
| C | 3, 11, 12, 13, 14 | Prompt | B70 through the lead; `ggml-sycl.cpp` |
| D | 7 | Engrams in RAM | host memory |
| - | 15 | Everything on, qualified | both cards |

### Dependency Graph

```dot
digraph dependencies {
    rankdir=LR;
    1 -> 4;
    1 -> 5;
    4 -> 6;
    5 -> 6;
    2 -> 8;
    5 -> 8;
    8 -> 9;
    9 -> 10;
    2 -> 11;
    6 -> 12;
    3 -> 12;
    11 -> 12;
    12 -> 13;
    11 -> 14;
    13 -> 14;
    7 -> 15;
    10 -> 15;
    14 -> 15;
    t17wy -> 11;
    lvqj -> 10;
}
```

`t17wy` and `lvqj` are tasks of the Glimmer plan: 11 starts after `llama.cpp-17wy` (dense routes) lands, and 10 takes the
draft length from `llama.cpp-lvqj`.
8 and `llama.cpp-w2tj` change the same code; the Glimmer session is asked before 8 starts.

### File Ownership Map

`S/` is `ggml/src/ggml-sycl/`.

| File/Directory | Owner package | Conflict/Risk |
|----------------|---------------|---------------|
| `scripts/qwen4-expert-use.py`, `docs/backend/data/qwen4-expert-use.md` | 1 | None |
| `scripts/qwen4-decode-ledger.py`, `scripts/qwen4-prompt-ledger.py`, `docs/backend/data/qwen4-prompt-ledger.md` | 2 | None |
| `S/moe-use-profile.hpp`, `S/moe-use-profile.cpp`, `S/moe-route-counts.hpp`, `S/expert-prefetch.cpp` | 4 | None |
| `S/qwen4-decode-moe.hpp`, `S/qwen4-decode-moe.cpp` | 5, then 8 | 8 adds the recorded form |
| `S/moe-stream-plan.hpp`, `S/moe-stream-plan.cpp` | 6, then 12 | 512-row limits of the hybrid path |
| `src/llama-lazy-storage.cpp`, `src/llama-model.cpp`, `S/lazy-table.cpp`, `S/lazy-gather.cpp` | 7 | serialize fill, cancellation and reads |
| `S/qwen4-decode-gdn.hpp`, `S/qwen4-decode-gdn.cpp`, `S/qwen4-decode-qsa.hpp`, `S/qwen4-decode-qsa.cpp` | 9 | the last two are new |
| `common/speculative.cpp`, `src/llama-check-batch.h` | 10 | shared with `llama.cpp-lvqj` |
| `S/moe-pp-int8.hpp`, `S/moe-pp-int8.cpp`, `S/gemm.hpp` | 11 | first two are new |
| `S/moe-control-plan.hpp`, `src/llama-auto-ubatch.h` | 12 | read by every MoE model |
| `src/llama-memory-hybrid-idx.cpp`, `src/llama-kv-cache.cpp`, `S/fattn-qsa-rows.cpp` | 13 | data loss if wrong |

### Hot Files, Merge Order and Build Batches

| Hot file | Owner (or serial order) | Why it is hot | How it merges |
|----------|-------------------------|---------------|---------------|
| `S/ggml-sycl.cpp` | 3 if needed, then 5, then 6, then 8, then 11, then 9, then 12, then 13, then 14 | dispatch of every path; Glimmer edits it too | serial edits; code lives in its own files |
| `S/unified-cache.cpp` | 7, then 4, then 12 | planner and claims | serial edits |
| `S/CMakeLists.txt`, `tests/CMakeLists.txt` | lead | every package adds a test | lead applies the handed-over text |
| `docs/backend/sycl-env-vars.md`, `docs/backend/sycl-perf-baselines.md` | lead | rows and figures | lead applies the handed-over text |

| Hot contract | Owner | Consumers | What it is |
|--------------|-------|-----------|------------|
| Expert rank input of the planner | 4 | 6, 12 | global rank of (layer, expert), before the pack |
| Mixed-layer admission: which experts run fused, which on the CPU | 5 | 6, 8, 10 | replaces "all 256 on the card" |
| INT8 expert GEMM call | 11 | 12, 14 | group shapes, weight and scale planes, scratch per row |
| Micro-batch ceiling and scratch per row | 12 | 13, 14 | replaces the constant 512 |
| Room admission for prompt batches | 13 | 14 | which prompt steps may use the KV room |

**Merge order:** 1 → 2 → 3 → 7 → 4 → 5 → 6 → 8 → 11 → 9 → 12 → 10 → 13 → 14 → 15

| Wave | Packages | Lands after | Batch gates |
|------|----------|-------------|-------------|
| 1 | 1, 2, 3, 7 | start condition | build, host and source tests |
| 2 | 4, 5 | wave 1 | same, then the lead's device tests |
| 3 | 6, 8, 11 | wave 2 | same; checkpoints P-A and P-B |
| 4 | 9, 12 | wave 3 | same |
| 5 | 10, 13 | wave 4 | same; checkpoint P-C |
| 6 | 14 | wave 5 | same; checkpoint P-D |
| 7 | 15 | wave 6 | full qualification |

---

## Packages

Common to every package: tests first; no new wait on the submitting thread; allocations only through the unified cache; every raw
pointer covered by a `mem_handle` until its last reader is done; each new path has an off switch. Test names that do not
exist yet are the failing check. Use `codescout scratch new` for isolated per-task worktrees and build directories;
the lead removes them when the task closes.

### Package 1: Do different texts use the same experts?

**Track:** A
**Depends on:** None
**Inputs:** `test-fixed-prefix`, which already captures the routes of a prompt
**Output:** a use table for (layer, expert), and the go or no-go for 4, 5 and 6
**Tier:** mechanical — counts over captured ids; the decision rule is fixed below
**File scope:** create `scripts/qwen4-expert-use.py`, `tests/test-qwen4-expert-use.py`, `docs/backend/data/qwen4-expert-use.md`
**Hot files / contracts / merge position:** none; 1st
**Build wave:** 1

**Requirements:** R3
**Requirement provenance:** implementation choice that guards 4, 5 and 6
**Description:** Capture routes of at least eight texts of 2,000 or more tokens: code in two languages, chat, reasoning, prose, a
manual, a non-English text, mathematics. A route depends on the text, not on the phase, so prompt captures stand for decode. Learn
the ranking on seven texts, score the eighth, and repeat for each. Report the host share a token, the layers that touch a host
expert, and the same for the layer-first order.
**Decision rule, fixed now:** mean held-out host share at most 10%: build 4, 5, 6 as written. Between 10 and 20%: build them, and
move `llama.cpp-3kp7` into the plan. Above 20%: stop track A and bring the figures to the user.
**Acceptance Criteria:**

- [ ] `python3 tests/test-qwen4-expert-use.py` passes: planted routes, ties, and the cropped last layer
- [ ] MANUAL lead: one capture a text on the B70, kernel log clean, table committed

**Failing check:** `python3 tests/test-qwen4-expert-use.py`
**Gate:** `python3 tests/test-qwen4-expert-use.py`
**Risks / gotchas:** layer 39 is cropped in a prompt; ask for the logits of every row or treat the layer apart.

### Package 2: Where the time goes, in a replayed step and in a prompt batch

**Track:** B
**Depends on:** None
**Inputs:** the decode ledger script; host-side traces at levels 1 to 3
**Output:** two tables that name at least 90% of the wall time, ranked; the prompt table also at `-ub 1024` once package 3 allows it
**Tier:** bounded — no instrument times kernels inside a replayed graph today, so the method is open
**File scope:** create `scripts/qwen4-prompt-ledger.py`, `tests/test-qwen4-prompt-ledger.py`, `docs/backend/data/qwen4-prompt-ledger.md`; extend `scripts/qwen4-decode-ledger.py`
**Hot files / contracts / merge position:** none; 2nd
**Build wave:** 1

**Requirements:** R4
**Requirement provenance:** implementation choice that orders 8, 9, 11 and 14
**Description:** For decode, time each recorded graph as one unit by its own event and take the gaps between units on the device
clock. For the prompt, split a batch into expert GEMM, F16 expansion, dense products, attention, small operations, staging, CPU
experts, host waits and engram rows, and count the bytes that the small operations move.
**Experiment stop rule:** two methods for the replayed step. If neither names 90%, report the best with its unknown share, and 8 and
9 are judged by paired runs alone.
**Acceptance Criteria:**

- [ ] `python3 tests/test-qwen4-prompt-ledger.py` and `python3 tests/test-qwen4-decode-ledger.py` pass: overlaps counted once, unknown time reported
- [ ] MANUAL lead: one plain and one traced load for each phase; the traced step is within 5% of the plain one, or the table says by how much it is not

**Failing check:** `python3 tests/test-qwen4-prompt-ledger.py`
**Gate:** `python3 tests/test-qwen4-prompt-ledger.py`
**Risks / gotchas:** event profiling costs a timestamp a command; an instrumented build must not become a default.

### Package 3: The page fault above 512 rows

**Track:** C
**Depends on:** None
**Inputs:** `llama.cpp-ve38`: the kernel log of the fault, and the finding that the page is host memory
**Output:** the site named and fixed, or the evidence that it is gone
**Tier:** hardest — lifetime of a host mapping that the card still reads
**File scope:** the site is unknown; the package claims its files in the task before it edits them
**Hot files / contracts / merge position:** may need `S/ggml-sycl.cpp`, before 5; 3rd
**Build wave:** 1

**Requirements:** R5
**Requirement provenance:** hard requirement for R2: at 512 rows the memory bandwidth alone caps the prompt below the goal
**Description:** The fault was seen in 1 of 4 runs, at a host-range address that belonged to a separate mapping. List every host
pointer that a prompt batch hands to the card, and make each prove its lease in a debug check that aborts before submission.
**Experiment stop rule:** two diagnosis attempts without a named site: bring the options to the user, and package 12 stays opt-in.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^test-sycl-host-pointer-lease$' --output-on-failure` passes; with the planted expired lease it fails
- [ ] MANUAL lead: Qwen4 on real text at `-ub 1024` and at `-ub 2048`, one run each, kernel log clean

**Failing check:** `ctest --test-dir build -R '^test-sycl-host-pointer-lease$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-host-pointer-lease$' --output-on-failure`
**Risks / gotchas:** a fault resets the card and closes it for an hour; run last in a session. One clean run does not close a 1-in-4 fault: the lease check is the proof.

### Package 4: The planner places experts by use

**Track:** A
**Depends on:** 1
**Inputs:** the use table and the go of 1
**Output:** the rank input of the planner; opt-in until 6 switches it on
**Tier:** hardest — profile parser must reject truncated or mismatched rank data before placement
**File scope:** create `S/moe-use-profile.hpp`, `S/moe-use-profile.cpp`, `tests/test-sycl-moe-use-profile.cpp`; modify `S/unified-cache.cpp:36019-36092`, `S/moe-route-counts.hpp`, `S/expert-prefetch.cpp:1290`
**Hot files / contracts / merge position:** second owner of `S/unified-cache.cpp`; owns the rank contract; 5th
**Build wave:** 2

**Requirements:** R6
**Requirement provenance:** hard requirement (user goal); the profile file is an implementation choice
**Description:** A profile holds counts by (layer, expert), keyed by a hash of the model's tensors. It is read before the pack and
gives one global rank. With no profile the order stays layer first. The backend counts routes on every path, the fused one included,
and writes a profile at the end of a run only when it would lower the predicted host share by two points or more, so two runs with
the same file place the same experts. One log line names the profile and the predicted share.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^test-sycl-moe-use-profile$' --output-on-failure` passes: ranks, ties, a wrong hash, a cut-off file, a second model
- [ ] `ctest --test-dir build -R '^sycl-layout-choice$' --output-on-failure` passes, with the layer-first cases kept for a load without a profile
- [ ] `python3 tests/test-sycl-moe-spread-placement-source.py && python3 tests/test-sycl-moe-legacy-ranking-removed-source.py` pass, with the new writer named in them
- [ ] MANUAL lead: with today's order forced, the load log and the first 128 rows of logits equal the base

**Failing check:** `ctest --test-dir build -R '^test-sycl-moe-use-profile$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-moe-use-profile$' --output-on-failure`
**Risks / gotchas:** bulk staging needs all experts of a tensor on the card, so loading gets slower; measure it. A profile learned from one user's text can be wrong for the next.

### Package 5: Fused decode for a layer with a few host experts

**Track:** A
**Depends on:** 1
**Inputs:** the three-launch block of `S/qwen4-decode-moe.cpp`; the CPU expert pool
**Output:** the mixed-layer admission contract
**Tier:** hardest — a CPU result joins a running device block; leases and ordering
**File scope:** modify `S/qwen4-decode-moe.hpp:175`, `S/qwen4-decode-moe.cpp:160-310`, the decode dispatch in `S/ggml-sycl.cpp`; create `tests/test-sycl-qwen4-decode-moe-mixed.cpp`
**Hot files / contracts / merge position:** first owner of `S/ggml-sycl.cpp`; owns mixed admission; 6th
**Build wave:** 2

**Requirements:** R7
**Requirement provenance:** follows from R6: placed by use, most layers are mixed
**Description:** The kernels skip pairs whose expert is on the host. The router's ids, the input and the weights go to the host once
a layer, with no wait on the submitting thread. The CPU does gate, up, SiLU and down for its pairs as one job, and the card adds
the weighted result behind the job's event. A layer without a host expert in this token sends nothing back.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^test-sycl-qwen4-decode-moe-plan$' --output-on-failure` passes with rows for 0, 1, 7 and 8 host experts and 1 to 4 tokens
- [ ] MANUAL lead: `test-sycl-qwen4-decode-moe-mixed` on both cards: output within the spread of today's hybrid path; a planted missing join fails it
- [ ] MANUAL lead: one paired decode run on the B70 with the same placement in both arms

**Failing check:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-moe-plan$'` with the new rows
**Gate:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-moe-plan$' --output-on-failure`
**Risks / gotchas:** the id copy back is a round trip a layer. If it costs more than about 30 us a layer, run the CPU part from the previous layer's prefetch.

### Package 6: Prompt layers with a few host experts, and placement by use switched on

**Track:** A
**Depends on:** 4, 5
**Inputs:** the rank input of 4, the mixed admission of 5
**Output:** placement by use as the default for Qwen4; checkpoint P-A
**Tier:** hardest — host and device experts share a window ring; a slot must not be reused before both finish
**File scope:** modify `S/moe-stream-plan.hpp:514-525`, `S/moe-stream-plan.hpp:785-1042`, `S/moe-stream-plan.cpp:575`, the prompt dispatch in `S/ggml-sycl.cpp`
**Hot files / contracts / merge position:** second owner of `S/ggml-sycl.cpp`; 7th
**Build wave:** 3

**Requirements:** R8
**Requirement provenance:** follows from R6; today's one mixed layer costs almost four times a resident one
**Description:** Start with the offline split that `llama.cpp-zdj5` asks for. Then run the host experts beside the resident ones, not
after them, and let the cost model stage an expert with many rows. Compare the placements over a prompt and a decode run.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^sycl-moe-stream-plan$' --output-on-failure` passes with mixed layers at 1, 10 and 50% host rows
- [ ] MANUAL lead: paired run, layer-first against by-use, on the four test prompts; decode and prompt both faster on each
- [ ] MANUAL lead: a mixed layer costs at most 1.15 times a resident one in the ledger of package 2

**Failing check:** `ctest --test-dir build -R '^sycl-moe-stream-plan$'` with the new rows
**Gate:** `ctest --test-dir build -R '^sycl-moe-stream-plan$' --output-on-failure`
**Risks / gotchas:** if the prompt loses and decode wins, the default stays off and the figures go to the user.

### Package 7: Engram rows from RAM

**Track:** D
**Depends on:** None
**Inputs:** the storage tier and its row cache
**Output:** a full-table host tier, filled in the background; the 2 GiB cache stays as the fallback
**Tier:** bounded — admission and fallback policy; hardest for the fill worker's lifetime during concurrent reads and unload
**File scope:** modify `src/llama-lazy-storage.cpp`, `src/llama-model.cpp:1180-1195`, `S/unified-cache.cpp:39750-39795`, `S/lazy-table.cpp`, `S/lazy-gather.cpp`; create `tests/test-sycl-lazy-host-fill.cpp`
**Hot files / contracts / merge position:** first owner of `S/unified-cache.cpp`; 4th
**Build wave:** 1

**Requirements:** R9
**Requirement provenance:** hard requirement for R2 (the SSD caps the prompt near 4,300 t/s); ruling 5
**Description:** First measure the actual host footprint. Admit the whole table only within ruling 5 (20,000,000,000 bytes)
and with at least 64 GiB still free. Otherwise retain the SSD and row cache, and report the full-table goal blocked rather
than treating fallback as a pass. The first request does not wait:
rows not yet filled are read from the SSD as today. Reads in a batch are sorted and made unique before they are sent.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^test-sycl-lazy-host-fill$' --output-on-failure` passes: a gather during the fill, a read error, too little memory, a model unloaded in the middle
- [ ] `ctest --test-dir build -R '^test-sycl-lazy-plan-interface-[12]dev$' --output-on-failure` passes
- [ ] MANUAL lead: one load on the B70: same text as before, `[LAZY-STORAGE]` shows no miss after the fill

**Failing check:** `ctest --test-dir build -R '^test-sycl-lazy-host-fill$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-lazy-host-fill$' --output-on-failure`
**Risks / gotchas:** The 20.3 GiB estimate exceeds 20 GB. Free RAM is not permission to exceed the cap. Test the exact limit and one byte over it. At USB speed the fill takes about 40 seconds.

### Package 8: The decode blocks run from recorded graphs

**Track:** B
**Depends on:** 2, 5
**Inputs:** the decode table of 2; the mixed admission of 5
**Output:** a step of few, long recorded graphs
**Tier:** hardest — lifetime of what a recorded graph points to
**File scope:** modify `S/qwen4-decode-moe.cpp`, the segment planner in `S/ggml-sycl.cpp:128632-128685` and the replay at `S/ggml-sycl.cpp:129129-129162`
**Hot files / contracts / merge position:** third owner of `S/ggml-sycl.cpp`; 8th
**Build wave:** 3

**Requirements:** R10
**Requirement provenance:** implementation choice (`llama.cpp-cjlv`)
**Description:** Today each fused block cuts the recording on both sides, and so does attention. Record both. Expert tables are read
through a stable address whose content changes with the plan, and a plan change drops the recording.
**Acceptance Criteria:**

- [ ] `python3 tests/test-sycl-qwen4-decode-recorded-source.py` passes: no recorded node keeps a raw expert pointer
- [ ] MANUAL lead: `test-sycl-qwen4-decode-moe` on both cards, recorded form included, before and after a plan change
- [ ] MANUAL lead: the split log shows at most 20 recorded graphs and direct parts together a step; one paired decode run

**Failing check:** `python3 tests/test-sycl-qwen4-decode-recorded-source.py`
**Gate:** `python3 tests/test-sycl-qwen4-decode-recorded-source.py`
**Risks / gotchas:** an earlier fused form cost 11% because it lost its recorded neighbours; compare the segment count first.

### Package 9: Fewer and larger small operations in decode

**Track:** B
**Depends on:** 8
**Inputs:** the ranking of 2
**Output:** fused ends of the recurrent and the sparse-attention layers, 1 to 4 rows
**Tier:** hardest — recurrent state and KV rows are written in place
**File scope:** modify `S/qwen4-decode-gdn.hpp`, `S/qwen4-decode-gdn.cpp`; create `S/qwen4-decode-qsa.hpp`, `S/qwen4-decode-qsa.cpp`, `tests/test-sycl-qwen4-decode-qsa.cpp`; the dispatch in `S/ggml-sycl.cpp`
**Hot files / contracts / merge position:** fifth owner of `S/ggml-sycl.cpp`, after 11; 10th
**Build wave:** 4

**Requirements:** R11
**Requirement provenance:** hard requirement (user goal); which operations fuse is an implementation choice
**Description:** About 5.7 ms of a step went to more than 2,000 small launches: adds, scales, unary operations, norms, concatenation,
sorting, hyper-connection mixing. Fuse in the order of the table of 2. The earlier recurrent fusion gave 1.3 to 1.9% because replay
already chained its launches, so each fusion must show its device time before the next one starts.
**Experiment stop rule:** two fusions in a row under 0.3 ms a step: stop and report.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^test-sycl-qwen4-decode-qsa-plan$' --output-on-failure` passes; a refused layer declines before anything is submitted
- [ ] MANUAL lead: device tests on both cards: state after 64 mixed steps within the spread of the unfused path; a planted swap of a state write fails
- [ ] MANUAL lead: small operations at most 2.5 ms a step in the ledger; the loss bar over 20,000 tokens

**Failing check:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-qsa-plan$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-qsa-plan$' --output-on-failure`
**Risks / gotchas:** the earlier fused stage missed its quality bar by the width of the interval; score enough tokens the first time.

### Package 10: Drafting that pays on every prompt

**Track:** B
**Depends on:** 9
**Inputs:** 5, 8 and 9 for 1 to 4 rows; the draft length control of `llama.cpp-lvqj`
**Output:** drafting on by default for Qwen4, or the figures that say why not
**Tier:** bounded — the parts exist; the cost of a 2-row pass is the open question
**File scope:** modify `common/speculative.cpp`, `src/llama-check-batch.h`; extend `docs/backend/qwen4exp-mtp-findings.md`
**Hot files / contracts / merge position:** `common/speculative.cpp` after `llama.cpp-lvqj`; 12th
**Build wave:** 5

**Requirements:** R12
**Requirement provenance:** hard requirement (user goal); ruling 7
**Description:** First find why two rows cost twice one row when their weights cost 1.2 times. Then bring the draft call from 4 ms to 2,
keep its buffers small, and choose the length from measured times, zero included.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^test-spec-length$' --output-on-failure` passes with Qwen4's time table (the test comes with `llama.cpp-lvqj`)
- [ ] MANUAL lead: `test-kv-room-check-arms` on the B70: a rejected draft leaves no trace, bit for bit
- [ ] MANUAL lead: paired runs on code, chat, reasoning and the long text: never slower than plain, a 2-row pass at most 1.4 plain steps

**Failing check:** the paired chat run, which drafting loses by 19% today: MANUAL lead
**Gate:** `ctest --test-dir build -R '^test-spec-length$' --output-on-failure`
**Risks / gotchas:** the draft context takes 934 MiB of the card, about 290 expert triplets; charge it in the plan before judging the gain.

### Package 11: Experts on the INT8 units in a prompt

**Track:** C
**Depends on:** 2
**Inputs:** the prompt table of 2; `dense-route.hpp` after `llama.cpp-17wy`
**Output:** the INT8 expert GEMM call; checkpoint P-B
**Tier:** hardest — a new kernel over the stored weight layout
**File scope:** create `S/moe-pp-int8.hpp`, `S/moe-pp-int8.cpp`, `tests/test-sycl-moe-pp-int8.cpp`; modify `S/gemm.hpp:756-834`, the group executor in `S/ggml-sycl.cpp:106035-107580`
**Hot files / contracts / merge position:** fourth owner of `S/ggml-sycl.cpp`; owns the INT8 call; 9th
**Build wave:** 3

**Requirements:** R13
**Requirement provenance:** hard requirement (user goal); ruling 3 allows 8-bit activations
**Description:** Step one is a bench without a model, on the captured routes: (a) the batched weight-only GEMM of MXFP4 with s8
weights and a scale per 32 values, (b) our own INT8 kernel on Glimmer's pattern, with 8-bit activations. Query the tile shapes the
card offers. Step two puts the winner into the executor for resident and staged experts. The weights stay in their stored layout.
**Experiment stop rule:** if neither reaches 60 effective TOPS on the captured routes at 2,048 rows, 10,000 t/s is out of reach:
finish the faster one and bring the figures to the user.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^test-sycl-moe-pp-int8-plan$' --output-on-failure` passes: group shapes, odd row counts, one row, refusal before submission
- [ ] MANUAL lead: `test-sycl-moe-pp-int8` on both cards against the CPU backend's Q8_0 result; a planted wrong scale fails it
- [ ] MANUAL lead: one paired prompt run on the B70; the loss bar over 20,000 tokens

**Failing check:** `ctest --test-dir build -R '^test-sycl-moe-pp-int8-plan$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-moe-pp-int8-plan$' --output-on-failure`
**Risks / gotchas:** at 512 rows an expert sees about 24 rows, too few to fill the units; judge at 2,048. Staged experts are in another layout. Look up the oneDNN and XMX documentation for the installed versions before choosing.

### Package 12: Micro-batches of 1,024 to 4,096 rows

**Track:** C
**Depends on:** 3, 6, 11
**Inputs:** the fault fix; the INT8 call and its scratch per row; the mixed prompt path
**Output:** the micro-batch ceiling as a planned value
**Tier:** hardest — GPU workspace layout must scale past 512 rows without exceeding the allocated scratch
**File scope:** modify `S/moe-control-plan.hpp:144`, `src/llama-auto-ubatch.h:65`, `S/moe-stream-plan.hpp:785`, the workspace claims in `S/unified-cache.cpp` (`planner_n_ubatch`)
**Hot files / contracts / merge position:** last owner of `S/unified-cache.cpp`; sixth of `S/ggml-sycl.cpp`; 11th
**Build wave:** 4

**Requirements:** R14
**Requirement provenance:** hard requirement for R2 (`llama.cpp-ohkx`, `llama.cpp-5wyh`)
**Description:** Replace the constant by the planned micro-batch. Price the scratch against the experts it displaces, for the prompt and
for decode, and let the picker choose. A machine without the room keeps 512.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^sycl-moe-control-plan$' --output-on-failure` passes at 512, 1,024, 2,048 and 4,096 rows
- [ ] `git grep -n 'MOE_GPU_UBATCH_MAX' -- ggml/src/ggml-sycl src` finds no fixed 512
- [ ] MANUAL lead: Qwen4 at each width, one run each, kernel log clean, same text as at 512 within the quality bar; decode not slower
- [ ] MANUAL lead: GPT-OSS 20B gate on both cards

**Failing check:** `ctest --test-dir build -R '^sycl-moe-control-plan$'` with the new widths
**Gate:** `ctest --test-dir build -R '^sycl-moe-control-plan$' --output-on-failure`
**Risks / gotchas:** scratch at 4,096 rows may cost more experts than it saves; that is what the price is for.

### Package 13: Prompt attention on the card

**Track:** C
**Depends on:** 12
**Inputs:** the KV room (8,192 cells), the row-list attention kernel, the micro-batch ceiling
**Output:** the room admission for prompt batches; checkpoint P-C
**Tier:** hardest — two places can hold the KV; a mistake loses context
**File scope:** modify `src/llama-memory-hybrid-idx.cpp`, `src/llama-kv-cache.cpp`, `S/fattn-qsa-rows.cpp`, the attention dispatch in `S/ggml-sycl.cpp`
**Hot files / contracts / merge position:** seventh owner of `S/ggml-sycl.cpp`; 13th
**Build wave:** 5

**Requirements:** R15
**Requirement provenance:** hard requirement for R2; ruling 6
**Description:** A prompt that fits the room writes its KV there and attends there, and the room moves to the host by the paths that
decode already uses. A longer prompt fills the room, moves it out, and goes on as today. Price a room of 32,768 cells: about 340 MiB,
or 107 expert triplets.
**Acceptance Criteria:**

- [ ] `ctest --test-dir build -R '^(test-kv-cache|test-memory-hybrid-idx-reserve)$' --output-on-failure` passes with prompts of 1, 8,191, 8,192 and 8,193 cells
- [ ] MANUAL lead: `test-kv-room-check-arms` on the B70; saved state equal, byte for byte, after a move out and back
- [ ] MANUAL lead: recall set not lower than 533 of 534; the loss bar at 2K and at 32K

**Failing check:** the new prompt cases of `ctest --test-dir build -R '^test-memory-hybrid-idx-reserve$'`
**Gate:** `ctest --test-dir build -R '^(test-kv-cache|test-memory-hybrid-idx-reserve)$' --output-on-failure`
**Risks / gotchas:** past the room the prompt is slower again; report the speed at 4K, 8K and 32K, not only at the best length.

### Package 14: One host wait a batch, and fused small operations in the prompt

**Track:** C
**Depends on:** 11, 13
**Inputs:** a new prompt ledger at the chosen width; the INT8 call
**Output:** checkpoint P-D
**Tier:** hardest — device-produced group counts must be visible to the consumer before it reads the packed rows
**File scope:** modify the prompt executor and fusions in `S/ggml-sycl.cpp`, `S/moe-pp-int8.cpp`
**Hot files / contracts / merge position:** last owner of `S/ggml-sycl.cpp`; 14th
**Build wave:** 6

**Requirements:** R16
**Requirement provenance:** hard requirement for R2; the means are an implementation choice
**Description:** Take the ledger again first. Then group the rows by expert on the card and launch by those counts, fuse the down product
with the weighted sum, and fuse the mixing, norms and scales that move the most bytes.
**Acceptance Criteria:**

- [ ] `python3 tests/test-sycl-moe-pp-host-wait-source.py` passes: one wait a micro-batch on the prompt path
- [ ] `ctest --test-dir build -R '^sycl-moe-pp-pack$' --output-on-failure` passes: device grouping equals the host's on the captured routes
- [ ] MANUAL lead: paired prompt run; the ledger names what is left

**Failing check:** `python3 tests/test-sycl-moe-pp-host-wait-source.py`
**Gate:** `python3 tests/test-sycl-moe-pp-host-wait-source.py`
**Risks / gotchas:** an earlier study kept routing on the host because oneDNN needs the shapes there; that holds only if 11 chose oneDNN.

### Package 15: Everything on, qualified

**Track:** -
**Depends on:** 7, 10, 14
**Inputs:** the integrated branch on a frozen SHA
**Output:** defaults, figures, updated documentation
**Tier:** mechanical — fixed reporting and scoring; qualification and acceptance stay with the lead
**File scope:** modify `docs/backend/sycl-perf-baselines.md`, `docs/backend/sycl-env-vars.md`, `docs/backend/data/qwen4-b70-roofline.md`
**Hot files / contracts / merge position:** none; 15th
**Build wave:** 7

**Requirements:** R1, R2, R17, R18
**Requirement provenance:** hard requirements (user goal, project policy)
**Description:** Run with no flags against the base, in mirrored order, on the four prompts and at 4K, 8K and 32K tokens. Report plain and
drafted decode, and each prompt length. A target that is missed is reported as missed, with the ledger that says why.
**Acceptance Criteria:**

- [ ] MANUAL lead: decode 100 t/s or more, prompt 10,000 t/s, kernel log clean
- [ ] MANUAL lead: loss bar, recall set and server chat pass on the shipped combination
- [ ] MANUAL lead: `scripts/sycl-canonical-gates.sh` and `llama-bench -p 512 -n 128 -fa on` for Mistral and GPT-OSS on both cards
- [ ] `bash scripts/check-ctest-safety-net.sh --build-dir build` prints "safety net intact"; every source gate passes, the Python ones included

**Failing check:** today's figures: 43 t/s and 415 t/s
**Gate:** `bash scripts/check-ctest-safety-net.sh --build-dir build`
**Risks / gotchas:** another program on the host cost a run 80% of its speed on 2026-12-27; check for indexers before each timed run.

---

## Early End-to-End Slice

Packages 1, 4 and 5 together, opt-in, on the B70: load Qwen4 with a profile learned on other texts and decode the 4,435-token text.

- **Expected:** under 20 ms a token, against 23.2.
- **Stop and revisit** if it is above 21.5 ms: then the CPU experts were not the cost they seem, and track B goes first.

**Per-wave integration slice:** integrate up to the first two packages in merge order and pass build, host and source tests
before starting the rest. In wave 1 this means 1 and 2 before 3 and 7. Shared writes remain serial even inside a pair.

## Final Validation

**Environment:** this machine, B70 (`level_zero:0`) and B50 (`level_zero:1`), driver version read live.
**Agent-run steps:** package 15.
**User-run steps:** none.
**Release/acceptance parents:** none. A push needs the user's word.
**Discovered-work budget:** 0.6 lanes for each planned lane, so two or three in each of the first three waves.
**Plan-completion task:** `llama.cpp-1tfx`; every task of the plan blocks it.

**Task ids:** 1 `llama.cpp-yk43`, 2 `llama.cpp-1abb`, 3 `llama.cpp-ve38`, 4 `llama.cpp-5ufa`, 5 `llama.cpp-c0jo`, 6 `llama.cpp-zdj5`, 7 `llama.cpp-rgab`, 8 `llama.cpp-cjlv`, 9 `llama.cpp-smwm`, 10 `llama.cpp-7iyw`, 11 `llama.cpp-w1it`, 12 `llama.cpp-ohkx`, 13 `llama.cpp-u0kx`, 14 `llama.cpp-tea3`, 15 `llama.cpp-ad24`.
