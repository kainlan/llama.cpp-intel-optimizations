# Qwen4 decode on the B70: fused kernels, MTP and an NVFP4 KV cache

> **For Claude:** Execute this plan with team-driven-development (invoke `codescout-toolkit:team-driven-development` with the Skill tool); it is the only execution path.

**Outcome:** Qwen4-35B-A3B Q8_0 decodes faster on one Arc Pro B70 at the default context, with fused decode kernels
and an NVFP4 KV cache on by default, each with an off switch, MTP drafting as an option (ruling 7), and no measured loss
of quality.

**Proven baseline:** `test-fixed-prefix`, 1,766 prompt tokens, 128 forced predictions, default context
([data](../backend/data/qwen4-decode-kv-on-device.md)): 35.51 ms a decode step with the KV on the host. With the KV on
the card, 22.57 ms at nearly the same expert count, of which CPU expert compute is 5.00 ms. That second figure is a
short-context arm; the KV room of `llama.cpp-ov7m` (K6) is meant to reach it at the default context and is not accepted
yet. Mistral 7B and GPT-OSS 20B must keep their figures in
[sycl-perf-baselines.md](../backend/sycl-perf-baselines.md).

**Hard requirements:**
R1. A per-layer decode ledger with the KV room on decides which fused kernels are built, before any is written.
R2. A device-resident MoE block (router, gate, up, down, shared expert) runs as one launch for 1 to 4 rows.
R3. A device-resident recurrent (GDN) layer runs as one launch for 1 to 4 rows.
R4. Sparse (QSA) decode attention reads only the selected cells and the tail, not the whole extent.
R5. Dropped by ruling 8. It read: a device-resident QSA layer runs in at most two launches for 1 to 4 rows.
R6. MTP acceptance, tokens per round and distinct experts per check batch are measured on the shipped v1.2 file.
R7. Check batches of 2 to 4 tokens run on the card, GPU attention included, and a rejected draft leaves no trace in state.
R8. MTP is opt-in for Qwen4 (ruling 7): `--spec-type draft-mtp` turns it on, and with no `--spec-type` the decode stays plain.
R9. NVFP4 KV quality is measured against F16 KV on the CPU, at short and long context, before GPU code for it is written.
R10. NVFP4 KV works in host form, in the device room, in GPU attention and in saved state.
R11. NVFP4 KV is the default for the Qwen4 attention layers on SYCL; an explicit `-ctk` or `-ctv` wins.
R12. With every default on, the combined run passes the quality bars, beats the base, and leaves other models unchanged.
R13. Reused Intel code keeps its Apache-2.0 notice and names its source commit.

**Quality bars** (an implementation choice for "no loss"; the owner may tighten them):
- **MTP:** every kept token is the target's own argmax in that batch. On fixed text, the logits of check batches have a
  mean KL against the CPU backend that is not above the one-token arm of the same build by more than the paired 95%
  interval (that arm reads 0.0230 in host form at `bf0f060bc9`), and the upper 95% bound of the paired increase in NLL is at most 0.005 nats a token.
- **NVFP4 KV:** the upper 95% bound of the paired increase in NLL against F16 KV is at most 0.01 nats a token at 2K and
  at 32K context, over at least 20,000 scored tokens each. A long-context recall set scores no lower than F16.
- A feature that misses its bar is not switched on. The result goes to the owner, with the figures.

**Implementation choices:**
- **Fuse in the SYCL backend, not in the model graph.** The backend matches the node run of a layer when it plans a
  decode graph, and declines to today's ops before anything is enqueued. The ggml graph, the CPU backend and upstream
  merges stay as they are. Rejected: a new ggml op per layer, which every backend and every sync would have to carry.
- **Write our own kernels to Intel's structure.** PR 755 assumes two cards, FP8 weights with one scale per tensor and
  BF16. Ours are Q8_0 SOA with a scale per 32 weights, F16 or F32, one card. The work-group plan and the stage order
  carry over; most of the inner loops do not.
- **1 to 4 rows from the start.** With MTP on, most steps carry 2 to 4 rows, so a one-row kernel would seldom run.
- **Only fully resident layers are fused.** By the default placement 25 of 40 layers are. The others keep the hybrid path.
- **NVFP4 quality is measured first,** because it is the cheapest check that can stop the most work.

**Fact ledger:**
- Documented guarantee: vllm-xpu-kernels is Apache-2.0. The B70 has 608 GB/s of memory bandwidth.
- Observed (ours): 35.51 and 22.57 ms a step, above. The planner puts layers 0 to 24 and part of 25 on the card. A
  host-dispatched submission cost about 23 us of host time on Qwen3.8. In October, MTP on the CPU accepted 50 to 96% of
  drafts, and its text diverged from plain greedy on all three prompts
  ([findings](../backend/qwen4exp-mtp-findings.md)). The v1.2 file has the head: `nextn_predict_layers = 1`, `blk.40.nextn.*`.
- Observed (ours, code): `kv_cache_types` in `common/arg.cpp:284` has no NVFP4. The room refuses a layer that is not F16
  (`src/llama-kv-cache.cpp:252`) and a step of more than one token (`src/llama-memory-hybrid-idx.cpp:734`). The device
  attention kernel ignores `n_kv_max` (design section 7, row R5). The CPU backend has an NVFP4 `vec_dot`.
- Reported by others, not reproduced: whole-layer kernels 14.187 to 6.952 ms a token (two B70s, 32K in, vLLM PR 72307).
  MTP3 14.187 to 8.793 ms, 1,050 of 1,446 drafts accepted (same PR). QSA kernel 65 to 70% less time a call at one row,
  but +2% decode end to end (PR 752). Qwen4 was trained for an NVFP4 KV cache (vLLM PR 71939).
- Inferred: reading the resident and host weights once takes about 6 ms at full card bandwidth, so much of the 22.57 ms
  is launches, copies and waits. MTP gives 1.3 to 1.4x at 73% acceptance with two drafts (arithmetic from the two
  figures above, assuming 3 ms a draft and 2.4 to 2.9 times the experts a round). The archived routes of the code
  prompt give 2.05 times the host experts for a batch of 3 and 2.48 for 4
  ([findings](../backend/qwen4exp-mtp-findings.md)), so the assumption was on the high side for that text.
- Untested: whether the Unbound v1.2 finetune kept its tolerance for NVFP4 KV. How the gains combine. What the draft
  context costs in card memory.

**Critical sources:** the Intel article that started this plan,
[GPU D270 and frontier AI models](https://www.intel.com/content/www/us/en/newsroom/news/artificial-intelligence/gpu-d270-frontier-ai-models.html);
[PR 755](https://github.com/vllm-project/vllm-xpu-kernels/pull/755) at `af275eb899` (open),
[PR 752](https://github.com/vllm-project/vllm-xpu-kernels/pull/752) and
[PR 753](https://github.com/vllm-project/vllm-xpu-kernels/pull/753) (closed, not merged),
[PR 716](https://github.com/vllm-project/vllm-xpu-kernels/pull/716) (merged),
[vLLM 72307](https://github.com/vllm-project/vllm/pull/72307),
[vLLM 71939](https://github.com/vllm-project/vllm/pull/71939).

**Review gate:** none (owner's choice, 2026-12-24)

**Rulings:**
1. [2026-12-24] MTP output bar: quality check. Text may differ from today's; every kept token is the model's own top choice in that run, and a quality comparison shows no loss.
2. [2026-12-24] GPU attention for check batches of up to 4 tokens during decode: yes, judged by the MTP quality check. Prompt attention stays on the CPU.
3. [2026-12-24] NVFP4 KV: build it, with the quality test as its final gate.
4. [2026-12-24] Dashboard review: no, agent review only.
5. [2026-12-24] "All these opt in features should be default true." This replaces the "opt-in" part of rulings 1 to 3 and of the 2026-12-23 decode-attention ruling. Read as: each feature is switched on when its gate has passed. The KV room is included, because check batches on GPU attention need it. Ruling 7 takes MTP out of it.
6. Standing: full host reservation of the KV; never shrink the context; placement decides the executor; no GPU reads of host memory; Q8 must not lose quality (2026-12-23).
7. [2026-12-26] MTP drafting for Qwen4 is opt-in. As a default it was slower than plain decoding in all four paired runs, even with a gate that stops drafting where it does not pay (`docs/backend/qwen4exp-mtp-findings.md`, "Why drafting is opt-in").
8. [2026-12-26] Package 5 is dropped: its expected gain is about 1 to 2 %.

---

## Workpackages and Team Topology

**Start condition:** K6 (`llama.cpp-ov7m`) has passed its GPU checks, and `fork/master` `aa7809cfb4` is merged into
`q4r-int` with new reference results. Packages 6 and 9 need neither and may start now.
**Branch:** `q4r-intel`, from `q4r-int` after that merge.
**Widest wave:** 3 tasks (2, 4 and 7, once 1, 6 and 9 are in).
**Review plan:** One loop on the integrated feature: a tester on a frozen SHA, a fix pass, a re-test. Packages 7 and 10
also get their own review, because a mistake there corrupts saved context (rollback, layout, lifetime).
**Build mode:** batch, one fresh integrator per wave, builds through the two-slot script. Every GPU or model run is the
lead's, one at a time, preflight first, one load per arm.

### Parallel Tracks

| Track | Workpackages | Description | Shared resource constraints |
|-------|--------------|-------------|-----------------------------|
| A | 1, 2, 3, 4, 5 | Fused decode kernels | B70 through the lead; `ggml-sycl.cpp` |
| B | 6, 7, 8 | MTP | B70 through the lead; the KV room |
| C | 9, 10, 11 | NVFP4 KV cache | CPU time for 9; the KV room |
| - | 12 | Everything on, qualified | Both cards |

### Dependency Graph

```dot
digraph dependencies {
    rankdir=LR;
    1 -> 2;
    1 -> 4;
    2 -> 3;
    3 -> 5;
    4 -> 5;
    6 -> 7;
    7 -> 5;
    7 -> 8;
    9 -> 10;
    5 -> 10;
    7 -> 10;
    8 -> 11;
    10 -> 11;
    11 -> 12;
}
```

### File Ownership Map

`S/` is `ggml/src/ggml-sycl/`.

| File/Directory | Owner package | Conflict/Risk |
|----------------|---------------|---------------|
| `scripts/qwen4-decode-ledger.py`, `docs/backend/data/qwen4-decode-ledger.md` | 1 | None |
| `S/qwen4-decode-moe.hpp`, `S/qwen4-decode-moe.cpp` | 2 | Read by 3 and 5 |
| `S/qwen4-decode-gdn.hpp`, `S/qwen4-decode-gdn.cpp` | 3 | None |
| `S/fattn-qsa-rows.hpp`, `S/fattn-qsa-rows.cpp`, `S/fattn.cpp` | 4, then 10 | 10 adds the NVFP4 loader |
| `S/qwen4-decode-qsa.hpp`, `S/qwen4-decode-qsa.cpp` | 5, then 10 | 10 adds NVFP4 cache writes and reads |
| `scripts/qwen4exp-mtp-acceptance.sh`, `docs/backend/qwen4exp-mtp-findings.md` | 6 | None |
| `src/llama-memory-hybrid-idx.cpp`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h` | 7, then 10 | K6 code; data loss if wrong |
| `common/speculative.cpp`, `common/common.h`, `tools/server/server-context.cpp`, `tools/cli/` | 8 | Upstream code: smallest change |
| `scripts/kv-type-quality.py`, `docs/backend/data/qwen4-nvfp4-kv.md` | 9 | None |
| `src/llama-context.cpp` | 11 | K6 code |

### Hot Files, Merge Order and Build Batches

| Hot file | Owner (or serial order) | Why it is hot | How it merges |
|----------|-------------------------|---------------|---------------|
| `S/ggml-sycl.cpp` | 2, then 7, then 3, then 5, then 10 | layer matching and dispatch | serial edits; each adds one call, code lives in its own file |
| `S/CMakeLists.txt`, `tests/CMakeLists.txt` | wave integrator | every package adds a test | integrator applies the handed-over text |
| `common/arg.cpp` | 9, then 8, then 11 | KV types and defaults | serial edits |
| `docs/backend/sycl-env-vars.md` | wave integrator | one row per switch | integrator applies the handed-over text |

| Hot contract | Owner | Consumers | What it is |
|--------------|-------|-----------|------------|
| Decode layer match: residency, row count, decline before enqueue | 2 | 3, 5, 10 | the one place that decides fused or not |
| Room admission: which steps may run on the room | 7 | 5, 8, 10 | `fits` in `llama-memory-hybrid-idx.cpp:734` and K6's stay rule, now 1 to 4 tokens |
| QSA row-list kernel signature | 4 | 5, 10 | selected cells, tail, K and V views, element type |
| KV type of the room and of saved state | 10 | 11 | `layer.type_k()` and `type_v()`, bytes per cell for the planner |

**Merge order:** 9 → 1 → 6 → 2 → 4 → 7 → 3 → 8 → 5 → 10 → 11 → 12

| Wave | Packages | Lands after | Batch gates |
|------|----------|-------------|-------------|
| 1 | 1, 6, 9 | start condition (6 and 9 may land before) | build, host tests |
| 2 | 2, 4, 7 | wave 1 | same, then the lead's device tests |
| 3 | 3, 8 | wave 2 | same |
| 4 | 5 | wave 3 | same |
| 5 | 10 | wave 4 | same |
| 6 | 11 | wave 5 | same |
| 7 | 12 | wave 6 | full qualification |

If the ledger or the early slice stops package 5, package 10 depends on 4 and 7 only and moves up to wave 3.

---

## Packages

Common to every package: tests first; no new waits on the submitting thread; allocations only through the unified
cache; every raw pointer covered by a `mem_handle` until its last reader is done; expected review rounds about 2;
standard agent types, no extra MCP server. New test names below do not exist yet: they are the failing check.

### Package 1: Decode ledger with the KV room on

**Track:** A
**Depends on:** None (start condition)
**Inputs:** accepted K6 build
**Output:** time per layer class and per stage, launches per step, and the go or no-go for 2, 3, 4 and 5
**Task level:** mechanical — joins existing traces; the decision rule is fixed below
**File scope:** create `scripts/qwen4-decode-ledger.py`, `tests/test-qwen4-decode-ledger.py`, `docs/backend/data/qwen4-decode-ledger.md`
**Hot files / contracts / merge position:** none; 2nd
**Build wave:** 1

**Requirements:** R1
**Requirement provenance:** implementation choice that guards the rest
**Description:** Split the step into resident GDN layers, resident QSA layers, hybrid layers and the rest. For each,
give device-busy time, gaps between launches, launch count and host wait. Take step time from a run without the
profiler. Also time the masked attention kernel at 8,192, 32,768 and 131,072 cells, which replaces the extrapolation in
design 8.5.
**Decision rule, fixed now:** build 2 and 3 only if gaps plus small-op time in resident layers are at least 10% of the
step. Build 4 for speed only if attention at the room's size is at least 5% of the step; otherwise build 4 only as the
kernel that 5 and 10 need. A no-go goes to the owner before any package is dropped.
**Acceptance Criteria:**
- [ ] `python3 tests/test-qwen4-decode-ledger.py` passes: planted overlaps are counted once and unknown time is reported
- [ ] MANUAL lead: one profiled and one plain load on the B70, kernel log clean, ledger committed
**Failing check:** `python3 tests/test-qwen4-decode-ledger.py`
**Gate:** `python3 tests/test-qwen4-decode-ledger.py`
**Risks / gotchas:** the profiler does not label every op (`wsep`) and changes the step; report coverage.

### Package 2: One launch for a resident MoE block

**Track:** A
**Depends on:** 1
**Inputs:** ledger go; Q8_0 SOA layout `[K/32][N]`
**Output:** the decode layer match contract; a MoE stage that 3 and 5 call inside their own kernel
**Task level:** hardest — weight layout, hazards against the expert cache, and leases that must outlive the launch
**File scope:** create `S/qwen4-decode-moe.hpp`, `S/qwen4-decode-moe.cpp`, `S/tests/test-sycl-qwen4-decode-moe.cpp`; modify the decode dispatch in `S/ggml-sycl.cpp`
**Hot files / contracts / merge position:** first owner of `S/ggml-sycl.cpp` and of the match contract; 4th
**Build wave:** 2

**Requirements:** R2, R13
**Requirement provenance:** hard requirement (user request); the 1 to 4 row range follows from ruling 5
**Description:** Router softmax and top 8, gate and up with SiLU, down, the weighted sum, and the shared expert with its
sigmoid gate, in one launch. The top-8 ids must equal the ones the graph's own sort gives, ties included, because the
expert cache counts them. Declines when any expert of the layer is off the card, or an eviction is in flight. Follows
the stage order of `stages.h` in PR 755; adds the licence notice that 3, 4 and 5 reuse.
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R '^test-sycl-qwen4-decode-moe-plan$' --output-on-failure` passes: a table over residency, rows 0 to 5, types and layouts; every refused row declines before enqueue
- [ ] MANUAL lead: `test-sycl-qwen4-decode-moe` on both cards: ids equal, output within the spread between today's device path and the CPU reference
- [ ] `rg -l 'Apache-2.0' ggml/src/ggml-sycl/qwen4-decode-moe.cpp licenses/` lists both
- [ ] MANUAL lead: one paired base-against-tip decode run on the B70
**Failing check:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-moe-plan$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-moe-plan$' --output-on-failure`
**Risks / gotchas:** a BMG Xe core has 128 KiB of SLM; PR 716 saw groups stall when they did not all fit. Off switch: `GGML_SYCL_QWEN4_FUSED_DECODE=0`.

### Package 3: One launch for a resident recurrent layer

**Track:** A
**Depends on:** 2
**Inputs:** MoE stage and match contract of 2
**Output:** fused GDN layer
**Task level:** hardest — recurrent state is written in place; a wrong order corrupts every later token
**File scope:** create `S/qwen4-decode-gdn.hpp`, `S/qwen4-decode-gdn.cpp`, `S/tests/test-sycl-qwen4-decode-gdn.cpp`; modify the dispatch in `S/ggml-sycl.cpp`
**Hot files / contracts / merge position:** third owner of `S/ggml-sycl.cpp`, after 7; 7th
**Build wave:** 3

**Requirements:** R3
**Requirement provenance:** hard requirement (user request)
**Description:** Hyper-connection mix, projections, convolution, the gated delta recurrence, output and the MoE stage in
one launch, 1 to 4 rows. State handling must match `S/gated_delta_net.cpp`, pending-token replay included.
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R '^test-sycl-qwen4-decode-gdn-plan$' --output-on-failure` passes
- [ ] MANUAL lead: `test-sycl-qwen4-decode-gdn` on both cards: state after 64 mixed steps of 1 to 4 rows stays within the spread of the unfused path; a planted swap of state write and read fails it
- [ ] MANUAL lead: one paired decode run on the B70
**Failing check:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-gdn-plan$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-gdn-plan$' --output-on-failure`
**Risks / gotchas:** layer 1 also has the PLE convolution; decline there in the first version and count it.

### Package 4: Sparse decode attention that reads only the selected cells

**Track:** A
**Depends on:** 1
**Inputs:** the row lists of `ggml_flash_attn_ext_rows`; PR 752 as the reference
**Output:** QSA row-list kernel signature, templated on the K and V element type
**Task level:** bounded — one kernel against an existing CPU reference
**File scope:** create `S/fattn-qsa-rows.hpp`, `S/fattn-qsa-rows.cpp`, `S/tests/test-sycl-fattn-qsa-rows.cpp`; modify `S/fattn.cpp`
**Hot files / contracts / merge position:** owns the kernel signature; 5th
**Build wave:** 2

**Requirements:** R4
**Requirement provenance:** hard requirement (user request); tracked as `llama.cpp-pdlw`
**Description:** Gather the selected cells and the tail into SLM in tiles, split a row over work-groups, merge. F16 first.
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R '^test-sycl-fattn-qsa-rows-plan$' --output-on-failure` passes: 0, 1, 2,048 and 2,051 cells, unused entries, 1 to 4 rows
- [ ] MANUAL lead: `test-sycl-fattn-qsa-rows` on the B70: no further from the CPU than today's masked kernel; time at 8,192, 32,768 and 131,072 cells recorded
**Failing check:** `ctest --test-dir build -R '^test-sycl-fattn-qsa-rows-plan$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-fattn-qsa-rows-plan$' --output-on-failure`
**Risks / gotchas:** its author saw only +2% decode at one stream. Its value here is a deeper room and packages 5 and 10.

### Package 5: A resident sparse-attention layer in at most two launches

**Dropped 2026-12-26 (ruling 8). Not built; package 10 does not wait for it.**

**Track:** A
**Depends on:** 3, 4, 7
**Inputs:** the stages of 2 and 3, the kernel of 4, room admission for 1 to 4 tokens
**Output:** fused QSA layer, the MTP layer included
**Task level:** hardest — writes K, V and the indexer row, then reads them in the same step
**File scope:** create `S/qwen4-decode-qsa.hpp`, `S/qwen4-decode-qsa.cpp`, `S/tests/test-sycl-qwen4-decode-qsa.cpp`; modify the dispatch in `S/ggml-sycl.cpp`
**Hot files / contracts / merge position:** fourth owner of `S/ggml-sycl.cpp`; 9th
**Build wave:** 4

**Requirements:** R5
**Requirement provenance:** hard requirement (user request)
**Description:** First launch: mix, projections, cache writes, indexer score and top 512. Second: sparse attention
through the end of the layer. Runs only when the step's KV is in the room.
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R '^test-sycl-qwen4-decode-qsa-plan$' --output-on-failure` passes
- [ ] MANUAL lead: `test-sycl-qwen4-decode-qsa` on the B70: picks and cache writes bit-equal to the unfused path; attention within the spread of 4
- [ ] MANUAL lead: one paired decode run on the B70
**Failing check:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-qsa-plan$'`
**Gate:** `ctest --test-dir build -R '^test-sycl-qwen4-decode-qsa-plan$' --output-on-failure`
**Risks / gotchas:** a top-k over a deep room may not fit one work-group's SLM; keep today's op above that size.

### Package 6: What MTP gives on the shipped file

**Track:** B
**Depends on:** None
**Inputs:** Qwen4 v1.2 Q8_0 with its embedded head; the existing acceptance script
**Output:** acceptance, tokens a round, distinct experts a check batch, draft cost, card memory of the draft context, best draft length
**Task level:** mechanical — an existing script on a new model
**File scope:** modify `scripts/qwen4exp-mtp-acceptance.sh`, `scripts/parse-qwen4exp-mtp-acceptance.py`, `docs/backend/qwen4exp-mtp-findings.md`; validate `tests/test-qwen4exp-mtp-acceptance-parser.py`
**Hot files / contracts / merge position:** none; 3rd
**Build wave:** 1

**Requirements:** R6
**Requirement provenance:** implementation choice that guards 7 and 8
**Description:** Draft lengths 1, 2 and 3 on code, chat and reasoning prompts, first on a CPU-only build. Then one B70 run
of today's path, which shows whether the embedded head loads there and what a check batch costs.
**Decision rule:** acceptance comes from the CPU arms, batch and draft cost from the B70 run, because CPU batch cost
is not B70 cost. If the speedup is under 1.1x at the best draft length, stop and ask the owner before 7.
**Acceptance Criteria:**
- [ ] `python3 tests/test-qwen4exp-mtp-acceptance-parser.py` passes with a v1.2 log added
- [ ] MANUAL lead: the CPU arms and one B70 run; the table committed
**Failing check:** `python3 tests/test-qwen4exp-mtp-acceptance-parser.py` with the new log
**Gate:** `python3 tests/test-qwen4exp-mtp-acceptance-parser.py`
**Risks / gotchas:** a model load each, so one per arm and none in a subagent.

### Package 7: Check batches of 2 to 4 tokens on the card

**Track:** B
**Depends on:** 6
**Inputs:** accepted K6; draft length from 6
**Output:** room admission for 1 to 4 tokens
**Task level:** hardest — rollback of recurrent state, indexer, pooled keys and PLE history after a rejected draft
**File scope:** modify `src/llama-memory-hybrid-idx.cpp:725-760`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h`, the hybrid MoE decode route in `S/ggml-sycl.cpp`; validate `tests/test-kv-cache.cpp`, `tests/test-memory-hybrid-idx-reserve.cpp`
**Hot files / contracts / merge position:** owns room admission, second owner of `S/ggml-sycl.cpp`; 6th
**Build wave:** 2

**Requirements:** R7
**Requirement provenance:** hard requirement (rulings 1 and 2)
**Description:** Rollback itself exists: with `draft-mtp`, `n_rs_seq` is the draft length and the GDN op replays the kept
tokens (`rs_replay`), so a rejected tail costs no second target batch. What is missing is the same with the KV in the
room. Admit a decode batch of up to 4 tokens to the room and to GPU attention. A prompt remainder of 2 to 4
tokens is not a decode batch and stays on the CPU, so the caller has to mark check batches. The stay rule counts a
check batch as a decode step. Experts on the host are read once per batch, not once per row.
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R '^(test-kv-cache|test-memory-hybrid-idx-reserve)$' --output-on-failure` passes with new cases: accept 0 to 4, reject at each position, room edge, prompt remainder of 2 to 4
- [ ] Mutation: skipping the rollback of any one state makes `ctest --test-dir build -R '^test-memory-hybrid-idx-reserve$'` fail; the implementer names each hunk
- [ ] MANUAL lead: on the B70, state after "draft, reject, continue" equals the state that never drafted, byte for byte
- [ ] MANUAL lead: MTP quality bar on fixed text
**Failing check:** the new cases in `tests/test-memory-hybrid-idx-reserve.cpp`
**Gate:** `ctest --test-dir build -R '^(test-kv-cache|test-memory-hybrid-idx-reserve)$' --output-on-failure`
**Risks / gotchas:** data loss class: own review. Batch width moves near ties, so compare quality, not text.

### Package 7a: The draft context fits, and the plan counts it

Added 2026-12-24 as `llama.cpp-9gah`, found by package 6. It is not a node of the graph above: it blocks 7, starts at once
and lands before 7.

**Track:** B
**Fact:** at the full context the draft context did not fit on the B70. Four strided copies of the k-pool member views take
2 GiB of its compute buffer, and of the target's. `LLAMA_QWEN4_KPOOL_CPU=1` removes them: target 2,610.7 to 946.8 MiB, draft
934.0 MiB, MTP drafts. The load plan still reserves 2,734.6 MiB, so no expert gains from it yet.
**Do:** make the CPU reduction the default where the key rows are host data, with `LLAMA_QWEN4_KPOOL_CPU=0` as the off
switch; make the load measure see it; count the draft context at load when the caller loads the MTP head.
**File scope:** `src/llama-context.cpp` (the switch and the measure), `src/models/qwen4-kpool.h`, `src/models/qwen4exp.cpp`,
the load measure; validate `tests/test-qwen4-kpool.cpp`. K6 edits `src/llama-context.cpp` too, so this lands after K6.
**Acceptance:** `ctest -R '^test-qwen4-kpool$'` with a measured size equal to the reserved one; MANUAL lead: plain decode on the
B70 bit-equal to the switch off, more resident experts, not slower; MTP drafts with its context inside the plan.
**Later, if worth it:** the two contexts share one compute buffer, which would give the draft's 934 MiB back to experts.

### Package 8: MTP on by default for Qwen4

**Closed 2026-12-26 without a merge (ruling 7).** The default and its gate were built and measured on the branch
`q4i-17ri` (`6855fa67c7`); that code is not on master. The text below is the package as it was planned.

**Track:** B
**Depends on:** 7
**Inputs:** room admission; best draft length
**Output:** the default and its off switch
**Task level:** bounded — which programs, models and placements take the default
**File scope:** modify `common/speculative.cpp`, `common/common.h`, `common/arg.cpp`, `tools/server/server-context.cpp`, `tools/cli/`; create `tests/test-spec-default.cpp`
**Hot files / contracts / merge position:** `common/arg.cpp` after 9; 8th
**Build wave:** 3

**Requirements:** R8
**Requirement provenance:** hard requirement (ruling 5)
**Description:** With no `--spec-type` given, a Qwen4 file with an embedded head on a SYCL device uses `draft-mtp`. An
explicit value wins, `none` included. Benchmarks and `llama-completion` stay plain, so gates and baselines keep their
meaning. If the draft context does not fit, log one WARN line and decode without it.
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R '^test-spec-default$' --output-on-failure` passes: a table over head present or not, backend, explicit value, program
- [ ] MANUAL lead: `llama-cli` and `llama-server` on the B70 with no flag draft; with `--spec-type none` they do not
**Failing check:** `ctest --test-dir build -R '^test-spec-default$'`
**Gate:** `ctest --test-dir build -R '^test-spec-default$' --output-on-failure`
**Risks / gotchas:** the switch goes on only after 7's quality bar passes. The draft context takes card memory from experts: charge it in the plan.

### Package 9: Does NVFP4 KV keep the quality

**Track:** C
**Depends on:** None
**Inputs:** Qwen4 v1.2 Q8_0; the CPU backend's NVFP4 routines
**Output:** NLL, KL and recall for F16, Q8_0 and NVFP4 KV, and the go or no-go for 10
**Task level:** mechanical — one table entry and a scoring script
**File scope:** modify `common/arg.cpp:284`; create `scripts/kv-type-quality.py`, `tests/test-kv-type-quality.py`, `docs/backend/data/qwen4-nvfp4-kv.md`
**Hot files / contracts / merge position:** first owner of `common/arg.cpp`; 1st
**Build wave:** 1

**Requirements:** R9
**Requirement provenance:** hard requirement (ruling 3 and the standing Q8 ruling)
**Description:** Accept `nvfp4` for `-ctk` and `-ctv`, then compare on a CPU-only build at 2K and 32K. A repeated F16 arm
gives the noise. The Q8_0 arm is a control: a fault common to all quantized KV shows there too.
**Decision rule:** a miss goes to the owner before 10 starts.
**Acceptance Criteria:**
- [ ] `python3 tests/test-kv-type-quality.py` passes: paired bound, a planted shift is found, an identical repeat scores zero
- [ ] `ctest --test-dir build -R '^test-arg-parser$' --output-on-failure` passes with `nvfp4` accepted
- [ ] MANUAL lead: the CPU arms, one load each; the table committed
**Failing check:** `python3 tests/test-kv-type-quality.py`
**Gate:** `python3 tests/test-kv-type-quality.py`
**Risks / gotchas:** the CPU attention path rounds the query to Q8_0 when K is NVFP4, which adds error the GPU kernel would not have. Report it apart.

### Package 10: NVFP4 KV in host form, room, attention and saved state

**Track:** C
**Depends on:** 5, 7, 9
**Inputs:** go from 9; the row-list kernel; the fused QSA layer; room admission
**Output:** KV type contract; bytes per cell for the planner
**Task level:** hardest — a new layout in the code that moves the KV between host and card
**File scope:** modify `src/llama-kv-cache.cpp:244-262`, `src/llama-memory-hybrid-idx.cpp`, `S/fattn-qsa-rows.hpp`, `S/fattn-qsa-rows.cpp`, `S/qwen4-decode-qsa.hpp`, `S/qwen4-decode-qsa.cpp`, `S/ggml-sycl.cpp` (row writes and planner bytes); create `S/tests/test-sycl-kv-nvfp4.cpp`
**Hot files / contracts / merge position:** owns the KV type contract; last owner of the KV files and of `S/ggml-sycl.cpp`; 10th
**Build wave:** 5

**Requirements:** R10
**Requirement provenance:** hard requirement (ruling 3)
**Description:** K and V of the ten attention layers in NVFP4: 576 B a layer and cell against 2,048 in F16. The indexer
stays F16. Writes on the CPU and on the card must give the same bytes, because the KV moves both ways. The full host
reservation stays, at the smaller size. The fused QSA layer writes and reads NVFP4 too, or the default of 11 would
switch it off. Prompt attention stays on the CPU and reads NVFP4 there.
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R '^(test-kv-cache|test-memory-hybrid-idx-reserve)$' --output-on-failure` passes with NVFP4 cases: move in, move back, save, restore, growth, rollback
- [ ] `ctest --test-dir build -R '^test-sycl-kv-nvfp4-plan$' --output-on-failure` passes: loading an F16 session into an NVFP4 context, and the reverse, is refused with a message that names the flag to use
- [ ] MANUAL lead: `test-sycl-kv-nvfp4` on both cards: bytes written on the card equal the CPU's, zero, subnormal and non-finite values included
- [ ] MANUAL lead: a B70 decode run with NVFP4 KV takes the fused QSA layer, by its launch count
- [ ] MANUAL lead: prompt time with NVFP4 KV no more than 5% over F16, paired
**Failing check:** `ctest --test-dir build -R '^test-sycl-kv-nvfp4-plan$'`
**Gate:** `ctest --test-dir build -R '^(test-kv-cache|test-memory-hybrid-idx-reserve|test-sycl-kv-nvfp4-plan)$' --output-on-failure`
**Risks / gotchas:** own review. CPU prompt attention may be slower on NVFP4; the last item catches it.

### Package 11: NVFP4 KV on by default for Qwen4

**Track:** C
**Depends on:** 8, 10
**Inputs:** KV type contract
**Output:** the default
**Task level:** mechanical — one default with a decision table
**File scope:** modify `common/arg.cpp`, `src/llama-context.cpp`; create `tests/test-kv-type-default.cpp`
**Hot files / contracts / merge position:** last owner of `common/arg.cpp`; 11th
**Build wave:** 6

**Requirements:** R11
**Requirement provenance:** hard requirement (ruling 5)
**Description:** With no `-ctk` or `-ctv`, Qwen4 on SYCL uses NVFP4 for the attention layers. Any explicit type wins. Other
models and CPU-only builds keep F16. The load log names the type at WARN.
**Acceptance Criteria:**
- [ ] `ctest --test-dir build -R '^test-kv-type-default$' --output-on-failure` passes: architecture, backend, explicit K, explicit V
- [ ] MANUAL lead: the NVFP4 quality bar on the B70 with the shipped default
**Failing check:** `ctest --test-dir build -R '^test-kv-type-default$'`
**Gate:** `ctest --test-dir build -R '^test-kv-type-default$' --output-on-failure`
**Risks / gotchas:** the switch goes on only after the B70 quality run passes.

### Package 12: Everything on, qualified together

**Track:** -
**Depends on:** 11
**Inputs:** the integrated branch
**Output:** the result table, the updated design and environment pages, new Qwen4 baselines
**Task level:** mechanical — fixed arms and fixed bars
**File scope:** modify `docs/backend/sycl-perf-baselines.md`, `docs/design/sycl-kv-commits-with-fill.md`, `docs/backend/qwen4exp-mtp-findings.md`
**Hot files / contracts / merge position:** 12th
**Build wave:** 7

**Requirements:** R12
**Requirement provenance:** hard requirement (user request and CLAUDE.md gates)
**Description:** Arms on one build: all on, each feature off in turn, all off. Prompts: the 1,766-token code prompt and one
long real text. The all-off arm must equal the start-condition reference bit for bit. The 2026-12-23 ruling text in the
design is updated with rulings 1 to 5.
**Acceptance Criteria:**
- [ ] MANUAL lead: all-on is faster than all-off in decode on the B70, paired, and prompt speed is within noise or better
- [ ] MANUAL lead: both quality bars hold with everything on
- [ ] MANUAL lead: Mistral and GPT-OSS completion gates and baselines on both cards; kernel log clean
- [ ] MANUAL lead: a 4-turn `llama-server` chat with a saved and restored slot
- [ ] `bash scripts/check-ctest-safety-net.sh --build-dir build` prints "safety net intact"
**Failing check:** the arms cannot run today: the features do not exist
**Gate:** `bash scripts/check-ctest-safety-net.sh --build-dir build`
**Risks / gotchas:** gains overlap. Report the combined figure, never the sum of the single ones.

---

## End-to-End Slice and Final Validation

**Early slice:** package 2 on the layers that are fully resident, in a real B70 decode run with the KV room on. Expected:
the launch count of those layers drops, the output passes the correctness gate, and the step is shorter. If the step is
not at least 3% shorter, stop track A and go back to the ledger before 3 and 5.

**Final validation:** package 12.

**Discovered work:** every defect found becomes a task that blocks the plan's completion task. Reserve lane time for
about 0.6 unplanned tasks for each planned one.

**Not in this plan:** splitting the model over both cards (Intel's fastest figures use two B70s) and MXFP4 weights. Both
change the model file or the hardware setup, and neither was asked for. The B50 runs only the regression gates: this
model does not fit it usefully.
