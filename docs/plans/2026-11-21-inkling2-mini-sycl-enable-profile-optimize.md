# Inkling-2-Mini on the SYCL Fork: Enable, Profile, Optimize — Implementation Plan

> **Execution:** Use `team-driven-development` in Claude Code, `pi-team-driven-development` in pi.dev, or `codex-team-driven-development` in Codex.

**Goal:** Make `Inkling-2-Mini-UD-Q8_K_XL.gguf` produce correct tokens on the Arc Pro B70 alone, the B50 alone and both
cards together, measure where its time goes in prompt processing and decode on each setup, and optimize the hotspots
the measurement names.

**Architecture:** Three stages. Stage 1 removes the two things that stop the model today (a load-time measure taken at
the 1,048,576-token training context, and a decode route for NVFP4 experts that is closed until it is validated) and
adds a token gate. Stage 2 profiles the working model and writes the result down. Stage 3 is a list of candidate
optimizations, each with a numeric threshold: a candidate is worked only if the Stage 2 profile meets its threshold,
and is closed with the measured number otherwise.

**Tech Stack:** C++17 (llama.cpp core in `src/`, SYCL backend in `ggml/src/ggml-sycl/`), Intel oneAPI DPC++ / Level
Zero, bash and Python 3 for gates and parsers, CTest.

**Test Infrastructure:** CTest. Host unit tests are C++ binaries with a local `CHECK` macro
(`tests/test-load-measure-guards.cpp`, `ggml/src/ggml-sycl/tests/test-kv-room-cost.cpp`). Source contracts are Python
scripts with `--self-test` semantics registered in `tests/CMakeLists.txt`. Gate scripts have stub-driven bash tests
(`tests/test-sycl-canonical-gates-script.sh`). GPU and model-loading runs are done by the lead only, one at a time,
under `GPU.lock` (CLAUDE.md, "Running Tests").

**Model facts (measured 2026-11-21, master `1dcdf49b1`, driver 26.44):** arch `inkling2_loop`; 24 layers, layers 6-17
run three times (48 layer applications); 128 experts, 8 used; expert weights are NVFP4 (`ffn_gate_up_exps`
`[2304,2304,128]` with an F32 `.scale`, `ffn_down_exps` `[1152,2304,128]`); dense weights BF16; trained context
1,048,576; sliding window 1024; a learned relative-position bias gathered as tokens x heads x n_kv F32.
CPU-only reference (`--device none`, 4 threads): correct tokens, decode 4.8-5.8 t/s, prompt 17.1 t/s on 1,208 tokens.

**What stops it today (evidence in the lead's scratch directory, to be copied by Task 1):**

1. Without `-c`, the load-time compute probe measures at n_ctx 1,048,576: 150,637.7 MiB on one device (three 48 GiB
   copies of the position-bias tensor). The load then aborts at `ggml/src/ggml-sycl/ggml-sycl.cpp:17627`
   (`[SYCL-PLAN] failed to size VRAM arena zones from tensor inventory`).
2. With the context forced to 8192, both cards load and the first decode graph is refused:
   `[MOE-DECODE-REFUSAL] tensor=blk.0.ffn_gate_up_exps.weight ... reason=capability_unsupported type=nvfp4 layout=aos`.
   This is not a missing kernel. The direct NVFP4 kernel exists (`moe_route_kernel::DEVICE_MMVQ_Q1_NVFP4_AOS`); its
   production route is closed on purpose by `k_moe_mmid_direct_route_validated = false`
   (`ggml/src/ggml-sycl/ggml-sycl.cpp:11934`, "fail-closed by owner ruling: this stays false until B70 validation opens
   it") and by the matching early return in `choose_moe_batch_executor`
   (`ggml/src/ggml-sycl/moe-resolved-batch.hpp:821-843`). The validation vehicle already exists:
   `sycl-q1-nvfp4-admitted-device` (`ggml/src/ggml-sycl/tests/test-q1-nvfp4-admitted-device.cpp`).

**Rules every task inherits (CLAUDE.md; read it before the first edit):**

- GPU and model-loading work is the lead's, one run at a time, selector pinned, under `GPU.lock`, `Shmem < 30 GB`
  before touching a card. No implementer or reviewer runs `llama-bench`, `llama-cli`, `llama-completion`,
  `test-backend-ops`, `test-llama-archs` or a model-loading ctest. Never repeat a run that loads a model onto a GPU.
- The unified cache is the only SYCL allocator. Placement decides the executor. The loaded layout is the answer: a
  missing kernel for a loaded layout is closed by writing the kernel, never by re-routing, converting or refusing.
- No gate or script passes `-ngl`. Device selection belongs to oneAPI: no code parses `ONEAPI_DEVICE_SELECTOR`.
- Never `clang-format-19 -i`. Check with `clang-format-19 --dry-run -Werror <file>` on lines you wrote.
- A command-position `grep`/`rg` on repo source is blocked by a hook. Use codescout `search_text`, or
  `cat FILE | grep -n PATTERN`. Inside `ggml/src/ggml-sycl/ggml-sycl.cpp` always verify with `cat ... | grep -n`.
- Commits: path-scoped (`git commit -- <paths>`), never amended, author `Cory`, message ends with
  `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`. No push without the human's explicit yes.
- The main checkout has uncommitted wiki files that belong to other sessions. Never `git add -A` or `git add .`.

---

## Team Topology

**Recommended implementers:** 2 concurrent (three host-side tracks, but each implementer worktree needs a cold SYCL
build of ~25 minutes and three cold builds at once slow the whole host). Execution spawns one ephemeral implementer
per task.
**Reviewers:** spec + quality, spawned fresh per review. Every review also checks the memory and placement principles.
**Lead:** owns Track L (all GPU runs, the two spikes, plan amendments, merges into the integration branch).

**Integration branch:** `feat/inkling2`, cut from master `1dcdf49b1`. The lead's integration worktree is the existing
merge worktree `/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/upstream-merge/wt` (it already holds a warm build
of `1dcdf49b1`): `git -C <wt> switch -c feat/inkling2 master`. Implementers work in their own worktrees cut from
`feat/inkling2`; a merge into it happens only in the lead's worktree.

### Parallel Tracks

| Track | Tasks | Description |
|-------|-------|-------------|
| L (lead, GPU-serial) | 1, 4, 7, 8, 9, 12, 14, 15, 17 | Oracle run, spikes, opening the route, census, gates, profile runs, planning |
| A (`src/` load path) | 2, 3, 5, 4b | Requested context reaches the measures; unfundable term refused; expert names; zone-sizing refusal |
| B (scripts) | 6, 6b, 10, 10b, 11 | `inkling` gate; GPT-OSS gate without `-ngl`; profile runner; atomic lock takers; scheduler-census parser |
| C (planner rate, docs) | 13, 16 | Profile document; measured CPU expert rate row |
| D (backend failure path) | 7a, 7d, 7b, 7c | Asynchronous SYCL errors fail the graph boundary instead of terminating (added 2026-11-21); a failed context gives its device back |
| E (inherited regression) | 6c, 6d, 6h | GPT-OSS 20B at the default context loses the B50: spike, then the COMPUTE-flag fix (found 2026-11-21). 6e, the exit path, is on Track D |
| F (`test-backend-ops`, inherited) | 6f-1, 6f-2, 6f-3, 6f-4, 6g | The suite aborts on the B50 and one case writes out of bounds (found 2026-11-22 by Task 6d's acceptance run). 6f-1 touches four kernel files only and runs beside Track D; 6f-2 and 6f-3 queue on `ggml-sycl.cpp` |

**Amended 2026-11-21, after Task 1 ran and the two spikes concluded.** Task 1 ended red at an old defect
(llama.cpp-kjoc), so Tasks 7a and 7b now precede the route's opening, and Task 7c follows 7b. Task 4's spike produced Task 4b. Task 6b was
found in review of Task 6. Their full specifications are separate files beside this plan:
`2026-11-21-inkling2-task-4b-zone-sizing-refusal.md` and `2026-11-21-inkling2-task-7a-7b-async-failure.md`.
Task 10b was found in review of Task 10: this host's `mkdir` is not atomic, so `GPU.lock` can be taken twice.
Task 7d was found by Task 7a's first oracle run, and Task 6c by the first real run of the GPT-OSS gate without `-c`.
Tasks 6f-1 to 6f-4 and 6g were found on 2026-11-22 by Task 6d's `test-backend-ops` acceptance run.

### Dependency Graph

```dot
digraph dependencies {
    rankdir=LR;
    1  [label="T1 oracle run (lead)"];
    2  [label="T2 measures at requested ctx"];
    3  [label="T3 unfundable term refused"];
    4  [label="T4 spike: zone-sizing abort"];
    4b [label="T4b zone-sizing refusal"];
    5  [label="T5 fused expert name"];
    6  [label="T6 inkling gate script"];
    6b [label="T6b GPT-OSS gate without -ngl"];
    6c [label="T6c spike: GPT-OSS default context loses the B50"];
    6d [label="T6d not-computed nodes are not executed"];
    6e [label="T6e lost device exits cleanly"];
    6f1 [label="T6f-1 four kernels outside ggml-sycl.cpp"];
    6f2 [label="T6f-2 supports_op tells the truth; staging refusal"];
    6f3 [label="T6f-3 q6_K f16 arm uses the plane it resolved"];
    6f4 [label="T6f-4 trustworthy census (lead)"];
    6f5 [label="T6f-5 prompt loop unwind keeps its leases"];
    6f6 [label="T6f-6 non-F32 src1 for a reordered weight"];
    6f7 [label="T6f-7 get_tensor returns ggml bytes for SOA"];
    6f8 [label="T6f-8 readback of COALESCED and XMX tiled"];
    6f9 [label="T6f-9 partial write into a reordered weight"];
    6g [label="T6g skipped expert ids; f16 src1 tiling"];
    6h [label="T6h staging walks skip not-computed nodes"];
    7a [label="T7a async error fails the boundary"];
    7d [label="T7d failed context gives its device back"];
    7b [label="T7b every queue has the handler"];
    7c [label="T7c auxiliary drains deliver"];
    7f [label="T7f source contracts left red by 7a, 7b, 7d"];
    7  [label="T7 open NVFP4 direct route"];
    8  [label="T8 census + gap tasks (lead)"];
    9  [label="T9 Stage 1 gates (lead)"];
    10 [label="T10 profile runner"];
    10b [label="T10b gates use the lock library"];
    11 [label="T11 sched census parser"];
    12 [label="T12 profile runs (lead)"];
    13 [label="T13 profile document"];
    14 [label="T14 baseline rows"];
    15 [label="T15 CPU expert rate measure"];
    16 [label="T16 rate table row"];
    17 [label="T17 Stage 3 planning"];
    2 -> 3; 3 -> 4b; 4 -> 4b; 7 -> 4b; 8 -> 5;
    1 -> 7a; 7a -> 7; 7a -> 7d; 7d -> 7b; 3 -> 7; 6 -> 7; 7 -> 8; 6c -> 6d; 6d -> 9; 7c -> 6e;
    6d -> 6f1; 6d -> 6f2; 6f2 -> 6f3; 6f1 -> 6f4; 6f3 -> 6f4; 6f4 -> 6g; 6d -> 6h; 6f3 -> 6f5; 6f5 -> 6g; 6f3 -> 6f6;
    6f3 -> 6f7; 6f7 -> 6f4; 6f7 -> 6f8; 6f7 -> 6f9;
    8 -> 9; 6 -> 9; 6b -> 9; 4b -> 9; 5 -> 9; 7b -> 7c; 7c -> 9; 7c -> 7f; 7f -> 9;
    9 -> 12; 10 -> 10b; 10b -> 12; 11 -> 12;
    12 -> 13; 12 -> 14; 9 -> 15; 15 -> 16;
    13 -> 17; 14 -> 17; 16 -> 17;
}
```

### File Ownership Map

| File/Directory | Tasks | Conflict Risk |
|----------------|-------|---------------|
| `src/llama-load-measure.h` | 2, 3 | Sequential (Track A) |
| `src/llama-model.cpp` | 2, 3, 5, 4b | Sequential (Track A) |
| `src/llama-context.cpp` | 3 | None |
| `tests/test-load-measure-guards.cpp` | 2, 3, 5 | Sequential (Track A) |
| `tests/test-sycl-load-measure-source.py`, `tests/test-sycl-kv-before-experts-source.py` | 2 | None |
| `scripts/sycl-canonical-gates.sh`, `tests/test-sycl-canonical-gates-script.sh` | 6, 6b | Sequential (both merged) |
| `docs/backend/gpt-oss-testing.md` | 6b | None |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | 6d (one predicate near `:99182`, disjoint from Track D's regions; merged by the lead between Track D merges), 7a, then 7d, then 7 and 7b, then 7c, then 4b, then gap tasks from 8 | Lead orders the merges; 7 and 7b touch disjoint regions and may overlap in time, each merge is followed by a build |
| `ggml/src/ggml-sycl/unified-cache.cpp` | 7a, 7b, 7c, 4b | Sequential (lead orders them) |
| `ggml/src/ggml-sycl/common.cpp`, `common.hpp`, `async-failure.hpp` | 7a, 7b, 7c (`common.cpp` only) | Sequential (Track D) |
| `ggml/src/ggml-sycl/device-pool.hpp`, `layer-streaming.cpp`, `l2-prefetch.hpp`, `dense-scheduler.cpp`, `tests/test-sycl-async-drain-source.py` | 7c | None |
| `ggml/src/ggml-sycl/tests/test-q1-nvfp4-admitted-device.cpp` | 7a, then 7d | Sequential (Track D) |
| `ggml/src/ggml-sycl/zone-sizing.{hpp,cpp}`, `tests/test-zone-sizing.cpp` | 4b | None |
| `ggml/src/ggml-sycl/tsembd.cpp`, `pad_reflect_1d.cpp`, `gated_delta_net.cpp`, `fattn.cpp` | 6f-1 | None (no other task of this plan touches them) |
| `ggml/src/ggml-sycl/binbcast.cpp`, `binbcast.hpp`, `tests/test-sycl-op-support-predicates.py` | 6f-2 | None |
| `ggml/src/ggml-sycl/ggml-sycl.cpp`, the `supports_op` switch, the MoE prompt staging aborts and the f16 dequant arm | 6f-2, then 6f-3 | Disjoint from Track D's regions; the lead orders the merges and builds after each |
| `ggml/src/ggml-sycl/moe-resolved-batch.hpp` | gap tasks from 8 | Sequential |
| `scripts/sycl-inkling-profile.sh`, `tests/test-sycl-inkling-profile-script.sh` | 10 | None |
| `scripts/sycl-lock.sh`, `tests/test-sycl-lock.sh` | 10 (creates), 10b (reads) | Sequential (Track B) |
| `scripts/sycl-moe-exec-gate.sh`, `scripts/sycl-qwen35-ppl-gate.sh`, their stub tests, `docs/backend/sycl-host-safety.md`, `CLAUDE.md` | 10b | None |
| `scripts/sycl-sched-census.py` | 11 | None |
| `ggml/src/ggml-sycl/kv-room-cost.hpp`, `ggml/src/ggml-sycl/tests/test-kv-room-cost.cpp` | 16 | None |
| `docs/backend/inkling2-profile.md`, `docs/backend/data/inkling2/` | 1, 8, 12, 13 | Lead writes data, T13 writes prose |
| `docs/backend/sycl-perf-baselines.md` | 14 | None |
| this plan and the two specification files beside it | 4, 8, 17 | Lead only |

---

# Stage 1 — Enable

### Task 1: Run the existing NVFP4 route oracle on the B70 and the B50

**Track:** L (lead; GPU)
**Depends on:** None
**File scope:**
- Create: `docs/backend/data/inkling2/t1-oracle-b70.txt`, `docs/backend/data/inkling2/t1-oracle-b50.txt`
- Create: `docs/backend/data/inkling2/blockers-2026-11-21/` (copies of the scratch evidence)

**Description:** The owner ruling on the NVFP4 direct route says it opens when B70 validation passes. The validation
binary exists and has never been recorded as passing on this driver. Run it once per card and commit the output, so
Task 7 opens the route on evidence. Also move the blocker evidence out of scratch, which does not survive cleanup.

**Acceptance Criteria:**
- [ ] `t1-oracle-b70.txt` ends with `Q1/NVFP4 scoped production-route lifecycle: PASS` and contains no `SKIP[`.
- [ ] `t1-oracle-b50.txt` holds the B50 run's full output and its exit code on the last line.
- [ ] `journalctl -k --since "30 min ago" --no-pager | grep -ciE 'GT reset|guc_id|GPU hang|CAT error'` prints `0`.
- [ ] The blocker logs (`b70-load.err`, `b70-c8k.err`, `b50-c8k.err`, `b70-census2.err`, `cpu-ref.out`, `cpu.txt`,
      `census2.txt`, the `.done` files) are committed under `docs/backend/data/inkling2/blockers-2026-11-21/`, copied
      from `/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/`.
- [ ] That directory's `prompt400.txt` (1,208 tokens) is committed as `docs/backend/data/inkling2/prompt-1208.txt`.

**Implementation Guide:**

```bash
cd <integration worktree> && source /opt/intel/oneapi/setvars.sh --force
./scripts/sycl-build.sh test-sycl-q1-nvfp4-admitted-device        # own worktree: no BUILD.lock
mkdir /Apps/llama.cpp/GPU.lock && echo "inkling T1 pid=$$" > /Apps/llama.cpp/GPU.lock/holder
grep -E '^(MemAvailable|Shmem):' /proc/meminfo                     # wait for Shmem < 30 GB
# B70: the registration pins level_zero:0 and sets the op timeout
ctest --test-dir build -R '^sycl-q1-nvfp4-admitted-device$' -V > docs/backend/data/inkling2/t1-oracle-b70.txt 2>&1
sleep 12; grep -E '^(MemAvailable|Shmem):' /proc/meminfo
# B50: the binary, once, selector pinned by hand
ONEAPI_DEVICE_SELECTOR=level_zero:1 GGML_SYCL_OP_TIMEOUT_MS=110000 timeout 120 \
  ./build/bin/test-sycl-q1-nvfp4-admitted-device > docs/backend/data/inkling2/t1-oracle-b50.txt 2>&1; \
  echo "rc=$?" >> docs/backend/data/inkling2/t1-oracle-b50.txt
sleep 12; rm -f /Apps/llama.cpp/GPU.lock/holder; rmdir /Apps/llama.cpp/GPU.lock
```

Expected: B70 `1/1 Test #N: sycl-q1-nvfp4-admitted-device ... Passed`; B50 `rc=0`.

**If the B70 run fails or skips:** stop. The failure text names the case and the stage (`candidate`, `admit`,
`submit`, `executed`). That failure is the first Stage 1 defect: the lead writes it up as Task 7a to the Task Detail
Standard and the route stays closed until it passes. Do not open the route on a failing oracle.

**Commit:** `git add docs/backend/data/inkling2 && git commit -m "docs: Inkling-2-Mini blocker evidence and the NVFP4 route oracle runs" -- docs/backend/data/inkling2`

**Gotchas:**
- The target only exists with `BUILD_TESTING=ON` and `GGML_BACKEND_DL=OFF` (both true in the integration build).
- The oracle's seventh case injects an asynchronous failure. It must end like the other six, with the process alive.
  A `terminate called` in the log is the defect the result below records, not part of the test's design.
- 77 is a skip, not a pass. `SKIP[off-primary]` on a pinned card is a regression to read (llama.cpp-n8da).

**Result (2026-11-21, driver 26.44, integration build of `0118d99df`): RED, at an old defect, not at the kernels.**
- B70 (ctest, rc 8) and B50 (binary, rc 134), one run each: the four graph-churn oracle comparisons (Q1_0, NVFP4 at 1
  and 3 rows) and the two injected synchronous failures complete. The seventh case,
  `injected_async_terminal_failure_case`, ends the process: `Default async_handler caught exceptions: injected
  Q1/NVFP4 asynchronous terminal failure`, then `std::terminate`.
- Cause: no queue the backend builds carries an `async_handler` (llama.cpp-kjoc, open since 2026-10-10). The SYCL
  runtime's default handler terminates. This is not specific to NVFP4: any asynchronous error on any model ends the
  process the same way.
- Consequence: the route stays closed (`k_moe_mmid_direct_route_validated = false`) until the oracle passes. Tasks 7a
  and 7b fix the defect; Task 7 opens the route on the oracle run that Task 7a records.
- Kernel log clean after both runs, Shmem about 7 GB, no VRAM tenant left.
- Evidence: `docs/backend/data/inkling2/t1-oracle-b70.txt`, `t1-oracle-b50.txt`, `blockers-2026-11-21/` (commit
  `fa0785d1d`).

---

### Task 2: The load's three measures run at the context the caller requested

**Track:** A
**Depends on:** None
**File scope:**
- Modify: `src/llama-load-measure.h:200-218` (new helper beside `llama_load_measure_n_ctx`)
- Modify: `src/llama-model.cpp:2945-2954`, `:2975`, `:2986-2993`, `:3168-3169`
- Modify: `tests/test-load-measure-guards.cpp:316-322` and `main()` at `:1064`
- Modify: `tests/test-sycl-load-measure-source.py` (the pinned call arguments, about line 436)
- Modify: `tests/test-sycl-kv-before-experts-source.py:327-331` (docstring of `claim_envelope_keeps_no_context`)

**Description:** `llama_model_params::n_ctx_hint` already carries the caller's `-c` into the load and is used for the
KV room. The probe, admitted and late measures ignore it and measure at `n_ctx_train` (the gap named fkpg (a)). For a
model trained at 1,048,576 tokens that measure is 150 GiB. This task feeds the same resolved hint to the three
measures. The placement envelope is not touched: the planning shape keeps its own values.

**Behaviour, exactly:** the measures run at `llama_n_ctx_hint_resolve(hint, n_ctx_train).n_ctx_context`. A named
`-c 8192` measures at 8192. `-c 8000` measures at 8192 (padded like the real context). No `-c`
(`LLAMA_N_CTX_HINT_DEFAULT`) measures at the padded training context, as today. Hint 0 (a caller that asked for no
room) yields 0, which `llama_load_measure_n_ctx` turns into the training context, as today.

**Acceptance Criteria:**
- [ ] `llama_load_measure_request_n_ctx` exists and the five checks below pass.
- [ ] All three call sites in `src/llama-model.cpp` pass the same local `load_measure_n_ctx`.
- [ ] `test-sycl-load-measure-source` and `test-sycl-kv-before-experts-source` pass, and the first has a mutant that
      fails when a call site goes back to the envelope's `n_ctx`.
- [ ] No text in `src/` or `docs/` still says the caller's `-c` does not reach the load-time measures.

**Implementation Guide:**

1. **Test (RED)** — in `tests/test-load-measure-guards.cpp`, after `test_measure_n_ctx()`:

```cpp
static void test_measure_request_n_ctx() {
    CHECK(llama_load_measure_request_n_ctx(8192, 1048576) == 8192, "a named context was not kept");
    CHECK(llama_load_measure_request_n_ctx(8000, 1048576) == 8192, "the request is not padded like the context");
    CHECK(llama_load_measure_request_n_ctx(LLAMA_N_CTX_HINT_DEFAULT, 1048576) == 1048576,
          "no -c did not resolve to the training context");
    CHECK(llama_load_measure_request_n_ctx(0, 1048576) == 0, "hint 0 (no request) did not stay 0");
    CHECK(llama_load_measure_n_ctx(llama_load_measure_request_n_ctx(0, 262144), 262144) == 262144,
          "hint 0 does not measure at the training context");
}
```

Add `test_measure_request_n_ctx();` after `test_measure_n_ctx();` in `main()`.
Run: `./scripts/sycl-build.sh test-load-measure-guards` — Expected: compile error, `llama_load_measure_request_n_ctx`
was not declared.

2. **Implement (GREEN)** — in `src/llama-load-measure.h`, add `#include "llama-n-ctx-hint.h"` with the other project
includes and, directly after `llama_load_measure_n_ctx`:

```cpp
// The n_ctx the load's three measures are asked for: the context the caller requested from the load (the hint,
// resolved and padded once by llama_n_ctx_hint_resolve, so the measure and the KV room read one value), or 0 when the
// caller requested none, which llama_load_measure_n_ctx turns into the training context.
inline uint32_t llama_load_measure_request_n_ctx(uint32_t n_ctx_hint, uint32_t n_ctx_train) {
    return llama_n_ctx_hint_resolve(n_ctx_hint, n_ctx_train).n_ctx_context;
}
```

In `src/llama-model.cpp`, inside `if (sycl_model_backend) {` at `:2944`, before `probe_weights`:

```cpp
        const uint32_t load_measure_n_ctx = llama_load_measure_request_n_ctx(get_n_ctx_hint(), hparams.n_ctx_train);
```

Replace `llama_model_sycl_make_placement_envelope().n_ctx` with `load_measure_n_ctx` in the
`llama_load_probe_bound(` call (`:2953`) and the `llama_load_admitted_check(` call (`:2975`). At the late check
(`:3168`, a second `if (sycl_model_backend) {` block in the same function) declare the same `const uint32_t
load_measure_n_ctx = ...` line again at the top of that block and pass it to `llama_load_late_check(`.

Rewrite the comment at `:2945-2949` so its third sentence reads: "It is measured at the context the caller requested
from the load (the n_ctx hint; the training context when none was named, padded to 256 under the default hint) and
ubatch 512: the caller's -ub does not reach the measures (fkpg (a))." In the WARN at `:2988` replace `the caller's -c and -ub are not transported (fkpg)`
with `n_ctx is the load's requested context, the caller's -ub is not transported to the measure (fkpg)`. In
`src/llama-load-measure.h:212` replace the last sentence of the comment with "The caller's -ub does not reach the
measures (fkpg); its -c does, as the hint."

**Corrected 2026-11-21 (review of this task).** The first version of this paragraph said the caller's `-ub` "does not
reach the load". That is false: `common/common.cpp:1759-1764` sets `mparams.n_ubatch_hint` from `-ub`, and the load
uses it to place the prompt-processing MoE ring. Only the three measures ignore `-ub` and run at ubatch 512. Every
comment and document the task touches says so.

**Consequence found in review, checked in Task 9.** `llama-bench` passes `n_ctx_hint = n_prompt + n_gen + n_depth`
(`tools/llama-bench/llama-bench.cpp:1224`, `:1242`). With this task the measures follow that hint, so every bench's
load changes for every model: the measured compute term drops from the training context to the bench's own (640 for
`-p 512 -n 128`). The token gates pass no `-c` and do not exercise the change. `equal_mparams` does not compare the
hint, so a model reused for a later, larger bench instance keeps the smaller measure; the excess takes the KV zone,
then raw device memory outside the arena (open finding llama.cpp-nkr8).

Run: `./scripts/sycl-build.sh test-load-measure-guards && ctest --test-dir build -R '^test-load-measure-guards$' --output-on-failure`
Expected: `100% tests passed`.

3. **Source contracts** — in `tests/test-sycl-load-measure-source.py` change the pinned argument text (about line 436)

```python
    args = z("llama_model_sycl_make_placement_envelope().n_ctx, sycl_model_loading_guard.txn,")
```

to

```python
    args = z("load_measure_n_ctx, sycl_model_loading_guard.txn,")
```

List every other pin of the old text and update each the same way:
`cat tests/test-sycl-load-measure-source.py | grep -n 'make_placement_envelope().n_ctx\|not transported'`.
Add beside the existing mutant tests:

```python
def test_mutant_measure_rides_the_envelope_again_fails():
    """A measure fed the envelope's n_ctx (0, the training context) instead of the load's requested context."""
    assert not wiring_ok(MODEL.replace(z("load_measure_n_ctx, sycl_model_loading_guard.txn,"),
                                       z("llama_model_sycl_make_placement_envelope().n_ctx, "
                                         "sycl_model_loading_guard.txn,"), 1))
```

Use the name of the claim function that contains the `args =` line in place of `wiring_ok`, and the module's own
constant for the `llama-model.cpp` text in place of `MODEL` (both are visible in the lines around 420-440).
In `tests/test-sycl-kv-before-experts-source.py:328-329` change the docstring to: "The envelope still carries n_ctx
0, so the planning shape keeps n_ctx_train and 512; the probe, admitted and late measures read the resolved hint
(llama_load_measure_request_n_ctx)." The claim's code does not change.

Run: `ctest --test-dir build -R '^test-sycl-(load-measure|kv-before-experts)-source$' --output-on-failure`
Expected: both pass.

4. **Prose** — find every remaining statement: run this from the repo root and fix each hit that claims `-c` does not
reach the measures (leave statements about `-ub`):

```bash
python3 - <<'EOF'
import os, re
for root in ("docs", "src", ".claude/rules", "CLAUDE.md", "AGENTS.md"):
    paths = [root] if os.path.isfile(root) else [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs]
    for p in sorted(paths):
        for i, line in enumerate(open(p, errors="replace"), 1):
            if re.search(r"fkpg|n_ctx_train and (ubatch )?512|not transported", line):
                print(f"{p}:{i}:{line.rstrip()[:160]}")
EOF
```

**Commit:**

```bash
git commit -m "llama: the load-time measures run at the context the caller requested (fkpg (a), n_ctx half)" -- \
  src/llama-load-measure.h src/llama-model.cpp tests/test-load-measure-guards.cpp \
  tests/test-sycl-load-measure-source.py tests/test-sycl-kv-before-experts-source.py docs
```

**Gotchas:**
- Do not edit `llama_model_sycl_make_placement_envelope()`: `claim_envelope_keeps_no_context` pins `envelope.n_ctx = 0`
  and the plan builders at `src/llama-model.cpp:741` and `:797` read it for the planning shape.
- `test-sycl-load-measure-source` normalises whitespace (`z(...)`); keep the argument on the call exactly
  `load_measure_n_ctx, sycl_model_loading_guard.txn,`.
- A context later created larger than the hint is not this task: the late check and the runtime transaction already
  own that case. Do not add a clamp.
- This changes the probe term of every model loaded with `-c`. The lead compares the `[LOAD-PLAN] compute slot` line
  of the GPT-OSS B50 gate before and after in Task 9 (the gate passes no `-c`, so its line must be unchanged).

---

### Task 3: A compute term larger than its device is refused by name, before anything is reserved

**Track:** A
**Depends on:** Task 2 (same files)
**File scope:**
- Modify: `src/llama-load-measure.h` (after `struct llama_load_probe_reservations`, about `:441`)
- Modify: `src/llama-context.cpp:4335-4360` (`llama_load_probe_bound`)
- Modify: `tests/test-load-measure-guards.cpp`

**Description:** With no `-c`, Inkling's measured compute term is 150 GiB on a 32 GiB card. Today the backend accepts
the reservation and aborts later while sizing zones. `llama_load_probe_bound` already has a refusal path
(`out.refusal`, thrown as `std::runtime_error` at `src/llama-model.cpp:2961`). This task uses it: a term larger than
the device's total memory can never be funded, so the load is refused with the numbers and the remedy. Nothing is
shrunk and no fallback context is chosen.

**Acceptance Criteria:**
- [ ] A measured device whose `total` exceeds that device's total memory yields a non-empty refusal that contains
      `load refused`, the n_ctx, the device index, the term in MiB and the device total in MiB.
- [ ] A term that fits, a host-tier entry, and a device with unknown capacity (not listed, or total 0) yield no refusal.
- [ ] `llama_load_probe_bound`'s signature is unchanged (it is pinned by `test-sycl-load-measure-source`).
- [ ] No reservation proc is called for a refused load.

**Implementation Guide:**

1. **Test (RED)** — `tests/test-load-measure-guards.cpp`:

```cpp
static void test_probe_unfundable_text() {
    const size_t mib = 1024 * 1024;
    llama_load_measure_device big;
    big.device      = 0;
    big.chunk_bytes = { 1024 * mib, 2048 * mib, 49152 * mib, 49152 * mib, 49152 * mib };
    big.total       = 150528 * mib;
    llama_load_measure_device host;
    host.host  = true;
    host.total = 900000 * mib;
    const std::vector<llama_load_device_capacity> caps = { { 0, 32656ull * mib }, { 1, 16304ull * mib } };

    const std::string refused = llama_load_probe_unfundable_text({ host, big }, caps, 1048576);
    CHECK(refused.find("load refused") != std::string::npos, "no refusal for a 150 GiB term on a 32 GiB device");
    CHECK(refused.find("n_ctx 1048576") != std::string::npos, "the refusal does not name the context");
    CHECK(refused.find("device 0") != std::string::npos, "the refusal does not name the device");
    CHECK(refused.find("150528.0 MiB") != std::string::npos, "the refusal does not name the term");
    CHECK(refused.find("32656.0 MiB") != std::string::npos, "the refusal does not name the device total");
    CHECK(refused.find("-c") != std::string::npos, "the refusal does not name the remedy");

    llama_load_measure_device fits = big;
    fits.total = 1052 * mib;
    CHECK(llama_load_probe_unfundable_text({ fits }, caps, 8192).empty(), "a term that fits was refused");
    CHECK(llama_load_probe_unfundable_text({ host }, caps, 1048576).empty(), "the host tier was judged");
    llama_load_measure_device unknown = big;
    unknown.device = 7;
    CHECK(llama_load_probe_unfundable_text({ unknown }, caps, 1048576).empty(), "an unknown device was refused");
    CHECK(llama_load_probe_unfundable_text({ big }, { { 0, 0 } }, 1048576).empty(), "a zero capacity was trusted");
}
```

Add the call in `main()`. Run the build: Expected compile error (`llama_load_device_capacity` not declared).

2. **Implement (GREEN)** — `src/llama-load-measure.h`, after `llama_load_probe_reserve`:

```cpp
// One SYCL device's total memory, by the post-selector device index the measure reports.
struct llama_load_device_capacity {
    int32_t  device;
    uint64_t total_bytes;  // 0 = unknown: the device is not judged
};

// A measured compute term larger than its device's total memory can never be reserved, whatever the placement: the
// load is refused by this text before any reservation. Empty when every device can hold its term or cannot be judged.
// A term below the total can still be more than the zones can give; the backend's zone sizing answers that.
inline std::string llama_load_probe_unfundable_text(const std::vector<llama_load_measure_device> &  devices,
                                                    const std::vector<llama_load_device_capacity> & capacities,
                                                    uint32_t                                        n_ctx) {
    const double mib = 1024.0 * 1024.0;
    for (const llama_load_measure_device & d : devices) {
        if (d.host) {
            continue;
        }
        for (const llama_load_device_capacity & c : capacities) {
            if (c.device != d.device || c.total_bytes == 0 || d.total <= c.total_bytes) {
                continue;
            }
            char text[512];
            snprintf(text, sizeof(text),
                     "load refused: the compute buffer measured at n_ctx %u needs %.1f MiB on SYCL device %d, and "
                     "that device has %.1f MiB in total; request a context that fits with -c (with no -c the context "
                     "is the model's training context)",
                     n_ctx, d.total / mib, (int) d.device, c.total_bytes / mib);
            return text;
        }
    }
    return {};
}
```

(`<cstdio>` and `<string>` are already included by this header; add them if the compiler says otherwise.)

`src/llama-context.cpp`, in `llama_load_probe_bound`, replace the block from `out.devices  = measured.devices;` to the
`llama_load_probe_reserve` call with:

```cpp
    const uint32_t measured_n_ctx = llama_load_measure_n_ctx(n_ctx, model.hparams.n_ctx_train);
    // a term no placement can fund is the load's refusal, by name, before anything is reserved
    std::vector<llama_load_device_capacity> capacities;
    int                                     sycl_ordinal = 0;
    for (const auto & d : model.devices) {
        if (!llama_context_dev_is_sycl(d.dev)) {
            continue;
        }
        size_t free_bytes  = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(d.dev, &free_bytes, &total_bytes);
        capacities.push_back(
            { (int32_t) llama_context_sycl_device_index(d.dev, sycl_ordinal++), (uint64_t) total_bytes });
    }
    out.refusal = llama_load_probe_unfundable_text(measured.devices, capacities, measured_n_ctx);
    if (!out.refusal.empty()) {
        return out;
    }
    out.devices  = measured.devices;
    out.kv       = measured.kv;
    out.measured = true;

    // each SYCL device's state term, then its compute term; a declined device's compute buffer stays unplanned
    llama_load_probe_reservations reserved = llama_load_probe_reserve(procs, txn, measured.devices, measured_n_ctx);
```

Run: `./scripts/sycl-build.sh test-load-measure-guards && ctest --test-dir build -R '^test-load-measure-guards$' --output-on-failure`
then `ctest --test-dir build -R '^test-sycl-load-measure-source$' --output-on-failure`. Expected: both pass. If the
source contract pins the order `out.devices ... measured_n_ctx`, update its pinned text to the new order and say so in
the commit message.

**Commit:** `git commit -m "llama: refuse a load whose compute term exceeds its device, by name (Inkling at the 1M default context)" -- src/llama-load-measure.h src/llama-context.cpp tests/test-load-measure-guards.cpp tests/test-sycl-load-measure-source.py`

**Gotchas:**
- `llama_context_sycl_device_index` is `static` in `src/llama-context.cpp:186`; `llama_load_probe_bound` is in the same
  file, below it. Do not move either.
- The comparison is against the device's total, not its free memory: free memory is stale-low after a destroy
  (memory: driver-free-memory-is-stale-low-after-a-destroy) and would refuse valid loads.
- The lead verifies the real message in Task 9; do not run the model.

---

### Task 4: Spike — can the zone-sizing abort become a refusal? (llama.cpp-ouur, Inkling's middle case)

**Track:** L (lead; read-only, no GPU)
**Depends on:** None
**File scope:** this plan (append Task 4b)

**Description:** Task 3 covers a term larger than the whole card. A term that is smaller than the card but larger than
what is left beside the weights (for Inkling on the B70, roughly `-c 131072`: 18 GiB of position bias beside 22.8 GB
of weights) still reaches `GGML_ABORT("[SYCL-PLAN] failed to size VRAM arena zones from tensor inventory")` at
`ggml/src/ggml-sycl/ggml-sycl.cpp:17627`. The comment there names the fix as llama.cpp-ouur. The lead reads the call
chain from `llama_model_sycl_set_late_inventory` (`src/llama-model.cpp:2965`) to
`compute_and_store_plan_for_inventory` and `unified_cache_ensure_planned_arena_zones`, and decides how a failed sizing
travels back to `load_tensors` as a refusal.

**Acceptance Criteria:**
- [ ] The plan gains Task 4b, written to the Task Detail Standard (RED test, GREEN code, files, commit), or a recorded
      decision that the abort stays, with the reason and the llama.cpp-ouur ticket updated.
- [ ] The decision states which existing status channel carries the refusal (no new global, no new abort).

**Gotchas:**
- Experts are evicted to the host to make room; the question is what is left when only the weights that must be on the
  device remain. Read how the planner answers that before writing a bound of your own: one fact, one source.
- Another live model's allocations also make sizing fail (the case the comment describes). The refusal text must tell
  the two causes apart.

**Result (2026-11-21): the abort becomes a refusal, through a channel that already exists.** The decision record and
Task 4b are in `docs/plans/2026-11-21-inkling2-task-4b-zone-sizing-refusal.md`. In short:
- The loader already calls `ggml_backend_sycl_stage_inventory_plan`, which already returns a lifecycle result with a
  `GGML_SYCL_LIFECYCLE_PLAN_REJECTED` value. Both abort sites throw a typed exception with the cause's text; the stage
  entry prints it on its `[SYCL-PLAN]` ERROR line and answers `PLAN_REJECTED`; the loader names the rejection.
- Lead ruling: no new entry across the backend's dlopen boundary and no thread-local carries the text to the loader.
  The backend's ERROR line is where the cause is stated.
- **This task's premise was wrong.** Inkling at `-c 131072` on the B70 does not reach the abort: zone sizing never
  looks at weights, and an 18.5 GiB RUNTIME zone fits under the B70's 29,472 MiB per-allocation cap. The abort is
  reachable when a RUNTIME zone exceeds the cap or the arena budget (for Inkling on the B70, above roughly 205k tokens:
  a linear estimate, not measured), or when live allocations block a rebuild (llama.cpp-ouur, llama.cpp-pgay). Task 9
  runs `-c 131072` once to see what the planner does with it.

---

### Task 4b: A load whose arena zones cannot be sized is refused by name, not aborted (llama.cpp-ouur)

**Track:** A
**Depends on:** Task 4 (the decision); Tasks 2 and 3 (same `src/llama-model.cpp`); Task 7 (same `ggml-sycl.cpp`)
**Full specification:** `docs/plans/2026-11-21-inkling2-task-4b-zone-sizing-refusal.md` (files, RED, GREEN, commands,
commit, gotchas). Its line numbers are at master `1dcdf49b1`; find each site by its text.

**Done when:** `ggml-sycl.cpp` holds no `GGML_ABORT("[SYCL-PLAN] failed to size VRAM arena zones`; the new source
contract and `test-zone-sizing` Case 34 pass; and the lead's one B50 run
(`GGML_SYCL_RUNTIME_ARENA_MB=40000 ONEAPI_DEVICE_SELECTOR=level_zero:1 timeout 120 ./build/bin/llama-completion -m
/models/mistral-7b-v0.1.Q4_0.gguf -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0`) exits non-zero with `load refused:
SYCL device 0 cannot size its arena zones`, names the device's capacity as the cause, and prints no abort line.

---

### Task 5: The loader's expert-name check knows the fused gate+up tensor

**Track:** A
**Depends on:** Task 3 (same test file); Task 8 (HELD until the census, see below)
**File scope:**
- Create: `src/llama-sycl-expert-names.h`
- Modify: `src/llama-model.cpp:248-254` and its include list
- Modify: `tests/test-load-measure-guards.cpp`

**Description:** `llama_model_sycl_is_moe_expert_weight` (`src/llama-model.cpp:248`) matches `ffn_gate_exps`,
`ffn_up_exps` and `ffn_down_exps`. Inkling's fused tensor is named `ffn_gate_up_exps`, which contains none of those
substrings, so the prompt-scratch sizing loop at `:476-485` never sees its dimensions (K 2304, N 2304) and sizes from
`ffn_down_exps` alone (N 1152). The backend's own classifiers already know the fused name
(`ggml/src/ggml-sycl/ggml-sycl.cpp:7131`). This task makes the loader agree and puts the name test where a unit test
can reach it.

**LANDED WITH TASK 21 (2026-11-24).** Task 21 gives fused NVFP4 prompt nodes the executor that uses the ring, the
second branch of the decision rule below, so this change lands with it: ported by hand from `98c3d4bc2` onto
`task/inkling2-t21`, with the four Minor findings settled (see Task 21's step 1 record).

**HELD 2026-11-21 (lead ruling after quality review). Implemented on `task/inkling2-t5` (`98c3d4bc2`), reviewed, NOT
merged.** The code does what this task says. The task's premise is not established, and two statements in it are
wrong:
- **What the loop sizes.** The maxima feed the prompt-processing MoE oneDNN scratch ring in the RUNTIME zone
  (`src/llama-model.cpp:473-550`, published at `ggml-sycl.cpp:17291-17342`). For Inkling the ring is already planned
  from `ffn_down_exps` alone: 892.1 MB (weight slot 172.1, activation 144.0, output 576.0;
  `blockers-2026-11-21/b70-load.err`). `ffn_down_exps` is `{n_ff_exp, n_embd}`, so it gave K 1152 and N 2304, not
  "N 1152" as the description says. With the fused tensor seen, K becomes 2304 and the weight slot doubles: the
  activation slot and the weight slot each double, about +316 MB per card.
- **Who consumes it.** The ring's executor (`try_pp_onednn_f16_batched`, `ggml-sycl.cpp:90653`) sizes from the tensor
  it is dispatched, so the larger plan is exactly right IF that executor runs on a fused tensor. Whether it does is
  not settled by the code: its claim predicate accepts only the gate, up and down roles (`moe_classify_tensor`
  returns UNKNOWN for the fused name), and the one log line we have for Inkling's prompt path says
  `[MOE-PROMPT-CANONICAL] tensor=blk.0.ffn_gate_up_exps.weight published=0 kind=-1`. If no executor consumes the ring
  for a fused NVFP4 tensor, the growth reserves VRAM that nothing uses, on a card (the B50) where every MB displaces
  an expert. The same question applies to the 892 MB planned today.
- **"No other model's sizing changes" is false.** `create_tensor_gate_up_exps` (`src/llama-model.cpp:5236-5250`) tries
  the fused tensor first for about fourteen architectures (gemma4, qwen3next, qwen35moe, deepseek2 and others). Any
  GGUF that stores its experts fused gets the larger plan. Files with separate gate and up tensors are unchanged.

**Decision rule, applied when Task 8's census exists:** the plan for the ring follows what its executor serves. If
the census shows the executor meeting fused tensors (a `refusing unplanned PP MoE oneDNN batched scratch` WARN with
`required=` above `planned_cap=`, or an executor line naming `ffn_gate_up_exps`), this branch is merged with a
reason-comment at the sizing loop and a corrected commit message. If a gap task gives fused NVFP4 prompt rows an
executor that uses the ring, this change lands with that task. If nothing uses the ring for Inkling, this branch is
not merged, and the gap task is the opposite one: stop planning a ring that no executor of the loaded layout can use.
The four Minor review findings (the header comment's claim about `.bias` dimensions, calling the helper directly
instead of through a `static` wrapper, a negative test for `ffn_norm_exps`, and the grovemoe `*_chexps` names the
backend's classifiers know and the loader does not) are fixed in whichever commit lands.

**Acceptance Criteria:**
- [ ] `blk.3.ffn_gate_up_exps.weight` is an expert weight; `blk.3.ffn_gate_inp.weight` is not; the three existing
      names still are; `nullptr` is not.
- [ ] Every name the old function matched still matches (no suffix rule is added), so no other model's sizing changes.
- [ ] `src/llama-model.cpp` has no second copy of the name list.

**Implementation Guide:**

1. **Test (RED)** — `tests/test-load-measure-guards.cpp`, add `#include "../src/llama-sycl-expert-names.h"` and:

```cpp
static void test_sycl_expert_weight_names() {
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_up_exps.weight"), "the fused gate+up tensor is missed");
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_exps.weight"), "ffn_gate_exps is missed");
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_up_exps.weight"), "ffn_up_exps is missed");
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_down_exps.weight"), "ffn_down_exps is missed");
    CHECK(llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_exps.bias"), "a name the old check matched is lost");
    CHECK(!llama_sycl_is_moe_expert_weight_name("blk.3.ffn_gate_inp.weight"), "the router is not an expert weight");
    CHECK(!llama_sycl_is_moe_expert_weight_name(nullptr), "a null name matched");
}
```

Run the build. Expected: `llama-sycl-expert-names.h: No such file or directory`.

2. **Implement (GREEN)** — `src/llama-sycl-expert-names.h`:

```cpp
#pragma once

#include <cstring>

// Whether a tensor belongs to a routed-expert family, by the names the model loaders create: the separate gate, up
// and down tensors and the fused gate+up tensor. It matches by substring, as the check it replaces did, so a
// family's ".bias" and ".scale" match too; their dimensions never exceed the weight's, which is all the caller reads.
static inline bool llama_sycl_is_moe_expert_weight_name(const char * name) {
    if (name == nullptr) {
        return false;
    }
    static const char * kinds[] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps" };
    for (const char * kind : kinds) {
        if (std::strstr(name, kind) != nullptr) {
            return true;
        }
    }
    return false;
}
```

In `src/llama-model.cpp` include the header and replace the body of `llama_model_sycl_is_moe_expert_weight` with
`return llama_sycl_is_moe_expert_weight_name(tensor.name);`.

Run: `./scripts/sycl-build.sh test-load-measure-guards llama && ctest --test-dir build -R '^test-load-measure-guards$' --output-on-failure`
Expected: pass.

**Commit:** `git commit -m "llama: the SYCL loader's expert-name check knows ffn_gate_up_exps" -- src/llama-sycl-expert-names.h src/llama-model.cpp tests/test-load-measure-guards.cpp`

**Gotchas:**
- Do not add a `.weight` suffix rule or a `.scale` exclusion: the old check matched a family's `.bias` tensors (GPT-OSS
  has them) and this task must not change what any existing model's sizing loop sees.
- The scratch sizing that grows is planned VRAM for Inkling only. The lead reads Inkling's `[LOAD-PLAN]` lines before
  and after, and confirms the GPT-OSS B50 gate's `[LOAD-PLAN]` line is unchanged (Task 9).

---

### Task 6: An `inkling` gate in `scripts/sycl-canonical-gates.sh`

**Track:** B
**Depends on:** None
**File scope:**
- Modify: `scripts/sycl-canonical-gates.sh` (`:11`, `:65-80`, `:107-112`, `:203-205`, `:243-246`, after `:400`, `:402-406`)
- Modify: `tests/test-sycl-canonical-gates-script.sh`

**Description:** A token gate for Inkling, scored like the Mistral gate against the CPU reference (`--device none`
printed `1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,`). It names `-c 8192` because the model's default context is its
1,048,576-token training context, which no card here can hold; that is a requested context, not a context shrunk to
fit (the GPT-OSS gate keeps carrying no `-c`). It is not part of `--gate all`: a 22.9 GB model must not ride along
with every pre-commit gate run.

**Acceptance Criteria:**
- [ ] `--gate inkling` runs one `llama-completion` with `-c 8192 -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0`, under
      `timeout 900`, with `GGML_SYCL_MOE_MULTI_GPU=0` in its environment, and no `-ngl`.
- [ ] PASS needs rc 0, a stdout line matching `^ ?1, 2, 3, 4, 5, 6, 7, 8, 9, 10`, and no abort line on stderr.
- [ ] A missing model is `GATE inkling SKIP rc=77`.
- [ ] `--gate all` still runs only mistral and gptoss.
- [ ] The stub test has a PASS, a FAIL (wrong tokens) and a SKIP (no model) case for the new gate, and passes.

**Implementation Guide:**

1. **Test (RED)** — in `tests/test-sycl-canonical-gates-script.sh`, find the Mistral PASS, FAIL and missing-model
cases (`cat tests/test-sycl-canonical-gates-script.sh | grep -n mistral`) and add the same three for Inkling. In
`run_gates`, `run_gates_real_oneapi` and `run_gates_fake_setvars` add `SYCL_GATES_INKLING_MODEL="$dir/fake-inkling.gguf" \`
beside the Mistral line, and make `touch_fake_models` create `fake-inkling.gguf`. The three assertions:

```bash
expect_gate "inkling pass"  0  "$out" "$rc" '^GATE inkling PASS rc=0 '
expect_gate "inkling wrong tokens" 1 "$out" "$rc" '^GATE inkling FAIL rc=0 '
expect_gate "inkling no model" 77 "$out" "$rc" '^GATE inkling SKIP rc=77 '
```

Each case builds its fake `llama-completion` with the file's own `write_exec` helper exactly as the Mistral case of
the same kind does, and calls the script with `--gate inkling`. Also assert that the fake binary received
`-c 8192` and never `-ngl` (have the fake write `"$@"` to `$dir/argv` and `grep -q -- '-c 8192' "$dir/argv"`).
Run: `bash tests/test-sycl-canonical-gates-script.sh` — Expected: FAIL, `--gate must be mistral, gptoss, or all`.

2. **Implement (GREEN)** — `scripts/sycl-canonical-gates.sh`:
- Usage lines (`:11`, `:67`, `:77`): `--gate mistral|gptoss|inkling|all`, and one sentence: "inkling is opt-in and is
  not part of all".
- Validation (`:107-112`): accept `inkling`.
- Paths (`:205`): `INKLING_MODEL="${SYCL_GATES_INKLING_MODEL:-/models/Inkling-2-Mini-UD-Q8_K_XL.gguf}"`.
- Binary check (`:243-246`): `inkling) ;;` (it needs `llama-completion`, which every gate already requires).
- After `run_gptoss`:

```bash
# Inkling-2-Mini (inkling2_loop, NVFP4 experts, BF16 dense). Scored against the CPU reference of 2026-11-21
# (--device none printed "1, 2, 3, ... 13,"). The gate names -c 8192: the model's default context is its
# 1,048,576-token training context, which the load refuses by name on these cards. GGML_SYCL_MOE_MULTI_GPU=0 is set
# for every selector, so a two-card run takes the scheduler split and the script never reads the selector.
run_inkling() {
    if [ -n "$NO_DEVICE_REASON" ]; then
        gate_skip inkling "$NO_DEVICE_REASON"
        return
    fi
    if [ ! -f "$INKLING_MODEL" ]; then
        gate_skip inkling "model not found at $INKLING_MODEL"
        return
    fi

    local out="$GATES_OUT_DIR/inkling.out" err="$GATES_OUT_DIR/inkling.err"
    sample_mem "inkling pre"
    local rc=0
    GGML_SYCL_MOE_MULTI_GPU=0 timeout 900 "$BIN_DIR/llama-completion" \
        -m "$INKLING_MODEL" -c 8192 -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0 \
        >"$out" 2>"$err" || rc=$?
    sleep "$SETTLE_SECONDS"
    sample_mem "inkling post"
    gate_verdict inkling "$out" "$err" "$rc" '^ ?1, 2, 3, 4, 5, 6, 7, 8, 9, 10'
}
```

- Dispatch (`:402-406`): add `inkling) run_inkling ;;` and leave `all)` unchanged.

Run: `bash tests/test-sycl-canonical-gates-script.sh` — Expected: every line `PASS:`, exit 0. Then
`ctest --test-dir build -R '^sycl-canonical-gates-script$' --output-on-failure`.

**Commit:** `git commit -m "scripts: an opt-in inkling gate, scored against the CPU reference" -- scripts/sycl-canonical-gates.sh tests/test-sycl-canonical-gates-script.sh`

**Gotchas:**
- `gate_verdict` reads stdout only; the echoed prompt is on stdout too, which is why the regex needs `6, 7, 8, 9, 10`.
- The stub test must never start a real binary: keep `SYCL_GATES_BIN_DIR` pointed at the case directory.
- Do not add the gate to the opt-in ctest `sycl-canonical-gates` (`tests/CMakeLists.txt:1800`): it would load a
  22.9 GB model from a ctest sweep.

---

### Task 6b: The GPT-OSS gate is the documented command (no `-ngl`, no `-c`) — DONE

**Track:** B
**Depends on:** Task 6 (same two files)
**Status:** merged into `feat/inkling2` as `7809ffac8` on 2026-11-21, after spec and quality review.

**Why it exists:** review of Task 6 found that the script's GPT-OSS gate still passed `-ngl 99 -c 4096`. The script
predates the ruling of 2026-10-17 (no gate passes `-ngl`: the unified cache places every weight, and a layer-count
flag is a second source for that fact) and the rule that a gate never shrinks the context. The gate is now exactly
the command in `CLAUDE.md`; a stub case pins its argv; `docs/backend/gpt-oss-testing.md` agrees (`-c 4096` only as the
all-VRAM control arm of an A/B).

**First real runs, 2026-11-21: the gate is red on the B50.** The documented command loses the device in its first
decode. The fault is not from this task or any other task of this plan: Task 6c has the evidence and owns it. This
task only removed the `-c 4096` pin that had kept the fault out of sight.
**Left out on purpose:** the other fork scripts and documents that still mention `-ngl`, and the loader knob itself,
belong to llama.cpp-guwc.

---

### Task 6c: Spike — GPT-OSS 20B at the default context loses the B50 (found 2026-11-21)

**Track:** E (read-only investigation, then the lead's GPU runs). **Depends on:** nothing. **Blocks:** Task 9.
**File scope:** none until the cause is known. The fix tasks are written from this spike's result, to the Task
Detail Standard, before anyone starts them.

**What was seen.** The gate command from `CLAUDE.md` (no `-c`, no `-ngl`, `ONEAPI_DEVICE_SELECTOR=level_zero:1`),
each run on a card that had just passed the Mistral gate with zero kernel fault lines:

| run | tree | flags | result |
|---|---|---|---|
| 22:43 | `00487e5bb` (Task 7a build) | gate | device lost, rc 139 |
| C1 | `00487e5bb` (Task 7a build) | gate + `-c 4096` | **pass**, answer line 1, 0 kernel lines |
| C2 | `1ce4cd442` (no Task 7a) | gate | device lost, rc 139, 6 CAT errors |
| M | `7809ffac8` (product code = master `1dcdf49b1`) | gate + `-lv 4` | device lost, rc 139, 4 CAT errors |

- stderr: `[MEM-HANDLE] event-bound lease wait failed (... UR_RESULT_ERROR_DEVICE_LOST)`, then `[MUL_MAT_ID-FAIL]
  op=MUL_MAT_ID dst=ffn_moe_gate-0 src0=blk.0.ffn_gate_exps.weight ... src1_ne=[2880,1,2,1]` (the 2-token warmup
  batch), then `Exception caught at ... ggml-sycl.cpp, line:93362`, then SIGSEGV with a core.
- kernel: `xe ... Engine memory CAT error [18]: class=ccs ... guc_id=2`, `Timedout job ... in llama-cli`, engine
  resets. A CAT error is a GPU page fault: a kernel touched an address with no mapping.
- The Mistral gate on the same card passes right after each fault, with zero kernel lines.
- Evidence: `inkling/t7a-run1/`, `inkling/t7a-control/`, `inkling/b50-noc/` under
  `/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/`. The verbose log of run M is committed with the fix.

**What is established.**
- It is inherited from `master`. Run M is master's product code. `master` never ran this shape: its canonical gate
  passed `-c 4096` until Task 6b.
- It is a regression. On 2026-10-18, `master` `8b5946b53`, the same shape decoded at 23.5 t/s
  (`docs/backend/sycl-perf-baselines.md` history; all experts on device, 12 layers' KV on the host tier).
- It is not Task 7a, Task 2 or Task 3.
- The shape at the fault (run M, `-lv 4`): weights 11536.5 MiB all on device; the 12 full-context layers' KV on the
  host KV tier and the 12 sliding-window layers' KV on device; 49 scheduler splits; a 148.0 MiB
  `SYCL_CpuActivation` compute buffer. At `-c 4096` all KV is on device.
- The device is lost before layer 0's MoE gate, and the error is reported at the first wait. The faulting kernel
  is something submitted before that wait, not necessarily `MUL_MAT_ID`.

**Cause (found 2026-11-21 by the read-only investigation, checked by the lead in the code).** The SYCL backend
executes graph nodes that do not carry `GGML_TENSOR_FLAG_COMPUTE`.
- Upstream's input embedding is now a 3-way `ggml_build_forward_select` (`src/llama-graph.cpp:2751-2867`, from
  `0bb496dbd`). For a token batch the mixed branch, `GET_ROWS(tok_embd, inp_mixed_tokens)` and a `SET_ROWS`, is
  built and not selected; its inputs are never written (`src/llama-graph.cpp:159`).
- The scheduler keeps the split-input copy of such an input and does not upload it (`ggml-backend.cpp:2536-2539`,
  from `806b3c2be`).
- Every other backend, and upstream's SYCL backend at four sites, skips a node without the flag. The fork's node
  loop came through the merge without that check: `ggml_sycl_is_noop` (`ggml-sycl.cpp:99182`) tests the op only,
  and no line under `ggml/src/ggml-sycl/` reads the flag.
- So the fork gathers token-embedding rows by whatever the copy's memory holds. In the first graph that is fresh
  memory. In the second it is f32 activations read as int32 row ids, about 3 TB out of bounds.
- The kernel's page-fault addresses confirm it: 31 read faults on 6 pages that solve exactly as two rows of the
  Q8_0 token embedding at arena offset 0, with ids 0xC384B8DF and 0x428FD3C1 (f32 -265.44 and 71.91).
- `-c 4096` passes by luck. With no CPU work in the plan the CPU buffer type is `SYCL_Host`, which the device
  accepts, so there is no copy and the kernel reads the zeroed host input in place: row 0.
- The same defect costs every decode of every model three wasted ops, and the unselected `SET_ROWS` is an
  out-of-bounds write when its stale ids are large.
- Ruled out by the addresses: the KV clear, a host-tier KV pointer, a stale replay pointer, the expert table.

**The SIGSEGV.** The catch in `ggml_sycl_mul_mat_id` calls `std::exit(1)` on the compute thread
(`ggml-sycl.cpp:93333-93363`; 31 of the file's 37 `std::exit(1)` calls sit at "Exception caught" sites). Static
destruction then runs while the detached retained-handle drain worker (`mem-handle.cpp:257-365`) still waits on
SYCL events, and the kernel log shows a segfault in `libsycl.so` on another thread. Task 6e.

**Result:** Task 6d fixes the device loss. Task 6e fixes the exit. No further diagnostic GPU run is needed.

**Two defects, not one.** The device loss is the first. The second is the SIGSEGV after the device-lost exception
is caught at `ggml-sycl.cpp:93362`: a lost device must end in an error return or a clean exit, not a core.

**Steps (1 is done; 2 was not needed; 3 is Tasks 6d and 6e below).**
1. Read-only investigation: rank the candidate kernels on the path before layer
   0's MoE gate from the code and the verbose log; read the regression range; find why the catch at `:93362`
   ends in a segfault; name at most one diagnostic GPU run.
2. Lead: that one run, with a Mistral health arm before and after, under `GPU.lock`. A run that passes when the
   hypothesis is right (a disable switch) is preferred over one that prints more and faults.
3. Lead: write the fix tasks here.

**Rules that bound the fix:** the context is not shrunk and the gate keeps no `-c` (rulings 2026-08-31 and
2026-09-27); no GPU kernel reads host memory; an op runs where its data is; a missing kernel for a layout is
written, not routed around.

**Fixed on this branch by Task 6d (merged 2026-11-22 as `8157bf677`):** the gate without `-c` passes on the
B50 with zero kernel fault lines. From that merge on, Tasks 7d, 7b and 7c are accepted on the documented command.
`master` (`313fa14e4`) still has the defect: there the command still faults the card.

---

### Task 6d: The SYCL backend does not execute a node the graph did not ask for

**Track:** E. **Depends on:** Task 6c (done). **Blocks:** Task 9.
**File scope:**
- Modify: `ggml/src/ggml-sycl/ggml-sycl.cpp`: `ggml_sycl_is_noop` (`:99182-99185` at `b429f23e4`), and any node
  walker the audit below finds that dispatches a node without going through it.
- Create: `ggml/src/ggml-sycl/tests/test-select-unselected-branch.cpp`; Modify: `ggml/src/ggml-sycl/CMakeLists.txt`.
- Create: `tests/test-sycl-compute-flag-source.py`; Modify: `tests/CMakeLists.txt`.
- Modify: `docs/backend/sycl-verification-traps.md` (one paragraph: a `-c` pin hid this for a whole sync).

**Description:** one predicate decides what the backend does not run. It gains the flag test, so the main node
loop, prefix detection, suffix dispatch, the recorder's `is_noop` field and `moe_graph_dispatch_direct_node` all
skip a not-computed node. The graph signature already mixes `node->flags` (`:113580`), so a recorded graph is
not replayed for a different selection.

**GREEN (the predicate):**
```cpp
// True for a node that generates no work in this backend. A node without GGML_TENSOR_FLAG_COMPUTE is one the graph
// did not ask for (an unselected branch of ggml_build_forward_select). The scheduler does not upload such a node's
// inputs (ggml-backend.cpp, hv_tensor_requires_copy), so running it reads memory that nobody wrote.
// Used by graph_compute_impl, prefix detection, and suffix dispatch.
static inline bool ggml_sycl_is_noop(const ggml_tensor * node) {
    return (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node) || node->op == GGML_OP_RESHAPE ||
           node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE ||
           node->op == GGML_OP_NONE;
}
```

**Audit (part of the task, reported in the commit message):**
- List every place that submits a kernel, or hands a node to the CPU path, for a node of the caller's graph.
  For each, name the `ggml_sycl_is_noop` call (or flag test) that guards it. A site with none gets the test.
- List every pattern detector that pairs or fuses nodes (fusions, MoE descriptors, look-ahead for `CPY`, runs of
  norms). A detector must not pair a computed node with a not-computed one. Upstream guards its two
  (`19bc41dbb:ggml/src/ggml-sycl/ggml-sycl.cpp:5507` and `:6663`); find the fork's equivalents.
- List every fork-internal graph or synthetic node that reaches the predicate without having gone through
  `ggml_build_forward_expand` (which sets the flag, `ggml.c:7303`). Such a node would now be skipped silently.
  `tests/test-attn-host-flash-attn-identity.cpp:45-85` describes one fixture that had to set the flag by hand.
  Each one found either sets the flag or is reported to the lead.

**RED 1, host-only source contract** (`tests/test-sycl-compute-flag-source.py`, label `source-contract`, with
`--self-test`): the body of `ggml_sycl_is_noop` tests `GGML_TENSOR_FLAG_COMPUTE`; `ggml_sycl_graph_signature`
mixes `node->flags`. Mutants: the flag test removed from the predicate; `mix(...node->flags)` removed from the
signature. Fails before the change on the first claim.

**RED 2, device test** (`test-sycl-select-unselected-branch`, built by the implementer, run by the lead once per
card). It must show execution without faulting the card, so it uses no out-of-range id:
- SYCL backend only, no scheduler, F32 tensors, no model. Exit 77 when no device is found.
- Graph: `a = ggml_scale(x, 2)`, `b = ggml_scale(x, 3)`, `out = ggml_build_forward_select(gf, {a, b}, 2, 0)`.
- After allocation and before the compute, write a sentinel into `b`'s buffer with `ggml_backend_tensor_set`.
- After `ggml_backend_graph_compute` and a synchronize: `a` equals `2 * x` (the positive control: the selected
  branch ran) and `b` still holds the sentinel. If `b` equals `3 * x`, print
  `FAIL: the unselected branch was executed` and exit 1.
- A second graph with index 1 swaps the roles, so a backend that runs nothing cannot pass.
- If the allocator gives `a` and `b` the same memory (the dead-end early free of `1dcdf49b1`), the test says so
  and exits 1 instead of passing: the sentinel check needs distinct memory. Read `tests/test-alloc.cpp:473-490`
  for how that free behaves, and keep both branches alive (for example by making each an output) if needed.
- Registration: it loads no model. Follow `.claude/rules/ctest-registration.md`.

**Acceptance:**
- [ ] The source contract passes with `--self-test`; both mutants are caught.
- [ ] `./scripts/sycl-build.sh` builds `llama-cli`, `llama-completion`, `llama-bench`, `test-backend-ops` and
      the new test (`TMPDIR` on the root disk).
- [ ] Lead, once per card: the device test prints PASS; on the tree before the change it prints the FAIL line
      (run once, B50, as the RED).
- [ ] Lead, once: the GPT-OSS B50 gate without `-c` passes (`grep -cx '1, 2, 3, 4, 5'` is 1) with zero kernel
      fault lines, between two Mistral B50 health arms.
- [ ] Lead, once each: Mistral gates on both cards, the GPT-OSS B70 gate, the GPT-OSS B50 `-c 4096` arm.
- [ ] Lead, by hand: `test-backend-ops` on the B50.
- [ ] Lead: an interleaved ABBA `llama-bench -p 512 -n 128` on B50 Mistral against the parent commit, to record
      what the three skipped ops were costing. A gain is expected; a loss is a finding.

**Gotchas:**
- The predicate is called from about 25 sites. Read each before you change the predicate: two of them test
  `!ggml_sycl_is_noop(next)` to look ahead, where "not computed" must also mean "not there".
- Do not add a bounds check to `k_get_rows_reorder` in this task. An id out of range is a caller defect, and a
  check in the kernel would hide the next one.
- Do not make the device accept or refuse a buffer type here. That the no-CPU-work shape reads a `SYCL_Host`
  input in place is a separate question (Task 6c, cause, sixth bullet).

**Commit:** `sycl: a node without the COMPUTE flag is not executed (unselected select branches)`, paths: the
five files above.

**DONE 2026-11-22, merged as `8157bf677`** (task commits `083d09c1a` tests, `9013f01c2` fix, `3f1cb2f45` and
`0838e9736` review rounds, `1f068bbc4` test registration). Spec review PASS; quality review PASS with findings;
two fix rounds, each re-reviewed.

*What the task became.* The predicate alone was not enough:
- One helper, `ggml_sycl_node_is_computed(node)`, states the rule. The predicate calls it, and so do five walkers
  that must keep views and therefore cannot call the predicate (the block-exec alias walk and publish, and the
  persistent plan's recipe replay, fast path and full build).
- The persistent token-generation plan (opt-in, `GGML_SYCL_PERSISTENT_TG`) is keyed to the graph's selection: a
  hash over the node count and one computed bit per node, stored beside the plan and compared before any cached
  path. A different selection rebuilds.
- The persistent split plan (opt-in twice, `GGML_SYCL_PERSISTENT_SPLIT`) lists weights of computed MUL_MAT nodes
  only, and rebuilds its secondary ops when the primary plan was rebuilt instead of updated.
- The source contract (`tests/test-sycl-compute-flag-source.py`) counts every function that calls
  `ggml_sycl_compute_forward(`: 9 functions, 7 guarded, 2 allowlisted with reasons. It fails closed on a
  dispatch call outside a parsed function and on a census below its floor. 18 mutants and one control that
  must still pass.
- Accepted limits of that contract (it parses text, not C++): a string literal containing `//` or `/*` would
  be read as a comment, and a block comment holding `//` before its `*/` would lose its end. The file has
  neither; both would show as a failed claim or a census below the floor, not as a false pass. A guard that
  sits in a function but off its dispatch path satisfies the census: the granularity is one function.
- The rule is one sentence in `.claude/rules/sycl-backend.md`.

*GPU, one run per arm at `1f068bbc4`:* the device test passes on the B50 and the B70 (it printed
`FAIL: the unselected branch was executed` for both cases on the tree before the change); Mistral gates on both
cards; **the GPT-OSS B50 gate without `-c`: rc 0, answer line 1, no device loss, zero kernel fault lines**, with a
Mistral B50 health arm before and after it; the `-c 4096` control; the GPT-OSS B70 gate. Logs:
`docs/backend/data/inkling2/t6d-*`.
- The first run of these checks (at `9013f01c2`) lacked the Mistral health arm after the default-context gate,
  which this task's acceptance asks for. It was added from the second run on.

*Bench, B50 Mistral `-p 512 -n 128`, interleaved A B B A, parent against `9013f01c2`:* parent 1337.0 / 46.10 and
1334.9 / 46.00; fix 1344.0 / 46.05 and 1342.4 / 45.99 (PP512 / TG128, t/s). Prompt processing is about 0.5%
faster, token generation is unchanged. The host load was about 5 during the runs, far below its usual level:
these are a paired comparison, not baselines.

*`test-backend-ops` on the B50:* aborts, identically on the fix build and on its parent (per-op census of 130
ops, same return code and counts for every op). Nothing in it comes from this task. It is Task 6f.

*Not exercised by any vehicle:* the two persistent-plan changes. A Mistral B50 arm with
`GGML_SYCL_PERSISTENT_TG=1` passed on both builds, but its policy line reads `eligible=0`: the persistent plan
never engaged, so the arm says nothing about the selection key. The source contract is the only gate for it.

*Left open, recorded as Task 6h below:* walks that stage or count the sources of a not-computed node, and two
neighbours of the defect that this task was told not to touch.

*The merged tree, built and run once per arm at `dffdfbedb` (2026-11-22):* the device test on both cards, the
Mistral gate on both cards, the GPT-OSS B50 gate without `-c` (rc 0, answer line 1, no device loss) with a
Mistral health arm after it, the `-c 4096` control and the GPT-OSS B70 gate all pass, with zero kernel fault
lines. The first attempt lost the `GPU.lock` race to another session and ran nothing; this is the retry.

---

### Task 6e: A lost device ends the process without running static destructors under live workers

**Track:** D, after Task 7c (same file, same failure path). **Depends on:** Task 7c.
**Status:** recorded 2026-11-21 from Task 6c's finding; written out to the Task Detail Standard before it starts.
**What is known:** `ggml-sycl.cpp` has 31 "Exception caught" sites that call `std::exit(1)` on the compute
thread. `std::exit` runs static destructors and `atexit` handlers while the detached drain worker and the CPU
expert pool keep calling SYCL; the watchdog is even restarted after its shutdown guard ran
(`mem-handle.cpp:280-283`, `common.cpp:712-716`). The watchdog's own fatal path (`common.cpp:768-781`) already
does the right thing: signal CPU jobs, flush, `std::_Exit(1)`.
**Direction (lead ruling):** one fatal helper that the 31 sites call, doing what the watchdog path does, with the
200 ms settle before `_Exit` (llama.cpp-488x). Returning `GGML_STATUS_FAILED` from a kernel catch is the better
end state and belongs with the async-failure latch of Tasks 7a to 7c: a synchronous `sycl::exception` records
into the same latch and the boundary reports it. Which of the two this task does is decided when it is written.
**Also in scope:** detached workers stop calling SYCL once shutdown begins; `watchdog_start` refuses after its
guard has run. A normal exit has the same race.

---

### Task 6f: `test-backend-ops` on the B50 neither aborts nor writes out of bounds (found 2026-11-22)

**Track:** F. **Depends on:** Task 6d (merged; its census is the RED). **Blocks:** nothing in Stage 1. Task 9 records
its state.

**Why it is in this plan.** Task 6d's acceptance asked for `test-backend-ops` on the B50. The suite aborted, on the
fix build and identically on the parent build, so none of it comes from Task 6d and none of it is about Inkling. It
is here because of the standing rule (owner, 2026-11-16): an abort is a broken part, and an abort we meet is fixed,
not only filed. The out-of-bounds device write (F3) is fixed for the same reason. The two cheap wrong-result
kernels (F4, F5) are fixed because each is a few lines in a file that Task 6f-1 opens anyway. The two larger gaps
(F1, F2) are Task 6g.

**What was measured.** B50 (`ONEAPI_DEVICE_SELECTOR=level_zero:1`), one process per op name, the 130 names of
`--list-ops`, once on the fix build (`9013f01c2`) and once on the parent build (`1ce4cd442`). The two runs agree on
return code, OK count, FAIL count and unsupported count for all 130 ops. 101 ops end rc 0; 22 end rc 1, 19 of them
because no test case has that op name; 7 abort. The full-suite run aborts on an eighth case (A4) that the per-op
census cannot reach. Summary: `docs/backend/data/inkling2/bops-census-b50.tsv` (committed with Task 6d).

| item | first case that shows it | what happens | cause | fixed by |
|---|---|---|---|---|
| A1 | `ADD(type=bf16,ne=[1,1,8,1],nr=[1,1,1,1],nf=1,perm1=0,src_overlap=0)`, same for SUB, MUL, DIV | abort, `binbcast.cpp:989` | `supports_op` checks layout only; the kernel's type chain has no bf16 arm. The upstream sync dropped upstream's two bf16 arms | 6f-2 |
| A2 | `GATED_DELTA_NET(...,padded_q=1,permuted_k=0)` | abort, `gated_delta_net.cpp:335` | the kernel addresses k with q's strides and asserts they are equal | 6f-1 |
| A3 | `MUL_MAT(type_a=q6_K,type_b=f32,m=1000,n=21,k=4608,...,weights=1)` | abort through `SYCL_CHECK` at `ggml-sycl.cpp:58188` | the f16 dequant arm resolves the SoA plane, then asks for it a second time through a stricter lookup that refuses it | 6f-3 |
| A4 | `CONV_1D_DW(ne_input=[64,16,1,1],ne_kernel=[3,1,16,1],type_kernel=bf16,stride=1,padding=0,dilation=1)` | abort, `ggml-sycl.cpp:57051` | `supports_op` never checks the type of MUL_MAT's src1; no route reads a bf16 src1 | 6f-2 |
| A5 | `MUL_MAT_ID(type_a=q8_0,type_b=f32,n_mats=16,n_used=16,b=0,m=32,n=65536,k=256,m_v=0,ids_offset=0,skip=0)` | abort, `ggml-sycl.cpp:92331` | a 1 GiB activation staging allocation fails and the caller aborts instead of refusing | 6f-2 |
| F1 | `MUL_MAT_ID(...,skip=1)`, 15 cases before the op aborted at A5 (185 exist, the backend admits 111), and one q4_K case with `m_v=80` | FAIL (graph compute returns FAILED) | an expert id of -1 means "skip this slot, zero the row" upstream; the fork's resolver throws on it. The `m_v` case is an expert table inside a strided view | 6g; the `m_v` decline is in 6f-2 |
| F2 | `MUL_MAT(type_a=f16,type_b=f32,m=16,n=2105344,k=32,...)` | FAIL (graph refused before submission) | the f16 arm sizes one f16 copy of the whole src1; without a model plan the runtime zone cannot hold 128.5 MB | 6g |
| F3 | `FLASH_ATTN_EXT` with `hsk=64,hsv=72` and with `hsk=128,hsv=96` | FAIL; the second case **writes past dst** (sentinel mismatch) | the support predicate checks only the key head size; the kernels index V with it | 6f-1 |
| F4 | `PAD_REFLECT_1D(type=f32,ne_a=[2,16777217,1,1],pad_0=1,pad_1=1,view=0)` | FAIL, one row written | `dpct::dim3` multiplies in `unsigned`: 16777217 x 256 wraps to 256 work-items | 6f-1 |
| F5 | `TIMESTEP_EMBEDDING(type=f32,ne_a=[65,1,1,1],dim=1,max_period=10000)` | FAIL, dst never written | the launcher computes `dim / 2` blocks; for `dim=1` that is zero | 6f-1 |

Upstream `19bc41dbb` has A2, F4 and F5 as well (same code), and admits A4. The others are the fork's.

**How to read a `test-backend-ops` log** (this cost one wrong attribution on 2026-11-22):
- The console printer flushes stdout after every result line, and `ggml_abort` flushes stdout before it prints. So
  in an abort log the aborting case is the next case in list order after the last printed result line, and a stderr
  line belongs to the case whose result line comes after it.
- `-o` takes comma-separated entries. An entry with a `(` is compared exactly with the full case string. An entry
  matching `[A-Z0-9_]+` is an exact op-name compare. Anything else is a regex over the op name only.
- About 40 composite tests override the printed name (`CONV_1D_DW`, `LLAMA`, `TOPK_MOE`, `MUL_MAT_ID_FUSION`,
  ...). None of those names is in `--list-ops`, so a census driven from that list never runs them.
- `-p` is an ECMAScript regex over the parameter string, applied to every op. A negative lookahead steps past a
  known abort: `-o MUL_MAT_ID -p '^(?!.*,n=65536,)'`.
- `test-backend-ops support -b SYCL0` lists every case string without computing anything. It omits the whole-graph
  (fusion) cases.

**Every run of the binary is a GPU run:** the lead runs them, one at a time, pinned, under `GPU.lock`. An
implementer builds and runs host tests only.

---

### Task 6f-1: Four kernels outside `ggml-sycl.cpp` (A2, F3, F4, F5)

**Track:** F. **Depends on:** Task 6d merged. **Parallel with:** Track D (no shared file).
**Workspace:** its own worktree and branch `task/inkling2-t6f1`, cut from `feat/inkling2`.
**File scope (four commits, one per file):**
- Modify: `ggml/src/ggml-sycl/tsembd.cpp:45-46`
- Modify: `ggml/src/ggml-sycl/fattn.cpp`, `ggml_sycl_flash_attn_ext_supported`, after the head-dimension check
  (`:2752-2756`)
- Modify: `ggml/src/ggml-sycl/gated_delta_net.cpp:26-28, 81-82, 110-111, 242-244, 270, 335, 342-344, 362-378`
- Modify: `ggml/src/ggml-sycl/pad_reflect_1d.cpp:3-20, 68-98`

**RED (exists; the lead ran it 2026-11-22):** the four case strings in the table above fail or abort on
`9013f01c2` and on `1ce4cd442`. No new test file: `test-backend-ops` is the test.

**GREEN 1, `tsembd.cpp` (F5).** Replace lines 45-46:
```cpp
    // One work-item per frequency, plus the item at j == dim / 2 that zeroes the last element of an odd dim.
    int half_ceil = (dim + 1) / 2;
```
The kernel already handles `j == half` for an odd `dim` (`:26-28`); the launcher never launched that item when
`dim / 2` was a multiple of the block size (0 for `dim=1`, 256 for `dim=513`).
Commit: `sycl: timestep embedding launches the work-item that zeroes an odd dim's last element`.

**GREEN 2, `fattn.cpp` (F3).** Directly after the `if (!fattn_vec_supports_head_dim(D) && ...) { return false; }`
block:
```cpp
    // The vec and tile kernels are templated on one head size and index V with it. A value head size that differs
    // from the key head size leaves part of each dst row unwritten (DV > D) or writes past dst (DV < D). The D=512
    // routes pin DV in their own admissibility functions.
    if (D != 512 && V->ne[0] != D) {
        return false;
    }
```
Before you commit, read the two D=512 admissibility functions and confirm each rejects `V->ne[0] != 512` (the
checks were at `:2446` and `:2569`). If one does not, report it to the lead and do not widen this task.
This is a decline, and upstream declines the same shapes (`19bc41dbb:ggml/src/ggml-sycl/fattn.cpp:195-212`). No
model this fork runs has a value head size different from its key head size; a kernel for that shape is a gap to
write when one appears.
Commit: `sycl: flash attention declines a value head size its kernels do not index`.

**GREEN 3, `gated_delta_net.cpp` (A2).** k gets its own strides, as the CPU reference has
(`ggml/src/ggml-cpu/ops.cpp:11355`):
- Kernel parameters (`:26-28`): after `int64_t sq3,` add `int64_t sk1, int64_t sk2, int64_t sk3,`.
- `:82`: `const float * kp = k + iq3 * sk3 + iq1 * sk1 + lane;`
- `:111`: `kp += sk2;`
- `launch_gated_delta_net` (`:242-244` and the kernel call at `:270`): the same three parameters, passed through.
- `ggml_sycl_op_gated_delta_net`: delete `GGML_ASSERT(ggml_are_same_stride(src_q, src_k));` (`:335`); after
  `sq3` add
  ```cpp
      const int64_t sk1 = nbk1 / sizeof(float);
      const int64_t sk2 = nbk2 / sizeof(float);
      const int64_t sk3 = nbk3 / sizeof(float);
  ```
  and pass `sk1, sk2, sk3` after `sq3` in the four `launch_gated_delta_net` calls (`:362-378`).
- Then search the file for every other read of `k` (`cat ggml/src/ggml-sycl/gated_delta_net.cpp | grep -n 'kp\|k_d\|k +'`).
  Each must use the k strides. The chunked path (`n_seq_tokens=65`) hits the same assert today.
Commit: `sycl: gated delta net addresses k with k's own strides`.

**GREEN 4, `pad_reflect_1d.cpp` (F4).** The launch is capped so the global range fits in an `int`, and each
work-group strides over the row tiles the cap left out.
- Kernel: add a parameter `const int64_t n_groups0` before `item_ct1`. Replace the head (`:11-20`) and the early
  return with a loop; `return` inside the old body becomes `continue`:
  ```cpp
      const int64_t i3 = item_ct1.get_group(0);
      const int64_t i2 = item_ct1.get_group(1);
      if (i2 >= ne02 || i3 >= ne03) {
          return;
      }
      // The launcher caps dimension 2. A work-group serves every row tile congruent to its own index.
      for (int64_t g = item_ct1.get_group(2); g < n_groups0; g += (int64_t) item_ct1.get_group_range(2)) {
          const sycl::uint2 div_mod_packed = fast_div_modulo((uint32_t) g, ne01);
          const int64_t     i1             = div_mod_packed.y();
          const int64_t     i0 = item_ct1.get_local_id(2) + div_mod_packed.x() * item_ct1.get_local_range(2);
          if (i0 >= ne0 || i1 >= ne01.z()) {
              continue;
          }
          // ... the existing body, unchanged, from `const char *src0_ptr` to the store into dst ...
      }
  ```
- Launcher: replace `grid_dims`, `block_dims` and the `nd_range` built from their product:
  ```cpp
      const int64_t n_groups0 = ne01 * tiles0;
      // A global range must fit in an int (the DPC++ default), and dpct::dim3 multiplies in unsigned: 16777217 rows
      // times 256 wrapped to 256 work-items and one row was written. Launch at most max_groups0 groups along
      // dimension 2; the kernel strides over the rest.
      const int64_t        max_groups0 = std::max<int64_t>(1, (int64_t) INT_MAX / (bx * ne02 * ne03));
      const int64_t        launched0   = std::min(n_groups0, max_groups0);
      const sycl::range<3> local_range(1, 1, (size_t) bx);
      const sycl::range<3> global_range((size_t) ne03, (size_t) ne02, (size_t) (launched0 * bx));
  ```
  and `cgh.parallel_for(sycl::nd_range<3>(global_range, local_range), ...)` with `n_groups0` passed to the kernel.
- For every shape that fitted before, `launched0 == n_groups0` and the loop runs once: no extra work.
Commit: `sycl: pad_reflect_1d launches a range that fits in an int and strides over the rest`.

**Acceptance:**
- [ ] `./scripts/sycl-build.sh test-backend-ops` is rc 0 (`TMPDIR` on the root disk).
- [ ] `clang-format-19 --dry-run -Werror` reports nothing new on the lines you changed (compare with the same
      command on the parent commit; never `clang-format-19 -i`).
- [ ] Lead, one run per case string, B50: the four RED cases print OK (F4, F5, A2) or `not supported` (the two F3
      cases); plus `-o GATED_DELTA_NET`, `-o FLASH_ATTN_EXT`, `-o PAD_REFLECT_1D`, `-o TIMESTEP_EMBEDDING` once
      each: rc 0, and no OK count lower than in `bops-census-b50.tsv`.
- [ ] Lead, once each: Mistral B70 gate (flash attention is on its path) and the Qwen 3.5 gate if a gated-delta-net
      model is staged in `/models/`; otherwise say that no model exercised GREEN 3.

**Gotchas:**
- `fast_div_modulo` takes a `uint32_t` (`common.hpp:8527`). A tile count above 2^32 was already truncated by the
  old `(unsigned)` cast and needs a tensor larger than either card; say so in the comment, add no assert.
- Confirm the "fits in an int" rule against the DPC++ source you build with before relying on it: the check is
  `checkValueRange` in `sycl/handler.hpp`, and it covers the product of the dimensions, not each one alone.
- `gated_delta_net.cpp` reads `src->data` directly. Do not change how it resolves pointers in this task.
- Four commits, each path-scoped (`git commit -F msgfile -- <one file>`), never amended.

**Rulings after this text was written (lead, 2026-11-22). They supersede the GREEN blocks above.**
1. *Flash attention declines `V->ne[0] != D` for every D.* The D=512 exception in GREEN 2 was wrong:
   `ggml_sycl_fattn_d512_onednn_admissible` does not check the value head size; only the tile route does.
   Nothing that runs today is dropped: both Gemma 4 files in `/models/` have key and value lengths 512/512,
   and 256/256 for the sliding-window layers.
2. *Gated delta net indexes k's sequence with k's own repeat ratio,* `rk3 = nev3 / nek3`, as the CPU reference
   does (`ops.cpp`, gated delta net). `ggml_gated_delta_net` has no assert that ties `k->ne[3]` to `q->ne[3]`.
3. *The launch-range rule, measured on DPC++ 2026.2:* there is no `checkValueRange` in the headers. The check is
   inlined in `libsycl.so.9` (`enqueueImpKernel`). In the default `-fsycl-id-queries-range=int` mode it refuses
   a global range in which any dimension, or the running product of the dimensions, exceeds `INT_MAX`.
4. *`PAD_REFLECT_1D` caps all three launch dimensions* (fix round, from the spec review). Capping only the
   row dimension left a tensor with more than 8,388,607 planes (`ne02 * ne03`, times the block size 256)
   unable to launch, as it was before this task. The launch takes at most `INT_MAX / 256` work-groups in
   total and the kernel strides over the rest in each dimension. Above `INT_MAX` row tiles the kernel splits
   the tile index with 64-bit division, because `fastdiv` adds in `uint32_t` and overflows from 2^31: a row
   of one float with no padding reaches that at 16 GiB of src plus dst, which the B70 holds. A new
   `test-backend-ops` case, `ne_a=[2,1,8388608,1]`, is the RED.

**Device results so far (B50, one run per arm; not yet merged, quality review open):**
- At `9d6b9a4d9`: `-o TIMESTEP_EMBEDDING`, `-o PAD_REFLECT_1D`, `-o GATED_DELTA_NET` and `-o FLASH_ATTN_EXT`
  all end rc 0 with no FAIL line (the census had rc 1, 1, 134 and 1). The `dim=1` and 16,777,217-row cases
  print OK, both gated-delta-net `padded_q=1,permuted_k=0` cases print OK, the two mismatched head-size
  flash-attention cases print `not supported`, and no case with `hsk != hsv` runs. Mistral B70 gate passes.
  No gated-delta-net model is staged, so no model exercised that kernel.
- Fix round: on the binary built at the tests-only commit `14ae8586a` the many-plane case ends rc 1 with
  `Error OP PAD_REFLECT_1D` and no result line (the runtime's range exception; the 16,777,217-row case on
  the same binary prints OK, as the positive control). At `5d5bbe417` `-o PAD_REFLECT_1D` ends rc 0 and all
  eight cases print OK. Zero kernel fault lines throughout.
- Found in passing: an exception thrown by a kernel launch that is not a resource-exhaustion error ends the
  process with `std::exit(1)` from the dispatch catch (`Error OP ...`). That is not an abort, but it is the
  same class of ending as Task 6f-2's staging aborts; it is noted there for Task 6f-4's census.

**DONE 2026-11-22, merged as `48632a819`** (task commits `619915c6e` .. `1be861bc0`, logs `c930d7762`). Spec review
PASS; quality review PASS with five findings; two fix rounds, each re-reviewed (the last by a fresh reviewer: PASS).

*Fix round 2, from the quality review:*
- Two `test-backend-ops` cases for gated delta net with k broadcast over sequences (`k_seq_bcast=1`, one with a
  scalar gate, one KDA), and `GGML_ASSERT(neq3 > 0 && nek3 > 0 && nev3 % neq3 == 0 && nev3 % nek3 == 0)` beside the
  ratios. CUDA asserts `nek3 == neq3` (`gated_delta_net.cu:308`), so a CUDA run aborts on the two cases unless its
  `supports_op` declines them. CUDA is not built in this fork; this is a known consequence for upstream CI.
- A flash-attention case with head sizes 512/256 (F16 K and V), which the D=512 exception would admit.
- Both many-plane `PAD_REFLECT_1D` cases have 2^24 planes, `[2,1,16777216,1]` and `[2,1,1,16777216]` (ruling 4
  above names the first as `8388608`; it was enlarged). The smallest count above the launch bound leaves one plane
  to the stride loop, and dropping that loop then moves the error to 1.2e-7 against a threshold of 1e-7. At 2^24
  half the planes depend on the loop.
- The two dead `std::max` clamps in the launch arithmetic are gone, and the kernel's comments describe the code.

*Mutation run, B50, once per arm* (the build at `1be861bc0` with three deliberate mutations: k's divisor built from
q's ratio, the D=512 exception restored, the last-axis stride loop removed): both `k_seq_bcast` cases FAIL (error
0.99 and 1.05); `[2,1,1,16777216]` FAILs (error 1.00) while `[2,1,16777216,1]` prints OK as the positive control;
the 512/256 flash-attention case reads SUPPORTED. That last arm ran in `support` mode, which calls `supports_op` on
an unallocated graph and runs no kernel: executing the mutant would write about 128 KiB past the end of dst on a
shared card, and the lead does not run that.

*GREEN, B50, once per arm at `1be861bc0`:* `-o GATED_DELTA_NET` rc 0 (74 OK), `-o FLASH_ATTN_EXT` rc 0 (1352 OK
lines, the 512/256 case `not supported`, no case with `hsk != hsv` ran), `-o PAD_REFLECT_1D` rc 0 (11 OK). Mistral
B70 gate passes. Zero kernel fault lines. `-o TIMESTEP_EMBEDDING` passed at `9d6b9a4d9` and its kernel has not
changed since. Logs: `docs/backend/data/inkling2/t6f1-*`.

*Not exercised by any model:* no gated-delta-net model is staged, and no staged model has differing key and value
head sizes. The four kernels are covered by `test-backend-ops` only.

---

### Task 6f-2: `supports_op` says what the kernels can do, and a staging failure is a refusal (A1, A4, A5, F1's view case)

**Track:** F, on the `ggml-sycl.cpp` queue (the lead orders the merge). **Depends on:** Task 6d merged.
**Workspace:** its own worktree and branch `task/inkling2-t6f2`, cut from `feat/inkling2`.
**File scope:**
- Modify: `ggml/src/ggml-sycl/binbcast.cpp` (the type chain near `:961-989`), `binbcast.hpp`
- Modify: `ggml/src/ggml-sycl/ggml-sycl.cpp`: `ggml_backend_sycl_device_supports_op`, the cases `REPEAT`,
  `ADD/SUB/MUL/DIV` (near `:123867-123892` at `3f1cb2f45`), `MUL_MAT` (near `:123622`), `MUL_MAT_ID`; and the
  three `GGML_ABORT("[MoE] Failed to allocate PP F32 activation staging ...")` sites (near `:92331`, `:93026`,
  `:93038`)
- Modify: `tests/test-sycl-op-support-predicates.py`

**Rule this task enforces:** `supports_op` returning true is a promise that a kernel exists. An op it admits must
not reach a `GGML_ABORT`. Where the kernel is missing and cheap to restore, restore it; otherwise decline.

**Step 1, A1: one predicate beside the type chain.** In `binbcast.cpp`, next to `ggml_sycl_op_bin_bcast`, and
declared in `binbcast.hpp`:
```cpp
// The (src0, src1, dst) type triples ggml_sycl_op_bin_bcast has a kernel for. It lists exactly the arms of that
// function's type chain: supports_op asks it, so an op it admits cannot reach the chain's abort.
bool ggml_sycl_bin_bcast_types_supported(ggml_type src0, ggml_type src1, ggml_type dst) {
    if (src0 == src1 && src1 == dst) {
        return dst == GGML_TYPE_F32 || dst == GGML_TYPE_F16 || dst == GGML_TYPE_I32 || dst == GGML_TYPE_I16;
    }
    return src0 == GGML_TYPE_F16 && src1 == GGML_TYPE_F32 && dst == GGML_TYPE_F16;
}
```
In `supports_op`: `ADD/SUB/MUL/DIV` return
`ggml_sycl_bin_bcast_types_supported(op->src[0]->type, op->src[1]->type, op->type) && ggml_sycl_binbcast_layout_supported(op->src[0], op->src[1], op)`;
`REPEAT` replaces its hand-written type list with
`ggml_sycl_bin_bcast_types_supported(op->type, op->src[0]->type, op->type)` (REPEAT hands `(dst, src, dst)` to the
kernel) and keeps its layout call. Update REPEAT's comment: the list now lives in `binbcast.cpp`.

**Step 2, A1: restore upstream's two bf16 arms.** `git show 19bc41dbb:ggml/src/ggml-sycl/binbcast.cpp` lines
294-305 has `(bf16, bf16, bf16)` and `(bf16, f32, bf16)` under `#ifdef GGML_SYCL_HAS_BF16`, and
`git show 19bc41dbb:ggml/src/ggml-sycl/common.hpp` lines 36-41 defines that macro. The fork has the macro only in
`convert.cpp:18-23`. Add the two arms to the fork's chain in the fork's calling convention (the fork's `op()`
returns an event and takes resolved pointers; copy the shape of the F16 arms), define the macro where both files
see it, and extend the predicate with the two triples under the same `#ifdef`. If the fork's `op()` template
cannot take `sycl::ext::oneapi::bfloat16` without changes outside `binbcast.cpp`, stop: land step 1 alone and
report what blocked the port.

**Step 3, A4: MUL_MAT's src1 type.** Read first, change second:
- `ggml_sycl_op_mul_mat` asserts `src1` is F32 or 2-D (`:57051`) and then reads it as `float *` except in the one
  arm that special-cases F16 (`:57836`). So a bf16 src1 has no reader.
- The three `CONV_1D_DW` cases with `type_kernel=f16` pass today: there both operands are F16 and the op takes
  another route. Find that route (follow `GGML_OP_MUL_MAT` in `ggml_sycl_compute_forward_impl`) and write down,
  in the commit message, which `(src0 type, src1 type, src1 rank)` combinations each route reads.
- In the `MUL_MAT` case of `supports_op`, after the `ne[3]` check, decline every src1 type that no route reads.
  Starting point, to be corrected by what you found:
  ```cpp
                  // src1 is read as float by every route except the F16 x F16 one; nothing reads a BF16 src1.
                  if (b->type != GGML_TYPE_F32 &&
                      (b->type != GGML_TYPE_F16 || ((b->ne[2] != 1 || b->ne[3] != 1) && a->type != GGML_TYPE_F16))) {
                      return false;
                  }
  ```
- Ruling (lead, 2026-11-22): this is a decline, not a kernel, because the fork has no bf16-src1 reader of any
  kind and neither model that could produce one (`src/models/wavtokenizer-dec.cpp:223`,
  `tools/mtmd/models/chatterbox-gen.cpp:234`, both only with a BF16 depthwise-conv weight) is in this plan. It is
  recorded under Known limits as a kernel to write.

**Step 4, F1's view case: MUL_MAT_ID over a strided expert table.** In the `MUL_MAT_ID` case of `supports_op`
add `if (!ggml_is_contiguous(op->src[0])) { return false; }` with the comment
`// Expert routes are resolved per contiguous expert table; a strided view of one has no route.` Real expert
weights are contiguous; the case is `m_v=80` in the test.

**Step 5, A5: the staging failure is a refusal.** The first site (near `:92331`) runs before any per-expert
kernel is submitted. Replace its `GGML_ABORT` with
```cpp
            GGML_LOG_ERROR("[MoE] prompt F32 activation staging refused for %s rows=%zu row_bytes=%zu\n",
                           src0->name ? src0->name : "?", src1_contiguous_rows, src1_contiguous_f32_row_bytes);
            throw ggml_sycl_fallback_error("MUL_MAT_ID prompt activation staging does not fit");
```
(`ggml_sycl_fallback_error` keeps the pointer, so the reason must be a string literal.) The resolver's throw at
the batch build already travels this way and ends in `GGML_STATUS_FAILED`.
The two sites inside the per-expert loop (near `:93026` and `:93038`) can fire after earlier experts' kernels were
submitted. Before you change them, name the owner that keeps each staged buffer alive until those kernels finish
when the scope unwinds (the scoped temporaries' destructors and what they chain on). If every buffer is held by a
handle that outlives its events, make the same replacement. If not, leave those two sites, and report exactly
which buffer would be released early: that is a lifetime defect for the lead to rule on, not something to
improvise.

**RED, host-only (`tests/test-sycl-op-support-predicates.py`, with its self-test).** Read the file first and add
claims in its style:
- the `ADD/SUB/MUL/DIV` case and the `REPEAT` case of `supports_op` each call
  `ggml_sycl_bin_bcast_types_supported`;
- every `src0->type == ... && src1->type == ... && dst->type == ...` arm of the chain in `binbcast.cpp` has its
  triple in the predicate, and the predicate has no triple without an arm (parse both, compare the sets);
- the `MUL_MAT` case tests `b->type`; the `MUL_MAT_ID` case tests `ggml_is_contiguous(op->src[0])`;
- no `GGML_ABORT` carries the text `Failed to allocate PP F32 activation staging` at the first site.
Mutants: the predicate call removed from `ADD`; a chain arm added without a predicate triple; the `b->type` test
removed; the first abort restored. The claims fail before the change.

**Acceptance:**
- [ ] The contract passes plain and with its self-test; `./scripts/sycl-build.sh` builds `test-backend-ops`,
      `llama-cli`, `llama-completion` and `llama-bench`, rc 0.
- [ ] Lead, one run per case, B50: the A1 case prints OK (or `not supported` if step 2 was blocked); the A4 case
      prints `not supported`; the A5 case prints FAIL without an abort and the process exits; the `m_v=80` case
      prints `not supported`.
- [ ] Lead, once each: `-o ADD`, `-o SUB`, `-o MUL`, `-o DIV`, `-o REPEAT`, `-o MUL_MAT`
      (`-p '^(?!.*weights=1$)'` until Task 6f-3 lands), `-o CONV_1D_DW`: no abort, and no OK count lower than in
      `bops-census-b50.tsv`.
- [ ] Lead, once each: Mistral gates on both cards, the GPT-OSS B50 gate (it runs `MUL_MAT_ID` prompt staging).

**Gotchas:**
- A decline in `supports_op` sends the node to the CPU backend. That is correct only for a shape no kernel reads.
  Do not decline a shape that passes today: the census OK counts are the guard.
- The A5 case stages about 1.2 GiB of host and device memory. It is run once, with a `Shmem` reading before and
  after.
- `supports_op` cannot see expert id values. Negative ids are Task 6g, not this task.

**Commit:** two commits. `sycl: binary broadcast admits exactly the type triples it has kernels for (bf16 restored)`
(`binbcast.cpp`, `binbcast.hpp`, `ggml-sycl.cpp`, the contract) and
`sycl: MUL_MAT and MUL_MAT_ID decline what no route reads; prompt staging refuses instead of aborting`
(`ggml-sycl.cpp`, the contract).

**DONE 2026-11-22, merged as `0c698019b`** (task commits `dffdfbedb..4cb961040`, logs `90c3643dd`). Spec review
PASS with one should-fix; quality review PASS with five findings; two fix rounds, the last re-reviewed by a
fresh reviewer. The spec review ruled the implementer's seven deviations from the GREEN text within the task's
intent.

*What landed, beyond the text above:*
- `supports_op` asks the dispatch's own answers instead of restating them:
  `ggml_sycl_bin_bcast_types_supported` for the seven type triples the kernel chain has, and
  `ggml_sycl_mul_mat_src1_has_reader`, which asks the route classifier with the dispatch's environment.
- *Fix round 1, from the spec review:* the orchestrator's unified-kernel arm (on by default for Q4_0 and MXFP4)
  reads src1 as float with no type check, so a one-plane F16 or BF16 src1 was admitted and read as float. The
  CPU backend declines the same shape, so `test-backend-ops` compared nothing. The arm's condition is now
  `ggml_sycl_mul_mat_takes_unified_arm`, called by `UnifiedMatmulOrchestrator::select` and by `supports_op`.
  The batched f16 routes admit a src1 type only if the strided converter has it (F32 and BF16; a quantized
  or integer src1 reached `GGML_ASSERT(to_fp16_nc_sycl != nullptr)`).
- *Fix round 2, from the quality review:* the contract requires the two per-expert staging sites to be
  `GGML_ABORT` calls, not only to carry the message (Task 6f-5 turns them into refusals once an unwind keeps
  its leases); the predicate asks the weight type before the uncached device query; the reader's comment says
  what each arm reads.

*How regressions were looked for.* The census could not show them: on the parent the ops aborted part-way, so
its OK counts are lower bounds. `test-backend-ops support -b SYCL0` calls only `supports_op` on unallocated
graphs, so it lists a verdict for all 24,649 cases on any build without running a kernel. Parent against
task, same case list:

| newly declined | cases | on the parent build |
|---|---|---|
| `ADD`, `f8_e4m3` with an F32 src1 | 6 lines, 3 distinct | aborts, `binbcast.cpp:989` (run once) |
| `MUL_MAT`, F16 src1 with several planes | 116 | aborts at the F32-or-one-plane assert (first case run once) |
| `MUL_MAT`, Q4_0 or MXFP4 with a one-plane F16 src1 | 4 | read as float; the CPU declines them too |
| `MUL_MAT_HADAMARD` | 1 | aborts at the same assert (run once) |
| `MUL_MAT_ID`, `m_v=80` (expert table in a strided view) | 1 | FAIL |

Two `REPEAT` cases are newly admitted and pass. Three one-plane F16 `MUL_MAT` cases that pass on the parent
are still admitted. Nothing that passed is declined.

*Device results, B50 unless said, one run per arm per build, zero kernel fault lines, `Shmem` 9 GB:*
- At `232ebf50d`: `-o ADD`, `SUB`, `MUL`, `DIV` rc 0 with 129, 106, 107 and 106 OK (the census aborted at 78,
  68, 68, 68); the BF16 `[1,1,8,1]` case prints OK in all four. `-o REPEAT` rc 0, 18 OK. `CONV_1D_DW` rc 0:
  F32 and F16 kernels OK, BF16 `not supported`. A5 prints FAIL, rc 1, with `[MoE] prompt F32 activation
  staging refused` and no abort, `Shmem` 9 GB before and after. `m_v=80` prints `not supported`. Mistral gates
  pass on both cards; the GPT-OSS B50 gate without `-c` rc 0, one answer line, no device loss.
- At `804055691` and again at `4cb961040`: the `support` list (above; identical on the two builds), `-o MUL_MAT -p
  '^(?!.*weights=1$)'` with 1,993 OK and one FAIL, the F2 case of Task 6g, no abort; the Mistral gate passes.

*Left open, each recorded as its own task:* the two staging sites inside the per-expert loop and the existing
throw beside them (Task 6f-5); a one-plane non-F32 src1 for a reordered weight (Task 6f-6). *Accepted:* three
commits of this task left a source contract red until a later commit of the same task; a contract update
belongs in the commit that breaks it.

---

### Task 6f-3: The f16 dequant arm takes an SOA plane from the owner the resolver names (A3)

**Track:** F, after Task 6f-2 (same file). **Depends on:** Task 6f-2.
**Status:** written out 2026-11-22 after the diagnostic run. Find each function by name: Task 6f-2 moves the lines.

**The diagnostic run (lead, B50, once, integration build at `dffdfbedb`; Mistral health arm before it passes):**
`GGML_SYCL_HANDLE_TRACE=1 test-backend-ops -o MUL_MAT -p 'type_a=q6_K,type_b=f32,m=1000,n=21,k=4608.*weights=1$'`
ends rc 134. What the trace shows:
- The weight `a` is not a model weight. No model is loaded: the tensor sits in a plain backend buffer
  (`tensor usage UNKNOWN: name=a type=q6_K`, `buffer-scoped provenance`), and `set_tensor` laid it out as SOA there.
- Every resolve of it reads `handle_valid=1 handle_kind=5 handle_device=0`. Kind 5 is `CHUNK_LEASE`
  (`mem-handle.hpp:162`): a raw pointer plus a lease on its arena chunk. Kind 0, `WEIGHT`, is the cache-managed kind.
- Then `f16 dequant arm refused a (q6_K, loaded soa): the SOA plane is not staged on this device`, and the abort.
- No trace line names the check inside `unified_cache::acquire_layout_handle` that refused. It no longer matters:
  the arm asked the wrong authority.

**Cause:** `ggml_sycl_dequant_f16_from_loaded_layout` resolves the weight, learns it is loaded as SOA, and then asks
the unified cache for a leased SOA handle under the weight's cache key (`ggml_sycl_acquire_weight_layout`). The cache
leases only planes it placed. A plane that lives in the tensor's own buffer has an owner too, the tensor's handle
on that device, and the arm never asks it.

**Ruling (lead, 2026-11-22; it replaces the direction recorded before the run):** the owner of the plane is whoever
the resolver's handle says it is.
- Handle kind `WEIGHT`: the cache lease, exactly as today. A miss there is still refused by name. Nothing changes
  for a model weight, so no Q4_K_M path moves.
- Handle kind `CHUNK_LEASE` on this device, resolving to SOA: the owner is a copy of that handle, and the plane is
  the pointer the resolver returned. Corrected 2026-11-22 (quality review): the copy does not share the lease, it
  takes its own lease on the same chunk (`bump_chunk_lease_for_copy` in `mem-handle.cpp`). That keeps the arena
  chunk alive; it does not stop the tensor's own sub-allocation from being freed and dealt again, which is the
  same strength as the tensor's own handle (ggml synchronizes before it frees a buffer). Since fix round 2 the arm
  also checks that the copied handle resolves to the pointer it reads, and refuses by name when it does not. The conversion is chained on the resolution's ready event with
  `ggml_sycl_chain_ready_event_if_needed` (`common.hpp`), and the copy is retained until the read's event, as the
  cache lease is today. No host wait.
- Any other kind: refused by name, `f16 dequant arm: the SOA plane has no owner the arm can hold`. Corrected
  2026-11-22 (quality review): this line said `DIRECT` and the arena kinds carry no lifetime a reader can hold.
  That is false for an owning `DIRECT` handle (`from_owned_alloc`) and for an arena handle with an authority; a
  copy of either holds the allocation. They are refused because nothing installs an SOA plane in one today, not
  because they could not be held. The first path that does install one gets its own arm here.
- The earlier direction said the arm should never call `ggml_sycl_acquire_weight_layout`. Withdrawn: for a
  cache-managed weight the lease is what stops an eviction under the read, and a plain copy of a `WEIGHT` handle is
  not known to do that.

**Second change, same task: a refusal fails the graph instead of aborting the process.** The two call sites of
`op(...)` in `ggml_sycl_op_mul_mat` wrap it in `SYCL_CHECK(CHECK_TRY_ERROR(...))`. `CHECK_TRY_ERROR`
(`common.hpp:900`) catches every `std::exception`, and `SYCL_CHECK` then calls `GGML_ABORT`. A
`ggml_sycl_fallback_error` must leave those two sites unchanged, so that it reaches the catch in
`ggml_backend_sycl_graph_compute` (the `catch (const ggml_sycl_fallback_error & error)` near the end of the
function), which quarantines the graph and returns a failed status. Use the rethrow-first form the file already
documents (`catch (const ggml_sycl_fallback_error &) { throw; }` ahead of the general catch, see the comment near
`ggml_sycl_fallback_error`'s other catch sites); do not change `CHECK_TRY_ERROR` itself, which other files use.

**File scope:**
- Modify: `ggml/src/ggml-sycl/ggml-sycl.cpp`: `ggml_sycl_dequant_f16_from_loaded_layout` (the SOA branch only) and
  the two `op(...)` call sites in `ggml_sycl_op_mul_mat`.
- Create: `tests/test-sycl-f16-arm-owner-source.py`, registered beside the other source contracts in
  `tests/CMakeLists.txt` (pure Python, no GPU, label as its neighbours are).
- No header changes. `gated_delta_net.cpp`, `binbcast.*` and the unified cache are out of scope.

**RED (already measured, do not rerun):** the diagnostic run above, rc 134. The source contract is the
implementer's own RED: write it first, run it, and it must fail on the tree before the change.

**Source contract, claims (each with one mutant that must make it fail):**
1. In `ggml_sycl_dequant_f16_from_loaded_layout`, the call to `ggml_sycl_acquire_weight_layout` sits inside a branch
   on the handle kind `WEIGHT`.
2. The `CHUNK_LEASE` branch compares the handle's device with `ctx.device` and the resolved layout with
   `GGML_LAYOUT_SOA` before it uses the pointer.
3. The function calls `ggml_sycl_chain_ready_event_if_needed` before the converter on the `CHUNK_LEASE` branch.
4. Every branch that reaches the converter passes its owner to `retain_handles_until_event`.
5. The function body contains no `.wait(` and no `wait_and_throw(`.
6. Both `op(` call sites in `ggml_sycl_op_mul_mat` rethrow `ggml_sycl_fallback_error` before the general catch.

**GREEN, the SOA branch (replace from the `owner` declaration to the alloc-type check; keep everything after it):**
```cpp
    // The plane's owner is whoever the resolver's handle says it is. A weight the cache placed (WEIGHT) is read
    // through a cache lease, which is what stops an eviction under the read. A weight in a plain backend buffer
    // (CHUNK_LEASE: test-backend-ops, or any graph whose weights were never registered with the cache) is owned by
    // the tensor's own handle, and a copy of it shares the chunk lease. No other kind carries a lifetime a reader
    // that outlives this call can hold.
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    const ggml_sycl::mem_handle * own =
        (extra != nullptr && ggml_sycl_valid_device_index(ctx.device)) ? &extra->data_handle[ctx.device] : nullptr;
    ggml_sycl::mem_handle owner;
    void *                plane = nullptr;
    if (own == nullptr || !own->valid() || own->kind() == ggml_sycl::mem_handle_kind::WEIGHT) {
        owner = ggml_sycl_acquire_weight_layout(src0, ctx.device, GGML_LAYOUT_SOA);
        plane = owner.resolve(ctx.device).ptr;
        if (plane == nullptr) {
            refuse("f16 dequant arm: the SOA plane is not staged on this device");
        }
    } else if (own->kind() == ggml_sycl::mem_handle_kind::CHUNK_LEASE && own->device() == ctx.device &&
               loaded.layout == GGML_LAYOUT_SOA) {
        owner = *own;
        plane = loaded.ptr;
        ggml_sycl_chain_ready_event_if_needed(*stream, loaded);
    } else {
        refuse("f16 dequant arm: the SOA plane has no owner the arm can hold");
    }
```
The implementer verifies each name against the tree (`data_handle`, `kind()`, `device()`, `valid()`,
`ggml_sycl_valid_device_index`) and reports any that differs instead of guessing.

**Gotchas:**
- `loaded` is the `resolved_ptr` the function already has. Do not resolve a second time.
- `refuse` throws: code after it does not run, and `plane` is non-null afterwards.
- An empty handle on a cache-placed weight is the existing miss path (the first branch), not a new case.
- With change two in place a refusal no longer aborts, so a wrong branch shows as a `FAIL` line, not rc 134.
- Never `clang-format-19 -i`; check with `clang-format-19 --dry-run -Werror` and fix by hand only your own lines.
- Build only when fewer than three `ninja` run; never edit or commit during a build.

**Acceptance (lead runs the GPU arms, once each, B50):**
- [ ] The source contract passes, and each of its six mutants fails it.
- [ ] The A3 case prints OK. **Moved to Task 6f-7 (2026-11-22):** with this task the case runs to its comparison
      with no abort and no refusal, and then fails on `CPU=-nan`: the CPU reference is built from `get_tensor`,
      which returns plane-ordered bytes for a reordered weight. This task's criterion is "no abort, no refusal".
- [ ] `test-backend-ops -o MUL_MAT` runs to the end with no `-p` filter and no abort.
- [ ] Mistral gates on both cards and the GPT-OSS B50 gate pass (a q6_K model weight still takes the cache lease:
      `GGML_SYCL_ONEDNN_PP_TRACE=1` on a Q4_K_M file would witness it, and none is required here because the
      `WEIGHT` branch is unchanged code).
- [ ] No wait is added.

**Commits:** `tests: the f16 dequant arm's owner contract (RED)`, then
`sycl: the f16 dequant arm takes an SOA plane from the owner the resolver names`, then
`sycl: a refusal inside MUL_MAT's op call fails the graph instead of aborting`. Path-scoped, never amended.

**DONE 2026-11-22, merged as `b2250b420`** (task commits `a691e98f2..f5b729bdf`, logs `5e4b2ccc0`). Three fix
rounds. Spec review PASS after round 1; quality review FAIL on the contract (the C++ was correct), re-review PASS
WITH FINDINGS on the contract again. A narrow re-review of round 3 PASSED: it applied the six edits itself and each fails the contract. It found one more limit, accepted: a char literal holding a double quote, followed by a string on the same line, hides the code between them from the token count; the function has neither.

*What landed:*
- The SOA branch of `ggml_sycl_dequant_f16_from_loaded_layout` holds an owner on every path: the cache lease for
  a `WEIGHT` (unchanged), a copy of the tensor's own handle for a `CHUNK_LEASE` on this device. Anything else is
  the named refusal. The owner goes to `retain_handles_until_event` with the read's event, as before.
- *Round 1 (spec review):* the handle-copy branch refuses a resolution that carries its own retention.
- *Round 2 (quality review):* after the copy the arm checks that the copy resolves to the pointer it reads and
  refuses when it does not. The proxy (`loaded.retention == nullptr`) stays. The ready-event chain call passes
  the same-queue identity and the site `GGML_SYCL_READY_QUERY_SITE_MUL_MAT_WEIGHT`, like its peer in
  `ggml_sycl_op_mul_mat`; the hostpath trace therefore counts the arm's queries with the split mul_mat weight
  check. The two guarded `op(...)` calls go through one helper, `ggml_sycl_op_mul_mat_call` (its error text now
  names the helper, not the call site). The false comment about other handle kinds is corrected, as is the
  ruling above.
- *The contract, three rounds.* `tests/test-sycl-f16-arm-owner-source.py` ends with 19 claims and 32 mutants,
  each mutant required to fail its own claim. The first version (14 claims) passed on seven edits that read the
  plane unowned, the literal pre-task line among them; the second passed when the owner was moved or swapped out
  instead of assigned, and when the `WEIGHT` branch read the resolver's pointer. It now allowlists every
  occurrence of the token `owner` (six forms, each once, counted with comments and string literals blanked),
  pins where each branch's plane comes from, and compares the handle-copy condition with one exact string.
  Accepted as limits of a text contract: `#if 0` around the copy, `if (false)` before the identity check.
- `tests/test-sycl-chain-same-queue-source.py` (pin E, the census of chain calls) gained the arm's call. The arm
  had failed that gate since its first code commit; nobody had run it (see Task 7f, the sweep).
- `tests/test-sycl-dequant-f16-aos-plan-source.py` rejects the pre-task declaration line.
- The `loaded.layout == GGML_LAYOUT_SOA` conjunct is redundant (the function refuses any other layout before the
  branches). Kept as a pinned restatement (lead).

*Device results, one run per arm, B50 unless said, zero kernel fault lines, `Shmem` 8 GB.* At `659b71ba0` and
again at `15b61e99a` (the build with the identity check; round 3 changes one Python file):
- A3 alone: rc 1, 0 abort lines, 0 refusals, `NaN ... CPU=-nan` (Task 6f-7). The identity check does not refuse
  the case, so the copied handle does resolve to the pointer the kernel reads.
- `test-backend-ops -o MUL_MAT`, every case: 1994 of 1996, 0 abort lines, 0 refusals. The second failure is the
  large f16 case (`n=2105344`, status -2), the same as before this task.
- Mistral gate on both cards: pass. GPT-OSS gate, no `-c`: rc 0, one answer line, no device loss.

*State a refusal leaves behind (quality review, traced from the code):* nothing new. The two known items are
recorded under Task 6f-5 below.

*Not taken:* a new query-site enum member for the arm; the call site's line in the helper's error text.

*Merged-tree gate at `5c6f9d379` (2026-11-22, full rebuild rc 0, one run per arm, zero kernel fault lines, `Shmem`
8 GB after each model run):* `test-sycl-select-unselected-branch` PASS on both cards; the Q1/NVFP4 lifecycle oracle
PASS on both cards; the Mistral gate passes on both cards; the GPT-OSS gate rc 0 with one answer line and no device
loss on the B50 without `-c` and on the B70. The source-contract sweep of the merged tree waits for Task 7f's
interpreter fix (see there: under the old interpreter 128 of its tests report Skipped).

---

### Task 6f-5: An unwind out of the per-expert prompt loop keeps its leases until the submitted kernels finish (recorded 2026-11-22)

**Track:** F, after Task 6f-3 (same file). **Depends on:** Tasks 6f-2, 6f-3. **Not a Stage 1 exit gate.**
**Status:** recorded from Task 6f-2's step 5 and its spec review; written out to the Task Detail Standard before it
starts.
**Also in scope (recorded 2026-11-22 from Task 6f-3's quality review, traced from the code, not run):**
- A refusal that unwinds out of MUL_MAT's op call leaves the weight entry's per-op pin flag set
  (`entry.pinned = true` in `unified-cache.cpp`) until the next successful unpin of that entry.
  `weight_entry_reclaimable` does not read the flag, so teardown still reclaims the entry; what is lost is the
  entry's evictability in between. Nothing is corrupted.
- `g_mul_mat_exc_ctx.active` stays set after such an unwind. It is thread-local, every entry of
  `ggml_sycl_op_mul_mat` resets it and only that function's own `sycl::exception` handler reads it, so nothing
  carries into the next graph. A scope guard would make both exact.
- `mem_handle`'s copy of a non-owning `DIRECT` handle is a silent non-owning copy: the type gives a caller no
  way to ask "does this copy hold the bytes" short of knowing the kind. Task 6f-3's arm refuses the kind by
  name; a query on the handle (`owns_allocation()` exists for `DIRECT`) would let callers ask.
**What is known (at `8a1de2f51`, Task 6f-2's branch):**
- Task 6f-2 turned the first prompt-staging failure in `ggml_sycl_mul_mat_id` into a refusal. That site runs
  before any expert kernel is submitted.
- Two more staging-failure sites sit inside the per-expert loop and still call `GGML_ABORT`. The spec review
  placed them: they allocate only when the first site was skipped (the MXFP4 SOA f16 arm in a oneDNN build), and
  no `test-backend-ops` case reaches them.
- They cannot simply throw. Kernels for earlier experts are already in flight, and an unwind would destroy
  `pp_gpu_leases` (a plain vector of `mem_handle`, retained on the normal path only at the end) and the oneDNN
  scratch claim's weight, activation and output owners while those kernels still read them.
- An existing throw in the same loop, `retained prompt secondary executor refused exact handle`, already has that
  exposure today. That is a use-after-release, not an abort, and it is the reason this is a task and not a note.
**Direction (lead):** every exit from the loop by exception hands the leases and the scratch owners to
`retain_handles_until_event` on a barrier of the stream before it leaves; no host wait. With that in place the two
abort sites become refusals, as the first one is.
**Done when:** a source contract pins that no throw between the loop's first submission and its normal retention
leaves the function without retaining; the two sites throw `ggml_sycl_fallback_error`; the GPT-OSS B50 gate and
both Mistral gates pass.

---

### Task 6f-6: `MUL_MAT` admits a one-plane non-F32 src1 for a reordered weight (recorded 2026-11-22)

**Track:** F, after Task 6f-3 (same file). **Not a Stage 1 exit gate.** No `test-backend-ops` case and no llama
graph reaches it: the `weights=1` cases all have an F32 src1, and no model feeds a non-F32 activation to a
weight matmul.
**Status:** recorded from Task 6f-2's quality review (traced from the code, not run); written out to the Task
Detail Standard before it starts.
**What is known (at Task 6f-2's branch):**
- Outside the f16 attention chain and the unified-kernel arm, `ggml_sycl_mul_mat_src1_has_reader` admits a
  non-F32 src1 with one plane. Only the arm that lands on the oneDNN AOS path
  (`ggml_sycl_op_mul_mat_sycl`) converts such a src1 by its type.
- DMMV, MMVQ and MMQ require an F32 src1 in their own eligibility checks, and the generic BLAS fallback does
  too. For a weight in COALESCED or SOA layout the orchestrator prefers the oneDNN AOS arm, sees the layout
  mismatch, picks a DMMV or MMVQ kernel, and that pick is rejected for the src1 type. The decision comes back
  invalid and the dispatch ends in `GGML_ABORT("MUL_MAT dispatch failed")`.
- The XMX GEMM arm (`use_xmx`, opt-in) has no src1 type check: a quantized weight with an F16 src1 could be
  read as float there. Whether the default build compiles that arm in was not checked.
- Also from the review, older than Task 6f-2: `is_unified_kernel_enabled_for_device` queries the device on
  every call, and its one-time log is guarded by a plain `static bool` that scheduler threads can now reach
  through `supports_op`.
**Direction (lead):** the layout ruling decides it. A reordered weight is the loaded layout, so the answer is not
to convert the weight for the oneDNN arm and not to widen what DMMV reads; `supports_op` declines the src1 type
that no kernel for that layout reads, by asking the orchestrator's own decision for the node (as Task 6f-2 does
for BF16: an activation type no kernel reads runs elsewhere, and the kernel is written when a model needs it).
The XMX arm gets the same src1 check as the unified arm. The device query is cached per device at backend init.
**Done when:** a source contract pins that every arm reachable from the default route either converts src1 by
type or is declined for a non-F32 src1; the Mistral and GPT-OSS gates pass.

---

### Task 6f-7: `get_tensor` returns ggml's bytes for a weight stored as SOA (written 2026-11-22)

**Track:** F, after Task 6f-3 (same file). **Depends on:** Task 6f-3 merged. **Blocks:** Task 6f-4.
**Found by:** Task 6f-3's device run. The A3 case no longer aborts; it prints FAIL with
`NaN at index 3 (SYCL0=-31.095451 CPU=nan)`. The SYCL value is finite and the CPU reference is NaN.

**Description:** `ggml_backend_sycl_buffer_set_tensor` may reorder a whole quantized weight on the CPU before the
upload: SOA (one plane per block field) for Q4_0, Q6_K, Q8_0 and MXFP4 where the layout policy says so, and it
records that in `extra->optimized_feature` (`mark_soa_pretransformed`) and `extra->layout`. The lazy in-place
reorder `reorder_tensor_to_soa` sets the same record. `ggml_backend_sycl_buffer_get_tensor` copies the stored
bytes with no layout handling on any path, so a reader gets plane bytes where ggml's block bytes are expected. No
inverse exists anywhere in the backend. Readers of weight bytes: `ggml_backend_graph_copy` (the CPU reference of
`test-backend-ops`, which is why A3's reference is NaN), `llama_tensor_rows_to_f32` (`src/llama-model.cpp:5333`,
token-embedding rows, used by the mtmd helpers), `gguf_write_to_file`, the scheduler's input copies and
`common/debug.cpp:207`. The stored layout is the backend's own business; the buffer interface speaks ggml's
layout. This task makes the read return it. The stored weight is not converted, moved or re-routed.

**File scope:**
- Create: `ggml/src/ggml-sycl/soa-readback.hpp` (pure C++ over `ggml.h`)
- Create: `tests/test-sycl-soa-readback.cpp`; Modify: `tests/CMakeLists.txt` (register it after the
  `test-sycl-ubatch-ring-plan` block, which ends near `:4425`)
- Modify: `ggml/src/ggml-sycl/ggml-sycl.cpp`: `ggml_backend_sycl_buffer_get_tensor` (`:45879` on Task 6f-3's
  branch; find it by name) and its forward declarations, if any
- Create: `ggml/src/ggml-sycl/tests/test-weight-readback-layout.cpp`; Modify:
  `ggml/src/ggml-sycl/CMakeLists.txt` (register it after `sycl-select-unselected-branch`, `:6969-6985`)

**Acceptance criteria:**
- [ ] `test-sycl-soa-readback` (host-only) passes: for the five types of `soa-reorder-types.hpp` the inverse
      rebuilds every tested window of the AOS image from an SOA image the test built from the block structs.
- [ ] The plane table and `ggml_sycl_soa_reorder_supported_type` name the same types (the same test, over the
      whole `ggml_type` enum).
- [ ] `sycl-weight-readback-layout` (device, run by the lead, once per card): all cases pass. On the tree
      before the `get_tensor` edit the same binary fails for at least `q6_K` (the lead's RED run; it is the proof
      that the cases exercise a reordered weight on this build).
- [ ] Lead: the A3 case prints OK; `-o MUL_MAT` has one failing case, F2; the Mistral gates and the GPT-OSS B50
      gate pass.
- [ ] No wait is added to a path that had none; no allocation outside the unified cache apart from one
      function-local `std::vector` (host scratch, see Gotchas); `scripts/check-sycl-alloc-zone-contract.py`
      passes.

**Implementation guide:**

*Cycle 1: the plane table and its inverse (host only).*

1. **Test.** Create `tests/test-sycl-soa-readback.cpp`:

```cpp
//
// Host-only gate for the inverse of the AOS->SOA weight reorder (ggml/src/ggml-sycl/soa-readback.hpp).
//
// The SYCL backend may store a quantized weight as SOA: one plane per block field, each plane holding that field
// of every block in block order. A reader of the tensor must get ggml's block bytes back, so get_tensor rebuilds
// them with ggml_sycl_soa_to_aos_window. This test builds the SOA image from the block structs of ggml-common.h
// (field by field, never from the header's numbers), asks the inverse for windows of the AOS image, and compares.
// It also holds the header's plane table to the one list of SOA types (soa-reorder-types.hpp).
//
// No SYCL device, queue or backend library is touched.
//

#include "ggml-sycl/soa-readback.hpp"
#include "ggml-sycl/soa-reorder-types.hpp"
#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char * type_name, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s: %s\n", type_name, what);
        ++g_failures;
    }
}

void append(std::vector<uint8_t> & out, const void * src, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    out.insert(out.end(), p, p + n);
}

template <typename block_t> block_t block_at(const std::vector<uint8_t> & aos, size_t i) {
    block_t blk;
    std::memcpy(&blk, aos.data() + i * sizeof(block_t), sizeof(block_t));
    return blk;
}

// The SOA images, stated from the structs. Plane order as the fills in ggml-sycl.cpp document it:
// Q4_0 and Q8_0 [qs][d], Q4_K [qs][scales][dm], Q6_K [ql][qh][scales][d], MXFP4 [qs][e].
std::vector<uint8_t> soa_q4_0(const std::vector<uint8_t> & aos) {
    const size_t         n = aos.size() / sizeof(block_q4_0);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_q4_0 b = block_at<block_q4_0>(aos, i);
        append(out, b.qs, sizeof(b.qs));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q4_0 b = block_at<block_q4_0>(aos, i);
        append(out, &b.d, sizeof(b.d));
    }
    return out;
}

std::vector<uint8_t> soa_q8_0(const std::vector<uint8_t> & aos) {
    const size_t         n = aos.size() / sizeof(block_q8_0);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_q8_0 b = block_at<block_q8_0>(aos, i);
        append(out, b.qs, sizeof(b.qs));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q8_0 b = block_at<block_q8_0>(aos, i);
        append(out, &b.d, sizeof(b.d));
    }
    return out;
}

std::vector<uint8_t> soa_q4_k(const std::vector<uint8_t> & aos) {
    const size_t         n = aos.size() / sizeof(block_q4_K);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_q4_K b = block_at<block_q4_K>(aos, i);
        append(out, b.qs, sizeof(b.qs));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q4_K b = block_at<block_q4_K>(aos, i);
        append(out, b.scales, sizeof(b.scales));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q4_K b = block_at<block_q4_K>(aos, i);
        append(out, &b.data.dm, sizeof(b.data.dm));
    }
    return out;
}

std::vector<uint8_t> soa_q6_k(const std::vector<uint8_t> & aos) {
    const size_t         n = aos.size() / sizeof(block_q6_K);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_q6_K b = block_at<block_q6_K>(aos, i);
        append(out, b.ql, sizeof(b.ql));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q6_K b = block_at<block_q6_K>(aos, i);
        append(out, b.qh, sizeof(b.qh));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q6_K b = block_at<block_q6_K>(aos, i);
        append(out, b.scales, sizeof(b.scales));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_q6_K b = block_at<block_q6_K>(aos, i);
        append(out, &b.d, sizeof(b.d));
    }
    return out;
}

std::vector<uint8_t> soa_mxfp4(const std::vector<uint8_t> & aos) {
    const size_t         n = aos.size() / sizeof(block_mxfp4);
    std::vector<uint8_t> out;
    for (size_t i = 0; i < n; ++i) {
        const block_mxfp4 b = block_at<block_mxfp4>(aos, i);
        append(out, b.qs, sizeof(b.qs));
    }
    for (size_t i = 0; i < n; ++i) {
        const block_mxfp4 b = block_at<block_mxfp4>(aos, i);
        append(out, &b.e, sizeof(b.e));
    }
    return out;
}

struct type_case {
    ggml_type    type;
    const char * name;
    std::vector<uint8_t> (*to_soa)(const std::vector<uint8_t> &);
};

const type_case CASES[] = {
    { GGML_TYPE_Q4_0,  "q4_0",  soa_q4_0  },
    { GGML_TYPE_Q8_0,  "q8_0",  soa_q8_0  },
    { GGML_TYPE_Q4_K,  "q4_K",  soa_q4_k  },
    { GGML_TYPE_Q6_K,  "q6_K",  soa_q6_k  },
    { GGML_TYPE_MXFP4, "mxfp4", soa_mxfp4 },
};

constexpr size_t  N_BLOCKS   = 7;
constexpr size_t  GUARD      = 16;
constexpr uint8_t GUARD_BYTE = 0xA5;

void run_type(const type_case & tc) {
    const size_t block_bytes = ggml_type_size(tc.type);

    ggml_sycl_soa_plane_table table{};
    check(ggml_sycl_soa_plane_table_for_type(tc.type, &table), tc.name, "the type has no plane table");
    check(table.block_bytes == block_bytes, tc.name, "block_bytes is not ggml_type_size");
    // The planes are a partition of the block: every byte of the block belongs to exactly one plane.
    std::vector<int> owners(block_bytes, 0);
    for (size_t p = 0; p < table.n_planes; ++p) {
        for (size_t i = 0; i < table.planes[p].width; ++i) {
            const size_t at = table.planes[p].aos_offset + i;
            if (at < block_bytes) {
                ++owners[at];
            } else {
                check(false, tc.name, "a plane leaves the block");
            }
        }
    }
    for (size_t i = 0; i < block_bytes; ++i) {
        check(owners[i] == 1, tc.name, "the planes do not partition the block");
    }

    std::vector<uint8_t> aos(N_BLOCKS * block_bytes);
    uint32_t             s = 0x9E3779B9u + (uint32_t) tc.type;
    for (auto & b : aos) {
        s = s * 1664525u + 1013904223u;
        b = (uint8_t) (s >> 24);
    }
    const std::vector<uint8_t> soa = tc.to_soa(aos);
    check(soa.size() == aos.size(), tc.name, "the SOA image is not as large as the AOS image");
    if (soa.size() != aos.size()) {
        return;
    }

    const size_t offsets[] = { 0, 1, block_bytes - 1, block_bytes, block_bytes + 5, 3 * block_bytes, aos.size() };
    const size_t sizes[]   = { 0, 1, block_bytes - 1, block_bytes, block_bytes + 1, 2 * block_bytes + 3, aos.size() };
    for (size_t offset : offsets) {
        for (size_t size : sizes) {
            if (offset + size > aos.size()) {
                continue;
            }
            std::vector<uint8_t> got(size + 2 * GUARD, GUARD_BYTE);
            uint8_t *            dst = got.data() + GUARD;
            check(ggml_sycl_soa_to_aos_window(tc.type, soa.data(), N_BLOCKS, offset, size, dst), tc.name,
                  "a window inside the image was refused");
            check(std::memcmp(got.data() + GUARD, aos.data() + offset, size) == 0, tc.name,
                  "the window does not hold the AOS bytes");
            for (size_t i = 0; i < GUARD; ++i) {
                check(got[i] == GUARD_BYTE && got[GUARD + size + i] == GUARD_BYTE, tc.name,
                      "the inverse wrote outside the window");
            }
        }
    }

    uint8_t untouched = GUARD_BYTE;
    check(!ggml_sycl_soa_to_aos_window(tc.type, soa.data(), N_BLOCKS, aos.size(), 1, &untouched), tc.name,
          "a window past the image was accepted");
    check(untouched == GUARD_BYTE, tc.name, "a refused window wrote to dst");
}

}  // namespace

int main() {
    for (const type_case & tc : CASES) {
        run_type(tc);
    }
    // One list of SOA types: the plane table has exactly the types the reorder table has.
    for (int t = 0; t < (int) GGML_TYPE_COUNT; ++t) {
        ggml_sycl_soa_plane_table table{};
        const bool                has_planes = ggml_sycl_soa_plane_table_for_type((ggml_type) t, &table);
        if (has_planes != ggml_sycl_soa_reorder_supported_type((ggml_type) t)) {
            std::fprintf(stderr, "FAIL: ggml_type %d: plane table %d, reorder table %d\n", t, (int) has_planes,
                         (int) ggml_sycl_soa_reorder_supported_type((ggml_type) t));
            ++g_failures;
        }
    }
    uint8_t byte = 0;
    if (ggml_sycl_soa_to_aos_window(GGML_TYPE_F32, &byte, 1, 0, 1, &byte)) {
        std::fprintf(stderr, "FAIL: f32 has no SOA layout and was accepted\n");
        ++g_failures;
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "test-sycl-soa-readback: %d checks failed\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "test-sycl-soa-readback: PASS\n");
    return 0;
}
```

   Register it in `tests/CMakeLists.txt`, directly after the `test-sycl-ubatch-ring-plan` block and inside the
   same kind of guard:

```cmake
# Inkling plan, Task 6f-7: host-only gate for the inverse of the AOS->SOA weight reorder
# (ggml/src/ggml-sycl/soa-readback.hpp), which ggml_backend_sycl_buffer_get_tensor uses to return ggml's block
# bytes for a weight stored as SOA. Pure C++ over ggml.h and the block structs: no device, no backend library.
if (GGML_SYCL)
    llama_build(test-sycl-soa-readback.cpp)
    target_include_directories(test-sycl-soa-readback PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    llama_test(test-sycl-soa-readback)
    set_tests_properties(test-sycl-soa-readback PROPERTIES
        LABELS "sycl;host"
        TIMEOUT 60)
endif()
```

   RED: create `ggml/src/ggml-sycl/soa-readback.hpp` with the two structs and both functions declared as below
   but with bodies `return false;`. Build only this target and run it:
   `./scripts/sycl-build.sh test-sycl-soa-readback && ./build/bin/test-sycl-soa-readback; echo rc=$?`.
   Expected: `rc=1`, with `FAIL: q4_0: the type has no plane table` among the lines. Keep the output for the
   report. Do not commit the stub.

2. **Implement.** `ggml/src/ggml-sycl/soa-readback.hpp`, complete:

```cpp
//
// The inverse of the AOS->SOA weight reorder, for reading a weight back.
//
// set_tensor may store a quantized weight as SOA: every field of the block becomes one plane, and a plane holds
// that field of all blocks in block order. The planes follow each other without padding, so the SOA image of n
// blocks is exactly as large as their AOS image. ggml_backend_tensor_get returns ggml's block bytes, so a read
// of an SOA weight rebuilds them from the planes.
//
// ggml_sycl_soa_plane_table_for_type lists, for each type of soa-reorder-types.hpp, the planes in SOA order with
// the field's offset inside the AOS block. The fills in ggml-sycl.cpp (reorder_q4_0_cpu, reorder_q8_0_cpu,
// reorder_q4_k_cpu, reorder_q6_k_cpu, reorder_mxfp4_cpu and their device forms) write this layout.
// tests/test-sycl-soa-readback.cpp holds the numbers to the block structs and this table to that type list.
//
// Pure C++ over the ggml_type enum: usable from a host-only test.
//
#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

struct ggml_sycl_soa_plane {
    size_t aos_offset;  // offset of the field inside one AOS block
    size_t width;       // bytes of the field per block
};

struct ggml_sycl_soa_plane_table {
    const ggml_sycl_soa_plane * planes;       // in SOA order
    size_t                      n_planes;
    size_t                      block_bytes;  // size of one AOS block = sum of the widths
};

inline bool ggml_sycl_soa_plane_table_for_type(ggml_type type, ggml_sycl_soa_plane_table * table) {
    // Each entry is { offset in the AOS block, width }. Plane order: Q4_0 and Q8_0 qs, d; Q4_K qs, scales, dm;
    // Q6_K ql, qh, scales, d; MXFP4 qs, e.
    static constexpr ggml_sycl_soa_plane q4_0[] = {
        { 2, 16 },
        { 0, 2  }
    };
    static constexpr ggml_sycl_soa_plane q8_0[] = {
        { 2, 32 },
        { 0, 2  }
    };
    static constexpr ggml_sycl_soa_plane q4_k[] = {
        { 16, 128 },
        { 4,  12  },
        { 0,  4   }
    };
    static constexpr ggml_sycl_soa_plane q6_k[] = {
        { 0,   128 },
        { 128, 64  },
        { 192, 16  },
        { 208, 2   }
    };
    static constexpr ggml_sycl_soa_plane mxfp4[] = {
        { 1, 16 },
        { 0, 1  }
    };
    switch (type) {
        case GGML_TYPE_Q4_0:
            *table = { q4_0, 2, 18 };
            return true;
        case GGML_TYPE_Q8_0:
            *table = { q8_0, 2, 34 };
            return true;
        case GGML_TYPE_Q4_K:
            *table = { q4_k, 3, 144 };
            return true;
        case GGML_TYPE_Q6_K:
            *table = { q6_k, 4, 210 };
            return true;
        case GGML_TYPE_MXFP4:
            *table = { mxfp4, 2, 17 };
            return true;
        default:
            return false;
    }
}

// Writes bytes [window_offset, window_offset + window_size) of the AOS image of n_blocks blocks to dst, reading
// the SOA image of the same n_blocks blocks at soa. Returns false, and writes nothing, for a type without a
// plane table or a window that leaves the image.
inline bool ggml_sycl_soa_to_aos_window(ggml_type    type,
                                        const void * soa,
                                        size_t       n_blocks,
                                        size_t       window_offset,
                                        size_t       window_size,
                                        void *       dst) {
    ggml_sycl_soa_plane_table table{};
    if (!ggml_sycl_soa_plane_table_for_type(type, &table)) {
        return false;
    }
    const size_t image_bytes = n_blocks * table.block_bytes;
    if (window_offset > image_bytes || window_size > image_bytes - window_offset) {
        return false;
    }
    if (window_size == 0) {
        return true;
    }
    const uint8_t * src         = static_cast<const uint8_t *>(soa);
    uint8_t *       out         = static_cast<uint8_t *>(dst);
    const size_t    window_end  = window_offset + window_size;
    const size_t    block_first = window_offset / table.block_bytes;
    const size_t    block_last  = (window_end - 1) / table.block_bytes;  // inclusive
    size_t          plane_base  = 0;
    for (size_t p = 0; p < table.n_planes; ++p) {
        const ggml_sycl_soa_plane & plane = table.planes[p];
        for (size_t b = block_first; b <= block_last; ++b) {
            // The field of block b is AOS bytes [field_begin, field_end); copy its part inside the window.
            const size_t field_begin = b * table.block_bytes + plane.aos_offset;
            const size_t field_end   = field_begin + plane.width;
            const size_t lo          = field_begin > window_offset ? field_begin : window_offset;
            const size_t hi          = field_end < window_end ? field_end : window_end;
            if (lo < hi) {
                std::memcpy(out + (lo - window_offset), src + plane_base + b * plane.width + (lo - field_begin),
                            hi - lo);
            }
        }
        plane_base += n_blocks * plane.width;
    }
    return true;
}
```

   Run: `./scripts/sycl-build.sh test-sycl-soa-readback && ./build/bin/test-sycl-soa-readback; echo rc=$?`.
   Expected: `test-sycl-soa-readback: PASS`, `rc=0`.

   **Commit 1:**
   `sycl: the SOA plane table and its inverse, with a host test`, paths
   `ggml/src/ggml-sycl/soa-readback.hpp tests/test-sycl-soa-readback.cpp tests/CMakeLists.txt`.

*Cycle 2: `get_tensor` uses it.*

3. **Test.** Create `ggml/src/ggml-sycl/tests/test-weight-readback-layout.cpp`:

```cpp
//
// ggml_backend_tensor_get returns the bytes ggml_backend_tensor_set was given.
//
// The SYCL backend may store a quantized weight in another order than ggml's block layout (SOA: one plane per
// block field). That is the backend's own business: a reader of the tensor gets ggml's bytes. test-backend-ops
// builds its CPU reference from such a read (ggml_backend_graph_copy), and llama reads token-embedding rows the
// same way.
//
// Per case: a [N_COLS, n_rows] weight in a buffer marked GGML_BACKEND_BUFFER_USAGE_WEIGHTS, written whole, then
// read back whole, as one row, as a window that starts and ends inside blocks, as its last three bytes, and
// through a view of three rows. F32 has one layout, so its case is the positive control of the harness: it
// passes on any build. Whether a quantized type is stored reordered is the backend's decision per device and
// the test does not ask; on a build where set_tensor reorders and get_tensor does not invert, those cases fail.
// The last case is larger than one readback chunk (32 MiB), so the chunk walk is covered.
//
// SYCL backend only, no scheduler, no model, no compute. Exit 77 when no SYCL device is visible.
//

#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-sycl.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int64_t N_COLS     = 4608;  // the weight shape of the test-backend-ops case that showed the defect
constexpr size_t  GUARD      = 64;
constexpr uint8_t GUARD_BYTE = 0xA5;

struct type_case {
    ggml_type    type;
    const char * name;
    int64_t      n_rows;
};

const type_case CASES[] = {
    { GGML_TYPE_F32,   "f32",             1000 },
    { GGML_TYPE_Q4_0,  "q4_0",            1000 },
    { GGML_TYPE_Q8_0,  "q8_0",            1000 },
    { GGML_TYPE_Q4_K,  "q4_K",            1000 },
    { GGML_TYPE_Q6_K,  "q6_K",            1000 },
    { GGML_TYPE_MXFP4, "mxfp4",           1000 },
    { GGML_TYPE_Q6_K,  "q6_K-two-chunks", 9000 }, // 34.0 MB: more than one 32 MiB readback chunk
};

// Reads [offset, offset + size) of t and compares it with want. Returns true on a match.
bool read_matches(const ggml_tensor * t,
                  size_t              offset,
                  size_t              size,
                  const uint8_t *     want,
                  const char *        case_name,
                  const char *        what) {
    std::vector<uint8_t> got(size + 2 * GUARD, GUARD_BYTE);
    ggml_backend_tensor_get(t, got.data() + GUARD, offset, size);
    for (size_t i = 0; i < GUARD; ++i) {
        if (got[i] != GUARD_BYTE || got[GUARD + size + i] != GUARD_BYTE) {
            std::fprintf(stderr, "FAIL: %s, %s: the read wrote outside its destination\n", case_name, what);
            return false;
        }
    }
    for (size_t i = 0; i < size; ++i) {
        if (got[GUARD + i] != want[i]) {
            std::fprintf(stderr, "FAIL: %s, %s: byte %zu of %zu is 0x%02x, want 0x%02x\n", case_name, what, i, size,
                         (unsigned) got[GUARD + i], (unsigned) want[i]);
            return false;
        }
    }
    return true;
}

// Returns 0 on pass, 1 on failure.
int run_case(ggml_backend_t backend, const type_case & tc) {
    ggml_init_params params = {
        /*.mem_size   =*/ggml_tensor_overhead() * 4,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        std::fprintf(stderr, "FAIL: %s: ggml_init failed\n", tc.name);
        return 1;
    }
    ggml_tensor * w = ggml_new_tensor_2d(ctx, tc.type, N_COLS, tc.n_rows);
    ggml_set_name(w, (std::string("w_") + tc.name).c_str());
    const size_t  row_bytes = w->nb[1];
    ggml_tensor * rows      = ggml_view_2d(ctx, w, N_COLS, 3, row_bytes, 2 * row_bytes);
    ggml_set_name(rows, "rows_2_to_4");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        std::fprintf(stderr, "FAIL: %s: ggml_backend_alloc_ctx_tensors failed\n", tc.name);
        ggml_free(ctx);
        return 1;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Deterministic bytes. The round trip is about bytes, so the blocks need not decode to sane values.
    std::vector<uint8_t> want(ggml_nbytes(w));
    uint32_t             s = 0x9E3779B9u + (uint32_t) tc.type;
    for (auto & b : want) {
        s = s * 1664525u + 1013904223u;
        b = (uint8_t) (s >> 24);
    }
    ggml_backend_tensor_set(w, want.data(), 0, want.size());
    ggml_backend_synchronize(backend);

    const size_t block_bytes = ggml_type_size(tc.type);
    const size_t win_offset  = row_bytes + 5;
    const size_t win_size    = 3 * block_bytes + 7;
    bool         ok          = true;
    ok                       = read_matches(w, 0, want.size(), want.data(), tc.name, "whole tensor") && ok;
    ok = read_matches(w, 3 * row_bytes, row_bytes, want.data() + 3 * row_bytes, tc.name, "row 3") && ok;
    ok = read_matches(w, win_offset, win_size, want.data() + win_offset, tc.name, "window inside blocks") && ok;
    ok = read_matches(w, want.size() - 3, 3, want.data() + want.size() - 3, tc.name, "last three bytes") && ok;
    ok = read_matches(rows, 0, ggml_nbytes(rows), want.data() + 2 * row_bytes, tc.name, "view of rows 2 to 4") && ok;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (ok) {
        std::fprintf(stderr, "  ok: %s (%zu bytes)\n", tc.name, want.size());
    }
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    if (ggml_backend_sycl_get_device_count() <= 0) {
        std::fprintf(stderr,
                     "SKIP: no SYCL device available -- NO DEVICE WORK WAS PERFORMED.\n"
                     "      source /opt/intel/oneapi/setvars.sh --force and re-run.\n");
        return LLAMA_TEST_EXIT_SKIP;
    }
    ggml_backend_t backend = ggml_backend_sycl_init(0);
    if (!backend) {
        // A device was counted, so a failed init is a broken backend, not a missing device.
        std::fprintf(stderr, "FAIL: a SYCL device was counted but ggml_backend_sycl_init(0) failed\n");
        return 1;
    }

    const int n_cases  = (int) (sizeof(CASES) / sizeof(CASES[0]));
    int       failures = 0;
    for (const type_case & tc : CASES) {
        failures += run_case(backend, tc);
    }
    ggml_backend_free(backend);

    if (failures > 0) {
        std::fprintf(stderr, "test-sycl-weight-readback-layout: %d of %d cases failed\n", failures, n_cases);
        return 1;
    }
    std::fprintf(stderr, "test-sycl-weight-readback-layout: PASS\n");
    return 0;
}
```

   Register it in `ggml/src/ggml-sycl/CMakeLists.txt` directly after the `sycl-select-unselected-branch`
   registration (before the comment `# Persistent-worker graph-boundary reset proof.`):

```cmake
# test-sycl-weight-readback-layout: ggml_backend_tensor_get returns the bytes ggml_backend_tensor_set was given,
# also for a weight the backend stores reordered (SOA). Set and get only: no graph, no model, at most 34 MB of
# device memory per case, so it carries no model/cache/mem-handle label and the sweep runs it. It submits device
# copies, so the registration pins the validation card (level_zero:1); run the binary under level_zero:0 for the
# B70. Exits 77 when no device is visible.
add_executable(test-sycl-weight-readback-layout
    tests/test-weight-readback-layout.cpp
)
target_include_directories(test-sycl-weight-readback-layout PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(test-sycl-weight-readback-layout PRIVATE ggml-base ggml ggml-sycl)
set_target_properties(test-sycl-weight-readback-layout PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME sycl-weight-readback-layout COMMAND test-sycl-weight-readback-layout)
set_tests_properties(sycl-weight-readback-layout PROPERTIES
    LABELS "sycl;graph;device"
    ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:1;LD_LIBRARY_PATH=/opt/intel/oneapi/redist/lib:$ENV{LD_LIBRARY_PATH}"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 300)
```

   RED is a device run, so the lead makes it. Build the whole tree with the test and the registration in place
   and `get_tensor` untouched (`./scripts/sycl-build.sh`; `BUILD_RC=0`), do not commit, and message the lead
   `RED build ready` with the build log path. Edit nothing until the lead answers. The lead runs
   `ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-weight-readback-layout` once.
   Expected: `ok: f32`, a `FAIL:` line for `q6_K` at least, exit 1. The lead sends back the list of failing
   cases; it goes into the commit message.

4. **Implement.** In `ggml/src/ggml-sycl/ggml-sycl.cpp`:

   a. Add `#include "soa-readback.hpp"` with the other local includes (alphabetical position, after
      `"soa-reorder-types.hpp"` if that one is included there; otherwise next to the `common.hpp` include).

   b. Rename the existing function. Its body stays byte for byte; only the name and the comment change:

```cpp
// Copies bytes [offset, offset + size) of the tensor's range in its buffer to host memory, as they are stored.
// For a weight the backend stores reordered these are not ggml's block bytes: ggml_backend_sycl_buffer_get_tensor
// is the reader that returns those.
static void ggml_sycl_buffer_read_stored_bytes(ggml_backend_buffer_t buffer,
                                               const ggml_tensor *   tensor,
                                               void *                data,
                                               size_t                offset,
                                               size_t                size) try {
    // ... the body of today's ggml_backend_sycl_buffer_get_tensor, unchanged, including its closing
    //     `} catch (const sycl::exception & exc) { ... std::exit(1); }`
```

      The log strings inside keep saying `buffer_get_tensor`: they name the operation the user asked for.

   c. Directly after it, the new reader:

```cpp
// The record of what the bytes at root->data hold. set_tensor (a CPU reorder before the upload) and
// reorder_tensor_to_soa (in place, on first use) both set it. It is read from the root tensor: a view shares its
// root's bytes, and the root's own record needs no owner lookup.
static reorder_mode ggml_sycl_stored_reorder_mode(const ggml_tensor * root) {
    const ggml_tensor_extra_gpu * extra = static_cast<const ggml_tensor_extra_gpu *>(root->extra);
    return extra ? extra->optimized_feature.get_reorder() : reorder_mode::NONE;
}

// One read of an SOA weight stages at most this much on the host before it is rebuilt into the caller's memory.
constexpr size_t k_soa_readback_chunk_bytes = 32ull * 1024 * 1024;

// The buffer interface speaks ggml's layout: a read returns the tensor's block bytes whatever order the backend
// stores them in. For an SOA weight the block range that covers the request is read plane by plane and rebuilt
// (soa-readback.hpp). Every other tensor is read as stored.
static void ggml_backend_sycl_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                const ggml_tensor *   tensor,
                                                void *                data,
                                                size_t                offset,
                                                size_t                size) {
    const ggml_tensor * root   = tensor->view_src ? tensor->view_src : tensor;
    const reorder_mode  stored = ggml_sycl_stored_reorder_mode(root);
    if (size == 0 || stored != reorder_mode::SOA) {
        if (stored != reorder_mode::NONE && stored != reorder_mode::SOA) {
            static std::atomic<bool> warned{ false };
            if (!warned.exchange(true)) {
                GGML_LOG_WARN("[SYCL] get_tensor: '%s' is stored in reorder mode %d, which has no inverse; the bytes "
                              "returned are the stored bytes, not ggml's block layout (reported once)\n",
                              root->name, (int) stored);
            }
        }
        ggml_sycl_buffer_read_stored_bytes(buffer, tensor, data, offset, size);
        return;
    }

    ggml_sycl_soa_plane_table table{};
    const bool                has_table = ggml_sycl_soa_plane_table_for_type(root->type, &table);
    GGML_ASSERT(has_table && "a tensor recorded as SOA has a plane table (soa-reorder-types.hpp)");
    const size_t root_bytes = ggml_nbytes(root);
    GGML_ASSERT(root_bytes % table.block_bytes == 0);
    const size_t n_total   = root_bytes / table.block_bytes;
    const size_t aos_begin = (tensor->view_src ? tensor->view_offs : 0) + offset;
    GGML_ASSERT(aos_begin <= root_bytes && size <= root_bytes - aos_begin);
    const size_t aos_end      = aos_begin + size;
    const size_t block_first  = aos_begin / table.block_bytes;
    const size_t block_end    = (aos_end - 1) / table.block_bytes + 1;
    const size_t chunk_blocks = std::max<size_t>(1, k_soa_readback_chunk_bytes / table.block_bytes);

    // Host scratch for the SOA image of one chunk of blocks. It is filled and consumed inside this call.
    std::vector<uint8_t> image;
    for (size_t c0 = block_first; c0 < block_end; c0 += chunk_blocks) {
        const size_t n = std::min(chunk_blocks, block_end - c0);
        image.resize(n * table.block_bytes);
        size_t plane_base = 0;  // of the plane inside the stored tensor
        size_t image_pos  = 0;  // of the plane inside the chunk's image
        for (size_t p = 0; p < table.n_planes; ++p) {
            const size_t width = table.planes[p].width;
            ggml_sycl_buffer_read_stored_bytes(buffer, root, image.data() + image_pos, plane_base + c0 * width,
                                               n * width);
            plane_base += n_total * width;
            image_pos  += n * width;
        }
        const size_t chunk_begin = c0 * table.block_bytes;
        const size_t lo          = std::max(aos_begin, chunk_begin);
        const size_t hi          = std::min(aos_end, chunk_begin + n * table.block_bytes);
        const bool   rebuilt     = ggml_sycl_soa_to_aos_window(root->type, image.data(), n, lo - chunk_begin, hi - lo,
                                                               static_cast<uint8_t *>(data) + (lo - aos_begin));
        GGML_ASSERT(rebuilt && "the window lies inside the chunk it was cut from");
    }
}
```

   d. If a forward declaration of `ggml_backend_sycl_buffer_get_tensor` exists, it still fits (same signature).
      The interface table (`.get_tensor = ggml_backend_sycl_buffer_get_tensor`, near `:46703`) is unchanged.

   Build: `./scripts/sycl-build.sh`, `BUILD_RC=0`. Run the host gates:
   `./build/bin/test-sycl-soa-readback`, `python3 scripts/check-sycl-alloc-zone-contract.py`, and
   `ctest --test-dir build -R 'test-sycl-.*-source' --output-on-failure` (source contracts; no device).
   Report the head sha and the build log; the lead runs the device arms.

   **Commit 2:**
   `sycl: get_tensor returns ggml's bytes for a weight stored as SOA`, paths
   `ggml/src/ggml-sycl/ggml-sycl.cpp ggml/src/ggml-sycl/tests/test-weight-readback-layout.cpp
   ggml/src/ggml-sycl/CMakeLists.txt`. The message names the cases the lead's RED run saw fail.

**Lead arms (once each, under `GPU.lock`, selector pinned):** the device test on the B50 and on the B70; the A3
case alone; the whole `-o MUL_MAT` sweep; the Mistral gate on both cards; the GPT-OSS B50 gate without `-c`.

**Gotchas:**
- The three rules of the memory design that this edit touches: the stored weight keeps its layout (nothing is
  converted back on the device, nothing is re-uploaded); no allocation is taken from the device or from USM (the
  `std::vector` is plain host scratch, like the caller's own destination, which the existing path already reads
  into directly); no handle outlives the call. Do not add a cache of rebuilt bytes.
- The renamed function waits on the stream before each copy (`stream.wait_and_throw()`), as it did. The new
  reader calls it once per plane per chunk, so a read of an SOA weight repeats that wait on a queue that is
  already drained. That is not a new wait on a path that had none. Do not add any other wait.
- `get_tensor` runs for every logits read. The new prelude for a tensor that is not SOA is two loads and a
  compare; keep it that way. Do not call `get_effective_layout_mode` there: it answers for cache layouts whose
  `layout.data_ptr` is not `tensor->data` (XMX tiled), which is a different question.
- `ggml_nbytes` of a quantized tensor counts all blocks of all matrices, and `set_tensor` reorders the whole
  tensor as one image (`nrows = ggml_nrows(tensor)`), so one plane table walk covers a 3D expert tensor.
- COALESCED and the XMX tiled forms have no inverse here. The reader keeps today's behaviour for them and says
  so once at WARN (`GGML_LOG_INFO` is dropped at default verbosity). Task 6f-8 owns them.
- `ggml-common.h` needs `GGML_COMMON_DECL_CPP` defined before the include to declare the block structs
  (`tests/test-onednn-woq.cpp:13` does the same). In that mode the unions of the K blocks are named `data`, so
  the Q4_K scale pair is `b.data.dm`, not `b.dm`.
- The lead compiled the host test against the header above with `g++ -std=c++17 -Wall -Wextra` on 2026-11-22: it
  passes, and it fails for each of six mutants of the header (two planes swapped, a wrong field offset, a type
  list that differs from `soa-reorder-types.hpp`, a plane base that does not advance, a lost window clamp, a
  lost refusal). Both files are `clang-format-19` clean as written here.
- Never `clang-format-19 -i`; check with `clang-format-19 --dry-run -Werror` on the three new files only.
  `ggml-sycl.cpp` carries drift: format your own hunk by hand.
- Build with `TMPDIR` on the root disk and only when fewer than three `ninja` processes run. Scratch copies of
  the tree go under the task's temp folder and are deleted before the report.
- Line numbers above are from Task 6f-3's branch and move with its merge: find every site by name.

**DONE 2026-11-22, merged as `d558d0a14`** (task commits `9363848c1..651dd0844`, fourteen commits and one
merge of Task 7f). Spec review, then three quality reviews with a fix round after each; the last is PASS WITH
FINDINGS, all minor.

*The design changed during the task (lead ruling 2026-11-22).* The guide above decides the read from the
reorder record (`extra->optimized_feature`). That record answers another question: which layout a kernel last
resolved for the weight, and for a cache layout the bytes it describes are not in the tensor's own range at
all. A read needs to know the order of the bytes in the tensor's own range and nothing else. So:
- `ggml_tensor_extra_gpu::own_data_layout` (`common.hpp`) records the order of the bytes in the tensor's own
  range. Every path that writes that range sets it; the field's comment names every writer and the writers it
  does not cover (see Task 6f-9).
- `ggml_backend_sycl_buffer_get_tensor` decides from the ROOT extra's `own_data_layout` alone. It does not read
  the reorder record. A view reads through its root.
- `set_tensor_async` records ggml order only when it wrote the tensor's own range (`dst_is_own_range`: the
  storage-handle branch, or `dst_ptr == tensor->data`). A write that landed elsewhere leaves the record alone.
- A stored order with no inverse (COALESCED) is read as stored and reported once per tensor at WARN. The helper
  decides under its mutex and logs after releasing it, names the layout, and keys an unnamed tensor by type
  and size.
- `tests/test-sycl-own-data-layout-source.py` pins the reader's source of truth, counts every write of the
  field and pins where the async own-range flag is set, with a mutation self-test. Accepted as a limit of a
  text contract: an assignment wrapped in `if (true) { ... }` passes.
- A read-only test seam, `ggml_sycl::test_get_tensor_layout_records` (`ggml-sycl-test.hpp`), lets the device
  test print both records. Accepted: it reads two fields and changes nothing.

*Device results, one run per arm, zero kernel fault lines, `Shmem` 8 to 9 GB.*
- RED, B50, the tree before the `get_tensor` edit: `f32` and `q4_K` pass; `q4_0`, `q8_0`, `q6_K`, `mxfp4` and
  `q6_K` in two chunks fail every read (whole tensor, one row, a window inside blocks, the last three bytes, a
  view).
- At `d379ed84d`, B50 and B70: `PASS (9 cases, 9 reads after MUL_MAT)`. The five reordered cases print
  `record=soa own=soa`; `f32`, `q4_K` and the two `set_tensor_async` cases print `record=none own=aos`.
- Lead arms from the task build (the code before the review rounds, `9d7f6da30`), B50 unless said: the A3 case
  prints OK (this closes the criterion moved here from Task 6f-3); `-o MUL_MAT` 1995 of 1996, the one failure
  the large f16 case (`n=2105344`, Task 6g-2); Mistral gate on both cards and the GPT-OSS gate without `-c`
  pass.
*Merged tree at `d558d0a14`, one run per arm, zero kernel fault lines, `Shmem` 9 GB:* the readback test passes on both
cards with the same nine lines; the A3 case prints OK; the unselected-branch device test, the route oracle on both
cards, the Mistral gate on both cards and the GPT-OSS gate on both cards (B50 without `-c`) pass. Sweep: first
selection 200 of 208, the failed set exactly the eight of the baseline; second selection 22 of 22; none skipped.

*What the device test does not reach:* a tensor whose reorder record says SOA while its own range holds ggml
order. The cache-side record (`ggml_sycl_update_layout_from_cache`, `mark_soa_pretransformed`) is written only
when the unified cache materializes a weight it has registered, and a test tensor is not one. Two cases
written for it failed by design (`reorder record is none, want soa`) and were restated to what the async path
reaches: own range is ggml order before and after the MUL_MAT, and the read is byte-equal to the upload. The
reader's independence from the reorder record is held by the source contract only. A device vehicle needs a
test control that can set the record; Task 6f-9 owns it.

*Declined (lead):* a `Claude-Session:` trailer (not a convention here); a stricter default than ggml order for
a tensor no writer has recorded (every writer records, and the contract counts them).

---

### Task 6f-8: Readback of a weight stored COALESCED or XMX tiled (recorded 2026-11-22)

**Track:** F, after Task 6f-7 (same function). **Not a Stage 1 exit gate** unless the census of Task 6f-4 shows a
case that reaches it.
**Status:** recorded from the lead's reading of `set_tensor` for Task 6f-7; not run. Written out to the Task
Detail Standard before it starts.
**What is known (at Task 6f-3's branch):**
- When the layout policy answers COALESCED, `set_tensor` reorders Q4_0, Q8_0, Q6_K and MXFP4 on the CPU into
  word-major tiles (`reorder_*_coalesced_cpu`) and records `reorder_mode::COALESCED`. The Q8_0 form can be larger
  than the AOS bytes (`ggml_sycl_layout_bytes_for_tensor`), and the Q6_K form uses power-of-two tiles of at most
  32 blocks. `get_tensor` returns those bytes as they are. No inverse exists
  (`moe_loan_soa_inverse_exists` answers false).
- When a pre-converted XMX tiled layout exists for an MXFP4 tensor (`extra->xmx_tiled_ptr(device)`), `set_tensor`
  skips the upload into the tensor's own range (`Skipping SoA upload ... using pre-converted tiled layout`). A
  read of that tensor returns whatever the range held.
- After Task 6f-7 the reader warns once at WARN for a stored mode other than NONE and SOA. The XMX tiled skip
  leaves the mode at NONE, so it does not warn.
**Open, to settle first:** which default policies answer COALESCED for a weight buffer on the two cards, and
whether any reader in the plan's models reaches such a tensor (the token embedding, a `gguf` write, a
`test-backend-ops` case).
**Direction (lead):** the same shape as Task 6f-7: the read returns ggml's bytes and the stored layout stays. For
COALESCED that is an inverse per type, stated from the tile geometry and host-tested against the forward fill.
For the XMX tiled skip, either the tensor's own range is written as well (the layout ruling allows one layout
per weight, so this needs a decision) or the read is served from the tiled form by an inverse.
**Done when:** the device round-trip test of Task 6f-7 has a case per stored form and passes on both cards.

---

### Task 6f-9: A partial write into a reordered weight, and copies between SYCL buffers (recorded 2026-11-22)

**Track:** F, after Task 6f-7. **Not a Stage 1 exit gate.**
**Status:** recorded from the lead's reading of `set_tensor`; not run.
**What is known:**
- `set_tensor` reorders only a whole-tensor write (`offset == 0 && size == ggml_nbytes(tensor)`). Every write
  first resets the layout record to AOS (`reset_reorder`, `ggml_sycl_init_layout_info`). A partial write into a
  tensor stored as SOA therefore copies AOS bytes into plane positions and marks the whole tensor AOS: the
  untouched part is still SOA and is now read as AOS.
- `ggml_backend_sycl_buffer_cpy_tensor` and `ggml_backend_sycl_cpy_tensor_async` copy bytes between SYCL buffers.
  Whether they carry the source's layout record to the destination was not checked.
**Also in scope (recorded 2026-11-22 from Task 6f-7's reviews; traced from the code, not run; verify each
before writing the task out):**
- Writers of a tensor's own range that `own_data_layout` does not follow: the destination of
  `ggml_backend_sycl_buffer_cpy_tensor`; a partial `memset_tensor`; a partial `set_tensor` or
  `set_tensor_async`, which records ggml order for the whole range after writing part of it.
- `get_tensor_async` returns the stored bytes with no layout handling.
- Tied aliases share one extra, and a write through a view records on the view's extra while the reader asks
  the root's.
- `set_tensor_async` skips what `set_tensor` does before a write: `reset_reorder`,
  `ggml_sycl_init_layout_info`, the `layout_dirty` mark and the weight-mutation invalidation. Its catch block
  calls `std::exit(1)`.
- `ggml_backend_sycl_cpy_tensor_async` is not wired into the backend interface. `reorder_tensor_to_soa` and
  `convert_tensor_layout` look dead; if `reorder_tensor_to_soa` is live, its ordering against asynchronous
  memory operations on the same range is open.
- The `has_preconverted_tiled` branch of `set_tensor` skips the upload into the own range (Task 6f-8 has the
  read side).
- A mutable test control that sets the reorder record apart from the own range, so the device test can reach
  `record=soa own=aos` (Task 6f-7 could not).
**Direction (lead):** a partial write into a reordered tensor writes each block field into its plane (the forward
of Task 6f-7's table, by block range) and leaves the record alone; a copy between buffers carries the record with
the bytes.
**Done when:** the device round-trip test has a partial-write case, a buffer-copy case and a case whose
reorder record disagrees with its own range, and all pass.

---

### Task 6f-4: A census that reaches every case (lead)

**Track:** F (lead, GPU). **Depends on:** Tasks 6f-1, 6f-2, 6f-3, 6f-7 merged. Task 6f-5 is not required: no case
reaches its two sites. Task 6f-7 is required: until a weight read returns ggml's bytes, the CPU reference of a
`weights=1` case with a reordered weight is built from plane bytes and the case fails whatever the kernel does.
**Steps:**
1. `ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-backend-ops support -b SYCL0 > cases.txt`, then the
   printed names: `sed -E 's/^  ([A-Z0-9_]+)\(.*/\1/' cases.txt | sort -u`. Drive the per-op loop from that list,
   not from `--list-ops`, so the composite tests run.
2. One process per name, `timeout 600`, a 15 s settle and a `Shmem` reading between processes, `ulimit -c 0`,
   kernel fault lines counted per op. Whole-graph cases, which `support` omits, run once more in test mode.
3. An op that still aborts is re-run with `-p` stepping past the abort, so the rest of its cases are measured.
4. The same on the B70 (`level_zero:0`), once. `CLAUDE.md` asks for more than one backend on a ggml change.
5. Commit both summaries to `docs/backend/data/inkling2/` and replace this task's text with the result: remaining
   aborts (must be zero), remaining FAIL cases with their Task 6g item, and the unsupported counts.
**Done when:** zero aborts on both cards, the only failing cases are F1 and F2, and the summary is committed.

---

### Task 6g: Skipped expert ids and a src1 larger than the f16 buffer (F1, F2)

**Track:** F. **Depends on:** Task 6f-4 (and Task 6f-5 for 6g-3). **Not a Stage 1 exit gate.**
**Status:** groundwork done 2026-11-22 (read-only, at `146cfcfcc`; line numbers below are that tree's and move with
Tasks 6f-2, 6f-3 and 6f-5, which edit the same file). It is three tasks. Each is written out to the Task Detail
Standard, against the tree it will start from, before it starts.

**Step 1, answered: no real model on this backend builds a negative expert id.**
- The only producer is `cpu_ids` in upstream's MoE cache (`src/llama-moe-cache.cpp:942`, filled from a `cpu_map`
  of -1). The cache is off unless `--moe-cache-mib` is passed, and `cpu_ids` also needs `--moe-cache-cpu-share`.
- `llama_moe_cache::get_cpu_map` (`src/llama-moe-cache.cpp:707-724`) returns `nullptr` when any device answers
  `ggml_backend_offload_op` for a `MUL_MAT_ID` probe, and the SYCL backend answers yes for every `MUL_MAT_ID`
  (`ggml-sycl.cpp:124746`). So with this backend `cpu_ids` is never built, and `--moe-cache-cpu-share` does
  nothing. That agrees with the placement ruling: the unified cache places the experts, not a second cache.
- So F1 is a `test-backend-ops` failure only, and Task 6g stays behind Task 9.
- Checked and never negative: the cache's `slots` (empty value is `n_slots`), granite-switch (clamps at 0), the
  mtmd MoE ids (`ggml_top_k`), and the `ggml_add_id` calls (`selected_experts`).

**How many cases.** `support -b SYCL0` on Task 6f-2's build lists 185 `MUL_MAT_ID` cases with `skip=1`; the
backend admits 111 of them. The census saw 15 fail because the op aborted at A5 first. With Task 6f-2 merged, all
111 run and fail; Task 6f-4 counts them as F1. The 36 `ADD_ID` cases with `skip=1` are admitted and pass
(`add-id.cpp` skips an id outside `[0, ne11)`).

#### Task 6g-1: `MUL_MAT_ID` skips a slot whose id is -1 and zeroes its row (F1)

**The contract** (`ggml/include/ggml.h:1385`, upstream `701fd25b3`): an id of -1 skips the slot and zeroes the
matching row of the result. Upstream's SYCL backend does it with a `k_zero_dst_rows` kernel over the skipped rows
and a `stream->memset` in its single-expert loop.
**What the fork does today (all from the code):**
- `build_moe_resolved_batch` (`moe-resolved-batch.hpp:1062`, `:1090`) hands every id to the resolver, -1
  included. The resolver finds no entry and the callers throw `ggml_sycl_fallback_error` (`ggml-sycl.cpp:85237`,
  `:85242`, `:87061`); graph compute returns FAILED. That throw is the only thing that keeps a -1 out of the
  kernels below.
- No SYCL route zeroes the row of a skipped slot.
- Kernels in `mmvq.cpp` that index `expert_ptrs[expert_id]` with no check: `:6218` (MXFP4), `:9661`, `:10062`,
  `:11212` (gate/up), and `:9273` (bias at `expert_id * gate_bias_nb1`). Two weighted-down kernels (`:7963`,
  `:9056`) already skip a negative id, which is right for them because they accumulate a sum.
- The per-expert fallback asserts `i02 >= 0 && i02 < n_as` (`ggml-sycl.cpp:89957`): an abort if a -1 gets there.
- With no plan and `allow_materialize`, the route resolver computes `src0->data + (size_t) expert_id *
  expert_size` (`:6992`): out of bounds for -1.
**Rulings (lead):**
1. The host batch builder is where a -1 is recognised. It puts the (token, slot) pair on a skip list and asks
   neither the resolver nor the memo about it. Any other id outside `[0, n_as)` stays the refusal it is today.
2. The executor zeroes the skipped destination rows with one kernel on the stream, chained on the events of the
   node. No host wait and no host write into a device buffer.
3. A device kernel that reads ids itself cannot refuse, so it treats any negative id as "skip" and never indexes
   with it. Every unchecked site above gets the check in this task.
4. Order of commits: the kernel checks and the per-expert assert's replacement land **before** the builder stops
   throwing. Otherwise one commit of the series lets a -1 reach an unchecked index.
**Done when:** the 111 admitted `skip=1` cases print OK on the B50 and none prints FAIL on the B70; a source
contract lists every `expert_ptrs[...]` index in `mmvq.cpp` and requires a guard above each; the GPT-OSS B50 gate
and both Mistral gates pass.

#### Task 6g-2: The f16 dequant arm tiles a src1 that does not fit its buffer (F2)

**What the fork does today:**
- The graph-entry walk `ggml_sycl_dequant_f16_ensure_for_graph` (`ggml-sycl.cpp:112626`) skips a node whose src1
  has one row, asks the router, and takes `ggml_nrows(src1) * src1->ne[0]` as the demand (`:112687`), the whole
  src1 across all batches. It keeps the largest per device and ensures `max(planned, demand)` (`:112729`). When
  the RUNTIME zone cannot hold it the graph is refused before submission (`:112738`) and graph compute returns
  `GGML_STATUS_ALLOC_FAILED`.
- The legacy arm `ggml_sycl_op_mul_mat_sycl` takes `src1_ncols * ne10` halves (`:56013-56018`), converts with
  `to_fp16_sycl` and calls `DnnlGemmWrapper::row_gemm`. Its caller already loops over src1 columns
  (`ggml_sycl_op_mul_mat`, `:57746-57749`) with src1 and dst offset per step, but the stride is the whole `ne11`
  unless the op is split over devices.
- The unified route inside `ggml_sycl_mul_mat` sizes `M * K` for the whole src1 (`:76496`, `:76541`) and has no
  column loop.
- There is one f16 src1 buffer per context per device. A failed acquire during execution is
  `ggml_sycl_dequant_f16_plan_breach`, which aborts; the walk exists so that this cannot happen.
- oneDNN: `row_gemm` keys its primitive on `n` among others (`gemm.hpp:356-385`). A tile width is one more cached
  primitive, at most two per shape (full tile and remainder).
**Who can reach it.** A decode cannot: `n_ubatch` bounds src1 and the plan covers it. `test-backend-ops` has no
plan, so the target is the raw demand (the F2 case needs 128.5 MB). The multimodal projector runs its graphs
through the scheduler on this backend (`tools/mtmd/mtmd-subcontext.cpp`), and its src1 columns are patches, not
`n_ubatch`; whether any projector graph exceeds the zone is **not verified**. If a Stage 1 Inkling run prints
`[DEQUANT-F16] graph refused before submission`, this task moves ahead of Task 9.
**Rulings (lead):**
1. The walk decides a tile width per device and the consumers obey it. The width is the whole src1 whenever the
   zone grants that buffer, so nothing that runs today changes shape or speed. Otherwise it is the largest column
   count whose f16 copy the zone grants; the graph is refused only when one column does not fit.
2. The demand is per (i03, i02) plane, which is what the consumer converts at a time, not the whole tensor.
3. Tiles reuse the one buffer. The stream is in order, so tile i's GEMM runs before tile i+1's conversion
   overwrites the buffer; no wait is added.
4. The unified route gets the same column loop. Sending a tiled node to the legacy arm instead would be a
   re-route for a layout the route already reads, which the layout ruling forbids.
**To settle when it is written out:** how the walk learns the largest buffer the zone will grant without probing
with failed allocations (the unified cache tracks `largest_free_block` for its residency plan; whether the
RUNTIME zone exposes it is not checked).
**Done when:** the F2 case prints OK on the B50; a decode graph's tile width is the whole src1 (asserted by a host
test on the walk's arithmetic); the GPT-OSS B50 gate and both Mistral gates pass, with PP512 and TG128 on the B50
inside the baseline's noise.

#### Task 6g-3: `MUL_MAT_ID` prompt staging tiles over tokens (A5's proper fix)

**Depends on:** Task 6f-5 (the same loop, and its retention of leases on an unwind).
**What is known:** the staging buffer is `ids->ne[1] * n_ids` rows of `nb11` bytes (`ggml-sycl.cpp:90703-90704`),
and the destination staging is the whole dst in float (`:92381`). Task 6f-2 turns the failed allocation into a
refusal; the graph still does not run.
**Direction:** tile over tokens (`ids->ne[1]`), `n_tok * n_ids` rows per tile, by the same rule as Task 6g-2.
**Done when:** the A5 case prints OK on the B50, and the gates of Task 6g-2 pass.

---

### Task 6h: Walks that stage or count a not-computed node's sources (recorded 2026-11-22)

**Track:** E. **Depends on:** Task 6d. **Not a Stage 1 exit gate.**
**Status:** recorded from Task 6d's audit and reviews; written out to the Task Detail Standard before it starts.
**What is known:** Task 6d stops the backend from executing a node the graph did not select. Some walks still
look at such a node's sources before execution: `graph_prestage_leaf_tensors`,
`ggml_sycl_graph_stage_source_count`, the block-exec preblock staging, `missing_leaves` and
`graph_prestage_or_decline`. They can stage, count or decline on behalf of work that will not run. The cost is
wasted staging or a wrong decline, not a wrong result: nothing they stage is read by a skipped node.
**Two neighbours, to be ruled on when this task is written:**
- The MoE segment cache (near `ggml-sycl.cpp:121876`) is not keyed to the selection the way the persistent plan
  now is. Its record and replay loops are protected by the guard in `moe_graph_dispatch_direct_node`; whether a
  cached segment can describe another selection has not been checked.
- `ggml_backend_sycl_device_supports_buft` accepts a `SYCL_Host` buffer, so in a graph with no CPU work the device
  reads a host input in place (Task 6c, cause, sixth bullet). That is against "no GPU reads of host memory".
**Done when:** each walk applies `ggml_sycl_node_is_computed`, the source contract's census covers them, and the
two neighbours each have a ruling with its evidence.

---

### Task 7a: An asynchronous error on the execution queue fails the next graph boundary instead of terminating

**Track:** D (an implementer makes the host-side edits and host tests; the lead runs the GPU checks)
**Depends on:** Task 1 (its logs are the RED evidence). Blocks Task 7.
**Full specification:** `docs/plans/2026-11-21-inkling2-task-7a-7b-async-failure.md` (decision record, measured
runtime facts, files, RED, GREEN, commands, commit, gotchas).

**What it does:** a recording `async_handler` on the execution queue and its context; a per-device latch; a backend
context that saw a failure is failed for life. `ggml_backend_sycl_synchronize` logs once and cleans up (it no longer
aborts on a throwing drain either), every later `graph_compute` of that context returns `GGML_STATUS_FAILED`, and the
route's terminal never reports success after a failure. The success path gains no wait and no submission.

**Done when:** the host tests and the source contract pass; and the lead's runs, once each, show the oracle ending
`Q1/NVFP4 scoped production-route lifecycle: PASS` on the B70 and `rc=0` on the B50 with no `Default async_handler`
and no `terminate called`, the delivery probe passing with `--gpu` on the B50, and the Mistral B70 gate and the
GPT-OSS B50 gate with `-c 4096` passing (Task 6c explains the `-c 4096`). The oracle logs are committed as
`docs/backend/data/inkling2/t7a-oracle-b70.txt` and `t7a-oracle-b50.txt`.

**Two more commits than planned (2026-11-21, both in the specification):** commit 3 makes synchronize clean up
when the first failed boundary was a refused `graph_compute` (`async_failure_cleaned`; oracle case 8). Commit 4
fixes what case 8's first GPU run found: a failed terminal never reported `ready()`, its workspace slot kept the
invocation's pin, and the dead context kept owning the device, so every later context on the card got
`DEVICE_BUSY`. `ready()` now means finished; `observe_success()` means finished and succeeded.

**A fifth commit (2026-11-22, `095adc712`):** the admitted bundle holds a second reference to the invocation's
pin, and after a failure only the completion host task's functor kept the bundle alive. Whether the cleanup's
release succeeded then depended on when the SYCL runtime destroyed that functor. The task now assigns an empty
bundle as its last statement. Verified at `095adc712`, once per arm: oracle on both cards, Mistral B70 gate,
GPT-OSS B50 gate with `-c 4096`, zero kernel fault lines. Logs: `docs/backend/data/inkling2/t7a-oracle-b70.txt`
and `t7a-oracle-b50.txt`.

**DONE 2026-11-22, merged as `8cc311820`.** Spec review PASS; quality review PASS with findings, closed in
`5f8e80779`; re-review PASS. What the fix round changed:
- The terminal's `succeeded_` member is gone: `ready()` is "finished" and reads no latch and waits for nothing
  (the contract now forbids any `wait...(` call in it), `observe_success()` is "finished and succeeded".
- A throw out of the terminal's own `wait_and_throw` bypasses the queue's handler, so the latch had not moved.
  The catch now records into the device latch before it marks the terminal failed (contract claim T).
- Verified at `5f8e80779`, once per arm: oracle on both cards (PASS, rc 0), Mistral B70 gate, GPT-OSS B50 gate
  with `-c 4096`, zero kernel fault lines. The committed oracle logs are from this commit.

**Correction to commit `c255ac107`'s message:** the second `[SYCL-ASYNC-FAILURE]` line in the oracle logs is
case 8's refused `graph_compute`, not a second line from case 7. The commit is not amended; this is the record.

**No device test separates commit 5 from commit 4.** The difference is when the SYCL runtime destroys a
host-task functor, which the oracle cannot force. Task 7d adds the deterministic test (its step 0 below).

**Runtime facts this design rests on (measured 2026-11-21, B50, `docs/backend/data/inkling2/t7a-runtime-probe-b50.txt`):**
`queue::wait_and_throw` and `event::wait_and_throw` both deliver to the queue's handler and return; the same holds for
a queue on the platform default context; a queue without a handler falls back to its context's; a host task that
depends on a failed event still runs and sees the failure in the latch; a plain `wait()` neither throws nor delivers;
a handled queue destroyed with an undelivered error drops it silently.

**Accepted limits (lead ruling 2026-11-21, each a follow-up outside this plan):**
- One token can be sampled from the failed graph: the failure is seen in a `void` synchronize, so
  `llama_get_logits_ith` returns that graph's logits before the next decode returns an error. Today the process
  terminates instead. Closing the window needs a status out of the synchronize or poisoned readbacks.
- Withdrawn 2026-11-21: "a bundle whose terminal failed stays quarantined until the process exits". That limit
  left the device owned by the failed context. Commit 4 releases it at the failed synchronize; Task 7d covers a
  context torn down without one.

---

### Task 7d: A failed context that is torn down without a synchronize gives its device back

**Track:** D, after Task 7a and before Task 7b (same file). **Depends on:** Task 7a merged.
**Written out:** 2026-11-22, against `095adc712`. Line numbers below are from that commit and move by a few lines
after the Task 6d merge: find each function by name.

**Step 0, added 2026-11-22 (Task 7a's commit 5 has no device test yet):** behind
`GGML_SYCL_Q1_NVFP4_ROUTE_TESTING`, a test seam that keeps a second `shared_ptr` to the route's `completion`
object alive past the host task (what a copied functor would do). The oracle runs case 7 once more with the seam
armed and asserts the same end state: `invocation_id == 0 && busy_device_count == 0` after the failed
synchronize. With commit 5 reverted in a scratch build the armed case must fail; the implementer shows that with
the source-contract mutant, the lead with one B50 run of the scratch binary only if the implementer's build of
it is at hand. The seam compiles out of a production build.

**Fix round 1 (2026-11-22): the oracle failed on the B70, and the completion task stops deciding success.**
- *What ran, once per arm, at `ff51e943c`:* oracle on the B50 PASS; Mistral B70 gate and GPT-OSS B50 gate
  (`-c 4096`, the branch predates the Task 6d merge) pass; zero kernel fault lines. **Oracle on the B70: FAIL**
  in case 9, `failed asynchronous terminal recycled its workspace` (`recycled=+1 quarantined=+1`). The drain
  assertions before it passed. Spec review of the same commit: PASS.
- *Cause, from the code; the probe that pins it is commit 1 of this round:* the completion host task called
  `terminal->observe_success()`, which does `event->wait_and_throw()` and then reads the latch. The runtime's
  `throw_asynchronous` takes the pending exception list under its mutex and calls the handler after
  unlocking. When another thread (here the drain on the main thread) has taken the list and not yet run the
  handler, the completion task's wait delivers nothing and the latch has not moved: a failed terminal reads
  as a success. Runtime fact (d) was measured with one thread.
- *What it costs in the product:* nothing unsafe. `terminal_release()` itself requires `terminal->ready()`, so a
  slot is released only when its work is finished, and the boundary reads the latch after its own drain.
  But the terminal claimed to know something it cannot know, and the oracle asserted on it.
- *Ruling (decision 12 in the async-failure spec):* a terminal says when its work is **finished**; the latch
  says whether it **succeeded**, and only a boundary that has drained on its own thread reads that. The
  completion host task releases a finished bundle whether or not it succeeded. `observe_success()`, the
  terminal's `failed_` flag and its cursor go.
- *Tests:* cases 7 and 9 expect the release (`recycle == before + 1`); case 9 also asserts, after its fixture
  is destroyed, that the device's failure count moved by exactly one. A new failpoint,
  `GGML_SYCL_Q1_NVFP4_TEST_FAILURE_COMPLETION_NO_RELEASE`, makes the completion task skip its release once:
  it stands for a completion task that has not released when the context is drained, which the
  deferred-decode wait allows. `unreleased_graph_then_drain_case` uses it, without and with the second
  holder of Step 0. That case is now the device vehicle for this task's drain retry and for Task 7a's
  commit 5; the held run of case 7 is dropped, because with the release unconditional it shows nothing.
- *RED, run once on the B50 from the binary built at `df7da66df`:* rc 1, case 7 fails with its own message,
  `the completion task did not release the finished bundle of a failed terminal` (`recycled=+0
  quarantined=+1`). The delivery probe with `--gpu` on the B50 prints PASS, as it does on the OpenCL CPU device:
  fact (i) holds on both. Zero kernel fault lines.
- *Which wait raced in case 9 is not determined (corrected 2026-11-22).* This bullet first named the
  deferred-decode branch's `last_graph_event->wait_and_throw()`. The quality review showed that cannot be:
  that event is a barrier submitted on the same in-order stream after the completion task
  (`can_defer_exit_wait` requires an in-order queue), so its wait cannot return before the task has run.
  The code does not show which other wait on that queue was delivering. Fact (i) is measured by the probe
  and decision 12 rests on it, not on the identity of the racer.
- *From the spec review, in the same round:* a drain wait that throws synchronously (a lost device) is recorded
  in the device latch in the helper and in both twins' first wait; the context twin gets the begin-path
  twin's `waited` flag, so a wait that threw is not followed by a second wait on the same queue; contract
  claim K checks where the seam call sits, not only that it exists.

**File scope:**
- Modify: `ggml/src/ggml-sycl/ggml-sycl.cpp`: one forward declaration, one new helper, and the three release paths
  named below. Nothing else in the file.
- Modify: `ggml/src/ggml-sycl/tests/test-q1-nvfp4-admitted-device.cpp`: oracle case 9.
- Modify: `tests/test-sycl-async-failure-source.py`: claim D and three mutants.

**Description.** After Task 7a a failed context releases its device when the failure is reported at a synchronize.
A caller that stops at the first error never synchronizes again: it tears the context down. Three paths wait and
then release the invocation, and none of them recovers the quarantined workspace slot first. The slot keeps the
invocation's pin, `release_invocation` returns BUSY (`execution-lifecycle.cpp:1365-1367`), and the device stays
owned by a context that no longer exists. Every later context on that card gets `DEVICE_BUSY`. This task makes
the three paths recover the slot and release.

**What the code does now.**
- `ggml_sycl_execution_drain_own_terminal` (`ggml-sycl.cpp:16844`): wait, clear the event fields, then
  `if (!waited || !ggml_sycl_execution_release_graph(ctx)) ggml_sycl_execution_abort_and_release_graph(ctx);`,
  then retire. Called from the begin path.
- `ggml_sycl_execution_drain_context_terminal_events` (`:16910`): the same sequence in a lambda, once per backend
  bound to the context. Called by the public `ggml_backend_sycl_execution_context_drain_terminal_events`
  (`:16095`, which `llama_context` teardown calls before `begin_drain`, `src/llama-context.cpp:275` and `:295`)
  and by the `DEVICE_BUSY` retry in graph_compute (`:105428`).
- Those two are a documented twin (the comment block "DUPLICATED SEQUENCE -- KEEP BOTH IN STEP" above each). A
  change to one is made to the other in the same commit.
- `ggml_backend_sycl_context::~ggml_backend_sycl_context` (`:54189`): waits every queue, then calls
  `ggml_sycl_execution_abort_and_release_graph(this)`.
- `ggml_sycl_recover_exact_mmid_after_drain` (`:97139`) is the recovery. It is `static` and defined after all three
  paths. `ggml_backend_sycl_graph_boundary_exception_cleanup` (`:122645`) is the model to follow: waits, then the
  recovery, then the release.
- The recovery is safe to call at any time: `recover_quarantined` (`moe-mmid-workspace.cpp:1576`) frees a slot only
  when its terminal reports `ready()`, which since Task 7a means "the event completed". It takes the workspace
  registry mutex and the pool mutexes, so it is not called on a path that runs per token.
- The direct route submits on `ctx.stream()` (`:87122`), the queue the three paths wait on. One exception: when
  `last_graph_event_deferred_decode` is set, the twins wait only on `last_graph_event`, which need not cover the
  route's completion task.

**Acceptance criteria:**
- [ ] `python3 tests/test-sycl-async-failure-source.py --self-test` prints PASS with claim D and its three mutants.
- [ ] Oracle case 9 fails before the change with its own message (the lead runs it once on the B50) and passes
      after it on both cards; the oracle ends with `Q1/NVFP4 scoped production-route lifecycle: PASS`.
- [ ] No case's teardown reports a drain refusal; zero kernel fault lines.
- [ ] Lead, once each: Mistral B70 completion gate, GPT-OSS B50 chat gate (the documented command; `-c 4096` only if
      Task 6d has not merged yet).
- [ ] No wait is added to a path that succeeds: in the two drain twins the new wait and the registry walk run
      only after a refused release. The destructor runs the registry walk on every teardown (once per backend
      context, after its queues are drained; corrected 2026-11-22, the code block always said so).

**Implementation guide.**

1. **RED 1, source contract.** In `tests/test-sycl-async-failure-source.py` add to the docstring, after entry B:

```
  D. (ggml-sycl.cpp) a release refused during a drain is retried after the workspace recovery:
     ggml_sycl_execution_recover_and_release_graph waits the stream, then calls
     ggml_sycl_recover_exact_mmid_after_drain(ctx), then ggml_sycl_execution_release_graph(ctx); both drain twins
     call it before ggml_sycl_execution_abort_and_release_graph; the backend destructor calls the recovery before
     its abort-and-release.
```

   In `claims()` add these locals after `b = ...`:

```python
    d = body(sycl, "static bool ggml_sycl_execution_recover_and_release_graph(ggml_backend_sycl_context * ctx) noexcept")
    d_own = body(sycl, "static void ggml_sycl_execution_drain_own_terminal(ggml_backend_sycl_context * ctx) noexcept {")
    d_ctx = body(sycl, "static void ggml_sycl_execution_drain_context_terminal_events(uint64_t context_id) {")
    d_dtor = body(sycl, "ggml_backend_sycl_context::~ggml_backend_sycl_context() {")
    d_wait = d.find("stream->wait_and_throw();")
    d_recover = d.find("ggml_sycl_recover_exact_mmid_after_drain(ctx);")
    d_release = d.find("return ggml_sycl_execution_release_graph(ctx);")
```

   and these entries to the returned dict:

```python
        "D the helper waits, recovers, then releases": 0 <= d_wait < d_recover < d_release,
        "D the begin-path twin retries before it aborts": 0 <= d_own.find(
            "ggml_sycl_execution_recover_and_release_graph(ctx)") < d_own.find(
            "ggml_sycl_execution_abort_and_release_graph(ctx);"),
        "D the context twin retries before it aborts": 0 <= d_ctx.find(
            "ggml_sycl_execution_recover_and_release_graph(backend_ctx)") < d_ctx.find(
            "ggml_sycl_execution_abort_and_release_graph(backend_ctx);"),
        "D the destructor recovers before it releases": 0 <= d_dtor.find(
            "ggml_sycl_recover_exact_mmid_after_drain(this);") < d_dtor.find(
            "ggml_sycl_execution_abort_and_release_graph(this);"),
```

   The signature strings for `d_own` and `d_ctx` end in ` {` on purpose: without it `body()` would find the forward
   declaration first (`:12280`, `:16598`) and return the body of whatever function follows it.

   Mutants, in the `mutants` dict:

```python
            "helper releases without recovering": (cache, sycl.replace(
                "ggml_sycl_recover_exact_mmid_after_drain(ctx);\n    return ggml_sycl_execution_release_graph(ctx);",
                "return ggml_sycl_execution_release_graph(ctx);", 1), common),
            "context twin aborts without the retry": (cache, sycl.replace(
                " && !ggml_sycl_execution_recover_and_release_graph(backend_ctx)", "", 1), common),
            "destructor releases without recovering": (cache, sycl.replace(
                "ggml_sycl_recover_exact_mmid_after_drain(this);", "", 1), common),
```

   Run: `python3 tests/test-sycl-async-failure-source.py`
   Expected before the C++ change: rc 1, `async failure source contract failed:` followed by the four D claims.

2. **RED 2, oracle case 9.** In `test-q1-nvfp4-admitted-device.cpp`, after `refused_graph_then_synchronize_case`:

```cpp
// A caller that stops at the first error tears its context down without another synchronize. llama_context's
// teardown drains the terminal events first, and that drain must release a graph whose terminal failed: a slot left
// quarantined keeps the invocation pinned and the device owned by a context nothing computes on.
void failed_graph_then_drain_case() {
    lifecycle_fixture                life;
    std::vector<float>               oracle;
    size_t                           count = 0;
    auto                             c     = make_graph(life.backend, GGML_TYPE_Q1_0, 1, oracle, count);
    ggml_sycl_q1_nvfp4_test_counters before{};
    ggml_sycl_q1_nvfp4_test_counters_read(&before);
    const case_scope scope("failed_graph_then_drain_case", before);

    const auto observed = [](const ggml_sycl_execution_snapshot & state) {
        return " (invocation=" + std::to_string(state.invocation_id.value) +
               " graph_state=" + std::to_string(static_cast<int>(state.graph_state)) +
               " busy_devices=" + std::to_string(state.busy_device_count) + ")";
    };
    ggml_sycl_q1_nvfp4_test_failure_once(GGML_SYCL_Q1_NVFP4_TEST_FAILURE_ASYNC_TERMINAL);
    // The asynchronous form: ggml_backend_graph_compute would synchronize, and the synchronize would clean up.
    require_stages(ggml_backend_graph_compute_async(life.backend, c.graph) == GGML_STATUS_SUCCESS,
                   "async terminal fixture failed before submission", before);
    ggml_sycl_execution_snapshot submitted{};
    require_stages(ggml_backend_sycl_execution_context_extract(life.context, &submitted) == GGML_SYCL_EXECUTION_OK,
                   "context snapshot unavailable after the failed graph", before);
    require_stages(submitted.invocation_id.value != 0 && submitted.busy_device_count != 0,
                   "graph_compute released its own graph, so this case cannot observe the drain" + observed(submitted),
                   before);
    require_stages(ggml_backend_sycl_execution_context_drain_terminal_events(life.context) == GGML_SYCL_EXECUTION_OK,
                   "the terminal drain was refused", before);
    ggml_sycl_execution_snapshot drained{};
    require_stages(ggml_backend_sycl_execution_context_extract(life.context, &drained) == GGML_SYCL_EXECUTION_OK,
                   "context snapshot unavailable after the drain", before);
    require_stages(drained.invocation_id.value == 0 && drained.busy_device_count == 0,
                   "the terminal drain did not release the failed graph" + observed(drained), before);
    ggml_sycl_q1_nvfp4_test_counters after{};
    ggml_sycl_q1_nvfp4_test_counters_read(&after);
    require_stages(after.failure_consumed == before.failure_consumed + 1 && after.submit == before.submit + 1,
                   "async failpoint did not reach exactly one submitted terminal", before);
    require_stages(after.quarantine == before.quarantine + 1 && after.recycle == before.recycle,
                   "failed asynchronous terminal recycled its workspace", before);
}
```

   In `main()`, after the `refused_graph_then_synchronize_case(); require_clean_teardown();` pair:

```cpp
        failed_graph_then_drain_case();
        require_clean_teardown();
        // The card must be usable by a new context after a context that failed and was only drained.
        { lifecycle_fixture life; successful_reuse_case(life, GGML_TYPE_Q1_0, 1, "after-failed-drain"); }
        require_clean_teardown();
```

   `successful_reuse_case`'s last parameter (`:484`) is only a label for its failure messages.

   Build: `TMPDIR=<a directory on the root disk> ./scripts/sycl-build.sh test-sycl-q1-nvfp4-admitted-device`
   (start unless `pgrep -c -x ninja` is 2 or more). Do not run the binary: the lead runs it once on the B50.
   Expected RED on the GPU: `FAIL: ... the terminal drain did not release the failed graph (invocation=N ...)`
   with N not zero. If the lead's run fails at a different line, stop and report: the case does not show the defect.

3. **GREEN.** In `ggml-sycl.cpp`:
   - Next to the forward declarations at `:12280` add
     `static void ggml_sycl_recover_exact_mmid_after_drain(ggml_backend_sycl_context * ctx) noexcept;`
   - Directly above the comment block of `ggml_sycl_execution_drain_own_terminal` add:

```cpp
// The second attempt of a drain whose release was refused. A refusal with the invocation still live usually means a
// quarantined MoE workspace slot pins it: the slot's terminal finished without success, so nothing recycled the slot.
// The recovery frees a slot only once its terminal's event is complete, and the caller's wait may have covered only
// the deferred decode event, so the stream is drained first. Only a refused release pays for this wait and for the
// registry walk; a drain that releases at once does neither. Returns true when the graph was released.
static bool ggml_sycl_execution_recover_and_release_graph(ggml_backend_sycl_context * ctx) noexcept {
    if (!ctx || ggml_sycl_take_execution_state_snapshot(ctx).invocation_id == 0) {
        return false;
    }
    try {
        if (const queue_ptr stream = ctx->stream(ctx->device, 0)) {
            stream->wait_and_throw();
        }
    } catch (...) {
        // Enqueue status is unproven: the slot stays quarantined and the caller takes the abort path.
        return false;
    }
    ggml_sycl_recover_exact_mmid_after_drain(ctx);
    return ggml_sycl_execution_release_graph(ctx);
}
```

   - In `ggml_sycl_execution_drain_own_terminal` replace the condition
     `if (!waited || !ggml_sycl_execution_release_graph(ctx)) {` with

```cpp
    if (!waited ||
        (!ggml_sycl_execution_release_graph(ctx) && !ggml_sycl_execution_recover_and_release_graph(ctx))) {
```

   - In the lambda of `ggml_sycl_execution_drain_context_terminal_events` replace
     `if (!ggml_sycl_execution_release_graph(backend_ctx)) {` with

```cpp
            if (!ggml_sycl_execution_release_graph(backend_ctx) &&
                !ggml_sycl_execution_recover_and_release_graph(backend_ctx)) {
```

   - In both "DUPLICATED SEQUENCE" comment blocks change the sequence they name from "wait -> clear the event
     fields -> release-or-abort -> retire" to "wait -> clear the event fields -> release, else recover and release,
     else abort -> retire".
   - In `~ggml_backend_sycl_context`, on the line before `ggml_sycl_execution_abort_and_release_graph(this);` add:

```cpp
    // Every queue is drained, so a workspace slot whose terminal failed is finished and can be recovered. Without
    // this its pin outlives the context and the device stays owned.
    ggml_sycl_recover_exact_mmid_after_drain(this);
```
   (As merged the comment says more exactly: the queues were waited on and a wait that threw was swallowed;
   the recovery frees only the slots whose terminal reports `ready()`; a slot still in flight stays
   quarantined.)

   Run: `python3 tests/test-sycl-async-failure-source.py --self-test` — expected `async failure source contract:
   PASS`. Then build `llama-cli llama-completion test-sycl-q1-nvfp4-admitted-device` and report; the lead runs the
   oracle once per card and the gates.

**Commit:** two commits, each path-scoped with `git commit -F <msgfile> -- <paths>`.
1. `tests: a failed graph that is only drained must give its device back (oracle case 9, source contract, RED)`
   paths: the two test files.
2. `sycl: a drain whose release is refused recovers the workspace slot and releases again (kjoc)`
   path: `ggml/src/ggml-sycl/ggml-sycl.cpp`.

**Gotchas:**
- Do not call the recovery before the first release in the twins. `drain_own_terminal` runs on the begin path; a
  registry mutex and a plan snapshot there on every successful drain is a cost this task must not add.
- Do not release, reset or free a quarantined slot by any other route. If the retry still fails, the abort path
  stays as it is: an unproven terminal keeps its leases.
- `ggml_sycl_execution_release_graph` returns false when there is nothing to release (`invocation_id == 0`). The
  context twin calls it for every bound backend, so the helper's first line must keep the early return; without
  it every idle backend would wait and walk the registry at teardown.
- The async handler from Task 7a is installed on the stream, so `wait_and_throw()` latches an asynchronous error and
  returns. It throws only for a synchronous failure such as a lost device, and then the slot must stay quarantined.
- The begin-path twin cannot be reached by a context with a latched failure: graph_compute refuses first. Its edit is
  covered by the source contract only, and is made because the twin rule requires it.
- The destructor path has no oracle case: the fixture always drains its context before it frees a backend. The
  source contract covers it. Say so in the commit message.
- `/tmp` is a small quota-limited tmpfs: build with `TMPDIR` on the root disk.
- Never `clang-format-19 -i` on `ggml-sycl.cpp`; check your lines with `clang-format-19 --dry-run --lines=A:B`.

**DONE 2026-11-22, merged as `2c472b280`** (task commits `4e055f90c..afac98001`, logs `572064142`). Spec
review PASS at `ff51e943c`, spec re-review PASS after fix round 1; quality review PASS with twelve findings,
none blocking; quality re-review by a fresh reviewer PASS with four nits; all closed in fix rounds 2 and 3.

*Fix rounds 2 and 3, from the quality reviews:*
- A drain wait that throws records `<stage>: <what>`, formatted into a stack buffer by
  `ggml_sycl_async_failure_record_stage` (the record copies the text and neither allocates nor locks). Each
  of the three sites catches `const std::exception &` and then `catch (...)`; the contract checks both
  catches at each site, and that both catches of the retry helper return before the recovery.
- Comments that said a completion task can still be pending after the deferred-decode wait now say that is
  unmeasured. The failpoint stands for a completion task that did not release.
- The oracle checks each reuse fixture's teardown inside its loop (the single check after the loop never
  saw the first iteration's). The delivery probe prints `handler_calls` on its blocked path.
- *Not changed, by ruling:* the begin-path drain runs inside `graph_compute_impl`, after graph_compute's
  entry check of the latch. A failure it records or delivers does not fail the graph that is beginning; it
  is reported at the context's next boundary, like every asynchronous failure. Failing that graph would
  mean hoisting the drain above the entry check, which changes Task 7a's boundary model; it is listed in
  the spec's known limits beside the one-token window.

*Device results, one run per arm, zero kernel fault lines, `Shmem` 9 GB:*
- RED at `df7da66df` (B50): rc 1, `the completion task did not release the finished bundle of a failed
  terminal`. Delivery probe `--gpu` on the B50: PASS.
- At `b6acf0455`: oracle on the B70 (ctest) and on the B50 PASS; Mistral B70 gate passes; GPT-OSS B50 gate
  with `-c 4096` rc 0, one answer line.
- At `060c5a330` (an include, a comment, a renamed lambda and the contract since `b6acf0455`): oracle on the
  B70 and on the B50 PASS. The two model gates were not repeated. `afac98001` reflows one comment and was
  not built on the task branch; the post-merge build covers it.

*Recorded, not fixed here (older code, not live today; tracker items once the tracker is back):*
- `recover_quarantined` copies a vector inside a `noexcept` function: an allocation failure there terminates.
- `wait_and_confirm()` with `wait=true` would run `terminal->wait()`, which is `event->wait_and_throw()`,
  under the workspace registry and pool mutexes. No caller passes `wait=true` today.

*The merged tree (Tasks 6d, 6f-1, 7a and 7d), built with all targets and run once per arm at `4f8981184`
(2026-11-22):* the unselected-branch device test and the lifecycle oracle on both cards, the Mistral gate on both
cards, the GPT-OSS B50 gate without `-c` (rc 0, one answer line, no device loss) and the GPT-OSS B70 gate all
pass, with zero kernel fault lines and `Shmem` at 9 GB.

*The merged tree with Task 6f-2 added, built with all targets and run once per arm at `64a6a1f7e`
(2026-11-22):* the same eight arms all pass (device test and lifecycle oracle on both cards, the Mistral gate
on both cards, the GPT-OSS B50 gate without `-c` with rc 0, one answer line and no device loss, the GPT-OSS B70
gate), with zero kernel fault lines and `Shmem` at 8 GB.

*The merged tree with Task 7b added, built with all targets and run once per arm at `822f181f3`
(2026-11-22):* the same eight arms all pass (device test and lifecycle oracle on both cards, the Mistral gate
on both cards, the GPT-OSS B50 gate without `-c` with rc 0, one answer line and no device loss, the GPT-OSS B70
gate with rc 0 and one answer line), with zero kernel fault lines and `Shmem` at 8 GB.

---

### Task 7b: Every backend queue and context carries the async-failure handler

**Track:** D
**Depends on:** Task 7a merged. May overlap Task 7 in time (disjoint regions of `ggml-sycl.cpp`).
**Full specification:** `docs/plans/2026-11-21-inkling2-task-7a-7b-async-failure.md`.

**What it does:** every other queue and context the backend builds goes through the same two constructors; dpct's
print-and-drop handler is removed; the second terminal class (`moe_sycl_event_terminal`) is left as it is and the
contract pins that it reports only "finished" (amended 2026-11-22: decision 12 withdrew the edit that made it
deny success); a source contract with a mutant fails on any new queue built without the handler;
the llama.cpp-kjoc row of the no-crash census is updated.

**Done when:** the source contract and its mutants pass, the full build succeeds, and the lead's Mistral B70 and
GPT-OSS B50 gates pass once each.

**Not in 7b (lead ruling 2026-11-21):** the spike that wrote Task 7c found two queue constructions that 7b's scanner
does not see, because they are member initializers (`dense-scheduler.cpp:48`, `l2-prefetch.hpp:155`), and one more
destruction drain (`ggml_backend_sycl_shutdown`, `ggml-sycl.cpp:125031`). They are in Task 7c, whose contract was
validated with them (its claim M pins both constructions). "Every queue has the handler" is therefore true after 7c,
not after 7b. Both merge before Task 9.

**DONE 2026-11-22, merged as `ee6017e88`** (task commits `4f8981184..5592ae7a6`, logs `0a48fb5d5`). Spec review
PASS with four nits; quality review PASS with one should-fix and four nits; two fix rounds. A fresh reviewer
re-reviewed fix round 2 and ran 24 reverts of its own against the four drain claims: PASS, with three nits about
older scanner behaviour that fails closed, not changed.

*What landed:*
- The 22 constructions of the spec's table carry the recording handler with the slot the table names. Every
  queue kept its properties and its context: a queue built from a device alone still lands on the platform
  default context. `dpct/helper.hpp` installs the shared-slot handler on every dpct queue and context, and its
  printing handler is gone. Four existing drains became `wait_and_throw`; no wait was added (509 wait calls in
  `ggml-sycl.cpp` before and after). `moe_sycl_event_terminal` is untouched.
- *Outside the spec's file scope:* `test-esimd-dpas-gate` compiles against `gpu-arch.cpp` without linking the
  backend library, so the header's new reference failed its link. The test defines the handler factory itself,
  as it already does for the two symbols the gate needs, and that definition aborts if it is ever reached. The
  reviewers checked that no other target needs one.
- *Fix round 1, from the spec review:* the census row says `partly fixed` and names the two queues that still
  have no handler (member initializers; Task 7c converts them and restores the full statement). The spec's
  drain table said the split merge events are on the split merge queue; they are on the context's execution
  queue, and `g_split_merge_queue` receives no submission. The spec is corrected; the code was right.
- *Fix round 2, from the quality review:* three of the four drain claims of the new contract passed on a
  broken tree (a reverted readback drain with one statement inserted before the copy) and had no mutant. Each
  claim is now scoped to the body of its function, requires the `wait_and_throw` there and rejects a plain wait
  on the same receiver; the self-test runs 14 mutants. The scanner also reports `make_optional`,
  `allocate_shared` and copy-list constructions. The merged script is therefore stronger than the block in the
  spec, which is kept as the RED text.

*Device results, one run per arm at `34620abe7`, zero kernel fault lines, `Shmem` 11 GB:* Mistral B70 gate
passes; GPT-OSS B50 gate without `-c` rc 0, one answer line, no device loss. `244ece1b5` and `5592ae7a6` change
the contract script and rewrap one comment (verified by diff, words equal) and were not built on the task
branch; the post-merge build covers them.

*Not taken, recorded as Task 7e:* the duplicate device lookups at two converted sites.

---

### Task 7e: The device-id lookups cannot say "unmapped" (recorded 2026-11-22)

**Track:** D, after Task 7c (same files). **Not a Stage 1 exit gate.**
**Status:** recorded from Task 7b's quality review and confirmed in the code by the lead; written out to the Task
Detail Standard before it starts.
**What is known (at Task 7b's branch):**
- `ggml_sycl_get_device_id_from_device` and `ggml_sycl_get_device_id_from_queue` (`common.cpp`) never return a
  negative value. For a device the backend does not map, and on any exception, they return
  `dpct::dev_mgr::instance().current_device_id()`: the calling thread's current dpct device, which is another
  device's id and not necessarily a backend index at all.
- So a queue built on an unmapped device takes another device's async-failure slot instead of the shared slot,
  and an error on it fails the wrong device's contexts.
- `split_config_init` checks `secondary_device < 0` after the lookup and logs `secondary GPU queue did not map to
  a ggml SYCL device id`. The check is dead: a GPU outside the backend's device list would be adopted as the
  split secondary under the current device's id.
- Two converted sites look the same device up twice (`split_config_init`: from the device, then from the queue
  built on it; the readback: `q`, then `exec_q`).
**Direction (lead):** one lookup that can answer "unmapped" (a negative value, no fallback to the current device),
used by the callers that choose a slot or adopt a device; an unmapped answer takes the shared slot for a handler
and refuses the adoption. Callers that rely on the fallback today are found and decided one by one before the
fallback is removed. The duplicate lookups go in the same edit.
**Done when:** a host-only test shows the lookup's answer for an unmapped device; a source contract pins that no
handler slot comes from a lookup that falls back to the current device; the Mistral and GPT-OSS gates pass.

---

### Task 7c: A drain of a handled queue delivers its asynchronous errors

**Track:** D
**Depends on:** Task 7b merged. Blocks Task 9.
**Full specification:** `docs/plans/2026-11-21-inkling2-task-7a-7b-async-failure.md` (the section after Task 7b).

**Why:** a plain `wait()` neither throws nor calls the queue's handler (measured fact g), and a handled queue
destroyed with an undelivered error drops it silently (fact f). After 7b every queue has the recording handler, but an
error on a queue whose drains are all plain reaches the latch late or never.

**What it does:** changes 50 existing drains of non-execution queues from `wait()` to `wait_and_throw()` (the cache's
DMA and BCS queues, the prompt pipeline's DMA queue, the tensor-parallel worker queue, the pipeline copy queues, the
replan's drains, the dpct default queues, L2 prefetch, the dense scheduler). It adds no wait and removes none. With
the handler installed `wait_and_throw()` does not throw for an asynchronous error, so every `catch` block sees what it
sees today. Of 384 SYCL waits in the backend, the other 334 stay plain under four stated rules: a context's own
execution queue (synchronize already delivers it every graph), another device's execution queue (rule X, a known
limit, below), generic helpers that wait on a queue their caller passes (not traced caller by caller), and
`GGML_SYCL_PRIVATE_TESTING` fixtures.

**Per-token cost:** on the default decode path only the two graph-entry drains change (`ggml-sycl.cpp:105217` and
`:105233`). Task 9's interleaved A/B is where that is measured.

**Done when:** `test-sycl-async-drain-source --self-test` passes and each of its eight mutants fails, the two earlier
contracts still pass, the full build succeeds, and the lead's Mistral B70 and GPT-OSS B50 gates pass once each.

**DONE 2026-11-22, merged as `49f22d624`** (task commits `822f181f3..58fc74833`, logs `d201bd8aa`). Spec review
PASS with no finding against the code and three against the spec's text; quality review PASS with one should-fix
and four nits on the contract script and one gap in the spec's known limits; one fix round. The fix round was re-reviewed by a fresh reviewer: PASS, no findings.

*What landed:*
- 50 waits changed from `wait()` to `wait_and_throw()`, each in the function the spec's table names, and nothing
  else: 34 in `ggml-sycl.cpp`, 5 each in `dense-scheduler.cpp` and `layer-streaming.cpp`, 2 each in
  `unified-cache.cpp` and `device-pool.hpp`, 1 each in `common.cpp` and `l2-prefetch.hpp`. Both reviewers measured
  the same number of wait calls per file before and after (411, 24, 4, 1, 5, 1, 5). The execution-queue waits
  beside the converted ones stay plain. No `catch` block changed.
- The dense scheduler's copy queue and the L2 prefetch queue are built through `ggml_sycl_make_queue` with the
  same device, the same explicit context and an empty property list. With that the `kjoc` census row says `fixed:
  every backend queue and context has the recording handler` again.
- The spec reviewer reverted each of the 52 edits alone; the contract failed on every one. The quality reviewer
  traced, per group of sites, which thread now runs the handler: the handler takes no backend lock and never
  rethrows, so no site can deadlock on a mutex it holds and nothing new escapes a destructor.
- *Fix round 1, from the quality review (contract script only, no source edit, no rebuild):* the script took a
  function's body from the first textual match of its signature, which for the TP worker is a forward
  declaration; a braced declaration inserted before the definition made a reverted TP wait pass. It now finds the
  definition. Claim A matched the whole receiver, so `(*stream).wait()` escaped; it now matches the alias at the
  end of the receiver. The self-test gained mutants for both, for claim M's L2 half and for the file-wide aliases.
  The merged script is therefore stronger than the block in the spec, which is kept as the RED text.

*Device results, one run per arm at `fa6dc37a7`, zero kernel fault lines, `Shmem` 8 GB:* the Mistral B70 gate
passes; the GPT-OSS B50 gate without `-c` rc 0, one answer line, no device loss, no async-failure line. The fix
round changes one Python script, so the build stands.

*Not taken:* a list of drains that must be present (the script checks that no plain wait remains at a pinned
site, not that the drain still exists; the wait counts were measured in review instead), and the scope of claim
R's `q =` exemption.

*Recorded from the quality review, older than this task:*
- The graph-entry drains of the cache's BCS and DMA queues now deliver, but they sit behind the entry check: see
  the spec's known limit "The begin-path drain is behind the entry check", which now names them.
- The pipeline copy queue for device D latches slot D, although its copy lands on the primary device. A failed
  scatter fails device D's contexts, not the primary context whose output it corrupted (a Task 7b slot choice).
  Task 7e decides slots; this goes with it.
- The L2 prefetch queue (opt-in `GGML_SYCL_L2_PREFETCH`) is drained only in its destructor, so its errors reach the
  latch when the owning context is destroyed and then fail the other contexts on that device.
- `prefetch_next_layer` (layer streaming, opt-in) sets `prefetch_pending_` even when no weight has a host pointer,
  so the later wait can be on a default-constructed event. The open DPC++ source makes `wait_and_throw()` on such
  an event a no-op; the shipped 2026.2 runtime is a binary and was not checked.
- `dense_layer_scheduler` is constructed by no product code, and `tests/test-dense-scheduler.cpp` is built by no
  target. The class is dead in the product.
- The handler's `std::rethrow_exception` can allocate when an error is delivered; decision 1's "never allocates"
  is true of the latch's `record` only.

---

### Task 7f: The source contracts Tasks 7a, 7b and 7d left red (written 2026-11-22)

**Track:** D (worktree `inkling/wt-t7a`, branch `task/inkling2-t7f`). **Depends on:** Task 7c merged. **Blocks:** Task 9.
**No C++ changes and no build:** contract data, two test scripts and one README.

**Why this task exists.** On 2026-11-22 the lead ran, for the first time on this branch, the host-only source-contract
sweep on the merged tree at `9ea787a34`:

```bash
source /opt/intel/oneapi/setvars.sh --force
ONEAPI_DEVICE_SELECTOR=level_zero:0,1 ctest --test-dir build -L 'source' -LE 'model|cache|mem-handle|device|residency' -j 4 --timeout 300
```

Eight of 205 tests failed, and `scripts/check-sycl-alloc-zone-contract.py` (ctest `test-sycl-alloc-zone-contract`)
failed too. Each script was then run on `master` (`313fa14e4`) and the outputs compared:

| contract | master | branch | cause |
|---|---|---|---|
| `scripts/check-sycl-counter-dump.py` | red | red, same output | not this branch |
| `scripts/check-sycl-dnnl-decline-consumers.py` | red | red, same output | not this branch |
| `tests/test-sycl-mmq-src1-plan-source.py` | red | red, same output | not this branch |
| `tests/test-sycl-concat-no-host-wait-source.py` | red | red, same output | not this branch |
| `tests/test-sycl-moe-cpu-activation-row-source.py` | red | red, same output | not this branch |
| `tests/test-sycl-moe-join-queue-source.py` | green | red | Task 7b: the join queue is built through `ggml_sycl_make_queue`; pin O still spells the direct construction |
| `tests/test-sycl-gate-registration-audit.py` (`--self-test` and `--census`) | green | red | Task 7a: `tests/test-sycl-async-failure-source.py` has a helper named `test_seam_guarded`, so the audit reads the file as pytest-style (rules R2, R3) |
| `scripts/check-sycl-alloc-zone-contract.py` | green | red, 8 new `G-CATCH` | Tasks 7a and 7d: new `catch` handlers around drains |

The five that are red on `master` are outside this plan. Until `master` fixes them they are the **known-red baseline**
of the sweep: a sweep passes when its failed set is exactly those five, or a subset.
**Corrected 2026-11-22: the baseline is eight.** With Part 5's interpreter the pytest-based contracts execute, and
three more fail on `master` at `313fa14e4` with the same failures as here (line numbers aside):
`test-llama-model-lazy-auto-source` (4 failed: the lazy AUTO resolution block is missing from `load_tensors`),
`test-sycl-runtime-registry-index-source` (5 failed: three unlisted whole-row writes, the first in
`remap_or_extract_id_mapping_locked`), `test-llama-context-cpu-only-compile` (1 failed: a CPU-only syntax check of
`src/llama-context.cpp` stops at `llama_context_sycl_device_index` not declared). The last one says a CPU-only
build of `master` does not compile; it is `master`'s to fix.
The census also printed `R7 test-sycl-async-drain-source.py is registered ... but is not in the configured build`:
the merged tree's `build/` was configured before Task 7c merged. That line goes away with the next reconfigure and is
not part of this task.

**The process gap, closed from this task on.** No task review and no merged-tree gate ran the sweep. From now on:
every implementer brief for a task that touches `ggml/src/ggml-sycl/` or a contract script says to run the sweep
before reporting; every merged-tree gate of the lead runs it once and records the failed set.

**File scope:**
- Modify: `scripts/sycl-alloc-zone-contract/allowlist.json`, `scripts/sycl-alloc-zone-contract/debt.json`,
  `scripts/sycl-alloc-zone-contract/README.md`
- Modify: `tests/test-sycl-moe-join-queue-source.py`, `tests/test-sycl-async-failure-source.py`

#### Part 1: the eight `G-CATCH` findings

Clause (g) wants every `catch (...)` and `catch (const std::exception &)` preceded in its try by
`catch (const ggml_sycl_fallback_error &) { throw; }`, so a planned refusal is never swallowed. An exemption is an
allowlist entry with a reason (see `scripts/sycl-alloc-zone-contract/README.md`, clause (g), and the existing
`G-CATCH` entries such as `E-SYNC-FOR-REPLAN`). All eight findings are handlers on a try whose body is a single SYCL
wait, or the async handler's `std::rethrow_exception`. None of those bodies can raise a planned refusal, every handler
records the error in the failure latch (which fails the next graph boundary, the opposite of swallowing), and a
rethrow would be wrong: `std::terminate` through a `noexcept` boundary in three of the five functions, and in
`ggml_backend_sycl_synchronize` it would skip the `ggml_sycl_cpu_job_gates_clear` that follows the try. So the
handlers are exempted, not guarded. **Before writing each entry, read the function and confirm every clause of its
reason against the code. If a clause is false, do not write the entry: stop and report to the lead.**

Add these six entries at the end of `entries` in `allowlist.json`:

1. `"id": "E-KJOC-ASYNC-HANDLER"`, `"code": "G-CATCH"`, `"file": "common.cpp"`,
   `"function": "lambda in ggml_sycl_async_handler"`, `"count": 2`. Reason: *The lambda ggml_sycl_async_handler
   returns is the SYCL asynchronous-error handler of every backend queue and context, and it is noexcept: the runtime
   calls it from whichever wait_and_throw delivers, including ones in noexcept code, so a rethrow of any type would
   std::terminate. Its try body is one std::rethrow_exception of an error the runtime delivered, and both handlers
   record it in the per-device failure latch, which the graph boundaries read and turn into a failed graph. Nothing is
   swallowed: an error of any type, a planned refusal thrown inside a host task included, fails the next boundary.
   Permanent; llama.cpp-kjoc.*
2. `"id": "E-KJOC-DRAIN-RETRY-WAIT"`, `"code": "G-CATCH"`, `"file": "ggml-sycl.cpp"`,
   `"function": "ggml_sycl_execution_recover_and_release_graph"`, `"count": 2`. Reason: *ggml_sycl_execution_
   recover_and_release_graph is noexcept and its try body is one wait_and_throw on the context's stream, which raises
   no planned refusal: an asynchronous error goes to the queue's recording handler, and what the wait itself throws is
   a SYCL runtime error. Both handlers record the failed wait in the failure latch and return false, which sends the
   caller to its abort path with the workspace slot still quarantined; a rethrow would std::terminate through the
   noexcept boundary. Permanent; llama.cpp-kjoc.*
3. `"id": "E-KJOC-BEGIN-DRAIN-WAIT"`, `"code": "G-CATCH"`, `"file": "ggml-sycl.cpp"`,
   `"function": "ggml_sycl_execution_drain_own_terminal"`, `"count": 2`. Reason: *ggml_sycl_execution_drain_own_
   terminal is noexcept and its one try wraps the wait on the deferred decode event or the context's stream, which
   raises no planned refusal. Both handlers record the failed wait in the failure latch and fall through to the
   quarantine path, which retains every root and backing lease instead of releasing on an unproven terminal; a rethrow
   would std::terminate through the noexcept boundary. The catch-all was shrink-only debt until the std::exception
   handler joined it; the pair is exempt together because both sit on the same try. Permanent; llama.cpp-kjoc.*
4. `"id": "E-KJOC-CONTEXT-DRAIN-WAIT"`, `"code": "G-CATCH"`, `"file": "ggml-sycl.cpp"`,
   `"function": "lambda in ggml_sycl_execution_drain_context_terminal_events"`, `"count": 2`. Reason: *The lambda
   runs once for each backend bound to an ending execution context. Its one try wraps the wait on the deferred decode
   event or the backend's stream, which raises no planned refusal. Both handlers record the failed wait in the failure
   latch and fall through to the quarantine path, which retains every root and backing lease instead of releasing on
   an unproven terminal; a rethrow would leave the remaining bound backends undrained. The catch-all was shrink-only
   debt until the std::exception handler joined it; the pair is exempt together because both sit on the same try.
   Permanent; llama.cpp-kjoc.*
5. `"id": "E-KJOC-SYNC-DRAIN-WAIT-EXC"`, `"code": "G-CATCH"`,
   `"key": "ggml-sycl.cpp::ggml_backend_sycl_synchronize::catch_clause:exception#0"`, `"count": 1`. Reason: *The
   first unguarded std::exception handler of ggml_backend_sycl_synchronize, which by source order is the one on the
   drain's try. That try's body is one wait_and_throw on the deferred decode event or on stream 0, which raises no
   planned refusal. The handler keeps the wait's error in drain_error, and the code after the try records it in the
   failure latch, so the boundary reports a failed graph and cleans up. A rethrow would skip the CPU-job gate clear
   that follows the try. Keyed to the handler and not to the function, because the function's other three unguarded
   handlers (the diagnostic memory read and the outer boundary pair) stay shrink-only debt. Permanent;
   llama.cpp-kjoc.*
6. `"id": "E-KJOC-SYNC-DRAIN-WAIT-ALL"`, same as 5 with key
   `"ggml-sycl.cpp::ggml_backend_sycl_synchronize::catch_clause:all#0"` and "catch-all" for "std::exception" in the
   first sentence.

Copy the field order and JSON style of the neighbouring entries. A reason must not name a source line (`file:NNN`)
or a ledger id; the script rejects both.

`debt.json`, by hand (never `--write-debt`):
- Delete `ggml-sycl.cpp::ggml_sycl_execution_drain_own_terminal::catch_clause:all#0`.
- Delete `ggml-sycl.cpp::lambda in ggml_sycl_execution_drain_context_terminal_events::catch_clause:all#0`.
- `ggml_backend_sycl_synchronize`: the ordinal counts unguarded handlers per kind in source order, and the drain's two
  handlers now come first. The three debt handlers are the same three as before under new ordinals. Replace the keys
  `...::catch_clause:all#0`, `...::catch_clause:all#1`, `...::catch_clause:exception#0` with
  `...::catch_clause:all#1`, `...::catch_clause:all#2`, `...::catch_clause:exception#1`. Keep the file's sort order.
- Result: debt has two entries fewer than before and no new handler in it. Show this with
  `git diff --stat` and a count of `"code": "G-CATCH"` lines before and after.

`README.md`, clause (g) paragraph: add that a `G-CATCH` exemption may be keyed to one handler with `key` (the debt
key spelling) when the function's other unguarded handlers stay debt, that such an entry pins `count: 1`, and that an
unguarded handler added before it in the same function shifts the ordinals and fails the gate as a new finding. Add
one sentence listing the six `E-KJOC-*` entries and what they have in common (a try whose body is one SYCL wait or the
async handler's rethrow; the handler records in the failure latch).

Run and expect:
```bash
python3 scripts/check-sycl-alloc-zone-contract.py --root . ; echo "rc=$?"      # rc=0, no line starting FAIL
ctest --test-dir build -R 'alloc-zone' -j 4 --timeout 600                       # every alloc-zone test passes
```
Then prove the keyed entries fail closed, on a scratch copy (see Gotchas), and report the two outputs: (a) insert
`try { (void) 0; } catch (...) { }` as the first statement inside `ggml_backend_sycl_synchronize`'s outer try and
run the script against the copy: it must print a `FAIL new G-CATCH` line; (b) delete the `catch (...)` block of the
drain's try in the copy: it must print a `FAIL` (a stale debt entry or a new finding).

#### Part 2: `tests/test-sycl-moe-join-queue-source.py`, pin O

The construction in `unified_cache::get_moe_join_queue` (`ggml/src/ggml-sycl/unified-cache.cpp`) is now:
```cpp
moe_join_queue_ = std::make_unique<sycl::queue>(ggml_sycl_make_queue(
    queue_.get_context(), queue_.get_device(), ggml_sycl_get_device_id_from_queue(queue_),
    sycl::property_list{ sycl::property::queue::in_order{} }));
```
RED first: `python3 tests/test-sycl-moe-join-queue-source.py --self-test` prints `unmodified tree FAILS: FAIL [pin O]`.
Replace the `make = re.search(...)` of pin O with:
```python
    make = re.search(r"moe_join_queue_\s*=\s*std::make_unique\s*<\s*sycl::queue\s*>\s*\(\s*ggml_sycl_make_queue\s*\(\s*"
                     r"queue_\.get_context\s*\(\s*\)\s*,\s*queue_\.get_device\s*\(\s*\)\s*,\s*"
                     r"ggml_sycl_get_device_id_from_queue\s*\(\s*queue_\s*\)\s*,\s*"
                     r"sycl::property_list\s*\{\s*sycl::property::queue::in_order\s*\{\s*\}\s*\}\s*\)\s*\)\s*;", body)
```
and its message with `"get_moe_join_queue does not make one in-order queue, with the recording handler, on queue_'s
context and device under call_once"`. Rewrite the two mutants that no longer apply so each edits the new text:
- `join queue profiling-enabled`: turn `sycl::property_list{ sycl::property::queue::in_order{} }` in that statement
  into `sycl::property_list{ sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{} }`.
- `join queue out of order`: turn it into `sycl::property_list{}`.
Add one mutant, pin O, `join queue without the recording handler`: the statement becomes the direct construction
`moe_join_queue_ = std::make_unique<sycl::queue>(queue_.get_context(), queue_.get_device(),
sycl::property::queue::in_order{});`. Update the docstring line that describes pin O if it spells the construction.
GREEN: `python3 tests/test-sycl-moe-join-queue-source.py --self-test ; echo rc=$?` prints every mutant `caught` on
its own pin and `rc=0`; without `--self-test` it also exits 0.

#### Part 3: `tests/test-sycl-async-failure-source.py`

Rename the helper `test_seam_guarded` to `seam_guarded` (the definition and its one call). It is a predicate the
script calls, not a test; the name made the registration audit treat the file as pytest-style.
```bash
python3 tests/test-sycl-async-failure-source.py --self-test ; echo "rc=$?"       # PASS, rc=0
python3 tests/test-sycl-gate-registration-audit.py --self-test ; echo "rc=$?"    # rc=0
python3 tests/test-sycl-gate-registration-audit.py --census build ; echo "rc=$?" # rc=0 in this worktree
```

#### Part 4: three more contracts, found by the second selection (added 2026-11-22)

The first sweep selected by the label `source`. Twenty-two Python contracts carry no such label (the ten
`alloc-zone` tests among them), so the sweep is now two selections (see "The sweep" below). The second one showed
three more contracts that are green on `master` and red on the branch:

1. `tests/test-sycl-replan-census-source.py`, mutant `g30b` ("a censused queue no longer waited"): its anchor is
   `g_tp_device1_worker_queue->wait();`. Task 7c made that drain `wait_and_throw()`. Change the anchor text to the
   current statement. Then read the claim the mutant is meant to trip ("does not wait g_tp_device1_worker_queue")
   and confirm it accepts `wait_and_throw` because it requires a wait, not because it stopped looking.
2. `tests/test-sycl-execution-abort-source.py`, pin "own-terminal drain quarantines on an unproven wait": it spells
   `if (!waited || !ggml_sycl_execution_release_graph(ctx)) {`. Task 7d put a recovery between the refused release
   and the abort; the statement in `ggml_sycl_execution_drain_own_terminal` is now
   `if (!waited || (!ggml_sycl_execution_release_graph(ctx) && !ggml_sycl_execution_recover_and_release_graph(ctx))) {`.
   Pin the new statement whole (an unproven wait still goes straight to the abort: `!waited ||` comes first, so
   neither release nor recovery runs on it; say that in the comment above the pin). If the script pins the twin
   statement in `ggml_sycl_execution_drain_context_terminal_events`, check it the same way. If the script has no
   mutation self-test for this pin, do not add a framework; report it.
3. `tests/test-sycl-holder-census-source.py`, gate (H) "every return path of graph_compute runs the exit hooks":
   it flags the entry refusal Task 7a added at the top of `ggml_backend_sycl_graph_compute`:
   ```cpp
   if (auto * failed_ctx = ...; failed_ctx && ggml_sycl_async_failure_since(failed_ctx->async_failure_cursor)) {
       ggml_sycl_async_failure_report(failed_ctx, "graph_compute");
       return GGML_STATUS_FAILED;
   }
   ```
   **Ruling (lead):** the code is right and the gate learns the exception. The refusal returns before the graph
   begins anything: before the dispatch-owner scope, before any recording, staging or submission. The exit hooks
   close what a graph opened (they flush pending scatter state with a wait, advance the per-graph caches, publish
   staged owners, release tenant staging); here nothing was opened, and a flush would wait on a queue whose device
   has failed. What the failed context submitted earlier is cleaned by the first failed `synchronize`
   (`ggml_backend_sycl_graph_boundary_exception_cleanup`, which runs the exceptional exit).
   Change gate (H) so that a `return GGML_STATUS_FAILED;` is admitted when, and only when, all three hold: it lies
   before the first occurrence of `ggml_sycl_dispatch_owner_scope dispatch_owner(` in the function body; the text
   between the function's start and the return contains `ggml_sycl_async_failure_since(`; and the statement just
   before it is the `ggml_sycl_async_failure_report(` call. Exactly one return may use the exception (a second
   one fails). Add two mutants: (i) the same three-line refusal block moved to just after the dispatch-owner
   scope's construction is reported as skipping the exit hooks; (ii) a second bare `return GGML_STATUS_FAILED;`
   inserted before the refusal block is reported. Keep mutant `k18`.

Run each script as its ctest does (find the arguments with
`ctest --test-dir build -N -V -R '^<test name>$' | cat | grep -a 'Test command'`) and with plain `python3`; all
three exit 0, and the holder-census and replan-census self-tests report every mutant caught.

#### Part 5: `ctest` runs the contracts with the interpreter the shell uses

`find_package(Python3)` picks `/home/kainlan/.local/bin/python3.13` on this host, an interpreter without
`tree_sitter_language_pack`; the shell's `python3` (miniconda) has it. So every `alloc-zone` test, and the other
`ast` contracts, fail under `ctest` in every build directory with `tree_sitter_language_pack with the C++ grammar
is required`, while the same command passes by hand. That is how the allocation-zone contract stayed out of every
gate.
- Modify `scripts/sycl-build.sh`: add `"-DPython3_EXECUTABLE=$(command -v python3)"` to `configure_args`, next to
  the compiler lines, with a two-line comment giving the reason (ctest must run the Python contracts with the
  interpreter the developer's shell runs them with; CMake's own search prefers a versioned name that can be a
  different installation). If `command -v python3` is empty the script must stop with a clear error before
  configuring.
- An existing build directory keeps its cached interpreter until the script configures again: run
  `export TMPDIR=<dir under inkling/>; ./scripts/sycl-build.sh -r` once in `inkling/wt-t7a` (only while
  `pgrep -c -x ninja` prints less than 3; nothing in C++ changed, so it should compile little), then
  `cat build/CMakeCache.txt | grep -a Python3_EXECUTABLE` and `ctest --test-dir build -R 'alloc-zone' -j 4
  --timeout 600` must pass all ten.
- Add one line to `docs/development/sycl-fork-guide.md`, in the build section: after pulling this change, run the
  build script with `-r` once per build directory.

#### The sweep (two selections; both in every implementer brief and every merged-tree gate)

```bash
source /opt/intel/oneapi/setvars.sh --force
ONEAPI_DEVICE_SELECTOR=level_zero:0,1 ctest --test-dir build -L 'source' -LE 'model|cache|mem-handle|device|residency' -j 4 --timeout 300
ONEAPI_DEVICE_SELECTOR=level_zero:0,1 ctest --test-dir build -R 'alloc-zone|-source$|source-contract$|-audit$' -LE 'source|model|cache|mem-handle|device|residency' -j 4 --timeout 600
```
The second selects 22 tests, all Python (checked against `ctest --show-only=json-v1` on 2026-11-22). **Never widen
either selection by label.** On 2026-11-22 the lead tried `-L '^ast$|audit|policy|tdd'`: `tdd` and `policy` also
label compiled device tests, 163 tests ran four at a time on both cards without `GPU.lock`, and
`test-moe-mul-mat-id` timed out on the B50 with a GT reset (`06:01:05`, `xe 0000:09:00.0 ... reset done`). No
process or VRAM was left behind and `Shmem` stayed at 9 GB. Before a selection is changed, list it with
`--show-only=json-v1` and confirm every command is the Python interpreter.
**Read the Skipped count of a sweep, not only its failed list** (added 2026-11-22): a contract whose wrapper
exits 77 is not a pass. A sweep is valid when nothing in it reports Skipped.

#### Acceptance
- [ ] The three command groups above give the stated results, and Parts 4 and 5 theirs.
- [ ] The sweep (both selections, run in `inkling/wt-t7a` after Part 5's reconfigure) fails exactly the five
      known-red tests in the first selection and nothing in the second. Paste both `tests passed` lines and
      any `The following tests FAILED` block in the report.
- [ ] `git diff --stat` touches only the files of the file scope (Parts 4 and 5 add
      `tests/test-sycl-replan-census-source.py`, `tests/test-sycl-execution-abort-source.py`,
      `tests/test-sycl-holder-census-source.py`, `scripts/sycl-build.sh`,
      `docs/development/sycl-fork-guide.md`).
- [ ] Debt count for `G-CATCH` is two lower; no `--write-debt` was used.

**Commits (two, path-scoped, never amended):**
1. `scripts: exempt the async-failure drains' handlers from the catch clause, with reasons (kjoc)` — the three
   files under `scripts/sycl-alloc-zone-contract/`.
2. `tests: the join-queue pin and the async-failure contract follow Tasks 7a and 7b` — the two files under `tests/`.
3. `tests: three contracts follow the async-failure drains and the entry refusal (kjoc)` — Part 4's three files.
4. `scripts: ctest runs the Python contracts with the shell's interpreter` — Part 5's two files.

**Gotchas:**
- A hook blocks `grep`/`rg` as the first word of a command on repo files: use `cat FILE | grep -n` or `git grep -n`.
- codescout's index misses matches inside `ggml/src/ggml-sycl/ggml-sycl.cpp`; search it with `cat ... | grep -n`.
- Scratch copies go under `inkling/t7f-tmp/` (next to the worktree, on the root disk), never under `/tmp`, and are
  deleted before the report. For the fail-closed proof copy only what the script reads; if it needs the whole
  `ggml/src/ggml-sycl/` and `scripts/` trees, copy those two directories and nothing else.
- Do not build. `build/` in this worktree is from Task 7c and is only used by `ctest` to find the Python tests.
- Do not run any test that loads a model or touches a GPU; the sweep's `-LE` list excludes them. Keep `-j 4`.
- `debt.json` is shrink-only by rule. The synchronize re-key is a migration of the same three handlers; say so in the
  commit message so the next reader does not take it for growth.
- No C++ file changes. If you conclude one is needed, stop and report.

#### Parts 6 and 7 (added 2026-11-22, during the task)
Part 5 changed what the sweep runs. The interpreter CMake had picked has no `pytest`, so the wrapper of every
pytest-based contract exited 77 and ctest reported it Skipped: 128 of the first selection's tests had never run in
any build directory, and `test-sycl-static-storage-audit` in the second skipped for a missing module. With the
shell's interpreter they execute. Six of the first selection then failed (three on `master` too, see the baseline
above) and one of the second.
- **Part 6, three pytest contracts broken by this branch.** `tests/test-sycl-timeline-wait-graph-source.py` (the
  BCS and DMA drains in the compute-impl guard are `wait_and_throw()` since Task 7c),
  `tests/test-sycl-h2d-probe-source.py` (the probe's one wait per iteration, the same change) and
  `tests/test-sycl-moe-exec-window-timing-source.py` (the BCS queue and the timing queue are built through
  `ggml_sycl_make_queue` since Task 7a/7b; `ggml_backend_sycl_synchronize` tests the failure latch where it tested
  `err == 0`, Task 7d). Rule given to the implementer: a pin follows moved text only when the property the claim
  protects still holds; a property that no longer holds is a C++ defect and is reported, not re-pinned. Every
  property held. The flush claim is stricter than on `master`: the window-timing flush is skipped on any latched
  failure, not only when the wait's own error is set.
- **Part 7, the static-storage inventory.** `ff51e943c` (this branch) added three statics for the direct route's
  test hold (`g_q1_nvfp4_test_hold_mutex`, `g_q1_nvfp4_test_hold_armed`, `g_q1_nvfp4_test_held_completion`)
  without regenerating `docs/backend/sycl-static-storage-inventory.csv`. The classification columns of that file
  are generated from name, type and scope and cannot be written by hand; the rows are committed as generated and
  what the code says is in the commit message: all three and every use sit under
  `#ifdef GGML_SYCL_Q1_NVFP4_ROUTE_TESTING`, which only `ggml-sycl-q1-route-test-objects` and the
  `ggml-sycl-private-fixtures` interface define, so the product library never compiles them; every access is under
  the mutex. *Test-only residue:* a test that armed the hold and never released it would keep the completion's
  workspace leases until static destruction of the test binary, after backend teardown. The one user releases
  through an RAII guard.

**DONE 2026-11-22, merged as `7f8b118e6`** (task commits `ddd34ce30..9586bef9c`, eight commits, no C/C++ file).
One combined review, PASS WITH FINDINGS, nothing must-fix, no contract weakened, no C++ defect; one fix round.
A fresh re-review of the fix round closed all four findings (its sed check, hostile edits against gate (H) and a read of FindPython in CMake 4.1.2 included).

*What landed, beyond the parts above:*
- Six allowlist entries (`E-KJOC-*`) for the drains' handlers, each reason checked against its handler in review;
  `G-CATCH` debt 619 to 617 (two entries retired, synchronize's three re-keyed by ordinal).
- Holder-census gate (H) admits exactly one `return GGML_STATUS_FAILED;` that skips the exit hooks: before the
  dispatch-owner scope, after the failure test, in a block that is the report and the return alone. The review ran
  eleven hostile edits; the one it missed (a wait ahead of the report) is closed by the fix round and has a mutant.
- Replan census: four queue needles now require a wait, not a mention (`g_tp_device1_worker_queue` and the three
  split owners), with mutants. `g_block_exec_copy_queues` and `g_pipeline_copy_queue` are still matched by name:
  they are waited through a loop variable and an index.
- `test-sycl-h2d-probe-source.py` had a claim that was false on the real source but sat behind an earlier failing
  assert, so its per-chunk mutant passed vacuously; both now fail for the stated reason.
- The window-timing flush claim also pins that the drain's error is recorded in the latch before the failure test.
- `scripts/sycl-build.sh` passes `-DPython3_EXECUTABLE=$(command -v python3)` and, since the fix round, forces a
  configure when a build directory's cache holds another interpreter or none, so no build directory keeps
  skipping silently. FindPython takes an absolute hint over its cached `_Python3_EXECUTABLE` (read in the CMake
  4.1.2 module, and seen in `wt-t7a`'s cache).

*Sweep at the last commit, in `inkling/wt-t7a`:* first selection 198 of 206, the failed set exactly the eight of
the baseline; second selection 22 of 22, the ten alloc-zone tests among them.
*Merged tree at `7f8b118e6`:* `./scripts/sycl-build.sh` with no flag printed `refreshing cached Python3_EXECUTABLE: <unset> -> .../miniconda3/bin/python3`, reconfigured, and built with rc 0; the cache then held that interpreter in both entries. First selection 199 of 207, the failed set exactly the eight of the baseline; second selection 22 of 22; no test Skipped in either (before the fix: 128 and 4).

*Not taken:* a mutation self-test for `test-sycl-execution-abort-source.py` (it has none; its twin statement in
`ggml_sycl_execution_drain_context_terminal_events` is not pinned either); needles for the two queues waited
through a loop variable or an index.

---

### Task 7: Open the NVFP4/Q1_0 direct decode route

**Track:** L (lead orders it; an implementer makes the host-side edits, the lead builds and runs)
**Depends on:** Task 7a (the oracle passes on both cards); Tasks 2, 3 and 6 merged (the RED run needs the gate and a loadable model)
**File scope:**
- Modify: `ggml/src/ggml-sycl/ggml-sycl.cpp:11928-11934` (the constant and its comment), `:36536-36541` (comment)
- Modify: `ggml/src/ggml-sycl/moe-resolved-batch.hpp:249-253`, `:829-843` (comments only; the early return stays)
- Modify: every source contract that pins `k_moe_mmid_direct_route_validated = false`
- Modify: `docs/backend/sycl-static-storage-inventory.csv` (regenerate; the row at line 234 changes)

**Description:** The route's own ruling names its opening condition: B70 validation. Task 1's run ended red at
llama.cpp-kjoc; the passing runs are the ones Task 7a records. Flip
`k_moe_mmid_direct_route_validated` to `true`. One constant feeds the admission gate, the materialization gate and
the planner's reachability answer, so the workspace pool is planned, charged and materialized together. The early
return in `choose_moe_batch_executor` is not removed here: it now refuses only operands that fell through the direct
block (host-resident experts, a secondary card, prompt rows). Task 8 counts those.

**Acceptance Criteria:**
- [ ] `constexpr bool k_moe_mmid_direct_route_validated = true;` with a comment that cites the passing oracle logs
      (`t7a-oracle-b70.txt`, `t7a-oracle-b50.txt`) and the date, and states what the route covers (decode rows,
      primary residency, AoS).
- [ ] The comments in `moe-resolved-batch.hpp` and at `ggml-sycl.cpp:36536` no longer say NVFP4 never executes.
- [ ] `ctest --test-dir build -L source-contract -j 4 --output-on-failure` passes (these are pure Python).
- [ ] The static-storage audit pair passes after the CSV is regenerated.
- [ ] Lead: `sycl-q1-nvfp4-admitted-device` still passes on the B70 with the route open (one run).

**Implementation Guide:**

1. **RED** — the lead runs, before the edit, in the integration worktree:
`cat build/gates/inkling.err | grep -c 'MOE-DECODE-REFUSAL'` after one `bash scripts/sycl-canonical-gates.sh --gate inkling --selector level_zero:0`
(needs Tasks 2, 3 and 6 merged). Expected: `GATE inkling FAIL`, refusal count >= 1. This is the failing test.

2. **GREEN** — `ggml/src/ggml-sycl/ggml-sycl.cpp:11928-11934`:

```cpp
// The MoE MMID direct route (Q1_0/NVFP4 decode rows on the primary card, AoS) was fail-closed by owner ruling until
// B70 validation. Opened 2026-11-<day>: sycl-q1-nvfp4-admitted-device passed on the B70 and the B50 on driver 26.44
// (docs/backend/data/inkling2/t7a-oracle-b70.txt, t7a-oracle-b50.txt). Hoisted to file scope so the admission gate
// (ggml_sycl_mul_mat_id) and the materialization gate (load_end / context bind) read ONE constant and cannot drift
// apart -- materializing a pool for a route that cannot execute reserves VRAM nothing will ever consume, and refusing
// to materialize one the route CAN execute is a silent performance cliff.
constexpr bool k_moe_mmid_direct_route_validated = true;
```

Find the pins: `python3 - <<'EOF'` loop over `tests/*.py` and `ggml/src/ggml-sycl/tests/*` printing every line that
contains `k_moe_mmid_direct_route_validated` or `k_moe_mmid_route_reachable_compiled`; update each pinned literal
from `false` to `true` and each docstring that says the route is closed in an ordinary build. A test that asserts
"no pool is planned in an ordinary build" changes meaning: it must now assert that a pool is planned only for a model
with Q1_0 or NVFP4 experts. If such a test cannot be restated without reading planner code you have not been given,
stop and report to the lead; do not delete the test.

3. **Verify (lead)** — build, then one oracle run on the B70 (Task 1's ctest command), then the comparison in the
Gotchas below.

**Commit:** `git commit -m "sycl: open the Q1_0/NVFP4 direct decode route (B70 and B50 oracle passed, driver 26.44)" -- ggml/src/ggml-sycl/ggml-sycl.cpp ggml/src/ggml-sycl/moe-resolved-batch.hpp tests docs/backend/sycl-static-storage-inventory.csv`

**Gotchas:**
- With the constant `true`, `ggml_sycl_moe_mmid_route_reachable_in_build()` is true for every model. Before this
  commit is merged the lead must show that Mistral and GPT-OSS plans are unchanged: the `[LOAD-PLAN] compute slot` and
  `[PLACEMENT]` lines of one Mistral B70 gate run and one GPT-OSS B50 gate run, before and after, differ in nothing
  but timestamps. If a workspace pool is charged for a model without Q1_0/NVFP4 experts, that is a defect in the
  planner's condition, fixed in this task (charge only when the inventory holds such an expert), not accepted.
- `GGML_SYCL_Q1_NVFP4_ROUTE_TESTING` builds keep working: `q1_nvfp4_private_test_authorized` is an `||` operand.
- Edit `ggml-sycl.cpp` by exact-string replacement; it is 97k lines and other sessions' branches touch it.

**DONE 2026-11-22, merged as `ce8a3f27f`** (code freeze `0cbe9b572`; the section 12.5 completion `d72c0bf97`
merged as `d2ac34ce1`). The task grew from one constant to twenty-six commits, because opening the route
showed four defects the closed route had hidden. Reviews: spec, spec re-review, a whole-range quality review,
and a fresh re-review of both fix rounds; the last is PASS WITH FINDINGS, nothing must-fix.

*What landed, in order:*
- `5b51abc41` the planner charges an MMID pool only for a model that holds Q1_0 or NVFP4 experts;
  `3f2548276` the join-queue host task; `79d54a811` the fixture; `fe7e2ee5c` the flip;
  `cfab28c94` named refusals; `c67c34928` comments; `47bf6b5cf` tests for the deferred bind order.
- **The context bind** (`c1628c576`, hardened in `7ce1b01b7`, `b794ea4df`, `35e0fd7cc`). At `fe7e2ee5c` a real
  load printed eleven false context-bind WARN lines and no pool existed when decode asked for one: the load
  defers materialization to the bind, and the bind published against a plan snapshot that a later swap had
  replaced. `ggml_sycl_bind_materialize_live_mmid_workspaces` now publishes for the live snapshot and
  reconciles (`CURRENT`, `FOLLOWS_LIVE`, `REBOUND`, `REBIND_NOT_FOLLOWED`, `GEOMETRY_UNSTABLE`,
  `REBIND_REFUSED`, `EXCEPTION`); a refused in-place rebind retires the context under the identity the
  registry holds; a `SAME_IDENTITY_OTHER_PLAN` answer is reported only when the context does not follow the
  live snapshot. The bar for a device run is 0 context-bind lines, not a passing oracle: a passing oracle hid
  the eleven.
  `cfefd737e` and `dbf37608e` are the deferral contract: every report site named and controlled alone.
- **The host pool** (`defec841d`, `72889ec99`, `d09fe07a8`). `unified_alloc`'s no-growth pre-check
  compared `used + size` with the zone's reservation (about 64 MiB for Inkling) although llama's host compute
  buffers had grown the WEIGHT zone to 24 GB, so the 192-byte MMID host pool was refused.
  `host_zone_no_growth_bound(zone, reserved, capacity)` is `max(reserved, capacity)` for WEIGHT and the
  reservation for STAGING, SCRATCH and KV; the refusal names which of three causes applied.
- **Lock ranks** (`3802933d4`, `5e97a3f5c`, `786057358`, `7a00eb08a`, `d72c0bf97`). Section 12.5 of
  `docs/design/sycl-canonical-memory-architecture.md` ranks `g_lifecycle_plan_mutex` L3, the MMID registry
  mutex L4 and the pool mutexes L5, and lists what does not conform. Lead ruling 2026-11-22: graph compute
  takes the tensor-inventory lock (L1) under the graph-compute locks (L2, L3) at the into-empty republication
  and at four other sites; no rank removes that, so the ranks stand for every other path and the inversion is
  a recorded non-conformance. Two independent searches (implementer, reviewer) found no holder of L1 that takes
  L2 or L3, so it cannot close a cycle today. Both searches are by name, not a proof.
- **Release after the lock** (`7cd8aeaf4`). `retire`, `recover_quarantined` and `replace_plan` decide under the
  registry mutex and drop the erased contexts, and so the last pool owners, after it; `replace_plan` hands the
  displaced context out so it dies after the plan mutex too.
- **One predicate** (`f0976d787`): `ggml_sycl::moe_mmid_same_workspace_plan` answers "same MMID workspace plan"
  for the bind, the loan assert and the plan CAS. `30a653c94`: the follows question asks the device-global
  execution queue and reads no backend context. `0cbe9b572`: reconcile refusals print `reconcile-refused`, the
  bind's catch-all `bind-exception`.

*Device results at `0cbe9b572`, one run per arm, zero kernel fault lines, `Shmem` 10 to 11 GB:* route oracle
B70 and B50 pass, adapter test B70 passes, 0 context-bind lines; Mistral B70 gate prints `1, 2, ... 10`;
GPT-OSS B50 gate one answer line, no device loss; the `[LOAD-PLAN]` and `[PLACEMENT]` lines of both differ
from the run before the task only in a 2 MB free-VRAM reading; Inkling loads on the B70, the B50 and both
cards with 0 context-bind lines and 0 host-pool refusals. The Inkling token gate fails at this commit on the
down projection (Task 8a) and the prompt (Task 8b).
*Merged tree, `d2ac34ce1` (Task 7, Task 8a and the 12.5 completion), one build (`[713/713]`), one run per arm:* route oracle B70 and B50 pass (28 `PASS:` lines each, 0 context-bind lines), adapter test B70 passes, Mistral B70 gate passes, GPT-OSS B50 gate one answer line and no device loss, zero kernel fault lines. Sweep: first selection fails exactly the eight of the known-red baseline, second selection passes entirely, none skipped.

*Not taken (lead):* `unified_cache_note_host_task` is not `noexcept` inside the direct block's try; the bind's
catch-all retires conservatively; several intermediate commits fail the allocation-zone contract that the tip
passes (a bisect across this range must skip them); 136-column lines left by `8f1cabe52`.

---

### Task 8: Census — what still refuses with the route open, and the gap tasks

**Track:** L (lead; GPU, then plan amendment)
**Depends on:** Task 7 (which carries Tasks 1, 2, 3 and 6)
**File scope:**
- Create: `docs/backend/data/inkling2/t8-census-{b70,b50,both}.txt`
- Modify: this plan (append Tasks 8a, 8b, ... to the Task Detail Standard)

**Description:** One gate run per setup with the route open. Each either passes or names its next refusal. Three gaps
are expected from the route's own conditions (`ggml-sycl.cpp:87033-87052`): experts the B50 plan left on the host
(`HOST_CPU` recipe for an NVFP4 operand), prompt rows (`ne12 > 1`, outside the direct block), and whatever the
two-card scheduler split does with a secondary backend. None of these is confirmed. The census confirms or removes
each, and the lead writes one task per confirmed gap.

**Acceptance Criteria:**
- [ ] Three census files, each with the gate line, the count of `MOE-DECODE-REFUSAL` lines by `reason=`, `owner=` and
      `kernel=`, the `MOE-PROMPT-CANONICAL` / `MOE-EXEC` lines, and the first `E ` line of the run.
- [ ] Each census file also answers Task 5's question: the `[SYCL-PLAN] PP MoE oneDNN scratch ring` line, the count
      of `refusing unplanned PP MoE oneDNN batched scratch` lines with their `required=` and `planned_cap=` values,
      and whether any executor line names `ffn_gate_up_exps`. The lead then applies Task 5's decision rule and
      records the outcome in Task 5's section.
- [ ] For every refusal class: a new task in this plan with files, RED, GREEN, commands and commit; or a sentence
      stating the class did not occur.
- [ ] Each gap task closes the gap with a kernel or an executor for the loaded layout where the operand lives. None
      re-routes, converts, streams or refuses (CLAUDE.md, "SYCL Memory Ownership").

**Implementation Guide:**

```bash
for S in level_zero:0 level_zero:1 level_zero:0,1; do
  # one run per selector, GPU.lock held, Shmem < 30 GB first, 12 s settle after (see Task 1)
  bash scripts/sycl-canonical-gates.sh --gate inkling --selector "$S" | tee -a /tmp/x
  T=$(echo "$S" | tr -d ':,' ); { cat build/gates/inkling.out; \
    cat build/gates/inkling.err | grep -a -o 'reason=[a-z_]* \|owner=-\?[0-9]* \|kernel=[a-z0-9-]*' | sort | uniq -c; \
    cat build/gates/inkling.err | grep -a 'MOE-PROMPT-CANONICAL\|MOE-EXEC\|MOE-DECODE-CANONICAL' | head -5; \
    cat build/gates/inkling.err | grep -a -m1 ' E '; } > docs/backend/data/inkling2/t8-census-$T.txt
done
```

**Gotchas:**
- A refusal throws `ggml_sycl_fallback_error`; the run then prints `failed to eval` and exits 1. That is the expected
  shape of a gap, not a crash. A `GT reset` in the kernel log is a crash: stop, and no number from that card counts
  until the log is clean.
- A failure right after a crash on the same card is not a reproduction. One run per selector; do not rerun to "see if
  it sticks".
- The B50 holds 16 GB and the model is 22.9 GB: host-resident experts there are placement working as designed. The
  gap, if any, is the CPU executor for NVFP4, not the placement.

---

### Task 8a: The direct route admits one input row per selected expert (found 2026-11-22)

**Track:** L. **Depends on:** Task 7's bind fix (`c1628c576`); branch `task/inkling2-t8a` is cut from it and
merges after Task 7. **Found by:** the lead's Inkling gate on the B70 at `c1628c576`, the first run in which
the workspace is bound. `blk.0.ffn_gate_up_exps` is admitted (`[MOE-DIRECT-AUTHORITY-CANDIDATE]`); the next
node is refused and the graph fails:
`[MOE-DECODE-REFUSAL] tensor=blk.0.ffn_down_exps.weight ... reason=capability_unsupported type=nvfp4 layout=aos
kernel=device-mmvq-q1-nvfp4-aos capability=direct-recipe-candidate`.

**Description:** `build_moe_ffn` (`src/llama-graph.cpp`) gives the fused gate+up `MUL_MAT_ID` a src1 of
`[n_embd, 1, n_tokens]` and the down `MUL_MAT_ID` a src1 of `[n_ff, n_expert_used, n_tokens]`. The direct
block in `ggml_sycl_mul_mat_id` admits `ne11 == 1` in a production build and `ne11 == ids->ne[0]` only under
the private test authorization. Traced from the code (2026-11-22): the workspace planner already sizes for
`ne11 == top_k` (`plan_moe_mmid_workspaces`, `moe_mmid_plan_workspace`), the adapter
`mmvq_submit_q1_nvfp4_aos_id_admitted` accepts both shapes, the kernel indexes `id % ne11`, and no commit
message or document gives a reason for the restriction (it predates `06daafe61`, which added only the
test-only arm). The route oracle runs `ne11 = 1` and `ne11 = 3` for both types and passes on both cards.

**Ruling (lead, 2026-11-22):** production admits both shapes. This opens the kernel that exists for the
operand where it lives; nothing is re-routed or converted. The activation copy in the block is one flat copy of
`ne00 * ne11` floats with no contiguity check, which cannot go wrong for one row and can for several: a src1
whose rows are strided is copied row by row on the exact queue, every copy a dependency of the kernel, no host
wait added; a src1 whose elements are not contiguous inside a row is not admitted.

**File scope:** `ggml/src/ggml-sycl/ggml-sycl.cpp` (the direct block's admission and its activation copy, the
two comments that state what the route covers); `tests/test-sycl-moe-resolved-batch-source.py` and any other
contract that pins the block; `ggml/src/ggml-sycl/tests/test-q1-nvfp4-admitted-device.cpp`.

**Acceptance criteria:**
- [ ] RED commit first: the source contract fails on the current admission line; the device test has a
      strided-input case for `ne11 = 3` (Q1_0 and NVFP4) that the lead sees fail before the fix.
- [ ] The string `q1_nvfp4_private_test_authorized && ne11 == ids->ne[0]` is gone; the outer condition is
      unchanged.
- [ ] Lead, one run each: the oracle on both cards passes with 0 context-bind WARN lines; the Inkling gate on
      the B70 admits `ffn_down_exps` (an `AUTHORITY-CANDIDATE` line for it) and either passes or names its next
      refusal; the Mistral and GPT-OSS gates pass.
- [ ] Both sweeps: the failed set is the known-red eight, none skipped.

**Not in this task:** `choose_moe_batch_executor`'s early return, prompt rows (`ne12 > 1`), host-resident
experts, a secondary card.

**DONE 2026-11-22, merged as `bbdb6e4bc`** (reviewed at `6cf95a1a8`). Task commits on `c1628c576`:
`2b2acecf0` (RED tests), `7038e6119` (the admission, the row-by-row copy, the regenerated inventory),
`6cf95a1a8` (each passing device case prints its line). Spec review PASS WITH FINDINGS, quality review PASS WITH
FINDINGS, no defect in the production code, no fix round: every finding taken sits on lines Task 8b rewrites and
moved there.

*Device results, one run each, zero kernel fault lines, `Shmem` 9 GB:*
- RED, B70, `2b2acecf0`, predicted by the implementer to the index before the run:
  `FAIL: CPU oracle mismatch (type=q1_0 ne11=3 graph=strided pass=0) at 96: got 33989.679688, expected
  33.277046`. The old single block copy reads the 1000.0 filler between strided rows into row 1.
- `6cf95a1a8`, B70 and B50: the route oracle passes with 28 `PASS:` lines per card (6 through the production
  fixture, 4 strided), 0 context-bind WARN lines; the adapter device test passes on the B70.
- Inkling gate, B70, `7038e6119`: both MoE matrices take the direct route through `blk.19` in the warm-up
  decode, 0 refusals. The gate still fails, on the prompt (Task 8b). *Corrected 2026-11-22:* the warm-up is
  the only decode that run reached; the first decode after a prompt is refused (Task 8b).
- The gate command itself was wrong and had never run to its verdict: `llama-completion` enters conversation
  mode for a file with a chat template and throws on this one. Fixed on `feat/inkling2` (`66a4f0bd4`,
  `-no-cnv`, pinned in the stub test).

*Moved to Task 8b:* a strided test view that starts at a non-zero offset (a root-based copy would pass today);
one spelling for `ne00`/`ne10` in the block; an explicit `src1->type == GGML_TYPE_F32` conjunct; activation data
that differs per case, row and token (the workspace slot is reused, so a piece the copy loop skips still holds
the previous case's identical bytes and the oracle passes); a contract tokenizer that keeps numeric literals
(`for (int64_t row = 2;` is not caught today).
*Not taken:* an older contract test accepts the dependency-vector spelling anywhere after the mark (the new test
pins the loop); a `PASS:` line is printed before the fixture's teardown check.
*For the profile stage:* a strided src1 costs one copy submit and one `std::vector<sycl::event>` per row. The
usual graph gives a dense src1, which stays one copy.
*Merged tree:* see Task 7's block; one build and one gate run cover both merges.

**Also seen in the same run, recorded for the census (not fatal):** once per graph,
`[UNIFIED-CACHE] planned-mode runtime materialization rejected op=direct_stage_weight ... model=0 type=0
ne=[1,128,1,1]`. Traced: `stage_raw_host_source` in `binbcast.cpp` stages a small host-resident F32 weight that
the load never preloaded; the cache refuses it in planned mode and the op then copies it into a STAGING buffer
with a synchronous wait. The tensor is not identified yet (a weight with `model_id` 0 and 128 elements; the
candidates are the attention clip or relative-bias tensors). It costs a host wait per op and is a placement gap
(a weight the plan does not know); Task 8's census names the tensor and writes its task.

---

### Task 8b: The direct route takes prompt rows (`ne12 > 1`) (found 2026-11-22)

**Track:** L. **Depends on:** Task 8a; branch `task/inkling2-t8b` is cut from Task 8a's tip and merges after it.
**Found by:** the lead's Inkling gate on the B70 from Task 8a's build (`7038e6119`), with the gate command fixed
(`66a4f0bd4`, `-no-cnv`). The warm-up decode (one token) takes the direct route through `blk.19` with no
refusal. The 11-token prompt is refused at the first MoE node and the graph fails:
`[MOE-PROMPT-CANONICAL] tensor=blk.0.ffn_gate_up_exps.weight published=0 kind=-1 stable=0`, then
`[MOE-DECODE-REFUSAL] tensor=blk.0.ffn_gate_up_exps.weight occurrence=0 expert=84 owner=0
reason=capability_unsupported type=nvfp4 layout=aos kernel=mmvq-compat capability=local-mmvq queue_ready=1`.

**Description (traced by an explorer on `feat/inkling2`; the lines marked *checked* were re-read by the lead in
Task 8a's tree):**
- The direct block in `ggml_sycl_mul_mat_id` admits `ne12 == 1` and `ids->ne[1] == 1` only, and reads its
  operand from `retained_decode_batch_result`, which is built only when `ne12 == 1` and is the only build that
  passes a queue capability. The capability function offers the direct recipe for
  `phase == moe_route_phase::DECODE && rows == 1` only (*checked*).
- A prompt batch therefore falls through to the retained hybrid route. Its capability answer is `MMVQ_COMPAT`
  (`local-mmvq`), and `choose_moe_batch_executor` (`moe-resolved-batch.hpp`) refuses every Q1_0/NVFP4 device
  recipe by design. The refusal is printed by a lambda shared by decode and prompt whose label is a fixed
  string, which is why a prompt batch prints `MOE-DECODE-REFUSAL`.
- The adapter `mmvq_submit_q1_nvfp4_aos_id_admitted` already takes `n_tokens` (*checked*): it sizes
  `occurrences = top_k * n_tokens` and `activation_rows = ne11 * n_tokens`, uploads `occurrences` ids, and the
  kernel reads expert `ids[token][slot]`, activation row `[slot % ne11][token]` and writes `[token][slot]`.
  The direct block passes `n_tokens = 1`.
- The MMID workspace is planned at load for `c = min(n_ctx, n_ubatch)` tokens (`moe_mmid_capacity`, *checked*)
  with `ne11 = top_k = n_expert_used`, and admission derives the token count from the authority's bindings
  (`bindings->size() / top_k`). So the pools already hold a whole ubatch.
- The recipe's own workspace plan (`plan_moe_q1_nvfp4_device_workspace`) is given `max_prompt_chunk_rows = 32`
  (*checked*). Whether `validate_moe_execution_recipe` would reject a direct-recipe prompt above 32 rows is
  not traced.
- No other prompt executor takes these types: the batched oneDNN table leaves them out because of the same
  gate, the MXFP4 paths are type-gated, the prompt ring refuses them.

**Ruling (lead, 2026-11-22):** the direct block admits a prompt batch and submits it once, through the same
adapter, with `n_tokens = ne12`. This opens the kernel that exists for the operand where it lives; nothing is
converted, re-routed or sent to the CPU, and `choose_moe_batch_executor` stays as it is.
- One submission per `MUL_MAT_ID` node, one terminal event, every copy a dependency of the kernel on the exact
  queue, no host wait added.
- The ids are the immutable prompt snapshot, all `top_k * ne12` of them. A kernel that used token 0's ids for
  every token must fail the device test.
- The activation copy and the output copy cover `ne12` tokens. A src1 whose rows or tokens are strided is
  copied piecewise on the exact queue, as Task 8a does for rows; a src1 whose elements are not contiguous
  inside a row is not admitted.
- One source for the size: the MMID workspace plan. If the recipe's 32-row chunk plan binds on this path, make
  the recipe's plan agree with the workspace plan for the direct recipe; do not chunk the submission to 32.
- `ne12` above the admitted capacity cannot come from a ubatch (`ne12 <= n_ubatch`). If it is seen, the block
  refuses it with a reason that names the capacity; it is not chunked and not truncated.
- The shared refusal line names the phase it refused (`MOE-PROMPT-REFUSAL` on a prompt batch). Every contract
  and script that searches for the old string on a prompt batch moves with it.
- Speed is not this task. The kernel is a row kernel; what it costs on 512 tokens is Stage 2's measurement.

**Added at the checkpoint (2026-11-22), a defect the implementer found and its ruling:** the block passes the
ids tensor's own storage as the adapter's upload target, and the adapter writes the packed `[token][top_k]`
snapshot there. In a model, ids is the `ggml_argsort_top_k` view with `nb1 = n_expert * 4`. For one token the
write puts the same values in the same places. For a prompt, token `t` lands at `t * top_k` instead of
`t * n_expert`, and from `top_k * ne12 > n_expert` on (Inkling: 17 tokens) it overwrites later tokens' ids,
which the down `MUL_MAT_ID` and the routing-weight `get_rows` read afterwards. The test fixture builds ids
contiguous, so no fixture run could show it.
- *Ruling:* an op does not write its input. The kernel reads the ids tensor in place with its own strides, as
  every other device MoE path here does (`ggml_sycl_get_moe_ids_device_ptr_exact`), and the upload is removed.
  The host snapshot stays the authority for which experts are resolved and leased; the adapter keeps its range
  check over it. What replaces "the kernel reads the snapshot": the snapshot was read from that storage, its
  producer has completed, and nothing writes it before the kernel.
- *Not taken:* a planned ids pool in the MMID workspace (a second copy of bytes already on the device, in a
  geometry Task 7 is editing); admitting only contiguous ids (refuses the real model).
- File scope gains `ggml/src/ggml-sycl/mmvq.cpp`, `mmvq.hpp` and
  `ggml/src/ggml-sycl/tests/test-q1-nvfp4-adapter-device.cpp`. Both device tests get a strided-ids case that
  asserts the ids bytes are unchanged after the compute.
- Expected side effect, not measured: one host-to-device copy less per `MUL_MAT_ID` in decode.
- Also ruled: the capability arm's widening must not steer a prompt operand with a host-resident or
  secondary-card expert into an abort; both end in a named refusal. Recorded as debt, not fixed here: for a
  direct recipe `recipe.workspace` (the 32-row chunk plan) is a size nothing allocates, a second figure for one
  thing.

**Checkpoint before any GREEN code (report to the lead, then wait):**
1. Where the prompt operand for the direct block comes from: pass the queue capability to the prompt build, or
   build the block's operand the same way for every `ne12`. Say which and why.
2. Whether the pointer table the block uses (`ggml_sycl_upload_moe_retained_ptr_table_from_batch` or its
   peer) is indexed by expert id for a multi-token batch.
3. Whether `validate_moe_execution_recipe` or any other check binds the 32-row chunk on this path.
4. What `[MOE-PROMPT-CANONICAL] published=0 kind=-1 stable=0` means for an AOS NVFP4 operand and whether the
   direct block needs the publication.
5. Every consumer after admission that assumes one token (byte counts, the output shape, counters, the
   completion, the join queue).

**File scope:** `ggml/src/ggml-sycl/ggml-sycl.cpp` (the direct block, the capability function's direct-recipe
arm, the shared refusal label, the comments that state what the route covers);
`ggml/src/ggml-sycl/moe-resolved-batch.hpp` only if checkpoint item 3 requires it;
`tests/test-sycl-moe-resolved-batch-source.py` and any other contract that pins the block or the label;
`ggml/src/ggml-sycl/tests/test-q1-nvfp4-admitted-device.cpp`.

**Acceptance criteria:**
- [ ] RED commit first: the source contract fails on the `ne12 == 1` admission and on the decode-only
      capability arm; the device test has prompt cases the lead sees fail before the fix.
- [ ] Device test cases, Q1_0 and NVFP4, `ne11 = 1` and `ne11 = top_k`, through the production fixture (no
      private authorization): 2 tokens, 33 tokens (past the recipe's 32), the fixture's full capacity, and one
      case with src1 strided across tokens. Every token selects different experts. The oracle has a token
      axis. Each passing case prints its line.
- [ ] One case above the capacity is refused by name and the graph fails cleanly (no abort).
- [ ] Lead, one run each: the oracle on both cards passes with 0 context-bind WARN lines; the Inkling gate on
      the B70 passes or names its next refusal; the Mistral and GPT-OSS gates pass.
- [ ] Both sweeps: the failed set is the known-red eight, none skipped.

**Not in this task:** the speed of prompt rows, `choose_moe_batch_executor`'s early return, hybrid layers (host
experts, the B50), a secondary card, the small F32 weights staged at run time.


**DONE 2026-11-22, merged as `e995206d3`** (re-reviewed at `5df0ba93c`, device runs at `0f4060d0f`; the merge's
tree is the tested tree, `7387999a8`). Task commits on Task 8a's tip: `2354c44f3`, `9b6689aa3` (RED),
`8ed0c3204` (prompt rows, ids read in place), `356d745c6`, `e9452b615` (every decline names its step, in the
file's execution error names), `7e907eccd` (every node dispatch holds the tracked graph open), `ce63eb0fd`
(merge of Task 7), `6ee2a4058`. Fix rounds: `3f2927684` (only the outermost dispatch scope seals or quarantines
the tracked graph) and `05f37d519..5df0ba93c` (twelve commits, findings F1 to F9). `b607a4315` merges
`d5c82cdff` (Tasks 8h and 8f) into the branch; `2c2f9ced5`, `e1aa9e902`, `bf91248f3`, `0f4060d0f` are
wording and contract follow-ons the lead read. Reviews: spec PASS WITH FINDINGS, quality PASS WITH FINDINGS,
re-review of the F round PASS WITH FINDINGS with F1 to F9 all fixed.

*What the F round changed:* `graph_compute_unchecked` drains the terminal this backend left submitted before it
takes L2 and L3 (a moved wait, not a new one: `synchronize` runs the same wait); the direct route's precondition
is 16 named `const bool`s used by the `if` and by the decline list; the execution tripwire decides under
`execution_state_mutex` and logs after it is released; the dispatch census requires a scope at top brace depth
before every node and lists what it exempts; the adapter refusal logs `route=direct step=adapter` before it
throws; the legacy MMID admission asks `moe_mmid_workspace_geometry_holds`.
*Wording corrected against the ruling above:* decline lines print at ERROR, not WARN. From this task on a
refusal count means both labels, `MOE-DECODE-REFUSAL` and `MOE-PROMPT-REFUSAL`; the criteria of Tasks 7 and 8
that name only the first predate the second.
*Changed 2026-11-23 (ruling: a direct-route decline that falls through to an executor that runs the op is not a
refusal):* a decline before the mark prints `[MOE-DIRECT-DECLINE] phase=<decode|prompt> tensor=... route=direct
step=...` at WARN, and the retained route core runs the op. Only the two refusals after the mark, `host_marker_arm`
and `adapter`, keep the phase's refusal label, at ERROR. A refusal count no longer counts a decline; a count of
`route=direct` lines counts both, as the criteria above that name it do.

*Device results at `0f4060d0f`, one run each, zero kernel fault lines, `Shmem` 11 GB
(`docs/backend/data/inkling2/t8b-lead-runs-0f4060d0f.txt`; the runs at `6ee2a4058` are in
`t8b-lead-runs-6ee2a4058.txt`):*
- Inkling gate, B70: PASS, `1, 2, ... 10`, 0 refusals. The first Inkling token gate that has passed.
- Inkling gate, both cards (`level_zero:0,1`): PASS, same output, 0 refusals. The placement is the B70's; the
  B50 holds nothing (Task 8d).
- Inkling on the B50 alone: not run at this commit. At `6ee2a4058` it is refused by name (Task 8c).
- NVFP4/Q1_0 admitted-device test: passes on the B70 and the B50, 56 `PASS:` lines each, 0 context-bind lines.
  *Corrected 2026-11-22:* the run recorded here as the B50 was a second run on the B70. The lead's runner
  passed the selector to `ctest`, and the registration's `ENVIRONMENT` property sets
  `ONEAPI_DEVICE_SELECTOR=level_zero:0` over it. The first real B50 run is on the merged tree at `85d0720ed`:
  rc 0, 56 `PASS:` lines (`docs/backend/data/inkling2/t8e-admitted-b50-85d0720ed.txt`).
  Adapter device test: passes on the B70.
- Mistral gate, B70: `1 .. 10`. GPT-OSS gate, B50, no `-c`: one answer line, no device loss.
- In every log: 0 `EXECUTION-TRIPWIRE`, 0 `route=direct` declines, 0 `failed to begin tracked execution graph`,
  0 `begin-path drain wait threw`.
- Scheduler print, B70: one decoded token is 105 splits, 52 of them on the CPU (it was 282 and 141). What is
  left: 24 `FLASH_ATTN` and 48 `SET_ROWS` on the 24 host KV slots (Task 8e) and the 4 BF16 expert layers
  (Task 8g). `docs/backend/data/inkling2/t8-split-census-2026-11-22.txt`.
- `llama-bench -p 512 -n 128`, B70, one sample, host load 11.5: **pp 41.71 t/s, tg 4.49 t/s**
  (`t8b-bench-inkling-b70-0f4060d0f.jsonl`). At `6ee2a4058`, before Tasks 8h and 8f: 39.47 and 4.36. Removing
  89 CPU splits per token moved decode by 3 %, which is inside single-run noise on this card. The one-`SCALE`
  splits and the `GET_ROWS` split were not where the time goes; what is, the profile in Stage 2 has to say.

*Found by these runs, not caused by this task:* the first GPT-OSS B50 run reserved its arena as two chunks.
`[VRAM-ARENA] Rebuilding unused early arena` destroys the 14292 MB chunk and allocates one of the same size
with different zone sizes; the third such allocation of the load returned null without throwing, nothing logged
it, and the N-chunk fallback carved a separate 128 MB KV zone out of the weight zone. The plan then put 8 expert
triplets (100.9 MB) on the host. The gate still passed. A second run from the same build reserved one chunk and
its plan lines equal the baseline. It is the first two-chunk reservation in 155 run logs of this branch. Two
tasks owed (below): say so when the single allocation returns null, and re-carve the zones in the chunk the
arena already holds instead of freeing and allocating the same size.

*Asked for by the re-reviewer, not run:* `test-llama-archs` (back-to-back computes reach the entry drain; it
goes with the merged-tree gates after Task 8e), a two-context run on one device, a decode A/B against
`3f2927684`. The A/B at `6ee2a4058` against the integration tip showed no cost on GPT-OSS B50
(`t8b-ab-gptoss-b50-e8b13c2b5-vs-6ee2a4058.txt`).
*Sweeps at `0f4060d0f` (implementer, `TMPDIR` inside `build/`):* sweep 1 fails the known-red eight only of 208,
sweep 2 passes 22 of 22, none skipped.

---

### Task 8c: A `MUL_MAT_ID` node that selects card experts and host experts runs both (found 2026-11-22)

**Track:** L. **Depends on:** Task 8b (merged).
**Found by:** the lead's Inkling gate on the B50 from Task 8b's build (`6ee2a4058`). The load places 21.3 GiB
on a 16 GB card by pinning about 10 GB of experts in host memory. The warm-up decode is refused at the first
node that selects one of them, and the graph fails:
`[MOE-DECODE-REFUSAL] tensor=blk.15.ffn_gate_up_exps.weight route=direct step=precondition failed=all_primary
occurrence=0 expert=23 residency=host owner=-1 layout=aos operands=8`, then the retained route's
`reason=capability_unsupported ... kernel=device-mmvq-q1-nvfp4-aos capability=direct-recipe-candidate`, then
`[SYCL] recoverable runtime fallback failed: MUL_MAT_ID retained hybrid executor refused route`. The prompt
prints the same pair with `MOE-PROMPT-REFUSAL` and `operands=112`. The B70 holds every expert and passes.

**Description (traced by an explorer in Task 8b's tree at `6ee2a4058`, read not run; line numbers are that
tree's and move with every merge, so find each site by name):**
- The host half exists. ggml-cpu has `ggml_vec_dot_nvfp4_q8_0` and `ggml_vec_dot_q1_0_q8_0`. The backend's
  executor for a host-resident Q1_0/NVFP4 expert is `ggml_sycl_cpu_moe_host_aos_execute` (`cpu-dispatch.cpp`):
  one task at a time, single-threaded, staged through a host-pinned `moe_q1_nvfp4_recipe_workspace` that the
  plan reserves (`moe_host_recipe_workspace_bytes`, `unified-cache.cpp`), run from a `std::async` thread in the
  retained core, its rows written into `dst` by the same pending scatter MXFP4 uses.
- A batch whose selected experts are ALL host-resident already runs: `ggml_sycl_moe_direct_batch_all_host`
  lets the direct block pass it on silently and the retained core runs the HOST_CPU recipes.
- A tensor with NO expert on a card already runs: `supports_op` declines it and the CPU backend takes the node
  (`ggml_sycl_moe_tensor_all_experts_on_host`).
- The mix does not run. `choose_moe_batch_executor` (`moe-resolved-batch.hpp`) returns
  `CAPABILITY_UNSUPPORTED` for every Q1_0/NVFP4 recipe that is not HOST_CPU, by design: its comment says these
  types run only through the direct block. The direct block requires every operand PRIMARY on the context's
  device. So in a mixed batch the host operands pass, the card operands are refused, and
  `append_retained_operand` throws. The hybrid decode record build (`ggml_sycl_moe_hybrid_decode_record_build`)
  asks the same chooser per expert and declines for the same reason.
- `mmvq_submit_q1_nvfp4_aos_id_admitted` computes all `top_k * n_tokens` occurrences from the ids tensor on
  the device; the host ids are only range-checked. It cannot take a subset.
- How MXFP4 does the mix (`ggml_sycl_moe_hybrid_decode_event_chained`): the pointer table is indexed by
  expert id, a host expert's slot names a card expert as a stand-in, the device kernel computes every slot,
  and the CPU job's rows replace the host slots through a flagged scatter chained on the in-order queue.
- The CPU expert pool (`ggml_sycl_cpu_expert_mul_mat`, `cpu_expert_mul_mat_batched_run`) asserts these types
  out ("must use its admitted host recipe").
- The CPU expert rate table (`placement_cpu_expert_rate_measured`, `kv-room-cost.hpp`) has no Q1_0 or NVFP4
  row; both read the 40 GB/s default, flagged unmeasured. Tasks 15 and 16 own the row.

**Ruling (lead, 2026-11-22):** placement decides the executor, per occurrence. A card-resident expert runs in
the admitted device kernel, a host-pinned expert runs on the CPU through the host recipe that already exists,
and one node may do both. Nothing is converted, staged to the card for the purpose, or read from host memory
by a GPU kernel.
- The direct block is the one place a Q1_0/NVFP4 node is executed. It admits a batch whose operands are each
  PRIMARY on its device or HOST; `choose_moe_batch_executor`'s refusal stays, because no generic executor
  runs these types.
- The device kernel must not compute a host occurrence from a stand-in expert and must not read a host
  pointer. It skips an occurrence whose expert is not on the card (the table slot says so) and leaves that
  output row alone. This differs from the MXFP4 stand-in on purpose: on the B50 about half the experts are
  host-pinned, so a stand-in would spend about half the device kernel on rows that are thrown away. If the
  checkpoint shows a skip cannot be had without a second kernel image, say so before writing one.
- The host rows are computed by `ggml_sycl_cpu_moe_host_aos_execute` and reach `dst` through the existing
  scatter, ordered after the device kernel's output copy on the in-order queue. One terminal event per node
  that covers both legs; the bundle's leases are released by it, not before the host leg is done.
- No host wait on the submitting thread. The host leg waits for its activation and ids on its worker, as the
  MXFP4 job prologue does.
- A secondary-card operand (`residency=secondary`) is still refused by name. It is Task 8d's.
- *Added 2026-11-22 from Task 8b's spec review:* since Task 8b the kernel reads the ids on the device and
  indexes a pointer table built from the host snapshot. The two agree by the per-layer cache invariant; if
  they did not, the kernel would read a slot nobody leased, or a null one, and the direct block's `catch`
  would not see it. This task's skip of a slot that is not on the card closes the null case. Add a
  device-side range check of the id against the table size as well.
- Speed is not this task. One task at a time on one thread is what exists; its cost is Stage 2's measurement,
  and the pool or a threaded recipe is a Stage 3 candidate.

**DONE 2026-11-23, merged as `560de719e`.** Evidence: `docs/backend/data/inkling2/t8c-lead-runs-e9cbe30dc.txt` and
the B50 decode profile `t8c-kprof-tg-b50-5de7dc80a.csv` beside it. Final head `e9cbe30dc`.
- *What runs now.* A `MUL_MAT_ID` node whose selected experts are partly on the card and partly host-pinned runs
  both legs: the admitted device kernel for the card occurrences (a checked-slot kernel: a null slot or an id out
  of range writes NaN rows, an id below zero writes zero), one `std::async` host job per mixed node for the host
  occurrences through the host recipe, a D2H gather of the activation rows, per-run H2D scatters of the host rows,
  and one terminal event that covers both. Inkling 2 Mini loads and passes its gate on the B50 alone for the first
  time, and still passes on the B70 and on both cards.
- *Measured (orientation, under host load).* B50 alone: pp512 15.71 t/s, tg128 6.07 t/s (one bench arm), gate
  decode 4.88 t/s. B70, ABBA against the Task 8g tree: 47.57 / 15.26 and 47.33 / 15.35 before, 46.98 / 15.08 and
  47.04 / 15.06 with this task: about 1% lower decode, inside the B70's noise. On the B50 the plan puts 7987.7 MB
  of routed experts on the card and 10723.3 MB in host memory; a decoded token is 13 scheduler splits, 6 on the
  CPU (four BF16 expert layers that are host-pinned, and one KV layer demoted to the host tier with its
  `FLASH_ATTN` and `SET_ROWS`); the NVFP4 kernel is 66 device calls of 388 us, 25.6 ms of a 179 ms token.
- *A failure the first device run found.* The host rows came back 0.000000: the non-DL getter in
  `cpu-traits-support.cpp` handed out ggml-cpu's F16 tables before `ggml_cpu_init` had filled them. The getter now
  fills them once. `587c54560` alone is red on `test-sycl-private-cpu-traits-source` (fixed by the next commit):
  a bisect must not stop there.
- *Also fixed here, because the run met it.* `test-sycl-moe-resolved-batch` crashed at exit: the cache asked the
  backend for its device index during static destruction. The cache stores its device index now; the test is
  registered `cache;device`, pinned, serial.
- *Reviews.* Spec PASS twice (seven items, four minors fixed). Quality PASS with three minors, all fixed: the
  catch parks a host leg only before the terminal task is submitted; one upload builds the retained table and a
  mixed node's card table; a workspace refusal prints `planned=` only for the recipe workspace.
- *Mistral and GPT-OSS on the final head, one bench load each (llama-bench -r 3; master's figures of 2026-11-21
  are in `docs/backend/sycl-perf-baselines.md`):*
  | model | card | pp512 | tg128 | master `278a6e4a3`, 2026-11-21 |
  |---|---|---:|---:|---|
  | Mistral 7B Q4_0 | B70 | 3348.2 ± 8.5 | 109.05 ± 1.34 | 3228.8 / 109.2 |
  | Mistral 7B Q4_0 | B50 | 1342.5 ± 1.0 | 46.02 ± 0.23 | 1329.0 / 44.1 |
  | GPT-OSS 20B MXFP4 | B70 | 1754.4 ± 19.8 | 52.84 ± 0.69 | 1628.9 / 36.4 (mixed run) |
  | GPT-OSS 20B MXFP4 | B50 | 553.7 ± 5.1 | 35.22 ± 0.17 | 550.3 / 34.69 |

  No builder at either end of any arm, load average about 6. Not interleaved with a master build: these read as
  "not below master's own figures on the same driver", not as a gain.
- *Accepted as is.* The re-review's one optional note: the workspace refusal's log call is written once per branch
  of the `planned` test. Behaviour is correct; a tidy-up would have cost a rebuild and a second device set.

**Checkpoint before any GREEN code (report to the lead, then wait):**
1. How the pointer table the direct block uploads represents a host expert today (null, absent, or a
   stand-in), and what the kernel needs to skip one without a second image.
2. Where the host leg gets its activation rows and its ids for the direct block, which stages neither to the
   host today, and what that costs per node (one D2H of `ne11 * ne12` rows at most).
3. How the host rows' scatter and the block's terminal event combine into one terminal, given that the pending
   scatter is flushed at the first consumer and not at a terminal.
4. Whether the host recipe workspace the plan reserves covers a prompt batch (`n_expert_used * ubatch` rows)
   when only some occurrences are host occurrences, and what refuses if it does not.
5. Whether the hybrid decode record build must change too, or is not reached once the direct block takes the
   mix.

**File scope:** `ggml/src/ggml-sycl/ggml-sycl.cpp` (the direct block, its precondition and decline lines),
`ggml/src/ggml-sycl/mmvq.cpp` and `mmvq.hpp` (the admitted adapter and its kernel),
`ggml/src/ggml-sycl/cpu-dispatch.cpp` only if checkpoint item 2 requires it,
`ggml/src/ggml-sycl/tests/test-q1-nvfp4-admitted-device.cpp`, `tests/test-sycl-moe-resolved-batch-source.py`,
`tests/test-sycl-moe-refusal-reason-source.py`.

**Acceptance criteria:**
- [ ] RED commit first: the source contract fails on the all-PRIMARY precondition; the device test has mixed
      cases the lead sees fail before the fix.
- [ ] Device test cases through the production fixture, Q1_0 and NVFP4, decode and a prompt batch: one host
      occurrence among card occurrences, all but one host, and a prompt in which different tokens mix
      differently. The oracle is the CPU result for every row. A kernel that computed a host row from another
      expert must fail; so must one that left a card row unwritten.
- [ ] A secondary-card operand is refused by name and the graph fails cleanly.
- [ ] Lead, one run each: the oracle on both cards with 0 context-bind lines; the Inkling gate on the B50
      passes or names its next refusal; the Inkling gate on the B70, the Mistral gate and the GPT-OSS gate on
      the B50 pass.
- [ ] Both sweeps: the failed set is the known-red eight, none skipped.

**Not in this task:** a secondary card (Task 8d), the CPU expert pool for these types, the rate-table row, the
speed of the host leg.

**Checkpoint result (implementer, read-only, 2026-11-22) and what it corrects above:**
- A host expert never reaches the pointer table today: `make_moe_batch_local_view` refuses any operand that is
  not PRIMARY, so the block declines at `step=retained_table`. The upload needs `on_device`. A slot that was
  written once and whose handle was dropped later can still hold the old pointer. The kernel
  (`mul_mat_vec_q_id`) reads `expert_ptrs[expert_id]` with no null check and no range check.
- The ids are already on the host on both paths (decode: `ggml_sycl_copy_ids_to_host`, an existing wait;
  prompt: `prompt_ids_snapshot`). The activation rows are not: the host leg needs one D2H copy of the unique
  token rows of `activation_f32`. `ggml_sycl_cpu_moe_host_aos_execute` needs no change.
- The plan's host recipe workspace (`moe_host_recipe_workspace_bytes`, `max(n_expert_used, 1) * 512` rows)
  covers a prompt micro-batch.
- The sentence above about the hybrid decode record build is wrong: that build is not reached for Q1_0 or
  NVFP4 at all (`moe_decode_direct_request_admissible` rejects the dedicated-route types first). It does not
  change in this task.
- Four gaps outside the first file scope: the workspace registry's `admit` demands a device binding for every
  occurrence and derives the token count from the binding count (G1); the local view refuses a HOST operand
  (G2); the bind loop and the queue-capability loop walk every operand (G3); the direct block has no flush of
  another node's pending host scatter before it reads `src1` (G4).

**Rulings (lead, 2026-11-22):**
- *Table invariant.* A slot of the expert pointer table is null or a pointer its owner holds a lease for.
  The device table is zeroed when it is created, every site that drops a slot's handle nulls the slot, and a
  HOST operand's slot is null with no handle. The retained table is not re-uploaded per token.
- *An occurrence the device kernel does not compute is written as a quiet NaN.* This covers a null slot and
  an out-of-range id, and it amends "leaves that output row alone" above: the host leg's scatter is ordered
  after the output copy and overwrites the host rows, and a row nobody writes is seen. The two things the
  first ruling forbids still hold: no host row computed from another expert, no read through a host pointer.
  The checks are a compile-time property of the Q1_0/NVFP4 instantiation; the kernel images of the other
  callers of `mul_mat_vec_q_id` do not change.
- *No inherited wait.* If the input marker is not in play, a batch with a host operand declines before
  admission with `step=host_input_marker` and names the knob.
- *No abort.* Every host task is validated on the submitting thread first (a refusal is a named decline). A
  failure inside the worker fails the graph at its boundary through the path Task 7a built; if that path
  cannot carry it, the worker writes NaN and prints one ERROR line.
- *Scatter.* The block joins its own job and submits the H2D of the host rows inside its own `try`, with the
  terminal on the last of them and the leases released in the terminal's host task. The block flushes a
  pending host scatter before its activation copy, where the other routes do. The flush's
  `GGML_ABORT("Deferred scatter failed")` is replaced by a failed graph if every caller can propagate one.
- *Scope expanded* to `ggml/src/ggml-sycl/moe-mmid-workspace.{hpp,cpp}` and
  `ggml/src/ggml-sycl/moe-resolved-batch.hpp`: `workspace_admission_shape` carries the token count, the
  bindings are the card occurrences with their batch occurrence index (strictly increasing, below
  `tokens * top_k`), the view skips HOST operands, and a host operand never enters the table owner's retain.
- *All-host batches* stay on the retained core.
- *Test seam.* The mixed fixture gets its host experts from the placement planner under a forced budget, and
  fails (not skips) when the planner gives none or all. A test-only hook only if the planner cannot give a
  deterministic split, with the reason. Adapter-device cases call the adapter directly: card rows equal the
  CPU oracle, a null slot's row and an out-of-range id's row are NaN, a never-written slot is null.
- *Reported, not fixed here:* the number of per-node host workspaces that can be live at once in one decoded
  token on the B50.

**RED (2026-11-22, `6ff4bdc22`):**
- Lead, one run of `sycl-q1-nvfp4-admitted-device` on the B70: the 56 existing cases pass, then the first
  mixed case fails as predicted: `[MOE-DECODE-REFUSAL] tensor=blk.0.ffn_gate_exps.weight route=direct
  step=precondition failed=all_primary occurrence=0 expert=2 residency=host owner=-1 layout=aos
  operands=3`, `MUL_MAT_ID retained decode executor refused route`, `FAIL: mixed graph compute failed
  (type=q1_0 ne11=1 tokens=1)`. 0 kernel fault lines. The adapter-device test is not run at RED: its new
  case puts a null slot in front of a kernel that does not check yet.
- *Test seam, accepted.* The forced budget never reaches the planner's expert pack, and the planner's
  percentage steps are far larger than a synthetic expert, so the planner cannot give a deterministic
  split. The fixture uses a cap on the device expert groups inside the planner's own pack, compiled only
  with `ROUTE_TESTING`, and reads the host set back from the plan. The reason is a comment at the hook.
- *Left in place, with the reason:* the flush's `GGML_ABORT("Deferred scatter failed")` (two of its
  callers, `free` and `synchronize`, return nothing and cannot carry a failed graph) and the retained
  core's worker abort. Both are in the owed list.

---

### Task 8d: Experts on the second card (recorded 2026-11-22)

**Found by:** the lead's Inkling gate on `level_zero:0,1` from Task 8b's build. With
`GGML_SYCL_MOE_MULTI_GPU=0`, which every gate sets, the load puts all 21.3 GiB on the B70 and the B50 holds
nothing: the run prints `1, 2, ... 10` with 0 refusals and is the B70 setup with an idle second card. No
secondary cache arena is registered when the variable is 0, so overflow would go to host, not to the B50
(read, not run). With the variable on, an NVFP4 expert owned by device 1 resolves as SECONDARY, MXFP4's
secondary executor is SOA-only, and the direct block would print `failed=all_primary ... residency=secondary
owner=1`. The variable defaults ON when unset (`ggml_sycl_moe_multi_gpu_requested`), which CLAUDE.md states as
opt-in.
**Direction (lead):** a secondary-owned expert runs on the card that holds it, through the same admitted
kernel on that card's queue, with its activation and result crossing by host bounce (there is no peer-to-peer
path). Not written out: it depends on Task 8c's per-occurrence split and on what Stage 2 says a second card is
worth for a model the B70 holds whole.
**Done when:** written to the Task Detail Standard after Task 8c merges, or dropped by the profile with the
reason recorded.

---

### The CPU splits of an all-on-card decode (census, 2026-11-22)

With every weight on the B70, one decode token's graph is 282 scheduler splits, 141 of them on the CPU; each
CPU split forces a re-entry split on the card. An explorer parsed all 282 splits of the scheduler print
(`GGML_SCHED_DEBUG=2 -v`, Task 8b's tree) and read the declining clause for each class. The table is in
`docs/backend/data/inkling2/t8-census-b70.txt`. Four causes, one task each:

| CPU splits | Nodes | Cause | Task |
|---|---|---|---|
| 88 | 88 SCALE | `SCALE` declines a strided source | 8f |
| 24 + 24 | 48 SET_ROWS, 24 FLASH_ATTN_EXT | KV of cache slots 24..47 is planned on the host | 8e |
| 4 | 8 MUL_MAT_ID, 16 SCALE, 8 TANH, 8 MUL, 4 SIGMOID | BF16 experts have no device kernel | 8g |
| 1 | 1 GET_ROWS | BF16 is missing from the GET_ROWS type list | 8h |

The first decode figure (B70, one sample, 4 threads, `docs/backend/data/inkling2/t8b-bench-inkling-b70-6ee2a4058.jsonl`)
is pp512 39.5 t/s and tg128 4.36 t/s, below the CPU reference's decode. Tasks 8e, 8f and 8h leave 4 CPU splits.

---

### Task 8e: A KV cache slot lives where the layer that executes it lives (found 2026-11-22)

**Track:** K (planner). **Depends on:** none; branch from `feat/inkling2`.
**Found by:** the scheduler print. `cache_k_l0..23` are on SYCL0, `cache_k_l24..47` in `SYCL_KV_Host`, and the 24
FLASH_ATTN_EXT and 48 SET_ROWS nodes that touch slots 24..47 run on the CPU (48 CPU splits per token).

**Description (read by the lead and an explorer in Task 8b's tree; line numbers move, find each site by name):**
- `inkling2_loop` has 24 physical layers and 48 KV slots: layers 6..17 run three passes, and
  `layer_phys(il)` maps a slot to the layer that executes it (`src/models/inkling2-loop.cpp`).
- `src/llama-kv-cache.cpp` asks `hooks.kv_layer_on_device(dev, il)` with the slot index.
  `ggml_backend_sycl_kv_layer_on_device_from_dev` returns `plan->get_kv_device(il) >= 0`.
- `plan.kv_device` is filled per layer id that has weights, and ids come from tensor names (`blk.N`), so 0..23.
  The fallback loop in `compute_multi_device_plan` sets every missing id below `n_layers` to -1: slots 24..47
  are host by default, on a card with room.
- The planner is told the slot count and nothing else: `inventory.n_layer = hparams.n_layer()` is 48, and
  `llama_model_sycl_build_kv_layer_arrays` (`src/llama-model.cpp`) builds `kind`, `k_width`, `v_width`,
  `idx_k_width` and `swa_layer_mask` for 48 slots. The slot-to-layer map is not transported.
- KV is charged per weight layer id, 24 times: the charge loop iterates `dense_layer_indices`, the KV phase
  and the `[PLACEMENT] layer N` lines stop at 23, and `kv_context_room` held "4 full-attention + 20 SWA"
  layers. The host zone is sized over all 48 slots. So making 48 slots resident without charging them would
  under-plan the device KV room by half.
- `model.dev_layer(il)` is SYCL0 for every slot (`pimpl->dev_layer` is sized to `n_layer_all`); the host
  decision comes from the plan alone.
- `supports_op` declines SET_ROWS and FLASH_ATTN_EXT whose KV tensor is in the host KV buffer type
  (`ggml_sycl_tensor_is_in_kv_host_buft`), which is the rule working as written.

**Ruling (lead, 2026-11-22):** placement decides the executor, per slot. A slot's attention runs in the layer
that executes it, so the slot's KV lives where that layer's weights live, and the layer pays for every slot it
executes.
- The model transports the map: one physical layer id per slot, beside the per-slot arrays it already builds.
  The map is the identity for every architecture whose slots are its layers; nanbeige, metis16 and hrm_text
  also loop (their maps are written from their graph builders and have not been run on a model).
- The planner keys KV by slot: `kv_device` has an entry for every slot, the charge for a layer is the sum of
  `kv_bytes_for_layer(slot)` over its slots, and the KV phase, the context room, the block KV owner and the
  log lines iterate slots. A layer whose slots do not all fit keeps the ones that do only if the existing
  per-layer rule already allows a split; otherwise the layer's slots move together. Say which the code does.
- The hook answers by slot from the plan. It does not compute the map itself and llama does not pass a
  physical id in place of a slot.
- The struct that carries the map crosses the dlopen boundary and is allocated by libllama and indexed by
  libggml-sycl. Do not change an array stride: add the map as a new pointer-plus-count pair where the per-slot
  arrays already travel, or in existing padding; print `sizeof` and `offsetof` before and after from a
  standalone compile, and say in the commit message that both libraries rebuild together.
- No behaviour change for a model whose slots are its layers: the `[LOAD-PLAN]`, `[PLACEMENT]` and
  `[SYCL-PLAN]` lines of the Mistral B70 and GPT-OSS B50 gates are byte-equal before and after (timestamps
  and the free-VRAM reading aside). The lead runs that comparison.

**Checkpoint before any GREEN code (report to the lead, then wait):**
1. Every reader of `kv_device`, `get_kv_device`, `layer_range_kv_device`, `kv_bytes_for_layer` and the per-layer
   KV charge, with what each assumes about "layer id" (a table).
2. Where the map travels (the struct, its producer, its consumers) and the measured `sizeof`/`offsetof`.
3. Which existing host-only planner test can hold a 48-slot, 24-layer inventory, or what the smallest new one
   is.
4. What `GGML_SYCL_ATTN_HOST_DISPATCH` does and whether it is on by default; it must not become the fix.

**File scope:** `ggml/src/ggml-sycl/unified-cache.cpp`, `unified-cache.hpp`, `ggml/include/ggml-sycl.h` (the
transported struct), `ggml/src/ggml-sycl/ggml-sycl.cpp` (the inventory intake, the hook),
`src/llama-model.cpp` (`llama_model_sycl_build_kv_layer_arrays` and its caller), the planner's host-only test,
one source contract.

**Acceptance criteria:**
- [ ] RED first: a host-only planner test with 24 weight layers and 48 slots (layers 6..17 three times) on a
      device with room fails because slots 24..47 are host; it also has a device too small for all 48, where
      the plan must charge 48 slots and not 24.
- [ ] An identity-map case proves the plan is unchanged for a model whose slots are its layers.
- [ ] Lead, one run each: Inkling gate on the B70 passes; the scheduler print shows `cache_k_l24..47` on
      SYCL0, no FLASH_ATTN_EXT and no SET_ROWS on the CPU; Mistral B70 and GPT-OSS B50 gates pass with
      byte-equal plan lines; one `llama-bench -p 512 -n 128` on the B70 for the before/after figure.
- [ ] Both sweeps: the failed set is the known-red eight, none skipped.

**Not in this task:** the speed of attention on the card, a card too small for the model (the B50's hybrid
layers), the BF16 experts.

**DONE 2026-11-22, merged as `70292d66e`.** Task commits: `b4c687446`..`d6822101d` (first round), `131f17266`,
`10a0db1ee` (RED), `8050f81b3`, `60adba46f`, `b04a25680`, `ada7ce225` (RED), `4ddfb9137` (hrm_text),
`6b73fda3c` (docs), `d96e480cb` (the unowned-alias mutant, a docstring, the scan's limits). Review PASS WITH
FINDINGS, one fix round, re-review PASS WITH FINDINGS with all nine items fixed.

*What was built:* `ggml_sycl_tensor_inventory` carries `kv_layer_phys` and its count; `llama_model` has
`virtual int layer_phys(int il) const` with overrides in inkling2_loop, nanbeige, metis16 and hrm_text (the
last three written from their graph builders, not run on a model). The intake copies the map (empty means
identity; a null map with a count, a count mismatch or an out-of-range entry gives one WARN and identity).
The planner places KV per cache slot on the device of the layer that executes it. The contract is
`tests/test-sycl-kv-slot-layer-source.py` (37 tests).

*Device results on the merged tree (`baf7cf05a`, the docs commit on `70292d66e`), each run once, zero kernel
fault lines* (`docs/backend/data/inkling2/t8e-merged-chain-baf7cf05a.txt`):
- `sycl-q1-nvfp4-admitted-device` on the B70 and on the B50: pass, 56 PASS lines each, 0 context-bind lines.
  *Corrected 2026-11-22:* the run recorded here as the B50 was a second run on the B70. The lead's runner
  passed the selector to `ctest`, and the registration's `ENVIRONMENT` property sets
  `ONEAPI_DEVICE_SELECTOR=level_zero:0` over it. The first real B50 run is on the merged tree at `85d0720ed`:
  rc 0, 56 `PASS:` lines (`docs/backend/data/inkling2/t8e-admitted-b50-85d0720ed.txt`).
  `sycl-q1-nvfp4-adapter-device` on the B70: pass.
- Inkling gate, B70: `1, 2, ... 10`, 0 refusals. Inkling gate, both cards: the same.
- Mistral B70 and GPT-OSS B50 gates pass; their plan lines differ from `integ-plan-d2ac34ce1` only in
  measured milliseconds and one RSS figure.
- The Inkling plan prints `kv_layers device=48 host=0`.
- Split census, B70: 9 splits per token, 4 on the CPU, and the 4 are the BF16 expert nodes (Task 8g). The
  tree before this task had 105 and 52.
- Both sweeps: sweep 1 fails the known-red eight of 209, sweep 2 passes 22 of 22, none skipped.
- Not run: `test-llama-archs`; Inkling on the B50 alone (Task 8c); nanbeige, metis16 and hrm_text on a model.

*Speed: no change.* Interleaved ABBA on the B70, one load per arm, previous tree (`0f4060d0f`) against the
merged tree (`docs/backend/data/inkling2/t8e-ab-b70-baf7cf05a.txt`): merged pp512 43.17 and 42.98, tg128 4.33
and 4.27 t/s; previous pp512 41.12, tg128 4.54 t/s in its clean arm (its other arm, 34.18 and 4.27, overlapped
the lead's contract sweep and is not used). The differences are inside the B70's run-to-run noise. A first
single sample of the merged tree, 38.15 and 3.91, was taken beside the same sweep and is not a result.

*Why decode did not move (profile and trace, one run each, B70):*
- The run is 163802 SYCL dispatches over 24 graph passes (the prompt and 23 decoded tokens), about 6800 per
  pass, and their host time is 5929 ms of about 6940 ms of prompt and decode wall time
  (`docs/backend/data/inkling2/t8-profile-stage-totals-2026-11-22.txt`). Decode is host dispatch.
- The "replay futility" refusal is gone: segmented recording now runs. 88 segments then fail at a
  `REPEAT` node with `bin-broadcast raw host staging is not graph-recordable` (no other failure is
  printed), each split's key is marked failed, and no segment replays for the rest of the context.
- The `REPEAT` sources that stage are the per-expert `.scale` tensors of the NVFP4 layers
  (`blk.N.ffn_gate_up_exps.scale`, `blk.N.ffn_down_exps.scale`, 512 bytes): 88 per decoded token. Each one
  is a plain host pointer, the cache's direct stage declines it (`ok=0`, `model=0`), and the op then makes a
  blocking host-to-device copy and waits on the whole queue
  (`docs/backend/data/inkling2/t8i-binbcast-stage-census-baf7cf05a.txt`). This is Task 8i.
- The outputs of the 4 BF16 CPU splits (`ffn_moe_weighted-2X`, `ffn_moe_down-2X`) stage the same way; they
  go away with Task 8g.

---

### Task 8f: `SCALE` reads a strided source (found 2026-11-22)

**Track:** M (kernels). **Depends on:** none; branch from `feat/inkling2`.
**Found by:** the scheduler print: 88 CPU splits per token hold one SCALE each (and 16 more SCALE nodes sit in
the BF16 layers' splits). Each costs a 67K copy to the CPU and a 36K copy back.

**Description (read by an explorer in Task 8b's tree):**
- `build_moe_ffn` (`src/llama-graph.cpp`) splits the fused `ffn_moe_gate_up` output into two `ggml_view_3d`
  halves, `ffn_moe_gate-N` and `ffn_moe_up-N`, with `nb1 = 2 * n_ff * 4`: each half is not contiguous. The
  SiTU activation starts with `ggml_scale(cur, 1 / beta)` and `ggml_scale(up, 1 / lb)` on those views.
- The `GGML_OP_SCALE` case of the SYCL `supports_op` admits `type F32 && src0 F32 && ggml_is_contiguous(src0)`;
  its comment says `scale_f32` (called from `ggml_sycl_op_scale`) reads src0 flat over `ggml_nelements`.
- In the same graph SIGMOID and MUL read the same strided views on SYCL0, and 525 SCALE nodes with contiguous
  sources run on SYCL0.

**Ruling (lead, 2026-11-22):** the layout the operand is in is the answer; the kernel reads it. `scale_f32`
walks src0 with the tensor's own strides and writes dst with dst's own strides, and `supports_op` admits what
the kernel can read. No contiguous copy is made first, and the graph builder is not changed to avoid the view.
- The contiguous case keeps its flat loop (same kernel image or a second arm; say which, and why, from what
  the other strided element-wise kernels in this backend do).
- The in-place case (`ggml_scale_inplace` on a view: dst is a view of src with the same strides) must be
  right or be declined by name in `supports_op`; it must not be admitted untested.
- F16 and BF16 SCALE keep whatever they do today.
- The view's storage is read through its root with its offset, as the other device kernels here read a view;
  a raw pointer is a transient view of the operand and is not stored.

**File scope:** `ggml/src/ggml-sycl/ggml-sycl.cpp` (`scale_f32`, `ggml_sycl_op_scale`, the `GGML_OP_SCALE` case
of `supports_op`), `tests/test-backend-ops.cpp` (`test_scale`), one source contract if a pin of the SCALE case
exists.

**Acceptance criteria:**
- [ ] RED first: `test_scale` gains strided-source cases (a `ggml_view_3d` half of a wider tensor with
      `nb1` twice the row size, the upper half so the offset is not zero; one with a bias; one in place).
      Before the fix the SYCL backend reports them not supported.
- [ ] Lead, by hand, one run per card: `ONEAPI_DEVICE_SELECTOR=level_zero:N ./build/bin/test-backend-ops -o SCALE`
      prints every F32 SCALE case OK; the seven F16 and BF16 cases stay "not supported", as today.
- [ ] Lead, one run each: Inkling gate on the B70 passes and the scheduler print has no SCALE-only CPU split;
      Mistral B70 and GPT-OSS B50 gates pass.
- [ ] Both sweeps: the failed set is the known-red eight, none skipped.

**Not in this task:** fusing the SiTU chain into one kernel (a Stage 3 candidate), other ops that decline a
strided source.


**DONE 2026-11-22, merged as `d5c82cdff`.** Task commits: `83f72932b` (RED), `32f64c9e6` (the strided arm),
`e07b5338d` (merge of Task 8h), `0398aaa18` (lower-half and permuted-source cases), `7b67fb60a` (comment). Spec
review PASS WITH FINDINGS, quality review PASS WITH FINDINGS, re-review PASS.

*What was built:* `ggml_sycl_op_scale` has two arms. A contiguous source and destination keep the flat
`scale_f32`. Any other layout takes `scale_f32_strided`, which decomposes the element index into `i0..i3` and
reads and writes each tensor with its own byte strides. `supports_op` admits F32 `SCALE` in any layout. F16 and
BF16 `SCALE` stay declined, as the ruling says.

*Device results, one run per card, zero kernel fault lines:*
- `test-backend-ops -o SCALE` at `7b67fb60a`: 15 of 15 F32 cases OK on the B70 and on the B50 (upper half x4,
  lower half x3, permuted source x1, the contiguous cases). The 7 F16 and BF16 cases print "not supported"
  (`docs/backend/data/inkling2/t8f-tbo-7b67fb60a-b70.txt`, `-b50.txt`).
- Scheduler print, B70, at `32f64c9e6`: no CPU split holds one `SCALE`; 16 `SCALE` nodes remain in the four
  BF16 expert splits (Task 8g). 106 splits per token where the base has 282.
- The Inkling token gate cannot run on this task's tree (it has no Task 8b); it passes on the merged tree, see
  Task 8b's block. Mistral B70 and GPT-OSS B50 pass there too.

*Recorded as owed (older than this task, found by the spec review):* `cpu_scale` in `cpu-dispatch.cpp` drops
the `SCALE` bias (`op_params[1]`), reachable for a contiguous `SCALE` with `GGML_SYCL_HYBRID_DISPATCH=0`; the
flat `scale_f32` counts elements in an `int`.

---

### Task 8g: BF16 experts have a device kernel (written 2026-11-22)

**Track:** M (kernels). **Depends on:** Tasks 8b and 8e (merged); branch from `feat/inkling2` at `70292d66e`.
Runs beside Task 8c, which edits the same direct block: see Gotchas.

**Found by:** the scheduler print. The 8 `MUL_MAT_ID` nodes of `blk.20..23` (`ffn_gate_up_exps` 1296 MB,
`ffn_down_exps` 648 MB, BF16, AOS, on the card) run on the CPU, and their SiTU chain (16 SCALE, 8 TANH, 8 MUL,
4 SIGMOID) is dragged there with them: 4 CPU splits per token. With Task 8e merged they are expected to be the
only CPU splits left.

**Why now, and not after the profile as first recorded.** The first profile (one run, B70, 24 tokens,
`GGML_SYCL_E2E_TG_PROFILE=1`, tree `0f4060d0f`) says one decoded token is 8076 graph nodes and about 5424 SYCL
dispatches at about 25 us of host time each, 172 ms of a 245 ms token. The log says
`replay futility: fragmented-split detected on device 0 ... disabling command-graph record/replay for this
context`. So the cost is the per-op dispatch, and what removes it is replay, which a fragmented token graph
turns off. Hypothesis, read and not measured: the decode gain is a step at zero CPU splits. Task 8e removes 48
of the 52 and this task removes the last 4. Caveat already read: every decode `MUL_MAT_ID` throws under graph
recording ("MoE host routing incompatible with graph recording"), so the MoE ops stay direct boundaries and
only the segments between them replay.

**Description (read by an explorer in the integ tree; names, not line numbers, because Task 8e moved them):**
- The MoE block of `supports_op` for `GGML_OP_MUL_MAT_ID` declines unless
  `moe_mmvq_admission_supports_type(type)` or `ggml_sycl_moe_pp_batched_admits_op(op, device)`.
  `moe_mmvq_admission_supports_type` (`moe-mmvq-tables.hpp`) admits 20 quantized types; F32, F16 and BF16 are
  not in it, and MMVQ cannot take them because it quantizes the activation to Q8_1. Residency plays no part in
  that gate.
- No expert-selected float kernel exists on the device. A dense BF16 `MUL_MAT` weight does run on the card:
  `ggml_sycl_mul_mat_bf16_weight` -> `ggml_sycl_bf16::mul_mat_bf16_f32` (`mul-mat-bf16.hpp`), with
  `launch_skinny<N>` for up to 8 columns and `launch_tiled` otherwise, converting with
  `ggml_sycl_bf16::bf16_to_f32(uint16_t bits)` (`sycl::bit_cast<float>(uint32_t(bits) << 16)`). BF16 to F16 is
  not exact.
- Route order inside `ggml_sycl_mul_mat_id`: scheduler stub; the decode direct MMVQ dispatch; prompt paths; the
  graph-recording throw; MXFP4 pair-GLU; the retained decode admission (`ggml_sycl_build_moe_resolved_batch`,
  which throws "MUL_MAT_ID retained decode admission failed" when `ggml_sycl_moe_query_route_capability`
  answers `local-layout-unsupported`, which is what BF16 gets); the Q1_0/NVFP4 direct route
  (`mmvq_submit_q1_nvfp4_aos_id_admitted`); hybrid GPU+CPU; the standard route.
- The direct route's machinery is mostly type-agnostic: the pointer table is one `void *` per expert, and an
  AOS expert's address is `tensor_offset + expert * tensor->nb[2]`
  (`ggml_sycl_publish_backend_aos_expert_handles`, gated by `moe_aos_expert_publication_wanted`). What names
  the two types: `moe_type_needs_direct_kernel` (`moe-resolved-batch.hpp`), `plan_moe_q1_nvfp4_device_workspace`,
  the planner's pool scoping in `plan_moe_mmid_workspaces`, and `moe_mmid_plan_workspace`, which is shape-only
  but demands `ne10 % 32 == 0 && ne01 % 32 == 0`.
- The graph: the gate_up `MUL_MAT_ID` reads `src1 = [n_embd, 1, n_tokens]`; two strided views of its output go
  through SiTU; the down `MUL_MAT_ID` reads `src1 = [n_ff, n_expert_used, n_tokens]`. With both `MUL_MAT_ID`
  nodes on the card, the SCALE, TANH, SIGMOID and MUL nodes between them return to the card by themselves.
- `tests/test-backend-ops.cpp` already has BF16 `MUL_MAT_ID` cases, some with a dimension that is not a
  multiple of 32.
- Contracts that pin the admitted type set or the direct route's two types and so move with this task:
  `tests/test-sycl-moe-mmvq-tables.cpp` (the 20-type list, BF16 pinned out),
  `tests/test-sycl-mmid-admission-source.py`, `tests/test-sycl-supports-op-indexed-moe-source.py` (the exact
  gate line), `tests/test-sycl-moe-pp-batched-types-source.py`, `tests/test-sycl-moe-stream-enqueue-source.py`
  and `tests/test-sycl-staged-ring-route-source.py` (`moe_type_needs_direct_kernel`),
  `tests/test-sycl-canonical-aos-expert-handles-source.py`, `tests/test-sycl-moe-resolved-batch-source.py`,
  `ggml/src/ggml-sycl/tests/test-q1-nvfp4-direct-mmvq.cpp`.

**Ruling (lead, 2026-11-22, amended the same day after the checkpoint): a BF16 route of its own, ahead of the
admission.** The weight is loaded BF16, AOS, on the card; the kernel reads it there.
- *What changed and why.* The first ruling put the BF16 arm inside the admitted direct block. The checkpoint
  showed that block cannot meet the ruling's own constraints: it runs only after an admission that copies the
  ids to the host and waits for them (`ggml_sycl_copy_ids_to_host` under `MOE_WAIT_B1` for decode,
  `ggml_sycl_refresh_moe_ids_cache` for a prompt), and its workspace admission demands the Q8_1 slices, the
  32-multiple geometry and a planner pool that a float kernel does not use. The constraints were the point;
  the location was the means. The location moves.
- A new submitter in `ggml/src/ggml-sycl/moe-bf16-direct.{hpp,cpp}` and one route block in
  `ggml_sycl_mul_mat_id`, ahead of the MMID_SCHED check and the decode direct MMVQ block. The pointer table is
  the tensor's full-coverage table (`moe_fusion_ensure_full_local_ptr_table`, AOS). The ids are read where
  they are (`ggml_sycl_moe_ids_device_resident_ptr`). `src1` is read in place with its own strides and `dst`
  is written in place. Decode (`ne12 == 1`) and a prompt batch are one kernel: one sub-group of 16 lanes per
  output row of one occurrence, F32 accumulation, `bf16_to_f32` per weight.
- No admission, no MMID workspace, no Q8_1 activation, no dequantized or F16 copy of the weights, no staging
  copy, no host read of the ids, no host wait. The kernel's event keeps the table's leases
  (`ggml_sycl_retain_moe_ptr_table_leases_until_event`).
- One predicate, `ggml_sycl_moe_bf16_direct_route_available(op, device)`, asked by `supports_op` and by the
  route, so the two cannot drift. It has no 32-multiple rule. With a placement plan known, the plan answers:
  every expert of the tensor on this device, AOS (`ggml_sycl_moe_tensor_plan_primary_layout`). With no plan
  known (test-backend-ops), a weight in this device's SYCL device buffer counts, on the condition that the
  lead's `test-backend-ops -o MUL_MAT_ID` run shows no FAIL and no abort for BF16; otherwise it is plan-only.
- The MMVQ tables do not change: a float type is not an MMVQ type. The direct block, `moe-resolved-batch.hpp`,
  `unified-cache.cpp`, `mmvq.cpp` and `moe-mmid-workspace.*` do not change, so there is no overlap with
  Task 8c.
- A BF16 expert tensor with any expert on the host or on the other card stays where it runs today (the CPU).
  That mix is owed after Task 8c; it is recorded, not done here.
- An id of -1 gives a zero row (ggml's skip contract, which the CPU follows). Any other out-of-range id and a
  null slot give a quiet NaN row. Nothing reads through a slot it has not checked.
- If the plan says the experts are on this device and the table cannot be built at run time, the route uses
  the cache's existing materialization call if there is one, and otherwise prints one named WARN line and
  throws `ggml_sycl_fallback_error` so the graph fails at its boundary. No abort, no re-route inside the op.
- Under command-graph recording a BF16 node does what the NVFP4 nodes of the same model do and disables
  nothing more than they do.
- Read before GREEN, not inferred: the preload materializes the BF16 experts at AOS on the card; the AOS
  expert address rule holds for BF16; nothing at graph level claims the node first; the reason for the decode
  direct block's single-device restriction; the route sits after the op-entry flush of a pending host scatter.
- Rejected: the admitted direct block (above); an arm in `mmvq_moe_batched_dispatch` (it contradicts the
  tables' invariant); one dense BF16 launch per (token, slot) through `src0_row` (host ids, a wait, one launch
  per occurrence).

**After the reviews (lead, 2026-11-23, on `8fe336e2b`; evidence
`docs/backend/data/inkling2/t8g-lead-runs-8fe336e2b.txt`):**
- *Accepted deviations from the ruling.* The leases are kept by a snapshot of the table's dispatch bundle
  (`ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle`) retained until the kernel's event, the form every
  pointer-table dispatcher uses, and not by `ggml_sycl_retain_moe_ptr_table_leases_until_event`. The no-plan arm
  of the predicate admits a weight in this device's own SYCL buffer; its condition is met: on each card
  `test-backend-ops -o MUL_MAT_ID` moved 31 BF16 cases from "not supported" to OK and changed no other case.
- *Measured.* Kernel test and device test pass (B70 and B50, each log names its card). The Inkling gate passes
  on the B70 and on both cards. The split census is 1 split, 0 on the CPU (it was 9 and 4). Mistral and GPT-OSS
  plan lines are unchanged.
- *The hypothesis this task was moved forward for.* With no CPU split the decoded token is one stable graph of
  12226 nodes and segmented replay records it: 57 segment graphs, 148 direct boundaries, 88 direct segments,
  3273 nodes in graphs. One bench pair from the same binary reads tg128 4.66 t/s with replay and 3.86 with
  `GGML_SYCL_DISABLE_GRAPH=1`; the integration tree read 4.04 and 3.82 earlier the same night. Direction only:
  one pair, a foreign build alive. The clean ABBA is owed on the fix commit.
- *A false alarm, kept as a record.* The first ABBA read tg128 2.00 and 2.73 t/s for this tree. Four later
  loads of the same binary did not reproduce it (text 4.30, generation-only bench 3.87, a 691-token prompt
  then decode 4.46, the same bench command 4.66). Implementer builds had started inside the pair, and the
  runner sampled builders only at the start of an arm. It now samples both ends.
- *Quality review, first round: FAIL, seven findings, all sent back with rulings.* The route block is keyed on
  the type and refuses by name when the predicate says no at run time. The launch is cut into token chunks
  whose range fits an int, with a limit a test can lower (above about 7281 tokens at Inkling's shapes the
  single launch throws and the op's catch exits the process). The kernel test skips with 77 when no CPU
  device exists. The device test sends an id of -1 through the production route and skips only at the device
  probe. A table miss publishes only for a weight in this device's own buffer. Added by the lead: a profiler
  label for the kernel (`mulmat.moe.bf16_direct`), because the device-time profile has no row for it.

**DONE 2026-11-23, merged as `f298d2190`.** Task commits after the first reviews: `beb6867ab` and `0c24f4780`
(RED), `2b6253cb9` (token chunks, the kernel test's skip), `31d06fabd` (the route keyed on the type, refusal by
name), `54e6dc1d2` (inventory), `cc2e1cbbb` (the watchdog contract), then the second quality round's four minor
findings: `10643997b` (RED), `41f9e93eb`, `acdfc762c`. Spec review PASS; quality review FAIL, then PASS with four
minor findings, then PASS on their fixes. Evidence: `docs/backend/data/inkling2/t8g-lead-runs-acdfc762c.txt`.

*Rulings made in the last rounds.*
- The private-route watchdog contract lists its production-route device tests by name
  (`sycl-q1-nvfp4-admitted-device`, `sycl-moe-bf16-direct-device`), checks each registration, wants exactly one
  property-setting call per name, and counts the variable against the list. A third user is added on purpose.
- A table miss publishes only from this device's own VRAM buffer: one helper holds the test for the predicate's
  no-plan arm and for the publish guard.
- The profiler row carries `launches=`: in a dispatch cut into several launches it times the last one only.
- Accepted deviation: the device test also exits 77 when `GGML_SYCL_WEIGHTS_EVICTABLE` is explicitly 0.

*Device results, one run each, zero kernel fault lines (task tree's build; the merge has the tree of
`acdfc762c`).*
- Kernel test: passes on `opencl:cpu` and on the B70, `per_launch=3` in every case.
- Route test: 8 cases and 2 controls pass on the B70 and on the B50 (each log names its card), `unused_nonzero=0`
  in every case, on `cc2e1cbbb` and again on `acdfc762c`.
- `test-backend-ops -o MUL_MAT_ID`: the same 31 BF16 cases OK on each card, every other count as on `8fe336e2b`.
- Inkling gate: passes on the B70 and on both cards. Mistral (B70) and GPT-OSS (B50) gates pass.
- Split census: 1 split, 0 on the CPU (9 and 4 before). Trace: no `[BINBCAST] stage` line (288 before).

*Throughput, B70, interleaved ABBA against the Task 8i tree, no builder alive at either end of any arm:* tg128
15.28 and 15.28 t/s against 11.01 and 10.72; pp512 47.42 and 47.58 against 42.98 and 41.40. Orientation figures
under the permanent host load, not a baseline.

*Owed after this task:* both contract sweeps on a full build of the merged tree (Task 8c's tree runs them after
it merges this head); a device case for an activation view at a 4-byte offset (it needs an `xvec=` field on the
route's log line, or it can only show "numbers right").

**Checkpoint before any code (report to the lead, then wait):**
1. How the CPU backend reads these experts today, given that the scheduler print shows them as `[SYCL0]` with
   no copy in the split's inputs: is there a host mirror, and does it stay allocated once the node runs on the
   card?
2. Whether `supports_op` can read the placement of a tensor's experts (the plan exists by the time the
   scheduler splits the graph), and which existing query it should use.
3. What the BF16 `MUL_MAT_ID` cases of `test-backend-ops` do with no placement plan: can the route run them,
   and if not, what they print.
4. Which parts of the direct block the BF16 arm shares with the Q1_0/NVFP4 arm as they are, which need a type
   parameter, and whether any MMID workspace is needed at all.
5. The kernel shape you propose (work-group per output row or per tile, the reduce, the range), from what
   `mul_mat_bf16_f32` and `mul_mat_vec_q_id` do, and its cost for the two Inkling shapes.
6. Every contract that must change, with the claim each one keeps.

**File scope:** `ggml/src/ggml-sycl/ggml-sycl.cpp` (`supports_op` MoE block, the predicate, the one route
block), a new `ggml/src/ggml-sycl/moe-bf16-direct.{hpp,cpp}`, a new device test
`ggml/src/ggml-sycl/tests/test-moe-bf16-direct-device.cpp` with its CMake registration and `device` label,
a new contract `tests/test-sycl-moe-bf16-direct-source.py`, and the two contracts that pin the gate line
(`tests/test-sycl-supports-op-indexed-moe-source.py`, `tests/test-sycl-moe-pp-batched-types-source.py`).
The other contracts in the list above do not move under the amended ruling, and
`tests/test-sycl-moe-mmvq-tables.cpp` never did.

**Acceptance criteria:**
- [ ] RED commit first: the contracts fail on the admitted set, and the device test has BF16 cases the lead
      sees fail before the fix.
- [ ] Device test through the production fixture, both Inkling shapes (one input row, and one input row per
      selected expert) with 8 experts, and one shape whose dimensions are not multiples of 32, each for
      decode and a prompt batch. The oracle is the CPU result for every row. A tensor the plan does not
      contain and a strided expert view are declined by `supports_op`. At the submitter level: a null
      slot's row and an out-of-range id's row are NaN, and an id of -1 gives a zero row.
- [ ] Lead, by hand, one run per card: in `test-backend-ops -o MUL_MAT_ID` every BF16 case is OK or
      "not supported", and no other case changes against the integ tree's run of the same command
      (`integ-tbo-mmid-baf7cf05a`).
- [ ] Lead, one run each: the Inkling gate on the B70 passes; the scheduler print has no CPU split that holds
      a `MUL_MAT_ID`, and the split census is recorded; the Inkling gate on both cards passes; the Mistral
      gate on the B70 and the GPT-OSS gate on the B50 pass with unchanged plan lines.
- [ ] One Inkling bench load on the B70 is recorded beside the merged-tree figure. It is a record, not a
      criterion.
- [ ] Both sweeps: the failed set is the known-red eight, none skipped.

**Not in this task:** a BF16 expert tensor with experts on the host or on the second card (after Task 8c and
Task 8d), F16 and F32 experts, a rate-table row for BF16 CPU experts, recording `MUL_MAT_ID` in the command
graph, fusing the SiTU chain, the speed of the prompt batch beyond being correct.

**Gotchas:**
- Task 8c is editing the direct block, `mmvq.cpp`, `moe-resolved-batch.hpp` and `moe-mmid-workspace.*` at the
  same time. Under the amended ruling this task edits none of them. Whichever task merges second merges
  `feat/inkling2` first.
- The baseline `test-backend-ops -o MUL_MAT_ID` run on the merged tree is not clean: 150 FAIL on the B70 and
  151 on the B50 before this task (111 are the `skip=1` cases of every admitted type, 37 are the MXFP4,
  NVFP4 and Q1_0 cases whose routes need a placement plan). The criterion is "no BF16 FAIL and no other
  case changes", not a clean run. The baseline failures are recorded as owed.
- `GGML_ABORT` is not an error path. A refusal is a named decline or a thrown error that fails the graph.
- A raw expert pointer is a transient view. The table owner's lease is what keeps the weight alive until the
  kernel's event is done.
- The split census is read from `GGML_SCHED_DEBUG=2`, not from the gate passing: the gate passes with the
  node on the CPU too.

---

### Task 8h: `GET_ROWS` admits the BF16 arm its kernel has (found 2026-11-22)

**Track:** M (kernels), after Task 8f on the same branch line or in its own worktree (the two edits are in
different cases of `supports_op`). **Depends on:** none.
**Found by:** the scheduler print: split #0 of every token is a CPU `GET_ROWS` of `token_embd.weight` (BF16,
2304 x 201024, 883 MB, resident on SYCL0), so the first thing every token does is leave the card.
**Read (explorer):** `ggml_sycl_get_rows_type_supported` (`ggml/src/ggml-sycl/get-rows-support.hpp`) admits F16,
F32, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K and Q6_K. The kernel has a BF16 arm (`getrows.cpp`,
`get_rows_sycl_float` with `bfloat16`). `tests/test-sycl-get-rows-q4-k-source.py` checks that every admitted type
has an arm. The ids being a CPU tensor is not the cause: 233 other GET_ROWS nodes run on SYCL0 from copied ids.
Whether the BF16 arm has ever run is not known.

**Ruling (lead, 2026-11-22):** the predicate says what the kernel can do. BF16 joins the list if and only if
the arm is right, and the device test decides that.

**File scope:** `ggml/src/ggml-sycl/get-rows-support.hpp`, `ggml/src/ggml-sycl/getrows.cpp` only if the arm is
wrong, `tests/test-backend-ops.cpp` (`test_get_rows` cases), `tests/test-sycl-get-rows-q4-k-source.py`.

**Acceptance criteria:**
- [ ] RED first: `test_get_rows` BF16 cases (the small shape, a view case, and one with more rows than a
      16-bit index holds, as the existing wide cases do for other types). Before the fix the SYCL backend
      reports them not supported. The source contract lists BF16.
- [ ] Lead, by hand, one run per card: `./build/bin/test-backend-ops -o GET_ROWS` prints every case OK.
- [ ] Lead: the Inkling scheduler print has no CPU GET_ROWS; the Inkling B70, Mistral B70 and GPT-OSS B50 gates
      pass.
- [ ] Both sweeps: the failed set is the known-red eight, none skipped.


**DONE 2026-11-22, merged as `0cc41d758`.** Task commits: `c1509154e` (RED), `009bd79d1` (the predicate),
`f949d54c1` (RED for the review finding), `b53147184` (the streamed-slice arm). First review PASS WITH FINDINGS,
re-review PASS.

*The review finding, fixed:* admitting BF16 in the predicate also admitted it to the streamed-slice dispatcher
(`ggml_sycl_get_rows_dispatch_slice`), which had no BF16 arm and aborts in its default. The arm was added and
the source contract now requires, for every admitted type, a slice arm or an early refusal before the stream
path. The slice arm ships read, not run: no fixture drives `get_rows_stream_slice` for any type.

*Device results, one run per card, zero kernel fault lines:*
- `test-backend-ops -o GET_ROWS` at `b53147184`: 93 of 93 supported cases OK on the B70 and on the B50, all 13
  BF16 cases among them (`n = 1`, a view, a column offset, the wide table)
  (`docs/backend/data/inkling2/t8h-tbo-b53147184-b70.txt`, `-b50.txt`).
- Scheduler print, B70, at `009bd79d1`: no `GET_ROWS` on the CPU; split #0 of a token is a SYCL0 split.
- Token gates: on the merged tree, see Task 8b's block.

*Recorded as owed:* `supports_op`'s `GET_ROWS` arm checks type and planned layout, not placement. A table the
plan tiered to the host reaches the stream slice, which copies a host weight to the card per call. That is
weight streaming, which the placement ruling of 2026-08-16 forbids outside the prompt staging exception.

---

### Task 8i: A device layer's per-expert `.scale` tensors are on the card (found 2026-11-22)

**Track:** P (placement). **Depends on:** none; branch from `feat/inkling2`. Runs beside Tasks 8c and 8g.

**Found by:** the merged-tree profile and one `GGML_SYCL_BINBCAST_TRACE=1` run (B70, 4 tokens, `baf7cf05a`).

**Description (trace and an explorer's read; the cause is not read yet, see the checkpoint):**
- The model loads optional per-expert scale tensors beside the expert weights (`src/llama-model.cpp`, the
  "generic pass" that creates `tn(LLM_TENSOR_FFN_*_EXPS, "scale", i)` with `{n_expert}` elements). Inkling's
  NVFP4 layers have two each: `blk.N.ffn_gate_up_exps.scale` and `blk.N.ffn_down_exps.scale`, 512 bytes.
- Each `MUL_MAT_ID` of those layers is followed by a `REPEAT` whose source is that tensor. In the trace the
  source pointer is a plain host address while every other operand is a device address:
  `cache-stage-try ... key_valid=1 model=0`, then `cache-stage-result ... ok=0 ptr=(nil)`, then `stage` and
  `stage-copied` to one STAGING address. 88 times per decoded token (16 from the layers that run once, 72
  from `blk.6..17`, which run three times).
- That path is `stage_raw_host_source` in `ggml_sycl_op_bin_bcast` (`binbcast.cpp`): the predicate is
  `ggml_sycl_binbcast_needs_raw_host_staging`; the copy is a synchronous
  `ggml_sycl_graph_safe_memcpy(...).wait()`; after the kernel the op calls `main_stream->wait_and_throw()`
  because `staged_raw_host` is set. Under graph recording it throws
  "bin-broadcast raw host staging is not graph-recordable", which is the first failure of every decode
  segment.
- `moe-control-plan.cpp` lists the `.scale` names of expert tensors as `moe_expert_candidate::IGNORED`.
- A comparable small weight, `blk.N.attn_q_clip.weight`, resolves to a device pointer with no staging.

**Ruling (lead, 2026-11-22):** the tensor lives where its consumer runs. A `.scale` tensor of a layer that
executes on a card is device-resident on that card through the unified cache, as the layer's other small
weights are, and the op reads it there.
- Not by teaching `REPEAT` to record a host staging, not by a per-token copy that is merely cheaper, and not
  by changing the model's graph builder.
- A layer that executes on the host keeps its `.scale` on the host.
- The raw-host staging path of the bin-broadcast op is not removed in this task. Its blocking copy and its
  queue-wide wait are a host wait on a hot path and are recorded as owed, with the census of who still
  reaches it after this task and Task 8g.

**Checkpoint before any code (report to the lead, then wait):**
1. Where a `.scale` tensor's storage lives today (which buffer type, who allocates it) and why the cache
   does not materialize it on the card: the intake's classification, `ggml_sycl_tensor_is_weight`, the
   weight plan, the `IGNORED` candidate class.
2. Why `unified_cache_direct_stage_weight` declines it (`ok=0`, `model=0`).
3. How `blk.N.attn_q_clip.weight` becomes device-resident: the path a `.scale` tensor should take.
4. Every tensor of this model in the same class (loaded, consumed by a device op, not planned on the card):
   read the loader and the plan, do not load the model. Say whether GPT-OSS or Mistral has any.
5. The consumers of `.scale` in the graph (`build_moe_ffn`), for decode and for a prompt batch.
6. The change you propose, its RED test, and what the lead's trace run will print after it.

**Checkpoint result (implementer, read-only, 2026-11-22):**
- The cause is a classification by name. `infer_tensor_usage` (`ggml/src/ggml-sycl/common.hpp`) returns
  `MOE_EXPERT_WEIGHT` for every `ffn_*_exps` name that is not a `.bias`, so a 1-D `.scale` is planned as
  one expert entry (`e0`) of its family. The loader registers the same usage by tensor family
  (`ggml_backend_sycl_try_register_weight_usage`).
- The dense preload skips an expert-usage tensor with `ne[2] <= 1` (it belongs to the expert preload), and
  the expert preload has nothing to do for a 512-byte vector. The tensor gets no device handle, the op's
  resolve returns the host pointer, and the planned-mode cache refuses a runtime materialization for it.
- Confirmed by the lead from logs of `baf7cf05a` (B70): 64 lines (the cap) of `[UNIFIED-CACHE] planned-mode
  runtime materialization rejected op=direct_stage_weight ... model=0 ... ne=[1,128,1,1]`; and the plan
  lines `[PLACEMENT-MOE] expected=6144 planned=6144 unclassified=0 duplicates=40 missing=0`,
  `roles: gate=0 up=0 down=3092 gate_up=3092 unknown=0`, `target device0: 6184 expert tensors`,
  `[PLACEMENT] NORM/EMBED device= 47 (883.8 MB)`. The 40 duplicates are the 40 scale tensors (20 NVFP4
  layers, two each): each scale's `e0` entry has the semantic key of its family's real expert 0.
- The consumer is `build_lora_mm_id` (`src/llama-graph.cpp`): `RESHAPE`, `REPEAT` to `[1, n_expert,
  n_tokens]`, `GET_ROWS` by the ids, `MUL`. Decode and a prompt batch are the same nodes.
- Mistral has no such tensor. GPT-OSS has none with `.scale`; its 72 expert `.bias` tensors are a different
  gap of the same family (owed list).
- Open until GREEN, asked as a read and not an inference: whether a scale's `e0` entry can displace the
  real expert 0's entry in any consumer (its placement, its table slot, its storage record).

**Rulings after the checkpoint (lead, 2026-11-22):**
- One predicate in `common.hpp`, `ggml_sycl_moe_expert_scale_name(name)` (`exps.scale` or
  `exps.input_scale`), asked by `infer_tensor_usage` and by `ggml_backend_sycl_try_register_weight_usage`.
  A name it accepts is `MOE_INTERMEDIATE`, the class a `.bias` has: a dense entry placed with its layer,
  staged by the dense preload. The fix is in the backend; `src/` and the graph builder do not change.
- The `.bias` tensors are not folded into this task.
- The Python contract carries RED and must show it can fail. The C++ checks land in the RED commit as
  source and are run at GREEN; there is no separate cold build for RED.
- A regression pin on `duplicates=0` goes into a non-GPU test if one can reach the count; otherwise the
  lead reads it from the plan line.
- Read before GREEN: a `.scale` of a host-executing layer gets a host buffer and its `REPEAT` runs on the
  CPU (the B50 has host layers once Task 8c lands).
- Expected plan lines for Inkling after the fix: `duplicates=0`, roles `down=3072 gate_up=3072`,
  `target device0: 6144 expert tensors`, `NORM/EMBED device= 87`. Mistral and GPT-OSS plan lines unchanged.

**File scope:** `ggml/src/ggml-sycl/common.hpp` (the predicate, `infer_tensor_usage`),
`ggml/src/ggml-sycl/ggml-sycl.cpp` (`ggml_backend_sycl_try_register_weight_usage` and the comment at the
dense preload's skip), a new contract `tests/test-sycl-moe-expert-scale-usage-source.py` with its
registration in `tests/CMakeLists.txt`, `tests/test-sycl-tensor-usage.cpp`, and one registry check in
`ggml/src/ggml-sycl/tests/test-cross-model-weight-usage.cpp` (a device test; the lead runs it once on the
B50). `unified-cache.cpp`, `binbcast.cpp` and `moe-control-plan.cpp` do not change.

**Acceptance criteria:**
- [ ] RED commit first.
- [ ] Lead, one run on the B50: `cross-model-weight-usage` passes.
- [ ] Lead, one run, B70, `GGML_SYCL_BINBCAST_TRACE=1`, 4 tokens: no `[BINBCAST] stage` line names a `.scale`
      tensor. The `[SYCL-SEG-SLOT]` lines no longer name these `REPEAT` nodes; what they name next, or that
      they are gone, is recorded.
- [ ] Lead, one run each: the Inkling gate on the B70 and on both cards passes; the Mistral gate on the B70
      and the GPT-OSS gate on the B50 pass, and every changed plan line is explained.
- [ ] One Inkling bench load on the B70 is recorded; an interleaved A/B against the merged tree follows if
      the sample differs by more than the B70's noise.
- [ ] Both sweeps: the failed set is the known-red eight, none skipped.

**Not in this task:** removing the raw-host staging path, the bin-broadcast event mode
(`GGML_SYCL_BINBCAST_EVENT_MODE`), removing the identity `REPEAT` of the residual query weights in the graph
builder, the recording failures that appear after this one.

**DONE 2026-11-23, merged as `7c2e47857`.** Task commits: `fb60bfe75` (RED), `298daae34` (the predicate and
its two callers), `1f2dc2606` (the quality review's four findings). Spec review PASS; quality review FAIL
then PASS on the re-review. Evidence: `docs/backend/data/inkling2/t8i-lead-runs-1f2dc2606.txt`.

*Device results, one run each, zero kernel fault lines (task tree's build; the merge has the same code):*
- `cross-model-weight-usage` on the B50 (its log names the B50): 19 checks, 0 failures.
- Trace run, B70: no `[BINBCAST] stage` line names a `.scale`, no rejected runtime materialization, no
  `[SYCL-SEG-SLOT]` recording failure at a `REPEAT`. The stage lines that remain (288 in 4 tokens) are the
  outputs of the BF16 expert nodes still on the CPU, which Task 8g moves.
- Plan lines as predicted: `duplicates=0`, roles `down=3072 gate_up=3072`, `target device0: 6144 expert
  tensors`, `NORM/EMBED device= 87`. Mistral and GPT-OSS plan lines differ only in free-memory and timing
  figures.
- The Inkling gate passes on the B70 and on both cards; the Mistral gate (B70) and the GPT-OSS gate (B50)
  pass.

*What it did to decode, which nobody predicted at this size.* With the scales on the card their `REPEAT`
nodes record, and the segment graphs of the main decode split cover 11336 of its 11469 nodes (2531 before:
46 graphs and 88 direct segments became 134 graphs and no direct segment). The gate's decoded tokens read
122.7 ms each against 254.7. Bench, B70, interleaved with the integration tree: tg128 11.26 t/s in the arm
with no builder alive at either end, against 4.23 and 4.21; the second task arm read 6.99 with a foreign
build starting inside it and is a lower bound. pp512 is unchanged (43.3 against 43.2 and 43.0). Orientation
figures under the permanent host load, not a baseline; the clean ABBA is taken on the merged tree's own
build.

*The implementer's read on the open question:* a scale's `e0` entry did not displace the real expert 0 on
the old tree (sort order, first entry wins); it added 512 bytes per role to expert 0's group.

*Owed:* both sweeps on the merged tree's full build (the task tree built five targets; its sweep 1 ran
without eight tests whose binaries it did not build). The `duplicates=0` pin has no non-GPU test: no
fixture reaches the planner's count, so the lead reads it from the plan line.

---

### Task 9: Stage 1 exit gates

**Track:** L (lead; GPU)
**Depends on:** Tasks 4b, 5, 6, 6b, 7b, 7c, 8 and every gap task Task 8 wrote
**File scope:**
- Create: `docs/backend/data/inkling2/t9-gates.txt`, `docs/backend/data/inkling2/t9-bench-ab.txt`

**Description:** The Stage 1 done-condition, run once each, in this order, under `GPU.lock`.

**Acceptance Criteria (each line is one run; the output lines are appended to `t9-gates.txt`):**
- [ ] Backend check: `grep -E '^GGML_SYCL:' build/CMakeCache.txt` prints `BOOL=ON`; `ldd build/bin/llama-completion | grep -cE 'libggml-sycl|libsycl'` prints >= 2.
- [ ] `--gate inkling --selector level_zero:0` → `GATE inkling PASS`.
- [ ] `--gate inkling --selector level_zero:1` → `GATE inkling PASS`.
- [ ] `--gate inkling --selector level_zero:0,1` → `GATE inkling PASS`.
- [ ] `--gate all --selector level_zero:1` and `--gate all --selector level_zero:0` → `GATE mistral PASS`, `GATE gptoss PASS` on both.
- [ ] No-`-c` refusal, B70: `ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 300 ./build/bin/llama-completion -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -p 'x' -n 1` exits non-zero, stderr has `load refused: the compute buffer measured at n_ctx 1048576`, and has no `GGML_ABORT`, no `ggml-sycl.cpp:[0-9]+:` line and no core.
- [ ] `journalctl -k --since "2 hours ago" --no-pager | grep -ciE 'GT reset|guc_id|GPU hang|CAT error'` prints `0`.
- [ ] `grep -cE 'MOE-(DECODE|PROMPT)-REFUSAL' build/gates/inkling.err` is `0` for each Inkling run (both
      labels: a prompt batch prints the second since Task 8b).

**Added 2026-11-21 (each line is still one run; none is repeated):**
- [ ] The `--gate all` run on the B50 above runs the GPT-OSS gate without `-c` and without `-ngl` (Task 6b). It was
      first run on 2026-11-21, ahead of this task, and faulted the card (Task 6c). Task 6d fixed that and merged on
      2026-11-22. Record its `[LOAD-PLAN]` n_ctx line and its `[LOAD-PLAN] compute slot` line beside the verdict.
- [ ] Control arms, B50: the GPT-OSS gate command with `-c 4096` added, and the Mistral gate command with `-c 4096`
      added. Each must pass and print `[LOAD-PLAN]` with `n_ctx 4096` (Task 2: the measure follows the request).
- [ ] Throughput A/B for the whole stage (Task 2 changes every bench's load; Task 7a changes how the execution queue
      is built). Two builds: the commit just before Task 2 (`0118d99df`) and the stage tip, each in its own tree,
      built the same way. `llama-bench -p 512 -n 128 -v` in ABBA order, one model load per arm run, on B50 GPT-OSS
      and on B70 Mistral. Record per run the `[LOAD-PLAN]` n_ctx and probe-bound MiB and the PP/TG pair in
      `t9-bench-ab.txt`. The verdict is the paired difference; neither arm's absolute number becomes a baseline.
      A drop on the B50 of more than a few percent, or on the B70 of more than ~10%, is a regression to explain
      before Stage 2, against `docs/backend/sycl-perf-baselines.md`.
- [ ] Mixed-context bench, B50 GPT-OSS, stage tip only: `llama-bench -p 512 -n 128 -d 0,8192 -v`. Read the later
      instance's compute-buffer `zone=` line. If it is not RUNTIME, the reused model was under-reserved
      (llama.cpp-nkr8): record it and write the follow-up (the hint as the maximum over the instances that share a
      model, or `equal_mparams` comparing the hint). It does not block Stage 2.
- [ ] Inkling at `-c 131072`, B70, once: `--gate inkling` with the context overridden. Record whether it loads, what
      the `[LOAD-PLAN]` and `[PLACEMENT]` lines say, and the verdict. Task 4's corrected premise predicts a load with
      most experts tiered to the host, not an abort and not a refusal.
- [ ] Task 4b's capacity vehicle on the B50 (the command in Task 4b's section) ends in the named refusal.

**Gotchas:**
- A pass on one card covers that card's placement class only (memory: a-token-gate-covers-placement-classes-not-cards).
  The B50 run is the only one with host-resident experts; the two-card run is the only one with a scheduler split.
- Run the build that carries every Stage 1 commit. Check `git -C <wt> log --oneline -1` against the binary's build
  stamp before the first run.

---

# Stage 2 — Profile

### Task 10: A profile runner, `scripts/sycl-inkling-profile.sh`

**Track:** B
**Depends on:** None
**File scope:**
- Create: `scripts/sycl-inkling-profile.sh`
- Create: `tests/test-sycl-inkling-profile-script.sh`
- Modify: `tests/CMakeLists.txt` (register the stub test beside `sycl-canonical-gates-script`, `:1818-1835`)

**Description:** One invocation is one GPU run: it takes `GPU.lock`, waits for `Shmem < 30 GB`, sets the selector and
the instrument for the phase, runs under `timeout`, settles, and writes a `.done` line. The lead calls it once per
cell of the Task 12 matrix. `--dry-run` prints the command and environment and touches nothing, which is what the
stub test checks.

**Phases:** `bench` (unprofiled `llama-bench -p 512 -n 128 -r 3`), `kprof-prompt` and `kprof-decode`
(`GGML_SYCL_KERNEL_PROFILE=1`), `e2e-decode` (`GGML_SYCL_E2E_TG_PROFILE=1`), `census` (`GGML_SCHED_DEBUG=2`,
`GGML_SYCL_MUL_MAT_ROUTE_TRACE=1`, `-v`, 2 tokens). One instrument per run: an instrument's cost must not land in
another instrument's numbers.

**Acceptance Criteria:**
- [ ] `--dry-run` prints one `RUN` line with `tag=`, `selector=`, `timeout=`, `env=` and `cmd=` and exits 0 without
      creating `GPU.lock` or the output directory.
- [ ] Setups map to selectors `b70 → level_zero:0`, `b50 → level_zero:1`, `both → level_zero:0,1`.
- [ ] Every run's environment has `GGML_SYCL_MOE_MULTI_GPU=0` and a per-tag `GGML_SYCL_TUNING_CACHE_DIR`.
- [ ] No command contains `-ngl`. Completion phases carry `-c <ctx>`; `bench` carries none (llama-bench has no
      `--override-kv` and its own n_ctx hint is prompt + generation).
- [ ] An unknown setup or phase exits 1 with a usage message. A lock not acquired within 40 minutes exits 3 without
      running. `Shmem` not below 30 GB within 10 minutes releases the lock and exits 3.

**Implementation Guide:**

1. **Test (RED)** — `tests/test-sycl-inkling-profile-script.sh`:

```bash
#!/usr/bin/env bash
# Stub test of scripts/sycl-inkling-profile.sh: --dry-run only, so nothing is locked, loaded or run.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
S="$ROOT/scripts/sycl-inkling-profile.sh"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
n_fail=0
check() { # LABEL EXPECTED_RC REGEX ARGS...
    local label="$1" want="$2" re="$3"; shift 3
    local out rc=0
    out="$(bash "$S" "$@" 2>&1)" || rc=$?
    if [ "$rc" -ne "$want" ] || ! printf '%s\n' "$out" | grep -qE -- "$re"; then
        echo "FAIL: ($label) rc=$rc want=$want re=/$re/ out: $out"; n_fail=$((n_fail + 1))
    else
        echo "PASS: ($label)"
    fi
}
D=(--dry-run --out "$T/o")
check "b70 selector"   0 'selector=level_zero:0 '            --setup b70  --phase bench "${D[@]}"
check "b50 selector"   0 'selector=level_zero:1 '            --setup b50  --phase bench "${D[@]}"
check "both selector"  0 'selector=level_zero:0,1 '          --setup both --phase bench "${D[@]}"
check "multi gpu off"  0 'GGML_SYCL_MOE_MULTI_GPU=0'         --setup both --phase kprof-decode "${D[@]}"
check "tuning dir"     0 'GGML_SYCL_TUNING_CACHE_DIR=.*/tuning-b70-kprof-decode-c8192' --setup b70 --phase kprof-decode "${D[@]}"
check "kprof env"      0 'GGML_SYCL_KERNEL_PROFILE=1 '       --setup b70  --phase kprof-prompt "${D[@]}"
check "e2e env"        0 'GGML_SYCL_E2E_TG_PROFILE=1 '       --setup b70  --phase e2e-decode "${D[@]}"
check "census env"     0 'GGML_SCHED_DEBUG=2 .* -v'          --setup b70  --phase census "${D[@]}"
check "ctx flag"       0 'llama-completion .* -c 32768 '     --setup b70  --phase kprof-prompt --ctx 32768 "${D[@]}"
check "bench no ctx"   0 'llama-bench -m [^ ]+ -p 512 -n 128 -r 3$' --setup b70 --phase bench "${D[@]}"
check "bad setup"      1 'unknown setup'                     --setup b580 --phase bench "${D[@]}"
check "bad phase"      1 'unknown phase'                     --setup b70  --phase warp "${D[@]}"
out="$(bash "$S" --setup b70 --phase bench "${D[@]}" 2>&1)"
case "$out" in *-ngl*) echo "FAIL: (no ngl) $out"; n_fail=$((n_fail + 1));; *) echo "PASS: (no ngl)";; esac
out="$(bash "$S" --setup b70 --phase kprof-prompt "${D[@]}" 2>&1)"
case "$out" in *E2E_TG_PROFILE*|*GGML_SCHED_DEBUG*) echo "FAIL: (one instrument) $out"; n_fail=$((n_fail + 1));;
               *) echo "PASS: (one instrument)";; esac
[ ! -e "$T/o" ] && echo "PASS: (dry run creates nothing)" || { echo "FAIL: (dry run created $T/o)"; n_fail=$((n_fail + 1)); }
[ "$n_fail" -eq 0 ] || exit 1
```

Run: `bash tests/test-sycl-inkling-profile-script.sh` — Expected: FAIL (the script does not exist).

2. **Implement (GREEN)** — `scripts/sycl-inkling-profile.sh`:

```bash
#!/usr/bin/env bash
# sycl-inkling-profile.sh -- ONE profiled or benchmark run of Inkling-2-Mini on one setup. Lead-only: it loads a
# 22.9 GB model onto a GPU. It holds GPU.lock for the run, waits for Shmem < 30 GB first, and never repeats a run.
#
#   sycl-inkling-profile.sh --setup b70|b50|both --phase bench|kprof-prompt|kprof-decode|e2e-decode|census
#                           --out DIR [--ctx N] [--build-dir DIR] [--dry-run]
set -u

usage() {
    sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
}

SETUP="" PHASE="" CTX=8192 OUT="" BUILD_DIR="build" DRY=0
MODEL="${INKLING_MODEL:-/models/Inkling-2-Mini-UD-Q8_K_XL.gguf}"
PROMPT_FILE="${INKLING_PROMPT_FILE:-docs/backend/data/inkling2/prompt-1208.txt}"
LOCK="${INKLING_GPU_LOCK:-/Apps/llama.cpp/GPU.lock}"
while [ $# -gt 0 ]; do
    case "$1" in
        --setup) SETUP="$2"; shift 2 ;;
        --phase) PHASE="$2"; shift 2 ;;
        --ctx) CTX="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "sycl-inkling-profile: unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

case "$SETUP" in
    b70) SELECTOR="level_zero:0" ;;
    b50) SELECTOR="level_zero:1" ;;
    both) SELECTOR="level_zero:0,1" ;;
    *) echo "sycl-inkling-profile: unknown setup: '$SETUP'" >&2; usage >&2; exit 1 ;;
esac
[ -n "$OUT" ] || { echo "sycl-inkling-profile: --out DIR is required" >&2; exit 1; }

TAG="$SETUP-$PHASE-c$CTX"
ENVV=("ONEAPI_DEVICE_SELECTOR=$SELECTOR" "GGML_SYCL_MOE_MULTI_GPU=0" "GGML_SYCL_TUNING_CACHE_DIR=$OUT/tuning-$TAG")
COMPLETION=(llama-completion -m "$MODEL" -c "$CTX" --seed 42 --temp 0)
TIMEOUT=900
case "$PHASE" in
    bench)
        TAG="$SETUP-bench"
        ENVV[2]="GGML_SYCL_TUNING_CACHE_DIR=$OUT/tuning-$TAG"
        CMD=(llama-bench -m "$MODEL" -p 512 -n 128 -r 3) ;;
    kprof-prompt)
        ENVV+=("GGML_SYCL_KERNEL_PROFILE=1" "GGML_SYCL_KERNEL_PROFILE_OUTPUT=$OUT/$TAG.kprof")
        CMD=("${COMPLETION[@]}" -f "$PROMPT_FILE" -n 1) ;;
    kprof-decode)
        ENVV+=("GGML_SYCL_KERNEL_PROFILE=1" "GGML_SYCL_KERNEL_PROFILE_OUTPUT=$OUT/$TAG.kprof")
        CMD=("${COMPLETION[@]}" -p '1, 2, 3, 4, 5,' -n 128 --ignore-eos) ;;
    e2e-decode)
        ENVV+=("GGML_SYCL_E2E_TG_PROFILE=1")
        CMD=("${COMPLETION[@]}" -p '1, 2, 3, 4, 5,' -n 128 --ignore-eos) ;;
    census)
        ENVV+=("GGML_SCHED_DEBUG=2" "GGML_SYCL_MUL_MAT_ROUTE_TRACE=1" "GGML_SYCL_MUL_MAT_ROUTE_TRACE_LIMIT=600")
        CMD=("${COMPLETION[@]}" -p '1, 2, 3, 4, 5,' -n 2 -v) ;;
    *) echo "sycl-inkling-profile: unknown phase: '$PHASE'" >&2; usage >&2; exit 1 ;;
esac

if [ "$DRY" -eq 1 ]; then
    echo "RUN tag=$TAG selector=$SELECTOR timeout=$TIMEOUT env=${ENVV[*]} cmd=${CMD[*]}"
    exit 0
fi

shmem_gb() { awk '/^Shmem:/ { printf "%d", $2 / 1048576 }' /proc/meminfo; }

waited=0
until mkdir "$LOCK" 2>/dev/null; do
    sleep 10; waited=$((waited + 10))
    [ "$waited" -lt 2400 ] || { echo "sycl-inkling-profile: GPU.lock not acquired in 40 min" >&2; exit 3; }
done
echo "sycl-inkling-profile $TAG pid=$$" > "$LOCK/holder"
trap 'rm -f "$LOCK/holder"; rmdir "$LOCK" 2>/dev/null' EXIT

waited=0
until [ "$(shmem_gb)" -lt 30 ]; do
    sleep 10; waited=$((waited + 10))
    [ "$waited" -lt 600 ] || { echo "sycl-inkling-profile: Shmem stayed >= 30 GB for 10 min" >&2; exit 3; }
done

mkdir -p "$OUT"
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
SHMEM_BEFORE="$(shmem_gb)"; T0="$(date +%s)"
LOAD="$(cut -d' ' -f1 /proc/loadavg)"; BUILDERS="$(pgrep -c -f 'ninja|icpx' || true)"
rc=0
BIN="${CMD[0]}"
timeout "$TIMEOUT" env "${ENVV[@]}" "$BUILD_DIR/bin/$BIN" "${CMD[@]:1}" >"$OUT/$TAG.out" 2>"$OUT/$TAG.err" || rc=$?
sleep 12
KLOG="$(journalctl -k --since "@$T0" --no-pager 2>/dev/null | grep -ciE 'GT reset|guc_id|GPU hang|CAT error' || true)"
echo "tag=$TAG rc=$rc secs=$(( $(date +%s) - T0 - 12 )) shmem_before=${SHMEM_BEFORE}G shmem_after=$(shmem_gb)G" \
     "kernel_lines=$KLOG load=$LOAD builders=$BUILDERS sha=$(git rev-parse --short HEAD 2>/dev/null)" \
     | tee "$OUT/$TAG.done"
exit "$rc"
```

In the stub test the `bench` regex expects the command to end the line; the `RUN` line above ends with `cmd=...`, so
it does. Register the stub test in `tests/CMakeLists.txt` by copying the `sycl-canonical-gates-script` block
(`:1818-1835`) with the name `sycl-inkling-profile-script`, the new script path, and the same labels.

Run: `bash tests/test-sycl-inkling-profile-script.sh` — Expected: all `PASS:`, exit 0.

**Commit:** `git commit -m "scripts: a one-run profile runner for Inkling-2-Mini, with a dry-run stub test" -- scripts/sycl-inkling-profile.sh tests/test-sycl-inkling-profile-script.sh tests/CMakeLists.txt`

**Gotchas:**
- The implementer runs `--dry-run` only. A real invocation loads the model.
- `rmdir` cannot release a lock that still holds `holder`: remove the file first, as the trap does.
- `GGML_SYCL_KERNEL_PROFILE_OUTPUT` is a path prefix, not a directory (`docs/backend/sycl-env-vars.md:431`).
- `llama-bench` discards log lines without `-v`; the bench phase is for the table row only.
- A foreground run longer than 10 minutes is killed by the harness: the lead starts each run in the background and
  waits for its `.done` file.

---

### Task 10b: The two older gate scripts take `GPU.lock` through the lock library (found 2026-11-21)

**Track:** B
**Depends on:** Task 10 (merged as `e1ddfccb3`; it created `scripts/sycl-lock.sh`). Blocks Task 12: sixteen profile
runs share `GPU.lock` with every other session that runs these gates.
**File scope:**
- Read, not modified: `scripts/sycl-lock.sh` (the interface is its header, lines 1-26), `tests/test-sycl-lock.sh`
  (the `mkdir` shim at :15-21), `scripts/sycl-inkling-profile.sh` (:151-214, a reviewed user of the library)
- Modify: `scripts/sycl-moe-exec-gate.sh`: header :116, :128 and the snapshot form :140-146; defaults :195;
  `lock_take` and `lock_release` :1237-1249; `--lock-selftest` :1422-1430; `LOCK_HELD=0` at :1481; the take at
  :1575; the arm loop :1642-1647
- Modify: `scripts/sycl-qwen35-ppl-gate.sh`: header, usage :65-78, option loop :92-114, the lock block :270-278
- Modify: `tests/test-sycl-moe-exec-gate-script.sh`, `tests/test-sycl-qwen35-ppl-gate.sh`
- Modify: `docs/backend/sycl-host-safety.md` (one paragraph after the 2026-11-16 correction that ends at :294),
  `CLAUDE.md` (one bullet after the `GPU.lock` bullet at :51-53)
- No CMake change: both stub tests are registered (`tests/CMakeLists.txt:1372`, `:1464`)

**Why:** `/usr/bin/mkdir` on this host is uutils coreutils 0.10.0. It runs `statx(L)`, then `mkdir(L)`, and exits 0
when that `mkdir` fails with EEXIST on a directory. Two takers that both pass the `statx` both hold the lock.
Measured: 400 paired races on one path, both succeeded in 173; with GNU `mkdir` (`/usr/bin/gnumkdir`) in 0. Two
holders of `GPU.lock` are two model loads on one card. `scripts/sycl-moe-exec-gate.sh` takes the lock with
`mkdir "$LOCK_DIR"` (:1238) and releases with `rm -f holder; rmdir` whatever the holder says (:1246-1247).
`scripts/sycl-qwen35-ppl-gate.sh` polls `until mkdir "$LOCK_DIR"` (:272), writes no holder, and releases with a
bare `rmdir` (:277). A census of tracked scripts, tests and documents on `e1ddfccb3` finds no third taker.

**The library, as merged** (read its header before writing anything):
`sycl_lock_take DIR TEXT VERIFY_SECONDS` returns 0 held and verified; 1 busy (the directory exists); 2 a co-taker's
holder is there or replaced ours inside the verify window (nothing removed); 3 the directory was created but the
holder could not be written (remove by hand); 4 the directory could not be created (waiting will not clear it); 5 the
helper could not start or failed unexpectedly. `sycl_lock_holder_is DIR TEXT` returns 0 when the first line of
`DIR/holder` equals TEXT. `sycl_lock_release DIR TEXT` removes the holder and the directory only when the holder is
still TEXT (0), else prints one stderr line and returns 1 (or 5 when the helper could not start).

**Rulings for this task** (the implementer makes none of these decisions again):

1. **Source at the top, fail closed.** In the MoE gate, directly after `ROOT_DIR=` (:191):
   `source "$SCRIPT_DIR/sycl-lock.sh" || { echo "sycl-moe-exec-gate: cannot load $SCRIPT_DIR/sycl-lock.sh" >&2; exit 2; }`.
   In the Qwen gate, directly after `ROOT_DIR=` (:39), the same with `$ROOT_DIR/scripts/sycl-lock.sh`, the name
   `sycl-qwen35-ppl-gate` and `exit 1`. A copy of a gate without the library next to it stops there. The MoE test
   copies the gate alone in two places (`mutate_control` at :154-161 writes `$WORK/mut/scripts/gate.sh`; the
   snapshot at :1154-1156): both must copy `sycl-lock.sh` next to it. The header's snapshot form (:140-146) must
   name the library among the files to copy.
2. **The holder line is unique per taker.** MoE gate:
   `sycl-moe-exec-gate pid=$$ sha=${EXPECT_SHA:-none} start=$(date +%FT%T)` (today's text, unchanged). Qwen gate:
   `sycl-qwen35-ppl-gate pid=$$ device=level_zero:$DEVICE start=$(date +%FT%T)`.
3. **The held flag is set before the take, not after it.** `sycl_lock_take` blocks for the verify window (1 s by
   default) in a child that ignores TERM, INT and HUP. Bash runs a trap for a signal that arrived during a
   foreground child only after that child returns, and before the next command. If `LOCK_HELD=1` came after the
   take, a TERM during that second would run the handler with `LOCK_HELD=0`, exit, and leave a lock whose holder
   names a dead pid. So, in both scripts:
   ```bash
   lock_take() { # 0 held | the sycl_lock_take status; LOCK_RC keeps it for the refusal text
       [ "$LOCK_HELD" = 0 ] || return 5 # never take twice: the second text would replace the first
       LOCK_TEXT="<the holder line of ruling 2>"
       LOCK_HELD=1 # before the take: a signal during it is handled right after it returns, and must release
       sycl_lock_take "$LOCK_DIR" "$LOCK_TEXT" "$LOCK_VERIFY"
       LOCK_RC=$?
       [ "$LOCK_RC" = 0 ] || LOCK_HELD=0
       return "$LOCK_RC"
   }
   ```
   A release that runs after a failed take is harmless: `sycl_lock_release` removes only a holder that is ours.
   In the MoE gate `LOCK_HELD=0`, `LOCK_TEXT=""`, `LOCK_RC=0` move to the defaults block (:195) and the assignment at
   :1481 goes, because `--lock-selftest` (:1422) runs before :1481. The Qwen gate runs under `set -euo pipefail`:
   write `LOCK_RC=0; sycl_lock_take ... || LOCK_RC=$?` there, and call `sycl_lock_holder_is` only inside `if` or
   before `||` (a bare failing call would end the script).
4. **Only the main shell releases, and only its own holder.**
   ```bash
   lock_release() {
       [ "$LOCK_HELD" = 1 ] || return 0
       [ "$BASHPID" = "$$" ] || return 0 # a subshell inherits LOCK_HELD and must never release the lock
       LOCK_HELD=0
       sycl_lock_release "$LOCK_DIR" "$LOCK_TEXT" || true # a foreign or missing holder: its stderr line, nothing removed
   }
   ```
5. **One environment variable for the verify window:** `LLAMA_GPU_LOCK_VERIFY_SECONDS` (default 1) in both scripts,
   next to `LLAMA_GPU_LOCK`. The Qwen gate adds `LLAMA_GPU_LOCK_POLL_SECONDS` (default 15, at least 1) and
   `LLAMA_GPU_LOCK_WAIT_SECONDS` (default 1800, 0 allowed): its wait loop has fixed literals today and a test cannot
   wait 30 minutes. Each value must match `^(0|[1-9][0-9]*)$` (a leading zero is an octal error in bash
   arithmetic); a bad value stops the script right after option parsing, through `die_usage` in the MoE gate
   (`REFUSED: usage: ...`, rc 2) and `die` in the Qwen gate (rc 1), naming the variable. Both headers list them.
6. **MoE gate: a failed take is a refusal with its reason, as today.** The gate does not wait for the lock. At
   :1575 and in the two selftests (:1492, :1498) the refusal text comes from a helper:
   ```bash
   lock_why() { # the reason for the last failed take
       case "$LOCK_RC" in
           1) echo "held: $(head -n 1 "$LOCK_DIR/holder" 2>/dev/null || echo "no holder file")" ;;
           2) echo "another taker's holder is there: $(head -n 1 "$LOCK_DIR/holder" 2>/dev/null || echo none)" ;;
           3) echo "the directory was created without a holder: remove it by hand" ;;
           4) echo "the directory cannot be created" ;;
           *) echo "the lock helper could not run (python3 missing?)" ;;
       esac
   }
   ```
   used as `lock_take || refuse "could not take $LOCK_DIR ($(lock_why))"`. Do not add `python3` to
   `require_tools` (:431-432): scoring modes need no lock, and a missing `python3` is status 5 above.
7. **MoE gate: a lost lock stops the run.** A co-taker that still uses the non-atomic `mkdir` and writes its holder
   after the verify window is visible only as a holder that is no longer ours.
   ```bash
   lock_check() { # refuse when the holder is no longer ours; a run without the lock has nothing to check
       [ "$LOCK_HELD" = 1 ] || return 0
       sycl_lock_holder_is "$LOCK_DIR" "$LOCK_TEXT" && return 0
       refuse "GPU.lock holder is no longer ours (now: $(head -n 1 "$LOCK_DIR/holder" 2>/dev/null || echo none)):" \
           "another taker may be on the card"
   }
   ```
   Call it first in the arm loop body (:1642, before `run_arm`) and once after the loop, before `lock_release`
   (:1647). `refuse` prints `STOPPED:`, the summary over the arms scored so far and exits 2; its `lock_release`
   removes nothing, because the holder is foreign. The Qwen gate gets no such check in this task: its run path
   cannot be exercised by a stub test on this host (its settle waits for `MemAvailable > 150 GB`, which this host
   never reaches; see "Not in this task"). Say so in the Qwen header.
8. **Qwen gate: the wait loop waits only for what waiting can clear, and a signal during it cannot strand the
   lock.** The gate has no signal handler, so a TERM would end bash at once while the take's child (which ignores
   the signal) goes on to create the directory. For the span of the take, signals are only recorded:
   ```bash
   LOCK_SIGNALLED=0
   lock_wait_take() {
       local waited=0 rc
       trap 'LOCK_SIGNALLED=1' TERM INT HUP # deferred until the take's child returns; restored below
       while :; do
           rc=0
           lock_take || rc=$?
           [ "$LOCK_SIGNALLED" = 0 ] || exit 143 # the EXIT trap releases a lock this take won
           case "$rc" in
               0) break ;;
               1 | 2) ;; # busy, or a co-taker won: wait
               *) die "could not take $LOCK_DIR ($(lock_why)): waiting will not clear it" ;;
           esac
           [ "$waited" -lt "$LOCK_WAIT" ] || die "could not take $LOCK_DIR in ${LOCK_WAIT}s ($(lock_why))"
           sleep "$LOCK_POLL"
           waited=$((waited + LOCK_POLL))
       done
       trap - TERM INT HUP
   }
   ```
   `trap lock_release EXIT` is installed before `lock_wait_take` is called (today it is installed after the take).
   The Qwen gate defines the same `lock_why` as ruling 6.
9. **Selftests carry the properties a stub test cannot reach from outside.** MoE gate `--lock-selftest` (:1422),
   in this order, each failure printing `lock-selftest: <what>` and exiting 1: `lock_take` succeeds;
   `sycl_lock_holder_is "$LOCK_DIR" "$LOCK_TEXT"` holds; `sycl_lock_take "$LOCK_DIR" "lock-selftest second taker" 0`
   returns exactly 1; after `( lock_release )` in a subshell the holder is still ours; `lock_release`; the directory
   is gone; `lock-selftest: ok`. The Qwen gate gets the same mode as a new option `--lock-selftest`, handled right
   after the environment values are validated and before the oracle default (:116), taking through
   `lock_wait_take`; failures go through `die`. Add it to the usage text.

**Acceptance Criteria:**

- [ ] `cat scripts/sycl-moe-exec-gate.sh scripts/sycl-qwen35-ppl-gate.sh | grep -cE '(^|[^_a-z])(mkdir|rmdir) +"\$LOCK_DIR"'`
      prints 0
- [ ] Both gates take, check and release only through `sycl_lock_take`, `sycl_lock_holder_is`, `sycl_lock_release`
- [ ] Every new test case below fails before its change (RED shown in the report with the failing line) and passes
      after it
- [ ] Each mutant in the list below makes the named case fail; the report shows each failing line; the tree is
      restored after each (`git diff --stat` empty against the commit)
- [ ] `bash tests/test-sycl-moe-exec-gate-script.sh` ends `cases=N fails=0` with N at least 461 plus the new
      cases; `bash tests/test-sycl-qwen35-ppl-gate.sh` ends `test-sycl-qwen35-ppl-gate: PASS`;
      `bash tests/test-sycl-lock.sh` still passes (the library is not modified)
- [ ] `shellcheck scripts/sycl-moe-exec-gate.sh scripts/sycl-qwen35-ppl-gate.sh` reports nothing new compared with
      `e1ddfccb3` (run it on both commits and diff the output)
- [ ] No test case touches `/Apps/llama.cpp/GPU.lock`: every MoE case passes `--lock-dir` under `$WORK`, every Qwen
      case sets `LLAMA_GPU_LOCK` under `$work`
- [ ] The document and `CLAUDE.md` say how a lock is taken and what a taker cannot detect

**Implementation Guide:**

Work in three commits. Run no GPU binary; this task needs none.

1. **RED, MoE gate.** In `tests/test-sycl-moe-exec-gate-script.sh`, export `LLAMA_GPU_LOCK_VERIFY_SECONDS=0` near
   the top (after :76), so the existing lock cases do not each wait a second. Add, after the snapshot cases
   (:1160, where `$WORK/stubbin`, `mkstub`, `$WORK/srcrepo/build` and `$SRC_SHA` exist):

   ```bash
   # ---- GPU.lock through scripts/sycl-lock.sh
   # lk <lock dir> <out dir>: a real run of the journal arm that takes the lock (no device, no model)
   lk() { PATH="${LK_PATH:-$WORK/stubbin}:$PATH" bash "$GATE" --lock-dir "$1" --arm resets \
       --build-dir "$WORK/srcrepo/build" --out-dir "$2" "$SRC_SHA" 2>&1; }
   # a mkdir shim that exits 0 for an existing directory, which models the losing side of the system mkdir's check-then-create race
   mkdir -p "$WORK/shim"
   printf '#!/usr/bin/env bash\nfor a in "$@"; do [ -d "$a" ] && exit 0; done\nexec /usr/bin/mkdir "$@"\n' \
       > "$WORK/shim/mkdir"
   chmod +x "$WORK/shim/mkdir"
   mkstub 'exit 0'
   /usr/bin/mkdir "$WORK/pre.lock"
   out="$(LK_PATH="$WORK/shim:$WORK/stubbin" lk "$WORK/pre.lock" "$WORK/lk-pre")"; rc=$?
   expect_rc "a lock directory that exists refuses the run, whatever the mkdir command reports" "$rc" 2
   expect "the refusal names the lock" "$out" "REFUSED: could not take $WORK/pre.lock"
   expect_not "no arm ran without the lock" "$out" "resets="
   if [ -d "$WORK/pre.lock" ]; then pass "a refused take removes nothing"; else fail "a refused take removed the lock"; fi
   echo "someone else" > "$WORK/pre.lock/holder"
   out="$(lk "$WORK/pre.lock" "$WORK/lk-held")"; rc=$?
   expect_rc "a held lock refuses" "$rc" 2
   expect "the refusal quotes the holder" "$out" "held: someone else"
   if [ "$(cat "$WORK/pre.lock/holder")" = "someone else" ]; then
       pass "a refusal leaves a foreign holder alone"
   else
       fail "a refusal changed a foreign holder"
   fi
   # a co-taker that replaces the holder during the run: the journal stub plays it
   # (it writes only once the gate has created the lock, in case the gate reads the journal before the take)
   mkstub "[ -d \"$WORK/lost.lock\" ] && echo intruder > \"$WORK/lost.lock/holder\"; exit 0"
   out="$(lk "$WORK/lost.lock" "$WORK/lk-lost")"; rc=$?
   mkstub 'exit 0'
   expect_rc "a lock lost during the run stops the gate" "$rc" 2
   expect "the stop says the holder changed" "$out" "STOPPED: GPU.lock holder is no longer ours (now: intruder)"
   if [ "$(cat "$WORK/lost.lock/holder" 2>/dev/null)" = intruder ]; then
       pass "a lost lock is left to its new holder"
   else
       fail "the gate removed a lock it no longer held"
   fi
   # a TERM while the take is still verifying must release the lock the take wins
   LLAMA_GPU_LOCK_VERIFY_SECONDS=3 bash "$GATE" --signal-selftest --lock-dir "$WORK/tk.lock" > "$WORK/tk.out" 2>&1 &
   tpid=$!
   for _ in $(seq 50); do [ -f "$WORK/tk.lock/holder" ] && break; sleep 0.1; done
   kill -TERM "$tpid" 2>/dev/null
   wait "$tpid"; rc=$?
   out="$(cat "$WORK/tk.out")"
   expect_rc "a TERM during the take ends the gate with rc 143" "$rc" 143
   expect_not "the TERM landed before the selftest child started" "$out" "signal-selftest: child="
   if [ -e "$WORK/tk.lock" ]; then fail "a TERM during the take left GPU.lock behind"; else pass "a TERM during the take releases GPU.lock"; fi
   for bad in 08 x -1; do
       out="$(LLAMA_GPU_LOCK_VERIFY_SECONDS="$bad" bash "$GATE" --lock-dir "$WORK/bad.lock" --lock-selftest 2>&1)"; rc=$?
       expect_rc "LLAMA_GPU_LOCK_VERIFY_SECONDS=$bad is a usage refusal" "$rc" 2
       expect "the refusal names the variable ($bad)" "$out" "LLAMA_GPU_LOCK_VERIFY_SECONDS"
   done
   if [ -e "$WORK/bad.lock" ]; then fail "a usage refusal created the lock"; else pass "a usage refusal never creates the lock"; fi
   mkdir -p "$WORK/nolib/scripts"
   cp -a "$GATE" "$WORK/nolib/scripts/"
   out="$(bash "$WORK/nolib/scripts/sycl-moe-exec-gate.sh" --check-controls 2>&1)"; rc=$?
   expect_rc "a copy of the gate without the lock library stops" "$rc" 2
   expect "and says what it could not load" "$out" "cannot load"
   ```

   Run: `bash tests/test-sycl-moe-exec-gate-script.sh 2>&1 | grep -E '^FAIL|^cases='`
   Expected before the change: `FAIL` lines for the shim case (the arm runs, `resets=PASS`, rc 0, the directory is
   removed), the lost-lock case (rc 0 and the intruder's holder removed), the TERM case (`child=` is printed
   because there is no verify window), the three bad-value cases (rc 0) and the no-library case (rc 0).
   The existing `--lock-selftest` case (:873-875) stays as it is.

2. **GREEN, MoE gate.** Apply rulings 1 to 7 and 9 to `scripts/sycl-moe-exec-gate.sh`; update `mutate_control` and
   the snapshot `cp` in the test (ruling 1); rewrite the header line :128 as "GPU.lock is taken, checked and
   released through scripts/sycl-lock.sh (mkdir(2) through python3, a `holder` line unique to this run): the
   system mkdir command reports success on an existing directory. A holder that is no longer ours stops the run
   before each arm and after the last." and add `LLAMA_GPU_LOCK_VERIFY_SECONDS` where the header lists the
   environment. Leave the `MemAvailable` wording and `host_settled` (:1266-1271) alone.
   Run the test again. Expected: `cases=N fails=0`. The test took 2 min 8 s on `e1ddfccb3`; run it in the
   background and wait for it if your shell limit is shorter.
   Commit 1 paths: `scripts/sycl-moe-exec-gate.sh`, `tests/test-sycl-moe-exec-gate-script.sh`.

3. **RED, Qwen gate.** Append to `tests/test-sycl-qwen35-ppl-gate.sh`, before the final `echo` (:115). This test
   runs under `set -euo pipefail` and its `fail` exits, so capture every status with `|| rc=$?`:

   ```bash
   # GPU.lock through scripts/sycl-lock.sh. --lock-selftest takes, checks and releases a lock under $work.
   export LLAMA_GPU_LOCK_VERIFY_SECONDS=0
   real_py="$(command -v python3)" || fail "python3 is needed for the lock cases"
   out="$(LLAMA_GPU_LOCK="$work/q.lock" "$GATE" --lock-selftest 2>&1)" || fail "--lock-selftest must pass: $out"
   grep -q 'lock-selftest: ok' <<<"$out" || fail "--lock-selftest must print ok: $out"
   [ ! -e "$work/q.lock" ] || fail "--lock-selftest left its lock behind"
   # a mkdir shim that exits 0 for an existing directory, which models the losing side of the system mkdir's check-then-create race
   mkdir -p "$work/shim"
   printf '#!/usr/bin/env bash\nfor a in "$@"; do [ -d "$a" ] && exit 0; done\nexec /usr/bin/mkdir "$@"\n' \
       >"$work/shim/mkdir"
   chmod +x "$work/shim/mkdir"
   /usr/bin/mkdir "$work/pre.lock"
   rc=0
   out="$(PATH="$work/shim:$PATH" LLAMA_GPU_LOCK="$work/pre.lock" LLAMA_GPU_LOCK_WAIT_SECONDS=2 \
       LLAMA_GPU_LOCK_POLL_SECONDS=1 "$GATE" --lock-selftest 2>&1)" || rc=$?
   [ "$rc" -eq 1 ] || fail "a lock directory that exists must not be taken (rc $rc): $out"
   grep -q "could not take $work/pre.lock in 2s" <<<"$out" || fail "the wait bound must be named: $out"
   [ -d "$work/pre.lock" ] || fail "a failed take removed the lock directory"
   # a busy lock is waited for
   echo "someone else" >"$work/pre.lock/holder"
   (sleep 1.5; rm -f "$work/pre.lock/holder"; rmdir "$work/pre.lock") &
   out="$(LLAMA_GPU_LOCK="$work/pre.lock" LLAMA_GPU_LOCK_WAIT_SECONDS=20 LLAMA_GPU_LOCK_POLL_SECONDS=1 \
       "$GATE" --lock-selftest 2>&1)" || fail "a lock released by its holder must be taken: $out"
   wait
   # a lock that cannot be created is not waited for
   rc=0
   out="$(LLAMA_GPU_LOCK="$work/no-such-parent/q.lock" LLAMA_GPU_LOCK_WAIT_SECONDS=600 \
       timeout 20 "$GATE" --lock-selftest 2>&1)" || rc=$?
   [ "$rc" -eq 1 ] || fail "an uncreatable lock must stop at once (rc $rc; 124 means it waited): $out"
   grep -q 'waiting will not clear it' <<<"$out" || fail "the stop must say waiting does not help: $out"
   # a TERM before the take's mkdir: the python3 shim delays the take (the program that calls os.mkdir) by 2 s and
   # leaves the release at full speed, so a gate that dies at once releases nothing and the take then strands the lock
   mkdir -p "$work/slowpy"
   printf '#!/bin/sh\ncase "$2" in *os.mkdir*) : > "%s"; sleep 2 ;; esac\nexec "%s" "$@"\n' \
       "$work/slowpy.started" "$real_py" >"$work/slowpy/python3"
   chmod +x "$work/slowpy/python3"
   PATH="$work/slowpy:$PATH" LLAMA_GPU_LOCK="$work/sig.lock" "$GATE" --lock-selftest >"$work/sig.out" 2>&1 &
   gpid=$!
   for _ in $(seq 50); do [ -e "$work/slowpy.started" ] && break; sleep 0.1; done
   [ -e "$work/slowpy.started" ] || fail "the take never started"
   kill -TERM "$gpid"
   rc=0
   wait "$gpid" || rc=$?
   [ "$rc" -eq 143 ] || fail "a TERM during the take must end the gate with 143 (rc $rc): $(cat "$work/sig.out")"
   sleep 4 # longer than the shim's delay: a take that outlived the gate would have created the lock by now
   [ ! -e "$work/sig.lock" ] || fail "a TERM during the take stranded the lock: $(cat "$work/sig.lock/holder" 2>&1)"
   for bad in LLAMA_GPU_LOCK_VERIFY_SECONDS=08 LLAMA_GPU_LOCK_WAIT_SECONDS=x LLAMA_GPU_LOCK_POLL_SECONDS=0; do
       rc=0
       out="$(env "$bad" LLAMA_GPU_LOCK="$work/bad.lock" "$GATE" --lock-selftest 2>&1)" || rc=$?
       [ "$rc" -eq 1 ] || fail "$bad must be refused (rc $rc)"
       grep -q "${bad%%=*}" <<<"$out" || fail "the refusal must name ${bad%%=*}: $out"
   done
   [ ! -e "$work/bad.lock" ] || fail "a refused value created the lock"
   ```

   Run: `bash tests/test-sycl-qwen35-ppl-gate.sh; echo "rc=$?"`
   Expected before the change: `FAIL: --lock-selftest must pass: sycl-qwen35-ppl-gate: unknown option: --lock-selftest`.

4. **GREEN, Qwen gate.** Apply rulings 1 to 5, 8 and 9. The lock block at :270-278 becomes:

   ```bash
   if [ "$TAKE_LOCK" = 1 ]; then
       trap lock_release EXIT
       lock_wait_take
   fi
   ```

   with `lock_take`, `lock_release`, `lock_why`, `lock_wait_take` defined once, after `skip()` (:90), so that
   `--lock-selftest` and the real run share them. Leave `settle()` (:257-268) and `COMMON` (:227) alone.
   To see each later case fail in turn while the selftest does not exist yet, write the selftest first.
   Commit 2 paths: `scripts/sycl-qwen35-ppl-gate.sh`, `tests/test-sycl-qwen35-ppl-gate.sh`.

5. **Mutants.** Apply each to the committed file, run the named test, copy the failing line into the report,
   restore with `git checkout HEAD -- <file>` (your own commit; this restores a mutant, it undoes no progress):
   - MoE: `lock_take` uses `mkdir "$LOCK_DIR" 2>/dev/null` in place of `sycl_lock_take` and writes the holder
     itself: the shim case fails.
   - MoE: `LOCK_HELD=1` moved after the take: "a TERM during the take releases GPU.lock" fails.
   - MoE: the `$BASHPID` line removed from `lock_release`: the `--lock-selftest` case fails.
   - MoE: the `lock_check` after the loop removed: "a lock lost during the run stops the gate" fails.
   - MoE: `lock_release` uses `rm -f "$LOCK_DIR/holder"; rmdir "$LOCK_DIR"`: "a lost lock is left to its new
     holder" fails.
   - Qwen: `lock_take` uses plain `mkdir`: the pre-created-directory case fails.
   - Qwen: the `trap 'LOCK_SIGNALLED=1' TERM INT HUP` line removed: "a TERM during the take stranded the lock".
   - Qwen: `1 | 2) ;;` widened to `*) ;;`: the uncreatable-lock case fails with rc 124.
   - Qwen: the `$BASHPID` line removed: `--lock-selftest must pass` fails.
   A mutant that does not fail its case is a finding: report it, do not weaken the list.

6. **Documents.** In `docs/backend/sycl-host-safety.md`, after the paragraph that ends at :294, add at the same
   indentation:

   ```markdown
     Correction, 2026-11-21: `mkdir GPU.lock` is not an exclusive take on this host. `/usr/bin/mkdir` is uutils
     coreutils 0.10.0: it checks with `statx`, then calls `mkdir(2)`, and exits 0 when that call fails with EEXIST
     on a directory. Two takers that arrive together both "win" (measured: 173 of 400 paired races; GNU `mkdir`,
     `/usr/bin/gnumkdir`, 0 of 400). Take every lock through `scripts/sycl-lock.sh`:
     `source scripts/sycl-lock.sh; sycl_lock_take /Apps/llama.cpp/GPU.lock "<who> pid=$$ start=$(date +%FT%T)" 1`
     (0 means held and verified), and release with `sycl_lock_release` and the same text. It creates the directory
     with `mkdir(2)`, writes a `holder` line exclusively, waits, and reads the holder back. For a one-off by hand,
     `/usr/bin/gnumkdir` plus a `holder` written with `set -C` is the equivalent. What no taker can detect: a
     co-taker that still uses plain `mkdir` and writes its holder after the verify window is seen only when the
     holder is read again (the gates read it before each arm and at the end), and one that writes no holder is
     never seen. A directory left by a killed taker is removed by hand once its holder's pid is confirmed dead.
   ```

   In `CLAUDE.md`, after the bullet that ends at :53, add:

   ```markdown
   - Take `GPU.lock` and `BUILD.lock` with `sycl_lock_take` from `scripts/sycl-lock.sh`, never with plain `mkdir`:
     the system `mkdir` here exits 0 on an existing directory, so two takers can both win (measured 2026-11-21).
   ```

   Commit 3 paths: `docs/backend/sycl-host-safety.md`, `CLAUDE.md`.

**Commit:**

```bash
git commit -F <msgfile> -- scripts/sycl-moe-exec-gate.sh tests/test-sycl-moe-exec-gate-script.sh
git commit -F <msgfile> -- scripts/sycl-qwen35-ppl-gate.sh tests/test-sycl-qwen35-ppl-gate.sh
git commit -F <msgfile> -- docs/backend/sycl-host-safety.md CLAUDE.md
```

Subjects: `scripts: the MoE exec gate takes GPU.lock through the lock library`,
`scripts: the Qwen perplexity gate takes GPU.lock through the lock library`,
`docs: a lock is taken with sycl_lock_take, not with mkdir`. Write each message to a file (a `-m` string loses
backticks and `${...}` to the shell). Never amend a reported commit.

**Gotchas:**
- The MoE gate has no `set -e` and no `set -u`; the Qwen gate has `set -euo pipefail`. The same helper text behaves
  differently in the two: see ruling 3.
- `lock_take` must not be called twice by the selftest for its "second take" check: it would overwrite `LOCK_TEXT`,
  and when the clock second differs the release would then refuse its own holder. Call `sycl_lock_take` directly
  with another text (ruling 9).
- The MoE test's `nocmp` case (:1400-1407) builds a `PATH` without `python3`. It runs `--score-arm`, which takes no
  lock; it must still pass unchanged. If it fails, the gate is running the lock helper in a mode that needs none.
- Tests call `/usr/bin/mkdir` or `mkdir -p` for their own directories. Where a case puts the shim first on `PATH`,
  only the gate under test sees it.
- A hook in this session blocks `grep` and `rg` as the first word of a command on repository files: use
  `cat FILE | grep -n ...`.
- `clang-format` does not apply to shell. Do not reformat lines you did not change; both scripts carry long lines
  on purpose.
- Other sessions take the real `/Apps/llama.cpp/GPU.lock`. Never name it in a test, and never run either gate
  without `--lock-dir`, `LLAMA_GPU_LOCK` or a selftest mode while developing.

**Not in this task, recorded here:** both gates still wait for `MemAvailable > 150 GB` before a run
(`scripts/sycl-moe-exec-gate.sh:1266-1271` and :1309, header :116-119; `scripts/sycl-qwen35-ppl-gate.sh:257-268`).
That half of the settle rule was retired by the ruling of 2026-11-12, and this host never reaches it, so neither
gate can start a device arm today. `scripts/sycl-qwen35-ppl-gate.sh:227` also passes `-ngl 99`, against the ruling
of 2026-10-17. Removing either changes what the gates run and needs a GPU check of its own; each gets a tracker
task. Until then the Qwen gate's run path has no stub test and no lost-lock check (ruling 7).

---

### Task 11: A scheduler-census parser, `scripts/sycl-sched-census.py`

**Track:** B
**Depends on:** None
**File scope:**
- Create: `scripts/sycl-sched-census.py`

**Description:** Turns a `GGML_SCHED_DEBUG=2` log into counts: per graph, how many splits each backend got and how
many nodes of each op ran on each backend. The Stage 3 thresholds for op-count overhead and CPU/GPU handoffs read
these numbers. Log lines from several threads interleave inside one physical line, so the parser scans the whole text
with `finditer`, never line by line.

**Acceptance Criteria:**
- [ ] `python3 scripts/sycl-sched-census.py --self-test` prints `self-test: PASS` and exits 0.
- [ ] `python3 scripts/sycl-sched-census.py LOG` prints, for the graph with the most nodes and for the last graph:
      node count, split count per backend, and a table of op x backend counts sorted by count.
- [ ] `--json` prints the same data as one JSON object.
- [ ] A log with no split lines exits 2 with `no scheduler splits found (was GGML_SCHED_DEBUG=2 set and -v passed?)`.

**Implementation Guide:**

1. **Test (RED)** — the self-test is in the script; write it first and run `python3 scripts/sycl-sched-census.py --self-test`
against a stub `parse()` that returns `[]`. Expected: `AssertionError`.

2. **Implement (GREEN):**

```python
#!/usr/bin/env python3
"""Count scheduler splits and ops per backend in a GGML_SCHED_DEBUG=2 log (llama-completion needs -v to print it)."""
import argparse
import collections
import json
import re
import sys

# ggml-backend.cpp prints "## SPLIT #<i>: <backend> # <n> inputs" and "node #<i> (<OP>): ...". Threads interleave
# inside one physical line, so match over the whole text in position order, never per line.
TOKEN_RE = re.compile(r"## SPLIT #(?P<split>\d+): (?P<backend>\S+) # \d+ inputs|node #\s*\d+ \(\s*(?P<op>[A-Z0-9_]+)\)")


def parse(text):
    """A list of graphs; each is {"splits": [backend, ...], "ops": Counter((backend, op))}."""
    graphs = []
    backend = None
    for m in TOKEN_RE.finditer(text):
        if m.group("split") is not None:
            if int(m.group("split")) == 0 or not graphs:
                graphs.append({"splits": [], "ops": collections.Counter()})
            backend = m.group("backend")
            graphs[-1]["splits"].append(backend)
        elif graphs and backend is not None:
            graphs[-1]["ops"][(backend, m.group("op"))] += 1
    return graphs


def summarize(graph):
    per_backend = collections.Counter(graph["splits"])
    return {
        "nodes": sum(graph["ops"].values()),
        "splits": len(graph["splits"]),
        "splits_by_backend": dict(per_backend),
        "ops": [{"backend": b, "op": op, "count": n}
                for (b, op), n in sorted(graph["ops"].items(), key=lambda kv: (-kv[1], kv[0]))],
    }


def render(title, s):
    lines = [f"{title}: {s['nodes']} nodes, {s['splits']} splits "
             f"({', '.join(f'{b} {n}' for b, n in sorted(s['splits_by_backend'].items()))})"]
    lines += [f"  {o['count']:6d}  {o['backend']:<8} {o['op']}" for o in s["ops"]]
    return "\n".join(lines)


def self_test():
    text = ("## SPLIT #0: SYCL0 # 1 inputs\nnode #  0 (   MUL_MAT): a\nno## SPLIT #1: CPU # 2 inputsde #  1 (     SCALE): b\n"
            "node #  2 (FLASH_ATTN_EXT): c\n## SPLIT #2: SYCL0 # 1 inputs\nnode #  3 (       ADD): d\n"
            "## SPLIT #0: CPU # 0 inputs\nnode #  0 (  GET_ROWS): e\n")
    graphs = parse(text)
    assert len(graphs) == 2, graphs
    first = summarize(graphs[0])
    assert first["nodes"] == 3 and first["splits"] == 3, first
    assert first["splits_by_backend"] == {"SYCL0": 2, "CPU": 1}, first
    assert {"backend": "CPU", "op": "FLASH_ATTN_EXT", "count": 1} in first["ops"], first
    assert summarize(graphs[1])["splits_by_backend"] == {"CPU": 1}
    assert parse("nothing here") == []
    print("self-test: PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", nargs="?")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.log:
        ap.error("a log file is required")
    with open(args.log, errors="replace") as fh:
        graphs = parse(fh.read())
    if not graphs:
        print("no scheduler splits found (was GGML_SCHED_DEBUG=2 set and -v passed?)", file=sys.stderr)
        return 2
    largest = summarize(max(graphs, key=lambda g: sum(g["ops"].values())))
    last = summarize(graphs[-1])
    if args.json:
        print(json.dumps({"graphs": len(graphs), "largest": largest, "last": last}, indent=1))
    else:
        print(f"{len(graphs)} graphs")
        print(render("largest graph", largest))
        print(render("last graph", last))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

In the self-test text the second node line is deliberately torn (`no## SPLIT #1 ... de #  1 (SCALE)`): the torn node
is lost, which is why the first graph has 3 nodes, not 4. Keep that case; it pins that a tear loses one node and does
not corrupt the split count.

Run: `python3 scripts/sycl-sched-census.py --self-test` — Expected: `self-test: PASS`.
Then, against real evidence (no GPU): `python3 scripts/sycl-sched-census.py docs/backend/data/inkling2/blockers-2026-11-21/b70-census2.err`
— Expected: a largest graph near 8,076 nodes and 282 splits (141 CPU, 141 SYCL), the lead's hand count of 2026-11-21.
A difference of more than 1 % means the regex is wrong, not the hand count: report it.

**Commit:** `git commit -m "scripts: a scheduler-census parser for GGML_SCHED_DEBUG=2 logs" -- scripts/sycl-sched-census.py`

**Gotchas:**
- Python file names use underscores in this repo, but the existing parsers in `scripts/` use dashes
  (`parse-sycl-kernel-profile.py`); follow the directory.
- The 2026-11-21 census came from measure graphs at load, not a decode graph. Task 12 produces the decode census.

---

### Task 12: Profile runs

**Track:** L (lead; GPU)
**Depends on:** Tasks 9, 10, 11
**File scope:**
- Create: `docs/backend/data/inkling2/profile-<sha>/` (every `.out`, `.err`, `.done`, `.kprof.json`, `.kprof.csv`)

**Description:** Sixteen runs, each a different configuration, each once: for each of `b70`, `b50`, `both` the phases
`bench`, `kprof-prompt`, `kprof-decode`, `e2e-decode`, `census` at `--ctx 8192`; plus `b70 kprof-prompt --ctx 32768`.
Before the first: `uptime`, `pgrep -af 'codescout|ninja|icpx|ffmpeg'`, the driver version
(`readlink /usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1`), and the free-VRAM line of the B70 startup log
(~32.6 GB when free). All four go into `docs/backend/data/inkling2/profile-<sha>/host.txt`.

**Acceptance Criteria:**
- [ ] Sixteen `.done` files with `rc=0` and `kernel_lines=0`; none with `shmem_after` above 100 G.
- [ ] Every `kprof-*` run has a non-empty `.kprof.json`. Every `census` run parses with Task 11's script.
- [ ] `host.txt` records load, builders, driver and free VRAM. A run with `builders` above 0 is marked invalid for
      throughput in `host.txt` and is not rerun (its profile shares are still usable).
- [ ] The directory is committed.

**Gotchas:**
- Run each in the background and wait for its `.done` file; never chain two with `&&` in one foreground command.
- A run that crashes invalidates later numbers on that card until the kernel log is clean. Stop the matrix; do not
  "finish the row".
- The load (~60) is permanent. These are absolute numbers taken under load: they describe shares and orientation, and
  must not be read as baselines for a later A/B (CLAUDE.md, "Hard-Won Rules").

**Commit:** `git add docs/backend/data/inkling2/profile-* && git commit -m "docs: Inkling-2-Mini profile runs on B70, B50 and both cards" -- docs/backend/data/inkling2`

---

### Task 13: The profile document, `docs/backend/inkling2-profile.md`

**Track:** C (implementer; no GPU, reads Task 12's files)
**Depends on:** Task 12
**File scope:**
- Create: `docs/backend/inkling2-profile.md`
- Modify: `CLAUDE.md` "Documentation" list (one line), `docs/backend/sycl-env-vars.md` only if a variable's documented
  behaviour was found wrong

**Description:** The measured answer to "where does the time go". One section per setup, each with: throughput (prompt
and decode t/s from `bench`), the top 15 kernels by device time for prompt and for decode
(`python3 scripts/parse-sycl-kernel-profile.py --top-kernels 15 <file>.kprof.json`), the host-time stage table from
the `[SYCL-E2E-TG-STAGE]` rows, and the scheduler census (`scripts/sycl-sched-census.py`). Then one cross-setup table
that evaluates every Stage 3 threshold with its number and the file it came from.

**Acceptance Criteria:**
- [ ] Every number in the document names the file under `docs/backend/data/inkling2/profile-<sha>/` it was read from.
- [ ] The threshold table has one row per Stage 3 candidate with: measured value, threshold, met or not met.
- [ ] The document states the tree sha, driver version, host load and that all figures were taken under load.
- [ ] Shares in each table sum to 100 % with an explicit "other" row; a table that double-counts is rejected in review.
- [ ] The CPU reference perf shares of 2026-11-21 are included as a separate, labelled table (32.3 % NVFP4 dot,
      ~29 % BF16 dense, ~10 % thread wait, ~10 % page cache), not merged with GPU shares.

**Gotchas:**
- Kernel-profile time is device time; the e2e profile is host time. Never add the two.
- `kprof-decode` covers 128 tokens plus a short prompt; subtract nothing and say so.
- Report throughput as prompt/decode tokens per second, the form `sycl-perf-baselines.md` uses.

**Commit:** `git commit -m "docs: Inkling-2-Mini profile on B70, B50 and both cards" -- docs/backend/inkling2-profile.md CLAUDE.md`

---

### Task 14: First Inkling rows in `docs/backend/sycl-perf-baselines.md`

**Track:** L (lead)
**Depends on:** Task 12
**File scope:**
- Modify: `docs/backend/sycl-perf-baselines.md` (a new dated section at the end)

**Acceptance Criteria:**
- [ ] One row per setup: PP512 / TG128 from the `bench` runs, tree sha, driver, load, builders.
- [ ] The section says in its first sentence that these are single runs under load and are orientation figures, not
      regression gates, until a paired A/B on a clean boot replaces them.

**Commit:** `git commit -m "docs: first Inkling-2-Mini orientation figures (single runs under load)" -- docs/backend/sycl-perf-baselines.md`

---

### Task 15: Measure the CPU expert rate for NVFP4

**Track:** L (lead; GPU)
**Depends on:** Task 9
**File scope:**
- Create: `docs/backend/data/inkling2/t15-cpu-expert-rate.txt`

**Description:** The planner refuses KV context room "without weighing" for a default context when a routed expert
type has no measured CPU rate, and prices it at a 40 GB/s fallback for a named context
(`ggml/src/ggml-sycl/kv-room-cost.hpp:128-145`). NVFP4 has no entry in `placement_cpu_expert_rate_measured`. The
catalog row of `GGML_SYCL_PLAN_CPU_EXPERT_GBPS` in `docs/backend/sycl-env-vars.md` records the method used for MXFP4
(ticket comment c-ncj4): decode ms per token with the room held, minus a control with the same experts on the device,
over the displaced bytes times the hit probability. Follow that method on the B70 with Inkling, one run per arm.

**Acceptance Criteria:**
- [ ] The file holds both arms' commands, their ms per token, the displaced bytes, `p_hit = 8 / 128`, and the rate in
      GB/s with the arithmetic shown.
- [ ] If the two arms differ by less than the B70's ~10 % single-run noise, the file says "not measurable this way"
      and Task 16 is closed without a table change.

**Gotchas:**
- This is an end-to-end rate, not the CPU kernel's throughput; do not substitute a `perf` figure.
- The unmeasured-type mask also names f32 and bf16. Find which tensors those are in the `[PLACEMENT]` debug lines
  before assuming they are experts (the F32 `.scale` tensors are 512 bytes each).

---

### Task 16: The NVFP4 row in the CPU expert rate table

**Track:** C
**Depends on:** Task 15 (and only if it produced a rate)
**File scope:**
- Modify: `ggml/src/ggml-sycl/kv-room-cost.hpp:39-55`
- Modify: `ggml/src/ggml-sycl/tests/test-kv-room-cost.cpp`
- Modify: `docs/backend/sycl-env-vars.md` (the `GGML_SYCL_PLAN_CPU_EXPERT_GBPS` row: host, driver, date, load, threads)

**Implementation Guide:**

1. **Test (RED)** — in `ggml/src/ggml-sycl/tests/test-kv-room-cost.cpp`, beside the existing rate checks (use the
file's own check macro):

```cpp
    {
        const placement_cpu_expert_rate r = placement_cpu_expert_rate_measured(GGML_TYPE_NVFP4);
        CHECK(r.gbps > 0.0 && r.source != nullptr && r.source[0] != '\0', "NVFP4 has no measured CPU expert rate");
        kv_room_expert_types types;
        types.add(GGML_TYPE_NVFP4, 1u << 30);
        CHECK(types.unmeasured_mask == 0, "NVFP4 still counts as unmeasured");
        CHECK(kv_room_expert_rate_for(types, 40.0, false, true).priced, "a default context is still not weighed");
    }
```

Run: `./scripts/sycl-build.sh test-kv-room-cost && ctest --test-dir build -R '^sycl-kv-room-cost$' --output-on-failure`
Expected: FAIL, `NVFP4 has no measured CPU expert rate`.

2. **Implement (GREEN)** — in `placement_cpu_expert_rate_measured`, before `default:`, with the rate and date taken
from `docs/backend/data/inkling2/t15-cpu-expert-rate.txt` (the two values in angle brackets are that file's result,
copied exactly):

```cpp
        case GGML_TYPE_NVFP4:
            return { <rate from t15, GB/s>, "inkling-2-mini <date from t15> (docs/backend/data/inkling2/t15-cpu-expert-rate.txt)" };
```

Run the same command. Expected: pass. Then `ctest --test-dir build -R '^test-sycl-kv-room-cost-source$' --output-on-failure`
and update its pinned table text if it lists the cases.

**Commit:** `git commit -m "sycl: a measured CPU expert rate for NVFP4 (Inkling-2-Mini on the B70)" -- ggml/src/ggml-sycl/kv-room-cost.hpp ggml/src/ggml-sycl/tests/test-kv-room-cost.cpp docs/backend/sycl-env-vars.md tests/test-sycl-kv-room-cost-source.py`

**Gotchas:**
- `placement_cpu_expert_rates_valid()` is a `static_assert`: an empty source string fails the build.
- This changes placement for every NVFP4 MoE model loaded without `-c`. The lead reruns the three Inkling gates once.

---

# Stage 3 — Optimize what the profile names

### Task 17: Write the Stage 3 tasks from the measured profile

**Track:** L (lead; no GPU)
**Depends on:** Tasks 13, 14, 16
**File scope:** this plan (replace the candidate table below with tasks); the tracker

**Description:** Stage 3 cannot be written to the Task Detail Standard today: the model does not run on a GPU yet, so
no hotspot is measured. The table below is the approved starting list with its thresholds. After Task 13 the lead
evaluates each row against the profile document, closes the rows whose threshold is not met (recording the number in
the row), and writes each remaining row as tasks with files, RED, GREEN, commands and an interleaved paired A/B as the
acceptance measurement. Hotspots the table did not predict are added in order of measured share. The user reviews the
rewritten Stage 3 before any of it starts.

| # | Candidate | Start only if the profile shows | Why it is on the list (2026-11-21 evidence) | First file to read |
|---|-----------|--------------------------------|---------------------------------------------|--------------------|
| S1 | Per-op dispatch overhead | host dispatch (e2e DISPATCH + GRAPH) >= 25 % of a decode token | 8,076 nodes per graph; 48 layer applications of many tiny ops (CONCAT 548, RMS_NORM 514, CONT 480, FILL 240) | `src/models/inkling2.cpp` (`clip`, `mix`, `convolve`, `control`) |
| S2 | CPU/GPU handoffs | more than 20 scheduler splits in a decode graph after Stage 1 | 282 splits in the load-time measure graph (SCALE 104, SET_ROWS 48, FLASH_ATTN 24, MUL_MAT_ID 8 on the CPU) | `scripts/sycl-sched-census.py` output; `ggml-sycl.cpp` supports-op for the ops left on the CPU |
| S3 | Relative-position bias gather | >= 15 % of prompt device time, or a compute buffer above 1 GiB at `-c 32768` | tokens x heads x n_kv F32, three copies: 48 GiB each at the training context | `src/models/inkling2.cpp` `build_layer` (`ggml_get_rows(table, rel_pos)`) |
| S4 | NVFP4 expert kernels | >= 30 % of device time in either phase | 32.3 % of CPU-reference time is `ggml_vec_dot_nvfp4_q8_0`; the device kernel is the AoS direct kernel with no SoA or DPAS variant | `ggml/src/ggml-sycl/mmvq.cpp` (`mmvq_submit_aos_id_impl<GGML_TYPE_NVFP4, ...>`) |
| S5 | BF16 dense matmuls | >= 20 % of device time in either phase | ~29 % of CPU-reference time; on the device they take the graph route and the kernel is not named in the trace | `[MUL-MAT-ROUTE]` lines of the census runs |
| S6 | Two-card split | `both` slower than `b70` alone in either phase | the two-card executor is a scheduler split with host bounce, no peer-to-peer path, and loses whole-graph replay | `docs/backend/compute-runtime.md`; the `both` census |

**Measured early (lead, 2026-11-22, B70 only, tree `fe79b7062`; Tasks 12 and 13 are not done).** The user
asked for the profile ahead of the plan's order. Two kernel-profiler loads and one event-mode experiment:
`docs/backend/data/inkling2/t10-kprof-b70-fe79b7062.txt` (tables, the two CSVs beside it) and
`docs/backend/data/inkling2/t17-evmode-ab-b70-fe79b7062.txt`. Device time is a lower bound: the dense BF16
`MUL_MAT` kernels have no profiler row and the four BF16 expert layers still run on the CPU (Task 8g).

| # | Verdict | Measured |
|---|---------|----------|
| S1 | **met** | A decoded token is 255 ms; 21.4 ms of it is device-timed kernel work (8%). The token is ~5980 device submissions: 2034 bin-broadcast kernels, 2026 bin-broadcast marker events, 713 memcpys, 406 norms, 381 oneDNN GEMMs, 88 NVFP4 expert mat-vecs, 48 attention. |
| S2 | not met | 9 scheduler splits, 4 on the CPU, after Tasks 8b, 8e, 8f and 8h (`t8-split-census-2026-11-22.txt`). Task 8g removes the 4. |
| S3 | open | Not separated in this profile. The table matmul is 48 of the 288 per-token GEMMs of row S8. The compute buffer at `-c 32768` is not measured. |
| S4 | **met** | Prompt: 8587 ms of 9609 ms of device time, and 50% of the 17178 ms wall (691 tokens). Decode: 12.7 ms of the 21.4 ms. The kernel costs 22 us per (token, expert) pair in both phases: a 512-token call is 4096 mat-vecs, with nothing shared between tokens that select the same expert. |
| S5 | cannot be judged | No device-time row exists for a dense BF16 `MUL_MAT` (495 dispatch entries per decoded token). The first task is the profiler label. Host time of the whole non-MoE matmul stage in decode is 781 ms over 24 passes (33 ms per pass). |
| S6 | open | Not measured. |

Hotspots the table did not predict, in order of measured share:

| # | Hotspot | Measured | What is known about the fix (reads, 2026-11-22) |
|---|---------|----------|--------------------------------------------------|
| S7 | Bin-broadcast marker events | 2026 empty submissions per decoded token (GPT-OSS has 72). With `GGML_SYCL_BINBCAST_EVENT_MODE=reuse` they are gone, the count output is unchanged, and decode is faster in all three comparisons taken (per-token time -14% in the profile pair; tg128 4.99 against 4.04 and 4.14 against 2.95 in the bench pairs). The host load varied between arms, so the size is not established. | The mode exists and is documented as carrying the same guarantee (`binbcast.cpp`, `docs/backend/sycl-env-vars.md`, "Binbcast completion event"). The task is the default: a clean ABBA, the Mistral and GPT-OSS gates on both cards, `test-unified-cache-unpin-event`, the docs. |
| S8 | A 3-D F32 `MUL_MAT` runs one oneDNN GEMM per batch element | Prompt: 199440 GEMM submissions for 691 tokens (288 per token), 4482 ms of host time in the non-MoE matmul stage, 26% of the wall. The nodes are `graph::mix` (two per call) and the relative-bias table (`src/models/inkling2.cpp`). | The loop is in `ggml_sycl_op_mul_mat` (`for i0 < ne13*ne12`), calling `DnnlGemmWrapper::row_gemm` with the batch counts pinned to 1; `DnnlGemmWrapper::gemm` already takes batch dimensions. For a 2-D `src0` (the bias table) the batch flattens into columns of one GEMM. No F32 batched route exists; the F16 one asserts F16 and non-weights. No wait on this path. |
| S9 | NVFP4 decode kernel geometry | 177 us and 112 us per 8-pair call. Not a hotspot until dispatch falls: 12.7 ms of a 255 ms token. | A read, not a measurement: a 2304-wide row is 36 blocks against 16 per sub-group pass (75% lane use; 56% for 1152), and the 4-way unrolled loop never engages at 36 or 18 blocks (`mul_mat_vec_q_id`, `mmvq.cpp`). |

For S4, the reads say: the grouped prompt executor that exists (`try_pp_onednn_f16_batched`) excludes NVFP4 on
purpose, because it converts the weights to F16; a grouped NVFP4 kernel is a new kernel on the loaded AOS layout.
The mantissa decodes to int8 through the table the MXFP4 DPAS kernels use, the activation is already quantized to
Q8_1 once per token row, and the per-expert token lists can come from the host counting sort the MXFP4 path has
or from the device histogram in `moe-sort.hpp`. The open design point is the scale: NVFP4 has one per 16
elements and a DPAS tile spans 32. The closest template, `mxfp4-stored-gemm.cpp`, is not wired into dispatch.

**After Task 8i (2026-11-23).** Row S1 moved without a Stage 3 task: a classification fix put 40 scale
tensors on the card, replay took 11336 of the split's 11469 nodes, and decode went from about 4.2 to about
11 t/s on the B70. The decode profile above is therefore stale: every decode row (S1, S7, S9, the decode
half of S4) is re-measured on the merged tree before any decode task is written. The prompt rows (S4's
prompt half, S8) are untouched: pp512 did not move.

**After Task 8g (2026-11-23), measured on the merged code (`acdfc762c`, B70).** Three profiled loads of 48
decoded tokens: `docs/backend/data/inkling2/t8g-lead-runs-acdfc762c.txt`, section C, and the CSVs
`t8i-kprof-tg-b70-1f2dc2606.csv`, `t8g-kprof-tg-b70-acdfc762c.csv`, `t8g-kprof-nograph-b70-acdfc762c.csv`.

| # | Verdict now | Measured |
|---|-------------|----------|
| S1 | **closed for decode** | A decoded token is 65 ms in the bench (15.3 t/s) and 73 ms under the profiler, from 255 ms. With replay off the same token is 267 ms and 6948 device submissions; with replay 737 of them are dispatched directly. Replay removes about 200 ms of per-submission host time. |
| S2 | **met** | 1 scheduler split, none on the CPU. |
| S7 | **closed, no task** | 131 marker events per token with replay (2020 without), 0.07 ms. Not a hotspot once replay engages. The `reuse` mode stays opt-in; its ABBA is no longer owed for speed. |
| S9 | **the largest known item** | The NVFP4 expert kernel: 88 calls, 182 us each, 16.0 ms of device time per token in all three loads. That is a quarter of the 65 ms token. |
| S5 | **the first decode task** | Device-timed kernel work is 26 ms per token with every kernel dispatched and timed. About 40 ms of the 65 ms token has no row. The dense BF16 `MUL_MAT` (495 entries per token) still has no device-time label: `mulmat.dispatch.entry` counts 977 entries per token at zero device time. Until it has one, the 40 ms cannot be split between that kernel and replay's own cost. |
| S4 (decode half) | folded into S9 | The same kernel; the prompt half stands as written. |

BF16 experts on the card cost 1.1 ms per token (8 calls, 142 us each). pp512 moved with this task as well (47.5
against 42.2): the prompt's BF16 experts left the CPU too. The prompt rows S4 and S8 are not re-measured; their
shares of a 691-token prompt are from `fe79b7062`.

Order for decode, replacing the decode part of the proposal below: the S5 label first (a measurement: one load
tells whether the 40 ms is kernel time or replay overhead), then S9 or the dense kernel, whichever the label
names as larger.

Proposed order (the user reviews it before any of it starts): Tasks 8g and 8i first, because they are running
and they decide whether graph replay engages at all (S1); then S7 (the smallest change); S8 (a contained change
for a quarter of the prompt); S4 as a grouped prompt kernel (half of the prompt, the largest piece of work); the
S5 profiler label; S9 and the rest of S1 only after a new profile, because replay changes what a token costs.

**First Stage 3 measurement (lead, 2026-11-23, B70, tree `242753162` = master `b3e761180` plus the
`mulmat.bf16_native` profiler row).** The user asked to continue with the optimization. Evidence:
`docs/backend/data/inkling2/s5-profile-b70-242753162.txt` and the two kprof CSVs beside it.

| # | Verdict | Measured |
|---|---------|----------|
| S5 | **closed, not a candidate** | 641 dense BF16 launches per token, 10.4 ms of device time, mean 16 us. A 2304x3072 weight (14.2 MB) takes 31.3 us, about 450 GB/s; the output head (926 MB) takes 1557 us, about 595 GB/s. The kernel is at the card's memory bandwidth. The lead's guess that launch count was the cost was wrong. |
| S9 | open, second | The NVFP4 expert kernel is 16.2 ms per token (88 launches of 184 us), the largest single device item. |
| S10 | **new, first** | Device time is about 36.5 ms of a 65 ms token. The submitting thread spends 52.3 ms per token inside the 96 `MUL_MAT_ID` nodes (545 us each) for 17.4 ms of kernel time. Task 18. |

Order for decode now: Task 18 (the host wait), then a new profile, then S9. A token bounded by device time would
be about 36 to 40 ms; that is an estimate until Task 18 is measured.

**Acceptance Criteria:**
- [ ] Every row is either closed with its measured number or expanded into tasks that meet the Task Detail Standard.
- [ ] Every Stage 3 task's acceptance is an interleaved paired A/B (ABBA order) plus the three Inkling gates, the
      Mistral and GPT-OSS gates on both cards, and no regression against `docs/backend/sycl-perf-baselines.md`.
- [ ] No task changes placement policy to make a kernel's layout fit; no task adds a second source for a fact the
      loaded operand already carries.
- [ ] The user has approved the rewritten Stage 3.

### Task 18: An all-resident NVFP4 `MUL_MAT_ID` decode node submits without a host wait (written 2026-11-23)

**Track:** S3-decode. **Depends on:** Task 8c (merged), the `mulmat.bf16_native` profiler row (`task/inkling2-s5`).
**Found by:** the first Stage 3 measurement (`docs/backend/data/inkling2/s5-profile-b70-242753162.txt`). On the
B70 a decoded token is 65 ms in a bench and about 72 ms profiled. Its kernels need about 36.5 ms of device time.
The submitting thread spends 52.3 ms per token inside the 96 `MUL_MAT_ID` nodes, 545 us each, and their kernels
need 17.4 ms. GPT-OSS on the same card (72 `MUL_MAT_ID` per token, MXFP4) decodes a token in about 19 ms.

**Description (traced by an explorer in `242753162`, read not run; line numbers move, find each site by name):**
- A decode node with NVFP4 experts is refused by the cached-table direct route (the block in
  `ggml_sycl_mul_mat_id` that ends in `mmvq_moe_batched_dispatch`) because `dedicated_decode_route`
  (`moe-decode-hostpath.hpp`) is set for MXFP4, Q1_0 and NVFP4. The event-chained route refuses it for the same
  reason. It then runs the admitted route of Task 8b and 8c.
- On that route the only blocking wait is `ggml_sycl_copy_ids_to_host` for the layer's ids (a synchronous copy:
  `mem_copy` then `wait_and_throw`), once per layer through `g_moe_layer_ids_cache`, which is cleared at every
  graph boundary. On an in-order queue that wait drains everything submitted before it.
- The host uses the ids for the resolved batch (`ggml_sycl_build_moe_resolved_batch`), the card-or-host split,
  the host leg's preparation and the table upload. Per node it also takes a workspace slot (two slots, freed only
  in the terminal host task), mints an execution snapshot and submits one host task.
- When every expert of the tensor is PRIMARY on the context's device none of that needs the ids on the host: a
  full per-tensor pointer table and a range check on the device answer all of it.
- `[MOE-DECODE-CANONICAL]` prints `published=0` on every decode node of the measured run: the per-node canonical
  publish does not republish and the table is not re-uploaded per node (checked in the run's log and its
  memcpy rows).
- The BF16 route (`ggml_sycl_mul_mat_id_bf16_direct`) already has no host wait: it uses the cached full-local
  table, the ids on the device, and retains the table's dispatch bundle until the kernel's event.
- `mmvq_moe_batched_dispatch` already reaches `mmvq_submit_q1_nvfp4_aos_id` (`mmvq.cpp`), the kernel the admitted
  route runs. The decode-direct table is `ggml_sycl_moe_decode_direct_table`, stamped by replan epoch, storage
  generation and selected rows (`moe_decode_direct_stamp`).

**Ruling (lead, 2026-11-23):** placement decides the route. A decode node whose tensor has every expert PRIMARY
on the context's device, in AOS, submits its kernel with the ids read on the device from a full per-tensor
pointer table, with no host copy of the ids, no resolved batch, no workspace slot and no host task. A tensor with
any host or secondary expert keeps the admitted route of Task 8c unchanged.
- One predicate decides it, asked by the route and by nothing else's copy of the rule. It is answered from the
  plan and the table, not from the ids.
- The kernel is the loaded layout's kernel that exists (`mmvq_submit_q1_nvfp4_aos_id` or the admitted one):
  nothing is converted or re-staged. If the route needs the checked-slot form (a null slot or an id out of range
  writes NaN rows, an id below zero writes zero), it uses that form; an unchecked read of a slot is not allowed.
- Lifetime: the node retains the table's dispatch bundle (the table's allocation and its expert leases) and the
  ids' storage until the kernel's event, the way `ggml_sycl_mul_mat_id_bf16_direct` does
  (`ggml_sycl_snapshot_moe_ptr_table_dispatch_bundle`, `retain_handles_until_event`). No persistent lease is
  relied on without that retain.
- No new host wait, no new abort, no new allocation outside the unified cache.
- Q1_0 follows NVFP4 only if it is the same code path with no extra work; otherwise it stays as it is and the
  hand-back says so. The prompt path is not this task.
- Graph replay: the node still runs eagerly between replayed segments. Recording it into a segment is a later
  task; say in the hand-back what stops it.

**Checkpoint before any GREEN code (report to the lead, then wait):**
1. What the activation needs on the cached-table route for NVFP4 (the Q8_1 quantized activation and where its
   buffer comes from), and whether `mmvq_moe_batched_dispatch` already provides it without a workspace slot.
2. Whether the decode-direct table holds every expert of an all-resident tensor or only the selected rows, what
   its stamp invalidates on, and what the node must retain.
3. The predicate: its exact inputs, and why it cannot say yes for a tensor with a host expert (the B50).
4. What the 545 us per node is made of after the ids wait is gone: name every remaining per-node host cost on the
   new route (plan walks, vector builds, barriers, logs) and which of them this task removes.
5. The device test you will extend and the RED you will write first.

**Acceptance Criteria:**
- [x] On the B70 a decode node with NVFP4 experts reaches the kernel with no `ggml_sycl_copy_ids_to_host`, no
      `ggml_sycl_build_moe_resolved_batch`, no workspace admission and no host task: pinned by a source contract
      with mutants, and shown by a route log line that names the route.
- [x] A tensor with a host expert takes the admitted route as before: the admitted device test and the mixed
      fixture pass unchanged on both cards.
- [x] A device test drives the new route through the production entry with a bad id and a null slot.
- [x] Lead runs: the Inkling gate on the B70, the B50 alone and both cards; the Mistral and GPT-OSS gates;
      `test-backend-ops -o MUL_MAT_ID` on each card; one ABBA on the B70 against the tree before the task; one
      host-stage profile that shows the `moe` stage's host time per node.
- [x] Full build, the two source-contract sweeps with only the known eight red, the inventory regenerated.

**Done (lead, 2026-11-24; branch `task/inkling2-t18` at `3de6793db`; evidence
`docs/backend/data/inkling2/t18-lead-runs-48390d4bb.txt`, `t18-lead-runs-8825673f7.txt` and
`t18-lead-runs-4d8598234.txt`; the lead's rulings after the checkpoint and after the first review are in
`t18-lead-rulings.md` beside them).**
- *What was built.* `ggml_sycl_mul_mat_id_nvfp4_resident_decode`: a decode node whose NVFP4 experts the plan puts
  all on this card at AOS runs from the full-local expert table and the ids where they are. The input is quantized
  into a Q8_1 slice of the SCRATCH zone, the checked MMVQ-ID kernel writes dst, and the kernel's event becomes
  dst's ready event. No host read of the ids, no resolved batch, no workspace, no host task, no host wait. Every
  other shape declines to the admitted route with a reason logged once (`GGML_SYCL_MOE_ROUTE_LOG=1`). Q1_0 stays
  on the admitted route. A bad id costs its own row (NaN for an id past the table or a null slot, zero for an id
  below zero), not the node.
- *Measured, B70, driver 26.44, no builder alive, pp512 / tg128 in t/s.* Interleaved, in run order: before
  47.56 / 14.62, after 47.19 / 21.17, after 47.24 / 21.14, before 47.53 / 14.70 (`8825673f7`). The first round's
  pair read 47.29 / 14.87, 47.41 / 21.02, 47.26 / 21.09, 47.18 / 14.77 (`48390d4bb`), and one load of `4d8598234`
  read 47.57 / 21.04. Decode +44%, prompt unchanged. The `moe` stage costs 107 us of host time per `MUL_MAT_ID`
  node; it was 545 us.
- *Unchanged elsewhere.* Mistral on the B70 and GPT-OSS on the B50 do not move in an interleaved pair each (the
  retained-handle publication changed for every route). The Inkling gate passes on the B70, the B50 alone and both
  cards. `test-backend-ops -o MUL_MAT_ID` changes no case on either card. The plan lines of Mistral and GPT-OSS
  differ only in the driver's free-memory reading and in measured times.
- *Reviews.* Spec review passed. The first quality review failed on a lifetime window: on four failure paths (a
  submit, a profiler record or a publication that throws, a refusal after the quantize) the handles could be
  released under submitted work. The route now holds them in one object that drains the stream before it lets
  them go on any exit that did not publish, and a drain that itself fails parks them in the store's failed-wait
  list. Publication takes the vector by reference and leaves it whole when it throws
  (`retain_handles_until_event_or_keep`). Two later rounds were minors.
- *Three mistakes in the rounds, kept as a record.* The first fix reserved the retained-handle vectors to an exact
  size on every call, which is quadratic over the nodes of a graph; the lead found it by reading the diff before
  the device runs, and the round-1 pair could not have shown it. A "publish already failed" stamp also recorded a
  transient upload failure and would have made it permanent for the BF16 route. A reviewer's claim that a snapshot
  without de-duplication takes a reference per expert more was passed on by the lead as a ruling without a read.
  It is wrong: a handle's identity includes its slice offset, so every expert lease is kept either way, and the
  one handle taken twice is the table's own.
- *Not exercised on a device.* The failure paths (a throwing submit, a failed drain) run only when the runtime
  throws. Their evidence is the source contract's pins and mutants and the reviews.
- *Merged (`8af32c220`, evidence `docs/backend/data/inkling2/t18-merged-8af32c220.txt`).* The final head's sweeps
  fail the known eight and no other. The merged build passes the Inkling gate and reads 47.45 / 21.22.
- *The next decode target is the NVFP4 expert kernel (row S9), with a measured bound.* At the decode shape the
  kernel takes 179.4 us for the 2304 x 2304 experts and 113.8 us for the 1152 x 2304 ones, 12.9 ms per token for
  the 88 calls. The figure of 16.2 ms this plan carried divided a total that included the prompt's calls. The BF16
  expert kernel on the same card reads 3.6 times the bytes for the same weights in less time (151.3 and 76.0 us,
  about 560 GB/s on both shapes), so the NVFP4 kernel is bound by its arithmetic, not by memory: at that read rate
  its 88 calls would cost 2.8 ms.

### Task 19: The NVFP4 dot product decodes its codes and its scale without the emulated permute (written 2026-11-24)

**Track:** S3-decode (row S9). **Depends on:** Task 18 (merged, `8af32c220`).
**Found by:** a read-only trace of the kernel on `d538f7c74` (explorer, 2026-11-24) against the merged tree's
profile (`docs/backend/data/inkling2/t18-merged-8af32c220.txt`).

**Description (read, not run; line numbers move, find each site by name):**
- A decode call launches `mul_mat_vec_q_id` (`mmvq.cpp`) with one 32-lane sub-group per (expert, row) pair. Each
  lane calls `vec_dot_nvfp4_q8_1` (`vecdotq.hpp`), which decodes four ints of E2M1 codes with
  `get_int_from_table_16(..., kvalues_mxfp4)` and two UE4M3 scales with `ggml_sycl_ue4m3_to_fp32` (`common.hpp`).
- `get_int_from_table_16` is six `dpct::byte_level_permute` calls, each emulated with 64-bit shifts. The comment
  above `mxfp4_codes_to_int8` in `vecdotq.hpp` records that this made the MXFP4 mat-vec compute-bound on Intel
  GPUs; `vec_dot_mxfp4_q8_1` was moved to the arithmetic decode `get_int_from_mxfp4`. NVFP4 uses the same code
  table and was not moved.
- `ggml_sycl_ue4m3_to_fp32` has three compares and a `sycl::ldexp` per scale; NVFP4 has a scale per 16 elements,
  twice MXFP4's rate. MXFP4's scale is built from bits (`sycl_e8m0_to_fp32_half`).
- Both rewrites below return the same bits as the code they replace. Checked on the host in Python on 2026-11-24:
  the arithmetic decode against the table for all 65536 combinations of four codes, the scale for all 256 bytes.
  A host check is not the device: the task commits both checks as tests and the lead's device runs decide.
- The same functor serves the prompt's NVFP4 expert calls and the dense NVFP4 mat-vec. `ggml_sycl_ue4m3_to_fp32`
  is also called from `convert.cpp`, `cpy.hpp` and `dequantize.hpp`.
- Not in this task: the launch geometry (36 and 18 blocks against 16 per sub-group pass, 75% and 56% lane use,
  and a 4-way unroll that needs 64 blocks), `dpct::dp4a`, an f32-activation path. Each is a later task that this
  task's measurement orders.

**File scope:**
- Modify: `ggml/src/ggml-sycl/vecdotq.hpp` (`vec_dot_nvfp4_q8_1`), `ggml/src/ggml-sycl/common.hpp`
  (`ggml_sycl_ue4m3_to_fp32`).
- Test: one new host-only test of the two equivalences, and its registration.

**Checkpoint before any GREEN code (report to the lead, then wait):**
1. Every call site of `get_int_from_table_16` with `kvalues_mxfp4` that an NVFP4 tensor can reach (the functor,
   and any NVFP4 arm in `mmvq.cpp`), and which of them this task changes.
2. How a host-only test in this tree compiles a header that uses `sycl::int2` and `__dpct_inline__` and runs with
   no device: name the existing test you copy the pattern from, its registration and its labels.
3. The RED you will write first for each of the two commits.

**Implementation, two commits in this order, each RED then GREEN:**

1. *The codes.* In `vec_dot_nvfp4_q8_1` replace both `get_int_from_table_16(get_int_b4(bq4->qs, iqsN),
   kvalues_mxfp4)` with `get_int_from_mxfp4(get_int_b4(bq4->qs, iqsN))`. The test compares
   `get_int_from_mxfp4(x)` with `get_int_from_table_16(x, kvalues_mxfp4)` for every `x` whose four bytes each
   take all 256 values with the other three at 0x00, 0xff and one mixed pattern, and for the 65536 combinations
   of four low-nibble codes with a fixed high nibble.
2. *The scale.* `ggml_sycl_ue4m3_to_fp32` becomes:

```cpp
static __dpct_inline__ float ggml_sycl_ue4m3_to_fp32(uint8_t x) {
    // exp > 0: (1 + man/8) * 2^(exp - 8), written as its bits. exp == 0: man * 2^-10. 0x7f and 0xff read as 0.
    const uint32_t exp     = (x >> 3) & 0xfu;
    const uint32_t man     = x & 0x7u;
    const uint32_t bits    = ((exp + 119u) << 23) | (man << 20);
    float          normal;
    memcpy(&normal, &bits, sizeof(float));
    const float small  = (float) man * 0x1p-10f;
    const float value  = exp == 0 ? small : normal;
    return (x & 0x7fu) == 0x7fu ? 0.0f : value;
}
```

   The test keeps the replaced body as a local reference function and compares the bits of both for all 256
   bytes. Keep the reference in the test, not in the header.

**Acceptance Criteria:**
- [x] *Amended (lead, 2026-11-24): an equivalence test cannot fail first, because both rewrites return the same
      bits by design.* The source contract `test-sycl-nvfp4-decode-source` fails before each GREEN commit for the
      reason it names and passes after, and the first contract sweep selects it. The host test
      `test-sycl-nvfp4-decode-host` is a guard that passes before and after, run by name in the hand-back.
- [x] Full build; the two source-contract sweeps with only the known eight red; inventory check 0.
- [x] Lead runs, each once, after each of the two commits: the kernel profiler row
      `mulmat.mmvq.id_aos_nvfp4` at both decode shapes against 179.4 us and 113.8 us; one ABBA on the B70 against
      the merged tree.
- [x] Lead runs, once, on the final head: `sycl-q1-nvfp4-admitted-device` on both cards and
      `sycl-q1-nvfp4-adapter-device`; `test-backend-ops -o MUL_MAT_ID` and `-o MUL_MAT` on each card with no case
      changing status; the Inkling gate on the B70, the B50 alone and both cards; one fixed-seed 64-token
      completion whose text equals the merged tree's.
- [x] *Changed on purpose (lead, 2026-11-24).* The rule was: a commit whose profiler row moves by less than 3% at
      both shapes is not merged. The scale commit moved it by 2.3% and 1.8% and is merged. The rule now reads: such
      a commit is not merged if it adds code or complexity to the kernel; one that adds none is kept and recorded
      as neutral. Reason in the record below.

**Gotchas:**
- `vecdotq.hpp` and `common.hpp` are included by the device kernels: a full build, not a named target, before the
  hand-back. Take no build while a lead bench runs (the lead says when).
- The codes' sign: code 8 is minus zero and must decode to 0; the arithmetic decode already does.
- Do not change `get_int_from_table_16`, `kvalues_mxfp4`, the MXFP4 functors or `mul_mat_vec_q_id`.
- Never `clang-format-19 -i`; check with `git-clang-format-19 --diff <base>` on the touched files.

**Commits:** `sycl: the NVFP4 dot product decodes its codes arithmetically` and
`sycl: the UE4M3 scale is built from its bits`, each preceded by its `tests:` RED commit, path-scoped.

**Done (lead, 2026-11-24; branch `task/inkling2-t19` at `fdcba0872`; evidence
`docs/backend/data/inkling2/t19-lead-runs-cb9b34792.txt`; the lead's rulings are in `t19-lead-rulings.md` beside
it).**
- *What was built.* `vec_dot_nvfp4_q8_1` decodes its two code ints with `get_int_from_mxfp4`, the arithmetic decode
  the MXFP4 functor already used, where it had `get_int_from_table_16` (six emulated byte permutes per int).
  `ggml_sycl_ue4m3_to_fp32` writes the float's exponent and mantissa fields where it had three compares, a branch
  and `sycl::ldexp`. Both return the same bits as before for every input.
- *Measured, B70, driver 26.44, no builder alive.* The kernel row `mulmat.mmvq.id_aos_nvfp4` per launch at the two
  decode shapes: 179.4 and 113.8 us before, 75.2 and 51.2 us after the codes, 73.5 and 50.3 us after the scale. The
  prompt shape (112 pairs) went from 2484 and 1554 us to 884 and 588 us. The BF16 expert row is equal to 0.2 us in
  all three profiles. Interleaved bench on the final device-run head, pp512 / tg128 in t/s, in run order: before
  47.36 / 21.20, after 76.71 / 25.38, after 77.65 / 25.45, before 47.22 / 21.20. The pair after the codes alone
  read 47.68 / 21.21, 76.75 / 25.26, 76.34 / 25.20, 47.11 / 21.21. Prompt +63%, decode +20%.
- *Unchanged elsewhere, final head `cb9b34792` (the later commits change tests only).* The admitted device test
  passes on both cards and the adapter device test on the B70. `test-backend-ops -o MUL_MAT_ID`, `-o MUL_MAT`,
  `-o CPY` and `-o GET_ROWS` change no case on either card against the before-change census. The Inkling gate
  passes on the B70, the B50 alone and both cards. A fixed-seed 64-token completion on the B70 is byte-equal to the
  merged tree's.
- *The 3% rule, changed on purpose.* The scale commit is under the bar and stays. The rule was written to keep
  complexity that does not pay out of the kernel. This body adds none: it removes a branch and a library call and
  has the form of the E8M0 helper beside it. Taking it out would be a revert, a rebuild and a second device set for
  no gain. It is recorded as neutral; the gain of this task is the code decode.
- *Reviews.* The first spec review passed the production code and failed the guard test: its high-nibble sweep
  multiplied by `0x11111111` where `0x01010101` was meant, so only the high-nibble-zero case ran all 65536
  combinations (16 at worst) while the comment and the commit message claimed all sixteen. The generator now
  checks each input it makes. The quality review passed with minors: the source contract had pinned spellings and
  now pins the form only (no table decode, no `ldexp`, no branch, the value read from its bits), with values left
  to the host test; the host test's header says why its sweeps stand for every input and why the fast float
  model cannot change a result. The reviewer compared the two code decodes on all 2^32 inputs in a host model:
  no mismatch. A re-review found two more in the contract (a `sizeof(float)` spelling still pinned; a direct
  `kvalues_mxfp4` read in the functor not refused), fixed in a Python-only commit, and the last re-review passed.
  Its one note, that a `memcpy` with source and destination swapped would pass the contract, is not taken: that
  is a value error and the host test's 256-byte comparison catches it.
- *A lead mistake, kept as a record.* The task text asked for an equivalence test as the failing test of each
  commit. The implementer's checkpoint caught that it cannot fail. A later round then had the contract pin the
  helper's select by its spelling, at a reviewer's request passed on by the lead, and the next review had it taken
  out again: a source contract pins the form a change must keep, a value belongs to a test that computes it.
- *What `test-backend-ops` does not cover here.* On this backend it runs no NVFP4 case for `MUL_MAT` or
  `GET_ROWS` (all "not supported") and three for `CPY`. The cover for the changed functor is the `MUL_MAT_ID`
  census, the two device tests and the text comparison.
- *Merged (`4966f1473`, evidence `docs/backend/data/inkling2/t19-merged-4966f1473.txt`).* The merged build passes
  the Inkling gate on the B70 and one bench load reads 77.70 / 25.26.
- *Where a prompt token goes now (691 tokens, 9.6 s, 72 t/s under the stage profiler).* Two items carry it.
  The non-MoE matmul stage holds the submitting thread for 3.8 s while its kernels run for 1.1 s: the rest is
  199,440 oneDNN GEMM submissions at 19 us of host time each (row S8, one GEMM per batch element of a 3-D F32
  `MUL_MAT`). The NVFP4 expert kernel is 3.1 s of device time, 6.4 us per (token, expert) pair where it was 22 us
  before this task; the BF16 expert kernel is 0.6 s. Attention is 0.4 s.
- *Where a decoded token goes now (39.6 ms in the bench).* Directly dispatched kernels are 11.9 ms of device time,
  6.8 ms of it the NVFP4 expert kernel. The 96 `MUL_MAT_ID` nodes cost 87 us of host time each, 8.3 ms. The stage
  host times nest (they sum to more than the profiler's wall), so they rank and do not add.
- *Order from here.* Prompt first, by share: row S8 (39% of the prompt, a contained change by the earlier read),
  then the NVFP4 prompt kernel (33%; whether grouping tokens per expert pays is not known, because the decode
  shape shows this kernel bound by arithmetic and not by memory). Decode: the per-node host cost, then the
  kernel's lane geometry.

### Task 20: A batched F32 `MUL_MAT` is one oneDNN matmul, not one per batch element (written 2026-11-24)

**Track:** S3-prompt (row S8). **Depends on:** Task 19 (merged, `4966f1473`).
**Found by:** the merged tree's prompt profile (`docs/backend/data/inkling2/t19-merged-4966f1473.txt`) and a
read-only trace of the path on `05569a4f4` (explorer, 2026-11-24).

**Description (read, not run; line numbers move, find each site by name):**
- Inkling builds three kinds of F32 x F32 `MUL_MAT` whose batch dimension is the token count T, all on
  activations, none on a weight:
  - `graph::mix` (`src/models/inkling2.cpp`), two per call: `scores = mul_mat(states, queries)` with
    `states` [n_embd, nb+1, T] and `queries` [n_embd, nq, T], and `mul_mat(cont(transpose(states)), scores)`
    with [nb+1, n_embd, T] and [nb+1, nq, T]. Both operands carry the batch.
  - the relative-position bias table: `mul_mat(pad(attn_rel_bias), Rcur)` with a 2-D src0 [n_rel, n_extent+1]
    and `Rcur` [n_rel, n_head, T]. src0 is broadcast over the batch.
- An F32 src0 reaches the generic loop in `ggml_sycl_op_mul_mat` (`ggml-sycl.cpp`):
  `for (i0 = 0; i0 < ne13 * ne12; ++i0)`, one call of `ggml_sycl_op_mul_mat_sycl` per plane, whose F32 arm calls
  `DnnlGemmWrapper::row_gemm` (`gemm.hpp`), which is `gemm(...)` with both batch counts 1.
- Each `gemm()` call takes the queue's exec mutex, builds a primitive key and three memory descriptors, looks the
  primitive up under a global mutex, constructs three `dnnl::memory` objects, fetches the scratchpad, builds an
  argument map and a profiler record, and executes. Measured: 19 us of host time per call, 199,440 calls for a
  691-token prompt, 3.8 s of a 9.6 s prompt, for 0.44 s of device time.
- `DnnlGemmWrapper::gemm` already takes `batches_a` and `batches_b` and builds 3-D descriptors
  ({batches, m, k}, {batches, k, n}, {max, m, n}); a batch of 1 on either side broadcasts. The F16 batched route
  (`ggml_sycl_mul_mat_batched_sycl`, predicate `ggml_sycl_mul_mat_f16_route_of` in `nonfa-stage.hpp`) calls it
  that way. It refuses F32 src0 only by its type check. No F32 batched route exists.
- The mapping the loop uses, to keep: `gemm(a = src0, b = src1)`, m = ne01, n = ne11, k = ne10, A strides
  {1, k, k*m}, B strides {1, k, n*k}, `ldc = ne0`; dst[n][m] = sum over k of src0[m][k] * src1[n][k]. C's batch
  stride is fixed at `ldc * n`, so dst must be dense across planes.
- `gemm()` labels every call `mulmat.onednn_gemm.unbatched`, batched or not.
- Decode has T = 1: these nodes have batch 1 there and are not this task's.

**File scope:**
- Modify: `ggml/src/ggml-sycl/ggml-sycl.cpp` (the route and its dispatch in `ggml_sycl_mul_mat`),
  `ggml/src/ggml-sycl/nonfa-stage.hpp` or a new small header beside it (the predicate), `ggml/src/ggml-sycl/gemm.hpp`
  (the profiler label only).
- Create: a host test of the predicate, a device test of the route, a source contract; their registrations.

**Checkpoint before any GREEN code (report to the lead, then wait):**
1. Confirm or correct each line of the description against the code, with file:line.
2. How the F16 batched route resolves its operand pointers and their owners, what it does with the event `gemm()`
   returns, and what orders a later reader of dst after the GEMM. State what the F32 route must do to be at least
   as safe: which `mem_handle`s exist for src0, src1 and dst on this path, and whether anything must be retained
   until the event. Is the queue in-order, and where is that established?
3. The primitive cache: is it bounded, and what does a miss cost? The batched key contains T. A server sees many
   prompt lengths. Read the installed oneDNN headers and documentation (not memory) for whether a GPU matmul
   primitive can be created with a runtime batch dimension (`DNNL_RUNTIME_DIM_VAL`) and whether this build's
   engine supports it. Report what you find; do not adopt runtime dimensions without the lead's ruling.
4. Graph recording: is a prompt graph recorded or replayed at all, and does the scratchpad pre-sizing before a
   recording read the primitive cache in a way a new batched key changes?
5. Whether `Rcur` (the output of `clip`) and the two `mix` operands are contiguous at dispatch, by reading the
   graph code, and which checks the predicate needs so that a non-dense operand declines.
6. Which `test-backend-ops` `MUL_MAT` cases (F32 x F32, batch > 1) the predicate would take, by reading the case
   list, and which it declines.

**Design (the lead's, open to correction at the checkpoint):**
- A predicate `ggml_sycl_mul_mat_f32_batched_route_of(env)` in the form of the F16 one: a pure function over a
  small struct, testable on the host. It takes a node only when all hold: src0, src1 and dst are F32; the batch
  `ne12 * ne13` is above 1; `ne02 * ne03` equals it or equals 1; no operand is a weight; no operand is
  transposed or permuted; all three are contiguous; the node is not split across devices and its operands are in
  this device's memory. Everything else declines to the loop that exists. A decline is not a refusal: no throw,
  no failed graph, no log above debug.
- The route submits one `DnnlGemmWrapper::gemm` with the batch counts and the mapping above. If `gemm()` declines,
  the node falls through to the existing loop (the F16 route's decline behaviour is the model; state it).
- No allocation, no copy, no conversion, no host wait, no host read of an operand. Operands stay where they are.
- `gemm()` labels a call with a batch above 1 `mulmat.onednn_gemm.batched`. The F16 batched route's calls move to
  that row with it; adapt the source test that pins the label.

**Implementation, each RED then GREEN:**
1. `tests:` the host test of the predicate (every accept and decline condition, one case each, and the three
   Inkling shapes by their dimensions) and the source contract (the route is consulted before the orchestrator
   and calls `gemm` once with batch counts; the label). Both fail first.
   `sycl:` the predicate, the route, the label.
2. `tests:` a device test, labels including `device`, run by the lead only: for each of the three Inkling shapes
   at T = 1, 2, 179 and 512, and for a 2-D src0 with a batch in dim 3 (*amended at the checkpoint: T = 1 is not
   this route's, and that last shape never reaches the backend; see the record below*), the SYCL result against
   a CPU oracle
   computed in double, within a stated relative tolerance; a decline case (a permuted operand) that must give
   the same values through the loop; and an assertion, through a counter or the profiler's own count, that the
   taken cases made one GEMM submission and the declined case made one per plane. It must name its card in its
   log and skip with 77 when no device is there.

**Acceptance Criteria:**
- [x] The host test and the source contract fail before the GREEN commit for the reason they name and pass after.
- [x] Full build; the two source-contract sweeps with only the known eight red; inventory check 0.
- [x] Lead runs, each once: the device test on both cards; `test-backend-ops -o MUL_MAT` on each card with no case
      changing status against `t19-tbo-MUL_MAT-cb9b34792`; the Inkling gate on the B70, the B50 alone and both
      cards; the Mistral gate on the B70 and the GPT-OSS gate on the B50.
- [x] Lead runs, each once, on the B70: the 691-token prompt under the kernel profiler (the GEMM rows' submission
      count against 199,440, and a cold primitive cache is part of this run on purpose) and under the stage
      profiler (the non-MoE matmul stage against 3783 ms); one ABBA of `llama-bench` against the merged tree.
- [x] A fixed-seed 64-token completion is compared with the merged tree's. Equal text is expected. A difference is
      not a failure by itself (one batched GEMM may sum in another order) but is reported with the first
      differing token and the device test's measured error.

**Gotchas:**
- GPU and model-loading runs are the lead's. The implementer builds, runs host tests and the contract sweeps.
- `ggml-sycl.cpp` is about 90k lines and the codescout index misses matches in it: locate with
  `cat ggml/src/ggml-sycl/ggml-sycl.cpp | grep -n '<pattern>'`.
- Take no build while a lead bench runs (the lead says when).
- Never `clang-format-19 -i`; check with `git-clang-format-19 --diff <base>` on the touched files.
- A new model-loading or device test must carry a label the safety net knows (`.claude/rules/ctest-registration.md`).

**Commits:** `sycl: a batched F32 MUL_MAT is one oneDNN matmul`, preceded by its `tests:` commit; then the device
test's `tests:` commit. Path-scoped.

**Done (lead, 2026-11-24; branch `task/inkling2-t20` at `3a7d15d36`; evidence
`docs/backend/data/inkling2/t20-lead-runs.txt`; the lead's rulings, R1-R8, D1-D6, M1-M4 and Q1-Q10, are in
`t20-lead-rulings.md` beside it and win over the task text above where they differ).**
- *What was built.* An F32 x F32 `MUL_MAT` on activations whose batch is above 1 is one `DnnlGemmWrapper::gemm`
  call where it was one per plane. Two cases: both operands carry the batch (one batched matmul), or src0 is 2-D
  and src1's batch is folded into the columns of one plain GEMM. The tensor predicate
  `ggml_sycl_mul_mat_f32_batched_route_of` and the environment predicate `..._env_admits` are in `nonfa-stage.hpp`;
  the route is an else-if link of the F16 chain in `ggml_sycl_mul_mat`, asked only for a node no F16 branch took.
  It declines to the per-plane loop for a weight, a split node, tensor parallel, an active recording, an operand
  not on this device, a non-contiguous operand, or a null resolved pointer. It allocates nothing, copies nothing
  and adds no host wait: it uses the dispatch's resolved operands and orders its GEMM after their ready events.
- *The float mode (ruling R8), found by the device test's printed figures.* `gemm()` set `fpmath_mode::f16` on every
  primitive in this build. oneDNN uses that licence per shape and per card: for the mix-scores shape the loop was
  F32-exact on the B70 (2e-7) and the first route was not (7e-4). `gemm()` now takes the mode as a parameter
  (`ggml_sycl_dnnl_fpmath`, default = what it did), the primitive key carries it, and the route passes
  `GGML_SYCL_DNNL_FPMATH_NO_DOWNCONVERT`. After that the route's worst error is 2.7e-6 on both cards, the same
  figures on the B70 and the B50, inside the F32 bound `(K + 1) * 2^-24` the test holds it to. The loop's mode and
  every other caller of `gemm()` are unchanged.
- *Measured, B70, driver 26.44, no builder alive, each once.* GEMM submissions for a 691-token prompt: 199,440
  before, 1,008 after (480 batched, 20.5 ms of device time; 528 unbatched, 11.9 ms). The non-MoE matmul stage's host
  time: 3783 ms before, 212 ms after. Interleaved `llama-bench`, pp512 / tg128 in t/s, in run order: merged tree
  76.70 / 25.16, task 111.78 / 25.30, task 111.42 / 25.36, merged tree 77.58 / 25.19. Prompt +45%, decode unchanged
  (T = 1 nodes are not this route's). The bench was run on `55fa1fb12`; the later heads were not benched again:
  the 691-token prompt under the kernel profiler read 100.5 t/s at `55fa1fb12` and 100.4 t/s at the final head.
- *Unchanged elsewhere.* `test-backend-ops -o MUL_MAT` changes no case on either card against
  `t19-tbo-MUL_MAT-cb9b34792` (run at `55fa1fb12` and `3657fe3f3`). The Inkling gate on the B70, the B50 alone and
  both cards, the Mistral gate on the B70 and the GPT-OSS gate on the B50 pass at both of those heads; the Inkling
  B70 gate passes at `c2d5a5040` and `6345c83d6`. The fixed-seed 64-token text is byte-equal to the merged tree's at
  all four heads. The device test passes on both cards at the final code head: 27 taken cases, one primitive and
  a zero scratchpad each, no shape refused up to T = 2048.
- *Checkpoint corrections to the task text.* A node whose dim-3 sizes differ is refused by `supports_op`, so "a 2-D
  src0 with a batch in dim 3" never reaches the backend: the device cases are equal batch in dim 2, equal batch in
  dims 2 and 3, and a 2-D src0 broadcast over dim 2. T = 1 is not a route case (the batch must be above 1); the
  size-1 shapes the model builds (m, n or k of 1) are covered at T = 2 and 512. Inkling prompt graphs are not
  recorded. `ggml-sycl.cpp` is far longer than the text said.
- *Reviews.* Spec review of `3657fe3f3`: pass, four minors (M1-M4). Quality review of `c2d5a5040`: pass, ten minors
  and three notes (Q1-Q10); the two that changed what runs were Q1 (the first route resolved its operands a second
  time, and a second resolver could return a host pointer for an operand whose device copy the gate had approved)
  and Q3. Re-review of `6345c83d6`: pass, two minors (a store spelling the contract missed, one sentence in the
  env-var page), fixed in a Python-only and a doc-only commit. The next re-review found the store check still
  missed increments and three index spellings; it now refuses every `++` and `--` in the route body and says in
  its docstring that it is a pattern over text, not a parser. The last re-review passed with no finding.
- *Lead mistakes, kept as a record.* The checkpoint ruling repeated "the compute buffer's owner waits in its
  destructor" as what orders a later reader after the GEMM. That destructor waits on another queue; the order
  comes from the in-order execution queue and the scheduler's synchronize, and the route's comment says so (Q2).
  The name `..._FPMATH_STRICT` the lead asked for in Q9 is refused by the tenant-plan contract, which reserves
  `GGML_SYCL_*STRICT*`; the implementer renamed it.

### Integration with master, and what a long prompt showed (lead, 2026-11-24)

**What.** `master` had moved to `6687ccc7e` (the `integ/th32` merge: storage tiers, host-pinned experts,
host-backing guards; about 1,800 commits) while this line stayed on `a6f03b1ee`. Branch `integ/inkling2-on-master`
merges master into the line: `331457e43` (with Tasks 18 and 19), `186ebed61` (one census contract row) and
`641c7e065` (with Task 20). Evidence: `docs/backend/data/inkling2/integ-641c7e065-lead-runs.txt`.
- *Conflicts.* `ggml-sycl.cpp`: both sides' test counters and seam functions kept; the direct-route adapter call
  keeps this line's `ctx.device` argument with master's `ggml_sycl_moe_direct_log_refusal`. `gemm.hpp`: master renamed
  the primitive attribute and made oneDNN deterministic; Task 20's float-mode branch is kept on master's object (one
  of its lines had merged without a conflict and would not have compiled). Test seam header, the lifecycle
  contract's counts, the env-var page and the generated inventory: both sides kept, the inventory regenerated.
- *Review of both merges (opus, read-only): pass, no finding.* A host-pinned or host-tiered operand resolves as not on
  the device, so it cannot reach the batched F32 route; the NVFP4 resident decode route declines any expert the
  planner put on the host. One coverage note is in the owed list.
- *Build and contracts at `641c7e065`.* Full build `[786/786]`. The two fixed sweeps: five red, all red on master itself
  (`test-llama-context-cpu-only-compile`, `test-sycl-runtime-registry-index-source`,
  `sycl-private-cpu-traits-source`, `test-llama-lazy-declaration-source`, `test-llama-lazy-range-record-source`).
  Six of this line's old eight are green on the new base, `test-sycl-dnnl-decline-consumers` among them.
- *Device checks, each once.* The Task 20 device test and the NVFP4 admitted test pass on both cards; the Inkling
  gate passes on the B70, the B50 alone and both cards; the Mistral B70 and GPT-OSS B50 gates pass; the fixed-seed
  64-token text is byte-equal to the pre-merge tree's; `test-backend-ops -o MUL_MAT` changes no case on either card.
- *`llama-bench -p 512 -n 128`, interleaved, each run once, pp / tg in t/s.* Inkling B70, before the merge against
  integrated: 112.2 / 25.2 and 112.3 / 25.3 against 113.3 / 27.6 and 112.3 / 27.6. Mistral B70, master against
  integrated: 3356 / 107.9 and 3350 / 108.2 against 3349 / 108.1 and 3355 / 107.9. GPT-OSS B50: 874.7 / 35.5 and
  872.5 / 35.7 against 873.0 / 35.7 and 872.7 / 35.8.

**The long real-text arm (user direction, 2026-11-24: "we should test things with longer prompts so we actually
exercise real usage").** A 4,737-token document (5,037 in Mistral's tokenizer) and 255 generated tokens, seed 42,
temperature 0, through the completion tool (Inkling, Mistral) or the chat tool (GPT-OSS). From now on every
verification round of this plan carries this arm. Runner: the lead's `run-long.sh`; it becomes a script in
`scripts/` when Task 21 lands.

| model, setup | before | integrated |
|---|---|---|
| Inkling, B70, `-c 8192` | 92.0 pp, 23.95 tg, peak host backing 49 GiB | 92.3 pp, 26.1 tg, 21 GiB |
| Inkling, both cards | 92.3 pp, 23.96 tg, 49 GiB | 92.3 pp, 26.2 tg, 21 GiB |
| Inkling, B50 alone | 16.3 pp, 6.3 tg, 57 GiB | 18.9 pp, 7.1 tg, 21 GiB |
| GPT-OSS, B70, default context | 1043 and 1105 pp, 48.6 and 50.7 tg | 1098 and 1100 pp, 50.1 and 50.5 tg |
| GPT-OSS, B50, default context | 119 and 128 pp, 20.7 and 20.0 tg | 133 and 120 pp, 21.3 and 21.0 tg |
| Mistral, B70, `-ub 512` | 2451 pp, 88.7 tg (first run of the pair, cold: 1519) | 2452 and 2366 pp, 88.5 tg |
| Mistral, B50, `-ub 512` | 1064 pp, 39.4 tg (first run, cold: 879) | 1063 and 1063 pp, 39.4 tg |

("before" is the Inkling line before the merge for Inkling and a clean master build for the others; pp and tg in
t/s; each run once.) The integrated tree is not slower than its before-arm anywhere. What the arm found that the
short gates and the bench had not:
1. **Mistral cannot process a long prompt with default flags, on master and on the integrated tree, on both
   cards.** The context is created with an auto micro-batch of 2048 (`[SYCL-PLAN] auto n_ubatch=2048 for n_ctx=32768
   n_batch=2048 (tried 2048; cached)`) while the load plan measured its compute slot at 512, and the first prompt
   graph is refused: `[DEQUANT-F16] graph refused before submission ... needs 112.0 MB ... planned 0.0 MB for both
   buffers at the runtime n_ubatch=2048`. A named refusal, not a crash, and not from this line. Owed below.
2. **GPT-OSS on the B50 at its default context does 119-133 t/s on a long prompt** against 874 from the bench, and
   21 t/s of decode against 35.7. The same on both trees. Owed below.
3. **Inkling's real prompt speed is 92 t/s, not the bench's 112**, and on the B50 alone it is 19 / 7 t/s.
4. **Before the merge, Inkling's long-prompt text was not reproducible run to run** on the B70 (two runs of the same
   tree diverge after the fifth bullet). The integrated tree's two runs are byte-equal: master made oneDNN
   deterministic. So the long arm's text check is run-to-run equality on the new tree and a read of the output,
   not equality with the before tree.
5. **Inkling with no `-c` is refused by name** (training context 1,048,576: the compute buffer would need 150 GiB).
   The Inkling gate and every run of this plan pass a context; that is a request, not a shrink.

**Prompt-speed direction (lead's decision, 2026-11-24, after the user's "100 pp is really low ... it should be
able to run like thousands").** The arithmetic agrees with the user. One Inkling token is 48 MoE layer applications
of 8 experts (3.06e9 weight-activation products, from the profiler's launch counts) plus about 1.3e9 in dense
layers: 4.3e9 products, about 60% of a Mistral token. Mistral runs at about 3,350 t/s on the B70. GPT-OSS, the
MoE this backend is fastest on, does 2.4e9 expert products per token at about 1,100 t/s on a long prompt. At
GPT-OSS's end-to-end rate Inkling would do about 600-800 t/s; at Mistral's, several thousand.
- *Why it does 92.* The NVFP4 expert kernel is 3.2 s of a 6.9 s 691-token prompt, at 0.69e12 products per second:
  one work-group per (token, expert) pair, each re-reading and re-decoding its expert's rows; at 512 tokens an
  expert is used by 32 tokens on average. The BF16 expert kernel has the same structure (0.30e12). Dense BF16
  weights run at 1.5e12. About 1.8 s is host time over 22,825 submissions.
- *What GPT-OSS does (read by an explorer on `641c7e065`, not run).* Its default prompt path is not the tiled DPAS
  kernel (that measured 461 t/s) but the grouped oneDNN executor `try_pp_onednn_f16_batched` (owner ruling
  `llama.cpp-iikr`, 2026-08-25): a host counting sort of the ids, one launch that repacks the active experts from
  their loaded layout into weight-only-quantised planes in the planned scratch ring, a gather of each expert's
  rows as F16, one oneDNN GEMM per expert, a scatter. About twenty other quant types take the same executor
  through an F16 dequant into the same planned slot. NVFP4 and Q1_0 are excluded from it
  (`moe_type_needs_direct_kernel`, `moe_pp_batched_f16_supports_layout`).
- **Decision: NVFP4 experts take the grouped oneDNN prompt executor.** This reverses this plan's earlier reading
  (row S4: "a grouped NVFP4 kernel is a new kernel on the loaded AOS layout", because the executor "converts the
  weights to F16"). Reason: the loaded layout of the weight does not change and no second layout is kept; the
  executor's planes are per-dispatch scratch in a zone the planner sizes, which `docs/backend/sycl-memory-design.md`
  and `.claude/rules/sycl-backend.md` already class as layout work on device-resident data, and which is this
  fork's default prompt design for every other expert type since the 2026-08-25 ruling. A hand-written grouped
  kernel on AoS stays the fallback if the probe below fails: the explorer's read puts its ceiling at a quarter
  of the oneDNN class. Decode keeps the resident route of Tasks 18 and 19.
- *The risk that decides the design:* Inkling has 128 experts, all active at 512 tokens, against GPT-OSS's 32. A
  gather, a GEMM and a scatter per expert is about 400 submissions per node and 96 nodes per ubatch: at the
  measured 23 us per submission that alone is 0.9 s per 512 tokens. The stage kernels and the GEMM must be batched
  over experts (the executor's 3-D arm is opt-in because it gives wrong numbers at HEAD).

### Task 21: NVFP4 experts take the grouped oneDNN prompt executor (written 2026-11-24)

**Track:** S3-prompt (row S4). **Depends on:** the integration above. **Base:** `integ/inkling2-on-master`.

**Checkpoint before any GREEN code (report to the lead, then wait). Read on the task's own base; cite file:line:**
1. Every site that excludes NVFP4 from the grouped executor and why each was written (`git log -S` on the
   predicate names): `moe_type_needs_direct_kernel`, `choose_moe_batch_executor`,
   `moe_pp_batched_f16_supports_layout`, `moe_pp_batched_woq_supports_layout`, `moe_pp_onednn_ring_serves_type`,
   the claim predicate in `ggml_sycl_mul_mat_id`, the route capability. Which of them guard host experts (the
   immutable host recipe, which must not change) and which guard a device-resident prompt node.
2. The executor end to end for a type it serves through the F16 dequant (not MXFP4): the converter
   (`convert.cpp` has an NVFP4 one: is it complete, is it exercised, what does it cost per element), the slot and
   who plans its size, how experts are grouped when they do not all fit, what orders the GEMM after the repack,
   what is waited on. State every allocation and its owner.
3. The ring and the slot for Inkling on each setup: 128 experts of 2304 x 2304 and 1152 x 2304 in F16 are 1.36 GB
   and 0.68 GB per node. What the planner reserves today for this model (it plans no ring for NVFP4), what it
   must reserve, and what that displaces on the B70 (32 GB) and the B50 (16 GB, experts partly host-pinned).
   Never by shrinking the context.
4. oneDNN weight-only quantisation: read the installed oneDNN's headers and documentation (not memory) for
   whether a GPU matmul takes `f4_e2m1` weights with a scale group of 16 along K and which scale data types it
   accepts. NVFP4's scale is UE4M3, one per 16 elements, plus a per-expert F32 scale tensor. Say whether a probe
   is needed and write it as a device test the lead runs.
5. Host cost: submissions per node for 128 active experts in the per-expert arm; what is wrong in the 3-D arm
   (`gemm.hpp`, the comment at its opt-in) and what `gemm_batch_strided` needs from the slot's layout; a design
   that makes the count independent of the number of experts.
6. Numerics: the executor multiplies F16 activations by decoded weights, the kernel in use multiplies Q8_1
   activations. Which is closer to the CPU reference, and what the device test must bound.
7. The mixed card-and-host node and the two-card split: what the executor does with an expert that is not on this
   card, and what the Inkling B50-alone setup (most experts host-pinned) takes.

**The lead rules on the design after the checkpoint.** Expected shape, to be confirmed or corrected: step 1 the
F16 dequant arm for device-resident NVFP4 prompt nodes with a planned slot (measured on the long prompt); step 2
batching over experts; step 3 the weight-only-quantised arm if oneDNN takes group 16; BF16 experts and dense BF16
weights follow in Task 22 on the same executor.

**Acceptance (each lead run once, B70 first):** the long real-text arm on Inkling: pp at least 2x the 92 t/s of
this record or the task stops and reports why; text byte-equal run to run and read for sense; decode not slower;
peak host backing not higher. The Inkling, Mistral B70 and GPT-OSS B50 gates; `test-backend-ops -o MUL_MAT_ID`
with no case changing; the two contract sweeps with no new red; the interleaved bench against the integrated
tree; the same long arm on the B50 alone and on both cards. No `-ngl`, no context shrink, no new host wait, no
allocation outside the unified cache.

**Lead rulings after the checkpoint (2026-11-24).** Step 1 acceptance: the long arm on the B70 at least 1.25x the
92 t/s; the NVFP4 expert device time per 512-token micro-batch from the kernel profiler; text byte-equal run to run;
decode not slower; peak host backing not higher; the B50 alone and both cards not slower. Per-dispatch conversion
into planned, cache-owned scratch is allowed for prompts; the F16 arm is scaffolding and the weight-only-quantised arm
is the target; AoS stays the only layout; decode is untouched. `MOE_TENSOR_GATE_UP` is its own role: every
role-indexed array grows with it, every switch names it with no default arm, and the pair-GLU does not apply to it.
NVFP4 is not staged: `moe_pp_batched_takes_staged_type` excludes it through `moe_type_has_immutable_host_recipe`,
and the B50 host route, the CPU-island refusal and the host recipe pools do not change. *Withdrawn for the prompt
executor on 2026-11-30 (Task 29, `docs/plans/2026-11-30-inkling2-t29-b50-prompt-ring.md`, "Ruling change"): NVFP4 is
staged; the CPU decode recipe, the host recipe pools, the CPU-island refusal, AoS and decode stay.* No new host wait, no
allocation outside the unified cache, and the leases and the ring claim are held until the done event. The ring
order (R5): option A, as its own step 1d after steps a, b and c (below). The route seam: the direct route steps aside
for a prompt node only when the claim holds and the device has a planned ring weight slot; a decline the executor
reports before its first submission re-enters the direct route; a failure after it throws with a named reason.
*Amended 2026-11-30 (Task 29f2, llama.cpp-8rmg): a decline after the first submission re-enters the direct route as
well, once the executor has drained what it submitted. A windowed op declines a deferred expert in its phase loop
(the window did not stage it, its slot's view is not on the device, or the view's layout is not the entry's), after the
first submission and any earlier phases; that work writes only the executor's scratch, never dst, and is held to the
drain's barrier. A GEMM failure after the first submission still throws with a named reason.*

**Step 1, a to c (implementer's record, 2026-11-24, `task/inkling2-t21`).**
- (a) `MOE_TENSOR_GATE_UP` is role 3 and `MOE_TENSOR_UNKNOWN` moved to 4; the profile's role arrays are sized
  `UNKNOWN + 1`. The classifier tests the fused name first. Both switches on the role name it with no default; the
  group registry breaks for it (a fused block is registered, never complete). The executor's resident claim admits
  it, its staged claim does not (the ring's windows stage the separate gate, up and down host matrices only). The
  routed-expert count counts it as a block's counting tensor. The paired gate/up paths do not take it: the bundle and
  single-XMX helpers name GATE and UP alone, and the pair scan, which records a fused weight as `gate_weight` by its
  `ffn_gate` prefix, matches a GLU only to a layer with an up output, which a fused layer never has. How Inkling's
  graph consumes the fused output: `src/models/inkling2.cpp:397-410` builds the MoE through `build_moe_ffn` with
  the fused weight and no separate gate or up weight. There one `MUL_MAT_ID` of the fused weight (with the NVFP4
  BF16-accumulation request and the per-expert scale multiply of `build_lora_mm_id`) is split into a gate view and
  an up view (`src/llama-graph.cpp:2544-2558`), and `LLM_FFN_SITU` activates them as a chain of scale, tanh,
  sigmoid and mul ops (`:2615`), not a `GLU` op, so no pair-GLU pattern exists for the scan to find.
- (b) NVFP4 is in the executor's f16 table at AOS (the `convert.cpp` NVFP4 dequant to f16) and in the ring's served
  types, and not in the staged-type predicate (`moe_type_has_immutable_host_recipe` moved to
  `moe-mmvq-tables.hpp`, which both predicates read).
- (c) The loader names the fused tensor: Task 5's `src/llama-sycl-expert-names.h`, ported by hand from `98c3d4bc2`
  with its four review findings settled (the header's `.bias` comment corrected, the sizing loop calls the name test
  with no wrapper, a negative check for `ffn_norm_exps`, and grovemoe's `_chexps` left out on purpose, with a
  negative check: the executor's claim does not take them).
- The seam. `moe_mmid_direct_defers_to_executor` (prompt, claim, planned ring weight slot) makes the direct route
  step aside. A decline before the executor's first submission returns false, and so does a prompt row-map staging
  that does not fit (the direct route needs no row map); either way the pass asks for a second pass through one
  helper, `request_direct_reentry`, which warns once per (device, cause), "[PP-MOE] direct MMID route re-entered"
  (the row-map cause reads `row-map-staging`), and `ggml_sycl_mul_mat_id_with_direct_reentry` runs the second pass
  once the first has unwound, with the claim answering false for the node's weight, so the node takes the route it
  took before. No other prompt dispatch takes a deferred node: the planned-local batched MMVQ try, which runs ahead
  of the executor under two GPUs or `GGML_SYCL_MOE_SINGLE_GPU_PP_PLANNED_BATCHED=1`, skips it. The first pass is not
  free of device work: it may have submitted the row-map copy, and its ready guard submits a queue sync event as
  dst's ready event on the way out; neither writes dst, and the second pass publishes its own. It releases the ring
  slot claim and the expert leases on unwind; the ids snapshot and the prompt admission stay cached and the second
  pass reads them with no device wait. A decline after the first submission, or a GEMM-stage failure, throws with a
  named reason. A re-entered node is counted once: the routed-expert count skips the second pass, and so do the MMID
  entry's other per-call counts (the decode-route census, the whole-call host timer, the MXFP4 prompt profile's
  whole span and phase marks, and the MoE profile's per-layer and per-role op counts), while every timer adds both
  passes' time. Pinned by `test-sycl-moe-gate-up-role-source`.
- Device test for the lead: `test-moe-pp-batched-dequant` runs NVFP4 on the plain fixture, on a fused gate_up
  fixture, and on two fixtures whose UE4M3 scale bytes are all rewritten (zero, subnormals, 0x7f and sign-set forms;
  the largest finite values), and Q8_0 on a fused gate_up fixture, against the CPU at NMSE <= 5e-4, and fails a case
  that printed the re-entry line. It does not arm the row-map re-entry (the staging failpoint lives in the private
  fixture objects, which it does not link); `test-moe-pp-staging-refusal --direct-reentry` does (r7, below).
- Which models store the fused tensor (the lead's header dump, 2026-11-24): only Inkling 2 Mini stores
  `ffn_gate_up_exps`. Qwen 1.5 MoE, the Qwen3.8 Flash Next MTP and GSQ-RCO files, Qwen3.6-35B NVFP4, DeepSeek V4 and
  V4.1 and GPT-OSS store separate gate, up and down tensors; the first two shards of the plain Qwen3.8 Q8_0 split
  held no expert tensor and the later shards were not read. The role stays general (the resident claim takes it for
  every executor type), hence the Q8_0 fused case.
- RED evidence, said exactly: `tests/test-sycl-moe-mmvq-tables.cpp` cases 17 and 18 and
  `tests/test-load-measure-guards.cpp:1241-1256` were red on the base by failing to compile (the names they call did
  not exist yet), not by a failed assertion.
- The spec review of a to c (2026-11-24) passed with eight minor findings; the seven that asked for a change are in
  the bullets above, and the UE4M3 special-scale fixtures and the 0xFF owed note, outside the brief, were accepted.

**Step 1d (R5 final, 2026-11-24; wording amended after the second spec review, clause (d) added after the Qwen B50 row
and restated on the WEIGHT zone after the spec re-review of `99b141f198`).** Measured first: on the B50 alone, the a-c
build served 10774.6 MB of experts from the host mapping where the base served 10215.0 MB, the CPU layers started at 14
instead of 15, and the long arm lost pp 17.32 -> 16.46 and tg 7.00 -> 6.56 t/s, though the ring served nodes there. The
rule, its clauses (a) to (d) and where (d) fails, is the header comment of `moe-ring-consumer.hpp`; what was measured is
in `sycl-memory-design.md` ("A resident-only ring that displaces experts is dropped where that returns room"). The drop
set today is NVFP4 alone (empty since Task 29c, 2026-11-30), so a model with IQ experts that overflow a card still
pays the ring's room, a known cost owed below. (d) exists because of the Qwen3.6-35B NVFP4 B50 row: the `69c4ea428`
runs printed its RUNTIME zone, which another consumer sizes, at 726.4 MB with the ring and without it, a drop there
that returned nothing. That line was the load's
early pass; the late pass holds 1147.4 MB with the ring and its drop returns 421.0 MB (the lead's runs at `f011d5d1f2`),
so (d) keeps the early pass's ring and lets the late pass drop it. (d) reads the WEIGHT room as the planner that made
the plan reads it, not the RUNTIME zone, because a smaller RUNTIME zone returns nothing to the weights where another
zone takes the room (the SCRATCH zone's MoE MMVQ bound is held to the room beside RUNTIME), where a rebuild that falls
back from one chunk to several carves a KV share out of the WEIGHT zone, or where the planner reads no WEIGHT zone (a
multi-device plan in GLOBAL cache mode packs every device to its budget). A drop always means the ring published as 0,
the arena rebuilt with a smaller RUNTIME zone and a larger WEIGHT zone (only an arena with no live allocations is
rebuilt, and that rebuild keeps SCRATCH and ONEDNN as built), and the plan made once more, and that plan is final even
if it then holds every expert (those nodes take the direct route, as on master). The drop WARN names the device, the
ring MB released, the host-planned expert count that caused it, the rebuilt RUNTIME zone and the WEIGHT zone before and
after. In every other case the ring stays published as it was and the first plan stands, with no second plan: one INFO
line where no room returns; one WARN where the arena has live allocations (kept because held), with the experts' worth
of room the ring displaces in that load; and one WARN where a give-back rebuilt the arena but the WEIGHT room did not
grow, after the ring is put back and the zones are asked for again with it. That second ensure can land in another
layout, so where it leaves less WEIGHT room than the first plan was packed against, the device is planned once more with
the ring, and that plan is final. The stage and the dry run call one decision function, read the RUNTIME zone with the
ring through one capped helper, and ask one predicate whether a drop can return room
(`moe_pp_ring_drop_can_return_room`, since r7). The reason: a resident-only ring that displaces an expert trades prompt
room for a decode loss on every token, and on the B50 it lost on the prompt too. The plans that change are those with
NVFP4 experts that overflow a card, whose zones beside WEIGHT the ring enlarges by room the WEIGHT zone takes back once
it is gone, and whose arena nothing points into. Two are measured on the B50: Inkling 2 Mini (rebuilt at 512.0 MB, final
plan equal to base's) and Qwen3.6-35B NVFP4, which keeps its ring in the load's early pass (no RUNTIME room there) and
drops it in the late one (RUNTIME rebuilt at 726.4 MB, 421.0 MB less, final plan equal to base's).

What step 1d wrote (implementer record, 2026-11-24; device behaviour is the lead's to verify):
- The decision is data: `moe_pp_ring_uses_of_type` (`moe-mmvq-tables.hpp`) names each type's ring uses from the
  executors' own tables, and `moe_pp_ring_check_resident_only` (`moe-ring-consumer.hpp`, new) answers on a plan:
  resident-only only when every ring weight's use is RESIDENT alone, routed only when every one also has another
  device prompt route (`moe_mmid_direct_route_runs_type`, now defined once in `moe-mmvq-tables.hpp` for the route's
  admissions, the hybrid decode record build and the ring), and then every expert the plan does not place on a
  device, by the plan's own convention (`placement_plan::expert_on_device`: a missing entry is host or miss).
  `tests/test-sycl-moe-ring-consumer.cpp` (new, host-only) runs the ruling's cases on synthetic plans: Inkling all on
  device keeps, one expert on the host drops, 14 of 24 layers resident drops, experts the plan lacks and fallback
  entries on the host count, NVFP4 in the gate/up/down shape drops, each of IQ1_S, IQ1_M and IQ4_XS with host
  experts keeps (named, with the reason), an IQ4_XS weight beside NVFP4 ones keeps, Qwen host-tiered and all-host
  keep, GPT-OSS hybrid and resident keep, a staged weight beside NVFP4 keeps, Q1_0 asks nothing, and the drop marks.
  `test-sycl-moe-mmvq-tables` case 19 pins the ring-use mask of every type by name (a live type outside its table
  fails as unlisted, a removed slot reaches none) and the resident-only set and the drop set. The backend asks it
  through one function, `ggml_sycl_plan_ring_resident_check`, which the stage's
  `ggml_sycl_stage_drop_displacing_ring` and the dry run's `ggml_sycl_plan_dry_run_drop_displacing_ring` call.
- A plain re-ensure gives nothing back: an arena that holds every zone is kept as built however much larger it is.
  So the ensure takes an opt-in, `zone_arena_ensure_options::give_back`: an arena with a RUNTIME surplus
  (`zone_arena_runtime_surplus`) is rebuilt with SCRATCH and ONEDNN as built and RUNTIME at the plan's
  (`zone_arena_give_back_sizes`, test-zone-sizing Case 51) when nothing points into it, and kept, marked held,
  otherwise. An arena with no surplus, or whose plan without the ring needs another zone larger than built, is kept
  as built: a give-back never takes the ordinary rebuild, so the room RUNTIME gives up goes to the WEIGHT zone or
  nowhere, never to SCRATCH (`test-sycl-onednn-zone-keep-source`, and the ring-drop contract's mutant that restores
  the old keep condition). Only the ring decision asks for it, and only where the ring takes RUNTIME room. Both ends
  keep the DIRECT cap's snapshot as a kept arena does (`test-sycl-onednn-zone-keep-source`'s cap claim now counts
  five keeps). The drop's re-plan is the one other plan without the micro-batch room
  (`test-sycl-explicit-ubatch-placement-source` counts it).
- Before that ensure the decision publishes the device as a model with no ring consumer plans it: the dense scratch at
  the planning shape (an explicit micro-batch's placement may have moved it), the ring 0, and the planner terms as
  they were before the plans made with the ring, so the zones are asked for what master's ensure asked.
- Clause (d) (after the Qwen B50 row, 2026-11-24; restated on the WEIGHT zone after the spec re-review of
  `99b141f198`). `moe_pp_ring_decide` (`moe-ring-consumer.hpp`, pure) names each outcome on the arena's answer
  (`moe_pp_ring_zone_answer`: the WEIGHT zone with the ring and without it, and held), held asked first. Since r7 it
  answers (d) alone, (a) to (c) being `displaces_experts()`, asked before it, so `moe_pp_ring_decision` is
  KEEP_NO_ROOM_RETURNS, KEEP_HELD and DROP. The stage reads the RUNTIME zone with the
  ring through `ggml_sycl_ring_runtime_with_ring_bytes` (`moe_pp_ring_runtime_with_ring`: the planned zone no more
  than the arena's, and with no arena an unanswerable figure read as the floor the ensure keeps), then without it;
  where the ring takes no RUNTIME room there (`moe_pp_ring_runtime_room`) or there is no arena, the arena is asked
  nothing and the ring is kept. Otherwise it reads the WEIGHT zone, asks the ensure with the give-back, and reads
  the WEIGHT zone again. Every keep puts back what the plan made with the ring published
  (`ggml_sycl_stage_ring_published`: the ring and planner groups by `load_published_terms::restore`, the dense
  scratch re-planned at the ring's micro-batch, the inventory's copy of the ring), so the first plan stands on the
  terms it was made with; a keep marks nothing. Where the give-back rebuilt the arena and the ring is kept, the
  stage then asks the zones again with the ring (no give-back), and a refusal there refuses the load, so the arena
  and the published ring agree. That second ensure is an ordinary rebuild for the plan with the ring, not a restore
  of the arena from before the drop: SCRATCH and ONEDNN come back at the plan's sizes, and the ONEDNN zone plan and
  the DIRECT cap's snapshot are taken again. A reserve that changes layout takes that path (a B50 reserve right
  after a destroy has fallen back to two chunks); it has not run, and the third review's fixes below plan again where
  it leaves less WEIGHT room. The no-room keep logs one INFO line with the RUNTIME
  room and both WEIGHT figures; the held keep one WARN with the room and the experts' worth of it
  (`moe_pp_ring_experts_worth`, the room over the ring weights' mean expert size); the keep after a give-back one
  WARN with both WEIGHT figures. The dry run reads the same capped figure (it read an unanswerable zone uncapped,
  about 1.8e13 MB of room, and dropped), answers as an unheld give-back on an arena whose layout it keeps
  (`moe_pp_ring_dry_run_answer`),
  puts the ring and the planner terms back where it keeps, and its drop line says it cannot see a plan that would
  grow another zone. `test-sycl-moe-ring-consumer` names every outcome on a model of the arena's zones (premises
  except the Inkling B50 RUNTIME figures and, since the third review, the Qwen B50 early pass's 726 MiB and late
  pass's 1147 MiB with the ring and 726 MiB after the drop) and
  the shared cap; the ring-drop contract pins the put-back on both keep paths and the second ensure, and its mutants
  make fail a keep that leaves the ring published as 0, a drop decided on the RUNTIME zone, an uncapped dry run or
  stage, a missing second ensure, and a give-back that takes the ordinary rebuild.
- The drop holds for the load: a load plans each device at its early and late pass, and each intake publishes the
  ring again. The stage marks the device with the load transaction that dropped its ring (`moe_pp_ring_drop_marks`),
  and the late pass publishes none before its entry ensure, so the given-back zone is not asked for again. A direct
  planner entry (no transaction) marks nothing, so it never erases a load's mark, and decides afresh at each pass. A
  mark is keyed by its load's transaction, so one a failed or finished load left is never read as a later load's.
  One slot per device is enough because one load is open at a time: the lifecycle registry refuses a second begin
  while a load is open (`LOAD_BUSY`, `Registry::begin_outer`), so the load that would overwrite an open load's mark
  is refused, never interleaved.
- Deviation from the checkpoint's sketch: no per-type "serves" functions and no plan-method refactor. The checkpoint
  sketched both for a decision the plan would make; the ruling puts the decision after the plan, on what the plan
  placed, so the uses table and one rule over the plan's index carry it.
- `tests/test-sycl-moe-ring-drop-source.py` (new) pins the uses, the one direct-route type set, the rule, the weight
  list's filter, the one decision, the stage's order and the held WARN's wording, the one give-back writer, both call
  sites, the drop marks and the late pass's republish, the dry run's two sites, the cache's give-back and the zone
  rules. `test-sycl-moe-gate-up-role-source` follows the direct-route rename at its two route pins.
- The second spec review's fixes (2026-11-24): the static-storage inventory gains the drop marks' row (it had no row
  for the first form, so `test-sycl-static-storage-audit` was red on the branch); the drop set is NVFP4 alone, by the
  (b) clause above; the check counts a missing or host fallback entry as on the host; a direct planner entry marks
  nothing; the held WARN says what is known (the arena has live allocations, so it is not rebuilt and the ring's room
  does not return to the experts in this load) and guesses no holder, and clause (d) above turned that case into a
  keep whose WARN says the same; `sycl-memory-design.md` separates what is
  verified on the host from the device rows. The drop WARN also says that the plan lines above it, from the plan
  made with the ring, describe a plan that is not kept. Three source contracts follow the step's changes, each made
  stronger: every kept-zone exit by name (`test-sycl-onednn-pp-scratch-plan-source`), the sixth set-planned site
  (`test-sycl-pp-moe-scratch-admission-contract`), and every zone ensure on the plan path refusing by name, the
  drop's included (`test-sycl-load-zone-refusal-source`).
- On a card, the lead's chain on 69c4ea428 (the step before the second review's fixes, which change no NVFP4
  decision, and before clause (d) and its WEIGHT measure, which change the Qwen B50 one and keep the Inkling B50
  drop only where its give-back rebuilt one chunk with SCRATCH as built): Inkling on the B50 alone drops the ring
  (558.6 MB, 908 host experts), rebuilds RUNTIME 46.6 MB smaller, and its late pass gives the base plan line (10215.0
  MB from the mapping) with text byte-equal to base; Inkling on the B70 and on both cards keeps the ring; the count
  gates pass. Qwen3.6-35B NVFP4 on the B50 dropped the ring with "no room to give back" (RUNTIME 726.4 MB with and
  without it), final plan 6572.8 MB as base, text byte-equal; on the B70 it kept the ring, text differing from base
  inside the summary and reading right. Prompt / decode t/s, new against base: Inkling both cards 160.92 / 25.80
  against 91.29 / 26.02, B70 160.89 / 26.13; Inkling B50 15.17 / 7.38 against 17.76 / 4.74 (not a speed verdict:
  builders alive); Qwen B70 74.37 / 14.31 against 68.07 / 14.31; Qwen B50 25.02 / 7.81 against 23.94 / 7.52. The rows
  are in the lead's record, `docs/backend/data/inkling2/t21-lead-rulings.md`, and in `sycl-memory-design.md` except
  Qwen on the B50, a drop that (d) no longer makes (r7 (8) and r8 (2), below). Not yet on a card: any path of (d) as it
  now reads (the drop on the WEIGHT zone, the keep where SCRATCH would grow, the keep after a give-back rebuild, the
  held arena, and the no-room keep Qwen on the B50 should take), the multi-device drop (opt-in
  `GGML_SYCL_MOE_MULTI_GPU`), the dry run's lines, and an Inkling B50 pp/tg pair with no builders alive. Not known: why
  the B70 prompt gains 9% on Qwen and 75% on Inkling. The dry run gives no zone back, so where a load's give-back
  rebuilds RUNTIME smaller, the load's last plan can place more experts on the device than the dry run reports.
- On a card, the lead's chain on `f011d5d1f2` (clause (d) on the WEIGHT zone, before the third review's fixes;
  correctness only, since another session built through every arm; `docs/backend/data/inkling2/t21-lead-rulings.md`,
  "The WEIGHT-zone rule on the cards", on this branch): Inkling on the B50 drops the ring (RUNTIME rebuilt at 512.0
  MB, 46.6 MB less, WEIGHT zone 12579.9 to 12626.5 MB), final plan 10215.0 MB as base, text byte-equal to base.
  Qwen3.6-35B NVFP4 on the B50 keeps the ring in the early pass (INFO only) and drops it in the late pass (RUNTIME
  rebuilt at 726.4 MB, 421.0 MB less, WEIGHT zone 12164.6 to 12585.6 MB), final plan 6572.8 MB as base, text
  byte-equal to base. Inkling on the B70 and on both cards: no drop line, text unchanged from `69c4ea428`. Qwen
  perplexity on the B70 15.7449 +/- 0.6004 against base 15.7496 +/- 0.6006. The three B50 device tests and the five
  gates pass. The rows are in `sycl-memory-design.md`.
- The third spec review's fixes (r6, 2026-11-25). (1) An arena of several chunks is not dormant: the B70's always is
  one (30552 MB against a 29472 MB cap), and a B50 reserve right after a destroy has fallen back to one, whose WEIGHT
  zone is the 128 MiB KV share smaller; only a tail chunk at its cap is dormant (the tail is the zones beside WEIGHT
  and at most 512 MiB of KV share). A plan must never stand against a WEIGHT zone smaller than the one it was packed
  for (materialization refuses the planned expert the zone cannot hold and the S1 preload aborts the load), so after
  a kept give-back rebuild the stage reads the WEIGHT room again and, where it is less than the plan was packed
  against (`moe_pp_ring_kept_plan_again`), answers `KEPT_PLAN_AGAIN`: both callers plan once more with the ring (the
  single-device one with the room its candidate held). (2) A give-back kept as built because its plan needs a zone
  larger than built stores no ONEDNN zone plan: nothing changed, and the live plan would describe room the zone does
  not hold (`test-sycl-onednn-pp-scratch-plan-source` pins it with a mutant). (4) The stage and the dry run decide
  (d) on the figure the plan's planner reads (`ggml_sycl_ring_plan_weight_room`, `ggml_sycl_ring_planner_reads_zone`):
  a multi-device plan in GLOBAL cache mode packs every device to its budget and reads no WEIGHT zone, so a drop
  returns no room it sees and the ring is kept (AUTO is PER_DEVICE for more than one GPU, so unaffected). The
  ring-drop contract adds S5: each pass decides afresh, so the late pass may drop a ring the early pass kept, as Qwen
  on the B50 does, and the early keep leaves no mark, no changed term and no changed arena for the late drop to count
  again. Not yet run on a card: all three.
- The fourth review's fixes (r7, 2026-11-25; quality review of `dd59d8710..54acaaa5e1`).
  (1) The direct route's re-entry has a device test: `test-moe-pp-staging-refusal --direct-reentry`, registered as
  `test-moe-pp-staging-refusal-direct-reentry` (labels `sycl;moe;device;B50;model`, `level_zero:1`, run serial; the
  lead runs it: `ctest --test-dir build -R '^test-moe-pp-staging-refusal-direct-reentry$' --output-on-failure`).
  On an NVFP4 fixture planned with a ring weight slot it builds two `MUL_MAT_ID` nodes on one weight and runs them
  four times, graph replay off: unarmed (both take the executor), with
  `GGML_SYCL_Q1_NVFP4_TEST_FAILURE_PP_ROW_MAP_STAGING` armed (the first node, deferred, re-enters the direct route
  with one WARN naming `cause=row-map-staging`; the second, unarmed, takes the executor, so the refusal does not
  persist), armed again (the same device and cause print no second WARN), and unarmed. Each run checks both nodes'
  dst against the CPU at NMSE <= 5e-4, the failpoint's consumption, the executor's lines, the direct route's
  candidate, admit, submit and terminal counts, and that no refusal line printed. Exit 77 (skipped: no SYCL GPU,
  more than one card visible, or the fixture's weights not evictable) measures nothing. The other re-entry cause, an
  executor decline before its first submission, has no failpoint, so no device test reaches it.
  (3) (d)'s first question is one predicate, `moe_pp_ring_drop_can_return_room` (WEIGHT room and RUNTIME room both
  above 0), asked by the stage before it asks the arena and by the dry run before its own answer. The dry run now
  reads the WEIGHT room as the stage does, so on a device with no active arena it keeps the ring, as a load's stage
  reading no WEIGHT room would, and says that a load's entry ensure builds the arena first; it used to drop there on
  the RUNTIME room alone. RED first: `test-sycl-moe-ring-consumer` did not compile against the old header, and the
  ring-drop contract failed at D1 (the WEIGHT room missing from the dry run).
  (4) `moe_pp_ring_decide(zone)` answers (d) alone, with no arm (a) to (c) could reach, and every decision is recorded
  for the load (`moe_pp_ring_drop_marks::record`, which marks only a drop).
  (5) The stage calls no cache getter: the RUNTIME zone after a drop is
  `ggml_sycl_ring_arena_runtime_zone_bytes` (a cache that exists, 0 with no active arena), so nothing creates a
  cache or reads one unchecked.
  (6) `test-sycl-moe-ring-drop-source` reads the backend and the cache alone. It no longer pins the bodies of the
  headers' pure functions (the uses, the direct-route set, the rule, the decision, the RUNTIME figures, the marks,
  the zone rules), which `test-sycl-moe-ring-consumer`, `test-sycl-moe-mmvq-tables` and `test-zone-sizing` check on
  values, and its exact counts became structure: a call only inside the functions named, every kept exit after the
  write inside the keep block, every ensure in the stage a refusal's condition. New pins: the predicate's two
  callers, no cache getter in the stage, the arena helper, the record.
  (7) `test-sycl-moe-ring-consumer` asks (d) through the functions the stage and the dry run call, in the stage's
  order, on the B50 runs' figures, with the WEIGHT room through `kv_weight_capacity` and every decision through
  `record`, the keep path included. Where the backend reads no WEIGHT zone the test reads 0 itself: that gate
  (`ggml_sycl_ring_plan_weight_room`) is the ring-drop contract's, whose mutants drop either half of it.
  (8) `sycl-memory-design.md`: the stale MEASURED comment and the 69c4ea428 Qwen B50 row (a drop (d) now keeps) are
  gone, the two device-test sentences are one, and the tables wider than 120 columns are lists.
  (9) The rule is stated once, in the header comment of `moe-ring-consumer.hpp`; the stage's comment, the test
  header, this plan and the contract's docstring point to it, and no code comment carries a measured figure.
  (10) Every line this task added over 120 columns is wrapped.
  (11) `test-sycl-onednn-woq-nvfp4` is built but no longer a ctest: it exits 0 whatever its arms answer, and no
  shipped path relies on an arm (the NVFP4 executor runs its F16 arm; `moe_pp_batched_woq_supports_layout` and
  `pp_woq_arm` in `ggml-sycl.cpp` take MXFP4 alone, and an NVFP4 weight-only arm is later work). No Form-2 exclusion
  was added. The lead runs it by hand: `ONEAPI_DEVICE_SELECTOR=level_zero:1 ./build/bin/test-sycl-onednn-woq-nvfp4`.
  (2) and the nits are formatting: two alignments in `ggml-sycl.cpp`, `kinds[]` as `static const char * const`
  (its gate-up pin follows), and `k_snake` constants in the device test.
- The fifth review's fixes (r8, 2026-11-26; quality re-review of `54acaaa5e1..77e1bb5701`, which approved r7).
  (1) Where the plan read no WEIGHT room with the ring, the load stage's no-room keep INFO printed "its WEIGHT zone
  holds 0.0 MB with the ring and 0.0 MB without it", which misled in GLOBAL mode, where the arena and its WEIGHT zone
  exist. One helper, `ggml_sycl_ring_no_weight_room_reason`, now names why for the stage and the dry run: no reason
  where the WEIGHT room is the planner's own figure; a multi-device plan in GLOBAL cache mode, which reads no WEIGHT
  zone (a load reads none either); otherwise no active arena or no budget in the plan. The stage prints it instead of
  zeros and otherwise prints the figures as the WEIGHT room its plan packs against; the dry run's keep line drops its
  own three-way branch and adds the load's answer (none either, or may differ on the arena its entry ensure builds).
  Both stay INFO. RED first: the ring-drop contract failed at D1 against the old backend; it now pins the helper whole
  and its two callers, and has 95 mutants.
  (2) `sycl-memory-design.md` drops the 69c4ea428 Qwen B50 throughput row, whose correctness row r7 removed.
  (3) `test-moe-pp-batched-dequant` and `test-moe-pp-staging-refusal --direct-reentry` load their planned model through
  one header, `ggml/src/ggml-sycl/tests/moe-planned-model-fixture.hpp` (shape, experts, inventory, lifecycle), with no
  behaviour change; the dequant test keeps `lifecycle_fixture` as a subclass for its variants, so its gate-up pins read
  as before. The lead reruns the device tests that use it, once each:
  `ctest --test-dir build -R '^test-moe-pp-batched-dequant$' --output-on-failure` and
  `ctest --test-dir build -R '^test-moe-pp-staging-refusal-direct-reentry$' --output-on-failure` (the default mode of
  `test-moe-pp-staging-refusal` is rebuilt but loads its own unplanned model, not the fixture).
  (4) `moe_pp_ring_drop_marks::mark` and the slots it writes are private, so `record` alone marks a device;
  `test-sycl-moe-ring-consumer` asserts at compile time that `record` is callable and `mark` is not (RED first: it did
  not compile while `mark` was public).
  (5) r7 (1)'s exit 77 names all three skips: no SYCL GPU, more than one card visible, weights not evictable.

### Task 22: A dense BF16 weight's prompt `MUL_MAT` is one oneDNN bf16 GEMM (written 2026-11-26)

**Track:** S3-prompt. **Base:** `185b44aa8e`.
**Found by:** the Inkling long-prompt profile. The dense BF16 `MUL_MAT` nodes ran on the native executor's tiled kernel
(`mulmat.bf16_native`), which has no XMX path: 4.43 s of device time on the long prompt.

**What it does.** Above `SKINNY_MAX_COLS` (8) columns, `ggml_sycl_mul_mat_bf16_weight` first offers the op to
`ggml_sycl_mul_mat_bf16_onednn`. That route asks `gemm()` with `query_only` (a primitive oneDNN cannot create, or a
declined scratchpad, ends it before anything is written), rounds the F32 activations to bf16 (nearest even,
`ggml_sycl_bf16::f32_to_bf16_rne`) into the planned dense src1 buffer, then submits one `DnnlGemmWrapper::gemm` of bf16
x bf16 -> f32 with strict float math, in `gemm()`'s own orientation, on the weight as it is placed, with the
conversion's event as its dependency. A declined route has written nothing to dst, and the tiled kernel computes the
op as before. Decode and the widths of 8 or fewer keep the skinny kernel.

**Probe (2026-11-26).** `test-sycl-bf16-onednn-probe` at `4a0b8b6d2`, run once per card by the lead. The outputs are
committed as `docs/backend/data/inkling2/t22-probe-b70-4a0b8b6d2.txt` and `t22-probe-b50-4a0b8b6d2.txt`. On both cards
oneDNN 3.13.2 creates bf16 x bf16 -> f32 strict as `jit:gemm:any` with a 0 B scratchpad, in either orientation. The
mixed f32 x bf16 primitives create only as `ocl:ref:any` and run at 0.07-0.41x the tiled kernel. The route
(conversion plus GEMM) against the faster of the tiled kernel's two timings, from the files' `summary` lines:

- 2304 x 3072 (K x M; up and gate) at N = 9: 2.59x on the B70 and 5.23x on the B50 (line 11 of each file).
- 3072 x 2304 (down) at N = 9: 5.68x and 6.74x (line 61).
- 2304 x 3072 at N = 512: 30.35x on the B70 (the route 75.2 us, the tiled kernel 2290.7 us) and 30.45x on the B50
  (line 51).
- 3072 x 2304 at N = 512: 27.78x and 27.74x (line 101).

The conversion costs about 17 us of span at every width. Against double over bf16(x) the route's error is 8e-9 to
4e-8 of sum |w*x|. Against double over F32 x it is 0.9e-4 to 1.5e-4, which is the rounding of the activations.

**Rulings (2026-11-26).**
- **Route.** Use the converted route in the fork orientation (the natural one gives nothing). Mixed types are out
  (D1): the speedup is far below 4x.
- **Threshold.** N > 8 stays. The route already wins at N = 9 on both cards, and decode is unchanged. The code
  comment on `ggml_sycl_mul_mat_bf16_onednn_takes` cites the probe lines.
- **R8, amended for BF16 weights only.** The bar is "at least as exact as the CPU reference's own arithmetic". The CPU
  backend rounds a BF16 weight's activations to bf16 before its dot product: see `ggml/src/ggml-cpu/ggml-cpu.c:404-409`,
  the BF16 type traits (`from_float = ggml_cpu_fp32_to_bf16`, `vec_dot_type = GGML_TYPE_BF16`). The bounds:
  - an arm at N <= 8 is held to 1e-4 against double over F32 x;
  - a route arm is held to 2e-4 x sum |w*x| against double over bf16(x), and must also be closer to that reference
    than to the one over F32 x;
  - the route against the tiled kernel is held to 4e-3 x sum |w*x|;
  - the measured maxima are printed.
- **D2.** `gemm()` gets an opt-in negative memo, `GGML_SYCL_DNNL_CREATE_FAILURE_DECLINE`. A descriptor oneDNN cannot
  create is remembered per engine and WARNed once, and `gemm()` returns `std::nullopt` for it from then on. Only this
  route asks for the memo. Every other caller keeps the throw. The route has no catch. Both are pinned in
  `scripts/check-sycl-dnnl-decline-consumers.py`.
- **D4.** The route and the planner's mark are both gated on `ggml_sycl_onednn_pp_type_admitted(GGML_TYPE_BF16)`. The
  route is on by default, and `GGML_SYCL_ONEDNN_PP=0` turns both off (`docs/backend/sycl-env-vars.md`).
- **Memory, option A.** The copy goes into `ctx.dequant_f16_src1_scratch`, which now holds 16-bit activations of either
  type.
  - The adapter marks a dense 2-D BF16 weight that is not an expert stack.
  - The planned src1 row is the wider of the f16 arm's and the route's, each counted where its consumer is compiled
    in (`zone_dense_src1_planned_bytes_per_token`, `test-zone-sizing` Case 52).
  - The graph-entry walk counts the copy with the executor's own predicates, apart from the f16 arm's demand. It
    ensures max(plan, demand).
    - *Changed 2026-11-26, after the review of `eb37e2ffaa`.* The walk used to refuse the graph and name the op
      whenever the RUNTIME zone could not hold max(plan, demand). It now holds max(plan, f16 demand) when only the
      route's copy is too wide, and the route declines on the short buffer. It still refuses, by name, an f16 demand
      it cannot hold (`zone_walk_ensure_dense_buffer` in `zone-sizing.hpp`, `test-zone-sizing` Case 53).
    - Why: the route has a next path, the tiled kernel; the f16 arm has none. Refusing the whole graph (the backend's
      allocation failure) over the route's demand turned a speedup into a failed prompt.
    - The src1 plan is one figure for both rows, so a zone that cannot hold the plan itself still refuses a graph
      with an f16 op in it (owed item below, `llama.cpp-ppc2`). With no f16 op asking, a zone short of even the plan
      leaves the buffer as it was, and the route declines on it (Case 53, `below_plan`).
  - A buffer too short at dispatch, or one that does not resolve on the device, makes the route decline. The decline
    is loud, as an op that grows a planned buffer is: one WARN per device slot. Since the second review it has its own
    flag (`planned_scratch_stats::route_declined_warned`), so it does not silence the in-op growth WARN of an f16 op
    sharing the slot (`warned`), nor the reverse. A copy wider than the plan counts an under-estimate against the
    `mul-mat-dequant-f16-src1` cohort. A copy within the plan that the buffer cannot hold is a zone short of its plan
    (the walk capped the buffer), not the plan's under-estimate, and the WARN says so. Nothing is allocated outside
    the buffer: the GEMM's scratchpad, 0 B here, comes through the ONEDNN zone.
  - `docs/backend/sycl-memory-design.md` describes it under "Who the dense f16 dequant plan covers".
- **Profiler.** The GEMM's row carries op_context `bf16_weight`. The conversion's row is
  `mulmat.bf16_onednn.act_to_bf16`.

**Departures from the staging plan, by the implementer.**
1. There is no check that the op runs on the main stream. `ctx.stream()` is the context's one in-order execution
   queue once the cache exists, so the check would be dead code.
2. The decline while a command graph is recorded is pinned only in source, and the device test runs with
   `GGML_SYCL_DISABLE_GRAPH=1`. The Inkling prompt is not recorded: under the load plan a prompt split that holds a
   `MUL_MAT_ID` runs directly. A prompt split without one can be recorded (see the owed items below).
   `test-sycl-bf16-mul-mat-backend` keeps graphs on: its one-node graph is below `GGML_SYCL_GRAPH_MIN_NODES` (10) and
   is never recorded.

**Tests.**
- `test-zone-sizing` Case 52: the fold and the combined row. Case 53: the walk's decision for one buffer (held,
  capped, refused), against a fake RUNTIME zone; it failed on the old decision (refuse whenever max(plan, demand)
  does not fit) at its first route-only case. Its `below_plan` case (a zone short of the plan, no f16 op asking) is
  the only one that reaches the decision's last line; a mutant that refuses there fails it, and no other case.
- `test-sycl-bf16-mul-mat`: the device rounding against `ggml_fp32_to_bf16` on the specials and on a sweep.
- `test-sycl-bf16-native-source`: the route (its recording decline before the buffer, the query and the conversion;
  its loud declines; the query before the conversion and the GEMM on the conversion's event), its walk and the walk's
  capping, its planner and adapter terms, and the probe citation. `test_every_route_check_fails_on_its_mutants`
  applies 31 in-memory mutants, at least one per route check, and fails if any check passes on its mutant or no
  mutant names a check. The loud declines' mutants include an under-estimate for a copy within the plan, a lost
  zone-short text, and the growth WARN's flag in place of the route's.
- `check-sycl-dnnl-decline-consumers.py`: the route's consumers (the query's decline and the run's) and the memo, 210
  mutants.
- `test-sycl-bf16-mul-mat-backend`: N = 40 held to the amended bounds; it asks the backend's own admission
  (`ggml_sycl_onednn_pp_type_admitted`) whether the route runs.
- The device test `test-sycl-bf16-onednn-mul-mat-device` and its opt-out registration `-opt-out`. It covers:
  - the Inkling shapes at N = 9, 129, 512 and 2048;
  - Qwen3.8's BF16 matrices (hc_inject, ssm_alpha, hc_down and the shared-expert gate) at N = 9 and 512;
  - N = 1 and 8 declined;
  - every taken case with a decline injected on the query (nothing written) and on the GEMM (the conversion written),
    whose native outputs must be bit-identical;
  - a first case whose planned buffer is empty, which must decline and count one under-estimate;
  - a second case with the walk's grows limited below the route's copy (`ggml_sycl::test_set_dequant_f16_walk_limit`),
    which must compute, decline and count one under-estimate (the old walk refused this graph);
  - the up projection at N = 129 with src1 columns wider than K (NaN padding), dst columns wider than M (a sentinel
    padding that must survive) and src1 of three planes.

**Acceptance (the lead's runs).** On the Inkling long prompt the BF16 dense device time is expected to go from
4.43 s to about 0.2-0.3 s. The acceptance gate stays at 1,100 ms or less. The probe covers only the Inkling shapes,
so the Qwen shapes are in the device test for correctness, not speed.

**Results at `eb37e2ffaa` (2026-11-26, the lead, each run once).**
- `test-sycl-bf16-onednn-mul-mat-device` passes on the B50 and the B70, its opt-out registration on the B50, and
  `test-sycl-bf16-mul-mat-backend` on the B50. No kernel faults.
- Inkling long prompt (4,737 tokens) on the B70: 26.66 s, 177.7 t/s prompt processing. The BF16 dense device time is
  about 455 ms against the 1,100 ms bar: pass.
- Perplexity, 6 chunks at `-c 2048`, base against new, with no refusals, aborts or kernel faults:
  - Inkling on the B70: 7.5792 ± 0.247 against 7.5776 ± 0.247;
  - Inkling on the B50: 7.5837 against 7.5884;
  - Qwen3.6 NVFP4 on the B50: 15.7422 ± 0.600 against 15.7615 ± 0.602.
  Every delta is well inside one standard error: the bf16-rounded activations do not move quality.
- Qwen3.8 GSQ-RCO IQ3_XXS long prompt on the B70, new build only: it loads and gives coherent text; 4,485 tokens at
  88.1 t/s prompt processing and 19.9 t/s generation, peak host backing 33 GiB.

The follow-up after the review (the walk's capping, the loud declines, the query before the conversion and the
conversion's event as the GEMM's dependency) changes the route's hot path and the device test, so the device tests,
the backend test and the Inkling timing above are for `eb37e2ffaa`, not for the follow-up's head; they are to be run
again on it.

**Results at `77123bd7c3`, the follow-up's head (2026-11-26, the lead, each run once).**
- On the B50, the device test, its opt-out registration and `test-sycl-bf16-mul-mat-backend` pass. On the B70 the
  device test passes, its strided, three-plane and walk-cap cases included. No kernel faults.
- Inkling long prompt on the B70: the BF16 dense device time is about 442 ms (the oneDNN GEMM unbatched 233 ms and
  batched 141 ms, `mulmat.bf16_onednn.act_to_bf16` 69 ms), against the 1,100 ms bar: pass.

The commit after the second review changes the route's decline WARNs and when it counts an under-estimate, not its
hot path. Its device test differs only in the layout constants' names.

### Task 23: The XMX-v2 prompt attention kernel multiplies P by V on the matrix engine (written 2026-11-26)

**Track:** S3-prompt. **Base:** `482bd96b66`. **Branch:** `task/inkling2-t23`.

Every Inkling prompt micro-batch takes `xmx_v2_f16_ncols16_large`: the attention sinks keep oneDNN SDPA off it, and
llama-graph pins `GGML_PREC_F32` on every flash-attention node (`src/llama-graph.cpp:3212`, upstream `8841ce3f43`).
Under that pin the leaf multiplied the softmax weights P by V in scalar float FMAs from SLM (2048 FMAs and about 4K
SLM loads per lane per 32-key batch), where its half-accumulator twin does the same work in 16 DPAS. On the B70 the
kernel took 7.7 s of the 4,737-token prompt (480 calls).

**Checkpoint (2026-11-26) and the lead's ruling.** Four steps, each a new dispatch name and its own ruling, S2 to S4
after S1 merges: S1 P·V on XMX with a float accumulator (below); S2 vectorised K/V copies into SLM (bit-identical);
S3 more query rows per work-group (ncols32, 4 sub-groups of TM8; TM16 stays off for the dqp2 hang); S4 a
work-group-uniform skip of 32-key tiles that are -inf for every row (a bound of at most 1.37x on Inkling). The end
state, a kernel modelled on `fattn-dpas.cpp` with GQA rows and 16 sub-groups, is a separate task.

**S1 (this commit set).** A leaf template flag `f32_sv` (default false) in `fattn-xmx-f16-v2.hpp`, set only by
`launch_fattn_xmx_v2_f16_f32sv`, which only the `ne01 > 16` arm of the v2 ladder in `fattn.cpp` calls under a float
accumulator. Dispatch name `xmx_v2_f16_ncols16_large_f32sv`. VKQ and the running max and sum stay float; P is stored
to the S region as a half pre-scaled by 2^15 (`XMX_V2_F32SV_P_SCALE`); S·V is a `joint_matrix` half x half -> float
multiply-add into VKQ; `#pragma unroll` on its d_tile loop keeps the VKQ index constant so VKQ stays in registers;
the output multiplies 1/KQ_sum by 2^-15 once. KQ_sum stays the sum of the unscaled p, and every rescale of VKQ and
KQ_sum (the tile step and the sink step) multiplies both by the same factor, so the scale cancels only at the output.
The force path, the TM16 variant (the `tm16` reproducer) and the `ne01 <= 16` arms compile unchanged; f32_sv has no
TM16 instantiation, so under `GGML_SYCL_FA_XMX_V2_VARIANT=tm16` the arm names the leaf that runs,
`xmx_v2_f16_ncols16_large` (`fattn_xmx_v2_f32sv_leaf_runs`; S1 itself named it `_f32sv` there, fixed by the S1
review commit).

**Precision.** `GGML_PREC_F32` constrains the accumulator, not the operand types: `ggml.h:1325-1336`
(`ggml_prec_set_acc`, "requires accumulation of the results in F32"); operand precision is the separate
`ggml_prec_set_src` (`ggml.h:1338-1356`). P in F16 into an F32 accumulator is what the other backends do under the
same pin, and what this fork's other attention paths already do:
- Vulkan: `ggml-vulkan.cpp:6824-6836` (`ggml_vk_prec_allows_f16acc` turns off only the f16 accumulator);
  `flash_attn_cm1.comp:53`, `:483`, `:588` (P in shared memory as the f16 type, then a cooperative-matrix load).
- CUDA: `fattn-mma-f16.cuh:1016-1020` (P converted to half2 for the MMA; the kernel does not read the op's prec).
- This fork's oneDNN SDPA: `fattn-onednn.cpp:808` (the probabilities tensor takes the query's data type, F16 under
  every Mistral PP512).
- This fork's quantised DPAS kernel: `fattn-dpas.cpp:180-181` (P stored as f16, O accumulated by f16 DPAS).
- The CPU reference (`ggml-cpu/ops.cpp:9060-9198`) keeps P and VKQ in F32; the leaf already rounds Q*scale to half
  before Q·K (Phase 0), which costs more than the rounding of P (u = 2^-11, unbiased, an NMSE near 1e-7 against the
  5e-4 bound). BF16 P is out: V is F16, the matrix combinations pair like types, and its u is 8x worse.
Subnormals: unscaled, p in [2^-24, 2^-14) (about exp(-16.6) to exp(-9.7)) is a half subnormal and p below 2^-25
(about exp(-17.3)) rounds to 0, and whether the conversion or the DPAS flushes the subnormals on Xe2 is not verified.
The 2^15 pre-scale makes every kept p (at least 2^-29) a normal half and keeps p = 1 at 32768, below the half maximum.
(This section's first version and the message of `fbece03f8b` gave the subnormal range as [exp(-20), exp(-9.7)]: the
lower bound was wrong.)

**Tests (RED first).** `tests/test-sycl-fattn-masked-nonfinite.cpp`: the noonednn rows of `d128_pp72` and
`d128_pp72_row1_masked` move to the new name. Two new cases, each on the noonednn arm and on the force-tile arm (the
tile kernel keeps P in float: the control):
- `d128_sinks_window`: GQA 3, one mask per query head (a 512-cell sliding window plus a finite per-head bias), sinks,
  a ragged 179-row micro-batch over 1,536 cells, all poison variants. The window kills the 25 tiles below cell 800.
- `d128_tail_mass`: Q = 0, cell 0 with mask 0 and V = 0, 4,096 cells with mask -10 (weight 4.54e-5, a half
  subnormal) and V = 1, so the tail is the whole output (0.05-0.12 per element). It guards the removal of the 2^15
  pre-scale on hardware that flushes half subnormals: such a kernel gives an all-zero row and an NMSE of 1, while
  rounding a kept subnormal costs at most 6.6e-4 of the tail. It cannot fail on the shipped leaf, whose pre-scale
  makes this weight 1.49, a normal half, and it has no positive control on Xe2: whether the B50 and B70 flush half
  subnormals there has not been measured. There is no test-only switch to force a flush: the harness links the
  shipped backend, so a switch would need an environment variable or a second build target.
The new rows' kernel names were predicted, then observed on both cards at `d135812c1`. The S1 review added leaf
coverage (rows predicted then, observed on the B70 at `0ad930f0eb`, see the branch acceptance result below):
`d256_pp72`, `d128_pp72_softcap` and `d256_pp72_softcap` on the noonednn arm and
`d64_sinks_pp32`, `d64_sinks_pp32_softcap` on the noesimd arm, all with F16 Q and each with a force-tile control,
plus two `test-backend-ops` eval cases for the F32-Q softcap leaves at D=256 and D=64 (the D=64 one with ALiBi, which
keeps the D=64 batched paths off it). `tests/test-backend-ops.cpp` gains two perf cases (hs
128, 8 KV heads, GQA 3, 4,864 keys, a 512-row batch, mask, sinks; prec F32 and UNDEFINED), selected with
`-o FLASH_ATTN_EXT -p 'kv=4864'`. Their mask is the default random one, mostly live, so S4 needs its own geometry.

**S1 acceptance (lead runs, each once unless an ABBA pair).** The masked-nonfinite noonednn and force-tile arms green
on both cards; `test-backend-ops -o FLASH_ATTN_EXT` on the B70 and the B50 with no case changing from the base; the
F32 perf case at least 1.8x faster than the base; on the 4,737-token Inkling prompt, `fattn.compute.xmx_v2` device
time at least 1.8x lower in the kernel profile and pp not slower in an interleaved pair; the long-arm text byte-equal
run to run and read for sense; the Inkling perplexity A/B within noise; the Inkling gate on all three setups, the
Mistral B70 and GPT-OSS B50 gates; the two contract sweeps with no new red.

**S1 result and the revised ruling (2026-11-26).** S1 was correct on both cards: the masked-nonfinite noonednn and
force-tile arms passed, `test-backend-ops -o FLASH_ATTN_EXT` passed 1350/1350, and no fault line was logged. On the
B70, `fattn.compute.xmx_v2` on the 4,737-token prompt went from 7,695 ms to 5,515 ms over 480 launches (1.40x; pp
119.6 t/s), short of the 1.8x bar above. The lead's ruling replaces that bar: S1 stays as committed and does not merge
alone, and the branch continues with three steps, each its own commit with its RED (a new dispatch name) and the
existing guards green:
- S2: the K/V copy into SLM in 16-byte vectors where the rows allow it, bit-identical to the scalar copy, with an
  alignment check and the scalar copy as the fallback, plus an L1 prefetch of the next batch's K/V rows (clamped to
  the KV extent like the copy) instead of a second SLM buffer (`fattn-dpas.cpp:384-392` is the in-tree precedent).
  Dispatch name `xmx_v2_f16_ncols16_large_f32sv_v8`; unaligned rows keep `_f32sv`.
- S3: ncols32 on the large arm, 4 sub-groups and the S region in half, so one K/V tile serves 32 query rows.
- S2b: sub-group barriers in place of the two work-group barriers inside the kv_tile loop that guard only a
  sub-group's own tile_S rows; a barrier that guards the shared K/V copy stays a work-group barrier.
Branch acceptance: `fattn.compute.xmx_v2` device time at most 3,100 ms on the 4,737-token Inkling prompt (at least
2.5x below 7,695 ms), correctness as for S1 on both cards, and at merge the model gates and an interleaved pp pair. The
ruling names S2, S3 and S2b; S4 stays as described in the checkpoint above.

**S2 (2026-11-26).** Why S1 gave 1.40x, derived from the code and not measured: per sub-group and 32-key batch at
D=128, the scalar K/V copy issues about 512 two-byte memory messages, about four in five of all the sub-group's memory
messages, and S1 did not touch it; one work-group holds 22 KB of SLM, so a core keeps only about 10 threads resident (4
if the core has 64 KB, the unverified B580 figure), too few to hide those messages. S2 adds the `kv_v8` leaf of the
f32_sv kernel (`xmx_v2_f16_ncols16_large_f32sv_v8`): when `fattn_xmx_v2_kv_rows_v8()` finds K and V both F16, both
base pointers and all six strides on 16-byte bounds, the copy moves 16-byte chunks (32 load messages per sub-group and
batch, and 32 to 128 dword-store messages depending on whether IGC merges them, unverified), zeroes a dead cell's
non-finite V halves bit for bit as the scalar copy does (`fattn_v8_zero_if_dead`), and prefetches the next batch's K/V
rows to L1 after the copy barrier, clamped to `ne11` and to each row's last byte. Unaligned rows keep the scalar copy
and the name `_f32sv`. The P tile is loaded once per kv_tile in the TM=8 matrix-engine S·V bodies (f32_sv and the half
accumulator's), so GPT-OSS's `xmx_v2_f16_pp_ncols32` is recompiled too. The TM=16 half leaf, the hang reproducer,
keeps its in-loop load: S2 moved it as well, and the S2 review fix put its code back. The masked-nonfinite harness
compares `d128_pp72` (`_v8`) with `d128_pp72_kv_unaligned` (scalar copy, same inputs) bit for bit. The first device
run of `d128_pp72_kv_unaligned` aborted in the harness, before any kernel: it allocated the K/V views as tensors of
their own. The fix allocates their parents and checks that the views start off a 16-byte bound. The acceptance run
must confirm with `GGML_SYCL_FA_DISPATCH_DEBUG=1` that the Inkling prompt ran `_f32sv_v8`; it has not yet (see the
branch acceptance result below).

**S3 (2026-11-26).** The ne01 > 16 arm under a float accumulator launches the f32_sv leaf at ncols=32: four TM=8
sub-groups per work-group share each K/V batch in SLM, and the S region is half-sized (`fattn_v2_slm<..., s_half>`),
because that leaf writes P only as a half. Names: `xmx_v2_f16_ncols32_large_f32sv_v8` and `_f32sv`.
`GGML_SYCL_FA_XMX_V2_VARIANT=tm16` keeps the TM=16 leaf at ncols=16 (`xmx_v2_f16_ncols16_large`), the geometry of the
hang it reproduces. Derived, not measured: 26 KB of SLM per work-group at D=128, so 16 resident threads per core at
128 KB of SLM (10 at S2) and 8 at 64 KB (4 at S2); the half S region alone changes neither count at D=128 (28 KB with a
float one gives the same), only at D=64. Each K/V batch now serves 32 query rows, which halves the kernel's global K/V
reads and its copy messages per query row; the number of threads launched does not change. Two costs: a cell masked
for only some rows keeps a non-finite V, and the NaN it spills into the rows that mask it (a deliberate deviation, see
`fattn_mask_is_dead_for_rows`) now reaches up to 32 rows of a work-group, where it reached 16. And S2's `kv_v8` twin
doubled the f32_sv leaves from 12 to 24 (three head sizes, two Q types, softcap on or off), each a separate device
compile in the link; S3 instantiates them at ncols=32 only, so the count stays 24. The link time it adds is not
measured.

**S2b (2026-11-26).** In the f32_sv leaf the barrier between the softmax (P into tile_S) and S·V is a sub-group
barrier. It is one statement in the kv_tile loop, run twice per 32-key batch (the "two barriers" of the ruling), and
it guards only the sub-group's own tile_S rows: between the K/V copy barrier and the end-of-batch barrier a sub-group
writes and reads only its own eight tile_S rows and only reads tile_Q, tile_K and tile_V. The copy barrier and the
end-of-batch barrier (the next copy overwrites tile_K and tile_V) stay work-group barriers on every leaf, and the
other leaves keep their in-loop work-group barrier. No name change and no new hang path, so no dispatch suffix.

**Branch acceptance result (lead, `0ad930f0eb`, 2026-11-26; each run once, no kernel fault).** Correctness: the
masked-nonfinite noonednn, noesimd and force-tile arms passed on both cards (the B50's per-case log was not kept, so
there the evidence is the arms' expected-kernel check passing), and `test-backend-ops -o FLASH_ATTN_EXT` passed
1352/1352 on both. On the B70 the `_v8` against scalar-copy comparison found 0 of 294,912 values different in all
seven input sets (clean, k_poison, v_poison, k_partial, v_partial, v_underflow, neginf_qk; not compared under
force-tile), and the kernels were observed by name: on the noonednn arm `xmx_v2_f16_ncols32_large_f32sv_v8` for
`d128_pp72`, its row1_masked, softcap, sinks_window and tail_mass cases and both `d256_pp72` cases, `_f32sv` for
`d128_pp72_kv_unaligned`, `xmx_v2_f16_ncols16` for `d256_pp16` and `xmx_v2_f16_pp_ncols32` for both `d64_sinks_pp72`
cases; on the noesimd arm `_f32sv_v8` for both `d64_sinks_pp32` cases and `xmx_v2_f16_ncols8` for `d64_sinks_mq4`;
`force_tile_f16` for every force-tile case. In the `kv=4864` perf cases on the B70, all 32 dispatch lines printed
(the print's default cap) name `_f32sv_v8`. Speed: on the 4,737-token Inkling prompt on the B70, `fattn.compute.xmx_v2`
took 2,131 ms per pass (480 calls, mean 4.44 ms), against 7,704 ms at the base (7,695 ms in the S1 comparison) and
5,515 ms at S1, so the 3,100 ms bar is met (3.6x); prompt eval ran at 181.7 t/s under the profiler. Gap: that run
does not show which leaf the Inkling prompt took. The prompt launcher labels every leaf it runs
`fattn.compute.xmx_v2` (`_f32sv_v8` and `_f32sv` alike), and `GGML_SYCL_FA_DISPATCH_DEBUG=1` prints only the first
32 dispatches (`GGML_SYCL_FA_DISPATCH_DEBUG_LIMIT`, default 32), all of them warm-up decode (ne1 = 1, `esimd_f16`).
No code change closes it: one rerun with `GGML_SYCL_FA_DISPATCH_DEBUG=1 GGML_SYCL_FA_DISPATCH_DEBUG_LIMIT=1000000`
(the limit the masked-nonfinite harness sets for itself) prints every dispatch. Still owed at merge: that rerun, the
Mistral B70 and GPT-OSS B50 gates (running when this was written), and the interleaved pp pair.

### Tasks 22a and 23 on master (lead, 2026-11-26)

**What.** `feat/inkling2` merged Task 22a (`7a0c6ad41f`) and Task 23 (`85be715449`), regenerated the inventory at
`753da57b1b`, then merged `fork/master` `1b601f5d0b` (the Qwen line) at `2a69aea88b`. `fork/master` and
`feat/inkling2` were fast-forwarded to `2a69aea88b`. Each device run below ran once, B70 = `level_zero:0`,
B50 = `level_zero:1`, and pp / tg are in t/s.
- *At `753da57b1b`.* What Task 23 left owed is closed:
  - The full-dispatch rerun (`GGML_SYCL_FA_DISPATCH_DEBUG_LIMIT=1000000`) shows all 480 prompt attention dispatches
    taking `xmx_v2_f16_ncols32_large_f32sv_v8`.
  - The Mistral B70 and GPT-OSS B50 gates pass.
  - The kernel profiler's device time on the 4,737-token prompt is 9.96 s per pass, down from 15.5 s.
  - Perplexity on the plan's text: Inkling B70 7.5959 and B50 7.5952 (base 7.5792 and 7.5837, +/- 0.247), Qwen3.6
    15.7615 (base 15.7422).
  - The long arm on the B70 is 231.1 / 26.0, against 159.9 / 26.0 at `c980e74247`.
- *At `2a69aea88b`.*
  - Gates: Inkling passes on the B70, the B50 and both cards. Mistral B70 passes. The GPT-OSS count gate is 1 on the
    B50 and on the B70.
  - Inkling B70 perplexity is 7.5959.
  - Static-storage audit `--check` and `--check-classification` rc 0.
  - The two fixed sweeps show only reds that are red on master. `test-sycl-runtime-registry-index-source` is green
    again.
  - The kernel log shows no reset.
  - The long arm on the B70 is 251.6 / 28.2, and its text is byte-equal to `753da57b1b`'s. On the B50 alone it is
    20.6 / 7.5, against 19.0 / 7.4 at `1b601f5d0b`. Peak host backing is 17 GiB on every arm.
- *Interleaved ABBA against `1b601f5d0b`, `llama-bench -p 512 -n 128`, 8 repetitions per arm, no builder in 256
  samples, medians a / b / b2 / a2:*

  | model, card | pp | tg | verdict |
  |---|---|---|---|
  | Mistral, B70 | 3338.7 / 3341.6 / 3346.4 / 3340.2 | 111.67 / 111.84 / 111.82 / 111.73 | equal |
  | GPT-OSS, B50 | 868.0 / 863.9 / 861.6 / 863.3 | 40.19 / 40.04 / 39.91 / 39.93 | MIXED, within 0.5% |
  | Inkling, B70 | 267.7 / 402.5 / 401.0 / 267.0 | 30.47 / 30.38 / 30.37 / 30.18 | pp +50%, tg noise |
  | Inkling, B50 tg | | 10.99 / 11.50 / 11.38 / 11.40 | MIXED, merged faster |

  None is a regression under the scoring rule: both merged medians would have to be below both base medians.
- *What is left on the B70 long prompt (profile at `753da57b1b`).*
  - The BF16 experts (`mulmat.moe.bf16_direct`) take 3.97 s: 88 nodes at about 45 ms, one work-group per (token,
    expert) pair.
  - Prompt attention takes 2.13 s.
  - The NVFP4 executor's GEMMs take 1.83 s.
  - The executor's per-expert stage rows (`moe.pp.stage.scatter`, `.act`, `moe.pp.dequant.nvfp4`) are about 96,500
    each per pass.
  - The wall time is about 18.8 s against 10 s of device time. That host share is not attributed yet: whether the
    stage rows are separate submissions, and the host time of an unprofiled run, are read before any task is
    written for it.
  - Next task: the BF16 experts take a prompt GEMM (Task 24).

### Task 24: A BF16 expert prompt node is grouped oneDNN bf16 GEMMs on the experts as loaded (written 2026-11-26)

**Track:** S3-prompt. **Base:** `5fe78f15ac` (`feat/inkling2`). **Found by:** the long-prompt profile above.
`mulmat.moe.bf16_direct` is 3.97 s of the 9.96 s of device time on the B70: 88 prompt nodes (Inkling's blocks
20-23, gate_up and down, over 11 micro-batches) at about 45 ms each. The NVFP4 nodes of the same shapes cost about
1.9 ms of GEMM each on the grouped executor.

**What exists.** `ggml_sycl_mul_mat_id` sends every BF16 `MUL_MAT_ID` to `ggml_sycl_mul_mat_id_bf16_direct`
(`ggml-sycl.cpp:92399-92404` at the base) ahead of every other route. That route is one kernel launch with one
work-group per (token, expert-slot) pair, reading the experts through the full-local AOS table
(`ggml_sycl_moe_direct_ensure_aos_table`). Its predicate `ggml_sycl_moe_bf16_direct_route_available`
(`:90214`) is shared with `supports_op` (`:133770`). The grouped executor (`try_pp_onednn_f16_batched`, Task 21)
serves NVFP4 and about twenty other types: a host counting sort of the ids, then per active expert a gather of its
rows, a weight plane in the planned ring slot, one oneDNN GEMM, and a scatter. Task 22's probe
(`docs/backend/data/inkling2/t22-probe-b{70,50}-4a0b8b6d2.txt`) shows oneDNN 3.13.2 creating bf16 x bf16 -> f32
strict as `jit:gemm:any` with a 0 B scratchpad, in either orientation. The mixed f32 x bf16 primitives are
reference kernels and must not be used.

**Intended design, to be confirmed or corrected at the checkpoint.**
- A prompt BF16 node (`ne12 > 1` tokens) whose every expert the plan puts on this card at AOS takes the grouped
  executor with a bf16 weight arm.
- No weight plane and no conversion of the weight. The GEMM reads each active expert where it is loaded, through
  the AOS table's per-expert pointer: layout follows residency, and the loaded layout is the answer.
- The gather writes the expert's activation rows as bf16, rounded to nearest even with
  `ggml_sycl_bf16::f32_to_bf16_rne`, as Task 22 does. The GEMM is bf16 x bf16 -> f32 strict. The scatter writes f32
  to dst as for the other types.
- Decode, and any node the arm declines, keep the BF16 direct kernel unchanged. That kernel stays the only BF16
  route for a decode node and for widths the arm does not take.
- A weight with any expert on the host or on the other card does not change route.

**Checkpoint before any GREEN code (report to the lead, then wait). Read on the base; cite file:line:**
1. The executor end to end for one F16-dequant type: the claim (`moe_mmid_direct_defers_to_executor`, the ring
   weight-slot condition), the ids sort and what it waits on, the per-expert stage kernels (gather, act, dequant,
   scatter), the GEMM call and its orientation, and every allocation and its owner. Say which stages a bf16 arm
   skips, which it changes (the gather's output type), and which it keeps.
2. Whether `DnnlGemmWrapper` (the one Task 22 uses) can take a weight pointer per expert straight from the AOS table
   with the expert's `nb[1]` as its leading dimension, and what the GEMM's dependency on the gather's event is.
3. The seam with the BF16 direct route. Its BF16 short-circuit at `:92399` runs ahead of the executor today, and the
   direct route promises that nothing after it computes a BF16 op. Write the new order and the predicate both routes
   and `supports_op` read, so that an admitted op is still an op some route runs.
4. Whether the ring weight slot is still needed when the arm writes no weight plane. If the claim requires a planned
   slot, how the bf16 arm is admitted without asking the planner for VRAM it does not use.
5. Host cost: the submissions per node for about 110 active experts in this arm, against the direct kernel's one.
   Read the stage labels and say whether each `moe.pp.stage.*` and `moe.pp.dequant.*` profiler row is its own queue
   submission. That is the input to the separate question about the long prompt's host time.
6. Graph recording, the B50 alone (BF16 experts host-pinned), and both cards: what each takes after the change.

**Acceptance (each lead run once, B70 first):**
- The long real-text arm on the B70: pp at least 1.15x the 251.6 t/s of the record above, or the task stops and
  reports why.
- The BF16 expert device time per pass, from the kernel profiler, at most 0.6 s against 3.97 s.
- Text byte-equal run to run. Decode not slower. Peak host backing not higher.
- Inkling perplexity on the B70 within 0.25 of the original 7.5792, not of 7.5959.
- A device test of the arm against the CPU reference at the same NMSE bound as `test-moe-pp-batched-dequant`, on
  Inkling's shapes (gate_up K 2304 by M 2304, down K 1152 by M 2304, 128 experts, top-8, 512 tokens) and on a node
  with experts no token selects. Corrected 2026-11-27: the original text named doubled shapes ("2304 x 4608 gate_up
  and 2304 x 2304 down"), found in review round 3.
- The Inkling gates on the B70, the B50 and both cards. The Mistral B70 and GPT-OSS B50 gates.
- `test-backend-ops -o MUL_MAT_ID` with no case changing on either card.
- The two fixed sweeps with no new red. The interleaved ABBA against `2a69aea88b`.
- No `-ngl`, no context shrink, no allocation outside the unified cache, and no second layout of any weight.
- Host waits (amended after the checkpoint, 2026-11-26): the arm reuses the executor's prompt ids D2H cache and its
  ring-slot claim, the same entry points, waits and count as an NVFP4 node: 88 per long-prompt pass (4 BF16 layers x
  11 micro-batches x the ids wait and down's claim). That is the existing debt the 2026-08-20 no-host-waits ruling
  names, not a new mechanism, and its removal is `llama.cpp-uop2`. The arm adds no other wait: no drain and no
  `wait()` in the gather, GEMM and scatter chain, where every ordering is an event edge, the oneDNN execute deps
  included.

**Checkpoint result (implementer, read-only, 2026-11-26, base `a09e879982`) and what it corrects above.** Cites are
`ggml-sycl.cpp` unless a file is named.
- *The executor end to end (item 1).* For a type in its f16 table (`moe_pp_batched_f16_supports_layout`,
  `moe-mmvq-tables.hpp:330-360`, which has no BF16 entry) the executor claims a prompt node (`:90118-90152`,
  `:90747-90831`). `moe_mmid_direct_defers_to_executor` (`moe-mmvq-tables.hpp:468-470`) is the Q1_0/NVFP4 direct
  route stepping aside, and it asks for a planned ring weight slot because those types write a weight plane. The
  BF16 block (`:92401`) returns before any of it.
  - ids and sort. The ids come through the graph-local D2H cache (`:75315`, its `entry.wait()` at `:75239` and
    `:75251`). The host counting sort builds the row maps (`:99336-99358`), and one H2D puts them in a scoped
    unified temp (`:99359-99398`).
  - Scratch. The slot is admitted (`:100035`), reserved at the planned sizes (`:100063`) and claimed (`:100069`,
    then `:1709`). The claim waits at `:1767` while the slot of the depth-1 ring (`src/llama-model.cpp:561`) is
    busy, and `take_owners` moves the weight, activation and output owners into the claim (`:1974-1982`).
  - Per active expert:
    - a gather to f16 (`:84724-84745`, submitted at `:100290-100313`, `moe.pp.stage.act`);
    - a dequant into the weight plane (`:100319-100346`, `moe.pp.dequant.<type>`);
    - `gemm_batch_strided` per group and phase (`:100563-100705`), then a barrier (`:100709`);
    - a scatter (`:84747-84764`, `:100903-100938`).
  - Completion. The done marker and the claim's record (`:100984-100986`), with the leases held to it (`:101004`).
  - A bf16 arm skips the weight plane, the dequant, the resolved-batch admission and the group split. It changes
    the gather's output to bf16 (round to nearest even) and the GEMM to one bf16 x bf16 -> f32 strict call per
    expert on the loaded weight. It keeps the ids path, the sort, the 64-row rounding, the ring's activation and
    output slots and their claim, the row-map H2D, the scatter, the done marker and the lease retention.
- *Correction: a separate arm beside the direct route, not the executor's body.*
  - Today a BF16 node in the body would fail its graph: the route capability falls through to
    `local-layout-unsupported` (`:42319`), and the retained prompt admission throws (`:93713`).
  - Adding BF16 to the f16 table would make `:42309-42314` answer, but membership fans out further, to:
    - `admits_op` in `supports_op` (`:133769-133772`);
    - the ring-consumer and ring-use tables (`moe-mmvq-tables.hpp:410-450`), and through them the ring plan and
      Task 21's B50 ring drop (d);
    - the weight-slot logic;
    - the Q1_0/NVFP4 typing of `pp_direct_deferred` (`:95560-95574`);
    - source-contract claim (h) (`tests/test-sycl-moe-bf16-direct-source.py:451`).
  - So the arm sits beside the direct route and reuses the executor's pieces.
- *DnnlGemmWrapper (item 2).*
  - `gemm()` (`gemm.hpp:374-399`) takes a weight pointer per call. The arm calls it with:
    - m = ne01, n = the expert's rounded rows, k = ne00;
    - stra1 = nb01 / 2, which is K for the contiguous weight the predicate requires.
    This is Task 22's call (`:81963-81968`).
  - The primitive key holds m, n, k, the strides and ldc (`gemm.hpp:410-428`) in an unbounded map with no
    eviction (`gemm.hpp:230-283`). 64-row rounding gives at most 8 n values per (m, k) at a 512-token micro-batch,
    so 16 primitives for Inkling.
  - Correction: the AOS table is a device-side pointer array (`:73604`, `:74142-74195`). The host takes each
    active expert's pointer from `resolve_moe_storage_record`, the record the table is built from, after
    `ggml_sycl_moe_direct_ensure_aos_table` (`:90181-90204`) has made sure the records exist.
  - Each GEMM's deps are the gather's event, on the in-order compute queue.
- *The seam (item 3).*
  - Order: the BF16 block runs the arm first and the direct route on any decline, and nothing after the block
    computes a BF16 op.
  - `supports_op` keeps `ggml_sycl_moe_bf16_direct_route_available` alone (`:90214`, `:133770`), so the admitted
    set is unchanged and the direct kernel is a route for every admitted op.
  - The arm's predicate is a strict subset of it: a prompt of at least the minimum token count, no recording, a
    planned ring on the device, oneDNN built.
  - At run time it also declines on:
    - an id outside `[0, n_experts)`, which leaves the direct kernel's -1 and bad-id rows;
    - an expert record that does not resolve;
    - an admission, claim or `query_only` failure.
  - Only the scatter writes dst, so a decline before the scatter writes nothing to dst.
- *The ring (item 4).*
  - No weight slot is written, but the arm needs the planned ring's activation and output slots. They already fit
    the arm:
    - the loader sizes the row widths over every MoE expert name, BF16 included (`src/llama-model.cpp:538-547`,
      `:579-580`);
    - per-expert 64-row slots need at most routed + 63 x active rows, under `pp_moe_onednn_packed_rows_at`
      (`moe-scratch-admission.cpp:32-55`): 12,160 of 16,256 rows for Inkling at ub 512.
  - The reservation asks for the planned sizes the NVFP4 nodes already reserve, and the claim hands the existing
    weight owner over unwritten, so the planner is asked for nothing new.
  - The admission refuses a zero weight request (`moe-scratch-admission.cpp:107-110`), so the arm takes a
    weightless admission of its own.
  - A model whose only MoE experts are BF16 plans no ring, and the arm declines there.
- *Host cost (item 5).*
  - Every `moe.pp.stage.*` and `moe.pp.dequant.*` row is its own queue submission:
    - `ggml_sycl_profile_submit` wraps one submit and adds none (`sycl-kernel-profiler.hpp:125-155`);
    - `.act` and `.scatter` are one `queue.submit` per expert;
    - `.dequant.nvfp4` is one converter kernel per expert (`convert.cpp:500-506`), plus a barrier only under the
      profiler when `ext_oneapi_get_last_event` is empty (`:100342-100344`).
  - The record's ~96,500 rows per stage per pass are 44 NVFP4 layer applications x 2 nodes x 11 micro-batches x
    ~100 active experts.
  - Submissions per node:
    - an NVFP4 node: about 310, so about 300,000 per pass;
    - the bf16 arm, with one batched gather and one batched scatter: about 104 per node (1 H2D, 1 gather, ~100
      GEMMs, 1 scatter, 1 marker), so about 9,150 per pass;
    - the direct kernel: 88 per pass.
- *Recording, the B50 alone, both cards (item 6).*
  - Recording: `check_graph_compatibility` keeps a non-quantized `MUL_MAT_ID` out of capture (`:122005-122092`),
    the arm declines under recording, and the direct route still throws there (`:90256-90261`).
  - B50 alone: its plan puts the BF16 experts on the host, so the CPU runs them and the arm is unreachable.
  - Both cards: the card whose plan holds every expert at AOS takes the op, through the arm if its ring is planned
    and the width passes, else through the direct kernel.
  - `test-backend-ops` has no plan, so it never reaches the arm; the new device test is the positive control.

**Lead rulings after the checkpoint (2026-11-26).**
1. Host waits: option (a), with conditions. The arm reuses the executor's ids D2H cache and ring-slot claim, the
   same entry points, waits and count as an NVFP4 node; the 2026-08-20 no-host-waits ruling names the prompt ids
   D2H as existing debt, and this reuses it. It adds no other wait: no drain and no `wait()` in the gather, GEMM and
   scatter chain, and every ordering is an event edge, the oneDNN execute deps included. The count, 88 per
   long-prompt pass, is stated here, and removal is `llama.cpp-uop2`, cited in a one-line comment at the arm's
   claim. The acceptance bullet above says exactly this.
2. The separate arm beside the direct route, reusing the executor's pieces, is approved. The NVFP4 executor, the
   MMVQ tables and `moe-mmvq-tables.hpp` stay BF16-free, and source-contract claim (h) stays.
3. A step 0 bench before GREEN: `tests/test-sycl-bf16-expert-gemm-bench.cpp`, built alone, with no ctest, run once
   by the lead on the B70. It exits nonzero on a failed primitive creation and prints, per n, the device time per
   call (mean and median), the host time per submit and the oneDNN implementation name. Thresholds: a mean device
   time per call at n = 64 above 60 us, or a host submit above 100 us, stops the task with a report; a host submit
   between 40 and 100 us is marginal. GREEN waits for the lead's verdict on it. The B50 does not matter here: on
   the B50 alone the arm is unreachable.
4. One batched gather and one batched scatter launch over all routed rows. The 64-row rounding is the default, a
   named constant, unless step 0 says otherwise. The minimum token count is a named constant set from step 0's
   table.
5. An opt-out, `GGML_SYCL_MOE_BF16_GROUPED=0`, read once and documented in `docs/backend/sycl-env-vars.md`. A
   decline under it counts as a decline, so the arm's run counter shows it.
6. The device test loads a planned model onto a GPU, so it carries the label `model` (with `sycl;moe;device`,
   `level_zero:0`, `RUN_SERIAL`, `SKIP_RETURN_CODE 77`, `TIMEOUT 600`). That keeps it out of Form 2 through
   `-LE '^model$'` with no `-E` change, and `check-ctest-safety-net.sh` must print "safety net intact" after it is
   registered.
- Each per-expert record handle is held until the done event with the leases, and so is the row-map temp.
- The primitive cache stays bounded by construction (the distinct n values at the row rounding, at most 16 for
  Inkling), and a host test checks the planner's distinct-n count.
- RED first: the host planner test and the weightless admission test, each red by a failed assertion, not only by
  a compile failure.

**Step 0 result (lead run, B70, `3b132a14ed`, 2026-11-26): PROCEED.** The output is
`docs/backend/data/inkling2/t24-bench-b70-3b132a14ed.txt` (`rc=0`).
- Every primitive is `jit:gemm:any` with a 0 B scratchpad, and every sampled output matched.
- Per expert at n = 64, 128 distinct experts: gate_up 47.0 us on the device and 20.7 us of host submit; down 25.4 us
  and 18.6 us. That is under both stop thresholds (60 us device, 100 us host) and under the 40 us marginal line.
- A whole node at 512 tokens: gate_up 8.6 ms on the arm (GEMMs plus host submit) against 144.8 ms for the direct
  kernel; down 5.6 ms against 73.8 ms. The arm wins on gate_up from 32 tokens and on down from 64.
- Note (2026-11-27, review round 3): that file was measured at doubled shapes, gate_up M 4608 and down K 2304
  (Inkling's are gate_up K 2304 by M 2304 and down K 1152 by M 2304); the lead's rerun at the real shapes follows.

**Lead rulings after step 0 (2026-11-26).**
- The minimum token count is a named constant of 64: the bench's suggestion, and the width from which both shapes
  win.
- The 64-row rounding stays. At n = 32 the device time per call is 41.7 us against 47.0 us at n = 64, about 11%
  less, which is not worth four times the primitives.

**GREEN (implementer, 2026-11-26): host-verified only. Every device acceptance item above is the lead's.**
- The arm is `ggml_sycl_mul_mat_id_bf16_grouped` (`ggml-sycl.cpp`), after the BF16 direct route. The kernels are
  `moe-bf16-grouped.{hpp,cpp}`, one gather and one scatter submit, and the host plan is
  `moe-bf16-grouped-plan.hpp`. At the seam, the BF16 block tries the arm, then the direct route.
- Every way the arm leaves a node is a decline, and each decline is counted under a reason. The opt-out is the first
  reason. The others:
  - fewer than 64 tokens;
  - no oneDNN;
  - recording;
  - the direct predicate;
  - shape;
  - operands;
  - ids;
  - plan;
  - table;
  - expert;
  - ring unplanned or too small;
  - reserve;
  - slot;
  - primitive;
  - row map;
  - a submit after the first one.
- Declines and the route log:
  - With `GGML_SYCL_MOE_ROUTE_LOG=1`, the route log names the first 16 declines of each reason.
  - A ring the plan sized too small for the node is a WARN, once per process.
  - No ring at all is quiet. That covers a model whose only experts are BF16: its plan is the direct route.
- The device test is `test-moe-bf16-grouped-device`, with labels `sycl;moe;device;B70;model`.
  - It loads planned models through `moe_planned_fixture`. The fixture gains an optional companion tensor, so a
    BF16 model can carry an NVFP4 tensor of the other role in its block. The load then plans the ring, as Inkling's
    NVFP4 layers make it. A BF16-only fixture plans none, and the arm would decline every node.
  - Its cases:
    - gate_up on all 128 experts;
    - gate_up on 40 experts, so 88 experts are selected by no token;
    - gate_up at 64 tokens;
    - gate_up at 63 tokens, which goes to the direct route with `reason=tokens`;
    - down on all experts;
    - the opt-out, as a child process, which goes to the direct route with `reason=opt_out`.
  - Each case is checked against the CPU backend at NMSE 5e-4 per row.
- Contracts updated:
  - `test-sycl-moe-bf16-direct-source.py`:
    - (b) now counts four askers of the predicate;
    - (c) is the block's new body;
    - the new (i) pins the arm: the opt-out read once and asked first, every exit a counted decline, the uop2 comment
      directly before the claim, no wait in the arm or its kernels, the event chain, and the leases, row map and
      slot held to the scatter's event.
  - `check-sycl-dnnl-decline-consumers.py`: the arm is the second `CREATE_FAILURE_DECLINE` caller, with its query
    and run pins.
  - `test-sycl-pp-moe-scratch-admission-contract.py`: the arm is a third reserve site, under the batched executor's
    planned names. Mutants written for the batched executor are applied inside that executor (`mutate_once`),
    because the arm, earlier in the file, spells the same statements.
  - `test-sycl-mul-mat-f32-batched-route-source.py`: the arm is the third caller that passes
    `GGML_SYCL_DNNL_FPMATH_NO_DOWNCONVERT`, beside the f32 batched route and the BF16 weight's oneDNN route. Three
    new mutants make the arm pass the build's math, omit it, or name strict twice.
  - `test-sycl-moe-nvfp4-resident-decode-source.py` (d): the AOS table helper has four spellings: its definition, the
    BF16 direct route's ask, the arm's ask, and the NVFP4 route's.
  - `test-sycl-window-path-submit-census-source.py`: `moe-bf16-grouped.cpp` is in `EXCLUDED_FILES`, for the reason
    `moe-bf16-direct.cpp` is: it runs only for a BF16 expert weight, and the Qwen3.8-Flash-Next packs hold none.
  - The last three were found by a host run of the Python contracts that name the touched identifiers or read the
    touched files, after the GREEN commit's message was written, so that message does not list them.
- Host evidence: 162 registered Python-only contracts were run by name, not the two fixed sweeps, which stay the
  lead's. Every one passes except `sycl-private-cpu-traits-source`, which was red before this task.
  - That test pins 8 `ggml_sycl_get_type_traits_cpu(` calls in `ggml-sycl.cpp`. With its own comment stripper, the
    count is 9 both at base `a09e879982` and at the GREEN commit.
  - `test-skip-policy` was left out because it launches `build/bin/test-autorelease`.

**Review round 1 fixes (implementer, 2026-11-26): the spec review of `a09e879982..9710996f92` failed. Host-verified
only; every device item is still the lead's.**
1. A submission that throws after the first one fails the graph by name and never falls through to the direct kernel.
   - Every submission of the arm is inside one `try`, the row map's copy first, and nothing is submitted before it.
   - Its `std::exception` handler starts with what a decline after a submission does. It submits a marker behind
     everything already submitted, then holds the record leases, the row map and the slot until that marker.
   - It then logs `[MoE] BF16 grouped arm failed after submission: tensor=... device=... stage=... error=...` at WARN.
     It throws `ggml_sycl_fallback_error("BF16 grouped arm: <stage> failed after submission: <what>")`, where the
     stage is the row map copy, the gather, the expert GEMM or the scatter.
   - `graph_compute` prints that error as `recoverable runtime fallback failed: ...` and fails the compute, and the
     process lives. The handler has no `return`.
   - The `catch (const ggml_sycl_fallback_error &) { throw; }` clause before it is the alloc-zone contract's clause
     (g). Nothing in the chain throws that error, so the clause never runs.
   - A submission that declines without throwing still declines SUBMIT, and the direct route runs the node. That
     covers a kernel entry that refuses and a GEMM whose primitive the execute could not create. dst is still
     unwritten, and the queue took the marker.
   - Lead ruling, 2026-11-27: "no fall-through after a failed submission" means a thrown failure, which leaves the
     queue or the library in an unknown state. A refusal that returns a value leaves the queue healthy and dst
     unwritten; everything submitted wrote only the ring planes and the row map, which `abandon()` holds until its
     marker. So these three sites stay `return abandon();` (SUBMIT), and the direct route runs the node.
   - The hold runs once. A decline whose own bookkeeping throws reaches the handler with everything already held. A
     marker the queue cannot take throws its own error out of the handler.
   - A private failpoint, `GGML_SYCL_Q1_NVFP4_TEST_FAILURE_BF16_GROUPED_THROW_AFTER_GATHER` (the q1 seam header),
     throws once at the GEMM stage, after the gather. The device test's case `gate_up-thrown-after-gather` expects:
     - status FAILED, and the failpoint consumed once;
     - the WARN and the fallback line once each, both naming `expert GEMM`;
     - no arm line and no direct-route line;
     - no run or decline counted.
     The next case, `gate_up-after-thrown`, runs on the arm again.
   - A second private failpoint, `GGML_SYCL_Q1_NVFP4_TEST_FAILURE_BF16_GROUPED_DECLINE_AFTER_GATHER`, opens the expert
     GEMM lambda. On a run, never on the query, it makes the GEMM return no event once, as a primitive the query
     admitted and oneDNN cannot create at execute would. So the run after the gather reaches the real
     `if (!gemm_event) { return abandon(); }`. The case `gate_up-declined-after-gather` expects:
     - runs +0, declines +1, SUBMIT +1;
     - the arm's decline line with `reason=submit`, the direct-route line, and no arm line;
     - dst matching the CPU within the same NMSE bound, and no refusal;
     - the failpoint consumed exactly once.
     The next case, `gate_up-after-declined`, runs on the arm again. Every case run without a failpoint must consume
     none.
2. The planned-size admission now runs before the ids, on the routed rows unpadded. No packing is smaller, so the
   admission declines no node it would admit later. A SCRATCH_UNPLANNED decline therefore pays no ids wait. The same
   admission runs again on the packed rows after the plan. The per-node row-count check stays after the ids.
3. The device test reads the arm's counters through the private seam,
   `ggml_sycl_moe_bf16_grouped_test_counters_read`. It returns the runs, the declines under every reason, and the
   declines under the one reason asked for.
   - An arm case must move runs by 1 and declines by 0.
   - A decline case (`tokens`, `opt_out`) must move runs by 0, declines by 1 and its own reason by 1.
   - The route lines stay as a second witness.
   - The test now links `ggml-sycl-private-fixtures`. It has 10 cases and ends
     `PASS: BF16 grouped prompt arm, 10 cases`. Round 1 had 8; the lead's ruling added two, the declined case and the
     arm case after it.
4. Round to nearest even is proved at kernel level, in `tests/test-sycl-moe-bf16-grouped-kernel.cpp` (ctest
   `sycl-moe-bf16-grouped-kernel`, `opencl:cpu`, labels `sycl;moe;bf16;kernel;hostonly`).
   - A table of 27 f32 inputs gives each one's bf16 bits. It covers ties to even both ways, one ulp either side of a
     tie, the largest finite value rounding to infinity, infinities, quiet NaN and signalling NaN made quiet,
     subnormals and zeros. Each must hold for `ggml_sycl_bf16::f32_to_bf16_rne` and for the CPU backend's
     `ggml_fp32_to_bf16`.
   - Every routed row of the gathered plane must equal `f32_to_bf16_rne` bit for bit. The inputs are the table first,
     then random 32-bit patterns. Almost all of them lie between two bf16 values. The exceptions are the table's few
     exact entries: 1.0, the zeros, the infinities and a quiet NaN.
   - The scatter must write the output rows bit for bit. Padding rows and unrouted dst elements stay untouched.
   - Six cases: a broadcast row and a row per slot, Inkling's two shapes, padded strides, and a 70-token case with two
     GEMM widths.
   - Each refusal must leave the caller's event as it was.
   - Positive control: with the gather built to truncate instead, 5 of the 6 cases fail. The sixth reads only 1.0,
     which both roundings give exactly. With the source restored and rebuilt, the test passes.
5. Withdrawn by the lead: the Claude-Session trailer. Co-Authored-By alone is the rule.
- Contracts updated:
  - `test-sycl-moe-bf16-direct-source.py`:
    - (i) now orders the routed-rows admission before the ids, the ids refresh once and before the plan, and the
      packed-rows admission after the table.
    - The new (j) pins the hold to a marker, the one `try`, and the handler with no way back to the direct route.
      After the ruling it also pins the declining failpoint: once, opening the expert GEMM lambda, private builds
      only, on a run and never on the query, returning no event. It has 28 mutants, 5 of them for that failpoint.
  - `scripts/check-sycl-dnnl-decline-consumers.py`: its pin on the expert GEMM lambda's opening now includes the
    declining failpoint.
  - `test-sycl-pp-moe-scratch-admission-contract.py`: the arm's refusal and its latched WARN now go through
    `admit_planes`.
  - `docs/backend/sycl-static-storage-inventory.csv` is regenerated. Its one new row is the handler's `thread_local`
    message, `bf16_grouped_failure`.
- Host evidence for this round:
  - The build: `ggml-sycl`, `test-moe-bf16-grouped-device`, `test-sycl-moe-bf16-grouped-kernel`,
    `test-moe-bf16-grouped-plan`, `test-moe-scratch-admission` and `test-moe-pp-staging-refusal`, `BUILD_RC=0`. Both
    backend objects, the shipped one and the private-fixture one, were rebuilt after the last source edit.
  - `sycl-moe-bf16-grouped-kernel` passes on `opencl:cpu`. Its truncation control is described in item 4.
  - Linkage, read with `readelf` and `nm`, without running anything:
    - `test-moe-bf16-grouped-device` does not list `libggml-sycl` in NEEDED, the same set as
      `test-moe-pp-staging-refusal`;
    - it defines the counter reader and the failpoint itself;
    - the shipped DSO exports no test symbol.
  - `scripts/check-ctest-safety-net.sh --build-dir build` prints "safety net intact".
  - The static-storage inventory's generate, `--check` and `--check-classification` all return 0.
  - 244 registered tests were run by name, `-j 4`. They are:
    - the 236 Python-only contracts that read a file this round touched;
    - four contracts that only parse the build's registration (`test-sycl-cmake-dl-link-source`,
      `test-sycl-gate-registration-audit`, `test-sycl-gate-registration-census`, `test-sycl-guarded-tests-source`);
    - four host binaries: `sycl-moe-bf16-grouped-kernel` and `sycl-moe-bf16-direct-kernel` on `opencl:cpu`,
      `sycl-moe-bf16-grouped-plan` and `sycl-moe-scratch-admission`.

    242 pass, and none was skipped or not run. The two reds are not this round's:
    - `sycl-private-cpu-traits-source` fails its trait call-site inventory. This range changes no call of
      `ggml_sycl_get_type_traits_cpu`, and each file's count is the same at the base, `a09e879982`.
    - `test-skip-policy` fails two checks on a literal 77 used as a skip exit. They name 12 files between them: 8
      with `return 77;` or `std::exit(77);`, and 12 with a bare 77. None of the 12 is in this task's diff from
      `a09e879982`. The test should not have been selected: its environment names `build/bin/test-autorelease`,
      and the selector read only the command and the script. That binary exits 77 in `common_get_model_or_exit`,
      before `llama_backend_init`, so no device was opened.
    - The sweep began before `2b9ea9c782`, which rewords comments in `ggml/src/ggml-sycl/CMakeLists.txt` and the
      kernel test. The 66 selected contracts that read CMake or the kernel test were therefore run again at that
      commit. 65 pass; the one red is the traits inventory above. `clang-format-19 --dry-run -Werror` is clean on the
      kernel test.
  - The four artifact-inspection tests were run by name. They only run `nm` or `strings` on built files.
    - `sycl-unified-private-seams` and `sycl-retained-publication-no-export` pass.
    - `sycl-private-carrier-linkage` and `sycl-staging-failpoint-no-export` fail only on binaries this worktree never
      built (16 of the carrier test's 49). Every carrier binary that exists passes. Both need the lead's full build.
  - Host evidence after the lead's ruling, at `a80eefadec`:
    - The build: `ggml-sycl`, `test-moe-bf16-grouped-device` and `test-moe-pp-staging-refusal` (the seam header
      changed), `BUILD_RC=0`. Both backend objects and both test objects are newer than their last edited source.
    - `test-moe-bf16-grouped-device` still lists no `libggml-sycl` in NEEDED, the same set as
      `test-moe-pp-staging-refusal`. The shipped DSO exports no test or failpoint symbol.
    - The static-storage inventory is regenerated; only line numbers change. `--check` and `--check-classification`
      return 0.
    - The same selection was run again by name, without `test-skip-policy` and with the four artifact tests added:
      247 tests. 244 pass, and none was skipped or not run. That includes `test-sycl-moe-bf16-direct-source` (130),
      `test-sycl-dnnl-decline-consumers` and `test-sycl-static-storage-audit`. The three reds:
      - `sycl-private-cpu-traits-source`: the inventory above, unchanged.
      - `sycl-private-carrier-linkage` stops at its first missing binary. 16 of its 49 carriers were never built in
        this worktree. Run on the 33 that exist, it passes all 33.
      - `sycl-staging-failpoint-no-export`: its export check passes (no `failpoint` symbol in the shipped DSO). Its
        positive control needs `test-sycl-staging-replacement-failpoints`, which this worktree never built.
  - Not run here, as the lead's: `test-moe-bf16-grouped-device` (10 cases), every other device test, and the two fixed
    sweeps.

**Review round 2 fixes (implementer, 2026-11-27): the review of `a09e879982..4951bde2f1` passed spec, and passed
quality with minors; every item is fixed below.** The fixes were written and committed while the lead held builds for
another session's quiet host. Each C++ change is checked with `clang-format-19 --dry-run` and pinned by the Python
contracts. The builds and the host tests ran after the lead's "builds GO", and their results end this record.
- S1. The registration of `test-moe-bf16-grouped-device` names both private failpoints and every case, eleven of them.
- Q1. An eleventh device case, `gate_up-hot-expert`, has 512 tokens, and slot 0 of every token picks expert 5. The
  other slots stride the other 127 experts, 18 apart.
  - Expert 5 routes 512 rows, a GEMM width of 512. Every other expert routes 28 or 29, a width of 64. So one node
    takes two widths, with all 128 experts active and 8640 packed rows, within the 16256 the ring is planned for.
  - It draws its inputs from its own generator, so every other case keeps the inputs it had.
  - Every arm case's route line must now name `widths=<n>` as well as its experts. The test counts the widths from
    the ids (each active expert's rows rounded up to 64), not from the arm's plan, and the hot case requires two.
  - The test ends `PASS: BF16 grouped prompt arm, 11 cases`.
- Q2. The hold is an RAII guard, `moe_bf16_grouped_hold`, made in the submit helper immediately before its one `try`.
  - It is made before the `try`, not at its top, so the `std::exception` handler can still hold first, explicitly.
    The handler's call and the destructor's are the same idempotent hold.
  - Its constructor marks the claim used.
  - `hold_until(event)` publishes the record leases until the event and records the slot on it.
    `hold_until_marker()` does the same behind a marker submitted after everything. Either runs once.
  - The destructor holds to a marker on any exit that has not held, including the rethrown
    `ggml_sycl_fallback_error`. The rethrow clause keeps its `throw;`.
  - Contract (j) pins the guard, its three members and the declaration's place.
- Q3. No throwing publication can release a lease.
  - The guard publishes through `retain_handles_until_event_or_keep`, which leaves the leases as they were when it
    throws.
  - The success tail publishes through the same guard, inside the `try` at the stage `handle retention`. A throw
    there reaches the handler, which holds the leases until a marker.
  - When the marker or the publication throws in the destructor, the leases go to `keep_handles_after_failed_wait`.
    They are kept, never released. No drain and no wait was added.
    - Corrected 2026-11-27 (review round 3): except when the leak allocation fails too; the leases are then released
      with the arm's vector and the handler reports it at ERROR (see round 3's M1).
- Q4. The ring-slot claim is a static helper, `ggml_sycl_moe_bf16_grouped_claim_slot`.
  - A one-line comment before it cites `llama.cpp-ff54`: one shared helper for the three ring-slot claim sequences,
    done with or after `llama.cpp-uop2`.
  - The batched executor's two claim sites are unchanged.
  - The `llama.cpp-uop2` comment still directly precedes the claim, inside the helper.
- Q5. The arm's body is in three helpers above it: the claim; `ggml_sycl_moe_bf16_grouped_query_widths`, one
  `query_only` GEMM per distinct width; and `ggml_sycl_moe_bf16_grouped_submit`. The submit helper holds the row map's
  copy, the gather, the GEMMs, the scatter, the `try` with its two handlers, and the guard.
  - The arm maps each helper's `false` to its counted decline (`SCRATCH_SLOT`, `PRIMITIVE`, `SUBMIT`). It has no `try`
    of its own.
  - The expert GEMM lambda stays in the arm. `test-sycl-mul-mat-f32-batched-route-source.py` pins the arm's one
    `DnnlGemmWrapper::gemm(` with `GGML_SYCL_DNNL_FPMATH_NO_DOWNCONVERT`.
  - The row map joins the record leases once, in the arm, before the submissions.
- Q6 to Q9, the docs, are in `0335202533`.
  - Q6: the memory design names the arm a third claimant of the ring that plans nothing: it writes no weight plane,
    and it declines quietly where no ring is planned. Inkling's BF16 experts ride the ring its NVFP4 layers plan.
  - Q7: the canonical architecture names `pp_moe_onednn_admit_weightless_scratch` and its quiet `MISSING_PLAN`.
  - Q8: the env-vars row and this task's header say a decode node is declined first, as `tokens`, and runs on the
    direct route, and the opt-out is read with `atoi`. The sibling rows are unchanged.
  - Q9: the header says the step-0 bench timed the GEMMs and their host submits alone, not the gather, the scatter or
    the two host waits.
- Q10. The two mutants that swap the GEMM's math mode and its create-failure mode use real enumerators:
  `GGML_SYCL_DNNL_FPMATH_BUILD` and `GGML_SYCL_DNNL_CREATE_FAILURE_THROW`.
- Q11. The plan test's width bound counts the two shapes' primitive keys, (m, width) pairs over m 4608 and 2304. It
  requires at most 8 per shape and at most 16 together (`0335202533`).
  - Corrected 2026-11-27 (review round 3): m 4608 was a doubled shape. Inkling's two expert shapes both have m 2304
    and differ in k (2304 and 1152). Round 3's M2 below replaced this bound with one on the union of the widths.
- Q12. The plan test has a hand case of duplicate picks, ids {2,2, 0,2}. A 64-token node whose picks repeat gives two
  widths, more than ceil(64/64). The bound "at most ceil(n/align)" is stated for distinct picks only (`0335202533`).
- Q13. `test-sycl-bf16-expert-gemm-bench` is `EXCLUDE_FROM_ALL`: the lead builds it by name.
- Q14. Names and cleanups.
  - `moe_bf16_grouped_build_plan` is `moe_bf16_grouped_plan_build`, and `ggml_sycl_moe_bf16_grouped_decline` is
    `ggml_sycl_moe_bf16_grouped_note_decline` (`0335202533`).
  - The WARN and the fallback error say "failed at submission". The round 1 record above quotes the old text.
  - `src1` is declared only under the oneDNN branch, and `g_moe_bf16_grouped_runs` is `[[maybe_unused]]` for the
    build without oneDNN.
  - A comment by the expert GEMM says why padding rows are harmless. They may hold stale or NaN activations, but each
    output column depends only on its own activation column, and the scatter never reads a padding row's output.
- Contracts updated:
  - `test-sycl-moe-bf16-direct-source.py`: (i) and (j) are rewritten for the helpers and the guard.
    - (i): each helper is defined once above the arm and called once from it. The claim and query helpers are pinned
      whole. Forbidden spellings are checked in the arm, the helpers and the guard, and the order in each body.
      The `llama.cpp-ff54` comment must directly precede the claim helper.
    - (j): the guard's members, the hold made first and before the `try`, and the arm with no `try`. The `try` ends
      in the hold on the scatter's event, and nothing after the handler.
    - 89 arm mutants (48 for (i), 41 for (j)), 158 cases in all.
  - `scripts/check-sycl-dnnl-decline-consumers.py`: the query pin follows the query into its helper, and the arm pins
    the call. Two new mutants: the arm going on after its width query declined, and reading a passed query as a
    decline. 223 mutants killed.
  - `test-sycl-pp-moe-scratch-admission-contract.py`:
    - It reads the claim and submit helpers, and takes the claim helper as a callee of the arm's ring depth.
    - The generation and rollback check moves to the helper. The helper's `depth` must be its parameter and its three
      uses (the claim, the rollback and the binding), so a depth written in the helper fails it.
    - Two new escapes: the arm claiming at a grown depth, and the helper growing its depth.
    - Its docstring's count of checks that fail against the pre-ijla tree is 24, not 18. It was 19 at the base, and
      Task 24's five arm checks fail there too.
  - `docs/backend/sycl-static-storage-inventory.csv` is regenerated. The handler's `thread_local` now sits in the
    submit helper, and the decline logger's row names `ggml_sycl_moe_bf16_grouped_note_decline`. `0335202533` had
    left the old name in the inventory.
  - `scripts/sycl-alloc-zone-contract/allowlist.json` (`1b34e95659`), found by the full run below. Clause (g) took the
    guard's destructor handler for a new `catch (...)` with no `ggml_sycl_fallback_error` rethrow before it, and the
    ten alloc-zone tests went red at `7bf59a61b4`.
    - The handler cannot swallow a planned refusal. Its `try` holds one marker submit, the store's publication and the
      claim's record, and none of them throws `ggml_sycl_fallback_error`. A rethrow out of a destructor would
      terminate.
    - It is the permanent exemption `E-MOE-BF16-GROUPED-HOLD`, with `count` 1, on the pattern of
      `E-MOE-RESIDENT-DECODE-RETENTION-DRAIN`. `E-MEM-HANDLE-KEEP-AFTER-FAILED-WAIT` names the hold as its second
      caller.
- Host evidence taken under the hold, with nothing compiled:
  - `clang-format-19 --dry-run -Werror` is clean on every C++ hunk of the round: `ggml-sycl.cpp` checked by `--lines`
    over the round's hunks; the device test, `moe-bf16-grouped-plan.hpp` and the plan test checked whole.
  - The logs of the runs in this list were deleted with the scratch directory, so every count in it is not logged.
    The review round 3 record below cites saved logs for the reruns that supersede these counts.
  - Contract results (not logged):
    - `test-sycl-moe-bf16-direct-source.py`: 158 passed.
    - `check-sycl-dnnl-decline-consumers.py`: PASS, 223 mutants killed.
    - The scratch-admission contract: PASS on 37 checks, and its self-test kills its 14 mutants.
    - The inventory: `--output`, `--check` and `--check-classification` all return 0.
    - `test-sycl-static-storage-audit`: PASS (8 tests).
  - The registered Python contracts ran directly at `7bf59a61b4`, four at a time, each by its registration (command,
    directory, environment, skip code, `WILL_FAIL`). There were 330 selected: 317 passed and 13 failed (not logged).
    - The ten alloc-zone tests failed, which led to `1b34e95659`. With it, all ten pass (not logged): the base check
      (823 debt entries, no new violation), the witnesses (51 checks), and the eight mutation shards (86 cases each,
      0 wrong).
    - `sycl-private-cpu-traits-source` failed on the round 1 inventory, unchanged.
    - `test-llama-lazy-declaration-source` and `test-llama-lazy-range-record-source` failed. They read only `src/`,
      `common/arg.cpp` and their own files, and none of those changed in `9710996f92..HEAD`, so they fail the same way
      at the range's base. One flags a `deepseek41` tensor with no declaration entry. The other finds no class
      `llm_graph_input_ple` in `qwen4exp.cpp`.
    - After `1b34e95659`, the CMake comment's edit and this record, the 96 selected contracts whose code names
      CMakeLists, the plan or a glob ran again, the ten alloc-zone tests among them. 94 passed (not logged). The two
      that failed are `sycl-private-cpu-traits-source` and `test-llama-lazy-declaration-source`, as above.
  - 30 were left out because they run what the hold forbids: a `build/bin` binary, a compiler, bash or `readelf`.
    - The four artifact tests named below.
    - `sycl-cache-backing-token-forgery-compile`, `test-llama-context-cpu-only-compile`,
      `test-sycl-kv-layer-sizing-source` and `test-sycl-lifecycle-public-wrappers` compile.
    - The rest are the GPU and lifecycle tests registered on `build/bin` (`mem-handle-eviction-b70-repeat-clean-exit`,
      `sycl-lifecycle-gpu-sequential`, `sycl-lifecycle-mutation-M1` to `-M3`), `test-skip-policy`,
      `test-moe-cache-sim`, and fifteen script tests driven by bash or `readelf` (the profile, harness, parser, VTune
      and zebin scripts).
- After the lead's "builds GO", in this worktree, one ninja, `TMPDIR` in the task's own directory, miniconda's Python
  first on `PATH`:
  - `sycl-build.sh` built `ggml-sycl`, `test-moe-bf16-grouped-plan`, `test-moe-scratch-admission`,
    `test-sycl-moe-bf16-grouped-kernel`, `test-sycl-moe-bf16-direct-kernel`, `test-moe-bf16-grouped-device`,
    `test-moe-pp-staging-refusal` and `test-sycl-staging-replacement-failpoints`. It returned 0. Log:
    `/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/tmpdir-t24/build-r2.log`.
    - Both backend objects recompiled: `ggml-sycl.cpp.o` and the Q1 route-test objects' copy.
    - The build added no warning in the arm's lines or in the device test.
    - `test-sycl-bf16-expert-gemm-bench` was not built: it now builds only by name.
    - The cache records `/home/kainlan/miniconda3/bin/python3`. A first launch with the system Python first on
      `PATH` was stopped after a minute and relaunched.
  - The logs below are in `/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/tmpdir-t24/`.
  - Host tests, through ctest. Each printed its own PASS line, so none of them skipped (`host-tests-v.log`):
    - `sycl-moe-bf16-grouped-plan`: PASS.
    - `sycl-moe-scratch-admission`: PASS, 13 cases.
    - On `opencl:cpu`: `sycl-moe-bf16-grouped-kernel` and `sycl-moe-bf16-direct-kernel` both PASS.
  - The artifact tests (`artifact-tests.log`):
    - `sycl-unified-private-seams`, `sycl-retained-publication-no-export` and `sycl-staging-failpoint-no-export`
      pass. The last now has its fixture, `test-sycl-staging-replacement-failpoints`.
    - `sycl-private-carrier-linkage` stops at `test-layout-cache`, the one carrier of its 49 this worktree never
      built; the log shows 37 PASS lines before that stop. Run on the 48 that exist, it passed all 48 (not logged).
  - The four compile contracts left out above (`compile-contracts.log`):
    - `sycl-cache-backing-token-forgery-compile`, `test-sycl-kv-layer-sizing-source` and
      `test-sycl-lifecycle-public-wrappers` pass.
    - `test-llama-context-cpu-only-compile` fails: `src/llama-context.cpp` uses `llama_context_sycl_device_index`
      with neither `GGML_USE_SYCL` nor `GGML_BACKEND_DL` defined. `src/` is unchanged in the range, so the failure
      is older than this task.
  - Not run here:
    - The remaining 22 contracts left out above. Five are the GPU and lifecycle tests on `build/bin`, which are the
      lead's. The other 17 were not run at all: `test-skip-policy`, `test-moe-cache-sim` and the fifteen script
      tests.
    - Every device test. Those are the lead's, among them `test-moe-bf16-grouped-device` (11 cases, the eleventh never
      run yet) and `test-moe-pp-staging-refusal`.
    - The build without oneDNN, where `src1` and the `[[maybe_unused]]` counter change what compiles.

**Review round 3 fixes (implementer, 2026-11-27): the re-review of `4951bde2f1..992568b6f8` passed, with three minor
findings and one doc check.**
- M1. Two texts said the hold never releases the leases when a hold throws in its destructor: the guard's comment in
  `ggml-sycl.cpp` and the reason of `E-MOE-BF16-GROUPED-HOLD`.
  - That overstates it. When `keep_handles_after_failed_wait` cannot even allocate the leak, it returns false with the
    leases whole, and the arm's vector releases them on unwind.
  - Both texts now state that residual, in the words of `E-MEM-HANDLE-KEEP-AFTER-FAILED-WAIT`'s reason: the handler
    reports it at ERROR.
  - The round 2 record's Q3 above ("They are kept, never released") overstates it the same way, and this residual
    applies there too.
- M2. The plan test's primitive bound could not fail on its own.
  - It filed every width under both shapes' m, so its "at most 16 primitives" check only repeated the per-shape one.
  - It now drops the m and asserts that the union of the GEMM widths over every node is at most ceil(512 / 64) = 8.
    A comment says the primitive bound 16 is 2 x 8: one primitive per width and expert shape.
  - RED: a mutant build that halves that bound fails the check
    ("FAIL: over every node up to 512 tokens: at most ceil(512 / align) = 8 GEMM widths in all",
    `r3/plan-mutant-run.log`). The source was restored, rebuilt, and passes.
- M3. In the round 2 record above, every count without a saved log is marked "not logged", and the counts with a
  saved log cite it.
- D1. Checked, and not changed: the memory design's figures for Inkling's ring are right.
  - Source: the GGUF header of `/models/Inkling-2-Mini-UD-Q8_K_XL.gguf`, read with gguf-py, read-only, without loading
    the model.
  - Hyperparameters: `inkling2_loop.embedding_length` is 2304 and `expert_feed_forward_length` is 1152.
  - Tensors: `blk.N.ffn_gate_up_exps.weight` has ne [2304, 2304, 128] (NVFP4 in layer 0, BF16 in layer 20), and
    `blk.N.ffn_down_exps.weight` has ne [1152, 2304, 128].
  - So the fused gate_up is K 2304 by N 2304 (2 x 1152), and its f32 output row is 9,216 bytes.
  - The loader sizes the rows from the largest `ne[0]` and `ne[1]` of the expert weights (`llama-model.cpp:545-547`,
    `:579-580`): 4,608-byte activation rows and 9,216-byte output rows.
  - The doc's figures follow from these shapes, in MiB (which the doc writes as MB):
    - weight slot: 128 x 2,820,096 B = 344.3;
    - activation slot: 16,256 x 4,608 B = 71.4;
    - output slot: 16,256 x 9,216 B = 142.9;
    - ring: 558.6;
    - with the down weight alone: 172.1 + 35.7 + 142.9 = 350.7.
  - The shape is wrong elsewhere, and was left for the lead to rule on, because fixing it changes tests the lead has
    run:
    - this task's acceptance text above ("2304 x 4608 gate_up and 2304 x 2304 down");
    - the device test (`k_gate_up = 4608`, and "down (k 2304, m 2304)");
    - the kernel test's rows "Inkling gate_up shape" (k 2304, m 4608) and "Inkling down shape" (k 2304, m 2304);
    - the round 2 record's Q11 above, which counted primitive keys over m 4608 and 2304;
    - the step-0 bench, `tests/test-sycl-bf16-expert-gemm-bench.cpp` (its header and its shape table: gate_up K 2304
      M 4608, down K 2304 M 2304), and so its data, `docs/backend/data/inkling2/t24-bench-b70-3b132a14ed.txt`.
      That data gave the step-0 verdict and the arm's 64-token minimum.
  - Inkling's gate_up has m 2304, not 4608, and its down has k 1152, not 2304. Each wrong shape does twice the work of
    Inkling's. The device and kernel cases pass on shapes that are not Inkling's.
  - The older profile `docs/backend/data/inkling2/m21-reprofile-b70-06e1c3858.md` gives the right shapes: gate_up
    2304->2304 and down 1152->2304.
  - Lead ruling (2026-11-27): every Inkling-labelled shape moves to the real ones, and the memory design's paragraph
    stays as it is. The shape fix after this record does that.
- Evidence. The logs are in `/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/tmpdir-t24/`.
  - `clang-format-19 --dry-run -Werror` is clean on the guard's comment (`--lines`) and on the plan test, whole.
  - The alloc-zone contract, with the new reason (`az-r3/`):
    - base check: PASS, 823 debt entries, no new violation;
    - witnesses: 51 checks, 0 wrong;
    - the eight mutation shards: 86 cases each, 0 wrong.
  - The static-storage inventory (`r3/inv-gen.log`, `r3/inv-check.log`, `r3/inv-class.log`):
    - regenerated because the comment grew by a line; generate, `--check` and `--check-classification` return 0;
    - the diff is the one-line shift alone: 535 rows move, and all 1,727 rows match the previous file once every
      `ggml-sycl.cpp` line from 90518 on is taken back by one.
  - Contracts on the changed files, through ctest (`r3/contracts-r3.log`): all five pass.
    - `test-sycl-moe-bf16-direct-source`: 158 passed.
    - `test-sycl-dnnl-decline-consumers`: 223 mutants killed.
    - `sycl-pp-moe-scratch-admission-contract`: PASS on 37 checks; its self-test kills its 14 mutants.
    - `test-sycl-static-storage-audit`: 8 tests OK.
    - `test-sycl-mul-mat-f32-batched-route-source`: 15 passed.
  - `sycl-build.sh ggml-sycl test-moe-bf16-grouped-plan` returned 0 (`r3/build-r3.log`). It rebuilt the plan test,
    `ggml-sycl.cpp.o` and `libggml-sycl.so`.
    - The Q1 route-test copy of `ggml-sycl.cpp` and the device-test binaries were not rebuilt. Their sources differ
      from them by the comment alone.
  - `sycl-moe-bf16-grouped-plan`: PASS (`r3/host-plan.log`).
  - The nine contracts that read the plan, run through ctest after this record (`r3/plan-readers.log`): all nine
    pass.

**Shape fix (implementer, 2026-11-27, after the D1 ruling): the tests, the step-0 bench and this plan use Inkling's
real expert shapes, gate_up K 2304 by M 2304 and down K 1152 by M 2304.**
- The device test, `test-moe-bf16-grouped-device.cpp`:
  - `k_gate_up_k`, `k_gate_up_m`, `k_down_k` and `k_down_m` hold the four numbers from the GGUF. `bf16_shape` now
    takes k as well as m, so the down model's experts are 1152 wide.
  - Every case carries its model's k (`case_data::k`), which sizes its activations. `run_backend` requires the
    activations to match the tensor's size, and the CASE line prints the model's own k.
  - It still has eleven cases, with the same names.
- Re-derived from the cases' ids, with the test's routing:
  - The hot-expert case: its routing depends on neither k nor m. At 512 tokens expert 5 routes 512 rows and each other
    expert 28 or 29, so the case has two widths, {64, 512}, and 8,640 packed rows.
  - Ring admission:
    - The fixture plans the ring from its own model's shape (activation rows of k x 2 B, output rows of m x 4 B), for
      16,256 packed rows.
    - The arm asks for its packed rows times the same two row sizes, so a case is admitted when it packs at most
      16,256 rows, at either shape.
    - The cases pack 8,640 (the hot expert), 8,192 (all experts, the 64-token minimum, down) and 5,120 (the subset).
- The kernel test's two Inkling rows are k 2304 m 2304 and k 1152 m 2304.
- The bench's shape table and header use the real shapes, and its device peak is about 1.6 GB. Its data file stays as
  it was, and the step-0 record above says which shapes it measured.
- The registration comments in `ggml/src/ggml-sycl/CMakeLists.txt` take memory figures that follow from the shapes.
  They are estimates, not measurements:
  - the device test's gate_up model: about 2.3 GB on the card, 4.5 GB of host memory, and 6 GB while its experts are
    quantized;
  - its down model: about half that;
  - the bench: about 1.6 GB.
- In this plan:
  - the acceptance text, the step-0 record and the round 2 record's Q11 carry dated corrections;
  - round 3's D1 records the ruling.
- Evidence (`tmpdir-t24/r4/`):
  - `sycl-build.sh ggml-sycl test-moe-bf16-grouped-device test-sycl-moe-bf16-grouped-kernel
    test-sycl-bf16-expert-gemm-bench` returned 0 (`build-r4.log`). `ggml-sycl.cpp` did not change, so the
    static-storage inventory was not regenerated.
  - `sycl-moe-bf16-grouped-kernel` on opencl:cpu: PASS on 6 cases, the two Inkling rows at the real shapes
    (`host-kernel.log`).
  - `sycl-moe-bf16-grouped-plan`: PASS (`host-plan.log`).
  - `check-ctest-safety-net.sh` reports "safety net intact" (`safety-net.log`).
  - The nine contracts that read the plan, run through ctest after this record (`plan-readers.log`): all nine pass.
  - Not run here: the device test and the bench. Both are the lead's.

**Lead acceptance (2026-11-27).** Each device run ran once, B70 = `level_zero:0`, B50 = `level_zero:1`, and pp / tg
are in t/s. The long arms and the profile ran at `992568b6f8`. Since then the backend has changed only in comments.
Everything else ran at `fc66837e4b`.
- *Long real-text arm, B70, 4,737-token prompt, `-c 8192` (the baselines' context; the default 1M context is refused
  by LOAD-PLAN at 150 GB of compute buffer):*
  - 312.27 / 28.02, against 251.6 / 28.2 at `2a69aea88b`. That is 1.24x, above the 1.15x bar.
  - The text is byte-equal to `2a69aea88b`'s and `753da57b1b`'s.
  - Peak host backing is 18 GiB, against 17 GiB at the base. The sampler reads whole GiB. The merged-tree round reads
    it again.
- *Kernel profiler on the same prompt:*
  - Device time is 6.21 s per pass, against 9.96 s.
  - The BF16 experts are 8,824 bf16 GEMMs at m = 2304, 193 ms in all, against 3.97 s for `bf16_direct`. That is below
    the 0.6 s bar.
  - The profiled run gives pp 270.8.
  - What is left: the NVFP4 executor's GEMMs take 1.84 s, prompt attention 2.13 s, and 398,636 submissions per pass.
    About 193,000 of those submissions are the per-expert stage kernels (`moe.pp.stage.act`, `moe.pp.stage.scatter`,
    96,556 each). The wall time is bound by that host submission tail.
- *Device test, B70, at the real shapes:* all eleven cases pass. The NMSE of the arm cases is at most 6.4e-14.
  `gate_up-below-min` takes the token route, the two failpoint cases fall back by name, and the hot-expert case has
  two widths.
- *Step-0 bench at the real shapes:* verdict PROCEED, `suggested_min_tokens=64`, so the 64-token minimum stands.
  - At the gate_up node, the arm loses at 16 and 32 tokens (3.48 ms and 5.00 ms, against 2.29 ms and 4.55 ms
    direct).
  - It wins from 64 tokens on: 5.51 ms against 9.07 ms at 64, and 5.62 ms against 72.4 ms at 512.
- *Gates:* Inkling passes on the B70, the B50 and both cards. The Mistral B70 gate passes, and the GPT-OSS count is 1
  on the B50 and on the B70.
- *Perplexity, B70, `-c 2048`:* 7.5957 +/- 0.248, against 7.5959 at `2a69aea88b`. The original 7.5792 is 0.017 away,
  well inside the 0.25 bound.
- *Long arm, B50 alone:*
  - pp is 20.28, against 20.6 at `2a69aea88b`, and the text is byte-equal to the base's.
  - tg is 3.98, against 7.5. That figure is invalid: a build in another checkout (ninja 1, icpx 24) ran across the
    decode. The B50's host-expert decode collapses under any concurrent build. The merged-tree round measures it again
    on a quiet host.
- *`test-backend-ops -o MUL_MAT_ID`:*
  - 1306 / 1418 on each card. The 112 failures are the same set on the B70, on the B50, and on the B70 at
    `2a69aea88b`, so no case changed.
  - All 31 BF16 cases pass on both cards.
  - The failures are the pre-existing `skip=1` prompt-admission refusals (`route_unavailable`), filed as
    `llama.cpp-bxxh`.
- *Sweeps:* the static-storage audit returns rc 0. Sweep 1 shows three reds and sweep 2 shows one, all four also red at
  `2a69aea88b`. The alloc-zone contract family, red in the base record, is green.
- *Interleaved ABBA against `2a69aea88b`, 8 repetitions per arm, medians a / b / b2 / a2:*

  | model, card | pp | tg | verdict |
  |---|---|---|---|
  | Mistral, B70 | 3350.3 / 3326.3 / 3340.5 / 3344.8 | 111.66 / 101.07 / 95.58 / 111.73 | invalid: a build ran across b and b2 |
  | GPT-OSS, B50 | 865.0 / 865.5 / 860.6 / 858.1 | 40.10 / 40.06 / 39.96 / 40.07 | equal, within 0.4% |
  | Inkling, B70 | 402.6 / 586.2 / 587.7 / 400.9 | 30.45 / 30.47 / 30.38 / 30.33 | pp +46%, tg equal |
  | Inkling, B50 tg | | 11.28 / 10.97 / 11.31 / 11.53 | MIXED; a build ran across a and b |

  - The Mistral arms b and b2 ran under that build (icpx 24, load 18-29). Their tg stddev is about 10, against 0.35
    on the quiet a arm.
  - The task does not touch a dense Q4_0 path, and the merged-tree ABBA measures this row again.
  - The scorer flags GPT-OSS tg as "REAL": both merged medians are 0.04-0.14 t/s below both base medians. That is
    well inside run-to-run noise, and the task does not touch an MXFP4 path.
- *Host waits, memory and placement:*
  - The arm adds no wait beyond the ids D2H and the ring claim (`llama.cpp-uop2`).
  - It allocates through the unified cache only, has no `-ngl`, does not shrink the context, and keeps one layout per
    weight.
  - The RAII hold's leak-on-failure path is the one allowlisted exemption (`E-MOE-BF16-GROUPED-HOLD`).

### Task 24 on master (lead, 2026-11-27)

**What.**
- `feat/inkling2` took Task 24 by fast-forward to `89fcdd14f8`.
- It then merged `fork/master` `10329edbd1` (the 89qc deferred-free index and the ppjj execution-result switch) at
  `d69cbe7985`. The one conflict was the generated static-storage inventory. It was regenerated on the merged tree,
  and `--check` and `--check-classification` return 0.
- `fork/master` and `feat/inkling2` were fast-forwarded to `d69cbe7985`.

Each device run below ran once on the merged tree's full build (911/911), B70 = `level_zero:0`, B50 = `level_zero:1`,
pp / tg in t/s.
- *Gates:* Inkling passes on the B70, the B50 and both cards. The Mistral B70 gate passes, and the GPT-OSS count gate
  is 1 on the B50 and on the B70.
- *Perplexity:* Inkling B70 is 7.5957.
- *Long arm, B70:* 313.2 / 28.17, against 251.6 / 28.2 at `2a69aea88b`. Its text is byte-equal to Task 24's run, and
  peak host backing is 17 GiB.
- *Long arm, B50 alone, base and merged back to back:* 18.88 / 7.42 at `2a69aea88b` against 18.84 / 7.08 merged. Both
  texts are byte-equal to the base's.
  - A build in another checkout was alive at the end of both arms.
  - The quiet-host decode reading is the ABBA row below: equal.
- *Sweeps:* the audit returns rc 0. Sweep 1 shows three reds and sweep 2 shows one, the same four as at `2a69aea88b`.
  The new `test-sycl-execution-result-map-source` passes.
- *Interleaved ABBA against `2a69aea88b`, 8 repetitions per arm, every arm with no builder at either end, medians
  a / b / b2 / a2:*

  | model, card | pp | tg | verdict |
  |---|---|---|---|
  | Mistral, B70 | 3340.7 / 3342.1 / 3346.8 / 3347.6 | 111.66 / 111.86 / 111.79 / 111.97 | noise |
  | GPT-OSS, B50 | 863.9 / 864.5 / 862.4 / 863.5 | 39.94 / 40.07 / 40.11 / 40.08 | equal |
  | Inkling, B70 | 402.0 / 589.1 / 588.0 / 402.9 | 30.49 / 30.50 / 30.49 / 30.55 | pp +46%, tg equal |
  | Inkling, B50 tg | | 11.14 / 11.12 / 11.18 / 11.17 | equal |

  This confirms that Task 24's flagged Mistral row was the concurrent build.
- *What the B70 long prompt is bound by now* (profile at `992568b6f8`, in the acceptance record above):
  - The device time is 6.2 s per pass.
  - The wall time is host-bound: 398,636 submissions per pass, about 193,000 of them the NVFP4 executor's per-expert
    stage kernels.
  - The next task batches those stage submissions. `llama.cpp-uop2` (the two host waits) and `llama.cpp-ff54` (one
    ring-claim helper) follow.

### Task 25: The batched prompt executor gathers and scatters a node's rows in one launch each (written 2026-11-27)

**Track:** S3-prompt. **Base:** `6ca5b46565` (`feat/inkling2`; its tree is `d69cbe7985`'s plus this plan).
**Tracker:** `llama.cpp-cl5q` part (a), the gather and scatter half. The dequant half is a later task (see "Not in
scope").

**Found by:** the B70 long-prompt profile at `992568b6f8`
(`t24-kprof-pp-long-b70-992568b6f8/kprof.csv`, one pass of 4737 tokens):

| row | count | device ms | bytes |
|---|---|---|---|
| `moe.pp.stage.scatter` | 96,556 | 397.2 | 30.7 GB |
| `moe.pp.stage.act` | 96,556 | 255.3 | 11.5 GB |
| `moe.pp.dequant.nvfp4` | 96,556 | 9.7 (not the kernel, see below) | 768.8 GB |
| `moe.pp.gemm.execute` | 9,995 | 1842.8 | |

The pass submits 398,636 kernels. About 290,000 of them are these three per-expert rows. The gather and the scatter
average 2.6 and 4.1 µs of device time each: each one moves one expert's ~32 rows, and its host submit costs more than
its kernel.

**What exists** (line numbers at `6ca5b46565`, all in `ggml/src/ggml-sycl/ggml-sycl.cpp` unless named):
- `:99952-100013`: the node's row map. A host counting sort of the ids gives `row_maps_flat`, ordered by expert id.
  It is uploaded once into `dev_row_mappings` (a `scoped_unified_queue_temp<mmid_row_mapping>`), and its event is
  `row_mappings_ready`. An expert's rows are `[row_begin, row_end)` of that map.
- `:100474`: `moe_pp_pack_gemm_groups` (`moe-pp-pack.hpp`) lays out the packed scratch. The active experts are
  sorted largest first, and `pack.slot_base_row[slot]` is each one's first scratch row. A group pads its experts to
  its head's row count rounded up to 64, so the scratch holds padding rows.
- `:100838-100929`: **the gather.** One `ggml_sycl_profile_submit` per active expert, with one work-group per row of
  `k_copy_src1_to_contiguous_f16_mapped` (`:84748`). It writes `sycl::half(float)` of src1's row into
  `act_base(slot) + i * src1_contiguous_f16_row_bytes`, where `src1_contiguous_f16_row_bytes == ne10 * 2` (`:100099`).
- `:101515-101555`: **the scatter.** One submit per active expert, with one work-group per row of
  `k_copy_dst_from_contiguous` (`:84771`). It reads `out_base(slot) + i * nb1` and writes dst row
  `(i1, i2)` of the map.
- Both loops serve every type the executor takes: the f16 arm (NVFP4, Qwen's IQ types and the others) and the MXFP4
  WOQ arm (GPT-OSS). Under `GGML_SYCL_MXFP4_PP_PROFILE` they also push one event per expert into
  `pp_profile_stage_events`. `append_pp_log_entries` in the scatter loop is host bookkeeping per expert.
- `scoped_unified_queue_temp` (`:2104`) releases queue-ordered: its destructor submits a marker and retains the handle
  until that marker completes. A table held by one is therefore safe to read from any kernel submitted before the
  holder leaves scope.
- Task 24's `moe_bf16_grouped_gather_submit` / `_scatter_submit` (`moe-bf16-grouped.cpp`) are the one-launch shape
  this task copies. They do not drop in: they write bf16 from a `moe_bf16_grouped_row` table, and this executor
  writes `sycl::half` laid out by `pack.slot_base_row`.

**Design (decided; no checkpoint).**
1. A dependency-free table builder in `moe-pp-pack.hpp`:
   ```cpp
   // One routed row of the batched executor: the row-map entry its gather and scatter read, and the packed scratch
   // row they write and read. Padding rows of the scratch have no entry.
   struct moe_pp_packed_row {
       int32_t map_row    = 0;  // index into the node's row map
       int32_t packed_row = 0;  // row of the activation and output scratch
   };
   static_assert(sizeof(moe_pp_packed_row) == 2 * sizeof(int32_t), "the device reads the table as two ints");

   // spans[i] is the row-map range [first, second) of the expert at sorted position i (the order `layout` was built
   // from). Writes one entry per routed row, group by group, expert by expert, row by row: entry r of expert i is
   // { first + r, layout.slot_base_row[i] + r }. Returns false, leaving *out untouched, when out is null, spans is
   // empty or not the layout's size, a span is empty or inverted, a span holds more rows than its group's n_rows, the
   // groups do not cover every position once, or an index does not fit int32_t.
   inline bool moe_pp_pack_row_table(const std::vector<std::pair<size_t, size_t>> & spans,
                                     const moe_pp_packed_layout &                   layout,
                                     std::vector<moe_pp_packed_row> *               out);
   ```
   ```cpp
   inline bool moe_pp_pack_row_table(const std::vector<std::pair<size_t, size_t>> & spans,
                                     const moe_pp_packed_layout &                   layout,
                                     std::vector<moe_pp_packed_row> *               out) {
       constexpr size_t k_i32 = static_cast<size_t>(std::numeric_limits<int32_t>::max());
       if (out == nullptr || spans.empty() || spans.size() != layout.slot_base_row.size()) {
           return false;
       }
       size_t total = 0;
       for (const auto & span : spans) {
           if (span.second <= span.first || span.second > k_i32) {
               return false;
           }
           total += span.second - span.first;
       }
       std::vector<moe_pp_packed_row> table;
       table.reserve(total);
       size_t next = 0;  // the groups must visit positions 0..n-1 in order, each once
       for (const moe_pp_gemm_group & group : layout.groups) {
           if (group.begin != next || group.end <= group.begin || group.end > spans.size()) {
               return false;
           }
           for (size_t i = group.begin; i < group.end; ++i) {
               const size_t rows = spans[i].second - spans[i].first;
               const size_t base = layout.slot_base_row[i];
               if (rows > group.n_rows || base > k_i32 - rows) {
                   return false;
               }
               for (size_t r = 0; r < rows; ++r) {
                   table.push_back({ static_cast<int32_t>(spans[i].first + r), static_cast<int32_t>(base + r) });
               }
           }
           next = group.end;
       }
       if (next != spans.size()) {
           return false;
       }
       *out = std::move(table);
       return true;
   }
   ```
   It needs `<cstdint>` added to the header's includes.
2. Two kernels next to `k_copy_src1_to_contiguous_f16_mapped` (`:84748`), one work-group per table entry. Each does
   exactly the per-row arithmetic of the kernel it replaces, so the output is bit-identical:
   ```cpp
   // The batched executor's gather (Inkling Task 25): table entry g fills packed activation row table[g].packed_row
   // from the src1 row its row-map entry names, as k_copy_src1_to_contiguous_f16_mapped fills one expert's rows.
   __dpct_inline__ static void k_copy_src1_to_packed_f16(const char * __restrict__ src1_original,
                                                         sycl::half * __restrict__ act,
                                                         const mmid_row_mapping * __restrict__ row_mapping,
                                                         const ggml_sycl::moe_pp_packed_row * __restrict__ table,
                                                         int64_t ne11, int64_t ne10, size_t nb11, size_t nb12,
                                                         const sycl::nd_item<3> & item_ct1) {
       const ggml_sycl::moe_pp_packed_row entry = table[item_ct1.get_group(2)];
       const mmid_row_mapping             map   = row_mapping[entry.map_row];
       const float * src1_row = (const float *) (src1_original + (map.i1 % ne11) * nb11 + map.i2 * nb12);
       sycl::half *  act_row  = act + static_cast<int64_t>(entry.packed_row) * ne10;
       for (int j = item_ct1.get_local_id(2); j < ne10; j += item_ct1.get_local_range(2)) {
           act_row[j] = sycl::half(src1_row[j]);
       }
   }

   // The batched executor's scatter (Inkling Task 25): table entry g writes packed output row table[g].packed_row to
   // the dst row its row-map entry names, as k_copy_dst_from_contiguous writes one expert's rows.
   __dpct_inline__ static void k_copy_dst_from_packed(char * __restrict__ dst_original,
                                                      const float * __restrict__ out,
                                                      const mmid_row_mapping * __restrict__ row_mapping,
                                                      const ggml_sycl::moe_pp_packed_row * __restrict__ table,
                                                      int64_t ne0, size_t nb1, size_t nb2,
                                                      const sycl::nd_item<3> & item_ct1) {
       const ggml_sycl::moe_pp_packed_row entry = table[item_ct1.get_group(2)];
       const mmid_row_mapping             map   = row_mapping[entry.map_row];
       const float * out_row = out + static_cast<int64_t>(entry.packed_row) * ne0;
       float *       dst_row = (float *) (dst_original + map.i1 * nb1 + map.i2 * nb2);
       for (int j = item_ct1.get_local_id(2); j < ne0; j += item_ct1.get_local_range(2)) {
           dst_row[j] = out_row[j];
       }
   }
   ```
   The old kernel addressed the scratch row as `out_base(slot) + i * nb1` bytes, and the new one as
   `packed_row * ne0` floats. These agree only when `nb1 == ne0 * sizeof(float)`. The GEMM writes the output with
   leading dimension `ne0`, so the executor already depends on that equality. Find the guard that ensures it (the
   `DIMS` refusal, "a stride is not packed") and cite it in the report. If no guard exists, add
   `GGML_ASSERT(nb1 == ne0 * sizeof(float))` beside the scatter. The gather side is fixed: `:100099` sets the row to
   `ne10 * 2` bytes. The guard exists: the `DIMS` precheck in `try_pp_onednn_f16_batched` refuses
   `nb1 != static_cast<size_t>(ne0) * sizeof(float)` (`:100255` at `447e952caf`), so no assert is added.
3. The executor, in `try_pp_onednn_f16_batched`:
   - (a) After `moe_pp_pack_gemm_groups` succeeds (`:100474`), build `spans` from `active_experts` in sorted order
     (`{expert.row_begin, expert.row_end}`) and call `moe_pp_pack_row_table`. On false, return
     `reject_batched(moe_pp_batched_refusal::SCRATCH_SIZE, "packed-row-table")`. Nothing has been submitted at that
     point. Declare the host vector in the scope that encloses the scatter's submit, as `row_maps_flat` is.
   - (b) Before the scratch claim (before `reserve_pp_moe_onednn_scratch`), allocate a
     `scoped_unified_queue_temp<ggml_sycl::moe_pp_packed_row> packed_rows_dev` of `table.size()` with cohort id
     `"moe_pp_packed_rows"`. Declare it in the scope that encloses the scatter's submit. Upload it after
     `pp_batched_submitted = true;`, just before the `ready_events` barrier, with
     `ggml_sycl_safe_memcpy(*stream, packed_rows_dev.get(), table.data(), table.size() * sizeof(moe_pp_packed_row), {})`
     and keep its event as `packed_rows_ready`. The upload does not go before the claim: pin S5 of
     `tests/test-sycl-moe-gate-up-role-source.py` refuses any queue call in the executor before the first-submission
     mark, because a node the direct MMID route deferred goes back to that route only while nothing is submitted.
     - On a failed allocation, return `reject_batched(moe_pp_batched_refusal::PACKED_ROW_STAGING, nullptr)`, a new
       cause.
     - Add the value just before `GEMM` in `moe_pp_batched_refusal` (`moe-mmvq-tables.hpp:581`), with the comment
       `// the node's packed-row table (gather and scatter rows) did not fit`.
     - Add a name case `"packed-row-staging"` to `moe_pp_batched_refusal_name`.
     - Check `moe_pp_batched_refusal_after_claim` and the latch's static_assert (`COUNT <= 32`). The new cause is
       after-claim (loud): "claim" there is the op claim (`ggml_sycl_moe_pp_onednn_batched_claims_tensor`), not the
       scratch slot, and this refusal is reached after the op claim, as `SCRATCH_SIZE`, `SCRATCH_CACHE` and
       `SCRATCH_RESERVE` are. Add it to `POST_CLAIM` in `tests/test-sycl-moe-pp-batched-types-source.py` and to
       `pp_post_claim` in `tests/test-sycl-moe-mmvq-tables.cpp`.
     - Update every source test that enumerates the causes. Grep `tests/*.py` for `SCRATCH_SLOT_SIZE` and
       `ROW_MAP_STAGING, COUNT`, and `tests/test-sycl-moe-pp-batched-types-source.py:1323` pins the tail.
   - (c) Replace the gather loop with one `ggml_sycl_profile_submit`. Keep the label name, category and metadata
     unchanged (`moe.pp.stage.act` or `mxfp4.pp.stage.act`, `phase=activation_copy_in`). Set `bytes` to
     `table.size() * ne10 * sizeof(sycl::half)`. Use `grid_dims(1, 1, table.size())` and the same
     `pp_copy_work_group_size(ne10)` block. Depend on `{ row_mappings_ready, packed_rows_ready }`. The `act` base is
     `batched_acts`, the packed row 0.
   - (d) The WOQ fallback repack (the `!mxfp4_repack_batched` branch inside the gather loop) moves into its own
     per-slot loop, unchanged and in the same position: before the gather submit.
   - (e) Replace the scatter loop the same way, with label `moe.pp.stage.scatter` / `mxfp4.pp.stage.scatter`,
     `phase=output_scatter_out`, `bytes = table.size() * ne0 * sizeof(float)` and the `out` base `batched_out`.
     Keep `append_pp_log_entries` as a host loop over `active_experts` before the submit.
   - (f) `pp_profile_stage_events` gets one event from each launch, two per dispatch. Reserve 2 in place of
     `active_experts.size() * 2`. Update the component-4 comment (`:89300`) and the `GGML_SYCL_MXFP4_PP_PROFILE` row
     of `docs/backend/sycl-env-vars.md`: the stage count is now 2 per dispatch, and a capture before this task counts
     2 per active expert, so the two are not comparable (the same wording llama.cpp-1lon used for the repack).
   - (g) The comment above the old gather loop names llama.cpp-cl5q. Rewrite it: the gather and scatter are batched
     here (Inkling Task 25), and the per-expert dequant in the phase loop is cl5q's remaining half.
   - Leave `act_base` and `out_base` in place: the GEMM calls still use them.

**RED -> GREEN (implementer; no GPU).**
- `ggml/src/ggml-sycl/tests/test-moe-pp-pack.cpp` (host-only, registered at `ggml/src/ggml-sycl/CMakeLists.txt:8564`).
  Add cases that fail before the builder exists, each building a layout with `moe_pp_pack_gemm_groups` first:
  1. rows `{40, 30, 3}` with row-map spans `{{10,50},{50,80},{0,3}}` (the map is ordered by expert id, not by size).
     There are 73 entries. Entry 0 is `{10, 0}`, entry 39 is `{49, 39}`, entry 40 is `{50, 64}`, and the third
     expert's group starts at `128`, so its entries are `{0,128},{1,129},{2,130}`. No packed row appears twice. No
     entry's packed row lies in an expert's padding: for each expert, every packed row is below its
     `slot_base_row + rows`.
  2. One expert of 1 row: 1 entry, `{span.first, 0}`.
  3. Every refusal leaves `*out` untouched (pre-fill it with a sentinel entry): a null `out`, empty spans, a size
     mismatch, an empty span, an inverted span, a span longer than its group's `n_rows` (a hand-built layout), a
     layout whose groups skip a position, and a `second` above `INT32_MAX`.
- The full build is `./scripts/sycl-build.sh` in the task worktree. Build only there, never in the shared checkout.
  Then `ctest --test-dir build -R '^sycl-moe-pp-pack$' --output-on-failure` (the test is registered as
  `sycl-moe-pp-pack`), and the Python source sweeps:
  `ctest --test-dir build -R 'test-sycl-.*-source' -j 4 --output-on-failure`. Report every red with its first failing
  assertion.
- If an existing source test pins the per-expert form of either loop, it is the test that changes: update it to pin
  the batched form, and say which test and which pins in the report.
- The device test `test-moe-pp-batched-dequant` (skewed cases) is the executor's correctness vehicle. Build it, do
  NOT run it: it uses a GPU, and the lead runs it.

**Acceptance (lead; each device run once, B70 = `level_zero:0`, B50 = `level_zero:1`).**
- `test-moe-pp-batched-dequant` passes on the B70 and on the B50.
- The B70 long-prompt kernel profile has one row each of `moe.pp.stage.act` and `moe.pp.stage.scatter`, each with a
  count of at most 2,000 (from 96,556), equal to each other.
- The B70 long-prompt text is byte-equal to `mb4-long-b70-d69cbe798/out.txt`, and the B50 long-prompt text to
  `mb4-long-b50-b-d69cbe798/out.txt`.
- Inkling's B70 perplexity is 7.5957 (bit-identical output), and the Inkling, Mistral B70 and GPT-OSS B50/B70 gates
  pass.
- The Qwen session's QD and QS arms reproduce their text md5s (`4c9e55fa81`, `faacbed8de`): IQ experts on the f16 arm.
- The sweeps show no new red against `d69cbe7985`.
- An interleaved ABBA against `d69cbe7985` (W's build) shows no regression. Report Inkling B70 pp and the long-prompt
  pp, but do not gate on them: the dequant (below) is device time the profile does not show, so the pp gain from
  this task is not predicted.

**Not in scope.**
- The per-expert NVFP4 dequant. Its profile row times something other than the kernel: a full expert matrix cannot be
  dequantized in 0.1 µs. Its bytes column says the pass writes 768.8 GB of f16 weights, about 1.3-1.5 s of device
  time at a realistic write rate, and that time is in no row.
- So the following task is not "batch the dequant launch". It is "stop dequantizing every expert every micro-batch":
  an NVFP4 weight-only-quantized GEMM, as MXFP4 has, or an f16 plane kept across micro-batches. It is written after
  this task's profile measures the dequant's real time.

Amended by the lead, 2026-11-27: upload after the submitted mark (S5); PACKED_ROW_STAGING is after-claim; the
admission contract's no-temporary pin (`tests/test-sycl-pp-moe-scratch-admission-contract.py`) admits exactly one
temporary, `packed_rows_dev`, as Task 24's BF16 arm admits its row map; the scratch-helper pin
(`tests/test-sycl-moe-pp-pack-source.py`) admits one pinned row-0 read of `batched_acts` in the gather and one of
`batched_out` in the scatter, with a mutant that a third bare reader fails.

**Lead acceptance (2026-11-27), on `wt-t25`'s full build at `e972a43867`.**
- *Commits.* Four, `96c006f337..e972a43867`, on top of this plan's `447e952caf`.
- *Reviews.*
  - The spec review passed, with five minor findings.
  - The code-quality review passed, with seven minor findings.
  - A re-review of the two fix commits passed.
- *Device runs.* Each ran once. B70 = `level_zero:0`, B50 = `level_zero:1`, pp / tg in t/s.
  - `test-moe-pp-batched-dequant` passes on the B50 and the B70 at `0f3dd9e8cb`: 44 cases, covering NVFP4, nine IQ
    types and the Q types, with 2 capped and 2 skewed groupings. The later commits change comments and tests only.
  - The B70 long-prompt profile:

    | | `992568b6f8` | `e972a43867` |
    |---|---|---|
    | `moe.pp.stage.act` count / ms | 96,556 / 255.3 | 880 / 45.0 |
    | `moe.pp.stage.scatter` count / ms | 96,556 / 397.2 | 880 / 105.5 |
    | submissions per pass | 398,636 | 208,164 |
    | device ms | 6210 | 5719 |
    | profiled prompt eval | 270.8 | 303.3 |

    `moe.pp.gemm.execute` is unchanged, at 9,995 calls and 1842.8 ms. `moe.pp.dequant.nvfp4` still counts 96,556
    and 768.8 GB.
  - *Long prompts.*
    - The B70 runs at 322.1 / 27.95, against 313.2 / 28.17 at `d69cbe7985`. Its text is byte-equal.
    - The B50 alone runs at 18.86 / 7.47, against 18.84 / 7.08. Its text is byte-equal.
  - *Perplexity.* Inkling on the B70 gives 7.5957, the same as at `d69cbe7985`.
  - *Gates.*
    - Inkling passes on the B70, the B50 and both cards.
    - The Mistral B70 gate passes, and the GPT-OSS count gate is 1 on the B50.
    - GPT-OSS on the B70 passes.
  - *Qwen arms*, run by the Qwen session on this tree on the B70:
    - QD gives `4c9e55fa81`, which matches. It runs at 188.7 / 20.82, a single run while a build ran.
    - QS gives `faacbed8de`, which matches.
  - *Sweeps.* The audit returns rc 0. Sweep 1 has three reds and sweep 2 has one, the same four as at `d69cbe7985`.
- *Interleaved ABBA against `d69cbe7985`.* 8 repetitions per arm, and no builder or ctest in any of 252 samples.
  Medians a / b / b2 / a2:

  | model, card | pp | tg | reading |
  |---|---|---|---|
  | Mistral, B70 | 3341.1 / 3338.3 / 3344.1 / 3335.0 | 111.72 / 111.71 / 111.89 / 111.84 | equal |
  | GPT-OSS, B50 | 871.1 / 878.8 / 873.7 / 861.2 | 40.12 / 39.90 / 39.81 / 39.91 | pp equal; tg see below |
  | Inkling, B70 | 587.8 / 617.4 / 615.7 / 591.4 | 30.38 / 30.45 / 30.40 / 30.66 | pp +4.7%, tg equal |
  | Inkling, B50 tg | | 11.09 / 11.38 / 11.02 / 11.10 | equal |

  - The scorer flags GPT-OSS B50 tg as "REAL": both Task 25 medians are below both base medians, by 0.01-0.31 t/s.
  - I read it as noise, for two reasons:
    - The base's own drift from a to a2 is 0.21 t/s, which exceeds the gap from b2 to a2.
    - The task changes nothing a decode token runs. A one-token-per-expert node never enters the batched executor
      (`DECODE` refusal).
  - Task 24's ABBA flagged the same row the same way, and the merged ABBA then measured it equal.
- *What the task bought.*
  - It halves the submissions per pass.
  - It takes 0.5 s of device time out of the gather and scatter.
  - Inkling's B70 prompt runs about 4.7% faster at pp512 and about 3% faster on the long prompt.
- *Next.* The remaining per-expert submission is the dequant, 96,556 per pass with 768.8 GB written. The profile
  does not time its kernel. The next task measures that time and removes the per-micro-batch dequant (see "Not in
  scope" above).
- *Follow-ups on `llama.cpp-cl5q`* (comment `c-pkth`): the table could carry `{i1, i2, packed_row}` directly, and the
  table's upload could share the row map's stage.

### Task 26a: Measure the NVFP4 weight-only GEMM against today's dequant and f16 GEMM at Inkling's shapes (written 2026-11-27)

**Track:** A. **Depends on:** Task 25 (merged in fork/master `c6805bfb75`). **Base:** `c6805bfb75`.

**File scope:**
- Modify: `tests/test-sycl-onednn-woq-nvfp4.cpp` (add a `--bench` mode; the probe arms stay as they are).
- Modify: `tests/CMakeLists.txt:722-729`, the comment block above `llama_build(test-sycl-onednn-woq-nvfp4.cpp)`: one
  sentence naming the `--bench` mode and its output lines. The target stays built and not registered.

**Why.** On the B70 long prompt the batched executor runs a dequant for each of 96,556 experts per pass. The dequant
writes 768.8 GB of f16, and `moe.pp.gemm.execute` (1842.8 ms) then reads that f16 back. Those f16 bytes are
3.6 times the NVFP4 bytes they came from. Task 25 left this as the largest per-expert cost the profile does not time.

The lead ran the probe once on the B70 at `e972a43867` (2026-11-27, `inkling/t26-probe-nvfp4-b70/out.txt`). oneDNN
3.13.2 builds and runs f16 x `f4_e2m1` with NVFP4's scales grouped `{16,1}`:
- in 2-D and in 3-D (batched);
- with the `f8_e4m3` scale bytes, and with the scales widened to f16;
- with `worst_rel` at or below 7e-7 on every scale class.

The probe's wall-clock figures at M = 32 cannot decide the question:
- 2-D gate_up: 121 µs per execute (90 µs with f16 scales).
- 3-D down, B = 4: 237 µs (66 µs with f16 scales).
- Today's f16 GEMM: about 19 µs per expert.

The probe has no f16 arm on its own harness, it times on the host, and it uses one batch size. This task adds the
measurement that decides Task 26b. It changes no backend code.

**What `--bench` runs.** It runs with `argv[1] == "--bench"`; without it the binary runs exactly the probe arms it runs
today. The bench runs these arms, each at every point in the grid below:

1. `f16-gemm`: a 3-D oneDNN matmul with f16 src `{B,M,K}`, weights and f32 dst. The f16 weights are stored the way the
   executor's dequant writes them: expert b, row n holds K contiguous halves, so `{B,K,N}` with strides
   `{K*N, 1, K}`. The dst is `{B,M,N}`. Use the same attribute `make_pd` uses, minus `set_scales`.
2. `f16-dequant`: a SYCL kernel that reads B experts of stored NVFP4 and writes their f16 in the layout `f16-gemm`
   reads. Stored NVFP4 is `block_nvfp4`, 36 bytes per 64 values; `make_nvfp4_problem` at `:201` builds its bytes.
   Decode with `ue4m3_half_sycl` and `k_kvalues_doubled`, the decode the reference uses. One work-item per output
   pair of halves, with work-items consecutive along K so reads and writes coalesce. This is a stand-in for
   `convert.cpp`'s NVFP4 converter at equal bytes. Record its measured device time, not a bound.
3. `woq-repack`: a SYCL kernel that reads B experts of stored NVFP4 and writes the WOQ planes `make_descs` (`:338`)
   declares: nibbles at `k * N + n`, with the even offset in the low nibble, and scales at `g * N + n`. Write the
   `f8_e4m3` bytes `ue4m3_sanitize` gives, and also the f16-widened scales of `with_f16_scales` (`:296`) for the
   f16-scale arms.
   - It is a transpose from n-major blocks to k-major nibbles. Tile it through local memory: a work-group owns 64 n
     by 64 k, reads its 64 rows' blocks with consecutive work-items on consecutive bytes, and writes each output
     row's 32 bytes consecutively.
   - Task 0vqt measured a naive gather repack for MXFP4 at 16-37 GB/s on ~450 GB/s cards, so the tiling is the point.
4. `woq-3d-e4m3` and `woq-3d-f16s`: the 3-D WOQ matmul of `run_numerics_arm` (`:444`) with the forms `nvfp4_3d` and
   `nvfp4_3d_f16` (`:542`, `:574`). It reads the planes `woq-repack` wrote.
5. `woq-2d-e4m3` and `woq-2d-f16s`: the 2-D form, executed B times, once per expert, as the executor's MXFP4 arm
   does (`woq_gemm_batch_mxfp4`'s default 2-D loop).
6. `woq-3d-ba-diag`: diagnostic only. The 3-D f16-scale form with the weights declared `{B,K,N}` with strides
   `{K*N, 1, K}` in nibbles, that is K-contiguous per n, the stored order once blocks are unpacked. Task 4nlr found
   that on oneDNN 3.11.4 transposed sub-byte weights are accepted and silently compute garbage. So this arm never
   skips the numerics check (run once per shape at B 8, M 32, as below), and prints `BADNUM` when the check fails.
   Nothing may rely on it unless it prints `PASS` at speed.

**Grid.** Shapes `gate_up` (K 2304, N 2304) and `down` (K 1152, N 2304). M in {32, 64, 128}; the executor pads a
group's rows to a multiple of 64, so 64 is its common case. B in {8, 32, 128}. Allocate with `sycl::malloc_device`
through `dev_buffer`, as the probe does: the binary links no backend. B 128 gate_up needs 1.36 GB of f16 weights,
which fits both cards.

**Timing (device time).**
- Create the queue with `sycl::property::queue::in_order` and `sycl::property::queue::enable_profiling`. Make the
  oneDNN engine and stream from it.
- For each arm and grid point: 3 warm-up executes, then a `q.single_task` marker kernel, then R executes, then a
  second marker. Device µs per expert = (marker2 `command_start` − marker1 `command_end`) / R / B.
- Choose R so the timed span is at least 50 ms.
- Also print the host wall-clock µs per expert over the same R. A gap between the two shows submission cost.
- Do not time with `ext_oneapi_submit_barrier` events. Barrier events need not carry profiling data. This plan's
  Task 25 profile already met one profiler row that timed the wrong event.

**Numerics.** Before timing each WOQ arm at B 8, M 32, run it once, apply `check_columns` (`:392`) against the
reference, and print `PASS` or `FAIL` with `worst_rel`. A FAIL arm still prints its timing, marked `BADNUM`.
`f16-gemm` checks against the same reference, fed by `f16-dequant`'s output. This also checks `f16-dequant`.

**Output.** One line per arm and grid point:

```
BENCH <arm> shape=<gate_up|down> B=<b> M=<m> K=<k> N=<n> dev_us_per_expert=<x.xx> wall_us_per_expert=<x.xx> GBps=<x> numerics=<PASS|FAIL|BADNUM|-> impl=<impl_info_str or kernel>
```

- `GBps` is bytes read plus bytes written per expert, divided by device time:
  - `f16-gemm`: f16 weights plus activations plus f32 dst.
  - WOQ arms: the nibble and scale planes plus activations plus dst.
  - `f16-dequant` and `woq-repack`: NVFP4 in plus their planes out.
- After the grid, print one `PIPELINE` line per shape, B and M:
  `PIPELINE shape=.. B=.. M=.. f16=<dequant+gemm> woq_best=<repack+best passing 3-D or 2-D form> form=<arm> ratio=<woq_best/f16>`.

**Decision rule (fixed now, applied by the lead to the B70 and B50 runs).**
- Task 26b moves the executor's NVFP4 experts to a WOQ arm in the best passing form if, at B 32 and M 64:
  - on the B70, `ratio` ≤ 0.80 for both shapes;
  - on the B50, `ratio` ≤ 1.00 for both shapes.
- Otherwise, Task 26b is a fused NVFP4 kernel: decode in registers, XMX/DPAS on the stored layout, with today's
  dequant plus GEMM as the bar to beat. In that case this task's numbers are its baseline.
- If `woq-3d-ba-diag` passes numerics and is within 10% of the best 3-D form, Task 26b repacks with a per-block
  nibble reorder instead of a transpose.

**Acceptance criteria.**
- `./scripts/sycl-build.sh test-sycl-onednn-woq-nvfp4` builds with no new warning.
- Without `--bench`, the binary prints the same seven `PROBE` arms as before. The lead checks this on the device.
- `--bench` prints one `BENCH` line per arm and grid point (8 arms x 2 shapes x 3 M x 3 B = 144) and 18 `PIPELINE`
  lines. It exits 0, or 77 with no GPU.
- `clang-format-19 --dry-run -Werror tests/test-sycl-onednn-woq-nvfp4.cpp` is clean on the lines you touched.
- The implementer runs no GPU binary. The lead runs `--bench` once per card.

**Gotchas.**
- Nibble order: `make_nvfp4_problem` places stored block values the way the SYCL decode reads them. Copy its indexing
  into both kernels; do not re-derive it. `f16-gemm`'s numerics check is what proves `f16-dequant` right.
- Sub-byte weights in oneDNN must be declared exactly as `make_descs` declares them. Any other strides are the
  diagnostic arm's business only.
- The two kernels need distinct kernel names (`class nvfp4_bench_dequant`, `class nvfp4_bench_repack`).
- Keep the probe arms byte-identical in what they run. The bench is added after them, behind the flag.
- Free device buffers between grid points (each `dev_buffer` is scoped to its grid point), so peak device memory
  stays one grid point's worth.

**Commit:** `tests: the NVFP4 oneDNN probe gains a --bench mode that times dequant+f16 GEMM against repack+WOQ GEMM at
Inkling's shapes`, staging `tests/test-sycl-onednn-woq-nvfp4.cpp` and `tests/CMakeLists.txt` only.

**Result (lead, 2026-11-27, `bd31e99f48`, driver 26.44, oneDNN 3.13.2).** Evidence is in
`inkling/t26a-bench-b70-bd31e99f48/out.txt` and `inkling/t26a-bench-b50-bd31e99f48/out.txt`. Each card printed 144
`BENCH` and 18 `PIPELINE` lines, and all 144 `BENCH` lines are `numerics=PASS`, `woq-3d-ba-diag` included.

Device µs per expert at B 32, M 64:

| arm | B70 gate_up | B70 down | B50 gate_up | B50 down |
|-----|------------:|---------:|------------:|---------:|
| `f16-dequant` (stand-in) | 60.34 | 30.84 | 150.04 | 76.79 |
| `f16-gemm` | 19.13 | 10.16 | 52.87 | 27.51 |
| `woq-repack` (transpose) | 18.92 | 10.03 | 50.77 | 26.55 |
| `woq-3d-e4m3` | 18.19 | 9.61 | 48.88 | 25.20 |
| `woq-3d-f16s` | 18.29 | 9.58 | 48.22 | 24.91 |
| `woq-2d-e4m3` | 54.30 | 28.28 | 77.31 | 41.58 |
| `woq-2d-f16s` | 48.59 | 25.50 | 67.32 | 35.56 |
| `woq-3d-ba-diag` | **8.69** | **5.01** | **21.38** | **12.58** |
| `PIPELINE` ratio | 0.467 | 0.479 | 0.488 | 0.493 |

The decision rule is applied as follows:
- The ratios are 0.467 and 0.479 on the B70 (limit 0.80) and 0.488 and 0.493 on the B50 (limit 1.00). So Task 26b is
  a WOQ arm, not a fused kernel.
- `woq-3d-ba-diag` passes numerics and is not just "within 10%" of the best 3-D form. At B 32 and M 64 it is about
  2x faster on both cards and both shapes. So Task 26b declares the weights in stored order, K-contiguous per n
  (`{B,K,N}` with strides `{K*N,1,K}`), with f16 scales `[G][N]`. Its repack is a per-block nibble reorder plus a
  scale widen. It does no transpose.

Three facts that Task 26b must carry:
- **The 128-row crossover.** At M 128, gate_up, the stored-order form is slower than the transposed 3-D form at every
  B: 23.12 against 19.12 µs on the B70 (B 128) and 69.66 against 52.03 on the B50. At M 32 and M 64 it is 2.2-4.5x
  faster. On down it never loses by more than 6%.
  - The executor pads groups to multiples of 64, and a 512-token ubatch averages 32 rows per expert. So M 64 is the
    common case, and 26b uses the stored-order form for every group.
  - The weight has one layout, so 26b cannot switch forms per group without a second repack.
  - The crossover is a follow-up, recorded under "Tracker tasks owed".
- **The dequant stand-in is slow.** `f16-dequant` runs at 202-232 GB/s on the B70 and 75-93 GB/s on the B50. In the
  Task 25 profile, 768.8 GB of production dequant output fits inside the pass, so the production converter must run
  faster than the stand-in. The `PIPELINE` ratios therefore overstate the gain of the transposed form. Against a
  dequant at twice the stand-in's speed, the transposed form would land near 0.7-0.8 on the B70.
  - The stored-order form wins either way. If the reorder costs what the transpose repack costs, it is still
    27.6 µs against about 49 µs for gate_up on the B70.
  - So 26b must time the real kernels in the executor profile, with a profiler row for the reorder and one for the
    WOQ GEMM. It must not reuse the `moe.pp.dequant.<type>` row, which times the wrong event.
- **The silent-garbage risk is real.** Task 4nlr found that oneDNN 3.11.4 accepts transposed sub-byte weights and
  computes garbage. 3.13.2 passes here. The first draft of this section said 26b would run a per-device numerics
  probe before first use. **Changed on purpose (lead, 2026-11-27).**
  - The arm must be chosen before the slot claim (`pp_woq_arm`, `ggml-sycl.cpp:100919`), and after the repack there is
    no way back to the f16 arm.
  - A probe would need unified-cache memory and a host readback, and one shape would not cover the 64 to 256 rows and
    1 to 128 experts the executor runs.
  - The failure class is a property of the library version. So 26b gates the arm on the runtime oneDNN version
    (`dnnl_version()` at least 3.13), and when the gate fails it runs the f16 arm and logs one WARN.
  - Coverage comes from Task 26a's cross-check at every grid point, and from 26b's device test at 64-, 128- and
    192-row groups and a single-expert group.
  - A oneDNN upgrade is a system change. It reruns the bench's cross-check and that device test before use.

### Task 26b: NVFP4 experts take a stored-order WOQ arm in the batched prompt executor (written 2026-11-27)

**Goal.** Replace the per-expert NVFP4 dequant to f16 and the f16 GEMM with two steps:
- one batched reorder of the active experts into two dense planes, nibbles K-contiguous per n and f16 scales
  `[G][N]`;
- one 3-D oneDNN WOQ matmul per GEMM group, in the descriptor Task 26a measured as `woq-3d-ba-diag`.

**Precondition (lead).** Task 26a's XCHECK round must print PASS for `woq-3d-ba-diag` at every grid point and every
extra point, on both cards, before Task 26b-4 starts. Tasks 26b-1 to 26b-3 may start before that.
- If any point fails, the lead rewrites 26b-1 and 26b-2 for the transposed form, `woq-3d-f16s`: a tiled transpose
  repack, the bench's `nvfp4_bench_repack`, and weights `{B,K,N}` with strides `{K*N,N,1}`. 26b-3 and 26b-4 keep
  their shape.

**Precondition result (lead, 2026-11-27, `c5cfb60ffa`).** Met on both cards: `XCHECK_SUMMARY pass=48 fail=0` on each
(`inkling/t26a-xchk-b70-c5cfb60ffa/out.txt` and `inkling/t26a-xchk-b50-c5cfb60ffa/out.txt`).
- Across every grid point and the extra points B 1 / M 64, B 32 / M 192 and B 32 / M 256, the largest `worst_rel` of
  `woq-3d-ba-diag` against the f16 GEMM is 1.09e-06 on the B70 and 1.28e-06 on the B50.
- At M 256 both WOQ forms are bit-identical to the f16 GEMM (`worst_rel=0.00e+00`). oneDNN appears to unpack the
  weights to f16 and run the f16 kernel there. That fits the M 128 slowdown in the Task 26a result.
- The stored-order primitive needs no scratchpad in user mode: `user_bytes=0` at all 24 points on both cards.
- The B 32, M 64 timings repeat Task 26a's within 1-3%: ba-diag 8.70 µs gate_up and 4.97 µs down on the B70, and
  21.40 and 12.63 µs on the B50.
- **Confirmed with poisoned planes (lead, 2026-11-27, `c637e7d47`).** The quality re-review found that the first
  XCHECK left the dequant and repack outputs unpoisoned. A coverage gap in both kernels would then have read as zeros
  on both sides and passed.
  - The fix fills w16, nib, s8 and s16 with 0xff before the kernels run, and counts the all-zero columns against the
    3/8 of N that the scale-class table expects.
  - The rerun gives `XCHECK_SUMMARY pass=48 fail=0` on both cards (`inkling/t26a-xchk2-b70-c637e7d47/out.txt` and
    `inkling/t26a-xchk2-b50-c637e7d47/out.txt`), with no XCHECK-ERROR line.
  - At every point `zero_cols` is exactly 864 × B of 2304 × B, and `nonfinite=0` and `ref_nonfinite=0`.
  - The largest `worst_rel` is unchanged, 1.09e-06 on the B70 and 1.28e-06 on the B50. M 256 is still bit-identical,
    `user_bytes=0` at all 24 points, and the kernel log is clean.
  - The precondition is met: 26b-4 may merge once its own reviews pass.

**Arithmetic, fixed here.** K is `ne00` and N is `ne01`, and G = K / 16 is the number of scale groups.
- Per expert:
  - nibble plane `nib = N * K / 2` bytes;
  - scale plane `sc = G * N * 2` bytes;
  - the slot is `align256(nib) + align256(sc)`, the same shape as MXFP4's.
- For Inkling's fused gate_up (K 2304, N 2304): nib = 2,654,208 and sc = 663,552, both already multiples of 256, so
  the slot is 3,317,760 bytes.
- Over 128 experts the planned weight slot is 424.7 MB, against 361.0 MB from today's MXFP4 formula. That costs
  +63.7 MB of VRAM per card. The lead checks the B50 plan lines for experts moved to the host (Task 26b-5).
- **Dispatch layout in the slot.** It is dense, not per-slot interleaved, so oneDNN sees exactly what the bench
  measured:
  - the nibbles of sorted slot s at `base + s * nib`;
  - the scale plane at `scale_base = base + align256(active * nib)`;
  - the scales of slot s at `scale_base + s * sc`.

  The bytes this needs, `align256(active * nib) + active * sc`, never exceed the `active * slot` the admission is
  asked for.

**Team topology.**

| Track | Tasks | Description |
|-------|-------|-------------|
| A | 26b-1 | Reorder kernel and its byte-exact device test |
| B | 26b-2 | oneDNN wrapper, version gate, scratchpad site, consumer scripts |
| C | 26b-3 | Type-aware slot formula on both sides, the fixture, the formula contract |
| D | 26b-4 (after A, B, C and the precondition) | Executor arm, tables, switch, contracts, device test, docs |
| lead | 26b-5 | Acceptance, merge, push |

File ownership:
- 26b-1 owns `convert.hpp`, `convert.cpp` and `tests/test-sycl-nvfp4-woq-repack.cpp`.
- 26b-2 owns `gemm.hpp`, `common.hpp:373-385`, `common.cpp:3194-3197` and the two `scripts/check-sycl-*.py` files.
- 26b-3 owns `src/llama-model.cpp:526-558`, `ggml-sycl.cpp:101192-101212`, `moe-planned-model-fixture.hpp:124-126`
  and `tests/test-sycl-woq-slot-formula-source.py`.
- 26b-4 owns the rest of `ggml-sycl.cpp`, `moe-mmvq-tables.hpp`, and the tests and docs listed under it.
- `tests/CMakeLists.txt` is touched by 26b-1 (one new registration after `:776`) and by 26b-4 (none expected). Each
  task works in its own worktree. The lead merges A, B and C before D starts. At most two implementer builds may run
  at once.

#### Task 26b-1: Reorder kernel, stored NVFP4 to stored-order WOQ planes

**File scope.**
- Modify: `ggml/src/ggml-sycl/convert.hpp` (a declaration after `:351`).
- Modify: `ggml/src/ggml-sycl/convert.cpp` (the definition after `:2700`, the end of the MXFP4 coalesced-batched
  tiled entry).
- Create: `tests/test-sycl-nvfp4-woq-repack.cpp`.
- Modify: `tests/CMakeLists.txt` (a registration after `:776`, copied from `:758-776`).

**Interface.**

```cpp
// Stored NVFP4 (block_nvfp4 rows, AOS) of n_slots experts -> the stored-order WOQ planes oneDNN reads as f4_e2m1
// weights {B,K,N} with strides {K*N,1,K} and f16 scales {B,K/16,N} with strides {(K/16)*N,N,1}:
//   nibble (k, n) of slot s at byte dst_nibbles + s*(N*K/2) + (n*K + k)/2, even k in the low nibble;
//   scale  (g, n) of slot s at half  dst_scales  + s*(K/16)*N + g*N + n, value = 2 * ggml_sycl_ue4m3_to_fp32(d)
//   (ggml_sycl_ue4m3_to_fp32 returns half the E4M3 value; E2M1 codes pass through unchanged).
// srcs may hold more than GGML_SYCL_MXFP4_WOQ_REPACK_MAX_SLOTS entries: the entry launches ceil(n/MAX) times.
void repack_nvfp4_to_woq_nk_batched(const void * const * srcs, int n_slots, uint8_t * dst_nibbles,
                                    sycl::half * dst_scales, int k, int n, dpct::queue_ptr stream, int device = -1);
```

**The mapping per 16-element sub-block.** Stored sub-block s of a block holds `qs[s*8 + j]`, with element j (j < 8)
in its low nibble and element j+8 in its high nibble. This is `make_nvfp4_problem`, `bd31e99f48:tests/...:252-260`.
Output byte t (t = 0..7) of the sub-block holds elements 2t (low) and 2t+1 (high). So, with q = the 8 input bytes:
- for t < 4: `out[t] = (q[2t] & 0xf) | ((q[2t+1] & 0xf) << 4)`;
- for t >= 4: `out[t] = (q[2t-8] >> 4) | (q[2t-7] & 0xf0)`.

This is a register shuffle with no transpose.
- **Kernel shape:** one work-item per 64-element block (36 bytes in, 32 nibble bytes and 4 halves out).
  - Grid `(1, n_slots_in_launch, N * K/64)`, with the index along a row's blocks fastest, so consecutive work-items
    read consecutive 36-byte blocks and write consecutive 32-byte runs.
  - The 4 scale halves land at `g*N + n` for g = 4*ib + s, strided by N. That is 1/9 of the bytes. Accept it.
- **Source pointers:** a src table struct like `mxfp4_woq_repack_src_table` (`convert.cpp:1532`), as kernel argument
  bytes, not an upload.
- **Decode:** use `ggml_sycl_ue4m3_to_fp32` (`common.hpp:8855`) and multiply by 2. It already sanitizes the sign and
  0x7f/0xff.
- **Profiler:** wrap each launch in `ggml_sycl_profile_submit` with name `"nvfp4.pp.repack.nk"`, category
  `"nvfp4.pp.repack"` and metadata `"form=batched"`, as `convert.cpp:2072-2092` does.
- **Asserts:** `k % 64 == 0`, `n > 0`, `n_slots > 0`, and `dst_nibbles` and `dst_scales` 8-byte aligned.

**RED.** Create `tests/test-sycl-nvfp4-woq-repack.cpp` on the pattern of `tests/test-sycl-mxfp4-woq-repack.cpp`.
1. A hand fixture of one expert with K 64 and N 2, whose expected arrays are literal constants worked out by hand:
   - block bytes `qs[i] = (uint8_t)(i * 0x11 + 1)`, the same in both rows;
   - the four scale bytes 0x38 (1.0), 0x40 (2.0), 0xb8 (sign set, decodes as 1.0) and 0x7f (NaN pattern, 0), the
     same in both rows.
   Expected nibble bytes come from the two formulas above, computed by hand in a comment. Expected halves are 1.0,
   2.0, 1.0 and 0.0.
2. A randomized fixture: 3 experts with K 1152 and N 72 (not a multiple of 64), random bytes, one call with
   `n_slots = 3` and the sources permuted, so a kernel that ignores the source table fails. Check it against a CPU mirror that decodes every (k, n) the way
   `make_nvfp4_problem` does and places it by the interface formula. The mirror reads the stored order, not the
   kernel's t-formula.
3. A third case passes 130 slots of K 64 and N 8, to cross `GGML_SYCL_MXFP4_WOQ_REPACK_MAX_SLOTS` (128). That makes
   two launches, the only multi-launch case. Slots 128 and 129 must land at their own plane offsets, so that a chunk
   that restarts its slot index at 0 fails.

Register it as `test-sycl-nvfp4-woq-repack` with labels `sycl;moe;nvfp4;woq;tdd` and
`ONEAPI_DEVICE_SELECTOR=level_zero:1`, as `:758-776` does. Build it and confirm that it fails to link (no symbol).

**GREEN.** Implement the kernel and the entry. Then:
`ctest --test-dir build -R '^test-sycl-nvfp4-woq-repack$' --output-on-failure`. The lead runs it, because it is a
device test. The implementer reports it built and does not run it.

**Commit:** `sycl: a batched reorder writes stored NVFP4 experts as stored-order WOQ planes`, staging the four files.

**Gotchas.**
- No `sycl::malloc_*` in `convert.cpp`. The test may allocate directly, as the MXFP4 repack test does.
- `int` overflow: `N * K / 64` blocks per slot is 82,944 for gate_up, but compute every byte offset in `size_t`.
- `clang-format-19 --dry-run -Werror` on the changed lines only. Never `-i`.

#### Task 26b-2: `DnnlGemmWrapper::woq_gemm_batch_nvfp4`, the version gate and the scratchpad site

**File scope.** `ggml/src/ggml-sycl/gemm.hpp` (a new member after `woq_gemm_batch_mxfp4` ends, `:1668`),
`ggml/src/ggml-sycl/common.hpp:373-385`, `ggml/src/ggml-sycl/common.cpp:3194-3197`,
`scripts/check-sycl-dnnl-decline-consumers.py:119-125`, and `scripts/check-sycl-alloc-zone-contract.py:2558-2562`.

**Interface.** It mirrors `woq_gemm_batch_mxfp4`'s signature (`gemm.hpp:1349-1366`) with one 3-D primitive:

```cpp
// One 3-D primitive over batch_size experts: src {B,M,K} f16 strides {stride_a,K,1}; weights f4_e2m1 {B,K,N} strides
// {K*N,1,K} (stored order, dense, Task 26a woq-3d-ba-diag); scales f16 {B,K/16,N} strides {(K/16)*N,N,1}, mask 7,
// groups {16,1}; dst {B,M,N} strides {stride_c,N,1}. Returns nullopt when the scratchpad is declined.
[[nodiscard]] static std::optional<sycl::event> woq_gemm_batch_nvfp4(ggml_backend_sycl_context & ctx, int m, int n,
    int k, const void * a, dt at, int64_t stride_a, const void * b_nibbles, const sycl::half * b_scales, void * c,
    dt ct, int64_t stride_c, int batch_size, const queue_ptr & q, const std::vector<sycl::event> & deps = {});

// Whether the loaded oneDNN computes this form right: dnnl_version() at least 3.13 (Task 26a measured 3.13.2; Task
// 4nlr found 3.11.4 computing transposed sub-byte weights wrong). Read once.
static bool woq_nvfp4_library_ok();
```

- **Attribute:** reproducible, `scratchpad_mode::user`, `set_scales(DNNL_ARG_WEIGHTS, 7, {16, 1}, dt::f16)`, and
  `fpmath f16 apply_to_int` under `GGML_SYCL_F16`.
  - The groups are two entries, not three. The MXFP4 opt-in 3-D arm passes `{1, group_size, 1}`
    (`gemm.hpp:1432-1433`), which the C API's "must be 0 or 2" contradicts. That may be why that arm computes wrong
    numerics. See "Tracker tasks owed".
- **Primitive key:** `variant = 6`, with `strb0 = K*N`, `strb1 = 1`, `strb2 = K`, `woq_group_size = 16` and
  `woq_scales_mask = 7`. Variants 0-5 are taken (`gemm.hpp:426`, `:1065`, `:907`, `:1459`, `:1551`, `:691`), and the
  key has no scale-dtype field, so a distinct variant is the only thing that keeps this primitive apart.
- **Scratchpad:** a new site `GGML_SYCL_SCRATCHPAD_SITE_DNNL_WOQ_NVFP4_BATCH` before `_COUNT` in `common.hpp`, named
  `"dnnl_woq_nvfp4_batch"` in `common.cpp`. Make one request; on a decline return `std::nullopt`, as `:1484-1488`
  does.
- **Profiler:** name `"nvfp4.pp.gemm.execute"`, category `"nvfp4.pp.gemm"` and metadata `"arm=3d-nk"`, through
  `ggml_sycl_profile_submit`, as `:1500-1508` does.
- **Locking and errors:** take `exec_mutex(q)` as `:1377` does. Throw `std::runtime_error` on `k % 64 != 0`, on a
  non-positive dim, or on an unsupported dtype. If `get_or_create` returns nullptr, throw, as `:1557-1558` does.
- **`woq_nvfp4_library_ok`:** `const dnnl_version_t * v = dnnl_version(); return v->major > 3 || (v->major == 3 &&
  v->minor >= 13);` cached in a function-local static.

**RED.** First add the new consumer to both scripts:
- `("woq_gemm_batch_nvfp4", "DNNL_WOQ_NVFP4_BATCH", "std::nullopt", "std::optional<sycl::event>", 1)` in
  `GEMM_CONSUMERS`;
- `("DnnlGemmWrapper", "woq_gemm_batch_nvfp4")` in `N_MEMBERS`.

Run `~/miniconda3/bin/python3 scripts/check-sycl-dnnl-decline-consumers.py` and
`~/miniconda3/bin/python3 scripts/check-sycl-alloc-zone-contract.py`. Both must fail because the function is missing.
If a script takes arguments, read its `--help` first.

**GREEN.** Implement the member and the site, and rerun both scripts until they pass. Build `ggml-sycl`.

**Commit:** `sycl: a 3-D oneDNN WOQ GEMM reads NVFP4 experts in stored order, gated on the oneDNN version`, staging
the five files.

**Gotchas.**
- Decline-consumers also pins that the scratchpad is asked for once (`:441-446`), and alloc-zone pins its
  declined-result consumers. Read both scripts' failure text before changing code to fit them.
- Do not touch `woq_gemm_batch_mxfp4`.

#### Task 26b-3: The weight-slot formula learns NVFP4 on both sides

**File scope.** `src/llama-model.cpp:526-558`, `ggml/src/ggml-sycl/ggml-sycl.cpp:101192-101212`,
`ggml/src/ggml-sycl/tests/moe-planned-model-fixture.hpp:124-126`, `tests/test-sycl-woq-slot-formula-source.py`.

**Plan side (`llama-model.cpp`).** Inside the `pp_woq_enabled_at_plan` branch at `:548-554`, branch on
`tensor.type == GGML_TYPE_NVFP4`:
- nibble bytes `align_up(n * (k / 2), 256)`, as today;
- scale bytes `align_up((k / kNvfp4ScaleGroup) * n * sizeof(ggml_fp16_t), 256)`, with
  `constexpr size_t kNvfp4ScaleGroup = 16;` declared next to `kMxfp4BlockSize`.

Every other type keeps today's MXFP4 formula, byte-identical.

**Dispatch side (`ggml-sycl.cpp`, the WOQ sizing block).**
- Keep the existing two `checked_mul` lines for MXFP4.
- For `src0->type == GGML_TYPE_NVFP4`, compute `scale_bytes_per_expert` as
  `checked_mul(static_cast<size_t>(ne00 / 16), static_cast<size_t>(ne01), …)` and then `checked_mul(…,
  sizeof(sycl::half), scale_bytes_per_expert)`.
- `woq_nibble_slot_bytes`, `woq_scale_slot_bytes` and `weight_slot_bytes` keep their names and their `align_up_256`
  calls, and `weight_bytes = weight_slot_bytes * active_count` stays.
- The code is unreachable for NVFP4 until 26b-4. Say so in a one-line comment.

**Fixture.** `moe-planned-model-fixture.hpp:125-126` gains the same NVFP4 branch, keyed on the type it plans. Read its
shape struct for the type field. If it has none, add `ggml_type type = GGML_TYPE_MXFP4;` to the shape and use it.

**RED.** Extend `tests/test-sycl-woq-slot-formula-source.py` with three checks, which must fail first:
- `llama-model.cpp` has `kNvfp4ScaleGroup = 16`;
- an NVFP4 scale plane `align_up((k / kNvfp4ScaleGroup) * n * sizeof(ggml_fp16_t), 256)`;
- the sizing region has an NVFP4 scale `checked_mul` with `ne00 / 16` and `sizeof(sycl::half)`.

Keep every existing check. The existing `count(...) == 1` of each `align_up_256(...)` must still hold, so the NVFP4
branch computes into the same two variables. Run `ctest --test-dir build -R '^test-sycl-woq-slot-formula-source$'
--output-on-failure`: RED, then GREEN.

**Commit:** `sycl: the WOQ weight slot is sized for NVFP4's f16 scale plane at plan and dispatch`, staging the four
files.

**Gotchas.** GPT-OSS on the B50 is a guardrail. Its slot must not change by a byte: MXFP4 keeps the K/32 one-byte
formula. The lead compares the GPT-OSS plan line before and after.

#### Task 26b-4: The executor runs NVFP4 on the WOQ arm

**Depends on:** 26b-1, 26b-2 and 26b-3 merged into `feat/inkling2`, and the precondition above.

**Tables (`moe-mmvq-tables.hpp:362-380`).**

```cpp
inline bool moe_pp_batched_woq_supports_layout(enum ggml_type type, enum ggml_layout_mode layout) {
    return (type == GGML_TYPE_MXFP4 && (layout == GGML_LAYOUT_SOA || layout == GGML_LAYOUT_XMX_TILED)) ||
           (type == GGML_TYPE_NVFP4 && layout == GGML_LAYOUT_AOS);
}

// Whether a dispatch runs the WOQ arm: the type's WOQ row, the GGML_SYCL_MOE_PP_WOQ switch, and for NVFP4 its own
// switch (GGML_SYCL_MOE_PP_WOQ_NVFP4 and the oneDNN version, Task 26b-2).
inline bool moe_pp_batched_woq_arm_runs(enum ggml_type type, enum ggml_layout_mode layout, bool woq_enabled,
                                        bool nvfp4_woq_enabled) {
    return woq_enabled && moe_pp_batched_woq_supports_layout(type, layout) &&
           (type != GGML_TYPE_NVFP4 || nvfp4_woq_enabled);
}
```

In `moe_pp_batched_supports_layout`, the first branch becomes `woq_enabled && type == GGML_TYPE_MXFP4 &&
moe_pp_batched_woq_supports_layout(type, layout)`. So which nodes the executor takes does not change for NVFP4: it
still goes through `aos_enabled` and its f16 row. Only the arm changes. Rewrite the comment block at `:287-329`
(`:313-317`) to say that NVFP4 runs the WOQ arm when both switches allow it, and the f16 arm otherwise.

**Switch (`ggml-sycl.cpp`, after `:89199`).** `ggml_sycl_moe_pp_woq_nvfp4_enabled()`:
- a static once-read of `GGML_SYCL_MOE_PP_WOQ_NVFP4` (default 1), ANDed with `DnnlGemmWrapper::woq_nvfp4_library_ok()`;
- when the env allows it and the library does not, one `GGML_LOG_WARN` naming the oneDNN version and the f16
  fallback.

**Executor (`ggml-sycl.cpp`).**
- `:100919`: `pp_woq_arm = moe_pp_batched_woq_arm_runs(src0->type, route_layout, pp_woq_enabled,
  ggml_sycl_moe_pp_woq_nvfp4_enabled())`. Update the comment at `:100917-100918`.
- Add `const bool pp_woq_nvfp4 = pp_woq_arm && src0->type == GGML_TYPE_NVFP4;`.
- `:101161-101171`: under `pp_woq_nvfp4`, refuse EXPERT_LAYOUT for an expert whose layout is not AOS, and skip the
  `to_fp16` lookup.
- Repacks (`:101440-101512`): under `pp_woq_nvfp4`, build `repack_srcs` from `expert.ptr` and make one
  `repack_nvfp4_to_woq_nk_batched(srcs, active, base, (sycl::half *) scale_base, ne00, ne01, ctx.stream(),
  ctx.device)` call. It needs no per-slot fallback: the entry chunks internally.
  - `scale_base` is the dense layout fixed above: `base + align_up_256(active * nib)`.
  - The MXFP4 batched and per-slot branches gain `&& !pp_woq_nvfp4`.
- GEMM (`:101915-101923`): under `pp_woq_nvfp4`, call `DnnlGemmWrapper::woq_gemm_batch_nvfp4(ctx, group.n_rows, ne01,
  ne00, act_base(lo), f16, act_stride, base + lo * nib, scales + lo * (ne00/16) * ne01, out_base(lo), f32,
  out_stride, hi - lo, ctx.stream(), { deps_in })`. Otherwise call today's MXFP4 call. Either call's nullopt sets
  `gemm_declined`.
- Labels: `pp_mxfp4_labels` stays `src0->type == GGML_TYPE_MXFP4`. NVFP4's act and scatter stages keep `moe.pp.*`,
  and `pp_dequant_label_name` is unused on the NVFP4 WOQ path.
- `[PP-MOE]` already prints `arm=woq|f16` from `pp_woq_arm`. Leave it as is.

**Contracts that this task updates on purpose.** For each, change the pin to the new structure and keep its mutant
coverage:
- `tests/test-sycl-moe-pp-batched-types-source.py`:
  - `claim_b_table_types` `:548-550`: the WOQ table is `{MXFP4: SOA, XMX_TILED; NVFP4: AOS}`;
  - add a claim that `moe_pp_batched_woq_arm_runs` is the executor's `pp_woq_arm` source;
  - `claim_g_labels` gains `nvfp4.pp.gemm.execute` ×1 in gemm.hpp and `nvfp4.pp.repack.nk` ×1 in convert.cpp.
- `tests/test-sycl-moe-pp-pack-source.py:57`: `act_base` and `out_base` are called 4 times each (NVFP4 WOQ, MXFP4
  WOQ, f16, compare).
- `tests/test-sycl-staged-ring-route-source.py:253-272`:
  - `ONEDNN_CALLS` adds `woq_gemm_batch_nvfp4` ×1;
  - `EXEC_SRCS_USES` and `EXEC_PTR_USES` gain the NVFP4 repack's one read of `expert.ptr` or `repack_srcs`;
  - no expert pointer reaches oneDNN.
- `tests/test-sycl-moe-exec-window-source.py:120-124`: the `WOQ_ARM` spelling follows the new `pp_woq_arm` line.
- `tests/test-sycl-moe-mmvq-tables.cpp`:
  - `:542-563` gains NVFP4 AOS rows for woq on, woq off, and nvfp4 off;
  - `:570-571` allows exactly MXFP4 and NVFP4 in the WOQ table;
  - add `moe_pp_batched_woq_arm_runs` cases, and check that `moe_pp_batched_supports_layout` is unchanged for NVFP4
    at every `(woq, aos)` combination.
- `ggml/src/ggml-sycl/tests/test-moe-pp-batched-dequant.cpp`:
  - The NVFP4 cases now expect `[PP-MOE] ... arm=woq` and `groups=1`, and keep `groups >= 3` for the other types
    (`:155`, `:494`).
  - Add NVFP4 cases whose routing puts 64, 128 and 192 rows on single experts, and one with a single active expert.
    Their NMSE tolerance stays 5e-4 (`:93`).
  - Register a second ctest, `test-moe-pp-batched-dequant-nvfp4-f16`, with `GGML_SYCL_MOE_PP_WOQ_NVFP4=0` and the
    same properties (`ggml/src/ggml-sycl/CMakeLists.txt:6549-6572`). Under it the NVFP4 cases expect `arm=f16`. If
    the test has no type filter, add `--types nvfp4` as an argv filter and use it in the second registration.
- `tests/test-sycl-pp-moe-scratch-admission-contract.py`: run it and keep it green. The reserve still uses the planned
  sizes.
- Run the source-contract sweep `sweeps.sh` (lead) and fix every red this task causes. The five known reds listed
  under "Known limits" stay red.

**Docs.**
- `docs/backend/sycl-env-vars.md`: a row after `:60` for `GGML_SYCL_MOE_PP_WOQ_NVFP4=0`. It means "NVFP4 experts take
  the f16 arm. The plan still sizes the WOQ slot", and names the version gate.
- `docs/backend/sycl-env-vars.md:487` and `:1050-1078`: one sentence each, if they name the arms by type.

**RED.**
1. The table host test cases: `ctest -R '^test-sycl-moe-mmvq-tables$'` fails.
2. The four source contracts: they fail on the new pins.
3. The device test's new expectations: the lead runs it, and it fails because the arm is still f16.

**GREEN.** The executor changes. The implementer builds `ggml-sycl`, `test-moe-pp-batched-dequant`,
`test-sycl-moe-mmvq-tables` and `llama-cli`, runs the host test and the Python contracts, and reports the device
tests for the lead.

**Commit:** `sycl: NVFP4 prompt experts run a stored-order WOQ GEMM instead of a per-expert f16 dequant`.

**Gotchas.**
- `pp_stream_windowed` (`:100927-100929`) stays false for the WOQ arm. NVFP4 is never staged
  (`moe_type_has_immutable_host_recipe`). *(Superseded by Task 29: a windowed NVFP4 op runs the WOQ arm.)*
- The phase loop (`:101619-101630`) gives the WOQ arm one phase. Do not split it.
- The scale pointer is `sycl::half *`. Offsets are in halves in the GEMM call and in bytes in the dense layout's
  `scale_base`: compute it once and name the unit.
- The primitive cache now holds one 3-D primitive per `(m, batch)` pair. Report the count after the lead's long
  prompt: the long arm's first run includes JIT time.
- `DnnlGemmWrapper::woq_nvfp4_library_ok()` exists only under `#if GGML_SYCL_DNNL`, as does the whole wrapper. The
  switch must use the same guard and return false without it, the way the executor's other oneDNN calls are guarded.
- The line numbers above are from `e42c9af2fa`. 26b-1 and 26b-3 have since merged into `ggml-sycl.cpp` and
  `convert.cpp`, so find each site by its code, not by its number.
- NVFP4 asks `ggml_prec_set_acc(GGML_PREC_BF16)` (`src/llama-graph.cpp:1917-1919`), which this executor has never
  read. The WOQ arm accumulates as fpmath f16 with `apply_to_int` gives it. Leave it as is; the device test's NMSE is
  the check.

#### Task 26b-5: Lead acceptance

Run in this order, once each, on the merged `feat/inkling2` build:
1. The device tests: `test-sycl-nvfp4-woq-repack`, `test-moe-pp-batched-dequant` and `-nvfp4-f16`.
2. The Mistral and GPT-OSS gates.
3. The Inkling gate on both cards.
4. The long prompt on both cards. It counts as run only if:
   - `[PP-MOE] ... type=nvfp4 ... arm=woq` appears;
   - its log has zero `moe_pp_batched_refusal` lines;
   - the kernel profile shows `nvfp4.pp.repack.nk` and `nvfp4.pp.gemm.execute` rows and no `moe.pp.dequant.nvfp4`
     row.

   Compare the `nvfp4.pp.repack.nk` row with its byte bound: about 6.3 MB per active expert at K = N = 2304 (36 B
   read and 40 B written per 64 values), at about 224 GB/s on the B50 and about 608 GB/s on the B70. If the row is
   more than 2x that bound, file the reorder tiling as a follow-up. The tiling has two parts:
   - make each work-group a tile of 16 n by 4 ib, stage the tile's scales in local memory, and write them as 32-byte
     runs along n, as the coalesced MXFP4 scales kernel at convert.cpp:1958 does;
   - use int32 index math and word loads of `block_nvfp4`.
   The 26b-1 quality review estimated that the scale plane's 2-byte scatter costs about 1.3-1.5x the bound, and the
   tiling is not worth doing below 2x.

   The output is compared with the Task 25 long-prompt baselines. A difference is expected, because the
   accumulation order changes. Report where it first diverges and whether the text stays coherent.
5. Perplexity on `inkling/lead/ppl-text.txt`, base and new on the same text. The base is a fresh build at
   `fork/master` `c6805bfb7` in `inkling/wt-base-c6805`, because the ppl text was rebuilt and is not verified.
   `c6805bfb7` has the same code as `f89fca439d`: everything between them is docs. The same tree is the base arm of
   the ABBA in step 8. Accept a delta within 0.5%.
6. Plan lines on the B50 for Inkling and GPT-OSS, base against new: GPT-OSS byte-identical, and Inkling with the
   weight slot up by 63.7 MB and no expert moved to the host that was resident before.
7. `sweeps.sh`, with no new red.
8. `abba.sh`, base against new. Inkling B70 pp must be REAL in the right direction. Every other cell must be NOISE or
   better.
9. Merge, then push to `fork/master` fast-forward only, under the standing authorization.

**Lead acceptance (2026-11-28), on `feat/inkling2`'s full build at `b0d0937d98`, base `c6805bfb7`.** Each device
run ran once, B70 = `level_zero:0`, B50 = `level_zero:1`, and pp / tg are in t/s. Evidence is in `inkling/t26b5-*`.
- *Device tests (B50).* `test-sycl-nvfp4-woq-repack` passes. `test-moe-pp-batched-dequant` passes 48 cases with
  NVFP4 on the WOQ arm, and `-nvfp4-f16` passes 9 cases on the f16 arm.
- *Gates.*
  - Mistral passes on the B70.
  - GPT-OSS passes on the B50 and the B70; the B50 count line is 1.
  - Inkling passes on the B70, the B50 and both cards.
- *Long prompt, 4737 tokens at `-c 8192`.*
  - B70: 381.96 / 28.31, against Task 25's 322.12 / 27.95, which is +18.6% on the prompt.
    - The profiled run prints `[PP-MOE] device=0 type=nvfp4 layout=aos arm=woq experts=125 groups=1` and no
      refusal.
    - Its profile has `nvfp4.pp.repack.nk` (880 launches, 1379.6 ms) and `nvfp4.pp.gemm.execute` (6376, 1082.3 ms).
      It has no `moe.pp.dequant.nvfp4` row.
    - The reorder moved 96,580 experts (608.8 GB) at 1.38x its byte bound at 608 GB/s. That is under 2x, so no
      tiling follow-up is filed.
    - oneDNN created 37 primitives (305 ms), once per shape.
    - The scratchpad of the 3-D NVFP4 primitive is 0 B at B = 1, 8, 32 and 128 on both cards (Task 26a's SCRATCHPAD
      lines, `jit:gemm:any`), so GEMM groups that share the pooled scratchpad cannot overwrite each other.
  - B50: 20.64 / 7.36, against Task 25's 18.86 / 7.47. The text is byte-identical to Task 25's.
  - *Step 4 assumed the B50 runs the batched executor. It does not.*
    - The plan leaves about 9.7 GB of experts on the host and drops the PP MoE ring.
    - The resident experts run the prompt through `mulmat.mmvq.id_aos_nvfp4`: 19,080 launches, 49.4 s of the run's
      60.3 s of device time.
    - So the B50 shows neither arm, no refusal and no dequant row. The task neither helps nor hurts the B50 prompt;
      `llama.cpp-lj12` owns that path.
  - The B70 text first differs from Task 25's about 20 tokens into the answer (byte 15802), as expected when the
    accumulation order changes.
    - It stays coherent.
    - Its five bullets are shorter than Task 25's and one repeats, and then the list repeats.
    - Perplexity, below, shows no loss.
- *Perplexity (B70, 6 chunks at 2048):* base 7.5957, new 7.5791 (-0.22%).
- *Plan lines.*
  - GPT-OSS on the B50 places the same. Only `MemAvailable`, `measure_ms`, `rss_file` and the tuning-cache hit or
    miss differ, and both runs choose `n_ubatch=512`.
  - Inkling on the B50 sizes a ring of 619.3 MB, up from 558.6 MB. That is the WOQ slot's +63.7e6 B.
    - The plan made with the ring is the one that is not kept. It leaves 938 experts on the host, against 910.
    - The ring is dropped in both runs, and the kept plan is identical: WEIGHT 12626.5 MB, with 9668.3 MB (early
      pass) and 10219.3 MB (late pass) served from the mapping.
    - So no expert that was resident moved to the host.
  - Inkling on the B70 has no host experts in either run.
- *Sweeps.* The audit returns rc 0. Sweep 1 runs 287 tests with three reds and sweep 2 runs 22 with one, the same four
  as at Task 25.
- *Interleaved ABBA against `c6805bfb7`.* 8 repetitions per arm, and no builder or ctest in any of 249 samples.
  Medians a / b / b2 / a2:

  | model, card | pp | tg | reading |
  |---|---|---|---|
  | Inkling, B70 | 624.48 / 747.63 / 746.07 / 618.08 | 30.34 / 30.21 / 30.48 / 30.54 | pp **+20.2%**, tg equal |
  | Mistral, B70 | 3341.97 / 3339.66 / 3333.05 / 3342.06 | 111.53 / 111.59 / 111.53 / 111.80 | equal |
  | GPT-OSS, B50 | 886.36 / 876.75 / 873.06 / 876.06 | 40.30 / 39.94 / 39.99 / 40.13 | equal |
  | Inkling, B50 tg | | 11.25 / 11.34 / 11.23 / 11.32 | equal |

  - The scorer flags Mistral pp and GPT-OSS tg as "REAL": both new medians are below both base medians, by 0.07-0.27%
    and 0.4-0.9%.
  - A reversed-order BAAB of those two cells (`t26b5-baab-*`, medians b / a / a2 / b2) moved them:
    - Mistral pp: 3348.05 / 3346.05 / 3337.13 / 3342.19, +0.11%.
    - GPT-OSS tg: 40.30 / 40.17 / 39.76 / 40.07, +0.55%.
    - Mistral tg read -0.14% on medians whose base arms sit 0.01 t/s apart, against a spread of about 0.4 t/s.
  - Pooled over both orders, every non-Inkling cell is within ±0.15%, so these are position and noise.
  - Neither path reaches the change: Mistral is dense, and a GPT-OSS decode token never enters the batched prompt
    executor. Task 25's ABBA flagged the same GPT-OSS row the same way.
- *What the task bought.* The per-expert dequant is gone. Inkling's B70 prompt runs about 20% faster at pp512 and
  about 19% faster on the long prompt, with perplexity no worse.
- *Next (scheduled 2026-11-28).* See `docs/plans/2026-11-28-sycl-multi-track-perf-roadmap.md` for the ROI-ranked
  multi-track roadmap and full specs anchored at `fdc64e95`: **Task 27a** (`fmcp` Stage 4 width lift past 512 rows,
  cutting `nvfp4.pp.repack.nk`'s 608.8 GB / 1.38 s by ~3.3× at `-ub 2048`), **Task 27b** (batched per-phase F16 dequant
  + profiler timing fix for non-WOQ Q/IQ types, `llama.cpp-cl5q` part b), **Task D1** (decode host-submission overhead:
  `binbcast` `REUSE`, `REPEAT` elision, resident-decode bundle/scratch reuse, tiny F32 GEMV), and **Task H1**
  (`IQ1_S`/`IQ1_M`/`IQ4_XS` GPU MMVQ-ID kernels + Task 21 step 1d claim-without-ring guard).

### Task 27: The direct route's host leg runs its NVFP4 tasks as one batch on the CPU arena (written 2026-11-28)

**Tracker:** `llama.cpp-lj12`, comment c-ivev, which holds the attribution and the ruling.

**Why.** On the B50, Inkling's 4737-token prompt takes 227 s (20.9 t/s). The device is busy for about 55 s of that.
- Placement leaves about 32% of the expert groups on the host. A mixed layer is not claimed by the batched executor,
  because the claim needs every expert on the card. So the layer takes the direct MMID route:
  - its card experts run `mmvq_submit_q1_nvfp4_aos_id_admitted`;
  - its HOST experts run `ggml_sycl_moe_direct_host_launch` (`ggml-sycl.cpp:93287`), one `std::async` thread per op.
- That thread calls `ggml_sycl_cpu_moe_host_aos_execute` (`cpu-dispatch.cpp:934`) once per (token, expert)
  occurrence, with `execution_rows = 1`. Each call is a full N-row GEMV: it reads all of the expert's weights, uses one
  thread, and shares nothing with the expert's other tokens.
- The node's queue then joins the job with a host task before the scatter, so the card waits on that one thread on
  every layer.
- perf (`inkling/t-lj12-attr-b50/perf.data`) puts about 127 CPU-s in `ggml_vec_dot_nvfp4_q8_0`, on 387 short-lived
  threads. That is the B50 prompt's largest cost.

**What changes.** One new executor, `ggml_sycl_cpu_moe_host_aos_execute_batch`, runs every task of a leg as one batch:
1. It checks every task with `cpu_moe_host_aos_check_into` before it computes anything.
2. It quantizes each task's activation row once, into a caller-supplied Q8 buffer.
3. It computes `output[t][n] = vec_dot(K, weight_row_n, q8[t])` over work items, each a (weight, block of 64 output
   rows) pair, on the CPU arena (`ggml_sycl_cpu_arena()`, `cpu-dispatch.cpp:3327`). An item loops its rows outermost
   and the tasks of its weight innermost, so a weight row (about 1.3 KB at K = 2304) is read from memory once for all of
   that expert's tokens.

Each output element is still one `traits->vec_dot` call on the same Q8 row and the same weight row as today, so the
result is bit-identical to running the tasks one after another. Placement, the recipe, the marker, the join and the
scatter do not change. `ggml_sycl_cpu_moe_host_aos_execute` stays as it is: it is the reference the new test compares
against, and the single-task executor.

**File scope.**
- `ggml/src/ggml-sycl/cpu-dispatch.hpp` (declaration, after `:161`), `ggml/src/ggml-sycl/cpu-dispatch.cpp` (definition,
  after `ggml_sycl_cpu_moe_host_aos_execute` at `:981`).
- `ggml/src/ggml-sycl/ggml-sycl.cpp`:
  - `moe_direct_host_work` (`:86688`) gains `ggml_sycl::mem_handle activation_q8;` (`[task][qrow]`);
  - `ggml_sycl_moe_direct_host_prepare` (`:93143`) allocates it;
  - `ggml_sycl_moe_direct_host_launch` (`:93287`) calls the batch.
- `tests/test-sycl-moe-resolved-batch.cpp`: the new host test.
- The source contracts that pin the old loop (see Contracts).

**Declaration (`cpu-dispatch.hpp`).**

```cpp
// Runs the tasks of a direct-route host leg as one batch (llama.cpp-lj12, plan Task 27). Every task is one row
// (execution_rows == 1) of a Q1_0 or NVFP4 HOST expert in AOS, and all tasks share one type, K and N; tasks may share
// a weight. q8 holds n_tasks rows of ggml_row_size(vec_dot_type, K) bytes, owned by the caller. Each task's activation
// row is quantized once into its q8 row, and output[n] = vec_dot(weight row n, q8 row) is computed over (weight, block
// of rows) items on the CPU arena. Each element is the single vec_dot call that ggml_sycl_cpu_moe_host_aos_execute
// makes, so the result is bit-identical to running the tasks one after another. Every task passes the host recipe's
// check before anything is computed. On the first refusal nothing is written, *reject names the reason and
// *failed_task the task. n_tasks == 0 is a no-op that returns true. Each task's output row must be its own.
// let_go, when not null, is read after the checks, at the start of each item and after the items: once it reads
// true, no further item starts, and the call returns false with *reject == NONE and *failed_task == n_tasks.
bool ggml_sycl_cpu_moe_host_aos_execute_batch(const cpu_moe_host_aos_task *        tasks,
                                              size_t                               n_tasks,
                                              void *                               q8,
                                              size_t                               q8_bytes,
                                              ggml_sycl::moe_batch_reject_reason * reject      = nullptr,
                                              size_t *                             failed_task = nullptr,
                                              const std::atomic<bool> *            let_go      = nullptr);
```

The `let_go` parameter, the item-level stop and the `n_tasks > 8` arena guard in step 4 were added by the
code-quality review (2026-11-28): a leg let go mid-batch waits for at most the items in hand, not the whole batch.

**Definition (`cpu-dispatch.cpp`).** Write it in this order:
1. Set `*reject = NONE`. If `n_tasks == 0`, return true.
2. Check each task with `cpu_moe_host_aos_check_into` into a `std::vector<cpu_moe_host_aos_checked>` of `n_tasks`.
   Refuse the batch, and set `*failed_task = t`, if:
   - the check refuses (keep its reason);
   - `checked.rows != 1`, as `RECIPE_MISMATCH`;
   - the task's `recipe.request.type`, `K` or `N` differs from task 0's, as `RECIPE_MISMATCH`.
3. Let `qrow = ggml_row_size(checked[0].traits->vec_dot_type, K)`, and `wrow = ggml_row_size(type, K)`. If `q8 ==
   nullptr` or `q8_bytes < n_tasks * qrow`, refuse `WORKSPACE_UNDERSIZED` with `*failed_task = 0`.
3b. If `let_go` is set, return false with `*reject = NONE` and `*failed_task = n_tasks`, before anything is quantized
   or written.
4. Quantize: for each t, `checked[t].vdt->from_float(tasks[t].activations, q8 + t * qrow, K)`. Under
   `GGML_SYCL_HAS_TBB` and `n_tasks > 8`, do it inside `ggml_sycl_cpu_arena().execute([&]{
   parallel_for(blocked_range<size_t>(0, n_tasks, 8), ...) })`, otherwise serially: a decode leg's 2-3 tasks
   quantize on the job's own thread.
5. Group: build `std::vector<uint32_t> order(n_tasks)` with 0..n-1, and `std::stable_sort` it by
   `checked[t].weight.ptr`. Then build `std::vector<std::pair<uint32_t, uint32_t>> groups`, the `[begin, end)` runs in
   `order` that share a weight pointer.
6. Items: `constexpr int rows_per_item = 64`, `blocks = (N + 63) / 64`, `n_items = groups.size() * blocks`. Item `i` is
   group `i / blocks` and rows `[(i % blocks) * 64, min(N, + 64))`. It returns at once if `let_go` is set. Its body:
   ```cpp
   for (int n = n0; n < n1; ++n) {
       const uint8_t * row = static_cast<const uint8_t *>(checked[order[g.first]].weight.ptr) + size_t(n) * wrow;
       for (uint32_t j = g.first; j < g.second; ++j) {
           const uint32_t t = order[j];
           float dot = 0.0f;
           traits->vec_dot(K, &dot, sizeof(float), row, 0, q8b + size_t(t) * qrow, 0, 1);
           tasks[t].output[n] = dot;
       }
   }
   ```
   Under `GGML_SYCL_HAS_TBB` and `n_items > 1`, run the items in `ggml_sycl_cpu_arena().execute(...)` with
   `parallel_for(blocked_range<int>(0, n_items, 1), ...)`. Otherwise run them in a plain loop.
7. If `let_go` is set, return false with `*reject == NONE` and `*failed_task = n_tasks`. Otherwise call
   `ggml_sycl_watchdog_heartbeat()` once, after the items, as the single-task executor does once per task, and
   return true.

The batch writes straight into `tasks[t].output`. It does not use the recipe workspace (`task.workspace`) and does not
copy through it. The check still validates the workspace lease, as today.

**Prepare (`ggml_sycl_moe_direct_host_prepare`).** The traits lookup and its refusal come before the work object is
made, so a refused leg allocates nothing; the allocation follows the `output` allocation (`:93224-93228`):
- `const size_t q8_size = host.size() * ggml_row_size(<the type's vec_dot_type>, K);`. Take the type from
  `ggml_sycl_get_type_traits_cpu(src0->type)->vec_dot_type`, the way `cpu_moe_host_aos_check_into` finds it
  (`cpu-dispatch.cpp:901-902`). If the traits or the `vec_dot_type` traits are missing, refuse
  `refuse_workspace("activation_q8", 0, std::nullopt)`.
- Allocate `work->activation_q8` with `allocate_managed_host_pinned(queue, ctx.device, q8_size,
  alloc_role::EXPERT_STAGING, runtime_category::HOST_COMPUTE, "moe_direct_host_activation_q8", ...)`. On failure,
  `refuse_workspace("activation_q8", q8_size, std::nullopt)`. It has no plan term, the same as `activation` and
  `output`. It is `host.size()` rows of `ggml_row_size(vec_dot_type, K)` bytes, about 0.27x the f32 bytes of that
  many rows. It is not a quarter of the f32 activation span: the span holds dense rows, and for gate_up (`ne11 == 1`) up
  to top_k tasks share one dense row, so the Q8 buffer can be about 2.1x the span: Inkling's top_k is 8
  (`n_expert_used = 8` in its load log, as the 2026-11-28 re-review read it), and 8 x 0.27 is about 2.1. It is
  unplanned like `activation` and `output`, and fits through the same host SCRATCH headroom (corrected 2026-11-28,
  code-quality review).
- Update the comment at `:93202-93204` to list `activation_q8` with the buffers that have no plan term.

**Launch (`ggml_sycl_moe_direct_host_launch`).** Replace the per-task loop (`:93300-93319`) with:
```cpp
if (held->let_go.load(std::memory_order_acquire)) {
    throw std::runtime_error("MUL_MAT_ID direct route host job let go before its tasks ran");
}
ggml_sycl::moe_batch_reject_reason reject = ggml_sycl::moe_batch_reject_reason::NONE;
size_t                             failed = 0;
bool                               executed = ggml_sycl_cpu_moe_host_aos_execute_batch(
    held->tasks.data(), held->tasks.size(), held->activation_q8.resolve().ptr, held->activation_q8_bytes,
    &reject, &failed, &held->let_go);
```
- After the injection, `!executed` with `reject == NONE` and `let_go` set throws
  `"MUL_MAT_ID direct route host job let go before all its tasks ran"`: the batch stopped, and refused nothing.
- `moe_direct_host_work` stores `size_t activation_q8_bytes` next to the handle, set in prepare.
- Keep the `GGML_SYCL_Q1_NVFP4_ROUTE_TESTING` injection as it is, once per job, setting `failed = 0`.
- On `!executed`, log `[MOE-HOST-JOB] ... occurrence=%u` with `held->occurrences[failed]` (guard `failed <
  occurrences.size()`), then throw as today.
- Update the comments on `moe_direct_host_work` (`:86684-86687`, and the `workspace` field "used by each task in turn")
  and on the launch (`:93284-93286`): the job runs its tasks as one batch on the CPU arena, and the recipe workspace is
  checked but not written by the batch.

**RED (host test, `tests/test-sycl-moe-resolved-batch.cpp`).** Add `test_host_aos_execute_batch()` beside the
existing host-executor test (`:960-1070`), built the same way (`route_for`, `plan_moe_host_workspace`,
`build_moe_resolved_batch`, an aligned workspace). Run it for `GGML_TYPE_NVFP4` and `GGML_TYPE_Q1_0` at K = 256 and N
= 96, so the last row block is partial.
1. Three expert weight buffers with distinct contents. Seven tasks on experts `{0, 1, 0, 2, 1, 0, 2}`, each with its
   own activation row (`float((k * 7 + t * 3) % 13) / 4.0f - 1.5f`), each `execution_rows = 1`.
2. Expected: run `ggml_sycl_cpu_moe_host_aos_execute` on each task into its own `expected[t]` row.
3. Batch: outputs set to 99.0f, a q8 buffer of exactly `7 * qrow` bytes, `execute_batch` returns true, and
   `std::memcmp(output, expected)` is 0 for every row. The check is bit-exact, not a tolerance.
4. `q8_bytes = 7 * qrow - 1`: returns false with `WORKSPACE_UNDERSIZED`, and every output float is still 99.0f.
5. Task 4 with `execution_rows = 2` (keep its admitted rows at 2 or more): returns false, `RECIPE_MISMATCH`,
   `failed_task == 4`, and every output is still 99.0f.
6. `n_tasks = 0`: returns true and writes nothing.
7. One task alone matches its serial row bit-exactly, so a group of one is covered.

Run: `ctest --test-dir build -R '^test-sycl-moe-resolved-batch$' --output-on-failure`. Before GREEN it fails to
compile, because the function does not exist.

**GREEN.** The executor, the prepare and the launch above. Build `ggml-sycl`, `test-sycl-moe-resolved-batch` and
`llama-completion`, then run the host test and the source contracts below. Report the device runs for the lead; the
implementer runs none.

**Contracts that this task updates on purpose.**
- `tests/test-sycl-watchdog-progress-tick-source.py`: W6 pins the heartbeat in `ggml_sycl_cpu_moe_host_aos_execute`.
  Keep W6, and add a claim that the batch calls `ggml_sycl_watchdog_heartbeat()` exactly once, after its item loop
  and outside it, with a mutant that moves the call into the loop.
- `tests/test-sycl-private-cpu-traits-source.py` (`:130`): the count of trait lookups in `cpu-dispatch.cpp` changes if
  the batch adds one. Update the count and its comment.
- Run `inkling/lead/t7a/sweeps.sh` (the lead's) on the branch tip, or both of its sweeps by hand. Fix every red this
  task causes. The four known reds stay red.

**Commit:** `sycl: the direct MMID route's host leg runs its NVFP4 tasks as one batch on the CPU arena
(llama.cpp-lj12)`. Stage only the files above.

**Gotchas.**
- Bit-exactness is the acceptance check on the device too: Inkling's B50 long-prompt text must stay byte-identical to
  `inkling/t26b5-long-b50-b0d0937d98/out.txt`. Do not change the quantization (`vdt->from_float` per task row), the
  vec_dot call or its arguments. Do not accumulate over K blocks in a new order.
- `ggml_sycl_cpu_arena()` and `ggml_sycl_tbb` exist only under `GGML_SYCL_HAS_TBB` (`cpu-dispatch.cpp:54-60` and
  `:3324-3331`). The arena is defined after `:981`, so declare it before the batch function. A forward declaration
  is already at `:377`; use it.
- The body must not throw, and nothing in it allocates. `order` and `groups` are built before the parallel region.
- Tasks of one weight may be far apart in occurrence order. The output rows stay in task order (`tasks[t].output`), so
  the scatter is unchanged.
- The job thread is the leg's `std::async` thread. Calling `arena.execute` from it makes it the arena's master; that is
  how `cpu_expert_mul_mat_batched_run`'s non-pool callers run too (`cpu-dispatch.cpp:1545-1551`).
- Decode also takes this leg on the B50: about 2-3 host tasks per op. The batch parallelizes those over row blocks as
  well. The lead's ABBA has an Inkling B50 tg cell for this. Do not add a work threshold unless that cell regresses.
- Line numbers are from `fdc64e955`. Find each site by its code.

**Lead acceptance.** Run in this order, once each, on the merged `feat/inkling2` build:
1. The Mistral and GPT-OSS gates, and the Inkling gate on the B70, the B50 and both cards.
2. The B50 long prompt, plain:
   - its text must be byte-identical to `t26b5-long-b50-b0d0937d98/out.txt`;
   - record its pp / tg against 20.64 / 7.36.
3. The B50 long prompt under `perf record -F 49` (`run-long-perf.sh`): `ggml_vec_dot_nvfp4_q8_0`'s samples must be
   spread over the arena's threads, not on one thread per job. Record its CPU-s against 127.
4. `sweeps.sh`, with no new red.
5. `abba.sh`, base `fdc64e955` against new, with a fifth cell: Inkling B50 pp512.
   - That cell must read REAL-UP.
   - The Inkling B50 tg cell must be NOISE or REAL-UP.
   - Every other cell must be NOISE. A flag under 1% gets a BAAB before it is read as real.
6. Merge, then push to `fork/master` fast-forward only, under the standing authorization.

**Lead acceptance record (2026-11-28), on `feat/inkling2`'s full build at `5f00984a52`, base `fdc64e955`.** Each
device run ran once, B70 = `level_zero:0`, B50 = `level_zero:1`, and pp / tg are in t/s. Evidence is in `inkling/t27-*`.

*Review.* Spec review PASS. Quality review FAIL, then fixed. Re-reviews r2, r3 and r4 PASS. Every finding, minors
included, was fixed by the implementer.

*Host test.* `test-sycl-moe-resolved-batch` passed under `GPU.lock` at `5f00984a52`.

*Step 1, gates.*
- Mistral passes on the B70.
- GPT-OSS passes on the B50 and the B70 (count line 1).
- Inkling passes on the B70, the B50 and both cards.
- No kernel fault line appeared on any run.

*Step 2, long prompt (4737 tokens at `-c 8192`).*
- B50: 22.24 / 7.85, against 20.64 / 7.36, which is +7.8% / +6.7%. The text is byte-identical to
  `t26b5-long-b50-b0d0937d98`.
- B70: 368.06 / 28.34, against 381.96 / 28.31. The B70 has no host leg, and its text is byte-identical too.

*Step 3, perf. NOT MET.*
- `ggml_vec_dot_nvfp4_q8_0` takes 6560 samples, about 134 CPU-s. That is the same work as before, as a bit-exact
  batch must be.
- About 98 CPU-s ran on the leg's `std::async` job threads: 157 short-lived threads, each almost entirely vec_dot.
- The 22 arena workers, mostly on the E-cores, took about 18 CPU-s.
- So the batch runs, but `arena.execute(parallel_for)` barely spreads its items. That is why the long prompt gained
  14 s and not the ~100 s the attribution allowed.
- The cause is open: `llama.cpp-o1hw`, with hypotheses and a first probe.

*Step 4, sweeps.* There is no new red.
- Sweep 1 has the three known reds: `test-llama-lazy-declaration-source`, `test-llama-lazy-range-record-source` and
  `test-llama-context-cpu-only-compile`. `sycl-private-cpu-traits-source` is now green.
- Sweep 2 is 22 of 22, run with the build registered on miniconda's python. The first run of sweep 2 had the
  alloc-zone family red and three skips. That came from a detached build that had re-registered `/usr/bin/python3`,
  not from the code.

*Step 5, ABBA* (8 reps per arm, per-arm medians).
- Inkling B50 pp512: 33.96 / 34.11 to 40.88 / 40.57, **REAL-UP, +19.6%**.
- Inkling B50 tg128: 10.61 / 10.62 to 11.60 / 11.59, **REAL-UP, +9.2%**.
- The Inkling B70 and Mistral B70 cells read MIXED or REAL-UP by under 0.2%.
- GPT-OSS B50 pp read REAL at -0.5%, and its tg read MIXED.
  - A reversed-order BAAB of that cell flipped pp to REAL-UP.
  - Pooled over both orders, pp is -0.11% and tg -0.19%, both within one stddev (pp stddev about 15). The cell is
    noise.

*Decision.* The change is pushed although step 3 is not met. It is bit-exact; it gains on the B50 prompt and decode;
it regresses no cell. The part of the leg that does not parallelize yet is no slower than before Task 27. Making the
arena actually spread the items is `llama.cpp-o1hw`.

### Task 28: The CPU dispatch path runs its NVFP4 and Q1_0 recipe tasks as one batch too (written 2026-11-28, llama.cpp-o1hw)

**Track:** A. **Depends on:** Task 27 (merged; the batch function exists). **Tracker:** `llama.cpp-o1hw`.

**Why.** Task 27's lead acceptance found that the B50 long prompt still spends about 98 of its 134 vec_dot CPU-s on
short-lived `std::async` job threads, with no arena worker running a single vec_dot in those windows
(`inkling/t27-long-perf-b50-5f00984a52/perf.data`; per-window table from `perf script -F tid,time,ip,sym`).
- That is 118 windows of 0.4-1.0 s each, one thread busy, 100% `ggml_vec_dot_nvfp4_q8_0`, no TBB frame.
- They are the legacy CPU dispatch path of `ggml_sycl_mul_mat_id`, not the direct route's host leg that Task 27
  batched. Its `immutable_host_recipe` job (`ggml-sycl.cpp`, about `:98317`) still loops
  `for (task : tasks) ggml_sycl_cpu_moe_host_aos_execute(task)`, one task and one thread at a time.
- Which ops take it: the executor logs `[MOE-EXEC-TRACE] dev 0 layer N: cpu (... ring-unavailable)` for layers 15,
  16 and 17 (three ops each per ubatch) and 18 and 19 (one each): 11 ops per 512-token ubatch, 110 over the prompt.
  The plan keeps those layers' experts on the host, so every expert of them runs on this path.
- The same loop serves decode for those layers, so tg may move too.

**What changes.** One file of production code, `ggml/src/ggml-sycl/ggml-sycl.cpp`, in `ggml_sycl_mul_mat_id`'s
`if (immutable_host_recipe)` branches (find each site by its code; line numbers are from `3789a37f6`):
1. *Setup, next to `recipe_tasks.reserve(n_cpu)` (about `:98195`).* Allocate the batch's Q8 buffer, on the dispatch
   thread, before any task is built:
   - `src0_traits = ggml_sycl_get_type_traits_cpu(src0->type)`, `vdt_traits = ggml_sycl_get_type_traits_cpu(
     src0_traits->vec_dot_type)`. If `src0_traits` or its `vec_dot` is null, or `vdt_traits` or its `from_float` is
     null, `throw ggml_sycl_fallback_error("MUL_MAT_ID Q1/NVFP4 host batch has no Q8 quantizer")`, as the recipe
     workspace's failure does just above. Mirror `ggml_sycl_moe_direct_host_prepare` (`:93225-93236`).
   - `recipe_q8_bytes = n_cpu * ggml_row_size(src0_traits->vec_dot_type, K)`. Allocate it with
     `allocate_managed_host_pinned(*stream, ctx.device, recipe_q8_bytes, ggml_sycl::alloc_role::EXPERT_STAGING,
     ggml_sycl::runtime_category::HOST_COMPUTE, "moe_cpu_dispatch_activation_q8", &recipe_q8_owner)`,
     `recipe_q8_owner` a `ggml_sycl::mem_handle` declared beside `recipe_workspace_owner` (the names follow it). No
     zero-init, no plan term (as the direct leg's `activation_q8`). On failure
     `throw ggml_sycl_fallback_error("MUL_MAT_ID Q1/NVFP4 host batch Q8 buffer unavailable")`: a message of its own,
     since "has no Q8 quantizer" names the traits check only.
2. *The job (about `:98317`).* The lambda captures `q8_owner = std::move(recipe_q8_owner)` and
   `q8_bytes = recipe_q8_bytes`, and its loop becomes one call:
   ```cpp
   prologue();
   ggml_sycl::moe_batch_reject_reason reject = ggml_sycl::moe_batch_reject_reason::NONE;
   size_t                             failed = 0;
   if (!ggml_sycl_cpu_moe_host_aos_execute_batch(tasks.data(), tasks.size(), q8_owner.resolve().ptr, q8_bytes,
                                                 &reject, &failed, nullptr)) {
       GGML_ABORT("[CPU-TG] host AOS expert recipe refused: %s (task %zu); its host-expert rows would be dropped "
                  "(llama.cpp-93tw)", ggml_sycl::moe_batch_reject_reason_name(reject), failed);
   }
   ```
   `let_go` is null: this path has no let-go. A refusal still aborts, as the loop's did (llama.cpp-93tw, z4kd): the
   job runs after its MUL_MAT_ID returned, so nothing is left to refuse to. Keep `GGML_UNUSED(workspace_owner)`.
3. *`cpu-dispatch.hpp`.* Say in the comment above `ggml_sycl_cpu_moe_host_aos_execute` that it is now the reference
   executor for the batch's bit-exactness tests, with no production caller. Do not delete it.
4. *Nothing else.* Not the quantization, not the vec_dot call, not the batch function, not the direct leg.

**RED.** The path sits inside `ggml_sycl_mul_mat_id` and cannot be unit-tested on a card. Add a source contract to
`tests/test-sycl-moe-resolved-batch-source.py`, in the style of its Task 27 cases (read the file first):
- the `immutable_host_recipe` job calls `ggml_sycl_cpu_moe_host_aos_execute_batch`;
- no `ggml_sycl_cpu_moe_host_aos_execute(` call remains in `ggml-sycl.cpp`;
- `moe_cpu_dispatch_activation_q8` is allocated, a failed allocation throws, and its owner reaches the job;
- three `re.subn` mutants make it fail: put the per-task loop back, drop the q8 owner capture, pass a non-null `let_go`.
Run it first and watch it fail on `3789a37f6`, then make it pass.

**Contracts that will move.** The Task 27 changes touched the watchdog test W7, `private-cpu-traits`, `mixed-direct`,
`host-role-routing`, the static-storage inventory CSV and `docs/backend/sycl-env-vars.md`. Run the same sweeps
(`bash scripts/check-ctest-safety-net.sh` is not needed; the Python-only ones are) and update what a changed call or
count requires. The host test `test-sycl-moe-resolved-batch` is device-labelled: build it, do not run it.

**Gotchas.**
- Bit-exactness is the device acceptance: the B50 long prompt's text must stay byte-identical to
  `inkling/t26b5-long-b50-b0d0937d98/out.txt`.
- `q8_owner` must outlive the job: the lambda's capture owns it. The capture lives in the `std::async` shared state, so
  it is released when the last copy of the job's future is destroyed, as `workspace_owner` is. Never store
  `resolve().ptr`.
- Tasks of this path are one row each (`execution_rows = 1`) and have distinct output rows (`out_pinned + ci * N`),
  as the batch requires.
- The arena is entered from the job's `std::async` thread, as it is for the direct leg.
- The batch checks every task before it writes anything, so a refusal leaves no partial output.
- Put miniconda's `bin` first on `PATH` for every build: the registered `Python3_EXECUTABLE` otherwise moves to
  `/usr/bin/python3` and the alloc-zone contracts go red.

**Lead acceptance.** Once each, on the merged build:
1. The Mistral and GPT-OSS gates, and the Inkling gate on the B70, the B50 and both cards.
2. The B50 long prompt, plain: byte-identical text; record pp / tg against 22.24 / 7.85.
3. The B50 long prompt under `perf record -F 49`: the vec_dot samples must now sit on the arena's threads, not on
   one job thread per op. Record the CPU-s of the job windows against 98.
4. `sweeps.sh`, no new red.
5. `abba-t27.sh` with the base at `3789a37f6`: Inkling B50 pp512 and tg128 must read REAL-UP or NOISE, every other cell
   NOISE; a flag under 1% gets a BAAB.
6. Merge, then push to `fork/master` fast-forward only.

**Lead acceptance record (2026-11-28), on `task/inkling2-t28`'s full build at `9318251553`, base `3789a37f6` (the Task 27
build, code at `5f00984a52`).** Each device run ran once, B70 = `level_zero:0`, B50 = `level_zero:1`, and pp / tg are in
t/s. Evidence is in `inkling/t28-*`.

*Review.* Spec and quality reviews passed; every finding, minors included, was fixed by the implementer.

*Host test.* `test-sycl-moe-resolved-batch` passed under `GPU.lock`.

*Step 1, gates.*
- Mistral passes on the B70; GPT-OSS passes on the B50 and the B70 (count line 1).
- Inkling passes on the B70, the B50 and both cards. No kernel fault line appeared on any run.

*Step 2, long prompt (4737 tokens at `-c 8192`).*
- B50: **43.15 / 10.12**, against 22.24 / 7.85 (Task 27) and 20.64 / 7.36 (Task 26b-5): prompt eval 109.8 s, down from
  213 s. The text is byte-identical to `t26b5-long-b50-b0d0937d98`.
- B70: 368.06 / 20.39 under a peer build's tail; the interleaved ABBA's B70 Inkling tg cell is 30.2 (MIXED), so the dip
  is host contention, not the change. Text byte-identical.

*Step 3, perf.* MET. `ggml_vec_dot_nvfp4_q8_0` now runs on 23 persistent arena workers, which carry 96% of its CPU-s.
The one-thread-per-op job windows are gone: the legacy CPU dispatch path entered the arena for the first time.
The root cause was that `ggml_sycl_mul_mat_id`'s `immutable_host_recipe` job kept its own serial per-task loop, which
Task 27 did not cover (`llama.cpp-o1hw`).

*Step 4, sweeps.* There is no new red. Sweep 1 has the three known reds (`test-llama-lazy-declaration-source`,
`test-llama-lazy-range-record-source`, `test-llama-context-cpu-only-compile`); sweep 2 is 22 of 22.

*Step 5, ABBA* (8 reps per arm, per-arm medians; 73 of 335 busy samples, all from the peer's single-thread tests).
- Inkling B50 pp512: 40.14 / 40.30 to 55.42 / 55.87, **REAL-UP, +38%**.
- Inkling B50 tg128: 11.67 / 11.75 to 12.95 / 12.92, **REAL-UP, +10.9%**.
- Inkling B70 pp and tg, GPT-OSS B50 pp and tg: NOISE or MIXED.
- Mistral B70 pp: NOISE. Mistral B70 tg read REAL at -0.07% (a=111.46, b=111.38, b2=111.39, a2=111.40). A reversed-order
  BAAB (b a a2 b2) read b=111.62, a=111.77, a2=111.87, b2=111.81: MIXED, pooled -0.1%, inside one stddev (0.4). The
  cell is noise.

*Decision.* Pushed. It is bit-exact, it gains on the B50 prompt and decode, and it regresses no cell. Follow-ups:
`llama.cpp-wd42` (the recipe path's `zero_init` blocking waits) and the mixed-layer device MMVQ, which now holds about
47 s of the long prompt.

## Tracker tasks owed (kept here because the tracker is unreachable from the lead session)

*Left by Task 21, step 1d (2026-11-24):*
- **[Scheduled: Task H1 in `docs/plans/2026-11-28-sycl-multi-track-perf-roadmap.md`]** IQ expert types have no device prompt route without the ring. IQ1_S, IQ1_M and IQ4_XS have no MMVQ id kernel, so
  a resident prompt node of theirs runs only on the batched oneDNN executor, in the PP MoE ring, and decode stays
  refused for them. Step 1d therefore keeps their ring even where the plan made with it leaves their experts on the
  host, and a model whose IQ experts overflow a card pays the ring's room in experts moved to the host. The executor's
  claim also admits such a node without asking for the ring (`ggml_sycl_moe_pp_onednn_batched_claims_tensor`), so a
  device with no ring published would admit a node it then declines with SCRATCH_UNPLANNED and has no kernel for.
  Wanted: an MMID kernel for these types (which would let step 1d drop their ring by its own rule), and a claim that
  declines where no ring is planned.
- A staged load logs one plan's `[PLACEMENT]` and `[SYCL-PLAN]` lines per pass, and nothing says that the early
  pass's plan is replaced by the late pass's. On the B50 Inkling load the early pass served 9668.3 MB of experts from
  the mapping and the late pass, whose plan is kept, 10215.0 MB, so the log gives two answers (three with the plan
  the ring drop replaces, whose WARN says so). The planner cannot tell a plan that will be replaced; wanted: the
  stage says which pass's lines describe the kept plan, or the early pass's plan lines move below WARN. The ring
  decision's keep lines are per pass too: a keep marks nothing, so a held arena's WARN can print at the early and the
  late pass of one load.
- A ring kept after a give-back rebuilt the arena (its WEIGHT room did not grow) is followed by an ordinary rebuild
  for the plan with the ring, not a restore: SCRATCH and ONEDNN zones a kept arena held above that plan come back at
  the plan's sizes, and the DIRECT cap's snapshot is taken again. A reserve that changes layout takes that path (a B50
  reserve right after a destroy falls back to two chunks); the second rebuild can land in several chunks too, and the
  device is then planned once more with the ring, on less WEIGHT room than a drop would have left. Wanted: the
  give-back answers the WEIGHT zone it would build before it rebuilds, so it never rebuilds an arena it must then
  rebuild back. The give-back ensure can also print SCRATCH plan lines for the plan without the ring that a keep then
  discards.

*Left by the merged-tree runs of 2026-11-22 (`baf7cf05a`):*
- `test-llama-archs` cannot load a model on this tree, on one card or two, for any architecture (rc 255,
  `docs/backend/data/inkling2/t8e-archs-refusal-0e9d878b6.txt`). The refusal text is "plan override nested";
  with `-v` the backend names the real cause: `[LOAD-PLAN] measure plan override: no plan staged for load 1
  at stage 0`. The test builds its models in memory (`llama_model_init_from_user`, or a temp file with
  `load_mode=NONE`), and for that load no probe plan is staged, so the load-time measure refuses. It is
  tracker task 37na (2026-11-02, recorded for the two-card form at `0665bc65e`); nothing on this branch
  touches the functions on that path, and a real file load is not affected. Two defects: (1)
  `llama_measure_plan_override` (`src/llama-load-measure.h`) gives one string to three causes (a nest, no
  plan staged, a refused KV re-fit) and the cause is a WARN the test's log level drops; (2) a load from user
  data stages no plan. The fix names the three causes in the refusal and makes that load stage a plan or an
  explicit no-plan answer the measure accepts by name; it does not add a way to skip the measure. Until then
  no task's `test-llama-archs` criterion can be met, and Task 8e's maps for nanbeige, metis16 and hrm_text
  stay unrun.
- `test-backend-ops -o MUL_MAT_ID` is not clean on the merged tree: 150 FAIL on the B70, 151 on the B50
  (`docs/backend/data/inkling2/t8g-tbo-mmid-baseline-baf7cf05a-b70.txt`). 111 are the `skip=1` cases (expert
  id -1) of every admitted type: no device route gives ggml's zero row for a skipped id. 37 are MXFP4, NVFP4
  and Q1_0 cases with `skip=0`, whose routes need a placement plan the test does not have: the graph fails
  ("graph compute failed ... not comparing"). Production top-k never emits -1, and a model load has a plan,
  so no gate sees either.
- The Q1_0/NVFP4 direct route copies the ids to the host and waits for them on every expert node
  (`ggml_sycl_copy_ids_to_host` under `MOE_WAIT_B1`): 88 waits per decoded Inkling token. Task 8g's BF16
  route reads the ids on the card from the tensor's full-coverage table. Candidate for Stage 3: the same for
  Q1_0/NVFP4 when every expert is on the card. *(Done for all-resident NVFP4 decode in Task 18; per-node host cost
  follow-up scheduled as Task D1c in `docs/plans/2026-11-28-sycl-multi-track-perf-roadmap.md`.)*
- **[Scheduled: Task D1a in `docs/plans/2026-11-28-sycl-multi-track-perf-roadmap.md`]** The bin-broadcast op submits a marker per op in its default event mode and waits on the whole queue after
  any op with a staged host source (`binbcast.cpp`). Candidates for Stage 3; the census after Tasks 8g and 8i
  says who still stages.
- **[Scheduled: Task D1b in `docs/plans/2026-11-28-sycl-multi-track-perf-roadmap.md`]** The residual query weights (`attn_res_query`, `ffn_res_query`, `output_res_query`, `msg_query`) go through
  a `REPEAT` that is an identity copy at one token (`src/models/inkling2.cpp`, `graph::mix`): 208 dispatches
  per decoded token.
- GPT-OSS's 72 expert `.bias` tensors are planned dense on the card and registered as expert weights, the
  dense preload skips them, and `ADD_ID` reads them through `get_data_ptr_slow` (Task 8i's checkpoint, a
  read). Same family of defect as the `.scale` tensors; not measured.
- The other lists of auxiliary suffixes of an expert family (`moe-control-plan.cpp`'s `IGNORED` candidates
  among them) do not ask Task 8i's predicate. One rule, several spellings.
- Two aborts on the mixed card-and-host path stay after Task 8c: `GGML_ABORT("Deferred scatter failed")`
  in the pending-scatter flush (its callers `free` and `synchronize` return nothing) and the retained
  core's worker abort. An abort is a broken part: each needs a way to fail the graph at its boundary.
- On the B50 one decoded Inkling token can hold up to 288 pinned host workspaces live at once on the mixed
  path (Task 8c's count, a read). Not measured against `Shmem`.
- A lead mistake, found 2026-11-22: three "B50" runs of `sycl-q1-nvfp4-admitted-device` ran on the B70,
  because a ctest registration's `ENVIRONMENT` overrides the caller's selector. The runner now runs the binary
  for any card but the registered one and fails the step unless the log names the card it was asked for. A
  device run is evidence for a card only when its own log names that card.
- The NVFP4 expert launch (`mul_mat_vec_q_id`, `mmvq.cpp`) has the range risk Task 8g's kernel had: its
  global range grows with the micro-batch and nothing checks it against an int. A read, not a failure seen.
- The two UE4M3 scale decodes disagree on one byte: the CPU's (`ggml_ue4m3_to_fp32`, `ggml-impl.h`) reads 0xFF
  as 240, because it zeroes only 0x00 and 0x7F and ignores the sign through `(x >> 3) & 0xF`; the SYCL one
  (`ggml_sycl_ue4m3_to_fp32`, `common.hpp`) reads it as 0, because it zeroes `(x & 0x7f) == 0x7f`. Every other
  sign-set byte decodes alike. No quantizer writes the sign bit, so no model holds 0xFF; Task 21's device test never
  writes it. Neither decode was changed. The fix is to refuse a sign-set or NaN scale at load, the CPU decode's own
  TODO.
- `ggml_sycl_mul_mat_id`'s catch calls `std::exit(1)` on a SYCL exception it does not recognise. An exit is
  an abort by another name: the graph should fail at its boundary.
- `test-sycl-bf16-mul-mat` throws uncaught when no `opencl:cpu` device exists, as Task 8g's kernel test
  did. It should skip with 77.
- The canonical gate script prints `sha=` of its own tree, not of the tree whose `build/` it ran. A gate
  run from a task tree is labelled with the integration tree's commit.
- The single-chunk VRAM arena reservation can fail right after the early arena is destroyed (seen once, GPT-OSS
  on the B50, 15 ms after the destroy, evidence in `t8g-lead-runs-acdfc762c.txt`). Nothing is logged. The
  two-chunk fallback takes a fixed 128 MB KV reserve from the weight zone when the plan held 6 MB, so 8 expert
  triplets went to the host and decode read 9.9 t/s for 27.5. The gate passed. Wanted: a WARN on the failed
  reservation, a bounded retry (the driver's free figure is stale-low after a destroy), and a KV zone in the
  fallback sized from the plan.
- The BF16 route's device test has no case for an activation view at a 4-byte offset (the float4 guard). It
  needs the route's log line to print the activation form.
- The watchdog contract cannot see a test named through a variable or a wrapper function in a property call.
- `test-sycl-moe-resolved-batch` was labelled `host` and reserves a ~29.9 GB VRAM arena on the B70; it also
  crashed at exit (a cache destructor asked a destroyed device manager for its index). Task 8c fixes both.
- The kernel profiler reports `failed_timestamps` (11187 in the replay-off load): its totals are lower bounds.
- The kernel profiler's `moe.pp.dequant.<type>` label times an empty marker, not the dequant kernel (Task 21's
  profile: 17,086 samples of 0.1 us for NVFP4). The f16 converters return no event, so the label asks the queue for
  `ext_oneapi_get_last_event()`, and the installed runtime (oneAPI 2026.2) answers that with a new marker it enqueues
  (`urEnqueueEventsWait`), whose start follows the kernel's end on an in-order queue. The kernel's time is in no
  label, and each sample adds one enqueue to a profiled run only. Fix: a two-event record in the profiler, a marker
  before the converter and one after, timed end to end (`after.command_end - before.command_end`), which covers every
  converter without changing their signatures and can label the MXFP4 SOA dequant too, which has no label today.
- Task 8c, host leg cost: one `std::async` thread and one host SCRATCH leg per mixed node, about 96 spinning
  threads per decoded token on the B50. They are bounded to 2 or 3 in flight only by the ids host wait
  (`ggml_sycl_copy_ids_to_host`) and the per-layer ids cache: removing that wait needs a bound first.
- Task 8c, plan terms: the host leg's activation and output buffers have no plan term (only the recipe
  workspace has `moe_host_recipe_workspace_bytes`). They fit through host SCRATCH headroom. Size a term in
  `compute_placement_plan`, with the prompt leg's pinned-memory size.
- Task 8c, placement: the B50 cost line reads `cpu-expert 40 GB/s, unmeasured bf16/nvfp4`. The Q1_0 and NVFP4
  rows of the CPU expert rate table are Tasks 15 and 16's; until then the KV-versus-experts choice on the B50
  rests on a default.
- Task 8c, not covered on a device (pinned by source contracts only): a strided or view ids input on a mixed
  batch, a prompt above 33 tokens in the fixture, a synchronous throw after launch, the park path, a let-go at
  exit, an expert moving from card to host between nodes. A marker failure on the no-throw path can leave the
  job waiting (the MXFP4 marker jobs have the same exposure). The join holds a SYCL host-task thread for the
  job's whole run.
- Task 8c, second card: the direct route does not take a `residency=secondary` operand and says so by name. Since
  the storage-tier merge of 2026-11-23 that line is a decline (`[MOE-DIRECT-DECLINE] ... failed=card_or_host`), and
  the op goes on to the retained core. No run exists of either the decline or what the retained core then does with
  such an operand. Task 8d's.
- The lead's gate scoring counted the two-GPU startup warning as a lost device (`device_lost: 1`). The
  scratch runner ignores that line now; `scripts/sycl-canonical-gates.sh` should own the check.
- A lead mistake to keep out of the next round: a throughput pair was read while implementer builds started
  inside it, and two slow arms were chased as a regression for five loads. Builders are sampled at both
  ends of an arm now, and an implementer's build waits for the bench's `done` file.
- A lead mistake to keep out of the next round: the contract sweep (`-j 4`) ran beside the device chain and
  overlapped the bench step. A bench step runs with nothing else of the lead's on the CPU.
- From Task 8e's re-review: the commit message of `8050f81b3` words its change loosely (not amended, by
  rule); `ALIAS_RE` in `tests/test-sycl-kv-slot-layer-source.py` scans for the aliasing forms known today and
  its comment says so.

The codescout `task_*` tools fail in the lead's session (2026-11-22: the session's index root is a directory
that no longer exists). Until someone files these, this list is the record. Each line is one task.

*Found by Task 7's lock analysis (section 12.5 non-conformances, all older than this branch):*
- `replace_plan`'s prepared-replacement erase and `recover_quarantined`'s sweep of retired contexts can drop the
  last owner of a context's pools under the MMID registry mutex, which runs final `mem_handle` destructors and
  their free-path locks under a ranked lock.
- The quarantine resets under the MMID pool mutexes can do the same with a graph retention record or an
  admission authority.
- `recover_quarantined(wait=true)` calls `wait_and_confirm` under the registry and pool mutexes; on the
  `MUL_MAT_ID` path the graph-compute lock and the context's graph mutex are held too. A host wait under locks.
- The runtime KV-update path materializes the MMID pools (`unified_allocate`) under the inventory mutex when
  the geometry changes (the non-stable transaction branch).
- `ExpertPrefetcher::mutex_` is not in the 12.5 table; on a load-bound thread it reaches the plan mutex.

*Left by Task 7's reviews (2026-11-22):*
- Move the into-empty republication (`ggml_sycl_republish_current_plan_into_empty`) to a graph boundary, like
  the expert loan, so graph compute stops taking the inventory lock under the graph-compute locks at that
  site. The other four sites are in section 12.5.
- `ggml_sycl_materialize_published_mmid_workspaces` reads a backend context (`contexts.back()`) after
  `g_backend_context_by_device_mutex` is released, then its queue and queue lifetime. A context freed on the
  same device at that moment is a use after free, and `back()` is the newest context, not necessarily the
  binding one. Older than Task 7. Fix: copy the queue and the lifetime under the mutex, or pass the binding
  context in.
- The runtime KV transaction runs the plan CAS and its retire under the inventory lock, so contexts it
  displaces still die under L1 (listed in 12.5).
- The rollback in `lifecycle_replace_placement_plan`'s CAS guards a `shared_ptr` assignment that cannot throw,
  and would not restore the displaced context if it ran. Remove it or say so.
- Nothing pins `stable_mmid` in the runtime transaction to the shared same-plan predicate; the host-zone
  contract's check F does not catch an added inline comparison against the reservation; the comment at
  `test-moe-mmid-workspace-plan.cpp:1901` still says "outside the plan lock".

*Found by the Inkling runs:*
- About 36 small host-resident F32 weights (`ne=[1,128,1,1]`, `model=0`) are not preloaded. `binbcast.cpp`'s
  `stage_raw_host_source` asks the cache to stage them, planned mode refuses
  (`planned-mode runtime materialization rejected op=direct_stage_weight`), and the op copies them into a
  STAGING buffer with a synchronous wait, once per op. A placement gap and a host wait per op. Name the
  tensors first.
- With every weight in VRAM on the B70, the load keeps 21.3 to 21.8 GB in the host pinned pool
  (`[HOSTMEM] ... WEIGHT=21.75/24.06`). Find the owner and whether it is the load path's staging copy that
  nobody releases.
- `hold_spills_kv_zone_full=1 hold_spills_kv_zone_full_bytes=1057724.1 KB` in the scratch statistics of the
  B70 run: one hold spilled about 1 GB because the KV zone was full. Find what it was.

*Found by the scheduler print of the Inkling decode graph (B70, `GGML_SCHED_DEBUG=2 -v`, 2026-11-22, Task 8b's
build `8ed0c3204`; evidence `inkling/t8b-ink-b70-diag/graph-40.txt`, not committed). One token's graph has
8076 nodes in 282 splits, 141 of them CPU splits with 205 nodes. Each split boundary is a device-to-host or
host-to-device copy with a wait. These are the first candidates for the profile in Stage 2:*
- **KV of the loop's cache slots is on the CPU.** `inkling2_loop` has 24 physical layers and 48 cache slots
  (`hparams.n_layer_all = n_slot`; layers 6 to 17 run three passes, slots 24 to 47 are passes 1 and 2).
  `cache_k_l0..23` are on SYCL0, `cache_k_l24..47` on CPU, so 24 of 48 `FLASH_ATTN` nodes and 48 `SET_ROWS`
  nodes run on the CPU. Probable cause, read not run: `llama-kv-cache.cpp` asks
  `hooks.kv_layer_on_device(dev, il)` with the slot index, and the plan knows layers by tensor name
  (`blk.0` to `blk.23`). The slot's physical layer is `layer_phys(il)`. Check that the plan's KV room counts
  48 slots before moving them.
- **The experts of `blk.20` to `blk.23` are BF16** (1296 MB and 648 MB per tensor; the 40 NVFP4 tensors are
  `blk.0` to `blk.19`). Their 8 `MUL_MAT_ID` nodes run on the CPU. A missing kernel for a loaded layout: write
  the BF16 `MUL_MAT_ID` kernel, or show the profile says it does not matter.
- **`SCALE` of a view of the fused gate_up output runs on the CPU** in every layer pass (104 nodes, with 8
  `TANH`, 8 `MUL` and 4 `SIGMOID` beside them in the CPU layers): the SiTU activation scales the gate half
  and the up half, each a strided view of the `MUL_MAT_ID` output, and the SYCL `SCALE` does not take that
  view. Two CPU round trips per layer pass between the two `MUL_MAT_ID` calls.
- `GET_ROWS` of the token embedding runs on the CPU against a SYCL0 weight (one node).
- The model has 24 layers and one graph holds 96 `MUL_MAT_ID` nodes, 88 of them NVFP4. Earlier notes in this
  plan that say "20 layers" or "40 calls per token" count the NVFP4 tensors, not the calls.

*Found by Task 8a and 8b:*
- For a direct recipe, `recipe.workspace` (the 32-row chunk plan) is a size nothing allocates: a second figure
  for one thing.
- `choose_moe_batch_executor` refuses every Q1_0/NVFP4 device recipe "until all four B70 oracle cases pass";
  no document lists the four cases. Either state them and close the gate properly, or remove the generic arm
  for these types.
- The batched oneDNN prompt table leaves Q1_0 and NVFP4 out because of that same gate, although converters
  exist. A candidate for prompt speed once the profile says where the time goes.

*Left by Tasks 8b, 8e, 8f and 8h and their reviews (2026-11-22):*
- When the single-chunk arena allocation returns null, nothing logs it and the N-chunk fallback changes the
  plan (a separate KV zone, experts to the host). Log the null return at WARN with the size.
- `[VRAM-ARENA] Rebuilding unused early arena` frees a chunk and allocates one of the same size to change the
  zone sizes. Re-carve the zones in the chunk it holds. Seen failing once on the B50 (Task 8b's block).
- Whole-graph replay (`graph_exec_submit` of a cached command graph) runs under no dispatch scope. Decide
  whether it needs a tracked graph.
- Open the outermost dispatch scope in `graph_compute_unchecked` before L2, so no begin waits under L2 or L3
  (today a bypass path's DEVICE_BUSY drain of another backend runs under L2).
- A data race: another context's DEVICE_BUSY drain (under its own L2) and this backend's entry drain (under no
  lock) both wait on and reset `last_graph_event` and `last_graph_event_deferred_decode`. It needs two contexts
  on one device on two threads. Guard the two fields, or have the foreign drain skip a backend that is inside
  `graph_compute`.
- The opt-in persistent TG path (`GGML_SYCL_PERSISTENT_TG`) dispatches outside any scope, and the tripwire does
  not report an op dispatched outside a scope; it reports only a verb that ends or clears a held graph.
- Neither MMID admission compares `device_slot_bytes`; the authoritative one skips the descriptor and secondary
  byte counts.
- `8f99e8266`'s message overclaims: llama does not synchronize between the splits of one graph, so the entry
  drain is a wait multi-split decodes do reach. `e27c23edc..5df0ba93c` is not bisectable for the abort contract.
- The dev_layer sync in `llama-model.cpp` marks a host-tiered weight layer N as slot N only, not that layer's
  later slots. Check with the scheduler print once Task 8c runs on the B50.
- `g_model_n_layer` is a slot count and sizes the expert reserve; in a multi-device plan it creates phantom
  weight layers 24 to 47 for Inkling.
- One contract should own the inventory struct's tail and size pins (five copies today), and the struct has no
  size field, so a stale `libllama` (192 bytes) with a new `libggml-sycl` (208) is not detected.
- `supports_op`'s `GET_ROWS` arm checks type and layout, not placement (Task 8h's block). `cpu_scale` drops the
  bias and the flat `scale_f32` counts in `int` (Task 8f's block).
- `GGML_SYCL_MOE_MULTI_GPU` reads as ON when unset (`ggml_sycl_moe_multi_gpu_requested`), while `CLAUDE.md`
  says opt-in.
- GPT-OSS 20B on the B50 measures about 553 t/s pp512 in both arms of Task 8b's A/B, against a baseline of
  about 894; tg128 about 35 against 32. Same in the integration build, so not this branch's MoE work. Driver
  26.44, after the upstream sync. Not investigated.

*Decisions that are the user's (asked, not answered):* the eight contracts that are red on `master`; the
interpreter fix for `master`; taking the 6d fix to `master`; pushing `feat/inkling2`; replacing the system
`mkdir`.

*Left by Task 18 (2026-11-24):*
- **The BF16 direct route has the publication window Task 18 closed for NVFP4**: a by-value retain after the
  submit, and a profiler record that can throw between them. A lifetime defect of the same kind; the fix is the
  same retention object.
- The remaining host cost of a resident NVFP4 node is 107 us. Known parts: a snapshot of about 130 handle copies per
  node (a shared immutable lease set per table generation removes it), one unified-cache allocation for the Q8_1
  slice, a wake of the drain worker per publication, and costs outside the route that every `MUL_MAT_ID` node
  pays (two clock reads, census counters, two `strstr` calls on the tensor name ahead of a probe flag, the
  pending-scatter check).
- The route throws under graph recording and turns MoE graphs off for the context. Recording the node needs a
  Q8_1 slice that outlives one node.
- The prompt path is unchanged: every prompt node declines with `reason=prompt`.
- The admitted route resolves src1 and dst without checking that they are on this card, and its adapter's
  refusal line does not name which check failed (a launch past an int reads as `step=adapter`).
- A table upload that keeps failing republishes every expert slice on every node and moves the weight's storage
  generation each time, which also invalidates the other card's table memo. A retry bound is not designed.
- `mmvq_profile_label` looks the device up from the queue on every node with the profiler off. The drain worker's
  own insert into the failed-wait list does not use `retained_vector_make_room`.
- The route's plan memo and its once-per-reason decline bits are written without a lock. Correct while one thread
  computes a context's graphs, which is the only supported use.
- Lead tooling: the profile runner counts the two-card startup warning as a device loss (a false 1 on every
  two-card profile run); the gate runner already excludes it.

*Left by Task 19 (2026-11-24):*
- **The MXFP4 kernels in `mmvq.cpp` still decode with `get_int_from_table_16(..., kvalues_mxfp4)`**, the emulated
  permute Task 19 took out of the NVFP4 functor: the sites near lines 4382, 5570-5644 and 6922, and
  `moe_get_int_from_table_16` in `fused-moe-esimd.hpp` (414, 763). Only the MXFP4 functor in `vecdotq.hpp` uses the
  arithmetic decode. GPT-OSS is MXFP4. Which of these sites a GPT-OSS token or prompt runs is not measured; a
  profile decides whether the same swap pays there.
- The NVFP4 expert kernel costs about 5.4 ms per decoded Inkling token against about 2.8 ms at the card's measured
  bandwidth. Next on it, by the explorer's read: lane-filling geometry (56% and 75% of the lanes work at these
  column counts), then the dot product's `dpct::dp4a` emulation.
- `test-backend-ops -o MUL_MAT` fails one case on both cards before any Task 19 change:
  `MUL_MAT(type_a=f16,type_b=f32,m=16,n=2105344,k=32,...)`. Not diagnosed.
- `test-backend-ops -o MUL_MAT_ID` fails 12 NVFP4 cases on the B70 before and after (`m=512,n=1,k=256`), part of
  the unclean baseline recorded above. Not diagnosed; they are decode shapes.
- The host guard `test-sycl-nvfp4-decode-host` carries `sycl;quant;hostonly`: neither fixed contract sweep selects
  it. It runs by name and in the full sweep.

*Left by Task 20 (2026-11-24):*
- **The oneDNN primitive cache grows by one entry per distinct prompt-ubatch token count and shape.** The batched
  key contains T. A server that sees many prompt lengths keeps one primitive for each, for the life of the process.
  Runtime dimensions (`DNNL_RUNTIME_DIM_VAL`) or a bound on the cache would end it; neither is adopted (ruling R1).
- A `gemm()` throw at a token count nobody tested replaces a run the per-plane loop would have completed. A negative
  memo for a refused primitive, with a fall back to the loop, is owed (ruling R5). No shape was refused up to
  T = 2048 on either card.
- `on_device` in the resolver's last branch is not tied to a device id: on a two-card run it says "on a device",
  not "on this one". The route declines a split node by its own flag, so this is not reachable through the route
  today; it is the resolver's defect.
- A recorded batched F32 node replays through the loop with the build's f16 licence, while an eager one is computed
  in F32. No Inkling prompt graph is recorded today.
- No device test reaches the ready-event path of the route: the device test's operands are complete when the node
  runs. The cover is the source contract and `tests/test-sycl-chain-same-queue-source.py`.
- ~~`scripts/check-sycl-dnnl-decline-consumers.py` is not a usable gate~~ *Corrected 2026-11-26:* it passes on
  `185b44aa8e` (193 mutants killed) and on `eb37e2ffaa` (207); the line was wrong by then. Task 22's follow-up raises
  it to 210.
- The NVFP4 prompt kernel is now the largest part of an Inkling prompt: about 3.2 s of a 6.9 s 691-token prompt.

*Left by Task 22 (2026-11-26):*
- **The oneDNN primitive cache grows by one entry per distinct prompt-ubatch token count for each dense BF16 shape.**
  The route's key contains N, as Task 20's batched key contains T. A server that sees many prompt lengths keeps one
  primitive per (shape, N) for the life of the process. Each new N also pays a host-side JIT creation of the
  primitive for every dense BF16 shape on its first use, and every prompt's last micro-batch (its remainder) is
  usually a new N. The device-time profile (`GGML_SYCL_KERNEL_PROFILE`) does not show that host cost. A
  `DNNL_RUNTIME_DIM_VAL` N would cure both the growth and the per-N creation; a bound on the cache would cure only
  the growth. Neither is adopted.
- `gemm()`'s negative memo for a primitive oneDNN cannot create exists now, opt-in
  (`GGML_SYCL_DNNL_CREATE_FAILURE_DECLINE`). The batched F32 route still throws on a refused creation (Task 20's R5
  item) and could pass it.
- The route's speed was measured on the Inkling shapes only. Qwen3.8's BF16 matrices (M = 1, 4, 48 and 320) take it
  by the same threshold, unmeasured: at a small M the GEMM may not beat the tiled kernel.
- **A recorded prompt graph runs the tiled kernel.** The route declines while a graph records, as the batched F32
  route does. A prompt split with no `MUL_MAT_ID` under the load plan (a dense BF16 model), of at least
  `GGML_SYCL_GRAPH_MIN_NODES` nodes and with no decode graph active, runs directly on the first micro-batch of a node
  count (the warmup pass) and is recorded on the next one of that count; every replay then runs the tiled kernel.
  Whether the route can be recorded (the warmup pass has cached its primitive; its buffer must stay put across
  replays) has not been examined.
  - Affected BF16 weights include gemma4's `per_layer_model_proj` (named with Qwen3.8's in the comment at
    `ggml-sycl.cpp:14203`): a dense model whose prompt splits carry no `MUL_MAT_ID`.
  - Such a prompt mixes arithmetics: the warmup micro-batch of a node count runs the route on bf16-rounded
    activations, and the replays of that count run the tiled kernel in F32. Both are within the R8 bounds (2e-4 and
    1e-4 of sum |w*x| against their references, 4e-3 between them), so the mix is a precision difference between
    micro-batches, not an error.
- **The route's recording predicate is process-wide.** It declines while any thread records
  (`ggml_sycl_graph_recording_active()`), as the batched F32 route does, so a thread that records nothing also
  declines meanwhile. The per-thread question exists: `ggml_sycl_graph_recording_this_thread()` (`common.hpp:583-598`),
  with the queue's own recording state, which the route also reads. Not changed here.
- **The walk's cap is one plan figure wide (`llama.cpp-ppc2`).** The src1 plan is the wider of the f16 and bf16 rows
  (`zone_dense_src1_planned_bytes_per_token`), and no f16-only figure is published. So a RUNTIME zone that cannot hold
  a plan the BF16 row widened refuses an f16 demand it could hold (`test-zone-sizing` Case 53 pins this). Splitting
  the figure needs a new term in the planned-load owner table. The second review found no gate model that reaches
  this.
  - The BF16 mark is per model and ignores placement: a BF16 weight planned on the host, or on the other card of a
    split, still widens the src1 plan where the route does not run it. Also in `llama.cpp-ppc2`.
- **A capped buffer is asked to grow on every prompt graph (`llama.cpp-ppc2`).** The walk does not remember a failed
  grow: each graph tries the wide grow once more (one RUNTIME-zone allocation attempt, counted as a terminal zone plan
  refusal, with a line only under `GGML_SYCL_EXT_ALLOC_TRACE`), and each declined op whose copy exceeds the plan
  counts one under-estimate, which takes the zone-sizing mutex. The WARN is once per device slot. The cure: the
  walk's wide grow is a request whose next path is planned, so it should carry `alloc_constraints::cascade_step`;
  `unified_cache_zone_refusal` then counts its refusal as `zone_cascade_miss`, not a terminal plan refusal. Neither
  the fake zone of Case 53 nor the device test's walk limit exercises the allocator's real failure; the failure path
  was read, not run (`ggml_sycl_runtime_scratch_ensure` returns before it touches the backing).

*Left by the integration with master and the long-prompt arm (2026-11-24):*
- **Mistral 7B refuses any prompt longer than one micro-batch with default flags, on master.** The auto micro-batch
  is 2048 (cached: "ladder exhausted") and the load plan is told 512, so the dense F16 dequant buffers are planned
  at 0 MB for the runtime size and the first graph is refused (`llama.cpp-479i` names the refusal). With `-ub 512`
  the same prompt runs at 2,451 t/s on the B70 and 1,063 on the B50. The auto size and the plan must come from
  one number. Not from this line; master's defect, found by the long arm.
- **GPT-OSS on the B50 at its default context: 119-133 t/s on a 4.7k-token prompt and 21 t/s of decode**, against
  874 and 35.7 from `llama-bench`. Not diagnosed here (the default context is 131072; what the KV room displaced
  was not read). The bench figure overstates real use on that card by 7x.
- Master's `test-backend-ops -o MUL_MAT_ID` fails one Q8_0 case on both cards
  (`type_a=q8_0, n_mats=16, n_used=16, m=32, n=65536, k=256`), on the clean master build as well.
- Master's grown-WEIGHT arm of `test-q1-nvfp4-admitted-device` ("deferred-bind-grown-weight") runs its NVFP4 case
  through this line's resident route, so only its Q1_0 case shows the admitted route on that fixture.
- A cold first run is 20-40% slower on a Mistral long prompt (1519 against 2451 t/s): the first arm of a pair
  must not be read alone.
- `llama-bench`'s random tokens gave Inkling 112 t/s where real text gives 92: the bench stays a regression
  instrument, the long arm is the speed that is reported.

*Left by Task 26a (2026-11-27):*
- **At 128 rows, oneDNN's stored-order NVFP4 form is slower than its transposed form.** On gate_up at M 128 it takes
  19.9-23.1 µs against 19.1-30.5 µs for the transposed form on the B70, and 47.7-69.7 against 51.5-54.0 on the B50.
  The B 128 row is the loss on both cards (23.12 against 19.12, 69.66 against 52.03). At M 32 and M 64 the
  stored-order form is 2.2-4.5x faster. Task 26b uses the stored-order form for every group. Whether a group of 128
  rows or more is common on a real prompt is unmeasured: read it from 26b's executor profile, which shows the group
  sizes. If such groups are common, the fix is a oneDNN issue or a kernel of our own, not a second layout.
- **The NVFP4 experts' WOQ planes are rebuilt for every call.** Task 26b repacks into scratch for each node, as the
  MXFP4 arm does. If the loaded layout were the WOQ layout, no repack would run. But every consumer, the decode
  kernels included, would then have to read that layout (one layout per weight). This is `llama.cpp-v8d8`.
- **MXFP4's opt-in 3-D WOQ arm may be wrong only because of its group dims.**
  - It passes `set_scales(WEIGHTS, 7, {1, group_size, 1}, e8m0)` (`gemm.hpp:1432-1433`). oneDNN's C API says the
    group count "must be 0 or 2", for the last two dims.
  - Task 26a's NVFP4 3-D forms pass `{16, 1}` with mask 7 and compute right on both cards.
  - In the bench the 2-D per-expert loop GPT-OSS runs today is 1.7-3x slower than the 3-D form (`woq-2d-*` against
    `woq-3d-*`).
  - Test MXFP4 3-D with `{32, 1}` groups. If it computes right, GPT-OSS prompt processing gains a batched GEMM. This
    is a GPT-OSS task, not this plan's.

---

## End-to-End Validation (on the user's machine) — MANDATORY

> Run after all task tests pass and before the work is declared done. Owned by the lead. Stage 1 is done when this
> passes once on the Stage 1 tree; it is run again on the final tree after Stage 3.

**Environment:** this host (255 GB RAM), Arc Pro B70 `level_zero:0`, Arc Pro B50 `level_zero:1`, driver read live
(`readlink /usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1`), model `/models/Inkling-2-Mini-UD-Q8_K_XL.gguf`
(22,867,452,896 bytes), the integration worktree's build at the tip of `feat/inkling2`.

**Steps the coding agent runs itself** (each once, under `GPU.lock`, `Shmem < 30 GB` before, sampled 5 s after):

```bash
source /opt/intel/oneapi/setvars.sh --force
grep -E '^GGML_SYCL:' build/CMakeCache.txt                         # GGML_SYCL:BOOL=ON
ldd build/bin/llama-completion | grep -cE 'libggml-sycl|libsycl'   # >= 2
bash scripts/sycl-canonical-gates.sh --gate inkling --selector level_zero:0     # GATE inkling PASS rc=0
bash scripts/sycl-canonical-gates.sh --gate inkling --selector level_zero:1     # GATE inkling PASS rc=0
bash scripts/sycl-canonical-gates.sh --gate inkling --selector level_zero:0,1   # GATE inkling PASS rc=0
bash scripts/sycl-canonical-gates.sh --gate all --selector level_zero:0         # GATE mistral PASS, GATE gptoss PASS
bash scripts/sycl-canonical-gates.sh --gate all --selector level_zero:1         # GATE mistral PASS, GATE gptoss PASS
# the 1M default context is refused by name, not aborted
ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 300 ./build/bin/llama-completion \
  -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -p 'x' -n 1 > /dev/null 2> refuse.err; echo "rc=$?"   # rc != 0, not 134
grep -c 'load refused: the compute buffer measured at n_ctx 1048576' refuse.err                     # 1
grep -cE 'GGML_ABORT|ggml-sycl\.cpp:[0-9]+:' refuse.err                                              # 0
ctest --test-dir build -R '^(test-load-measure-guards|sycl-kv-room-cost|sycl-canonical-gates-script|sycl-inkling-profile-script)$' --output-on-failure
ctest --test-dir build -L source-contract -j 4 --output-on-failure
ONEAPI_DEVICE_SELECTOR=level_zero:0 ctest --test-dir build -R '^sycl-q1-nvfp4-admitted-device$' --output-on-failure
journalctl -k --since "3 hours ago" --no-pager | grep -ciE 'GT reset|guc_id|GPU hang|CAT error'    # 0
```

After Stage 2: `python3 scripts/sycl-sched-census.py docs/backend/data/inkling2/profile-<sha>/b70-census-c8192.err`
prints a decode graph census, and `docs/backend/inkling2-profile.md` has a met / not-met verdict for S1-S6.

After Stage 3: one `llama-bench -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -p 512 -n 128` per setup, compared with the
Task 14 rows by the paired A/Bs each Stage 3 task recorded; `llama-bench` for Mistral and GPT-OSS on both cards shows
no regression against `docs/backend/sycl-perf-baselines.md`.

**Steps requiring the user:** none. (The user reviews the rewritten Stage 3 at Task 17; that is a decision, not a
validation step.)

**Observed success:** three `GATE inkling PASS` lines (B70, B50, both), four unchanged `PASS` lines for Mistral and
GPT-OSS, a named refusal instead of an abort for the default context, a clean kernel log, and a committed profile
document whose every number names its source file.

Automated tests passing is necessary but not sufficient: the gates above run the real model on the real cards. The
lead records each observed line in `docs/backend/data/inkling2/e2e-<sha>.txt` and commits it.

---

## Known limits of this plan (read before approving)

- **Task 8's gap tasks and all of Stage 3 are not written yet.** Both wait on a measurement that cannot exist until
  the model runs. They are owned by Tasks 8 and 17, which write them to the same standard before anyone starts them.
- **Task 2 changes a design the tree pinned on purpose** (the measures at `n_ctx_train`, fkpg (a)). The reason is that
  a 1,048,576-token training context makes the old bound unusable; every place that states the old design is updated
  in that task.
- **Task 7 opens a route an earlier ruling closed.** It does so on the condition that ruling named (B70 validation),
  and only on the passing oracle runs that Task 7a records. Task 1's own run was red.
- **Tasks 7a and 7b change how the whole backend meets an asynchronous error** (2026-11-21). Before them the process
  terminates. After them the context that saw the error is failed for life and the caller gets an error from its next
  decode. One limit is accepted and stated in Task 7a: one token can be sampled from the failed graph. The second,
  a failed bundle quarantined until process exit, was withdrawn on 2026-11-21 when the first GPU run showed it left
  the card owned by the failed context (Task 7a commit 4, Task 7d).
- **`test-backend-ops` aborts on the B50 on this branch and on `master`** (Task 6f, found 2026-11-22): seven ops
  in a per-op census and an eighth case in the full run, all inherited. Tasks 6f-1 to 6f-3 fix the aborts and one
  out-of-bounds device write. Two things stay open after them and are stated, not hidden: a MUL_MAT whose src1 is
  BF16 is declined to the CPU backend (no route reads one; a kernel to write when a model needs it), and Task 6g's
  two failing cases (negative expert ids, a src1 larger than the f16 buffer).
- **The GPT-OSS gate without `-c` faults the B50 on `master`** (Task 6c, found 2026-11-21). It is a regression from
  the upstream sync, hidden there by a `-c 4096` pin: the backend ran graph nodes the graph had not selected.
  Task 6d fixes it on this branch (merged 2026-11-22). `master` keeps the defect until this branch, or that fix
  alone, is taken there: on `master` the command in `CLAUDE.md` still resets the B50's engine each time.
- **Two async-error gaps remain after Task 7c** (both recorded with file:line in the 7a/7b/7c specification, both
  need a tracker task). First, a context reads only its own device's failure slot and the shared one: an error on
  work it submitted to ANOTHER device's execution queue (`GGML_SYCL_MOE_MULTI_GPU`, tensor-parallel, split, the
  secondary prestage) is recorded in that device's slot and this context's graph boundaries never see it. The fix is a
  cursor on each device a context submits to. Second, five queues are destroyed with no drain at all (the
  cross-device control queue, a test `ccs` queue on its early returns, the two split owner queues, the MoE stream
  timing queue): an undelivered error on them is dropped. No wait is added for them, because the fork adds no host
  waits; each needs its work chained to an event that a boundary already waits on.
- **Two facts behind Task 7c are not measured:** whether every caller of the generic helpers passes an execution
  queue, and which lock `throw_asynchronous` takes in the 2026.2 runtime. A third was measured on 2026-11-21 (fact h
  in the specification): `event::wait_and_throw` delivers every pending error of the event's queue, so synchronize's
  deferred-decode branch already delivers and needs no extra call per token.
- **Task 2 moves every `llama-bench` load** (the measure follows the bench's own context). Throughput for every model
  can move; Task 9's A/B is where that is measured. No number taken before Task 2 is comparable to one taken after it
  without that A/B.
- **`-ngl` still exists** in older fork scripts, some upstream documents and the loader. This plan removes it from the
  gate script (Task 6b) and passes it nowhere; the rest belongs to llama.cpp-guwc.
- **The lock every session relies on was not exclusive** (Task 10b). Until that task merges, a lock taken with plain
  `mkdir` can be shared by two takers that arrive together. The lead's own GPU scripts take it with `/usr/bin/gnumkdir`
  from 2026-11-21 on. Other sessions' scripts are not changed by this plan beyond the three tracked ones.
- **`docs/backend/gpt-oss-testing.md` still quotes an old ctest exclusion list**, and the `sycl-canonical-gates`
  ctest label (`gpu;model-loading`) may not be excluded by the documented sweep. Both belong to the test-hygiene epic
  llama.cpp-97yn; neither is touched here.
- **Five source contracts are red on `master` and were red before the upstream sync** (found 2026-11-21 by the
  Task 7a implementer's sweep; confirmed by the lead on `1dcdf49b1` and on `a450d2c81`, the commit before the sync
  merge, with the same messages): `test-sycl-counter-dump-gate` (two H13 claims), `test-sycl-dnnl-decline-consumers`
  (a mutant survives), `sycl-mmq-src1-plan-source` (a mutant does not fire), `sycl-concat-no-host-wait-source` (the
  `ggml_sycl_graph_safe_memcpy` anchor is gone and two mutants do not fire) and
  `test-sycl-moe-cpu-activation-row-source` (exits 1). None is caused by this plan and none is repaired by it. Each
  is either a stale pin or a lost property, and that is not yet known for any of them. Until they are repaired, a
  `-L source-contract` sweep in this plan is read as "these five, and no others, fail". This needs its own tracker
  task.
- **The full build was broken on `master` since the upstream sync** by one test that called a removed function
  (`tests/test-sycl-fattn-masked-nonfinite.cpp`). Fixed on this branch in `16a931347` and on `master` in `313fa14e4`.
  The sync was verified with named-target builds only; whether other targets that were never built since the sync
  compile is known only from Task 7a's `-k 0` build, where this was the single failure.
- **Task 16's rate is a measurement** and appears in the plan as the value of a named file, not as a number.
- **Tracker:** the codescout `task_*` tools were not reachable in the planning session (missing index root). The lead
  files one tracker task per plan task, with `task_dep` edges from the graph above, as the first step of execution.
