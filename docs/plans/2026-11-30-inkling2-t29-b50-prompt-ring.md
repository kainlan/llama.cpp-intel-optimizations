# Inkling 2 Mini Task 29: the B50 prompt ring stages NVFP4 experts — Implementation Plan

> **Execution:** Use `team-driven-development` in Claude Code, `pi-team-driven-development` in pi.dev, or `codex-team-driven-development` in Codex.

**Goal:** On the B50, Inkling 2 Mini's host-tiered NVFP4 layers run their 512-row prompts on the batched oneDNN
executor's WOQ arm, fed by the stream ring, instead of the per-row MMVQ kernel and the CPU host leg.

**Architecture:** The spec is the lead's design,
`/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/lead/designs/t29-b50-prompt-ring.md` (2026-11-30). Its
decisions are not re-opened here. Today the B50 drops the executor ring, holds no window-ring room and leaves the host
experts file-mapped (the design's four-link chain). Each task removes one link:
- the cost model counts the layer's real flops and seeds NVFP4 at the WOQ rate (29a, 29b);
- NVFP4 becomes a staged type (29c, a ruling change);
- the ring stages a fused `GATE_UP` matrix as a fourth role (29d), and sizes NVFP4's window by its WOQ planes (29e);
- the executor claims, receives and runs an Inkling host layer one window at a time on the WOQ arm (29f1, 29f2);
- the planner holds the room, so the host experts stay pinned (29g).

**Tech Stack:** C++17 and SYCL (oneAPI 2025, icpx), oneDNN WOQ GEMM (3.13 or newer), host-only C++ tests, Python
source contracts (pytest and `--self-test` scripts), CMake/ctest, Ninja.

**Test Infrastructure:**
- Host-only C++ tests under `ggml/src/ggml-sycl/tests/` (registered in `ggml/src/ggml-sycl/CMakeLists.txt`) and
  `tests/` (registered in `tests/CMakeLists.txt`).
- Python source contracts under `tests/*.py`, read from the source tree, with no build and no device.
- Two device tests run by the lead only: `sycl-moe-staged-ring-route` (29f2) and `sycl-layout-choice` (29g).

W below is the workspace, `/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/upstream-merge/wt` (branch
`feat/inkling2`, HEAD `db401488b3`). Every `file:line` was read at that HEAD on 2026-11-30. Re-read before you edit:
other merges move lines.

---

## Team Topology

**Recommended implementers:** 4 concurrent (tracks A to D), at most 3 cold builds at once (CLAUDE.md "Hard-Won
Rules"). Execution spawns one ephemeral implementer per task.
**Reviewers:** spec + quality, spawned fresh per review. Every review also checks the memory and placement principles
(`.claude/rules/sycl-backend.md`).

Each task runs in its own worktree on branch `task/inkling2-t29<x>`, branched from `feat/inkling2` once its
dependencies are merged. The lead creates the worktrees. The lead merges each reviewed task into `feat/inkling2`.
Nothing between merges is a GPU gate: CPU gates guard each merge, and 29h accepts the whole.

### Parallel Tracks

| Track | Tasks | Description |
|-------|-------|-------------|
| A | 29a, 29b | Cost model: the real flop count, then the NVFP4 WOQ seed (`moe-exec-cost.hpp`). |
| B | 29c | NVFP4 is a staged type: the table, the ring-drop tests, the ruling text. |
| C | 29d, 29e | Ring geometry: GATE_UP as a ring role, then the WOQ unit for NVFP4's window. Starts after 29a. |
| D | 29f1 | The staged executor can take an Inkling host layer: claim, weight lookup, direct-route step-aside. |
| — | 29f2 | Executor: the windowed WOQ arm, plus the device test (lead GPU step). Joins B, C and D. |
| — | 29g | Planner room test for a fused NVFP4 inventory (lead GPU step). After 29d and 29e. |
| — | 29h | Lead end-to-end validation on the B50. |

### Dependency Graph

```dot
digraph dependencies {
    rankdir=LR;
    a  [label="29a: flop count"];
    b  [label="29b: NVFP4 WOQ seed"];
    c  [label="29c: NVFP4 staged (ruling)"];
    d  [label="29d: GATE_UP ring role"];
    e  [label="29e: WOQ window unit"];
    f1 [label="29f1: claim + lookup + step-aside"];
    f2 [label="29f2: windowed WOQ arm"];
    g  [label="29g: planner room test"];
    h  [label="29h: lead validation"];
    a -> b;
    a -> d;
    d -> e;
    c -> f2; d -> f2; e -> f2; f1 -> f2;
    d -> g; e -> g;
    b -> h; f2 -> h; g -> h;
}
```

Why these edges:
- 29a and 29b share `moe-exec-cost.hpp` and its test.
- 29a, 29d and 29e all edit `moe_stream_layer_info` and the index build (`moe-stream-plan.hpp:144-158`, `:238-342`)
  and `test-moe-stream-plan.cpp`.
- 29f2 needs:
  - the streamable-role predicate (29d);
  - the WOQ window (29e), since its phase cap reads `phase_experts()`;
  - the staged type (29c);
  - the fused weight lookup (29f1).
- 29g's expected ring is the one 29d and 29e define.

### File Ownership Map

`ggml-sycl.cpp` is shared by hunk. Each task owns only the lines listed for it; git merges disjoint hunks.

| File | Owner(s), in merge order |
|------|--------------------------|
| `ggml/src/ggml-sycl/moe-exec-cost.hpp` | 29a (`:37-70`), then 29b (`:148-176`) |
| `ggml/src/ggml-sycl/tests/test-moe-exec-cost.cpp` | 29a, then 29b |
| `docs/backend/sycl-env-vars.md` | 29b (`:427`) |
| `ggml/src/ggml-sycl/moe-mmvq-tables.hpp` | 29c (`:281-293`, `:456-475`) |
| `ggml/src/ggml-sycl/moe-ring-consumer.hpp` | 29c (header comment `:10-51`) |
| `tests/test-sycl-moe-mmvq-tables.cpp`, `tests/test-sycl-moe-ring-consumer.cpp` | 29c |
| `tests/test-sycl-moe-stream-enqueue-source.py` | 29c (`:880-978`) |
| `tests/test-sycl-moe-pp-batched-types-source.py` | 29c (`:92-95`, `:259-261`, `:1923`), then 29f2 (`:301-302`) |
| `docs/backend/sycl-memory-design.md`, `docs/plans/2026-11-21-inkling2-mini-sycl-enable-profile-optimize.md` | 29c |
| `ggml/src/ggml-sycl/moe-stream-plan.hpp` | 29a (`:144-158`, index build), then 29d, then 29e |
| `ggml/src/ggml-sycl/moe-stream-plan.cpp` | 29a (`weigh`, `:458-476`) |
| `ggml/src/ggml-sycl/tests/test-moe-stream-plan.cpp` | 29a, then 29d, then 29e |
| `ggml/src/ggml-sycl/tests/test-moe-stream-phase.cpp` | 29d |
| `ggml/src/ggml-sycl/unified-cache.hpp`, `ggml/src/ggml-sycl/unified-cache.cpp` | 29e |
| `tests/test-sycl-moe-stream-ring-room-source.py`, `tests/test-sycl-auto-ubatch-source.py` | 29e |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | see the hunk table below |
| `tests/test-sycl-moe-gate-up-role-source.py` | 29f1 |
| `tests/test-sycl-moe-exec-window-source.py` | 29f1 (`:94`), then 29f2 |
| `tests/test-sycl-staged-ring-route-source.py` | 29f1 (`:883`), then 29f2 (`:269-276`) |
| `ggml/src/ggml-sycl/tests/test-moe-staged-ring-route.cpp` | 29f2 |
| `tests/test-sycl-layout-choice.cpp` | 29g |

The `ggml-sycl.cpp` hunks:

| Lines at `db401488b3` | Owner |
|-----------------------|-------|
| `:16322-16335` (a forward declaration after the staged-type mask), `:16698-16700` (kv fill) | 29e |
| `:40350-40356` (`ggml_sycl_moe_stream_set_window`), `:91182` (a new helper after the `#endif`) | 29e |
| `:40285-40296` (`ggml_sycl_moe_stream_layer_weight`) | 29f1 |
| `:92442-92452` (staged claim role check) | 29f1 |
| `:94762` (staged-layer claim) | 29f1 |
| `:97739-97745` (direct-route seam) | 29f1 |
| `:101921-101929` (windowed decision and its comment) | 29f2 |
| `:102571-102619` (up-front repack) | 29f2 |
| `:102811-102816` (phase cap) | 29f2 |
| `:103041-103065` (phase repack before `readers_done`) | 29f2 |

---

## Ruling change: NVFP4 is staged for the prompt executor (owner, 2026-11-30)

**The old ruling.** "Lead rulings after the checkpoint (2026-11-24)", Inkling plan
`docs/plans/2026-11-21-inkling2-mini-sycl-enable-profile-optimize.md:6524-6525`:

> NVFP4 is not staged: `moe_pp_batched_takes_staged_type` excludes it through `moe_type_has_immutable_host_recipe`,
> and the B50 host route, the CPU-island refusal and the host recipe pools do not change.

**The new ruling.** As of 2026-11-30 (Task 29), NVFP4 is a staged type for the batched prompt executor.
- `moe_pp_batched_takes_staged_type` no longer asks `moe_type_has_immutable_host_recipe`. It is now an MMVQ-ID kernel
  and an f16 row at AOS.
- The stream ring stages a host NVFP4 expert, fused `gate_up` and `down` alike, into an AOS slot. The WOQ arm repacks
  that slot one window at a time.
- These stay as they are:
  - the CPU decode recipe for NVFP4;
  - the immutable host recipe and its planned workspace pools (`moe_type_has_immutable_host_recipe`, still Q1_0 and
    NVFP4, still asked by the recipe validator and the CPU island);
  - the CPU-island refusal (`ggml_sycl_moe_pp_cpu_island_runs_type`);
  - AoS as the only layout;
  - decode.
- Why it changes: the old ruling predates the WOQ arm (Task 26b), which makes a staged NVFP4 expert cheap on the card.
  It costs the B50 49.4 s of per-row MMVQ on its resident layers (Inkling plan `:8818-8823`), plus the CPU host leg.

**Every place that states the old ruling, and the task that changes it:**

| Place | What it says now | Task |
|-------|------------------|------|
| Inkling plan `:6524-6525` | the ruling | 29c: add the withdrawal note, keep the history |
| Inkling plan `:8749-8750` (Task 26b-4 gotcha) | "NVFP4 is never staged" | 29c: a superseded note |
| `ggml/src/ggml-sycl/moe-mmvq-tables.hpp:281-290` | "the ring does not stage them" | 29c |
| `ggml/src/ggml-sycl/moe-mmvq-tables.hpp:456-475` | the staged comment and the `!immutable` term | 29c |
| `ggml/src/ggml-sycl/moe-ring-consumer.hpp:16-18`, `:46-49` | "today NVFP4 alone" | 29c |
| `docs/backend/sycl-memory-design.md:3914-3918` | "the drop set today is NVFP4 alone" | 29c |
| `tests/test-sycl-moe-mmvq-tables.cpp:1196-1215` (case 18), `:1217-1345` (case 19) | pins NVFP4 never staged, resident-only, drop set | 29c |
| `tests/test-sycl-moe-ring-consumer.cpp:315-466` | Inkling as the drop set | 29c |
| `tests/test-sycl-moe-stream-enqueue-source.py:890`, `:907-908`, `:920`, `:974-975` | the staged body asks the predicate | 29c |
| `tests/test-sycl-moe-pp-batched-types-source.py:92-95` (claim (s)), `:259-261`, `:1923` | `STAGED_TYPE_BODY` with the term | 29c |
| `ggml/src/ggml-sycl/ggml-sycl.cpp:92445-92447` | "the staged claim does not [take gate_up]" | 29f1 (rewrites that code) |
| `ggml/src/ggml-sycl/ggml-sycl.cpp:101921-101926` | "NVFP4, which it never stages" | 29f2 (rewrites that code) |
| `docs/backend/sycl-env-vars.md:427` | NVFP4 seeds the per-row 600 | 29b |
| `docs/backend/data/inkling2/t21-lead-rulings.md:44-46` (R4) | the ruling | 29c: a withdrawal note |

`.claude/rules/` holds no statement of it: grepped on 2026-11-30.

---

### Task 29a: The cost model counts a layer's own matrices, not three of the largest

**Track:** A. **Depends on:** nothing. **Branch:** `task/inkling2-t29a`.

**Why.** `moe_exec_layer_gflop` (`moe-exec-cost.hpp:67-70`) charges `2 * 3 * K * N * k * T`, with K and N the
layer's largest `ne0` and `ne1` (`moe-stream-plan.hpp:270-271`).
- Inkling's fused `gate_up` is 2304 x 2304, and its `down` 1152 x 2304. The largest dimensions are 2304 and 2304, so
  the formula counts 3 x 2304² = 15,925,248 multiply-adds per routed row. The layer really does 2304² + 1152 x 2304 =
  7,962,624.
- At T=512 and k=8 that is 130.46 GFLOP against the real 65.23. The ring's GEMM term is doubled.
- For a gate/up/down model the two forms agree only when `n_embd` equals `n_ff`. K and N are the largest `ne0` and
  `ne1`, and `down` is stored `n_ff x n_embd`, so the old form counts 3 x max² where the layer does 3 x `n_embd` x
  `n_ff`. One whose dimensions differ was overstated by max/min (the Qwen fixture, 2560/640: 4x) and now counts its
  real flops. This shifts the Qwen prompt-path decision; 29h gates it (correction to 57ca514d84's message).

**File scope.**
- Modify `ggml/src/ggml-sycl/moe-exec-cost.hpp`:
  - `:37-47`: add the field;
  - `:66-70`: the gflop formula.
- Modify `ggml/src/ggml-sycl/moe-stream-plan.hpp`:
  - `:144-158`: the field `role_kn`;
  - a free function after the struct, before `:160`;
  - the index build after `:271`.
- Modify `ggml/src/ggml-sycl/moe-stream-plan.cpp:458-468` (`weigh`).
- Modify `ggml/src/ggml-sycl/tests/test-moe-exec-cost.cpp`: a helper after `:74`, and a case in `main` before the
  final print at `:379`.
- Modify `ggml/src/ggml-sycl/tests/test-moe-stream-plan.cpp`: a test function before `}  // namespace` (`:990`), and
  its call in `main` after `test_window_sizing();` (`:1074`).

**RED.** In `test-moe-exec-cost.cpp`, after `gptoss_layer` (`:61-74`):

```cpp
// Inkling 2 Mini, an NVFP4 layer (layers 0-19): per expert a fused gate_up of 2304 x 2304 and a down of 1152 x 2304,
// top-8 of 128. K and N are the layer's largest ne0 and ne1, both 2304; kn_per_expert is the sum of the two matrices'
// products, 2304 x 2304 + 1152 x 2304 = 7,962,624 multiply-adds per routed row (Task 29a).
static moe_exec_layer_inputs inkling_layer(uint32_t T) {
    moe_exec_layer_inputs in;
    in.n_tokens             = T;
    in.n_expert             = 128;
    in.n_expert_used        = 8;
    in.host_expert_bytes    = 128ull * (2985984ull + 1492992ull);  // a whole host layer: 573,308,928 B (547 MiB)
    in.n_host_experts       = 128;
    in.K                    = 2304;
    in.N                    = 2304;
    in.kn_per_expert        = 2304ll * 2304 + 1152ll * 2304;
    in.ring_bytes_free      = 2ull * 64 * 2985984ull;  // the WOQ window of Task 29e: two regions of 64 slots
    in.stage_unit_bytes_max = 2985984;                 // one fused gate_up matrix
    return in;
}
```

In `main`, before `std::printf("test-moe-exec-cost: ...")` (`:379`):

```cpp
    // Task 29a: the flop count is the layer's own matrices. Inkling at T=512 is 2 x 7,962,624 x 8 x 512 = 65.23 GFLOP,
    // where 2 x 3 x K x N x k x T, with K and N its largest dimensions, said 130.46.
    {
        CHECK(near_rel(moe_exec_layer_gflop(inkling_layer(512)), 65.229815808),
              "Inkling at T=512 does 65.23 GFLOP, its fused gate_up and its down");
        moe_exec_layer_inputs unset = inkling_layer(512);
        unset.kn_per_expert         = 0;
        CHECK(near_rel(moe_exec_layer_gflop(unset), 130.459631616),
              "kn_per_expert 0 keeps the 3 x K x N upper bound for a caller that does not set it");
        CHECK(near_rel(moe_exec_layer_gflop(qwen_layer(256)), 2.0 * 3.0 * 2560 * 640 * 10 * 256 / 1e9),
              "a gate/up/down layer that does not set kn_per_expert is unchanged");
    }
```

In `test-moe-stream-plan.cpp`, before `}  // namespace` at `:990`:

```cpp
// Task 29a: the index records each role's matrix product (ne0 x ne1), and moe_stream_layer_kn_per_expert sums them, so
// the cost model counts a layer's own matrices. A gate/up/down layer sums three equal products; a fused gate_up layer
// (Inkling 2 Mini) sums its 2304 x 2304 gate_up and its 1152 x 2304 down, not three of the largest.
void test_kn_per_expert_sums_the_roles() {
    const ggml_sycl::moe_stream_plan_index typed = ggml_sycl::moe_stream_plan_index_build(
        make_typed_plan(), 0, nullptr, nullptr, ggml_sycl::moe_stream_window_hints());
    const auto t0 = typed.layers.find(0);
    CHECK(t0 != typed.layers.end() &&
          ggml_sycl::moe_stream_layer_kn_per_expert(t0->second) == 3 * kTypedCols * kTypedRows);

    placement_plan plan{};
    plan.entries.push_back({ "blk.0.ffn_gate_up_exps.weight", 2985984, 2985984, 0, placement_priority::MOE_UP, 0, 0,
                             expert_tensor_role::GATE_UP, false, -1 });
    plan.entries.push_back({ "blk.0.ffn_down_exps.weight", 1492992, 1492992, 0, placement_priority::MOE_UP, 0, 0,
                             expert_tensor_role::DOWN, false, -1 });
    plan.entries[0].type  = GGML_TYPE_NVFP4;
    plan.entries[0].ne[0] = 2304;
    plan.entries[0].ne[1] = 2304;
    plan.entries[1].type  = GGML_TYPE_NVFP4;
    plan.entries[1].ne[0] = 1152;
    plan.entries[1].ne[1] = 2304;
    plan.build_index();
    const ggml_sycl::moe_stream_plan_index idx =
        ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, nullptr, ggml_sycl::moe_stream_window_hints());
    const auto l0 = idx.layers.find(0);
    CHECK(l0 != idx.layers.end());
    if (l0 != idx.layers.end()) {
        CHECK(l0->second.K == 2304 && l0->second.N == 2304);
        CHECK(ggml_sycl::moe_stream_layer_kn_per_expert(l0->second) == 2304ll * 2304 + 1152ll * 2304);
    }
}
```

and in `main`, after `test_window_sizing();` (`:1074`): `test_kn_per_expert_sums_the_roles();`.

Both files fail to compile: `kn_per_expert` and `moe_stream_layer_kn_per_expert` do not exist yet.

**GREEN.**

`moe-exec-cost.hpp`, in `struct moe_exec_layer_inputs` after `N` (`:45`):

```cpp
    // The sum over the layer's expert roles of one matrix's ne0 x ne1 (moe_stream_layer_kn_per_expert): the
    // multiply-adds one routed row costs across the layer's matrices. 0 = unset, and the count falls back to 3 x K x N.
    int64_t  kn_per_expert        = 0;
```

and `moe_exec_layer_gflop` (`:67-70`):

```cpp
// 2 flops per multiply-add, kn_per_expert multiply-adds per routed row (the layer's own matrices), k rows per token.
// Unset, three matrices of K x N, an upper bound: K and N are the layer's largest ne0 and ne1.
static inline double moe_exec_layer_gflop(const moe_exec_layer_inputs & in) {
    const double kn = in.kn_per_expert > 0 ? static_cast<double>(in.kn_per_expert) :
                                             3.0 * static_cast<double>(in.K) * static_cast<double>(in.N);
    return 2.0 * kn * in.n_expert_used * in.n_tokens / 1e9;
}
```

`moe-stream-plan.hpp`, in `struct moe_stream_layer_info` after `role_items` (`:157`):

```cpp
    // The largest ne0 x ne1 of one host matrix per expert role, indexed by expert_tensor_role (UNKNOWN unused): what
    // moe_stream_layer_kn_per_expert sums for the cost model (Task 29a).
    int64_t role_kn[static_cast<int>(expert_tensor_role::COUNT)] = {};
```

After the struct, before `struct moe_stream_plan_index` (`:160`):

```cpp
// The multiply-adds one routed row costs across the layer's host matrices: the sum of role_kn over the roles. A
// gate/up/down layer gives 3 x n_embd x n_ff; a fused gate_up layer gives (2 x n_ff) x n_embd + n_ff x n_embd, the same
// total, which 3 x K x N over the largest dimensions overstates (Inkling 2 Mini: twice).
static inline int64_t moe_stream_layer_kn_per_expert(const moe_stream_layer_info & li) {
    int64_t kn = 0;
    for (int r = 1; r < static_cast<int>(expert_tensor_role::COUNT); ++r) {
        kn += li.role_kn[r];
    }
    return kn;
}
```

In `moe_stream_plan_index_build`, after `li.N = std::max(li.N, e.ne[1]);` (`:271`):

```cpp
        const int role_index = static_cast<int>(e.expert_role);
        if (role_index > 0 && role_index < static_cast<int>(expert_tensor_role::COUNT)) {
            li.role_kn[role_index] = std::max(li.role_kn[role_index], e.ne[0] * e.ne[1]);
        }
```

`moe-stream-plan.cpp`, in `weigh` after `in.N = li.N;` (`:466`): `in.kn_per_expert = moe_stream_layer_kn_per_expert(li);`.

**Test commands** (in the task worktree):

```bash
./scripts/sycl-build.sh --dev test-moe-exec-cost test-moe-stream-plan
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^sycl-moe-exec-cost$|^sycl-moe-stream-plan$' --output-on-failure
```

Expected:
- `test-moe-exec-cost: N cases, 0 failures`;
- `test-moe-stream-plan: OK`;
- ctest `100% tests passed, 0 tests failed out of 2`.

Both tests are host-only (labels `hostonly`).

**Commit:** `sycl: the MoE cost model counts a layer's own expert matrices, not three of the largest`

```bash
git commit -F <msgfile> -- ggml/src/ggml-sycl/moe-exec-cost.hpp ggml/src/ggml-sycl/moe-stream-plan.hpp \
    ggml/src/ggml-sycl/moe-stream-plan.cpp ggml/src/ggml-sycl/tests/test-moe-exec-cost.cpp \
    ggml/src/ggml-sycl/tests/test-moe-stream-plan.cpp
```

The message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

**Gotchas.**
- `expert_tensor_role` is `UNKNOWN 0, GATE 1, UP 2, DOWN 3, GATE_UP 4, CHUNK_GATE/UP/DOWN 5-7, COUNT 8`
  (`unified-cache.hpp:186-196`). Index `role_kn` by the enum, not by `moe_stream_role_slot`, which aborts on GATE_UP
  until 29d.
- `role_kn` is a max per role, because every expert of a role has one shape. Do not sum over experts.
- `in.K` and `in.N` stay as they are: the WARN lines and the ring-unavailable rule still print them.
- Keep `role_kn` out of `moe_exec_layer_inputs`. The cost header must not learn the plan's role enum.
- `clang-format-19 --dry-run -Werror` on each changed file. Never `-i`.

---

### Task 29b: NVFP4's device rate seeds at the WOQ arm's measured rate, not the per-row 600

**Track:** A. **Depends on:** 29a merged. **Branch:** `task/inkling2-t29b`.

**Why.** `moe_exec_dev_gflops_seed` (`moe-exec-cost.hpp:168-176`) gives every type that is not staged 600 GFLOP/s,
NVFP4 included. Task 26b's B70 long prompt measured the NVFP4 WOQ executor as a whole:
- `nvfp4.pp.repack.nk` 1379.6 ms plus `nvfp4.pp.gemm.execute` 1082.3 ms, so 2.462 s;
- over 4737 tokens x 20 layers x 8 x 2 x 7,962,624 = 12.07 TFLOP;
- so about 4,900 GFLOP/s.

The lead replaces the seed with a B50 figure after 29h (design, task 29b).

**File scope.**
- Modify `ggml/src/ggml-sycl/moe-exec-cost.hpp`:
  - the comment `:148-163`;
  - a constant after `:166`;
  - `moe_exec_dev_gflops_seed` `:168-176`.
- Modify `ggml/src/ggml-sycl/tests/test-moe-exec-cost.cpp`:
  - the type loop `:249-258`;
  - a case after it.
- Modify `docs/backend/sycl-env-vars.md:427`.

**RED.** In `test-moe-exec-cost.cpp`, the loop at `:251-258` skips NVFP4 as it skips MXFP4: both seed at a WOQ-arm
measurement, whatever the staged claim says. Replace

```cpp
            if (t == GGML_TYPE_MXFP4) {
                continue;
            }
```

with

```cpp
            if (t == GGML_TYPE_MXFP4 || t == GGML_TYPE_NVFP4) {
                continue;  // the WOQ arm's types seed at its own measurements (3990, 4900)
            }
```

and update the comment at `:249-250` to name both. Right after the loop's closing brace (`:258`), add:

```cpp
        // Task 29b: NVFP4 seeds at its WOQ arm's whole-executor rate, Task 26b's B70 long prompt (repack.nk 1379.6 ms +
        // gemm.execute 1082.3 ms over 12.07 TFLOP), not the per-row 600; a pure NVFP4 host mix seeds it too.
        CHECK(moe_exec_dev_gflops_seed(GGML_TYPE_NVFP4) == MOE_EXEC_DEV_GFLOPS_NVFP4_WOQ_SEED,
              "NVFP4 seeds the WOQ arm's rate");
        CHECK(MOE_EXEC_DEV_GFLOPS_NVFP4_WOQ_SEED == 4900.0, "the WOQ seed is Task 26b's B70 figure");
        r = moe_exec_rates_seed({
            { GGML_TYPE_NVFP4, 1000 }
        });
        CHECK(r.dev_gflops == 4900.0, "an NVFP4 host layer prices its GEMM at 4900 GFLOP/s");
```

It fails to compile: there is no `MOE_EXEC_DEV_GFLOPS_NVFP4_WOQ_SEED`.

**GREEN.** In `moe-exec-cost.hpp`, after `MOE_EXEC_DEV_GFLOPS_F16_ARM_SEED` (`:166`):

```cpp
static constexpr double MOE_EXEC_DEV_GFLOPS_NVFP4_WOQ_SEED = 4900.0;
```

and in `moe_exec_dev_gflops_seed`, before the `moe_pp_batched_takes_staged_type` test:

```cpp
    if (t == GGML_TYPE_NVFP4) {
        return MOE_EXEC_DEV_GFLOPS_NVFP4_WOQ_SEED;
    }
```

Add to the seed comment, after the MXFP4 entry (`:152-154`):

```cpp
//   NVFP4: Inkling 2 Mini Task 26b-5 (2026-11-27), B70, the 4737-token long prompt with GGML_SYCL_KERNEL_PROFILE=1:
//          the WOQ arm as a whole (nvfp4.pp.repack.nk 1379.6 ms + nvfp4.pp.gemm.execute 1082.3 ms over 12.07 TFLOP,
//          20 layers x 8 x 2 x 7,962,624 per token), about 4,900. A B70 figure: the lead replaces it with the B50's
//          after Task 29h. It holds with GGML_SYCL_MOE_PP_WOQ_NVFP4=0 too, where the f16 arm runs NVFP4 (5000 seed).
```

In `docs/backend/sycl-env-vars.md:427`, change the seed list to name NVFP4's 4900 (Task 26b-5, B70) beside MXFP4's
3990. Also change the sentence that says any type not taken from a staged slot seeds 600, so that it excludes the two
WOQ types.

**Test commands.**

```bash
./scripts/sycl-build.sh --dev test-moe-exec-cost
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^sycl-moe-exec-cost$' --output-on-failure
```

Expected: `test-moe-exec-cost: N cases, 0 failures`, and `100% tests passed`.

**Commit:** `sycl: NVFP4's MoE device rate seeds at its WOQ arm's measured 4900 GFLOP/s`

```bash
git commit -F <msgfile> -- ggml/src/ggml-sycl/moe-exec-cost.hpp ggml/src/ggml-sycl/tests/test-moe-exec-cost.cpp \
    docs/backend/sycl-env-vars.md
```

**Gotchas.**
- The NVFP4 branch goes before `!moe_pp_batched_takes_staged_type(t)`. Until 29c merges, that test answers "not
  staged" for NVFP4, and the type would fall to 600.
- Do not touch the per-row types list `{Q1_0, F16}` elsewhere in the test: Q1_0 still seeds 600.
- `kv-room-cost.hpp` has its own CPU rate table. That is not this seed: leave it alone.

---

### Task 29c: NVFP4 is a staged type for the prompt executor, and the drop set is empty

**Track:** B. **Depends on:** nothing. **Branch:** `task/inkling2-t29c`.

**Why.** This is the ruling change above. `moe_pp_batched_takes_staged_type` (`moe-mmvq-tables.hpp:472-475`) refuses
NVFP4 through `moe_type_has_immutable_host_recipe`. So:
- NVFP4's ring uses are RESIDENT alone (`moe_pp_ring_uses_of_type`, `:515-527`);
- `displaces_experts()` is true on the B50 (`moe-ring-consumer.hpp:84`), so the load drops the ring;
- the staged-type mask has no NVFP4 bit (`ggml-sycl.cpp:16325-16335`), so the planner holds no room.

This task removes the term and updates every place that states the old ruling. The drop mechanism stays as it is,
with an empty set today, and its tests keep exercising it through a synthetic resident-only weight.

**File scope.**
- Modify `ggml/src/ggml-sycl/moe-mmvq-tables.hpp:281-290` (comment), `:456-475` (comment and body).
- Modify `ggml/src/ggml-sycl/moe-ring-consumer.hpp:16-18`, `:46-49` (header comment).
- Modify `tests/test-sycl-moe-mmvq-tables.cpp:1196-1215` (case 18), `:1217-1345` (case 19).
- Modify `tests/test-sycl-moe-ring-consumer.cpp:153-168` (a helper), `:315-470` (cases).
- Modify `tests/test-sycl-moe-stream-enqueue-source.py:880-978`.
- Modify `tests/test-sycl-moe-pp-batched-types-source.py:92-95`, `:259-261`, `:1923`.
- Modify `docs/backend/sycl-memory-design.md:3914-3918`.
- Modify `docs/plans/2026-11-21-inkling2-mini-sycl-enable-profile-optimize.md:6524-6525`, `:8749-8750`.

**RED.**

1. `tests/test-sycl-moe-mmvq-tables.cpp`, case 18 (`:1196-1215`). Replace the whole block:

```cpp
    // 18. Immutability of the host recipe is not staging (ruling 2026-11-30, Task 29c): NVFP4's host experts keep their
    // immutable CPU recipe for decode and the CPU island's refusal, and the ring stages them for the prompt executor
    // all the same, since NVFP4 has an MMVQ-ID kernel and an f16 row at AOS. Q1_0 has no f16 row, so it is still never
    // staged.
    {
        if (!moe_pp_batched_takes_staged_type(GGML_TYPE_NVFP4) ||
            !ggml_sycl::moe_type_has_immutable_host_recipe(GGML_TYPE_NVFP4)) {
            std::printf("FAIL: NVFP4 must be staged (Task 29c) and keep its immutable host recipe\n");
            ++failures;
        }
        if (moe_pp_batched_takes_staged_type(GGML_TYPE_Q1_0) ||
            moe_pp_batched_f16_supports_layout(GGML_TYPE_Q1_0, GGML_LAYOUT_AOS)) {
            std::printf("FAIL: Q1_0 has no f16 row at AOS and is never staged\n");
            ++failures;
        }
    }
```

2. Case 19:
   - `:1234`: `check_uses(GGML_TYPE_NVFP4, MOE_PP_RING_USE_RESIDENT | MOE_PP_RING_USE_STAGED, "Inkling: the WOQ arm, and host experts staged through the ring (Task 29c)");`
   - `:1268-1269`: `const bool want_resident_only = false;` and `const bool want_drop_set = false;`. Keep the
     `in_types` lambda: `want_direct` still uses it.
   - `:1326`: `{ GGML_TYPE_NVFP4,   use_staged   },`.
   - `:1284`: `use_resident` now has no user. Delete that `constexpr` line, or `-Wunused-variable` fires.
   - Rewrite the case comment (`:1217-1224`): "the resident-only set and the drop set are empty since Task 29c; NVFP4
     reaches STAGED like IQ4_NL".

3. `tests/test-sycl-moe-ring-consumer.cpp`. After `ring_weights` (`:156-168`), add the synthetic helper that keeps the
   mechanism tested:

```cpp
// The weights of `weights` as a resident-only ring weight with another device route: the shape the drop rule (a)-(c)
// acts on. No type has it today (Task 29c made NVFP4 staged), so the rule's cases use this helper, and the Inkling cases
// below read each type's own uses through ring_weights.
std::vector<moe_pp_ring_weight> resident_only_weights(const std::vector<weight_spec> & weights, int extra_experts = 0) {
    std::vector<moe_pp_ring_weight> out = ring_weights(weights, extra_experts);
    for (moe_pp_ring_weight & r : out) {
        r.uses                      = MOE_PP_RING_USE_RESIDENT;
        r.other_device_prompt_route = true;
    }
    return out;
}
```

   Then change the cases:
   - The first Inkling block (`:315-358`) becomes the mechanism block. Use `const auto r = resident_only_weights(w);`,
     and `resident_only_weights(w, 1)` at `:342`. Keep every expectation. Rename each label from `"inkling ..."` to
     `"resident-only ..."`, and the comment to "A resident-only weight with another device route (none today) ...".
   - Add an Inkling block right after it, which is the RED:

```cpp
    // Inkling keeps its ring (Task 29c): NVFP4 reaches STAGED use, so its host experts are what the ring serves, on
    // the B50's tiered plan as on a card that holds every expert.
    {
        constexpr int                  k_inkling_layers  = 24;
        constexpr int                  k_resident_layers = 14;
        const std::vector<weight_spec> w                 = inkling_weights(k_inkling_layers);
        const placement_plan           tiered =
            make_plan(w, [&](size_t i, int) { return w[i].layer < k_resident_layers ? on_device(0) : on_host(); });
        expect("inkling 14 layers resident and the rest on the host keeps the ring", tiered, ring_weights(w),
               { w.size(), false, false, 0, false });
        const placement_plan all_host = make_plan(w, [](size_t, int) { return on_host(); });
        expect("inkling all on the host keeps the ring", all_host, ring_weights(w),
               { w.size(), false, false, 0, false });
    }
```

   - The old 14-layer block (`:360-370`) is replaced by the block above. Delete it.
   - The drop-set-by-type loop (`:372-383`) becomes a keep case:
     - the comment: "NVFP4 in the separate gate, up and down shape (Qwen3.6 NVFP4) keeps its ring too";
     - the `one_host` expectation: `{ w.size(), false, false, 0, false }`;
     - the label: "... keeps the ring: its host experts stage".
   - The Q1_0 beside resident NVFP4 case (`:448-453`) expects `{ 2, false, false, 0, false }`.
   - The empty-plan case (`:465-466`) uses `resident_only_weights(w)`. It tests the plan convention, not a type.

4. `tests/test-sycl-moe-stream-enqueue-source.py`:
   - `:890`: `IMMUTABLE_STAGED_USE` stays defined, now as the pattern that must be absent.
   - `:920`: `t.count(IMMUTABLE_CALL) == 1 and t.count(IMMUTABLE_STAGED_USE) == 0`.
   - The docstring at `:907-908`: "only the validator's host check and the prompt CPU island ask it; the ring's
     staged-type question does not (Task 29c)".
   - The mutant at `:974-975` is inverted:

```python
    # The ring's staged-type question asking the predicate again, so an NVFP4 host expert would not be staged.
    assert not c(SYCL, BATCH_HPP, mutate(TABLES_HPP, "inline bool moe_pp_batched_takes_staged_type(enum ggml_type type) { return ",
                                         "inline bool moe_pp_batched_takes_staged_type(enum ggml_type type) { return "
                                         "!ggml_sycl::moe_type_has_immutable_host_recipe(type) && "))
```

   - Keep `first_missing`'s arguments (`:937-938`) in step: drop `IMMUTABLE_STAGED_USE` from them.

5. `tests/test-sycl-moe-pp-batched-types-source.py`:
   - `:259-261` becomes `STAGED_TYPE_BODY = ("{ return moe_mmvq_admission_supports_type(type) && "
     "moe_pp_batched_f16_supports_layout(type, GGML_LAYOUT_AOS); }")`.
   - Claim (s) at `:92-95`: "exactly an MMVQ-ID kernel and an f16 row at AOS. The immutable host recipe (Q1_0, NVFP4)
     is not asked, since 2026-11-30 (Task 29c); Q1_0 has no f16 row".
   - The mutant at `:1923` (its anchor is gone) becomes the inverse:
     `("s", "tables", "{ return moe_mmvq_admission_supports_type(type) && ", "{ return !ggml_sycl::moe_type_has_immutable_host_recipe(type) && moe_mmvq_admission_supports_type(type) && "),`.

With the production header unchanged, items 1, 2, 3 and 4 fail. Item 5's `STAGED_TYPE_BODY` pin fails too.

**GREEN.** `moe-mmvq-tables.hpp:472-475`:

```cpp
inline bool moe_pp_batched_takes_staged_type(enum ggml_type type) {
    return moe_mmvq_admission_supports_type(type) && moe_pp_batched_f16_supports_layout(type, GGML_LAYOUT_AOS);
}
```

The comment at `:456-471`. Replace the sentences from "MXFP4 has no f16 row at AOS" to the end with:

```cpp
// MXFP4 has no f16 row at AOS: the ring stages nothing of it, so its layer stays hybrid. NVFP4 has both and is staged
// (owner ruling 2026-11-30, Inkling plan Task 29, withdrawing the 2026-11-24 "NVFP4 is not staged"): the executor's WOQ
// arm repacks a staged NVFP4 slot per window. Its host experts still run the immutable host recipe for decode and the
// CPU island still refuses them (moe_type_has_immutable_host_recipe, which this helper does not ask). Q1_0 has no f16
// row, so it is never staged.
```

The comment at `:281-290`. Replace "and the ring does not stage them (moe_pp_batched_takes_staged_type)" with "and,
for NVFP4, the ring stages them for the prompt executor all the same (moe_pp_batched_takes_staged_type, Task 29c):
immutability is the host recipe's, not a staging rule".

`moe-ring-consumer.hpp`:
- `:16-18`: "(the types moe_pp_ring_uses_of_type answers with MOE_PP_RING_USE_RESIDENT alone: none today; NVFP4 left
  the set in Task 29c (2026-11-30), and IQ1_S, IQ1_M and IQ4_XS in Track C Task H1)".
- `:46-49`: "Today the resident-only drop set is empty: NVFP4 reaches STAGED use since Task 29c, and IQ1_S, IQ1_M and
  IQ4_XS since Track C H1. The rule stays, for a type that reaches the resident claim alone; ...", then keep the rest of
  the paragraph.

`docs/backend/sycl-memory-design.md:3914-3918`. Replace "so the drop set today is NVFP4 alone" with "so the drop set
was NVFP4 alone until Task 29c (2026-11-30) made NVFP4 a staged type; it is empty today". Keep the measured paragraph
that follows: it is the history of the B50 drop, and it still explains the rule.

Inkling plan:
- After `:6525` ("... do not change."), add: "*Withdrawn for the prompt executor on 2026-11-30 (Task 29,
  `docs/plans/2026-11-30-inkling2-t29-b50-prompt-ring.md`, "Ruling change"): NVFP4 is staged; the CPU decode recipe,
  the host recipe pools, the CPU-island refusal, AoS and decode stay.*"
- After the gotcha at `:8749-8750`, add: "*(Superseded by Task 29: a windowed NVFP4 op runs the WOQ arm.)*"

**Test commands.**

```bash
./scripts/sycl-build.sh --dev test-sycl-moe-mmvq-tables test-sycl-moe-ring-consumer
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^test-sycl-moe-mmvq-tables$|^sycl-moe-ring-consumer$|^test-sycl-moe-stream-enqueue-source$|^test-sycl-moe-pp-batched-types-source$|^sycl-moe-exec-cost$' --output-on-failure
```

Expected: `100% tests passed, 0 tests failed out of 5`.
- `sycl-moe-exec-cost` is in the list on purpose: its loop at `:251-258` must still pass with NVFP4 staged, whether or
  not 29b has merged.
- Without a configured build, the two Python contracts also run as
  `python3 -m pytest tests/test-sycl-moe-stream-enqueue-source.py tests/test-sycl-moe-pp-batched-types-source.py -q`.

**Commit:** `sycl: NVFP4 is a staged type for the prompt executor (ruling 2026-11-30), and the ring drop set is empty`

```bash
git commit -F <msgfile> -- ggml/src/ggml-sycl/moe-mmvq-tables.hpp ggml/src/ggml-sycl/moe-ring-consumer.hpp \
    tests/test-sycl-moe-mmvq-tables.cpp tests/test-sycl-moe-ring-consumer.cpp \
    tests/test-sycl-moe-stream-enqueue-source.py tests/test-sycl-moe-pp-batched-types-source.py \
    docs/backend/sycl-memory-design.md docs/plans/2026-11-21-inkling2-mini-sycl-enable-profile-optimize.md
```

**Gotchas.**
- Do not touch `moe_type_has_immutable_host_recipe` or its three other users:
  - `moe-resolved-batch.hpp:280` (validator);
  - `ggml-sycl.cpp:92579-92583` (CPU island);
  - `unified-cache.cpp:36854` and `:37130` (host recipe pools).
  `test-sycl-moe-bf16-direct-source.py:632` pins it as exactly Q1_0/NVFP4 and must stay green.
- `moe_mmid_direct_route_runs_type` stays Q1_0/NVFP4. With the ring kept, a resident NVFP4 prompt node now steps aside
  for the executor (`moe_mmid_direct_defers_to_executor`, because the slot is now > 0). That is the design's spike S1,
  and the reason this task is a behaviour change on the B50 before 29d to 29f2 land.
- The case-19 enum table must still cover every type: only NVFP4's row changes.
- Mutant anchors in both Python contracts are matched on normalised text. Run each file with `-q` and read every
  `NOT APPLIED`.
- `ggml-sycl.cpp:101921-101926` also states "NVFP4, which it never stages". It moves in 29f2, which rewrites that
  decision. Leave it here, so 29c and 29f2 do not edit the same hunk.

---

### Task 29d: The ring stages a fused GATE_UP matrix as a fourth role

**Track:** C. **Depends on:** 29a merged (same struct and index build). **Branch:** `task/inkling2-t29d`.

**Why.** The index build counts a fused `GATE_UP` host entry as `n_untriplet` and lists no item
(`moe-stream-plan.hpp:276-279`). So:
- `moe_stream_layer_claimed` is false for every Inkling layer (`:406-416`);
- the window's role slot aborts on GATE_UP (`:193-204`);
- the window id assumes 3 roles (`:563-567`).

**File scope.**
- Modify `ggml/src/ggml-sycl/moe-stream-plan.hpp`:
  - `:83-89` (a predicate);
  - `:149`, `:155-157` (fields);
  - `:189-204` (role slot);
  - `:276-279` (the untriplet skip);
  - `:333-338` (the role loop);
  - `:401-404` and `:418-421` (comments);
  - `:561-567` (window id).
- Modify `ggml/src/ggml-sycl/tests/test-moe-stream-plan.cpp`:
  - `:64-74` (comment);
  - `:1047-1071` (production comparison);
  - a new test.
- Modify `ggml/src/ggml-sycl/tests/test-moe-stream-phase.cpp`:
  - `:6-8` (header comment);
  - `:704`, `:711`, `:836`, `:965`;
  - `:1037` (the window-id loop).

Loans and `as_host` stay triplet-only:
- `:258-261`;
- `:1465`, `:1520`, `:1657`, `:1941`;
- `ggml-sycl.cpp:24469`.

**RED.** In `test-moe-stream-plan.cpp`, before `}  // namespace`:

```cpp
// Task 29d: a fused GATE_UP host matrix is a ring role. A claimed NVFP4 entry one AOS slot holds (2304 x 2304, 2,985,984
// bytes) stages AOS_ONLY for the executor, counts under role_items[3], and the layer is claimed once its down is too.
void test_fused_gate_up_is_a_ring_role() {
    placement_plan plan{};
    for (int e = 0; e < 128; ++e) {
        plan.entries.push_back({ "blk.0.ffn_gate_up_exps.weight", 2985984, 2985984, 0, placement_priority::MOE_UP, 0, e,
                                 expert_tensor_role::GATE_UP, false, -1 });
        plan.entries.back().type  = GGML_TYPE_NVFP4;
        plan.entries.back().ne[0] = 2304;
        plan.entries.back().ne[1] = 2304;
        plan.entries.push_back({ "blk.0.ffn_down_exps.weight", 1492992, 1492992, 0, placement_priority::MOE_UP, 0, e,
                                 expert_tensor_role::DOWN, false, -1 });
        plan.entries.back().type  = GGML_TYPE_NVFP4;
        plan.entries.back().ne[0] = 1152;
        plan.entries.back().ne[1] = 2304;
    }
    plan.build_index();
    const ggml_sycl::moe_stream_plan_index idx =
        ggml_sycl::moe_stream_plan_index_build(plan, 0, nullptr, claims_all, ggml_sycl::moe_stream_window_hints());
    const auto it = idx.layers.find(0);
    CHECK(it != idx.layers.end());
    if (it == idx.layers.end()) {
        return;
    }
    const ggml_sycl::moe_stream_layer_info & li = it->second;
    CHECK(li.n_untriplet == 0 && li.items.size() == 256 && li.n_streamable == 256);
    CHECK(li.role_items[0] == 0 && li.role_items[1] == 0 && li.role_items[2] == 128 && li.role_items[3] == 128);
    CHECK(li.items[0].role == expert_tensor_role::GATE_UP &&
          li.items[0].staging == ggml_sycl::moe_stream_staging::AOS_ONLY &&
          li.items[0].consumer == ggml_sycl::moe_stream_consumer::EXECUTOR);
    CHECK(li.matrix_bytes_max == 2985984 && idx.role_items_max == 128);
    CHECK(ggml_sycl::moe_stream_layer_claimed(li));
    // CHUNK_* stays a role the ring cannot stage.
    placement_plan chunk = plan;
    chunk.entries[0].expert_role = expert_tensor_role::CHUNK_GATE;
    chunk.build_index();
    const auto ci = ggml_sycl::moe_stream_plan_index_build(chunk, 0, nullptr, claims_all,
                                                           ggml_sycl::moe_stream_window_hints());
    CHECK(ci.layers.at(0).n_untriplet == 1 && !ggml_sycl::moe_stream_layer_claimed(ci.layers.at(0)));
}
```

Call it from `main` after `test_kn_per_expert_sums_the_roles();`.

In `test-moe-stream-phase.cpp`, extend the window-id loop at `:1037` to
`for (expert_tensor_role r : { g, u, d, expert_tensor_role::GATE_UP }) {`. Today `moe_stream_role_slot` aborts there.
Add after `:1048`:

```cpp
        CHECK(moe_stream_window_id(511, expert_tensor_role::GATE_UP, 4095) != UINT32_MAX);
        CHECK(moe_stream_window_id(2, expert_tensor_role::GATE_UP, 0) != moe_stream_window_id(2, d, 0));
```

The stream-plan test fails: `role_items` has three entries, and `role_items[3]` is out of bounds (a compile warning;
UB at run time), and `n_untriplet == 256`. The stream-phase test aborts.

**GREEN.** `moe-stream-plan.hpp`, after `moe_expert_role_is_triplet` (`:85-87`):

```cpp
// The roles the ring stages for the batched executor: gate, up, down and a fused gate_up (Task 29d), each one plain
// matrix per expert. CHUNK_* is not one. Loans move whole gate/up/down triplets and keep asking the triplet predicate.
static inline bool moe_expert_role_is_streamable(expert_tensor_role r) {
    return moe_expert_role_is_triplet(r) || r == expert_tensor_role::GATE_UP;
}
```

Fields:
- `:149`: `int n_untriplet = 0;  // host expert entries the ring cannot stage (CHUNK_*)`.
- `:155-157`:

```cpp
    // Streamable items per role, GATE, UP, DOWN, GATE_UP (detail::moe_stream_role_slot): one role is what an executor
    // window reads from, so the most items one role has bounds the window.
    int     role_items[4]    = { 0, 0, 0, 0 };
```

`moe_stream_role_slot` (`:192-204`): add `case expert_tensor_role::GATE_UP: return 3;`. The abort message becomes
`"moe_stream_role_slot: role %d is not gate, up, down or gate_up"`. Update its comment: "Only streamable items reach
it".

Index build:
- `:276`: `if (!detail::moe_expert_role_is_streamable(e.expert_role)) {`.
- `:335`: `for (int r = 0; r < 4; ++r) {`.

Window id (`:561-567`):

```cpp
// The id moe_stream_region_reads keys a region's window by: one per (layer, role, phase), never UINT32_MAX. A role has
// fewer than 4096 phases, and MAX_LAYERS layers x 4 roles x 4096 phases fit 32 bits.
static inline uint32_t moe_stream_window_id(int layer, expert_tensor_role role, size_t phase) {
    GGML_ASSERT(layer >= 0 && layer < moe_exec_decision_log::MAX_LAYERS && phase < 4096);
    return static_cast<uint32_t>(layer) * 4u * 4096u +
           static_cast<uint32_t>(detail::moe_stream_role_slot(role)) * 4096u + static_cast<uint32_t>(phase);
}
```

Add `static_assert(moe_exec_decision_log::MAX_LAYERS <= UINT32_MAX / (4u * 4096u), "...")` right before the function.
MAX_LAYERS is 512, so 512 x 4 x 4096 = 8,388,608.

Comments at `:401-404` (`moe_stream_layer_claimed`) and `:418-421` (`mapped_only`): "a host entry the ring cannot stage
(CHUNK_*)" in place of "(fused GATE_UP, CHUNK_*)".

Test updates that follow from the change:
- `test-moe-stream-plan.cpp`, the reference comment at `:64-74`: "Fused GATE_UP host entries are listed by production
  since Task 29d and not by this 7a reference, which stays the bare triplet list".
- The production comparison at `:1047-1071`. Compare the production triplet items against the reference; then layer 1
  has exactly one more item, its fused entry for expert 1, last:

```cpp
        std::vector<moe_stream_item> triplet_items;
        for (const moe_stream_item & item : it->second.items) {
            if (ggml_sycl::detail::moe_expert_role_is_triplet(item.role)) {
                triplet_items.push_back(item);
            }
        }
        CHECK(triplet_items.size() == ref.size());
        for (size_t i = 0; i < ref.size() && i < triplet_items.size(); ++i) {
            CHECK(triplet_items[i].expert_id == ref[i].expert_id);
            CHECK(triplet_items[i].role == ref[i].role);
        }
        // Task 29d: production lists layer 1's fused GATE_UP host entry too, after its triplets (plan.entries order).
        const size_t fused = it->second.items.size() - triplet_items.size();
        CHECK(fused == (l == 1 ? 1u : 0u) && it->second.n_untriplet == 0);
        if (l == 1 && fused == 1) {
            CHECK(it->second.items.back().role == expert_tensor_role::GATE_UP && it->second.items.back().expert_id == 1);
        }
```

  and change the comment's last sentence (`:1053`) to say this.
- `test-moe-stream-phase.cpp`. The fused fixture entries are typed Q4_0 `kCols x kRows` with `src kFused = 8192`, which
  is no whole number of rows, so they list and stage NONE:
  - `:704`: `CHECK(l1->items.size() == 10 && l1->n_untriplet == 0 && l1->n_streamable == 9);`
  - `:711`: `CHECK(l4->items.size() == 1 && l4->items[0].staging == moe_stream_staging::NONE && l4->n_host_experts == 1 && l4->n_untriplet == 0);`
  - `:965`: `CHECK(mf1 != nullptr && mf1->n_mapped_host == 9 && mf1->n_untriplet == 0);`. The rule at `:966` still reads
    "executor does not claim": the fused item is NONE and was never asked for.
  - The comments at `:6`, `:8` and `:836`: "a fused GATE_UP entry whose bytes are no whole number of its rows (the ring
    cannot stage it)" in place of "a shape the ring cannot stage". The claim outcomes at `:830-850` do not change.

**Test commands.**

```bash
./scripts/sycl-build.sh --dev test-moe-stream-plan test-moe-stream-phase
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^sycl-moe-stream-plan$|^sycl-moe-stream-phase$|^test-sycl-moe-stream-enqueue-source$|^test-sycl-moe-exec-window-source$' --output-on-failure
```

Expected:
- `test-moe-stream-plan: OK`;
- `test-moe-stream-phase: OK`;
- `100% tests passed, 0 tests failed out of 4`.

The two contracts pin `li.role_items[detail::moe_stream_role_slot(item.role)] += 1;` and
`li.n_untriplet != 0 || li.items.empty()`. Both texts are unchanged.

**Commit:** `sycl: the prompt ring stages a fused gate_up expert matrix as a fourth window role`

```bash
git commit -F <msgfile> -- ggml/src/ggml-sycl/moe-stream-plan.hpp ggml/src/ggml-sycl/tests/test-moe-stream-plan.cpp \
    ggml/src/ggml-sycl/tests/test-moe-stream-phase.cpp
```

**Gotchas.**
- `as_host` (`:258-261`) and the loan sizers (`:1465`, `:1520`, `:1657`, `:1941`) move gate/up/down triplets: keep
  `moe_expert_role_is_triplet` there. Inkling's experts are never lent.
- `test-moe-stream-plan.cpp:1036`'s `layer_fully_staged` and `plan_build` stay the 7a triplet reference. Do not switch
  them to the streamable predicate, or every count in `main` (`:1001-1035`) shifts.
- `n_untriplet` keeps its name: two contracts pin it (`test-sycl-moe-stream-enqueue-source.py:1212`, `:2007`).
- The executor does not read GATE_UP windows until 29f2. Its decision still asks the triplet predicate
  (`ggml-sycl.cpp:101928`), so no window of this role is requested before then.

---

### Task 29e: NVFP4's window is sized by its WOQ planes, not by f16 bytes

**Track:** C. **Depends on:** 29d merged. **Branch:** `task/inkling2-t29e`.

**Why.** The window holds G = `moe_pp_batched_f16_window_experts(slot, unit, cap)` experts, with
`unit = ncols x nrows x 2`, the f16 arm's dequant (`moe-stream-plan.hpp:329-330`). On Inkling the planned WOQ slot is
128 x 3,317,760 = 424,673,280 B (`src/llama-model.cpp:555-568`), so:

| unit | fit | G | ring = 2 x G x 2,985,984 |
|------|-----|---|---------------------------|
| f16, 10,616,832 | 40 | 20 | 119,439,360 |
| WOQ, 3,317,760 | 128 | 64 | 382,205,952 |

The WOQ arm puts each expert's planes at its own offset in that slot. So the window should be the WOQ count. Its cap
(`moe-stream-ring.cpp:51-53`, `bytes <= resident / 11`) needs about 4.2 GB resident, and the B50's 8.6 GB passes.

**File scope.**
- Modify `ggml/src/ggml-sycl/moe-stream-plan.hpp`:
  - `:206-224` (hints, and a unit helper);
  - `:248-251` and `:328-330` (the index build's unit);
  - `:339`.
- Modify `ggml/src/ggml-sycl/unified-cache.hpp:808-814` (a kv field).
- Modify `ggml/src/ggml-sycl/unified-cache.cpp:39583-39586` (hints fill).
- Modify `ggml/src/ggml-sycl/ggml-sycl.cpp`:
  - after `:16335` (a forward declaration);
  - `:16698-16700` (kv fill);
  - `:40350-40356` (`set_window`);
  - after `:91182` (a new helper).
- Modify `ggml/src/ggml-sycl/tests/test-moe-stream-plan.cpp` (a new test).
- Modify `tests/test-sycl-moe-stream-ring-room-source.py:141-142`, `:244`.
- Modify `tests/test-sycl-auto-ubatch-source.py:3290-3340`.

**RED.** In `test-moe-stream-plan.cpp`, before `}  // namespace`:

```cpp
// Task 29e: the window's per-expert unit is the executor arm's. NVFP4 on the WOQ arm takes align256(n*k/2) +
// align256((k/16)*n*2) bytes of the planned slot (src/llama-model.cpp, the WOQ slot), not n*k*2. Inkling's layer: 128
// host experts of a 2304 x 2304 gate_up and a 1152 x 2304 down, the slot 128 x 3,317,760, and 8.6 GB resident.
void test_nvfp4_window_unit_is_its_woq_planes() {
    placement_plan plan{};
    for (int e = 0; e < 128; ++e) {
        plan.entries.push_back({ "blk.0.ffn_gate_up_exps.weight", 2985984, 2985984, 0, placement_priority::MOE_UP, 0, e,
                                 expert_tensor_role::GATE_UP, false, -1 });
        plan.entries.back().type  = GGML_TYPE_NVFP4;
        plan.entries.back().ne[0] = 2304;
        plan.entries.back().ne[1] = 2304;
        plan.entries.push_back({ "blk.0.ffn_down_exps.weight", 1492992, 1492992, 0, placement_priority::MOE_UP, 0, e,
                                 expert_tensor_role::DOWN, false, -1 });
        plan.entries.back().type  = GGML_TYPE_NVFP4;
        plan.entries.back().ne[0] = 1152;
        plan.entries.back().ne[1] = 2304;
    }
    // The device's resident expert set the ring's cap reads: one entry standing for 8.6 GB.
    plan.entries.push_back({ "blk.1.ffn_down_exps.weight", 8600000000ull, 8600000000ull, 0, placement_priority::MOE_UP,
                             1, 0, expert_tensor_role::DOWN, true, 0 });
    plan.build_index();

    moe_stream_item gate_up{};
    gate_up.type  = GGML_TYPE_NVFP4;
    gate_up.ncols = 2304;
    gate_up.nrows = 2304;
    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = 128ull * 3317760ull;  // 424,673,280
    CHECK(ggml_sycl::moe_stream_expert_unit_bytes(gate_up, hints) == 10616832);  // f16: 2304 x 2304 x 2
    hints.nvfp4_woq = true;
    CHECK(ggml_sycl::moe_stream_expert_unit_bytes(gate_up, hints) == 3317760);  // 2,654,208 + 663,552
    moe_stream_item q4 = gate_up;
    q4.type            = GGML_TYPE_Q4_0;
    CHECK(ggml_sycl::moe_stream_expert_unit_bytes(q4, hints) == 10616832);  // another type keeps the f16 arm's unit

    hints.nvfp4_woq = false;
    const auto f16_geo = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints);
    CHECK(f16_geo.slot_bytes == 2985984 && f16_geo.region_slots == 20 && f16_geo.bytes == 119439360);
    hints.nvfp4_woq = true;
    ggml_sycl::moe_stream_plan_index woq_idx;
    const auto woq_geo = ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, nullptr, claims_all, hints, &woq_idx);
    CHECK(woq_idx.window_experts == 64 && woq_idx.window_slots == 64);
    CHECK(woq_geo.slot_bytes == 2985984 && woq_geo.region_slots == 64 && woq_geo.bytes == 382205952);
}
```

Call it from `main` after `test_fused_gate_up_is_a_ring_role();`. It fails to compile: there is no `nvfp4_woq` and no
`moe_stream_expert_unit_bytes`.

**GREEN.** `moe-stream-plan.hpp`, `struct moe_stream_window_hints` (`:212-218`), after `lent_bytes`:

```cpp
    // NVFP4 experts take the executor's WOQ arm (GGML_SYCL_MOE_PP_WOQ and GGML_SYCL_MOE_PP_WOQ_NVFP4 both on): their
    // unit in the planned slot is the dense WOQ planes, not f16 (moe_stream_expert_unit_bytes, Task 29e).
    bool   nvfp4_woq         = false;
```

Before `moe_stream_window_experts` (`:220`):

```cpp
// One expert's unit in the executor's planned weight slot for `item`'s matrix: the bytes one phase holds per expert.
// The f16 arm dequantizes ncols x nrows halves. NVFP4 on the WOQ arm repacks into a nibble plane and an f16 scale plane,
// each rounded to 256 bytes, as the load plans the slot (src/llama-model.cpp, the WOQ branch) and the executor lays it
// out (moe_pp_woq_nvfp4_dense_planes).
static inline size_t moe_stream_expert_unit_bytes(const moe_stream_item & item, const moe_stream_window_hints & h) {
    const size_t k = static_cast<size_t>(item.ncols);
    const size_t n = static_cast<size_t>(item.nrows);
    if (h.nvfp4_woq && item.type == GGML_TYPE_NVFP4) {
        const size_t nibbles = (n * (k / 2) + 255) / 256 * 256;
        const size_t scales  = ((k / moe_pp_woq_nvfp4_scale_group) * n * 2 + 255) / 256 * 256;
        return nibbles + scales;
    }
    return k * n * 2;
}
```

Rename the parameter of `moe_stream_window_experts` (`:221`) to `expert_unit_bytes`.

Index build:
- `:248-251`: rename `expert_f16_bytes` to `expert_unit_bytes`, and say in the comment that the unit is the arm's
  (`moe_stream_expert_unit_bytes`).
- `:329-330`:

```cpp
        expert_unit_bytes = std::max(expert_unit_bytes, moe_stream_expert_unit_bytes(item, hints));
```

- `:339`: `idx.window_experts = moe_stream_window_experts(hints, expert_unit_bytes);`.

`unified-cache.hpp`, after `moe_stream_group_cap` (`:814`):

```cpp
    // NVFP4's prompt experts take the WOQ arm, so the window ring's per-expert unit is its planes (Task 29e).
    bool                  moe_stream_nvfp4_woq     = false;
```

Extend the field comment at `:808-812`.

`unified-cache.cpp`, after `hints.lent_bytes = 0;` (`:39586`): `hints.nvfp4_woq = kv_info.moe_stream_nvfp4_woq;`.

`ggml-sycl.cpp`:
- After `ggml_sycl_moe_stream_staged_types` (`:16335`):

```cpp
// Whether NVFP4 prompt experts take the batched executor's WOQ arm: the window ring's per-expert unit for them is the
// WOQ planes (moe_stream_expert_unit_bytes). Defined beside the two switches it reads, after their #if.
static bool ggml_sycl_moe_stream_nvfp4_woq();
```

- `:16700`, after `kv.moe_stream_group_cap = ...;`: `kv.moe_stream_nvfp4_woq = ggml_sycl_moe_stream_nvfp4_woq();`.
- `ggml_sycl_moe_stream_set_window` (`:40350-40356`), as its last statement:
  `op.window.nvfp4_woq = ggml_sycl_moe_stream_nvfp4_woq();`. Add to its comment "and whether NVFP4 sizes its window by
  its WOQ planes".
- After the `#endif` at `:91182`, before the `ggml_sycl_moe_pp_batched_takes_layout` comment:

```cpp
// Whether the batched executor runs NVFP4 prompt experts on the WOQ arm (moe_pp_batched_woq_arm_runs: GGML_SYCL_MOE_PP_WOQ
// and GGML_SYCL_MOE_PP_WOQ_NVFP4, the oneDNN version included). The window ring's sizing asks it (Task 29e): the stream
// phase and the auto-ubatch fit through ggml_sycl_moe_stream_set_window, the planner through its kv intake. A build
// without oneDNN runs neither arm.
static bool ggml_sycl_moe_stream_nvfp4_woq() {
#if GGML_SYCL_DNNL
    return ggml_sycl_moe_pp_woq_enabled() && ggml_sycl_moe_pp_woq_nvfp4_enabled();
#else
    return false;
#endif
}
```

Contracts that move on purpose:
- `test-sycl-moe-stream-ring-room-source.py`:
  - `:141-142`: add `"hints.nvfp4_woq = kv_info.moe_stream_nvfp4_woq;"` to `HINTS`;
  - add the mutant `test_mutant_room_ignores_the_woq_unit_fails`, which replaces that line with
    `hints.nvfp4_woq = false;`;
  - `:244`: add `FILL_WOQ = "kv.moe_stream_nvfp4_woq = ggml_sycl_moe_stream_nvfp4_woq();"` and check it once in the
    intake body beside `FILL_CAP`.
- `test-sycl-auto-ubatch-source.py:3290-3340`:
  - add `_WINDOW_WOQ_FILL = "op.window.nvfp4_woq = ggml_sycl_moe_stream_nvfp4_woq();"`, counted once in the helper;
  - add a parametrized mutant `(_WINDOW_WOQ_FILL, "op.window.nvfp4_woq = false;")` with the id `no-woq-unit`;
  - the comment at `:3290-3292` ("and nothing else") names the third fill.

**Test commands.**

```bash
./scripts/sycl-build.sh --dev test-moe-stream-plan test-moe-stream-phase
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^sycl-moe-stream-plan$|^sycl-moe-stream-phase$|^test-sycl-moe-stream-ring-room-source$|^test-sycl-auto-ubatch-source$|^test-sycl-moe-pp-batched-types-source$' --output-on-failure
```

Expected: `100% tests passed, 0 tests failed out of 5`. `test-sycl-moe-pp-batched-types-source` is in the list
because it pins `ggml_sycl_moe_pp_woq_nvfp4_enabled` as defined once under `#if GGML_SYCL_DNNL`. The new helper is
another name, so the pin must stay green.

**Commit:** `sycl: NVFP4's prompt window is sized by its WOQ planes, three times the f16 count`

```bash
git commit -F <msgfile> -- ggml/src/ggml-sycl/moe-stream-plan.hpp ggml/src/ggml-sycl/unified-cache.hpp \
    ggml/src/ggml-sycl/unified-cache.cpp ggml/src/ggml-sycl/ggml-sycl.cpp \
    ggml/src/ggml-sycl/tests/test-moe-stream-plan.cpp tests/test-sycl-moe-stream-ring-room-source.py \
    tests/test-sycl-auto-ubatch-source.py
```

**Gotchas.**
- Do not forward-declare `ggml_sycl_moe_pp_woq_nvfp4_enabled` itself. The batched-types contract's `one_definition`
  reads it by name. Declare and call the new helper instead.
- `ggml_sycl_moe_pp_woq_nvfp4_enabled` WARNs once when oneDNN is older than 3.13. Through `set_window` it is now asked
  on any MoE model's first prompt, not only an NVFP4 one.
  - Update its comment (`:90014-90018`): "asked for an NVFP4 op and by the window sizing".
  - Update the executor comment at `:101912-101913`, which says the WARN "never prints for another type's model". The
    WARN still prints at most once.
- A windowed WOQ phase is not split into f16 groups. G is the window; the slot holds every active expert. 29f2 caps the
  phase there.
- `moe_pp_woq_nvfp4_scale_group` is declared in `moe-mmvq-tables.hpp:406`, which `moe-stream-plan.hpp` already includes
  for `moe_pp_batched_f16_window_experts`. Name the constant, not `16`.
- The planner's room (`unified-cache.cpp:39566-39662`) and the phase must see the same unit. That is why both fills
  read one helper.

---

### Task 29f1: The staged executor claims an Inkling host layer, finds its fused weight, and the direct route steps aside for it

**Track:** D. **Depends on:** nothing (disjoint hunks of `ggml-sycl.cpp`). **Branch:** `task/inkling2-t29f1`.

**Why.** Three things stand between a claimed Inkling host layer and the executor.

1. **The staged claim refuses GATE_UP.** `ggml-sycl.cpp:92445-92452` reads
   `if (!triplet_role && !(role == MOE_TENSOR_GATE_UP && !host_staged)) return false;`.

2. **The lookup has no GATE_UP.** `ggml_sycl_moe_stream_layer_weight` (`:40285-40296`) maps GATE, UP and DOWN through
   `g_moe_gate_up_pairs` and returns null for GATE_UP. So the library claim (`:43234-43239`) and the host lease
   (`:40299-40330`) both fail for the fused weight.
   - The pair scans file `ffn_gate_up_exps` under `gate_weight`: `strstr(name, "ffn_gate")` matches it
     (`:116728`, `:120128`).
   - So today a GATE question returns the fused tensor, and a GATE_UP question returns nothing.
   - This gap is not in the design.

3. **The direct MMID route keeps a mixed node.** It steps aside only when the resident claim holds
   (`pp_onednn_batched_route`, `:95234`, `:97741-97745`). A host-tiered NVFP4 layer fails the resident claim, so the
   route runs it on the card plus the CPU host leg, before the executor's staged claim is reached (`:101927`). This gap
   is not in the design either.

**File scope.**
- Modify `ggml/src/ggml-sycl/ggml-sycl.cpp`:
  - `:40285-40296` (lookup);
  - `:92442-92452` (claim);
  - `:94762` (staged-layer claim);
  - `:97736-97745` (seam).
- Modify `tests/test-sycl-moe-gate-up-role-source.py`:
  - G4: `:21-22`, `:92-96`, `:314-319`, `:530-533`;
  - S2: `:24-27`, `:117-120`, `:352-358`, `:562-565`;
  - a new pin L1 for the lookup.
- Modify `tests/test-sycl-moe-exec-window-source.py:94` (`CLAIM`).
- Modify `tests/test-sycl-staged-ring-route-source.py:883` (`STAGED_LAYER_SET`).

**RED** (contracts first; the production source is unchanged when you run them).

`tests/test-sycl-moe-gate-up-role-source.py`:

```python
CLAIM_GATE = "if (role == MOE_TENSOR_UNKNOWN) { return false; }"
# (CLAIM_TRIPLET is deleted; G4 checks CLAIM_ROLE, CLAIM_GATE, CLAIM_PLANNED in order.)
DEFERRED_DEF = ("const bool pp_direct_deferred = moe_mmid_direct_route_runs_type(src0->type) && "
                "moe_mmid_direct_defers_to_executor(ne12 != 1, "
                "pp_onednn_batched_route || pp_onednn_batched_claims_staged_layer, "
                "ggml_sycl::unified_cache_get_planned_pp_moe_onednn_weight_slot_bytes(ctx.device));")
STAGED_LAYER_SET = ("pp_onednn_batched_claims_staged_layer = src0 != g_mmid_direct_reentry.suppressed_weight && "
                    "ctx.moe_stream->executor_claims(stream_call.layer);")
LAYER_WEIGHT_FN = ("static const ggml_tensor * ggml_sycl_moe_stream_layer_weight(int layer, "
                   "ggml_sycl::expert_tensor_role role) {")
LAYER_WEIGHT_PICK = ("for (const ggml_tensor * w : { it->second.gate_weight, it->second.up_weight, "
                     "it->second.down_weight }) { if (w != nullptr && "
                     "ggml_sycl::expert_tensor_role_from_tensor_name(w->name) == role) { return w; } }")
```

- G4's check (`:315-319`) reads the three in order. Its message becomes "the claim does not admit every classified
  role, GATE_UP staged or not, before it reads the plan".
- S2's check gains `need_once(be, STAGED_LAYER_SET, "S2", "the staged layer's claim")`, ordered before `DEFERRED_DEF`.
- A new pin L1 in `check_seam` requires `LAYER_WEIGHT_PICK` once in the body of `LAYER_WEIGHT_FN`, and no
  `role == ggml_sycl::expert_tensor_role::GATE ? it->second.gate_weight` there.
- Mutants, replacing the two G4 mutants at `:530-533` and adding to S2 and L1. The edits are raw-text anchors, so copy
  them from the formatted source:
  - `staged-claim-refuses-fused` (G4): `CLAIM_GATE`'s line becomes the old
    `if (!triplet_role && !(role == MOE_TENSOR_GATE_UP && !host_staged)) {`, with `triplet_role` restored.
  - `claim-admits-unknown` (G4): the `if (role == MOE_TENSOR_UNKNOWN) {` block deleted.
  - `seam-ignores-staged-layer` (S2): `pp_onednn_batched_route || pp_onednn_batched_claims_staged_layer` becomes
    `pp_onednn_batched_route`.
  - `second-pass-defers-again` (S2): `src0 != g_mmid_direct_reentry.suppressed_weight &&` deleted.
  - `lookup-by-slot` (L1): the loop becomes the old ternary.
- Update the docstring: G4 "the resident and the staged claims both admit GATE_UP (Task 29f1)"; S2 "... and a staged
  layer's claim, suppressed on the second pass"; L1 "the ring's weight lookup answers the registered tensor whose name
  classifies as the role".

In `tests/test-sycl-moe-exec-window-source.py:94` (`CLAIM`) and `tests/test-sycl-staged-ring-route-source.py:883`
(`STAGED_LAYER_SET`), the pinned line becomes the new `STAGED_LAYER_SET` text above. Their mutants anchor on the
substring `ctx.moe_stream->executor_claims(stream_call.layer)` and still apply.

Run: `python3 tests/test-sycl-moe-gate-up-role-source.py --self-test` prints `FAIL [pin G4]` (and S2, L1). The two
pytest contracts fail on `CLAIM` and `STAGED_LAYER_SET`.

**GREEN.** `ggml-sycl.cpp:40285-40296`:

```cpp
// `layer`'s `role` weight tensor in the graph being computed, or null. The pair registry files a weight by a name
// prefix, and "ffn_gate" matches a fused "ffn_gate_up_exps" too, so the weight is the registered one whose name
// classifies as `role` (expert_tensor_role_from_tensor_name): a fused gate_up weight answers GATE_UP, never GATE
// (Task 29f1). The ring's library claim and its host lease both ask here.
static const ggml_tensor * ggml_sycl_moe_stream_layer_weight(int layer, ggml_sycl::expert_tensor_role role) {
    const auto it = g_moe_gate_up_pairs.find(layer);
    if (it == g_moe_gate_up_pairs.end()) {
        return nullptr;
    }
    for (const ggml_tensor * w : { it->second.gate_weight, it->second.up_weight, it->second.down_weight }) {
        if (w != nullptr && ggml_sycl::expert_tensor_role_from_tensor_name(w->name) == role) {
            return w;
        }
    }
    return nullptr;
}
```

`:92442-92452`:

```cpp
    // A fused gate_up weight (MOE_TENSOR_GATE_UP) is one plain matrix per expert to this executor, resident or staged:
    // the ring's windows stage its host matrices as a fourth role (moe_expert_role_is_streamable, Task 29d), and the
    // WOQ arm repacks them per window (Task 29f2). A weight the classifier does not name is claimed by neither.
    const moe_tensor_type role = moe_classify_tensor(weight->name ? weight->name : "");
    if (role == MOE_TENSOR_UNKNOWN) {
        return false;
    }
```

`role == MOE_TENSOR_DOWN` is still read at `:92487`. `moe_tensor_type` is `GATE 0, UP 1, DOWN 2, GATE_UP 3,
UNKNOWN 4` (contract G1).

`:94762`:

```cpp
            // The index and the decision are the ones begin_layer just built, for the layer begin_layer was given. A node
            // on its second pass on the direct MMID route (ggml_sycl_mul_mat_id_with_direct_reentry) runs where it ran
            // before the executor claimed it: the suppression reaches the staged claim as it reaches the resident one.
            pp_onednn_batched_claims_staged_layer =
                src0 != g_mmid_direct_reentry.suppressed_weight && ctx.moe_stream->executor_claims(stream_call.layer);
```

`:97736-97745`:

```cpp
    // The route steps aside for a prompt the batched executor claims on this device while the ring the executor runs in
    // is planned there (moe_mmid_direct_defers_to_executor): every expert of the weight resident in a layout the
    // executor takes (pp_onednn_batched_route), or a layer it takes with its host experts read from the stream ring
    // (pp_onednn_batched_claims_staged_layer, Task 29f1). If the executor then declines before its first submission,
    // the node comes back here on a second pass with both claims suppressed (ggml_sycl_mul_mat_id_with_direct_reentry).
    const bool        pp_direct_deferred =
        moe_mmid_direct_route_runs_type(src0->type) &&
        moe_mmid_direct_defers_to_executor(
            ne12 != 1, pp_onednn_batched_route || pp_onednn_batched_claims_staged_layer,
            ggml_sycl::unified_cache_get_planned_pp_moe_onednn_weight_slot_bytes(ctx.device));
```

**Test commands.**

```bash
./scripts/sycl-build.sh --dev test-moe-stream-plan   # configures build/ and checks ggml-sycl.cpp compiles
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^test-sycl-moe-gate-up-role-source$|^test-sycl-moe-exec-window-source$|^test-sycl-staged-ring-route-source$|^test-sycl-moe-stream-enqueue-source$|^test-sycl-moe-pp-batched-types-source$' --output-on-failure
```

Expected: `100% tests passed, 0 tests failed out of 5`.
- `--self-test` prints every mutant caught by its own pin, and no `NOT APPLIED`.
- `test-sycl-moe-stream-enqueue-source` is in the list because it pins `g_moe_gate_up_pairs.find(layer)` in the
  lookup's body (`:1046`), which stays.
- Building `test-moe-stream-plan` does not compile `ggml-sycl.cpp`. The compile check of this task's code is the
  `--dev` part (llama-bench links the backend).

**Commit:** `sycl: the staged prompt executor claims a fused gate_up layer, finds its weight, and the direct route steps aside for it`

```bash
git commit -F <msgfile> -- ggml/src/ggml-sycl/ggml-sycl.cpp tests/test-sycl-moe-gate-up-role-source.py \
    tests/test-sycl-moe-exec-window-source.py tests/test-sycl-staged-ring-route-source.py
```

**Gotchas.**
- Do not add a `gate_up_weight` field to `moe_gate_up_pair` (`moe-layer-plan.hpp:254-283`), and do not change the
  pair scans. The fused tensor in `gate_weight` is what G5's "no paired path takes GATE_UP" relies on, and the decode
  paths read that registry. The lookup classifies by name instead.
- `g_mmid_direct_reentry` is declared at `:92482`, before `:94762`: no forward declaration is needed. `src0` is the
  op's weight there.
- The seam must keep `pp_onednn_batched_route` as the resident term: the S3 suppression of the resident claim is
  unchanged.
- A staged-layer prompt the executor declines after its first submission throws, as a resident one does (S6). The
  windowless HOST route declines EXPERT_NOT_LOCAL before submission (`:101932-101936`) and re-enters. A
  window-not-staged decline (`resolve_deferred_expert`, `:102961-102965`) does NOT: it runs inside the phase loop,
  after `pp_batched_submitted = true` (`:102415`), so `decline_batched` throws (`:101819-101826`) before the re-entry
  request. This was corrected 2026-11-30 after the 29f1 spec review, which found that this gotcha had it backwards. It
  is unreachable with 29f1 alone (NVFP4 is never windowed: `!pp_woq_arm`). 29f2 owns it (see its gotcha).
- Behaviour before 29f2: the executor still refuses NVFP4 windows (`!pp_woq_arm`), so `executor_claims` (from the
  index's claim) can be true while the op runs windowless. The node then declines EXPERT_NOT_LOCAL at its first host
  expert and re-enters the direct route. That is correct, but it costs a decline per op. The lead merges 29f1 and 29f2
  back to back.

---

### Task 29f2: A windowed NVFP4 op repacks each phase's experts from its ring window on the WOQ arm

**Track:** joins B, C and D. **Depends on:** 29c, 29d, 29e and 29f1 merged. **Branch:** `task/inkling2-t29f2`.

**Why.** The executor's window decision (`ggml-sycl.cpp:101927-101929`) is `claims && triplet(role) && !pp_woq_arm`.
The NVFP4 WOQ arm repacks every active expert once, up front, from `expert.ptr` (`:102571-102594`). A deferred host
expert has no pointer until its window is staged (`resolve_deferred_expert`, `:102955-102984`). So a windowed WOQ op
must:
- skip the up-front repack;
- cap its phase at the window, not at the f16 group;
- repack each phase's experts after the window and before `readers_done`, which is the window's read gate.

The planes stay dense and in place: each expert at `batched_weight_bytes + i * nibble_bytes`, as the GEMM at
`:103094-103102` reads them.

**File scope.**
- Modify `ggml/src/ggml-sycl/ggml-sycl.cpp`:
  - `:101921-101929`;
  - `:102571-102619` (the up-front repack becomes a range lambda);
  - `:102811-102816`;
  - after `:103058` (the phase repack);
  - the `readers_done` comment at `:103059-103061`;
  - the `next_role` comment at `:102995-103004`.
- Modify `tests/test-sycl-moe-exec-window-source.py`:
  - `:136-138`, `:153-189` (WINDOWED);
  - the mutant comment at `:178-179`, false since Task 29d: "a claimed layer's CHUNK_* op would ask window_begin,
    whose window id aborts on CHUNK_*; a fused GATE_UP op would ask for a window no claim staged";
  - `:242-247` (PHASE_CAP);
  - a new claim for the phase repack;
  - the docstring `:12-20`.
- Modify `tests/test-sycl-staged-ring-route-source.py:269-276` (`EXEC_SRCS_USES`).
- Modify `tests/test-sycl-moe-pp-batched-types-source.py:301-302` (`NVFP4_REPACK_CALL`).
- Modify `ggml/src/ggml-sycl/tests/test-moe-staged-ring-route.cpp` (device case; lead GPU step).

**RED** (contracts). In `tests/test-sycl-moe-exec-window-source.py`:

```python
WINDOWED = ("const bool pp_stream_windowed = pp_onednn_batched_claims_staged_layer && "
            "ggml_sycl::detail::moe_expert_role_is_streamable(pp_stream_role) && (!pp_woq_arm || pp_woq_nvfp4);")
PHASE_CAP = ("size_t phase_experts = pp_woq_arm ? active_count : f16_groups.experts_per_group; "
             "if (pp_stream_windowed) { "
             "phase_experts = moe_pp_batched_phase_experts(pp_woq_arm ? active_count : f16_groups.experts_per_group, "
             "ctx.moe_stream->phase_experts()); "
             "GGML_ASSERT(phase_experts > 0); }")
PHASE_CAP_CALL = ("moe_pp_batched_phase_experts(pp_woq_arm ? active_count : f16_groups.experts_per_group, "
                  "ctx.moe_stream->phase_experts())")
UPFRONT_REPACK = "if (!pp_stream_windowed && (pp_woq_nvfp4 || mxfp4_repack_batched)) { repack_woq_experts(0, active_experts.size()); }"
PHASE_REPACK = "if (pp_stream_windowed && pp_woq_nvfp4) { repack_woq_experts(phase.begin, phase.end); ++phase_launches; }"


def claim_windowed_woq_repacks_per_phase(sycl: str) -> bool:
    """A windowed NVFP4 op (Task 29f2) repacks no expert up front, since its host experts have no pointer until their
    window is staged; each phase repacks its own experts into their dense planes after the window's deferred experts
    are resolved and their ready barrier submitted, and before readers_done, since the repack reads the ring's slots.
    A windowless op repacks every active expert up front, as before."""
    lam = body(norm(sycl), EXEC_SIG)
    loop = body(lam, PHASE_LOOP)
    return (lam.count(UPFRONT_REPACK) == 1 and loop.count(PHASE_REPACK) == 1
            and lam.count("repack_woq_experts(") == 3  # the lambda's definition and its two calls
            and ordered(loop, WINDOW_BARRIER, PHASE_REPACK, READERS_DONE))
```

- Add `test_windowed_woq_repacks_per_phase`, plus mutants that must turn it red:
  - `!pp_stream_windowed && ` dropped from `UPFRONT_REPACK`;
  - `PHASE_REPACK` moved after `READERS_DONE`;
  - `PHASE_REPACK` deleted.
- In `test_window_path_is_per_op_mutants`, the role mutant now replaces
  `ggml_sycl::detail::moe_expert_role_is_streamable(pp_stream_role) && `.
- The WOQ mutant becomes:
  - `(!pp_woq_arm || pp_woq_nvfp4)` to `!pp_woq_arm`, which must be red: NVFP4 host layers would decline;
  - `(!pp_woq_arm || pp_woq_nvfp4)` to `true`, which must be red: MXFP4 would stage windows its arm never reads.
- `claim_window_path_is_per_op`'s docstring: "its role is one a window holds (GATE, UP, DOWN or GATE_UP, by the
  index's own predicate) and it runs the f16 arm or NVFP4's WOQ arm".
- `PHASE_CAP`'s mutant `"ctx.moe_stream->phase_experts()"` stays. A new mutant replaces `pp_woq_arm ? active_count : `
  inside `PHASE_CAP_CALL` with the empty string: a windowed WOQ phase would be cut to the f16 group for no reason.

In `tests/test-sycl-staged-ring-route-source.py:269-276`:

```python
EXEC_SRCS_USES = (
    "std::vector<const void *> repack_srcs;",
    "repack_srcs.reserve(end - begin);",
    "repack_srcs.push_back(active_experts[i].ptr);",
    "repack_mxfp4_xmx_tiled_to_woq_coalesced_batched(repack_srcs.data(),",
    "repack_mxfp4_soa_to_woq_coalesced_batched(repack_srcs.data(),",
    "repack_nvfp4_to_woq_nk_batched(repack_srcs.data(),",
)
```

In `tests/test-sycl-moe-pp-batched-types-source.py:301-302`:

```python
NVFP4_REPACK_CALL = ("repack_nvfp4_to_woq_nk_batched(repack_srcs.data(), n_slots, "
                     "batched_weight_bytes + begin * nvfp4_planes.nibble_bytes, "
                     "woq_nvfp4_scales + begin * nvfp4_planes.scale_halves, static_cast<int>(ne00), "
                     "static_cast<int>(ne01), ctx.stream(), ctx.device);")
```

All three contracts are red against the current source.

**GREEN.** `ggml-sycl.cpp:101921-101929`:

```cpp
            // llama.cpp-8epx, Task 29f2: whether this op reads ring windows, decided once for the op. Windows hold a
            // claimed layer's GATE, UP, DOWN and fused GATE_UP host matrices (moe_expert_role_is_streamable), which the
            // f16 arm dequantizes and NVFP4's WOQ arm repacks, a phase at a time. MXFP4's WOQ arm reads no window (the
            // ring stages nothing of MXFP4), and a CHUNK_* weight is never claimed. Any other op runs uncapped and
            // windowless, and a HOST route there (the cache can evict a planned-device expert at runtime) declines
            // EXPERT_NOT_LOCAL in the expert loop, as on a layer the executor does not claim.
            const bool pp_stream_windowed = pp_onednn_batched_claims_staged_layer &&
                                            ggml_sycl::detail::moe_expert_role_is_streamable(pp_stream_role) &&
                                            (!pp_woq_arm || pp_woq_nvfp4);
```

`:102571-102619`. Turn the batched block into a range lambda, so that there is one repack call site. Keep the
comments above it (`:102540-102570`):

```cpp
            const bool mxfp4_repack_batched =
                pp_woq_arm && !pp_woq_nvfp4 &&
                active_experts.size() <= static_cast<size_t>(GGML_SYCL_MXFP4_WOQ_REPACK_MAX_SLOTS);
            // The WOQ repack of the active experts [begin, end) into their own planes. A windowless op runs it once over
            // every active expert, here; a windowed NVFP4 op (Task 29f2) runs it per phase in the phase loop, once the
            // window has staged the phase's host experts and resolve_deferred_expert has pointed them at their slots.
            // Only NVFP4's planes take a non-zero begin: they are dense, expert i at i x nibble_bytes and i x
            // scale_halves (moe_pp_woq_nvfp4_dense_planes), whichever call writes it.
            auto repack_woq_experts = [&](size_t begin, size_t end) {
                std::vector<const void *> repack_srcs;
                repack_srcs.reserve(end - begin);
                for (size_t i = begin; i < end; ++i) {
                    repack_srcs.push_back(active_experts[i].ptr);
                }
                const int n_slots = static_cast<int>(end - begin);
                // (the profile-marker comment at :102581-102586, unchanged)
                if (pp_profile) {
                    pp_profile_repack_begin.push_back(
                        ggml_sycl_submit_marker<mxfp4_pp_profile_repack_begin_marker>(*stream));
                }
                if (pp_woq_nvfp4) {
                    // Each expert's AOS blocks into its dense planes: nibbles in stored order, UE4M3 scales as f16.
                    repack_nvfp4_to_woq_nk_batched(repack_srcs.data(), n_slots,
                                                   batched_weight_bytes + begin * nvfp4_planes.nibble_bytes,
                                                   woq_nvfp4_scales + begin * nvfp4_planes.scale_halves,
                                                   static_cast<int>(ne00), static_cast<int>(ne01), ctx.stream(),
                                                   ctx.device);
                } else if (experts_are_tiled) {
                    GGML_ASSERT(begin == 0);  // MXFP4 is never windowed: its planned slots start at the first expert
                    // (the MXFP4 tiled comment and call at :102598-102608, unchanged)
                    repack_mxfp4_xmx_tiled_to_woq_coalesced_batched(
                        repack_srcs.data(), n_slots, batched_weight_bytes, weight_slot_bytes, woq_nibble_slot_bytes,
                        blocks_per_row, static_cast<int>(ne01), static_cast<int>(tile_n_total), ctx.stream(),
                        ctx.device);
                } else {
                    GGML_ASSERT(begin == 0);
                    repack_mxfp4_soa_to_woq_coalesced_batched(repack_srcs.data(), n_slots, batched_weight_bytes,
                                                              weight_slot_bytes, woq_nibble_slot_bytes, blocks_per_row,
                                                              static_cast<int>(ne01), ctx.stream(), ctx.device);
                }
                if (pp_profile) {
                    pp_profile_repack_end.push_back(
                        ggml_sycl_submit_marker<mxfp4_pp_profile_repack_end_marker>(*stream));
                }
            };
            if (!pp_stream_windowed && (pp_woq_nvfp4 || mxfp4_repack_batched)) {
                repack_woq_experts(0, active_experts.size());
            }
```

`:102811-102816`:

```cpp
            size_t phase_experts = pp_woq_arm ? active_count : f16_groups.experts_per_group;
            if (pp_stream_windowed) {
                // A windowed phase is one ring window (G_plan). The f16 arm stays bounded by its group size; the WOQ arm's
                // slot holds every active expert at its own offset, so only the window bounds its phase (Task 29f2).
                phase_experts = moe_pp_batched_phase_experts(pp_woq_arm ? active_count : f16_groups.experts_per_group,
                                                             ctx.moe_stream->phase_experts());
                GGML_ASSERT(phase_experts > 0);
            }
```

After the `if (!pp_woq_arm) { ... }` dequant block (`:103041-103058`), before the `readers_done` block:

```cpp
                // Task 29f2: a windowed NVFP4 op repacks this phase's experts here, after the window's deferred experts
                // point at their slots and their copies' barrier is submitted, and before readers_done: the repack
                // kernels are the window's readers.
                if (pp_stream_windowed && pp_woq_nvfp4) {
                    repack_woq_experts(phase.begin, phase.end);
                    ++phase_launches;
                }
```

Comments:
- The `readers_done` comment (`:103059-103061`): "the window's slots are read only by the dequants above, or by the
  WOQ repack for NVFP4, plain kernels on this in-order queue".
- The `next_role` comment (`:102995-103004`): add "A fused GATE_UP's next role is DOWN, which the mapping below gives
  it (Inkling 2 Mini)". The code already maps every non-GATE role but DOWN to DOWN.

**Device test (lead GPU step).** In `ggml/src/ggml-sycl/tests/test-moe-staged-ring-route.cpp`, add a block before
`ggml_free(tctx);` (`:430`):

```cpp
    // Task 29f2: an NVFP4 expert copied from a pinned WEIGHT host owner into an AOS ring slot repacks to the same WOQ
    // planes as the same bytes copied to the device, the resident arm's source. K 256, N 128: 18,432 AOS bytes; the
    // planes are 16,384 nibble bytes and 2,048 f16 scales. Every output is prefilled with a sentinel, so a repack that
    // writes nothing fails (the positive control).
    {
        constexpr int    kK      = 256;
        constexpr int    kN      = 128;
        constexpr size_t kAos    = static_cast<size_t>(kN) * (kK / 64) * 36;
        constexpr size_t kNib    = static_cast<size_t>(kN) * (kK / 2);
        constexpr size_t kHalves = static_cast<size_t>(kK / 16) * kN;
        constexpr size_t kPlanes = kNib + kHalves * sizeof(sycl::half);

        sycl::queue &         cq = get_unified_cache_for_device(device)->get_queue();
        ggml_sycl::alloc_request host_req{};
        host_req.queue                               = &cq;
        host_req.device                              = device;
        host_req.size                                = kAos;
        host_req.intent.role                         = ggml_sycl::alloc_role::WEIGHT;
        host_req.intent.category                     = ggml_sycl::runtime_category::OTHER;
        host_req.intent.constraints.must_host_pinned = true;
        host_req.intent.constraints.use_pinned_pool  = true;
        mem_handle host = ggml_sycl::unified_allocate(host_req);
        CHECK(host.valid(), "a pinned WEIGHT host owner of %zu bytes", kAos);

        moe_stream_ring          ring;
        moe_stream_ring_geometry geo;
        geo.slot_bytes   = kSlot;
        geo.n_slots      = 2;
        geo.bytes        = 2 * kSlot;
        geo.region_slots = 1;
        CHECK(ring.reserve(device, geo), "reserve(2 slots x %zu bytes) for the NVFP4 case", kSlot);
        mem_handle staged_slot = ring.acquire_slot(GGML_LAYOUT_AOS);
        // The device copy and both outputs: RUNTIME-zone device handles, made as test-mem-ops.cpp's make_runtime_dst
        // (:75-86) makes them.
        mem_handle resident = make_runtime_device(cq, device, kAos);
        mem_handle out_a    = make_runtime_device(cq, device, kPlanes);
        mem_handle out_b    = make_runtime_device(cq, device, kPlanes);
        if (host.valid() && staged_slot.valid() && resident.valid() && out_a.valid() && out_b.valid()) {
            auto * h = static_cast<uint8_t *>(host.resolve(device).ptr);
            for (size_t i = 0; i < kAos; ++i) {
                h[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
            }
            const sycl::event fa = mem_fill_async(out_a, 0xA5, kPlanes, q);
            const sycl::event fb = mem_fill_async(out_b, 0xA5, kPlanes, q);
            const sycl::event c1 = mem_copy_async(staged_slot, host, kAos, q, { ring.current_region_gate() });
            const sycl::event c2 = mem_copy_async(resident, host, kAos, q);
            q.ext_oneapi_submit_barrier({ fa, fb, c1, c2 });
            const void * src_a = staged_slot.resolve(device).ptr;
            const void * src_b = resident.resolve(device).ptr;
            auto *       nib_a = static_cast<uint8_t *>(out_a.resolve(device).ptr);
            auto *       nib_b = static_cast<uint8_t *>(out_b.resolve(device).ptr);
            repack_nvfp4_to_woq_nk_batched(&src_a, 1, nib_a, reinterpret_cast<sycl::half *>(nib_a + kNib), kK, kN, &q,
                                           device);
            repack_nvfp4_to_woq_nk_batched(&src_b, 1, nib_b, reinterpret_cast<sycl::half *>(nib_b + kNib), kK, kN, &q,
                                           device);
            std::vector<uint8_t> a(kPlanes), b(kPlanes);
            mem_copy_ptr_async(a.data(), nib_a, kPlanes, q).wait();
            mem_copy_ptr_async(b.data(), nib_b, kPlanes, q).wait();
            size_t written = 0;
            for (uint8_t v : a) {
                written += v != 0xA5;
            }
            CHECK(written > kPlanes / 2, "the staged repack wrote its planes (%zu of %zu bytes changed)", written,
                  kPlanes);
            CHECK(a == b, "an NVFP4 expert staged from pinned memory repacks bit-exact to its device copy");
        }
    }
```

- Add `make_runtime_device` near the top, copied from `test-mem-ops.cpp:75-86` (a device RUNTIME-zone
  `unified_allocate`).
- Add `#include "../convert.hpp"`, `#include "../mem-ops.hpp"`.
- The implementer builds it and does not run it:
  `./scripts/sycl-build.sh --dev test-moe-staged-ring-route`.

**Test commands** (implementer, CPU only):

```bash
./scripts/sycl-build.sh --dev test-moe-staged-ring-route
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^test-sycl-moe-exec-window-source$|^test-sycl-staged-ring-route-source$|^test-sycl-moe-pp-batched-types-source$|^test-sycl-moe-ptr-table-lease-census-source$|^test-sycl-moe-gate-up-role-source$' --output-on-failure
```

Expected: `100% tests passed, 0 tests failed out of 5`. The census contract still counts one
`repack_nvfp4_to_woq_nk_batched` call site (`:474`) and the `repack_nvfp4_to_woq_nk_batched(repack_srcs.data(),` flex
(`:1104`). Both are unchanged by the lambda.

**Lead GPU step.** Under `GPU.lock`, with the GPU host backing sampled before and 5 s after:

```bash
ctest --test-dir build -R '^sycl-moe-staged-ring-route$' --output-on-failure
```

The test is registered with `ONEAPI_DEVICE_SELECTOR=level_zero:1`. Expected: every earlier `PASS:` line, plus
`PASS: the staged repack wrote its planes (...)` and
`PASS: an NVFP4 expert staged from pinned memory repacks bit-exact to its device copy`, then `ALL PASSED`.

**Commit:** `sycl: a windowed NVFP4 prompt op repacks each phase's experts from its ring window on the WOQ arm`

```bash
git commit -F <msgfile> -- ggml/src/ggml-sycl/ggml-sycl.cpp tests/test-sycl-moe-exec-window-source.py \
    tests/test-sycl-staged-ring-route-source.py tests/test-sycl-moe-pp-batched-types-source.py \
    ggml/src/ggml-sycl/tests/test-moe-staged-ring-route.cpp
```

**Gotchas.**
- **Lifetimes.** `resolve_deferred_expert` stores the slot's lease in `expert.lease`. The lease hold keeps it to the
  done marker (`retain_expert_leases_until`). Do not take another copy of the pointer, and do not release a lease in
  the phase. `readers_done` follows the repack kernels on the in-order queue, so the ring's next refill of the region
  waits for them.
- **The WOQ slot.** It holds every active expert (`nvfp4_planes` is computed for `active_count`, `:102245-102251`).
  Phases write disjoint ranges, so a windowed WOQ phase needs no buffer barrier. `phase_buffers` stays 1.
- **The per-expert `.scale` tensor.** Each NVFP4 expert family carries an F32 `.scale` tensor
  (`common.hpp:2290-2298`, registered as dense at `ggml-sycl.cpp:14250-14256`). It is applied by a separate graph op,
  not inside the executor. On a host layer that tensor must be device-visible, or the scheduler splits the graph at
  the scale's MUL. The lead reads `GGML_SCHED_DEBUG=2` once in 29h. This task does not move it.
- **The Task 21 direct re-entry seam, and a defect this task owns.** This gotcha was corrected 2026-11-30 after the
  29f1 spec review. A `window-not-staged` or `staged-slot-view` decline runs inside the phase loop, after the
  first-submission mark (`pp_batched_submitted = true`, `:102415`). `resolve_deferred_expert` (`:102964-102984`)
  drains (barrier plus lease hold, no host wait), then `decline_batched` throws (`:101819-101826`) and never reaches
  `request_direct_reentry` (`:103517`).
  - How it happens once NVFP4 is windowed: the staged-layer claim defers a windowed NVFP4 op, and a planned-device
    expert evicted at run time comes back HOST and deferred (`:102037-102047`). It has no EXECUTOR entry, so it hits
    window-not-staged and the graph compute fails. No per-expert NVFP4 executor exists (`:103513-103515`).
  - This task must do one of two things, with a RED for it:
    - allow re-entry after a drained decline on a deferred node. No GEMM has written dst, and the drain already holds
      the leases to its barrier.
    - or prove that the eviction cannot happen on a windowed layer, and pin that proof in a source contract.
  - 29f1 suppresses both claims on the second pass, so the re-entered pass cannot loop.
- **Pinned and mapped experts.** `pp_profile` markers are pushed per call, and the profile's sums read vectors, so
  several repack markers per op are fine. The `mxfp4.pp` totals add them.
- `GGML_ASSERT(begin == 0)` for MXFP4 holds because `pp_stream_windowed` excludes MXFP4's WOQ arm.
- `clang-format-19 --dry-run -Werror ggml/src/ggml-sycl/ggml-sycl.cpp` reports this file's existing drift too. Check
  only that your hunks are clean (`git diff -U0 | clang-format-diff-19 -p1`), and never `-i`.

---

### Task 29g: The planner holds window-ring room for a fused NVFP4 inventory, so its host experts stay pinned

**Track:** after C. **Depends on:** 29d and 29e merged. **Branch:** `task/inkling2-t29g`.

**Why.** `hold_moe_stream_ring_room` (`unified-cache.cpp:39566-39662`) sizes the room with the shared geometry. With
no room, `placement_plan_size_host_side` unpins the routed host experts and prints
`[PLACEMENT] routed host experts stay mapped` (`:38848-38859`). That is link 3 of the chain. This task is test-only:
it pins the room for a fused NVFP4 inventory to the 29d and 29e geometry.

**File scope.**
- Modify `tests/test-sycl-layout-choice.cpp`:
  - in `namespace ring_room_case` (`:1608-1795`): constants and an inventory;
  - a test after `run_moe_stream_ring_pins_host_experts_test` (`:2063-2229`);
  - its call in `main` after `:6330`.

**RED.** Inside `namespace ring_room_case`, before its closing brace (`:1795`):

```cpp
// Task 29g: a fused NVFP4 inventory (Inkling 2 Mini's shape, scaled down): per expert a gate_up of 256 x 256 (36,864
// AOS bytes) and a down of 128 x 256 (18,432), 64 experts in each of two layers. NVFP4's WOQ unit is the largest
// expert's planes: align256(256 x 128) + align256(16 x 256 x 2) = 32,768 + 8,192 = 40,960, so a slot of 6 units gives
// G = 3. The f16 unit (131,072) would fit 1 (G = 1); a ring of DOWN alone would have 18,432-byte slots.
constexpr int      nv_exps        = 64;
constexpr size_t   nv_gate_up     = 36864;
constexpr size_t   nv_woq_unit    = 40960;
constexpr size_t   nv_weight_slot = 6 * nv_woq_unit;
constexpr uint64_t nvfp4_bit      = uint64_t(1) << GGML_TYPE_NVFP4;

static std::vector<ggml_sycl::placement_tensor_info> nvfp4_inventory() {
    std::vector<ggml_sycl::placement_tensor_info> inv;
    for (int l = 0; l < 2; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        inv.push_back(ggml_sycl::placement_tensor_info(blk + "attn_q.weight", kv_order_case::dense_bytes));
        const struct {
            const char * name;
            int64_t      ne0, ne1;
        } mats[2] = {
            { "ffn_gate_up_exps", 256, 256 },
            { "ffn_down_exps",    128, 256 },
        };
        for (const auto & m : mats) {
            ggml_sycl::placement_tensor_info tensor(blk + m.name + ".weight", 0);
            tensor.type  = GGML_TYPE_NVFP4;
            tensor.ne[0] = m.ne0;
            tensor.ne[1] = m.ne1;
            tensor.ne[2] = nv_exps;
            tensor.ne[3] = 1;
            tensor.size  = ggml_row_size(GGML_TYPE_NVFP4, m.ne0) * static_cast<size_t>(m.ne1) * nv_exps;
            inv.push_back(tensor);
        }
    }
    return inv;
}

static ggml_sycl::placement_plan nvfp4_plan_mapping(size_t budget, size_t host_budget, bool nvfp4_woq) {
    ggml_sycl::placement_kv_info kv = kv_info(nvfp4_bit, 0);
    kv.load_maps_files              = true;
    kv.moe_stream_nvfp4_woq         = nvfp4_woq;
    return ggml_sycl::compute_placement_plan(nvfp4_inventory(), budget, 0, kv, nullptr, nv_exps, host_budget);
}
```

After `run_moe_stream_ring_pins_host_experts_test`:

```cpp
// Task 29g: a mapping load of a fused NVFP4 model whose experts do not all fit holds the window ring's room, sized by
// the WOQ unit over the fused gate_up's slot (29d, 29e), and so keeps its host experts pinned: no "stay mapped" line.
static bool run_moe_stream_ring_room_fused_nvfp4_test() {
    using namespace ring_room_case;
    bool ok = true;
    env_var_scope_guard pin_env("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    unsetenv("GGML_SYCL_MOE_PIN_HOST_EXPERTS");
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, nv_weight_slot, 0, 0, 1);
    const size_t roomy_host = size_t(64) << 30;
    const auto   roomy      = nvfp4_plan_mapping(size_t(1) << 40, roomy_host, true);
    const size_t charge     = triplet_charge(roomy);  // layer 0 expert 0's device entries: its gate_up and its down
    const size_t budget     = base + 80 * charge;     // 80 of 128 pairs: 4.4 MB resident, 11 x the ring is 2.4 MB

    log_line_counter stay(stay_mapped_line);
    const auto          plan = nvfp4_plan_mapping(budget, roomy_host, true);
    const backing_count pc   = count_backings(plan);

    ggml_sycl::moe_stream_window_hints hints;
    hints.weight_slot_bytes = nv_weight_slot;
    hints.nvfp4_woq         = true;
    claims_ctx                      ctx{ &plan, nvfp4_bit };
    ggml_sycl::moe_stream_plan_index idx;
    const ggml_sycl::moe_stream_ring_geometry ring =
        ggml_sycl::moe_stream_plan_ring_geometry(plan, 0, &ctx, claims_by_type, hints, &idx);
    if (charge == 0 || ring.slot_bytes != nv_gate_up || idx.window_experts != 3 || ring.region_slots != 3 ||
        plan.moe_stream_ring_reserve_bytes != ring.bytes || ring.bytes != 2 * 3 * nv_gate_up) {
        printf(
            "FAIL: a fused NVFP4 load must hold the ring of its gate_up slot and WOQ window: room %zu, ring %zu (want "
            "%zu), slot %zu (want %zu), G %u (want 3), region %u, charge %zu\n",
            plan.moe_stream_ring_reserve_bytes, ring.bytes, 2 * 3 * nv_gate_up, ring.slot_bytes, nv_gate_up,
            idx.window_experts, ring.region_slots, charge);
        ok = false;
    }
    if (pc.host == 0 || pc.host_pinned != pc.host || plan.host_mapped_bytes != 0 || stay.count != 0) {
        printf("FAIL: with the room held every host expert stays pinned: host %zu, pinned %zu, mapped %zu, "
               "stay-mapped lines %zu\n",
               pc.host, pc.host_pinned, plan.host_mapped_bytes, stay.count);
        ok = false;
    }
    ggml_sycl::unified_cache_set_planned_pp_moe_onednn_scratch(0, 0, 0, 0, 0);
    if (ok) {
        printf("PASS: a fused NVFP4 load holds its WOQ-window ring room and keeps its host experts pinned\n");
    }
    return ok;
}
```

In `main`, after `mock_ok = run_moe_stream_ring_pins_host_experts_test() && mock_ok;` (`:6330`):
`mock_ok = run_moe_stream_ring_room_fused_nvfp4_test() && mock_ok;`.

Before 29d this fails on `slot 18432`. Before 29e it fails on `G 1`. It cannot compile before 29e, which adds
`kv.moe_stream_nvfp4_woq` and `hints.nvfp4_woq`.

**GREEN.** None in production: 29c to 29e are the green. If the room stays 0 with every other term right, read how
`compute_placement_plan` builds its `moe_triplet_group`s for a fused GATE_UP + DOWN pair, and the pin pass
(`placement_pin_routed_experts_for_ring`, `unified-cache.cpp:37953-37967`). Report what you find to the lead with
file:line. Do not widen this task.

**Test commands** (implementer: build only).

```bash
./scripts/sycl-build.sh --dev test-sycl-layout-choice
```

Expected: the build succeeds. Do not run it: the ctest pins `ONEAPI_DEVICE_SELECTOR=level_zero:1`
(`ggml/src/ggml-sycl/CMakeLists.txt:4196-4204`).

**Lead GPU step.**

```bash
ctest --test-dir build -R '^sycl-layout-choice$' --output-on-failure
```

Expected: `PASS: a fused NVFP4 load holds its WOQ-window ring room and keeps its host experts pinned`, every other case
as before, and the test's final pass line.

**Commit:** `test: the planner holds WOQ-window ring room for a fused NVFP4 inventory and keeps its host experts pinned`

```bash
git commit -F <msgfile> -- tests/test-sycl-layout-choice.cpp
```

**Gotchas.**
- `triplet_charge` sums layer 0 expert 0's device entries. For a fused inventory that is one gate_up plus one down. It
  needs a plan that put expert 0 on the device, so read it from the roomy plan.
- The ring's bytes alone cannot catch a missing GATE_UP role at any slot size: a DOWN-only ring's WOQ unit is half
  (20,480), so its G doubles and its bytes match (at 6 units, 2 x 6 x 18,432 = 2 x 3 x 36,864 = 221,184). The test's
  `slot_bytes` (36,864, not 18,432) and `window_experts` (3, not 6) checks are what catch it. (Corrected in the 29g
  spec review, llama.cpp-zocr.)
- `log_line_counter` must be constructed before the plan it counts.
- `kv_order_case::kv_info(0)` requests no context room. Leave it so: the KV room test is another case.

---

### Task 29i: A context no larger than the load keeps the load's ring (llama.cpp-0c4a)

**Added 2026-11-30 after S1.** This task was not in the first plan. On the B50, Inkling-2-Mini's `llama-bench -p 512 -n 128`
fails to activate the tg128 context, with "runtime context update rejected" and result=19. The context transaction picked
the ring's micro-batch with `placement_explicit_ubatch_ring_n_ubatch`, which keeps the load's ring only for a placed
explicit `-ub`. Under the default plan, tg128 re-planned at 128: it released the 512 ring the load had sized RUNTIME for,
then admitted a 128 ring against free minus pending, 459571680 B (438.3 MB), while it needed 538.3 MB. 193 MB of RUNTIME
was live and named by no planned term; that holder is llama.cpp-tyol.

**Track:** C (alone). **Depends on:** none (it touches the context transaction, not the ring roles).
**File scope:** `ggml/src/ggml-sycl/moe-scratch-admission.{hpp,cpp}` (the rule),
`ggml/src/ggml-sycl/unified-cache.{hpp,cpp}` (the load record, a RING-group term of `load_published_terms`),
`ggml/src/ggml-sycl/ggml-sycl.cpp` (the two load publishes write the record; the transaction asks the rule),
`docs/backend/sycl-memory-design.md`, `ggml/src/ggml-sycl/tests/test-pp-moe-ring-admission.cpp`,
`tests/test-sycl-layout-choice.cpp`, the Python contracts that pin the transaction and the RING group, and the
static-storage inventory.

**Rule:** `pp_moe_onednn_context_ring_n_ubatch(load_n_ubatch, n_ubatch)` returns `load_n_ubatch` when
`0 < n_ubatch <= load_n_ubatch`, otherwise `n_ubatch`. A larger context re-plans as before, and a 0 keeps the existing
skip. Keeping the ring adds no reservation: the RUNTIME zone was sized for it at load, and zones never shrink (ruling
2026-10-09 is met; the 512 constant itself is llama.cpp-ojj2).

**Load record:** `unified_cache_{set,get}_planned_pp_moe_onednn_load_n_ubatch`. Exactly two writers, the inventory
intake and `ggml_sycl_publish_load_ubatch_scratch`, so a placed `-ub` records its own value. A failed load restores it,
and the last release clears it.

**RED:** `test_inkling_b50_tg_context_keeps_the_load_ring` in test-pp-moe-ring-admission. It fails against a stubbed rule,
and it replays the log's admission arithmetic.

**Gate (lead, GPU):** B50 Inkling `llama-bench -p 512 -n 128` rc=0, with no "runtime context update rejected" line.
Then the Mistral B70 and GPT-OSS B50 gates, and the device tests test-sycl-plan-dry-run and sycl-runtime-alloc.

**Not closed by this task:** a re-admit after a larger context moved the ring, or after a KV re-fit re-admits it, still
meets the unnamed RUNTIME (llama.cpp-tyol).

---

### Task 29h (lead): End-to-end validation

See the section below. It is owned by the lead and spawns no implementer.

The Qwen B70 prompt guard is the gate for 29a's flop count, which lowers a triplet layer's GEMM term by max/min.

---

## End-to-End Validation (lead)

Run on `feat/inkling2` with 29a to 29g merged, on a full build (`./scripts/sycl-build.sh`). The base is `db401488b3`
built in its own worktree: the commit just before Task 29's first commit, per CLAUDE.md. Each device run happens once,
under `GPU.lock`, with the GPU host backing sampled before and 5 s after
(`source scripts/sycl-host-backing.sh; sycl_gpu_host_backing_gib`). Run every GPT-OSS run under `timeout`. B70 =
`level_zero:0`, B50 = `level_zero:1`. Evidence goes into a committed `inkling/t29-*` directory, not `/tmp`.

Before any device run:
- `uptime`, and `pgrep -af 'codescout|ninja|icpx|ffmpeg'`;
- `readlink /usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1` (26.44 expected);
- `grep -E '^GGML_SYCL:' build/CMakeCache.txt`, and `ldd build/bin/llama-completion | grep -cE 'libggml-sycl|libsycl'`
  (>= 2).

1. **Host sweeps.** Run the two fixed Python-only sweeps, as merged-tree gates do. Then run `ctest -R` on every test
   this plan touched:
   - `sycl-moe-exec-cost`, `sycl-moe-stream-plan`, `sycl-moe-stream-phase`, `sycl-moe-ring-consumer`,
     `test-sycl-moe-mmvq-tables`;
   - the contracts named in 29c to 29f2.

   Green, or only the known reds from Task 27's record.

2. **Device tests.** `sycl-moe-staged-ring-route` (29f2) and `sycl-layout-choice` (29g), each once, as written above.

3. **Plan lines on the B50.** One Inkling load with `-v` to read the plan, as a `llama-cli` run:

   ```bash
   ONEAPI_DEVICE_SELECTOR=level_zero:1 timeout 900 ./build/bin/llama-cli -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf \
     -c 8192 -st --simple-io --no-display-prompt --chat-template-kwargs '{"reasoning_effort":"none"}' \
     -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 96 --seed 42 --temp 0 -v \
     > inkling/t29-b50-plan/plan.out 2> inkling/t29-b50-plan/plan.err
   ```

   **Executed form (lead, 2026-11-30).** The command first written here had no effort setting and `-n 48`; it spent its
   48 tokens thinking and never printed the answer line. `--reasoning-budget 0` does not suit Inkling's template: the
   forced end of thinking is followed by another `<|content_thinking|>`, and the model loops on empty thinking pairs. The
   template's own control is the `reasoning_effort` kwarg (`"none"` is effort 0.0). `-c 8192` stands until Task 30
   (llama.cpp-akc9) makes the 1M default load. stdout and stderr go apart so a backend line cannot land in the answer.

   Required:
   - no `ring dropped` line;
   - a held window-ring room near 382 MB (G 64);
   - no `[PLACEMENT] routed host experts stay mapped`;
   - `[MOE-EXEC] summary` showing the NVFP4 host layers decided RING, not CPU. Read it from step 6's long prompt: the
     count prompt is one short ubatch, and the cost model rightly sends all of it to the CPU (executed: 0 ring, 68 cpu);
   - no `RING_UNAVAILABLE`.

   Read the `GGML_SCHED_DEBUG=2` split print once for a host layer's `.scale` MUL (29f2's gotcha). The BF16 layers
   20-23 are out of scope. Record their `[PLACEMENT]` lines for spike S2's follow-up.

4. **Correctness gates**, once each:
   - Mistral on the B70 (CLAUDE.md command): output starts `1, 2, 3, 4, 5, 6, 7, 8, 9, 10` and stops at 10.
   - GPT-OSS B50 count gate (CLAUDE.md command, `timeout 900`): `grep -cx '1, 2, 3, 4, 5'` is 1.
   - The Inkling count gate on the B50, the B70 and both cards (the step 3 command per selector, without `-v`):
     `grep -cx '1, 2, 3, 4, 5'` on stdout is 1. No kernel fault line, and `journalctl -k --since "1 hour ago" --no-pager | grep -iE 'GT reset|guc_id|GPU hang|xe.*reset'`
     is empty.

5. **Real-text perplexity**, B50, base and new, once each. The text is the lead's
   `inkling/lead/ppl-text.txt` (its commit is in `ppl-text.commit`), with the default context. Never shrink the
   context. New must be within ±0.5% of base. A larger move means the WOQ repack path is wrong, and blocks the merge.

6. **The long prompt**, B50, once: the 4737-token prompt (Task 26b-5 / 27's `run-long` input).
   - Record pp / tg against Task 27's 22.24 / 7.85 and Task 28's record.
   - Compare the text with base's. Byte-equality is expected only if the executor's sums match the CPU leg's, which
     they need not. Report the first divergence; it must still read correctly.
   - The kernel profile (`GGML_SYCL_KERNEL_PROFILE=1`) must show `nvfp4.pp.repack.nk` and `nvfp4.pp.gemm.execute` on
     the host layers. `mulmat.mmvq.id_aos_nvfp4` must fall from 49.4 s.

7. **B50 ABBA**, base `db401488b3` against new, with the lead's `abba.sh` (8 reps per arm, per-arm medians).
   - Cells: Inkling B50 pp512 and tg128, GPT-OSS B50 pp512 and tg128 (guard), Qwen3.8 B70 pp512 and tg128 (guard),
     Mistral B70 pp512 and tg128.
   - Inkling B50 pp512 must read REAL-UP.
   - Every guard cell must read NOISE. A flag under 1% gets a BAAB before it is read as real.
   - Gate the guards against `docs/backend/sycl-perf-baselines.md`.

8. **Decode check.** The Inkling B50 tg128 cell must read NOISE or REAL-UP.
   - Pinning the host experts may slow decode by moving more experts onto the CPU's pinned copies; the 29h tg cell is
     the measure. If it reads REAL-DOWN, stop and report: decode untouched is part of the ruling.
   - Peak GPU host backing must not exceed base's by more than the ring (~0.4 GB) plus the pinned delta the plan line
     reports.

9. **Seed.** From step 6's kernel profile, compute the B50 NVFP4 WOQ GFLOP/s the way 29b did. Replace
   `MOE_EXEC_DEV_GFLOPS_NVFP4_WOQ_SEED` in a follow-up commit if it differs from 4900 by more than 10%.

10. **Then** merge, and push to `fork/master` fast-forward only, under the standing Inkling authorization (user
    2026-11-24).

Qwen3.6-35B NVFP4 also changes route: its triplet NVFP4 host experts now stage and run the windowed WOQ arm. If it is
on the host, one B50 count/text run of it is cheap insurance. The lead decides.

## Known limits

- **BF16 layers 20-23** (7.6 GB, likely host-resident) keep their CPU route. They are out of this track; spike S2 and
  a follow-up task cover them.
- **File-mapped experts** stage NONE. The pinned bounce (`sycl-memory-design.md:211-213`) is deferred. A host budget
  too small to pin the experts leaves them mapped, and their layers on the CPU.
- **`-ub` above 512** is not admitted (`moe-control-plan.hpp:141-144`, ve38 fault class), and a staged layer is not
  reused across micro-batches (`begin_ubatch` clears, `moe-stream-plan.cpp:66-81`).
- **The 4900 seed** is a B70 figure. 29h step 9 replaces it with the B50's.
- **The device test** compares the copy-and-repack planes, staged against resident. It does not drive the executor's
  phase loop: no device test does today. The executor path is covered by the source contracts and 29h's PPL and gates.
- **The NVFP4 WOQ switch's oneDNN-version WARN** can now print on a non-NVFP4 model's first prompt (29e). It still
  prints at most once.
- **Qwen3.6-35B NVFP4** (triplets) also takes the staged WOQ route on cards where it tiers. It is not separately
  gated here.
