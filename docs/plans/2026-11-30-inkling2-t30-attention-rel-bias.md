# Inkling-2 Task 30: the relative-position bias computed inside flash attention — Implementation Plan

> **Execution:** Use `team-driven-development` in Claude Code, `pi-team-driven-development` in pi.dev, or `codex-team-driven-development` in Codex.

**Goal:** Inkling-2-Mini loads at its default context (1,048,576) without the 150,637.7 MiB compute term, because its
learned relative-position bias is added inside `GGML_OP_FLASH_ATTN_EXT` from a 1025-column table per (query, head)
instead of being gathered into three 48 GiB F32 tensors of n_kv x n_tok x n_head. Tokens stay correct on the CPU, the
B70 and the B50; Mistral and GPT-OSS do not move.

**Architecture:** A fork-local ggml API, `ggml_flash_attn_ext_set_rel_bias(fa, table, q_pos, kv_pos)`, puts three
tensors in `src[6]`, `src[7]`, `src[8]` of the FA node. Every FA kernel that Inkling's shapes can reach adds
`table[bucket(q_pos - kv_pos), head, q, seq]` to the score after the scale and the softcap and before `slope * mask`.
The CPU kernel is a production path (host-demoted layers) and the oracle. On SYCL, the arms land route by route and
`supports_op` admits a rel op only on shapes whose every reachable route carries the arm; until then the op lands on
the CPU. The llama switch (Inkling's `build_attn`) lands last. The design and the owner's decisions are in
`/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/lead/designs/t30-attention-rel-bias.md` (lead,
2026-11-30). This plan does not re-decide them. The places where the code differs from the design are listed under
"Where this plan departs from the design", below.

**Tech Stack:** C (ggml core), C++17 (llama.cpp `src/`, ggml-cpu), SYCL / ESIMD (Intel oneAPI DPC++, Level Zero) in
`ggml/src/ggml-sycl/`, Python 3 source contracts (pytest), CTest.

**Test Infrastructure:**
- Host unit tests are C++ binaries with a local `CHECK` macro, registered with `llama_build_and_test(... LABEL hostonly)`
  inside `if (GGML_CPU AND NOT GGML_BACKEND_DL)` in `tests/CMakeLists.txt`. The pattern is `test-inkling2-mix-repeat`,
  `tests/CMakeLists.txt:316-319`. This build has `GGML_BACKEND_DL:BOOL=OFF`.
- Host-only SYCL-side tests are `add_executable` + `add_test` with `LABELS "...;hostonly"` in
  `ggml/src/ggml-sycl/CMakeLists.txt`. They have no `-fsycl` when the header has no SYCL dependency (pattern
  `test-kv-room-cost`, `:2844-2855`).
- Source contracts are pytest files registered with `llama_test_pytest(${Python3_EXECUTABLE} NAME ... LABEL
  "sycl;python;source-assert" TIMEOUT 120)`. Pattern: `tests/test-sycl-fattn-buffer-owner-source.py`, registered at
  `tests/CMakeLists.txt:5996-6008`. Each claim has a `test_mutant_*` that rewrites the source text with
  `re.subn`/`str.replace` and asserts the claim then fails.
- `test-backend-ops` compares a backend against the CPU. It is a binary, not a ctest, and the lead runs it.

**Model facts (2026-11-30, `feat/inkling2` at `db401488b3`):**
- arch `inkling2_loop`. 24 layers; layers 6-17 run three times.
- Attention: D = 128, 24 Q heads over 8 KV heads (GQA 3).
- Full-attention layers 5, 11, 17, 23 use 8 cache slots and see n_kv = n_ctx. SWA layers see n_kv = 1536.
- `attn_rel_bias` is `{n_rel = 16, n_extent}` F32 per layer, where `n_extent = is_swa ? n_swa : n_relative_extent`
  (`src/models/inkling2.cpp:111`, `:125`). Both are 1024, so the padded table has n_bucket = 1025 columns, and
  column 1024 is the zero column.
- The bias of a (query, head) pair is one row of that table, minus the per-query sink logit (`inkling2.cpp:364-367`).

**Line numbers** are from `db401488b3` unless a task says otherwise. Each task's own earlier siblings move lines, so
find every site by the quoted code. Every file:line below was read at `db401488b3`.

**Rules every task inherits (CLAUDE.md; read it before the first edit):**
- Implementers do CPU work only: read, edit, build, run host-only tests and Python contracts. No implementer or
  reviewer runs `test-backend-ops`, `llama-cli`, `llama-completion`, `llama-bench`, `test-llama-archs`, or any ctest
  that allocates on a GPU (labels `cache`, `mem-handle`, `model`, `fatal-exit-device`). Each of those steps below is
  marked **lead GPU step**. The lead runs it once, pinned, under `GPU.lock`, with GPU host backing sampled before and
  about 5 s after.
- A host-only test of this plan never enumerates devices: no `ggml_backend_load_all`, no `ggml_backend_dev_*`, no
  `ggml_backend_init_by_*`. Its only backend is `ggml_backend_cpu_init()`.
- Build only the target you verify: `./scripts/sycl-build.sh --dev <target>`. It runs from the worktree root and
  sources oneAPI itself. The first build of a fresh worktree is cold (~25 minutes); do not start a second one alongside.
- To run a host test, source oneAPI first (the binary links `libggml-sycl`), then
  `ctest --test-dir build -R '^<name>$' --output-on-failure`.
- Run Python contracts with `~/miniconda3/bin/python3 -m pytest -q tests/<file>.py` and through ctest. A build in a
  shell without miniconda on `PATH` records the system python3, and the contract ctests then fail on import: put
  `~/miniconda3/bin` first on `PATH` before `./scripts/sycl-build.sh`.
- The unified cache is the only SYCL allocator. Placement decides the executor. A missing kernel for a loaded layout is
  closed by writing the kernel. A route without a rel arm is closed to a rel op and ticketed, never silently taken.
- Never `clang-format-19 -i`. Check your own lines with `clang-format-19 --dry-run -Werror <file>` and fix only the
  lines you wrote.
- A command-position `grep`/`rg` on repo source is blocked by a hook. Use codescout `search_text` with `root` set to
  your worktree, or `cat FILE | grep -n PATTERN`, or `git grep -n`. Inside `ggml/src/ggml-sycl/ggml-sycl.cpp`, always
  verify with `cat ... | grep -n`.
- Branch `task/inkling2-t30<x>` in the worktree the lead creates. Commits are path-scoped:
  `git commit -F <msgfile> -- <paths>`. Write `<msgfile>` under
  `$HOME/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/t30/` (`mkdir -p` it; never `/tmp`). The message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never amend, never `git add -A`/`.`, no push.
- Backticks in a message file are safe; in `git commit -m` they vanish through command substitution. Use `-F`.

---

## Where this plan departs from the design (found in the code, 2026-11-30)

1. **"A SYCL decline makes the FA probe disable FA globally" (design, Lead decisions, citing
   `llama-context.cpp:2392-2425`) is not what the code does.** The probe asks the capability query
   (`ggml_backend_sycl_supports_op_capability`, `ggml-sycl.cpp:136892`). An op that lands on the CPU is counted as a
   placement or a CPU gap (`src/llama-context.cpp:2418-2426`). `entry.enabled = !entry.mismatch` (`:2430`), and a
   mismatch arises only when the landing device is not the CPU. So a SYCL decline keeps FA on and runs that layer's
   attention on the CPU, silently and slowly. The ordering the design draws from it still holds, for this reason:
   30i lands after 30g and 30h. Before those, every Inkling FA op would run on the CPU.
2. **The paged readers are a live hazard once 30c lands, not only dead plumbing.**
   - `fattn.cpp:4035-4050` reads `src[7]` as `block_table` and `src[8]` as `seq_lens` and turns on
     `use_paged_attn`.
   - `fattn.cpp:4450` reads `src[8]` as the V2 sequence count.
   - With a rel op, those reads would be `q_pos` and `kv_pos`. 30b-1 must merge before 30f; the plan's graph has
     that edge.
3. **The sequence-id reader (`fattn.cpp:3910-4031`) is inert today.** It needs `src[5] && src[6]`, and `src[5]` is
   declined at `fattn.cpp:2713-2718`. Retiring it also removes a buffer group that two tests pin
   (`tests/test-sycl-fattn-buffer-owner-source.py`, `tests/test-fattn-thread-local.cpp`). So 30b is two tasks:
   - 30b-1: the paged readers and every `src[6..8]` binding.
   - 30b-2: the seq-id path and its buffer group.
4. **The XMX-v2 decode kernels m1n64, gqa and gqa-split (`fattn-xmx-f16-v2.hpp:1303`, `:1621`, `:1904`) are D=64
   only and reached only through `GGML_SYCL_FA_FORCE_PATH`** (`fattn.cpp:3114-3260`). Inkling (D=128) never reaches
   them. They keep their arms (30g-2), as the design says, and they are verified with D=64 cases under the forced
   path.
5. **There is no "S4 -inf tile skip" in `fattn-xmx-f16-v2.hpp` at `db401488b3`.** The only dead-cell handling in the
   leaf is per element: `fattn_mask_apply` (`:919`) and `fattn_v8_zero_if_dead` (`:799`). The design's rule becomes
   a gotcha in 30h-1: a whole-tile skip added later reads the mask only.
6. **"dpas, oneDNN and esimd_batched decline it by name in `ggml_sycl_flash_attn_ext_supported`" needs two
   different mechanisms.**
   - DPAS already declines every op with `src[5..8]` set, through the shared helper at `fattn.cpp:2594`.
     30b-1 renames that helper; 30f pins the call.
   - oneDNN, esimd-batched, XMX-v1, the paged/auto-V2 dispatch and the forced routes are chosen at dispatch time
     from runtime shape and device facts. A `supports_op` term cannot name them without declining every rel op. 30f
     closes each of those routes to a rel op inside the dispatch, and the source contract names each closure.
   - `supports_op` admits a rel op through one predicate, `ggml_sycl_fattn_rel_routes_ready`. It is false in 30f,
     true for decode (ne01 == 1) from 30g-1, and true from 30h-2.
7. **`fattn_params` fields have no default initializers** (`fattn-common.hpp:206-303`). The rel fields live in a
   struct with defaults (`fattn_rel_args`), so the D=512 fake-params builder (`fattn.cpp:2310-2346`) needs no edit:
   D=512 declines rel. The bucket helper lives in a new SYCL-free header, `fattn-rel.hpp`, which
   `fattn-common.hpp` includes. That lets its host test build without `-fsycl`.
8. **More routes need closing than the design lists:**
   - XMX-v1 (`can_use_xmx_v1_runtime`, `fattn.cpp:2986`);
   - the paged/auto-V2 dispatch (`fattn.cpp:4427`);
   - the D=512 routes (already declined by the helper);
   - every `GGML_SYCL_FA_FORCE_PATH` route until 30g-2, and then "onednn" and "xmx-v1" for good.

   Three routes need no closing. The XMX-v2 D=64 batched route uses the leaf, so it is covered by 30h-1. The legacy
   SLM ESIMD kernel (`fattn-esimd-f16.hpp:480`) has no caller from the dispatch. FP8 KV is always false
   (`common.hpp:8932`).
9. **The other-backend decline list is twelve sites**, plus one assert in the meta backend's head-split handler
   (`ggml-backend-meta.cpp:834`). The sites are listed in 30d.

---

## Team Topology

**Recommended implementers:** 2 concurrent. Each implementer worktree needs a cold SYCL build (~25 min), and three
cold builds at once slow the whole host. Tracks A and D are host-only C/C++. Tracks B and C are serial on
`fattn.cpp`. Execution spawns one ephemeral implementer per task.
**Reviewers:** spec + quality, spawned fresh per review. Every review also checks the memory and placement principles
and that no route reachable by a rel op lacks the arm.
**Lead:** owns Track L (every GPU step, 30j, merges into `feat/inkling2`).

**Integration branch:** `feat/inkling2` (HEAD `db401488b3`). The lead's integration worktree is
`/home/kainlan/.claude/tmp/claude-1000/-Apps-llama-cpp/upstream-merge/wt`. Implementers work in worktrees the lead
cuts from `feat/inkling2` on `task/inkling2-t30<x>`. A merge happens only in the lead's worktree.

### Parallel Tracks

| Track | Tasks | Description |
|-------|-------|-------------|
| L (lead, GPU-serial) | 30e run, every "lead GPU step", 30j | backend-ops runs, model runs, E2E |
| A (ggml core, CPU) | 30c → 30d → 30e | API + asserts; CPU arm + other backends' declines; backend-ops case |
| B (SYCL retire) | 30b-1 → 30b-2 | Paged readers and `src[6..8]` bindings out; seq-id path and its buffers out |
| C (SYCL rel arms) | 30f → 30g-1 → 30g-2 → 30h-1 → 30h-2 | Plumbing and route closures; decode arms; forced decode arms; XMX-v2 leaf; tile + flip |
| D (llama) | 30a, then 30i | Allocation spike; the Inkling switch |

### Dependency Graph

```dot
digraph t30 {
    rankdir=LR;
    a   [label="30a gallocr spike (CPU)"];
    b1  [label="30b-1 paged readers + src[6-8] bindings out"];
    b2  [label="30b-2 seq-id path + buffer group out"];
    c   [label="30c ggml API + asserts"];
    d   [label="30d CPU arm + other backends decline"];
    e   [label="30e backend-ops case"];
    f   [label="30f SYCL plumbing + route closures"];
    g1  [label="30g-1 ESIMD + VEC decode arms"];
    g2  [label="30g-2 XMX-v2 forced decode arms"];
    h1  [label="30h-1 XMX-v2 leaf arm"];
    h2  [label="30h-2 tile arm + admit all shapes"];
    i   [label="30i llama switch"];
    j   [label="30j lead E2E"];
    b1 -> b2; c -> d -> e;
    b2 -> f; c -> f;
    f -> g1 -> g2 -> h1 -> h2;
    a -> i; d -> i; h2 -> i; e -> g1 [style=dashed, label="lead GPU step"];
    i -> j;
}
```

The dashed edge: the lead GPU steps of 30g-1 onward run the 30e cases, so 30e must have merged before the first of
them. The implementation of 30g-1 does not wait on it.

### File Ownership

| File | Tasks (in order) | Notes |
|------|------------------|-------|
| `ggml/include/ggml.h`, `ggml/src/ggml.c` | 30c | |
| `ggml/src/ggml-cpu/ops.cpp` | 30c (one assert), 30d | 30d removes 30c's assert |
| `ggml/src/ggml-{cann,cuda,et,metal,opencl,openvino,vulkan,webgpu,zdnn,hexagon}/...`, `ggml-cpu/spacemit/ime.cpp`, `ggml-backend-meta.cpp` | 30d | Not compiled in this build: a source contract pins them |
| `tests/test-flash-attn-rel-bias.cpp` | 30c creates, 30d extends | |
| `tests/test-backend-ops.cpp` | 30e | |
| `tests/test-inkling2-rel-attn-alloc.cpp` | 30a creates, 30i extends | |
| `tests/CMakeLists.txt` | 30a, 30b-1, 30c, 30f, 30i | Each adds its own block at its own anchor |
| `ggml/src/ggml-sycl/fattn.cpp` | 30b-1, 30b-2, 30f, 30g-1, 30g-2, 30h-2 | **Shared by Tracks B and C: strictly serial** |
| `ggml/src/ggml-sycl/common.hpp` | 30b-1, 30b-2, 30f | Serial |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | 30b-1, 30b-2, 30f | Serial |
| `ggml/include/ggml-sycl.h` | 30b-2 | |
| `ggml/src/ggml-sycl/fattn-rel.hpp` (new), `fattn-common.hpp` | 30f | |
| `ggml/src/ggml-sycl/fattn-esimd-f16.hpp`, `fattn-vec-f16.hpp` | 30g-1 | |
| `ggml/src/ggml-sycl/fattn-xmx-f16-v2.hpp` | 30g-2, 30h-1 | **Shared: 30h-1 after 30g-2** |
| `ggml/src/ggml-sycl/fattn-tile-f16.hpp` | 30h-2 | |
| `ggml/src/ggml-sycl/CMakeLists.txt` | 30f | |
| `tests/test-sycl-fattn-src-slots-source.py` (new) | 30b-1 creates, 30b-2 extends | |
| `tests/test-sycl-fattn-rel-bias-source.py` (new) | 30f creates, 30g-1/30g-2/30h-1/30h-2 extend `ARMED` | |
| `tests/test-sycl-fattn-buffer-owner-source.py`, `tests/test-fattn-thread-local.cpp` | 30b-2, 30f | |
| `tests/test-sycl-fattn-dpas-source.py` | 30b-1 | One needle renamed |
| `src/llama-graph.h`, `src/llama-graph.cpp`, `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp`, `src/models/inkling2.cpp` | 30i | |
| `tests/test-inkling2-rel-switch-source.py` (new) | 30i | |

---

### Task 30a: Measure today's Inkling rel subgraph at n_kv 1M with gallocr (spike, CPU-only)

**Track:** D. **Base:** `feat/inkling2` `db401488b3`. **Branch:** `task/inkling2-t30a`. **Depends on:** nothing.
**Build target:** `./scripts/sycl-build.sh --dev test-inkling2-rel-attn-alloc`.

**Why.**
- The design accounts for the 150,637.7 MiB as three 48 GiB F32 copies of the gathered bias live at the peak, plus
  3 GiB of inputs (rel_pos 2 GiB, F16 mask 1 GiB). It expected two copies, given gallocr's in-place reuse
  (`ggml/src/ggml-alloc.c:628-680`).
- This spike measures the same subgraph with gallocr on the CPU buffer type. It records how many copies one
  allocator keeps.
- The test stays in the tree as the baseline 30i measures the fused graph against.

**What changes.** One new test, one registration. Nothing in `src/` or `ggml/`.

1. New `tests/test-inkling2-rel-attn-alloc.cpp`:

```cpp
// Inkling's relative-position bias at the training context: the compute buffer the attention of one full-attention
// layer needs, measured by gallocr. Measure only: no tensor is computed and no device is touched. The layer's K/V
// cache and its bias weight sit in an address range that is reserved and never backed (PROT_NONE, MAP_NORESERVE),
// so gallocr treats them as external, as it treats the real cache and weights.
//
// llama.cpp-jhl5. Shapes: n_kv 1,048,576 (a full-attention layer at the default context), 512 tokens (one ubatch),
// 24 Q heads over 8 KV heads, D 128, n_rel 16, extent 1024 plus the zero column.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sys/mman.h>

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

static constexpr int64_t N_KV      = 1048576;
static constexpr int64_t N_TOK     = 512;
static constexpr int64_t N_HEAD    = 24;
static constexpr int64_t N_HEAD_KV = 8;
static constexpr int64_t D         = 128;
static constexpr int64_t N_REL     = 16;
static constexpr int64_t N_EXTENT  = 1024;
static constexpr double  MIB       = 1024.0 * 1024.0;

// one F32 [n_kv, n_tok, n_head] tensor: the unit the gathered bias is counted in (48 GiB)
static constexpr size_t BIAS_BYTES = (size_t) N_KV * N_TOK * N_HEAD * sizeof(float);

struct layer_weights {
    ggml_tensor * k;         // F16 [D, n_kv, n_head_kv, 1], the cache view FA reads
    ggml_tensor * v;         // F16 [D, n_kv, n_head_kv, 1]
    ggml_tensor * rel_bias;  // F32 [n_rel, n_extent]
};

static ggml_tensor * input(ggml_tensor * t, const char * name) {
    ggml_set_input(t);
    ggml_set_name(t, name);
    return t;
}

// The graph at db401488b3: inkling2.cpp:364-375, the rel build_attn (llama-graph.cpp:4460-4469), and build_attn_mha's
// FA branch (llama-graph.cpp:3200-3212).
static ggml_tensor * build_dense(ggml_context * ctx, const layer_weights & w) {
    ggml_tensor * q       = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N_TOK, N_HEAD, 1), "q");
    ggml_tensor * r       = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_REL, N_HEAD, N_TOK), "r");
    ggml_tensor * t_sink  = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_HEAD, N_TOK), "sink_logit");
    ggml_tensor * mask    = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_KV, N_TOK, 1, 1), "attn_inp_kq_mask");
    ggml_tensor * rel_pos = input(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_KV, N_TOK), "attn_inp_rel_pos");
    ggml_tensor * sinks   = input(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_HEAD), "sinks");

    ggml_tensor * table = ggml_mul_mat(ctx, ggml_pad(ctx, w.rel_bias, 0, 1, 0, 0), r);
    table               = ggml_sub(ctx, table, ggml_reshape_3d(ctx, t_sink, 1, N_HEAD, N_TOK));
    table               = ggml_cont(ctx, ggml_permute(ctx, table, 1, 0, 2, 3));

    ggml_tensor * kq_b = ggml_get_rows(ctx, table, rel_pos);
    kq_b               = ggml_reshape_4d(ctx, kq_b, N_HEAD, N_KV, N_TOK, 1);
    kq_b               = ggml_cont(ctx, ggml_permute(ctx, kq_b, 2, 0, 1, 3));

    ggml_tensor * kq_mask = ggml_cast(ctx, mask, GGML_TYPE_F32);
    kq_mask               = ggml_add(ctx, kq_b, kq_mask);
    kq_mask               = ggml_cast(ctx, kq_mask, GGML_TYPE_F16);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, w.k, w.v, kq_mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

// The compute buffer gallocr would allocate for the graph ending at the builder's output. Prints every node of at
// least 1 GiB, so the report names which tensors are live.
static size_t measure(ggml_tensor * (*build)(ggml_context *, const layer_weights &), const layer_weights & w,
                      const char * label) {
    const ggml_init_params ip  = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context *         ctx = ggml_init(ip);
    ggml_tensor *          out = build(ctx, w);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    size_t         size   = 0;
    ggml_gallocr_reserve_n_size(galloc, gf, nullptr, nullptr, &size);

    std::printf("%s: compute buffer %.1f MiB\n", label, size / MIB);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * n = ggml_graph_node(gf, i);
        if (ggml_nbytes(n) >= (size_t) 1024 * 1024 * 1024) {
            std::printf("  node %2d %-10s %-24s %10.1f MiB\n", i, ggml_op_desc(n), n->name, ggml_nbytes(n) / MIB);
        }
    }
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return size;
}

int main() {
    const ggml_init_params wp   = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context *         wctx = ggml_init(wp);
    layer_weights          w;
    w.k        = ggml_new_tensor_4d(wctx, GGML_TYPE_F16, D, N_KV, N_HEAD_KV, 1);
    w.v        = ggml_new_tensor_4d(wctx, GGML_TYPE_F16, D, N_KV, N_HEAD_KV, 1);
    w.rel_bias = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, N_REL, N_EXTENT);

    const size_t bytes = ggml_nbytes(w.k) + ggml_nbytes(w.v) + ggml_nbytes(w.rel_bias) + 3 * 4096;
    void *       base  = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) {
        std::fprintf(stderr, "SKIP: cannot reserve %zu bytes of address space\n", bytes);
        ggml_free(wctx);
        return 77;
    }
    ggml_backend_buffer_t ext    = ggml_backend_cpu_buffer_from_ptr(base, bytes);
    ggml_tallocr          talloc = ggml_tallocr_new(ext);
    CHECK(ggml_tallocr_alloc(&talloc, w.k) == GGML_STATUS_SUCCESS);
    CHECK(ggml_tallocr_alloc(&talloc, w.v) == GGML_STATUS_SUCCESS);
    CHECK(ggml_tallocr_alloc(&talloc, w.rel_bias) == GGML_STATUS_SUCCESS);

    const size_t dense  = measure(build_dense, w, "dense (db401488b3)");
    const size_t inputs = (size_t) N_KV * N_TOK * (sizeof(ggml_fp16_t) + sizeof(int32_t));  // mask + rel_pos
    std::printf("dense: %.2f gathered-bias copies of %.1f MiB at the peak, beside %.1f MiB of mask and rel_pos\n",
                (double) (dense - inputs) / BIAS_BYTES, BIAS_BYTES / MIB, inputs / MIB);
    // the gather and its contiguous copy are live together at least once
    CHECK(dense >= 2 * BIAS_BYTES);

    ggml_backend_buffer_free(ext);
    munmap(base, bytes);
    ggml_free(wctx);
    return g_fail == 0 ? 0 : 1;
}
```

2. `tests/CMakeLists.txt`, inside the `if (GGML_CPU AND NOT GGML_BACKEND_DL)` block that registers
   `test-inkling2-mix-repeat` (`:316-319`), after its `target_include_directories` line:

```cmake
        # llama.cpp-jhl5: Inkling's rel-bias attention at n_kv 1M, sized by gallocr; no compute, no device
        llama_build_and_test(test-inkling2-rel-attn-alloc.cpp LABEL hostonly LINK ggml)
```

**RED.** None. This is a measurement. The CHECK is a floor that holds on today's graph: the get_rows output and its
`cont` are live together.

**GREEN / verification (implementer, CPU-only):**

```bash
cd "$WT" && PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev test-inkling2-rel-attn-alloc
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^test-inkling2-rel-attn-alloc$' --output-on-failure -V | tee "$HOME/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/t30/t30a.txt"
# expect: "dense (db401488b3): compute buffer <N> MiB", one "node" line per >= 1 GiB tensor
#         (get_rows, cont, add, the two casts), "dense: <c> gathered-bias copies", "100% tests passed"
clang-format-19 --dry-run -Werror tests/test-inkling2-rel-attn-alloc.cpp
```

**Gotchas.**
- `ggml_gallocr_reserve_n_size` takes null buffer ids (that is what `ggml_gallocr_reserve` passes). It allocates
  nothing, so 150 GiB of "size" costs no memory. The `PROT_NONE` range is never touched; a test that wrote to a
  weight would SIGSEGV, which is the intended failure.
- `ggml_backend_cpu_buffer_type()` and `ggml_backend_cpu_buffer_from_ptr()` are in `ggml-backend.h`, not
  `ggml-cpu.h`. This test needs no CPU backend.
- The SYCL figure (three copies) came from the backend's own compute-buffer measure, not this allocator. The report
  states both and does not claim that one explains the other.

**Report (to the lead, and as a tracker comment on the 30a task):** the printed lines, verbatim, and the copy count.

**Commit:** `tests/test-inkling2-rel-attn-alloc.cpp tests/CMakeLists.txt`. Message:
`test: measure Inkling's rel-bias attention at n_kv 1M with gallocr (llama.cpp-jhl5)`.

---

### Task 30b-1: Retire the paged readers and every block-table / seq-lens binding of src[6..8] (SYCL)

**Track:** B. **Base:** `feat/inkling2` `db401488b3`. **Branch:** `task/inkling2-t30b1`. **Depends on:** nothing.
**Build target:** `./scripts/sycl-build.sh --dev ggml-sycl`.

**Why.** `src[7]` and `src[8]` will carry `q_pos` and `kv_pos` (30c). Today the SYCL backend reads them as a paged
block table and sequence lengths. No setter for those exists (`ggml_flash_attn_ext_set_paged` is gone from
`ggml.h`; only the unbuilt `tests/test-ggml-flash-attn-ext.cpp` calls it).
- `fattn.cpp:4033-4068`: `if (block_table && seq_lens_tensor)` turns on `use_paged_attn` with the positions as
  block indices.
- `fattn.cpp:4448`: `seq_lens_tensor->ne[0]` becomes the V2 sequence count.
- `ggml-sycl.cpp:80114-80118`, `:80137-80138`: graph replay compares `src[7]`/`src[8]` as block table and seq lens.
- `ggml-sycl.cpp:128616-128625`, `:130163-130176`: the persistent-TG paths name them `block_table`/`seq_lens`.
  They must keep refusing any `src[5..8]`.
- `fattn.cpp:2199-2220`: the D=512 and DPAS helper is named for "paged or multiseq" sources. It keeps declining
  `src[5..8]` and `op_params[5]`; only its name and its reason change.

**What changes.**
1. `fattn.cpp:2199-2220`. Replace the comment and the function with:

```cpp
// The D=512 routes and DPAS have no arm for a K/V row list (src[5], ggml_flash_attn_ext_rows), for Inkling's
// relative-position bias (src[6..8], ggml_flash_attn_ext_set_rel_bias) or for the paged layout (op_params[5],
// ggml_flash_attn_ext_set_paged_layout). All three decline through this one screen. src[5..8] presence is a fact of
// the graph's structure, fixed when the op is built.
static bool ggml_sycl_fattn_has_rows_rel_or_paged_sources(const ggml_tensor * dst) {
    for (int i = 5; i <= 8; ++i) {
        if (dst->src[i] != nullptr) {
            return true;
        }
    }
    return ((const int32_t *) dst->op_params)[5] != 0;
}
```

   Rename the three callers: `:2306` and `:2434` keep their bodies, and `:2594` keeps its reason text but changes it
   to `"K/V rows, rel bias or paged layout"`.
2. `fattn.cpp:4033-4068`. Replace the whole `// PagedAttention support` block, from the comment through the closing
   `}` of the `else`, with:

```cpp
    // No graph sets a block table or sequence lengths: src[6..8] carry Inkling's rel bias
    // (ggml_flash_attn_ext_set_rel_bias). The kernels' paged fields stay off; removing them is llama.cpp-<ticket P>.
    params.use_paged_attn     = false;
    params.block_size         = 16;
    params.max_blocks_per_seq = 0;
    params.block_table        = nullptr;
    params.seq_lens           = nullptr;
```

   `<ticket P>` is the id `task_create` returns for the follow-up in Gotchas. Write the id, not the angle brackets.
3. `fattn.cpp:4446-4448` (V2). Replace
   `// Get actual number of sequences from seq_lens tensor (already declared above)` and
   `const int actual_n_seqs = seq_lens_tensor ? (int) seq_lens_tensor->ne[0] : 1;` with
   `// One sequence per op: no graph carries sequence lengths (src[8] is the rel bias's cell positions).` and
   `const int actual_n_seqs = 1;`.
4. `fattn.cpp:4073-4096` (graph snapshot). Delete `snap.block_table = params.block_table;` and
   `snap.seq_lens = params.seq_lens;`. Then delete the `block_table` and `seq_lens` members of
   `struct fa_graph_ptr_snapshot` (`common.hpp:8478-8479`).
5. `ggml-sycl.cpp` `graph_fa_ptrs_match` (`:80081-80165`):
   - Delete the `block_table`/`seq_lens` locals (`:80117-80118`), `block_ptr`/`seq_ptr`, and their two comparisons.
   - In both `GGML_SYCL_DEBUG` lines, drop `block=%p seq=%p` and their arguments.
   - 30f adds the rel pointers here. This task only removes.
6. `ggml-sycl.cpp:128612-128625`. Replace the four locals `q_seq_ids`, `kv_seq_ids`, `block_table` and `seq_lens`
   with one name, and keep the refusal:

```cpp
                            // K/V rows (src[5]) and the rel bias (src[6..8]) have no persistent-TG arm
                            const bool    extra_srcs       = node->src[5] || node->src[6] || node->src[7] || node->src[8];
                            const int32_t use_paged_layout = ((int32_t *) node->op_params)[5];
                            if (!Q_fa || !K_fa || !V_fa || sinks || extra_srcs || use_paged_layout != 0) {
```

7. `ggml-sycl.cpp:130160-130176`, the same way:

```cpp
                    const bool    extra_srcs       = node->src[5] || node->src[6] || node->src[7] || node->src[8];
                    const int32_t use_paged_layout = ((int32_t *) node->op_params)[5];
                    if (sinks || extra_srcs || use_paged_layout != 0) {
                        GGML_LOG_ERROR("[PERSISTENT-TG] FLASH_ATTN unsupported extras: sinks=%p rows_or_rel=%d paged=%d\n",
                                       (const void *) sinks, (int) extra_srcs, (int) use_paged_layout);
                        return false;
                    }
```

8. `ggml-sycl.cpp:137269`. Change `//   src[5], src[6] (seq_ids) are activations.` to
   `//   src[5] (K/V rows) and src[6..8] (the rel bias table and positions) are activations.`
9. Delete `tests/test-ggml-flash-attn-ext.cpp`: `git rm tests/test-ggml-flash-attn-ext.cpp`. First check that
   `git grep -n test-ggml-flash-attn-ext -- ':!artifacts' ':!docs'` prints nothing.
10. `tests/test-sycl-fattn-dpas-source.py:248`. The needle becomes
    `("decline K/V rows, rel bias and paged sources", "ggml_sycl_fattn_has_rows_rel_or_paged_sources(dst)")`.
11. `docs/merge/upstream-694ec2354-merge-notes.md:43` names the old helper. Add after that line:
    `(Renamed ggml_sycl_fattn_has_rows_rel_or_paged_sources by llama.cpp-54kg, 2026-11-30.)`

**RED.** Write the contract first and run it on the base tree: P1, P2, P3 and P4 fail.
New `tests/test-sycl-fattn-src-slots-source.py`:

```python
"""Source contract: FlashAttention's src[5..8] are K/V rows (src[5]) and Inkling's rel bias (src[6..8]).

Host-only: reads sources, builds nothing, loads no model and touches no device.

Before Inkling Task 30b (llama.cpp-54kg, llama.cpp-qb76) the SYCL backend read src[7] as a paged block table and src[8] as sequence lengths
(fattn.cpp:4035-4050, :4448) although ggml.h has no setter for them. Task 30 puts the rel bias table, the query
positions and the cell positions in src[6], src[7], src[8] (ggml_flash_attn_ext_set_rel_bias): a reader that still
took them for a block table would run the paged kernels with positions as block indices.

  P1. no name of a block table or of sequence lengths is bound to src[5..8] in fattn.cpp or ggml-sycl.cpp;
  P2. the FA graph snapshot and graph_fa_ptrs_match carry no block table and no sequence lengths;
  P3. the unbuilt tests/test-ggml-flash-attn-ext.cpp is gone and nothing in the tree calls a seq-id or paged setter;
  P4. the two D=512 routes and DPAS decline through one screen, which tests src[5..8] and op_params[5].
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYCL_DIR = ROOT / "ggml/src/ggml-sycl"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def body(text: str, signature: str) -> str:
    start = text.find(signature)
    if start < 0:
        return ""
    i = text.find("{", start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return ""


FATTN = strip_comments((SYCL_DIR / "fattn.cpp").read_text())
SYCL = strip_comments((SYCL_DIR / "ggml-sycl.cpp").read_text())
COMMON = strip_comments((SYCL_DIR / "common.hpp").read_text())

PAGED_BINDING = re.compile(r"\b(block_table\w*|seq_lens\w*)\s*=\s*[^;]*->src\[[5-8]\]")
SNAP_SIG = "struct fa_graph_ptr_snapshot {"
MATCH_SIG = "static bool graph_fa_ptrs_match("
HELPER = "ggml_sycl_fattn_has_rows_rel_or_paged_sources"
HELPER_CALLERS = (
    "bool ggml_sycl_fattn_d512_onednn_admissible(",
    "bool ggml_sycl_fattn_d512_tile_admissible(",
    "bool ggml_sycl_fattn_dpas_supported(",
)
DEAD_SETTERS = re.compile(r"\bggml_flash_attn_ext_set_(seq_ids|paged)\s*\(")


def no_paged_binding(*texts: str) -> bool:
    return not any(PAGED_BINDING.search(t) for t in texts)


def snapshot_has_no_paged(common: str, sycl: str) -> bool:
    snap, match = body(common, SNAP_SIG), body(sycl, MATCH_SIG)
    return bool(snap) and bool(match) and not re.search(r"\b(block_table|seq_lens)\b", snap + match)


def tree_calls_no_dead_setter() -> bool:
    for top in ("src", "ggml", "tests", "tools", "common", "examples"):
        for dirpath, _, files in os.walk(ROOT / top):
            for name in files:
                if name.endswith((".c", ".cpp", ".h", ".hpp", ".cu", ".m")):
                    text = (Path(dirpath) / name).read_text(errors="ignore")
                    if DEAD_SETTERS.search(text):
                        return False
    return True


def one_screen(fattn: str) -> bool:
    helper = body(fattn, "static bool " + HELPER + "(")
    if not helper or "->src[i]" not in helper or "op_params)[5]" not in helper:
        return False
    if not re.search(r"for\s*\(\s*int\s+i\s*=\s*5\s*;\s*i\s*<=\s*8\s*;", helper):
        return False
    return all(HELPER + "(dst)" in body(fattn, sig) for sig in HELPER_CALLERS) and \
        "has_paged_or_multiseq_sources" not in fattn


def test_sources_are_found():
    assert body(COMMON, SNAP_SIG), "struct fa_graph_ptr_snapshot not found in common.hpp"
    assert body(SYCL, MATCH_SIG), "graph_fa_ptrs_match() not found in ggml-sycl.cpp"
    for sig in HELPER_CALLERS:
        assert body(FATTN, sig), f"{sig} not found in fattn.cpp: its signature moved"


def test_p1_no_paged_binding():
    assert no_paged_binding(FATTN, SYCL), "a block table or sequence lengths is still read from src[5..8]"


def test_p2_snapshot_has_no_paged():
    assert snapshot_has_no_paged(COMMON, SYCL)


def test_p3_dead_setters_gone():
    assert not (ROOT / "tests/test-ggml-flash-attn-ext.cpp").exists()
    assert tree_calls_no_dead_setter()


def test_p4_one_screen():
    assert one_screen(FATTN)


def test_mutant_p1():
    assert not no_paged_binding(FATTN + " const ggml_tensor * block_table = dst->src[7]; ", SYCL)
    assert not no_paged_binding(FATTN, SYCL + " const ggml_tensor * seq_lens = node->src[8]; ")


def test_mutant_p2():
    m = COMMON.replace(SNAP_SIG, SNAP_SIG + " const void * block_table = nullptr;", 1)
    assert not snapshot_has_no_paged(m, SYCL)


def test_mutant_p4():
    m, n = re.subn(re.escape(HELPER + "(dst)"), "false", FATTN, count=1)
    assert n == 1 and not one_screen(m)
    m, n = re.subn(r"i\s*<=\s*8", "i <= 5", FATTN, count=1)
    assert n == 1 and not one_screen(m)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
```

Register it in `tests/CMakeLists.txt`, directly after the `test-sycl-fattn-buffer-owner-source` block (`:6008`):

```cmake
# Inkling Task 30b (llama.cpp-54kg): FlashAttention's src[5..8] are K/V rows and Inkling's rel bias. No SYCL reader takes them for a
# block table or sequence lengths, and one screen declines them on the D=512 and DPAS routes. Text only.
if (Python3_Interpreter_FOUND)
    llama_test_pytest(${Python3_EXECUTABLE}
        NAME test-sycl-fattn-src-slots-source
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-sycl-fattn-src-slots-source.py
        LABEL "sycl;python;source-assert"
        TIMEOUT 120)
endif()
```

**Verification (implementer):**

```bash
cd "$WT"
~/miniconda3/bin/python3 -m pytest -q tests/test-sycl-fattn-src-slots-source.py   # RED on the base: P1-P4 fail; test_mutant_p4 fails too (its anchors do not exist yet); the P1/P2 mutants pass
# ... edits ...
~/miniconda3/bin/python3 -m pytest -q tests/test-sycl-fattn-src-slots-source.py   # 8 passed
~/miniconda3/bin/python3 -m pytest -q tests/test-sycl-fattn-dpas-source.py        # all passed
PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev ggml-sycl           # builds; no new warning in fattn.cpp
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^(test-sycl-fattn-src-slots-source|test-sycl-fattn-dpas-source|test-sycl-fattn-buffer-owner-source)$' --output-on-failure   # 3/3
cat ggml/src/ggml-sycl/fattn.cpp | grep -n -E 'src\[7\]|src\[8\]'          # nothing left outside the helper loop
clang-format-19 --dry-run -Werror ggml/src/ggml-sycl/fattn.cpp 2>&1 | grep -c 'fattn.cpp:' # compare with the base count; only drift you did not write
```

**Gotchas.**
- `params.seq_lens` / `params.block_table` are still read by kernels and by `can_use_esimd_batched_pp`
  (`fattn.cpp:2930`) and `can_use_xmx_v1_runtime` (`:2995-2999`). They stay, always null.
  - Create the follow-up with `task_create`, title "SYCL FA: remove fattn_params' paged, seq-id and multi-token
    fields; no writer since t30b". Cite its id in step 2's comment.
- `ggml_flash_attn_ext_set_paged_layout` (`ggml.h:2358`, `ggml.c:5587`) stays: it is public API with no caller, and
  `op_params[5]` keeps meaning "paged layout". Removing it is the same follow-up.
- `struct ggml_sycl_fa_graph_snapshot` (`common.hpp:104-115`) also has `block_table`/`seq_lens` members. It reads no
  src and has no user. Leave it and name it in the follow-up.
- `clang-format-19 -i` is forbidden. The `--dry-run` count on `fattn.cpp` is not zero on the base; compare counts,
  and fix only your own lines.

**Lead GPU step (after merge, with 30b-2 if they land together):** the Mistral B70 and GPT-OSS B50 gates from
CLAUDE.md, once each. These are the FA entry's first consumers.

**Commit:** `ggml/src/ggml-sycl/fattn.cpp ggml/src/ggml-sycl/common.hpp ggml/src/ggml-sycl/ggml-sycl.cpp
tests/test-sycl-fattn-src-slots-source.py tests/test-sycl-fattn-dpas-source.py tests/CMakeLists.txt
tests/test-ggml-flash-attn-ext.cpp docs/merge/upstream-694ec2354-merge-notes.md`. Message:
`sycl: src[6..8] of FLASH_ATTN_EXT are no longer read as a block table or sequence lengths (llama.cpp-54kg)`.

---

### Task 30b-2: Retire the sequence-id path and its buffer group (SYCL)

**Track:** B. **Base:** `feat/inkling2` after 30b-1 merged. **Branch:** `task/inkling2-t30b2`.
**Depends on:** 30b-1. **Build target:** `./scripts/sycl-build.sh --dev ggml-sycl`.

**Why.** `fattn.cpp:3724-3725` binds `src[5]` to `q_seq_ids` and `src[6]` to `kv_seq_ids`, and `:3910-4031` stages
them into a device buffer group. The block needs both srcs, and `src[5]` is declined at `:2713-2718`, so it never runs.
`src[6]` becomes the rel table in 30c: a reader that names it `kv_seq_ids` is a trap for the next change.

The path has more parts that go with it:
- the context-owned buffer group `fattn_seq_id_buffers` (`common.hpp:6774-6787`);
- its alloc, free and reserve (`fattn.cpp:762`, `:872-940`, `:1080`) and three test hooks (`:1105-1107`,
  `:1113-1124`, `:1143-1152`);
- the host thread-locals behind `ggml_backend_sycl_set_seq_ids_host` / `ggml_backend_sycl_clear_seq_ids_host`
  (`ggml-sycl.h:1044-1050`), which have no caller in `src/`, `tools/` or `common/`;
- the getters `ggml_sycl_get_seq_ids_host_q/_kv` (`common.hpp:349-350`).

**What changes.**
1. `fattn.cpp`. Delete `g_seq_id_buffer_allocs` (`:762`), `ggml_sycl_fattn_seq_ids_alloc`, `_free_all` and
   `_reserve` (`:872-940`), the call `ggml_sycl_fattn_seq_ids_free_all(ctx.fattn_buffers.seq_ids);` in
   `ggml_sycl_fattn_release_context_buffers` (`:1080`), and the hooks `ggml_sycl_test_seq_id_buffer_allocs`,
   `ggml_sycl_test_seq_id_buffers_touch` and `ggml_sycl_test_seq_id_buffer_ids`.
2. `fattn.cpp:3724-3725`. Delete the `q_seq_ids` / `kv_seq_ids` locals.
3. `fattn.cpp:3910-4031`. Replace the whole sequence-id block (from its first comment to the end of the `else` that
   sets `params.kv_seq_ids = nullptr;`) with:

```cpp
    // One sequence per op: the kernels' multi-sequence fields stay off (removing them is llama.cpp-<ticket P>).
    params.n_seqs         = 0;
    params.seq_q_offsets  = nullptr;
    params.seq_kv_offsets = nullptr;
    params.q_seq_ids      = nullptr;
    params.kv_seq_ids     = nullptr;
```

   `<ticket P>` is 30b-1's follow-up id.
4. `compute_sequence_boundaries_from_ids` (`fattn.cpp:2094`). Delete it if, after step 3,
   `cat ggml/src/ggml-sycl/fattn.cpp | grep -c compute_sequence_boundaries_from_ids` prints `1`. If another caller
   is left, keep it and say so in the report.
5. `common.hpp`. Delete `struct fattn_seq_id_buffers` (`:6773-6787`, with its comment) and the member
   `fattn_seq_id_buffers seq_ids;` of `fattn_context_buffers`. Delete the getters and their comment (`:348-350`).
6. `ggml/include/ggml-sycl.h:1044-1050` and their definitions in `ggml-sycl.cpp` (near `:139113`; find
   `ggml_backend_sycl_set_seq_ids_host` with `cat ... | grep -n`). Delete both functions, the thread-local storage
   they write, and the two getter definitions.
   - Before deleting, `git grep -n -E 'ggml_backend_sycl_(set|clear)_seq_ids_host|ggml_sycl_get_seq_ids_host' --
     ':!artifacts' ':!docs'` must list only these definitions and declarations. If anything else calls them, stop and
     report it.
7. `tests/test-fattn-thread-local.cpp`. Delete the three `ggml_sycl_test_seq_id_*` externs (`:39-41`) and the
   `"seq-id buffers"` row of `BUFFER_GROUPS` (`:63-64`). Fix any comment that counts groups.
8. `tests/test-sycl-fattn-buffer-owner-source.py` (two groups now: `v2_auto`, `operand_stage`). Edit by name:
   - the docstring's group list and C8's "the sequence ids";
   - delete `SEQ_IDS_SIG`, `SEQ_IDS_RESERVE_SIG`, `SEQ_IDS_FREE_SIG` and `SEQ_ID_OWNERS`, and their entries in the
     reserve/free/caller tuples (`:115-175`);
   - `context_declares_groups` drops `"fattn_seq_id_buffers seq_ids;"`; `owners_held_by_value` drops `seq_ids`;
   - `users_reach_the_context` checks `("operand_stage", "v2_auto")`;
   - every `test_mutant_*` that edits a seq-id name goes; each remaining claim keeps its mutant.
9. `tests/test-sycl-fattn-src-slots-source.py` gains P5 and its mutant:

```python
SEQ_BINDING = re.compile(r"\b(q_seq_ids|kv_seq_ids)\w*\s*=\s*[^;]*->src\[[5-8]\]")


def no_seq_binding(*texts: str) -> bool:
    return not any(SEQ_BINDING.search(t) for t in texts)


def test_p5_no_seq_id_binding():
    """P5. no sequence-id name is bound to src[5..8], and the seq-id buffer group is gone."""
    assert no_seq_binding(FATTN, SYCL)
    assert "fattn_seq_id_buffers" not in COMMON and "ggml_sycl_fattn_seq_ids_" not in FATTN


def test_mutant_p5():
    assert not no_seq_binding(FATTN + " const ggml_tensor * kv_seq_ids = dst->src[6]; ", SYCL)
```

**RED.** Add P5 first: it fails on the 30b-1 tree.

**Verification (implementer):**

```bash
cd "$WT"
~/miniconda3/bin/python3 -m pytest -q tests/test-sycl-fattn-src-slots-source.py      # RED: P5 fails; then 10 passed
~/miniconda3/bin/python3 -m pytest -q tests/test-sycl-fattn-buffer-owner-source.py   # all passed
PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev ggml-sycl test-fattn-thread-local   # both build
git grep -n -E 'seq_ids_host|fattn_seq_id_buffers|ggml_sycl_test_seq_id' -- ':!artifacts' ':!docs'   # nothing
```

**Gotchas.**
- `test-fattn-thread-local` is labelled `cache` (it allocates on a real queue): build it, never run it.
- `fattn_params::q_seq_ids` and the related fields stay (step 3 sets them). The ESIMD kernel's sequence-id skip
  (`fattn-esimd-f16.hpp:343-348`) then never fires. That is the follow-up's job.
- Removing a `GGML_BACKEND_API` function changes the SYCL backend's exported symbols. `scripts/check-apiabi-compat.sh`
  exists; run it if the lead's merge gate runs it. Report its output.

**Lead GPU step:**
`ONEAPI_DEVICE_SELECTOR=level_zero:1 ctest --test-dir build -R '^test-fattn-thread-local$' --output-on-failure`,
once (expect `1/1 Test #...: test-fattn-thread-local ... Passed`). Then the Mistral B70 and GPT-OSS B50 gates, once
each, on the merged 30b-1 + 30b-2 tree.

**Commit:** `ggml/src/ggml-sycl/fattn.cpp ggml/src/ggml-sycl/common.hpp ggml/src/ggml-sycl/ggml-sycl.cpp
ggml/include/ggml-sycl.h tests/test-fattn-thread-local.cpp tests/test-sycl-fattn-buffer-owner-source.py
tests/test-sycl-fattn-src-slots-source.py`. Message:
`sycl: retire the FA sequence-id path and its buffer group; src[6] is the rel bias table (llama.cpp-qb76)`.

---

### Task 30c: `ggml_flash_attn_ext_set_rel_bias` — the API and its shape asserts (ggml core)

**Track:** A. **Base:** `feat/inkling2` `db401488b3`. **Branch:** `task/inkling2-t30c`. **Depends on:** nothing.
**Build target:** `./scripts/sycl-build.sh --dev test-flash-attn-rel-bias`.

**Why.** The owner's API (design, Lead decisions): three tensors in `src[6..8]`, checked at graph-build time so that
no backend sees a malformed one. `ggml_flash_attn_ext_has_rel_bias` is the one predicate every backend's
`supports_op` uses (30d, 30f). It sits next to `ggml_flash_attn_ext_get_prec` in the public header: every backend
includes `ggml.h`, and four of them do not include `ggml-impl.h` (vulkan, metal-device, spacemit ime, sycl fattn).

**What changes.**
1. `ggml/include/ggml.h`, after `ggml_flash_attn_ext_add_sinks` (`:2354-2356`):

```c
    // Inkling's relative-position bias, added inside the op to every score that the mask does not set to -INF:
    //   score += table[b, h, iq1, iq3],  d = q_pos[iq1, iq3] - kv_pos[ik1, iq3] (int64),
    //   b = (kv_pos >= 0 && 0 <= d < n_bucket - 1) ? d : n_bucket - 1    (an empty cell has kv_pos < 0)
    // after the KQ scale and the softcap, before slope*mask.
    //   table : F32 [n_bucket, n_head, n_q, ne3], contiguous (n_head = q->ne[2], n_q = q->ne[1], ne3 = q->ne[3])
    //   q_pos : I32 [n_q, ne3], contiguous
    //   kv_pos: I32 [n_kv, ne3], contiguous (n_kv = k->ne[1])
    // Not with ggml_flash_attn_ext_rows. Uses src[6], src[7], src[8].
    GGML_API void ggml_flash_attn_ext_set_rel_bias(
            struct ggml_tensor * a,
            struct ggml_tensor * table,
            struct ggml_tensor * q_pos,
            struct ggml_tensor * kv_pos);

    // true for a FLASH_ATTN_EXT op that carries a rel bias; false for any other op
    GGML_API bool ggml_flash_attn_ext_has_rel_bias(
            const struct ggml_tensor * a);
```

2. `ggml/src/ggml.c`, after `ggml_flash_attn_ext_add_sinks` (`:5570-5584`):

```c
void ggml_flash_attn_ext_set_rel_bias(
        struct ggml_tensor * a,
        struct ggml_tensor * table,
        struct ggml_tensor * q_pos,
        struct ggml_tensor * kv_pos) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(table != NULL && q_pos != NULL && kv_pos != NULL);
    GGML_ASSERT(a->src[5] == NULL && "flash_attn_ext: a rel bias cannot be combined with kv_rows");
    GGML_ASSERT(a->src[6] == NULL && a->src[7] == NULL && a->src[8] == NULL);

    const struct ggml_tensor * q = a->src[0];
    const struct ggml_tensor * k = a->src[1];

    GGML_ASSERT(table->type == GGML_TYPE_F32 && ggml_is_contiguous(table));
    GGML_ASSERT(table->ne[0] >= 1 && table->ne[0] <= INT32_MAX);
    GGML_ASSERT(table->ne[1] == q->ne[2] && table->ne[2] == q->ne[1] && table->ne[3] == q->ne[3]);

    GGML_ASSERT(q_pos->type == GGML_TYPE_I32 && ggml_is_contiguous(q_pos));
    GGML_ASSERT(q_pos->ne[0] == q->ne[1] && q_pos->ne[1] == q->ne[3] && q_pos->ne[2] == 1 && q_pos->ne[3] == 1);

    GGML_ASSERT(kv_pos->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_pos));
    GGML_ASSERT(kv_pos->ne[0] == k->ne[1] && kv_pos->ne[1] == q->ne[3] && kv_pos->ne[2] == 1 && kv_pos->ne[3] == 1);

    a->src[6] = table;
    a->src[7] = q_pos;
    a->src[8] = kv_pos;
}

bool ggml_flash_attn_ext_has_rel_bias(
        const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL;
}
```

3. `ggml/src/ggml-cpu/ops.cpp`, in `ggml_compute_forward_flash_attn_ext_f16` (`:9569`), as the first statement
   after the `GGML_TENSOR_LOCALS` lines. This makes the CPU refuse loudly until its arm lands:

```cpp
    GGML_ASSERT(dst->src[6] == nullptr && "flash_attn_ext: the CPU rel-bias arm lands in llama.cpp-x9fc");
```

4. New `tests/test-flash-attn-rel-bias.cpp` (30d extends it):

```cpp
// ggml_flash_attn_ext_set_rel_bias: the API (llama.cpp-39ed) and, from t30d, the CPU kernel against the dense
// construction Inkling used before (a per-head F32 mask from a gathered table, softmax outside FA).
// CPU only: no device is enumerated.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sys/wait.h>
#include <unistd.h>

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

struct rel_shape {
    int64_t D, n_q, n_head, n_head_kv, n_kv, ne3, n_bucket;
};

struct fa_tensors {
    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_tensor * mask;
    ggml_tensor * out;
    ggml_tensor * table;
    ggml_tensor * q_pos;
    ggml_tensor * kv_pos;
};

static fa_tensors make_fa(ggml_context * ctx, const rel_shape & s) {
    fa_tensors t;
    t.q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.D, s.n_q, s.n_head, s.ne3);
    t.k      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
    t.v      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
    t.mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s.n_kv, s.n_q, 1, s.ne3);
    t.out    = ggml_flash_attn_ext(ctx, t.q, t.k, t.v, t.mask, 1.0f / std::sqrt((float) s.D), 0.0f, 0.0f);
    t.table  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.n_bucket, s.n_head, s.n_q, s.ne3);
    t.q_pos  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_q, s.ne3);
    t.kv_pos = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_kv, s.ne3);
    return t;
}

static ggml_context * meta_ctx() {
    const ggml_init_params ip = { ggml_tensor_overhead() * 32, nullptr, true };
    return ggml_init(ip);
}

static const rel_shape SMALL = { 128, 7, 24, 8, 1536, 2, 1025 };

// Runs fn in a child process; true when the child died of SIGABRT (a GGML_ASSERT).
static bool aborts(const std::function<void(ggml_context *, fa_tensors &)> & fn) {
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        setenv("GGML_NO_BACKTRACE", "1", 1);
        if (std::freopen("/dev/null", "w", stderr) == nullptr) {
            _exit(3);
        }
        ggml_context * ctx = meta_ctx();
        fa_tensors     t   = make_fa(ctx, SMALL);
        fn(ctx, t);
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static void test_api() {
    ggml_context * ctx = meta_ctx();
    fa_tensors     t   = make_fa(ctx, SMALL);
    CHECK(!ggml_flash_attn_ext_has_rel_bias(t.out));
    ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, t.kv_pos);
    CHECK(t.out->src[6] == t.table && t.out->src[7] == t.q_pos && t.out->src[8] == t.kv_pos);
    CHECK(ggml_flash_attn_ext_has_rel_bias(t.out));
    CHECK(!ggml_flash_attn_ext_has_rel_bias(ggml_add(ctx, t.q, t.q)));
    ggml_free(ctx);

    using T = fa_tensors;
    // the control: the same call in a child does not abort
    CHECK(!aborts([](ggml_context *, T & t) { ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, t.kv_pos); }));
    // each shape or type mismatch aborts
    CHECK(aborts([](ggml_context * c, T & t) {
        ggml_flash_attn_ext_set_rel_bias(t.out, ggml_new_tensor_4d(c, GGML_TYPE_F16, 1025, 24, 7, 2), t.q_pos, t.kv_pos);
    }));
    CHECK(aborts([](ggml_context * c, T & t) {
        ggml_flash_attn_ext_set_rel_bias(t.out, ggml_new_tensor_4d(c, GGML_TYPE_F32, 1025, 8, 7, 2), t.q_pos, t.kv_pos);
    }));
    CHECK(aborts([](ggml_context * c, T & t) {  // not contiguous
        ggml_tensor * tt = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1025, 7, 24, 2);
        ggml_flash_attn_ext_set_rel_bias(t.out, ggml_permute(c, tt, 0, 2, 1, 3), t.q_pos, t.kv_pos);
    }));
    CHECK(aborts([](ggml_context * c, T & t) {
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, ggml_new_tensor_2d(c, GGML_TYPE_I32, 8, 2), t.kv_pos);
    }));
    CHECK(aborts([](ggml_context * c, T & t) {
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, ggml_new_tensor_2d(c, GGML_TYPE_I32, 1535, 2));
    }));
    CHECK(aborts([](ggml_context * c, T & t) {
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, ggml_new_tensor_2d(c, GGML_TYPE_F32, 1536, 2));
    }));
    CHECK(aborts([](ggml_context *, T & t) {  // twice
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, t.kv_pos);
        ggml_flash_attn_ext_set_rel_bias(t.out, t.table, t.q_pos, t.kv_pos);
    }));
    CHECK(aborts([](ggml_context * c, T & t) {  // not a FLASH_ATTN_EXT
        ggml_flash_attn_ext_set_rel_bias(ggml_add(c, t.q, t.q), t.table, t.q_pos, t.kv_pos);
    }));
    CHECK(aborts([](ggml_context * c, T & t) {  // with kv_rows
        ggml_tensor * k1   = ggml_new_tensor_4d(c, GGML_TYPE_F16, 128, 1536, 8, 1);
        ggml_tensor * rows = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1536, 2);
        ggml_tensor * fa   = ggml_flash_attn_ext_rows(c, t.q, k1, k1, t.mask, rows, 1.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_rel_bias(fa, t.table, t.q_pos, t.kv_pos);
    }));
}

int main() {
    test_api();
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
```

5. `tests/CMakeLists.txt`, in the same `if (GGML_CPU AND NOT GGML_BACKEND_DL)` block as 30a, after 30a's line (if 30a
   has not merged, after `test-inkling2-mix-repeat`'s `target_include_directories`):

```cmake
        # llama.cpp-39ed/t30d: ggml_flash_attn_ext_set_rel_bias, its asserts and the CPU kernel; no device
        llama_build_and_test(test-flash-attn-rel-bias.cpp LABEL hostonly LINK ggml)
```

**RED.** The test does not compile against the base tree (`ggml_flash_attn_ext_set_rel_bias` is undeclared). The
build of the target with only the test and its registration staged fails with that error. Record it.

**GREEN / verification (implementer):**

```bash
cd "$WT" && PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev test-flash-attn-rel-bias
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^test-flash-attn-rel-bias$' --output-on-failure    # 1/1 Passed; stdout "PASS"
clang-format-19 --dry-run -Werror tests/test-flash-attn-rel-bias.cpp
```

**Gotchas.**
- `ggml_flash_attn_ext_rows` asserts `k->ne[3] == 1` and `kv_rows->ne[1] == q->ne[3]`. The kv_rows death case builds
  its own `k1` for that reason. It dies in `set_rel_bias`'s `src[5]` assert, not earlier.
- Each death case runs in a forked child with `GGML_NO_BACKTRACE=1`; without it, `ggml_abort` may try to attach a
  debugger. The control case (no abort) proves the harness can tell the two apart.
- The `ops.cpp` assert is deliberate: between 30c and 30d a rel op on the CPU fails loudly instead of silently
  dropping the bias. 30d removes it. Nothing builds a rel op before 30i.
- `GGML_MAX_SRC` stays 10 (`ggml.h:64`): `src[9]` is still free. No RPC wire change.

**Commit:** `ggml/include/ggml.h ggml/src/ggml.c ggml/src/ggml-cpu/ops.cpp tests/test-flash-attn-rel-bias.cpp
tests/CMakeLists.txt`. Message:
`ggml: ggml_flash_attn_ext_set_rel_bias puts Inkling's rel bias in src[6..8] with shape asserts (llama.cpp-39ed)`.

---

### Task 30d: The CPU arm, and every other backend declines a rel op

**Track:** A. **Base:** `feat/inkling2` after 30c merged. **Branch:** `task/inkling2-t30d`. **Depends on:** 30c.
**Build target:** `./scripts/sycl-build.sh --dev test-flash-attn-rel-bias`.

**Why.**
- The CPU is the oracle for every SYCL arm, and it is a production path: at 1M, host-demoted full-attention layers
  run their attention on the CPU.
- Three CPU paths reach one op:
  - one_chunk (`ops.cpp:8965`);
  - the split-KV decode, which calls one_chunk with partials (`:9622`, for `neq1 == 1 && neq3 == 1 && nek1 >= 512`);
  - tiled (`:9201`, for `neq1 >= Q_TILE_SZ`).
- Every other backend would ignore `src[6..8]` and return wrong scores. Each declines.

**What changes.**
1. `ops.cpp`, a helper above `ggml_compute_forward_flash_attn_ext_f16_one_chunk` (`:8965`):

```cpp
// The column of the rel bias table (ggml_flash_attn_ext_set_rel_bias) that the distance q_pos - kv_pos selects: the
// distance when it lies in [0, n_bucket - 1), else the last column. An empty cell (kv_pos < 0) takes the last column.
static inline int64_t ggml_fa_rel_bucket(int32_t q_pos, int32_t kv_pos, int64_t n_bucket) {
    const int64_t d = (int64_t) q_pos - (int64_t) kv_pos;
    return kv_pos >= 0 && d >= 0 && d < n_bucket - 1 ? d : n_bucket - 1;
}
```

2. one_chunk. After `const ggml_tensor * kv_rows = dst->src[5];` (`:8977`):

```cpp
    const ggml_tensor * rel_table  = dst->src[6];
    const ggml_tensor * rel_q_pos  = dst->src[7];
    const ggml_tensor * rel_kv_pos = dst->src[8];
    GGML_ASSERT(rel_table == nullptr || kv_rows == nullptr);
```

   In the `ir` loop, after the `mp` line (`:9068`):

```cpp
        // the rel bias row of this query and head, the query's position and the cells' positions
        const float *   rel_row = rel_table ?
                                      (const float *) ((const char *) rel_table->data + iq1*rel_table->nb[2] +
                                                       iq2*rel_table->nb[1] + iq3*rel_table->nb[3]) :
                                      nullptr;
        const int32_t   rel_qp  = rel_table ?
                                      *(const int32_t *) ((const char *) rel_q_pos->data + iq1*rel_q_pos->nb[0] +
                                                          iq3*rel_q_pos->nb[1]) :
                                      0;
        const int32_t * rel_kvp = rel_table ? (const int32_t *) ((const char *) rel_kv_pos->data + iq3*rel_kv_pos->nb[1]) : nullptr;
        const int64_t   rel_nb  = rel_table ? rel_table->ne[0] : 0;
```

   In the `ic` loop, between the softcap (`:9121-9123`) and `s += mv; // apply mask` (`:9125`):

```cpp
            if (rel_row) {
                s += rel_row[ggml_fa_rel_bucket(rel_qp, rel_kvp[ic], rel_nb)];  // rel bias, before the mask
            }
```

3. tiled. After `const int64_t n_kv_cols = ...` (`:9280`):

```cpp
    const ggml_tensor * rel_table  = dst->src[6];
    const ggml_tensor * rel_q_pos  = dst->src[7];
    const ggml_tensor * rel_kv_pos = dst->src[8];
    GGML_ASSERT(rel_table == nullptr || kv_rows == nullptr);
```

   Between the "Set padded KQ entries to -inf" block (`:9403-9409`) and `if (mask) { ggml_vec_add_f32(...) }`
   (`:9411-9413`):

```cpp
            // rel bias, before the mask: the tile's rows are queries iq1 .. iq1 + tile_rows - 1 of head iq2
            if (rel_table) {
                const int32_t * kvp = (const int32_t *) ((const char *) rel_kv_pos->data + iq3*rel_kv_pos->nb[1]);
                for (int tq = 0; tq < tile_rows; tq++) {
                    const float * row = (const float *) ((const char *) rel_table->data + (iq1 + tq)*rel_table->nb[2] +
                                                         iq2*rel_table->nb[1] + iq3*rel_table->nb[3]);
                    const int32_t qp  = *(const int32_t *) ((const char *) rel_q_pos->data + (iq1 + tq)*rel_q_pos->nb[0] +
                                                            iq3*rel_q_pos->nb[1]);
                    for (int tk = 0; tk < kv_tile; tk++) {
                        KQ[tq*KV_TILE_SZ + tk] += row[ggml_fa_rel_bucket(qp, kvp[ic + tk], rel_table->ne[0])];
                    }
                }
            }
```

4. Remove 30c's `GGML_ASSERT(dst->src[6] == nullptr ...)` from `ggml_compute_forward_flash_attn_ext_f16`.
5. Declines. Each site below sits in its backend's `supports_op` for `GGML_OP_FLASH_ATTN_EXT`; add exactly this test:
   - `ggml-cann/ggml-cann.cpp:2680`: after the `src[5]` check, `if (ggml_flash_attn_ext_has_rel_bias(op)) { return false; }`
   - `ggml-cuda/ggml-cuda.cu:6812-6813`:
     `return !ggml_flash_attn_ext_has_rel_bias(op) && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);`
   - `ggml-et/ggml-et.cpp:1276-1279`: add `!ggml_flash_attn_ext_has_rel_bias(op) &&` as the first term of the `if`.
   - `ggml-metal/ggml-metal-device.m:1746`: first statement of the case,
     `if (ggml_flash_attn_ext_has_rel_bias(op)) { return false; }`
   - `ggml-opencl/ggml-opencl.cpp:12428`, `ggml-vulkan/ggml-vulkan.cpp:16773`, `ggml-webgpu/ggml-webgpu.cpp:5079`:
     after each one's `src[5]` check, the same `if`.
   - `ggml-openvino/ggml-openvino.cpp:1892`: first statement of the case block,
     `if (ggml_flash_attn_ext_has_rel_bias(op)) { return {false, "FLASH_ATTN_EXT with a rel bias (ggml_flash_attn_ext_set_rel_bias) is not supported"}; }`.
     `is_op_supported_case` returns the aggregate `ggml_openvino_op_support`, not bool, so a bare `return false;` does
     not compile. This was corrected 2026-11-30 after the 30d spec review. OpenVINO is not built on this host.
   - `ggml-zdnn/ggml-zdnn.cpp:162-163`:
     `return !ggml_flash_attn_ext_has_rel_bias(op) && ggml_zdnn_supports_flash_attn_ext(ctx_dev, op);`
   - `ggml-hexagon/ggml-hexagon.cpp:3122` (`ggml_backend_hexagon_device_supports_op`): after the `opt_opfilter`
     check, `if (ggml_flash_attn_ext_has_rel_bias(op)) { return false; }`
   - `ggml-cpu/spacemit/ime.cpp:1049-1052` (a compute override; `false` hands the op to the generic CPU path):
     `if (op->src[5] != nullptr || ggml_flash_attn_ext_has_rel_bias(op)) { return false; }`
   - `ggml-backend-meta.cpp:834` (`handle_flash_attn_ext`). After the mirrored early return (the head-split branch
     would split `src[0]` by heads and leave the table whole):
     `GGML_ASSERT(!ggml_flash_attn_ext_has_rel_bias(tensor) && "meta backend: a head-split FLASH_ATTN_EXT with a rel bias is not supported");`
6. New `tests/test-flash-attn-rel-bias-decline-source.py`. A text contract, because none of those backends is
   compiled in this build:

   The committed `tests/test-flash-attn-rel-bias-decline-source.py` is the contract; this plan no longer carries a
   copy of it (the 30d reviews grew it past the first draft). What it checks:
   - `SITES` maps each backend file to the text that opens its FLASH_ATTN_EXT support decision. Within `WINDOW`
     (700) characters after it, the call `ggml_flash_attn_ext_has_rel_bias(op)` must appear in a declining form:
     `if (CALL)`, the IME override's `|| CALL)`, or `!CALL &&` in a support expression (CUDA, ET, WebGPU, zDNN).
   - `RETURN_FORMS`: a site whose function does not return bool must decline with that function's type. Today
     that is OpenVINO only (`return {false, "`, since `ggml_openvino_op_support` has no bool constructor).
   - Six tests: `test_every_site_declines`, `test_decline_returns_the_functions_type`,
     `test_meta_backend_refuses_a_head_split`, and three mutants, `test_mutant_one_site` (the call replaced by
     `false`), `test_mutant_inverted_polarity` (every site's call negated) and `test_mutant_bare_return_false`
     (OpenVINO's aggregate return replaced by `return false;`).

   Register it next to 30b-1's contract block in `tests/CMakeLists.txt`, with `NAME test-flash-attn-rel-bias-decline-source`
   and `LABEL "python;source-assert"` (it is not SYCL).
   - Before relying on each anchor, print it with `cat <file> | grep -n -A2 'case GGML_OP_FLASH_ATTN_EXT'`.
   - Where the exact whitespace differs, copy the file's own text into `SITES`. The anchors above were read at
     `db401488b3`.
7. `tests/test-flash-attn-rel-bias.cpp`. Add the numeric cases.

```cpp
#include <cstring>
#include <random>
#include <vector>

struct rel_case {
    const char * name;
    int64_t      n_kv, n_q, ne3;
    bool         sinks;
    int32_t      q_base;    // position of query 0 of stream 0; stream s adds s
    float        softcap;   // FA's logit_softcap; 0 = off
    float        max_bias;  // FA's ALiBi max_bias; 0 = off (slope 1)
};

// The test's own bucket rule, written from the API comment, not shared with the kernel.
static int64_t ref_bucket(int32_t qp, int32_t kvp, int64_t n_bucket) {
    if (kvp < 0) {
        return n_bucket - 1;
    }
    const int64_t d = (int64_t) qp - kvp;
    return (d >= 0 && d < n_bucket - 1) ? d : n_bucket - 1;
}

struct host_data {
    std::vector<float>       q, table, sinks;
    std::vector<ggml_fp16_t> k, v, mask;
    std::vector<int32_t>     q_pos, kv_pos;
};

// Every 97th cell is empty (kv_pos -1) and masked, except cell 13, which stays unmasked so that an empty cell's last
// column is read. A cell after the query is masked (causal), except the last cell, which gets position q + 3 and
// stays unmasked so that a negative distance is read. Every query sees at least cell 13.
static host_data make_data(const rel_shape & s, const rel_case & c, bool zero_table, uint32_t seed) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u1(-1.0f, 1.0f), u2(-2.0f, 2.0f);
    host_data                             h;
    h.q.resize(s.D * s.n_q * s.n_head * s.ne3);
    h.k.resize(s.D * s.n_kv * s.n_head_kv * s.ne3);
    h.v.resize(h.k.size());
    h.table.resize(s.n_bucket * s.n_head * s.n_q * s.ne3);
    h.sinks.resize(s.n_head);
    for (auto & x : h.q) x = u1(rng);
    for (auto & x : h.k) x = ggml_fp32_to_fp16(u1(rng));
    for (auto & x : h.v) x = ggml_fp32_to_fp16(u1(rng));
    for (auto & x : h.table) x = zero_table ? 0.0f : u2(rng);
    for (auto & x : h.sinks) x = u2(rng);
    h.q_pos.resize(s.n_q * s.ne3);
    h.kv_pos.resize(s.n_kv * s.ne3);
    h.mask.resize(s.n_kv * s.n_q * s.ne3);
    for (int64_t sq = 0; sq < s.ne3; ++sq) {
        // positions first
        for (int64_t i = 0; i < s.n_q; ++i) {
            h.q_pos[sq * s.n_q + i] = c.q_base + (int32_t) sq + (int32_t) i;
        }
        for (int64_t j = 0; j < s.n_kv; ++j) {
            h.kv_pos[sq * s.n_kv + j] = (j % 97 == 13) ? -1 : (int32_t) j;
        }
        h.kv_pos[sq * s.n_kv + s.n_kv - 1] = h.q_pos[sq * s.n_q + s.n_q - 1] + 3;  // after every query
        // then the mask, from the final positions
        for (int64_t i = 0; i < s.n_q; ++i) {
            const int32_t qp = h.q_pos[sq * s.n_q + i];
            for (int64_t j = 0; j < s.n_kv; ++j) {
                const int32_t kvp   = h.kv_pos[sq * s.n_kv + j];
                const bool    alive = j == 13 || j == s.n_kv - 1 || (kvp >= 0 && kvp <= qp);
                h.mask[(sq * s.n_q + i) * s.n_kv + j] = ggml_fp32_to_fp16(alive ? 0.0f : -INFINITY);
            }
        }
    }
    return h;
}
```

```cpp
static ggml_backend_t g_cpu = nullptr;

// Runs the graph built by `build` on the CPU backend; returns the output's floats.
static std::vector<float> run(const std::function<ggml_tensor *(ggml_context *, ggml_context *)> & build,
                              const std::function<void(ggml_context *)> & upload) {
    const ggml_init_params ip_in = { ggml_tensor_overhead() * 32, nullptr, true };
    const ggml_init_params ip_g  = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context *         cin   = ggml_init(ip_in);
    ggml_context *         cg    = ggml_init(ip_g);
    ggml_tensor *          out   = build(cin, cg);
    ggml_backend_buffer_t  buf   = ggml_backend_alloc_ctx_tensors(cin, g_cpu);
    upload(cin);
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_cpu));
    CHECK(ggml_gallocr_alloc_graph(ga, gf));
    CHECK(ggml_backend_graph_compute(g_cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(buf);
    ggml_free(cg);
    ggml_free(cin);
    return res;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - ref[i];
        num += d * d;
        den += (double) ref[i] * ref[i];
    }
    return den > 0.0 ? num / den : num;
}

// FA with the rel bias (with_rel) or without it
static std::vector<float> run_fa(const rel_shape & s, const host_data & h, bool sinks, bool with_rel) {
    return run(
        [&](ggml_context * cin, ggml_context * cg) {
            ggml_tensor * q = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.D, s.n_q, s.n_head, s.ne3);
            ggml_set_name(q, "q");
            ggml_tensor * k = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(k, "k");
            ggml_tensor * v = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(v, "v");
            ggml_tensor * m = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.n_kv, s.n_q, 1, s.ne3);
            ggml_set_name(m, "m");
            ggml_tensor * sk = ggml_new_tensor_1d(cin, GGML_TYPE_F32, s.n_head);
            ggml_set_name(sk, "s");
            ggml_tensor * t = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.n_bucket, s.n_head, s.n_q, s.ne3);
            ggml_set_name(t, "t");
            ggml_tensor * qp = ggml_new_tensor_2d(cin, GGML_TYPE_I32, s.n_q, s.ne3);
            ggml_set_name(qp, "qp");
            ggml_tensor * kp = ggml_new_tensor_2d(cin, GGML_TYPE_I32, s.n_kv, s.ne3);
            ggml_set_name(kp, "kp");
            ggml_tensor * out = ggml_flash_attn_ext(cg, q, k, v, m, 1.0f / std::sqrt((float) s.D), 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(out, sinks ? sk : nullptr);
            if (with_rel) {
                ggml_flash_attn_ext_set_rel_bias(out, t, qp, kp);
            }
            ggml_prec_set_acc(out, GGML_PREC_F32);
            return out;
        },
        [&](ggml_context * cin) { upload_all(cin, h); });
}
```

   `upload_all` goes above `run_fa`:

```cpp
static void set_named(ggml_context * cin, const char * name, const void * data) {
    ggml_tensor * t = ggml_get_tensor(cin, name);
    if (t != nullptr) {
        ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    }
}

// every input the two graphs may declare; a graph that does not declare one skips it
static void upload_all(ggml_context * cin, const host_data & h) {
    set_named(cin, "q", h.q.data());
    set_named(cin, "k", h.k.data());
    set_named(cin, "v", h.v.data());
    set_named(cin, "m", h.mask.data());
    set_named(cin, "s", h.sinks.data());
    set_named(cin, "t", h.table.data());
    set_named(cin, "qp", h.q_pos.data());
    set_named(cin, "kp", h.kv_pos.data());
}
```

```cpp
// The dense construction Inkling used before t30i: the bias gathered per head into an F32 mask, softmax outside FA.
static std::vector<float> run_dense(const rel_shape & s, const host_data & h, bool sinks) {
    std::vector<float> bias(s.n_kv * s.n_q * s.n_head * s.ne3);
    for (int64_t sq = 0; sq < s.ne3; ++sq)
        for (int64_t hd = 0; hd < s.n_head; ++hd)
            for (int64_t i = 0; i < s.n_q; ++i) {
                const int32_t qp  = h.q_pos[sq * s.n_q + i];
                const float * row = &h.table[((sq * s.n_q + i) * s.n_head + hd) * s.n_bucket];
                for (int64_t j = 0; j < s.n_kv; ++j) {
                    const float mv = ggml_fp16_to_fp32(h.mask[(sq * s.n_q + i) * s.n_kv + j]);
                    bias[((sq * s.n_head + hd) * s.n_q + i) * s.n_kv + j] =
                        mv == -INFINITY ? -INFINITY : row[ref_bucket(qp, h.kv_pos[sq * s.n_kv + j], s.n_bucket)] + mv;
                }
            }
    return run(
        [&](ggml_context * cin, ggml_context * cg) {
            ggml_tensor * q = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.D, s.n_q, s.n_head, s.ne3);
            ggml_set_name(q, "q");
            ggml_tensor * k = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(k, "k");
            ggml_tensor * v = ggml_new_tensor_4d(cin, GGML_TYPE_F16, s.D, s.n_kv, s.n_head_kv, s.ne3);
            ggml_set_name(v, "v");
            ggml_tensor * sk = ggml_new_tensor_1d(cin, GGML_TYPE_F32, s.n_head);
            ggml_set_name(sk, "s");
            ggml_tensor * b = ggml_new_tensor_4d(cin, GGML_TYPE_F32, s.n_kv, s.n_q, s.n_head, s.ne3);
            ggml_set_name(b, "bias");
            ggml_tensor * kq = ggml_mul_mat(cg, k, q);  // [n_kv, n_q, n_head, ne3]
            kq = ggml_soft_max_ext(cg, kq, b, 1.0f / std::sqrt((float) s.D), 0.0f);
            if (sinks) {
                ggml_soft_max_add_sinks(kq, sk);
            }
            ggml_tensor * vt  = ggml_cont(cg, ggml_permute(cg, v, 1, 0, 2, 3));  // [n_kv, D, n_head_kv, ne3]
            ggml_tensor * kqv = ggml_mul_mat(cg, vt, kq);                        // [D, n_q, n_head, ne3]
            return ggml_cont(cg, ggml_permute(cg, kqv, 0, 2, 1, 3));            // [D, n_head, n_q, ne3] as FA's dst
        },
        [&](ggml_context * cin) {
            upload_all(cin, h);
            set_named(cin, "bias", bias.data());
        });
}

static const rel_case CASES[] = {
    { "decode-split-kv  n_kv 1536 n_q 1",        1536, 1,   1, true,  1535, 0.0f, 0.0f },
    { "decode-ne3-2     n_kv 4096 n_q 1",        4096, 1,   2, true,  4095, 0.0f, 0.0f },
    { "one-chunk        n_kv 4096 n_q 7",        4096, 7,   1, true,  4089, 0.0f, 0.0f },
    { "one-chunk-ne3-2  n_kv 1536 n_q 7 nosink", 1536, 7,   2, false, 1529, 0.0f, 0.0f },
    { "tiled            n_kv 1536 n_q 512",      1536, 512, 1, true,  1024, 0.0f, 0.0f },
    { "beyond-extent    n_kv 1536 n_q 7",        1536, 7,   1, true,  2000, 0.0f, 0.0f },
    // the bias sits after the softcap and outside the ALiBi slope
    { "softcap-alibi    n_kv 1536 n_q 7",        1536, 7,   1, true,  1529, 2.0f, 8.0f },
    { "softcap-alibi-tiled n_kv 1536 n_q 512",   1536, 512, 1, true,  1024, 2.0f, 8.0f },
};

static void test_cpu_kernel() {
    g_cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(g_cpu, 4);
    for (const rel_case & c : CASES) {
        const rel_shape s = { 128, c.n_q, 24, 8, c.n_kv, c.ne3, 1025 };
        const host_data h = make_data(s, c, false, 1234);
        const double    e = nmse(run_fa(s, h, c.sinks, true), run_dense(s, h, c.sinks));
        std::printf("%-40s nmse %.3e\n", c.name, e);
        CHECK(e < 1e-6);
        // control: a zero table adds exactly 0.0f, so FA with it is bit-equal to FA without it
        const host_data h0 = make_data(s, c, true, 1234);
        const auto      a0 = run_fa(s, h0, c.sinks, true);
        const auto      b0 = run_fa(s, h0, c.sinks, false);
        CHECK(std::memcmp(a0.data(), b0.data(), a0.size() * sizeof(float)) == 0);
    }
    ggml_backend_free(g_cpu);
}
```

   `main` calls `test_api(); test_cpu_kernel();`. The test adds `#include "ggml-cpu.h"` (already in 30c's include
   list) for `ggml_backend_cpu_init` and `ggml_backend_cpu_set_n_threads`, and `LINK ggml` in its registration covers
   them.
   - The per-head bias is `[n_kv, n_q, n_head, ne3]`, so `soft_max_ext` takes it as a per-head mask, which is the
     FA-off arithmetic (`llama-graph.cpp:3265`).
   - The mask is in the FA layout `[n_kv, n_q, 1, ne3]`; the dense side folds it into `bias`.
   - `run_dense`'s F32 bias is 72 MiB at the tiled case (1536 × 512 × 24 × 4 B), and its `kq` is as large. Those
     are the largest buffers.
   - The two softcap-alibi cases (added in review) take `run_dense_capped` in the committed test: softcap(scale·kq),
     then the rel bias, then `soft_max_ext(kq, mask, 1, max_bias)`, the order the API states. Their FA call passes
     `max_bias` and `softcap`; the other cases pass 0 for both. The tiled twin exists because the one-chunk and
     tiled arms add the bias separately, and a mutant in either arm fails only its own case.

**RED.** Commit the decline contract and the numeric cases first.
- The numeric cases abort on 30c's assert. That assert is RED evidence the bias was not computed: record the abort
  line.
- The decline contract fails with every site listed.

**GREEN / verification (implementer):**

```bash
cd "$WT" && PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev test-flash-attn-rel-bias
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^(test-flash-attn-rel-bias|test-flash-attn-rel-bias-decline-source)$' --output-on-failure -V
# expect one "nmse" line per CPU row (11 as 30d landed, 12 from 30g-1 on: softcap-alibi-decode), each < 1e-6, then "PASS"; the decline contract: 6 passed
clang-format-19 --dry-run -Werror tests/test-flash-attn-rel-bias.cpp
clang-format-19 --dry-run ggml/src/ggml-cpu/ops.cpp 2>&1 | grep -c 'ops.cpp:'   # compare with the base count
```

**Gotchas.**
- Which CPU path each case reaches follows from `ops.cpp:9622` (`use_split_kv_path`) and `:9679-9683`
  (`use_tiled`). The test cannot observe the path, so the case names say what the shape selects. If those
  predicates change, re-check the names.
- The NMSE floor: K/V are F16 on both sides, and the dense side runs `soft_max_ext` in F32 on an F32 mask.
  - If a case misses `1e-6` with a nonzero table while the zero-table control is bit-equal, the arm is fine and the
    floor is the two softmax formulations. Report the eight numbers to the lead; do not loosen the threshold yourself.
  - A failing control means the arm changed a score it should not have touched.
- `ggml_soft_max_add_sinks` and a per-head mask (`ne2 = n_head`) in `soft_max_ext` are what Inkling's FA-off path
  uses today (`llama-graph.cpp:3265`), so the dense side is the real FA-off arithmetic.
- The CPU `supports_op` (`ggml-cpu.c:2482`) stays true for a rel op: the CPU is everyone's fallback.

**Commit:** `ggml/src/ggml-cpu/ops.cpp ggml/src/ggml-cann/ggml-cann.cpp ggml/src/ggml-cuda/ggml-cuda.cu
ggml/src/ggml-et/ggml-et.cpp ggml/src/ggml-metal/ggml-metal-device.m ggml/src/ggml-opencl/ggml-opencl.cpp
ggml/src/ggml-openvino/ggml-openvino.cpp ggml/src/ggml-vulkan/ggml-vulkan.cpp ggml/src/ggml-webgpu/ggml-webgpu.cpp
ggml/src/ggml-zdnn/ggml-zdnn.cpp ggml/src/ggml-hexagon/ggml-hexagon.cpp ggml/src/ggml-cpu/spacemit/ime.cpp
ggml/src/ggml-backend-meta.cpp tests/test-flash-attn-rel-bias.cpp tests/test-flash-attn-rel-bias-decline-source.py
tests/CMakeLists.txt`. Message:
`ggml-cpu: FLASH_ATTN_EXT adds the rel bias in one_chunk and tiled; other backends decline it (llama.cpp-x9fc)`.

---

### Task 30e: `test_flash_attn_ext_rel_bias` in test-backend-ops

**Track:** A. **Base:** `feat/inkling2` after 30d merged. **Branch:** `task/inkling2-t30e`. **Depends on:** 30d.
**Build target:** `./scripts/sycl-build.sh --dev test-backend-ops`.

**Why.** `test-backend-ops` is how every SYCL arm is compared with the CPU arm, on the shapes that select each SYCL
route:
- n_tok 1 → ESIMD / VEC;
- n_tok 7 → tile, through the D=128 guard at `fattn.cpp:3257-3265`;
- n_tok 16 and 32 → XMX-v2 ncols16 / ncols32;
- n_tok 512 → XMX-v2 `_large` / `_f32sv`.

**What changes.** `tests/test-backend-ops.cpp`. After `struct test_flash_attn_ext_mask_bcast` (`:9920-9941`):

```cpp
// Inkling's relative-position bias (ggml_flash_attn_ext_set_rel_bias): a table of n_bucket columns per (query, head),
// read inside the op at the distance q_pos - kv_pos. The mask is one row per query, shared by the heads.
struct test_flash_attn_ext_rel_bias : public test_flash_attn_ext {
    const int64_t n_bucket;
    const int32_t q_base;  // position of query 0; past n_kv + n_bucket the distances leave the table

    test_flash_attn_ext_rel_bias(int64_t hs, int64_t nh, std::array<int64_t, 2> nr23, int64_t kv, int64_t nb, bool sinks,
                                 int64_t n_bucket, int32_t q_base) :
        test_flash_attn_ext(hs, hs, nh, nr23, kv, nb, true, sinks, 0.0f, 0.0f, GGML_PREC_F32),
        n_bucket(n_bucket),
        q_base(q_base) {}

    std::string vars() override {
        return test_flash_attn_ext::vars() + ",n_bucket=" + std::to_string(n_bucket) + ",q_base=" + std::to_string(q_base);
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * ref = test_flash_attn_ext::build_graph(ctx);
        ggml_set_name(ref, "ref");
        ggml_tensor * q = ref->src[0];

        ggml_tensor * table = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_bucket, q->ne[2], q->ne[1], q->ne[3]);
        ggml_set_name(table, "rel_table");
        ggml_tensor * q_pos = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, q->ne[1], q->ne[3]);
        ggml_set_name(q_pos, "rel_q_pos");
        ggml_tensor * kv_pos = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ref->src[1]->ne[1], q->ne[3]);
        ggml_set_name(kv_pos, "rel_kv_pos");

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, ref->src[1], ref->src[2], ref->src[3], 1.0f/sqrtf(hsk), 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(out, ref->src[4]);
        ggml_flash_attn_ext_set_rel_bias(out, table, q_pos, kv_pos);
        ggml_prec_set_acc(out, prec);
        ggml_set_name(out, "out");
        return out;
    }

    // every 97th cell is empty; the empty cell 13 stays unmasked (last column), the rest are masked; a cell after
    // the query is masked except the last cell, whose position is past every query (negative distance, unmasked)
    void initialize_tensors(ggml_context * ctx) override {
        ggml_tensor * kvp_t = ggml_get_tensor(ctx, "rel_kv_pos");
        ggml_tensor * qp_t  = ggml_get_tensor(ctx, "rel_q_pos");
        ggml_tensor * m_t   = ggml_get_tensor(ctx, "m");
        const int64_t n_kv = kvp_t->ne[0], n_q = qp_t->ne[0], n_seq = qp_t->ne[1];

        std::vector<int32_t> qp(n_q * n_seq), kvp(n_kv * n_seq);
        for (int64_t s = 0; s < n_seq; ++s) {
            for (int64_t i = 0; i < n_q; ++i) {
                qp[s*n_q + i] = q_base + (int32_t) (s + i);
            }
            for (int64_t j = 0; j < n_kv; ++j) {
                kvp[s*n_kv + j] = (j % 97 == 13) ? -1 : (int32_t) j;
            }
            kvp[s*n_kv + n_kv - 1] = qp[s*n_q + n_q - 1] + 3;
        }
        std::vector<ggml_fp16_t> m(ggml_nelements(m_t));
        for (int64_t s = 0; s < n_seq; ++s) {
            for (int64_t i = 0; i < m_t->ne[1]; ++i) {
                for (int64_t j = 0; j < n_kv; ++j) {
                    const int32_t q_i   = qp[s*n_q + std::min<int64_t>(i, n_q - 1)];
                    const int32_t k_j   = kvp[s*n_kv + j];
                    const bool    alive = j == 13 || j == n_kv - 1 || (k_j >= 0 && k_j <= q_i);
                    m[(s*m_t->ne[1] + i)*n_kv + j] = ggml_fp32_to_fp16(alive ? 0.0f : -INFINITY);
                }
            }
        }
        ggml_backend_tensor_set(qp_t, qp.data(), 0, ggml_nbytes(qp_t));
        ggml_backend_tensor_set(kvp_t, kvp.data(), 0, ggml_nbytes(kvp_t));
        ggml_backend_tensor_set(m_t, m.data(), 0, ggml_nbytes(m_t));

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t == kvp_t || t == qp_t || t == m_t) {
                continue;
            }
            if (strcmp(t->name, "s") == 0) {
                init_tensor_uniform(t, -10.0f, 10.0f);
            } else if (strcmp(t->name, "rel_table") == 0) {
                init_tensor_uniform(t, -2.0f, 2.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};
```

Register it in `make_test_cases_eval`, after the mask-broadcast loop (`:14375-14380`):

```cpp
    // Inkling's relative bias: D=128, 24 Q heads over 8 KV heads, 1025 buckets. n_tok picks the SYCL route:
    // 1 ESIMD/VEC, 7 tile (D=128 small-multiquery guard), 16 and 32 XMX-v2 ncols16/32, 512 XMX-v2 large/f32sv.
    for (int64_t kv : { 1536, 4096 }) {
        for (int64_t nb : { 1, 7, 16, 32, 512 }) {
            for (bool sinks : { false, true }) {
                test_cases.emplace_back(new test_flash_attn_ext_rel_bias(128, 8, {3, 1}, kv, nb, sinks, 1025, (int32_t) (kv - nb)));
            }
        }
    }
    // distances past the table; two sequences; the D=64 GQA-8 decode shape the forced XMX-v2 decode kernels take
    test_cases.emplace_back(new test_flash_attn_ext_rel_bias(128, 8, {3, 1}, 1536, 7, true, 1025, 2000));
    test_cases.emplace_back(new test_flash_attn_ext_rel_bias(128, 8, {3, 2}, 1536, 7, true, 1025, 1529));
    test_cases.emplace_back(new test_flash_attn_ext_rel_bias(128, 8, {3, 2}, 4096, 1, true, 1025, 4095));
    test_cases.emplace_back(new test_flash_attn_ext_rel_bias( 64, 8, {8, 1}, 1536, 1, true, 1025, 1535));
    // queries at 0..6: the live empty cell 13 has d = q + 1 inside the table, so only the kv_pos >= 0 clause sends
    // it to the last bucket (added in the 30e spec review; every other case has q_base >= 1024)
    test_cases.emplace_back(new test_flash_attn_ext_rel_bias(128, 8, {3, 1}, 1536, 7, true, 1025, 0));
```

   30d's CPU test gains the same row (`empty-cell-near`, q_base 0), shown against a scratch ops.cpp mutant that
   drops the `kv_pos >= 0` term.

   **As committed after the 30e quality review (33b682242f; the committed file is authoritative over the code
   above):**
   - Cell j of stream s sits at position j + s (empty cells stay -1), in both this class and 30d's `make_data`, so
     a kernel that drops the per-stream stride of `kv_pos` fails the two `nr23 [3,2]` cases.
   - The single q_base 0 case became a loop over nb {1, 7, 16, 32, 512} at kv 1536 with sinks, plus a D=64 twin
     `(64, 8, {8,1}, 1536, 1, true, 1025, 0)`: a bug on one cell (the live empty cell, the negative-distance last
     cell) is diluted below 5e-4 NMSE unless queries start at 0.
   - The constructor takes trailing `float softcap = 0.0f, float max_bias = 0.0f`; with max_bias > 0 a live mask
     value is finite and negative. Two cases mirror 30d's `softcap-alibi` (1536/7/q_base 1529) and
     `softcap-alibi-tiled` (1536/512/q_base 1024), softcap 2, max_bias 8.
   - `initialize_tensors` calls the base's first, then overwrites `rel_table` (±2), `rel_q_pos`, `rel_kv_pos` and
     `m`.
   - 32 cases in all. Filters: `n_bucket=1025` 32; `nb=1,.*n_bucket=1025` 8; `hsk=64,.*n_bucket=1025` 2.
   - 30g-1 added a 33rd: `(128, 8, {3, 1}, 1536, 1, true, 1025, 1535, 2.0f, 8.0f)`, the decode route's softcap+ALiBi
     bias-order case (CPU row `softcap-alibi-decode`). From 30g-1 on the filters give 33, 9 and 2.

**RED.** None on a GPU yet: SYCL declines a rel op until 30g-1, so these cases print `not supported` on SYCL. The
implementer's check is that the cases build, list and are the expected count.

**Verification (implementer, CPU only; no run on a GPU):**

```bash
cd "$WT" && PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev test-backend-ops
clang-format-19 --dry-run tests/test-backend-ops.cpp 2>&1 | grep -c 'test-backend-ops.cpp:'   # compare with the base
```

Do not run the binary: it enumerates devices.

**Lead GPU step (on a tree with both 30f and 30e merged):** on the B70, `ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout
900 ./build/bin/test-backend-ops test -o FLASH_ATTN_EXT -b SYCL0 -p 'n_bucket=1025' 2>&1 | tee
inkling/t30/t30e-bops-b70.txt`. Expect 32 lines with `not supported` and `Backend SYCL0: OK`: the cases exist and
SYCL declines them. The SYCL decline is 30f's, so a tree without 30f runs FA without the bias and FAILs every case
(measured 2026-11-30 on the 30e branch alone: 0/32, ERR about 1.19, the positive control that each case catches a
kernel that leaves the bias out).

**Gotchas.**
- The base class's `m` is `[kv, nb, mask_heads=1, nr23[1]]`, one row per query shared by all heads, as Inkling's raw
  mask is. `m_t->ne[1]` equals `nb` here; the `std::min` keeps the loop right if the class ever pads the rows.
- `ref` stays in the context but not in the graph: the framework expands only the returned `out`
  (as `test_flash_attn_ext_mask_bcast` does).
- `max_nmse_err()` is the base's `5e-4`. A SYCL arm that is right lands far below it.

**Commit:** `tests/test-backend-ops.cpp`. Message:
`tests: test-backend-ops covers FLASH_ATTN_EXT with Inkling's rel bias (llama.cpp-xtqg)`.

---

### Task 30f: SYCL plumbing — `fattn_rel_args`, operand staging, graph replay, the supports predicate and the launcher screen

**Track:** C. **Base:** `feat/inkling2` after 30b-2 and 30c merged. **Branch:** `task/inkling2-t30f`.
**Depends on:** 30b-2, 30c. **Build target:** `./scripts/sycl-build.sh --dev ggml-sycl test-fattn-rel-bucket`.

**Why.**
- Every SYCL arm (30g-1 to 30h-2) reads the bias the same way. One SYCL-free header holds the bucket rule and the row
  lookup. The host test pins it against the API comment, and the kernels include it.
- The FA entry has to stage three more operands, and graph replay has to compare them.
- `supports_op` admits a rel op only on routes that add the bias. Every launcher either adds it or refuses it, so an
  arm that is still missing fails loudly instead of dropping the bias.

**What changes.**
1. New `ggml/src/ggml-sycl/fattn-rel.hpp`:

```cpp
#pragma once

// Inkling's relative-position bias inside flash attention (ggml_flash_attn_ext_set_rel_bias, src[6..8]).
// SYCL-free: the device kernels include it through fattn-common.hpp, and tests/test-fattn-rel-bucket.cpp includes it
// on the host. The bucket rule is the API's (ggml.h, ggml_flash_attn_ext_set_rel_bias) and the CPU arm's
// (ggml_fa_rel_bucket, ops.cpp). llama.cpp-vuw7.
#include <cstdint>

// trivially copyable: each kernel takes it by value
struct fattn_rel_args {
    const float *   table    = nullptr;  // F32 [n_bucket, n_head, n_q, ne3], contiguous; null = no rel bias
    const int32_t * q_pos    = nullptr;  // I32 [n_q, ne3]
    const int32_t * kv_pos   = nullptr;  // I32 [n_kv, ne3]; negative = empty cell
    int32_t         n_bucket = 0;
    int32_t         n_head   = 0;
    int32_t         n_q      = 0;
    int32_t         n_kv     = 0;
};

// one (query, head) row of the table and the cell positions of its sequence; row == nullptr adds nothing
struct fattn_rel_row {
    const float *   row      = nullptr;
    const int32_t * kv_pos   = nullptr;
    int32_t         q_pos    = 0;
    int32_t         n_bucket = 0;
};

static inline int32_t fattn_rel_bucket(int32_t q_pos, int32_t kv_pos, int32_t n_bucket) {
    const int64_t d = (int64_t) q_pos - (int64_t) kv_pos;
    return kv_pos >= 0 && d >= 0 && d < (int64_t) n_bucket - 1 ? (int32_t) d : n_bucket - 1;
}

// seq is the op's dim-3 index (the kernels' `sequence`), q_row the query within it (dim 1), head the Q head (dim 2)
static inline fattn_rel_row fattn_rel_row_at(const fattn_rel_args & rel, int head, int q_row, int seq) {
    fattn_rel_row r;
    if (rel.table == nullptr || q_row < 0 || q_row >= rel.n_q) {
        return r;
    }
    r.row      = rel.table + (((int64_t) seq * rel.n_q + q_row) * rel.n_head + head) * rel.n_bucket;
    r.kv_pos   = rel.kv_pos + (int64_t) seq * rel.n_kv;
    r.q_pos    = rel.q_pos[(int64_t) seq * rel.n_q + q_row];
    r.n_bucket = rel.n_bucket;
    return r;
}

// the bias of cell kv (an index into the op's K/V view, 0 .. n_kv - 1) for the row's query and head
static inline float fattn_rel_bias_at(const fattn_rel_row & r, int kv) {
    return r.row ? r.row[fattn_rel_bucket(r.q_pos, r.kv_pos[kv], r.n_bucket)] : 0.0f;
}
```

2. `fattn-common.hpp`:
   - Add `#include "fattn-rel.hpp"` after `#include "presets.hpp"` (`:11`).
   - In `struct fattn_params`, before its closing `};` (`:303`), add:

```cpp
    // Inkling's relative-position bias (src[6..8]); rel.table == nullptr when the op carries none (llama.cpp-vuw7)
    fattn_rel_args rel;
```

3. `common.hpp` `struct fattn_operand_stage` (`:6791-6801`). After `slot mask;`, add
   `slot rel_table;`, `slot rel_q_pos;` and `slot rel_kv_pos;`. Change its comment's operand list to "the sinks, a mask
   that is not a staged graph input, and the rel bias table and positions when they are not device USM".
4. `fattn.cpp`:
   - `ggml_sycl_fattn_operand_stage_free_all` (`:977-981`): free the three new slots the same way as `mask`.
   - `ggml_sycl_test_fattn_operand_stage_touch` reserves all five slots.
   - `ggml_sycl_test_fattn_operand_stage_ids` lists all five owners.
   - Fix the comments that say "sinks and mask slots" or "both slots".
5. `fattn.cpp` entry. After `params.sinks = ...;` (`:3836-3838`):

```cpp
    // Inkling's rel bias (src[6..8], ggml_flash_attn_ext_set_rel_bias). Each operand resolves like the mask: a staged
    // graph input first, then device USM as is, then a staged copy. The table is an activation, already device USM.
    const ggml_tensor * rel_table  = dst->src[6];
    const ggml_tensor * rel_q_pos  = dst->src[7];
    const ggml_tensor * rel_kv_pos = dst->src[8];
    if (rel_table) {
        auto rel_src = [&](const ggml_tensor * t, ggml_backend_sycl_context::fattn_operand_stage::slot & slot,
                           const char * role) -> const char * {
            const char * graph_ptr = graph_input_device_ptr(t);
            return graph_ptr ? graph_ptr :
                               ggml_sycl_fattn_operand_stage_src(operand_stage, slot, t, device, stream_ptr, role);
        };
        params.rel.table    = reinterpret_cast<const float *>(rel_src(rel_table, operand_stage.rel_table, "rel_table"));
        params.rel.q_pos    = reinterpret_cast<const int32_t *>(rel_src(rel_q_pos, operand_stage.rel_q_pos, "rel_q_pos"));
        params.rel.kv_pos   = reinterpret_cast<const int32_t *>(rel_src(rel_kv_pos, operand_stage.rel_kv_pos, "rel_kv_pos"));
        params.rel.n_bucket = (int32_t) rel_table->ne[0];
        params.rel.n_head   = (int32_t) rel_table->ne[1];
        params.rel.n_q      = (int32_t) rel_table->ne[2];
        params.rel.n_kv     = (int32_t) rel_kv_pos->ne[0];
        GGML_ASSERT(params.rel.table && params.rel.q_pos && params.rel.kv_pos);
    }
```

6. Graph replay.
   - `common.hpp` `fa_graph_ptr_snapshot` (as left by 30b-1): add `const void * rel_table = nullptr;`,
     `rel_q_pos`, `rel_kv_pos`, `int64_t rel_table_ne[GGML_MAX_DIMS] = {0, 0, 0, 0};` and `rel_kv_pos_ne`.
   - `fattn.cpp` snapshot block: `snap.rel_table = params.rel.table;` (and the other two pointers). In the dims
     loop: `snap.rel_table_ne[i] = rel_table ? rel_table->ne[i] : 0;` and the same for `rel_kv_pos`.
   - `ggml-sycl.cpp` `graph_fa_ptrs_match`: resolve `node->src[6..8]` with `resolve_for_graph`. Compare the three
     pointers and the two shapes beside `mask`/`sinks`. Print the three pointers in both `GGML_SYCL_DEBUG` lines.
     `q_pos`'s shape follows Q's, which is already compared.
7. `fattn.cpp`, the supports predicate. Above `ggml_sycl_flash_attn_ext_supported` (`:2700`):

```cpp
// The routes that add Inkling's rel bias (ggml_flash_attn_ext_set_rel_bias). Each arm task widens it: t30f none,
// t30g-1 single-query F16 K/V at D <= 256 (ESIMD decode and VEC), t30h-2 every route this check admits. A route
// that does not add the bias is closed to a rel op at dispatch, or its launcher refuses one.
static bool ggml_sycl_fattn_rel_routes_ready(const ggml_tensor * dst) {
    (void) dst;
    return false;
}
```

   In `ggml_sycl_flash_attn_ext_supported`, directly after the `src[5]` decline (`:2713-2718`):

```cpp
    // Inkling's rel bias: only on the routes that add it. DPAS declines it through
    // ggml_sycl_fattn_has_rows_rel_or_paged_sources.
    if (ggml_flash_attn_ext_has_rel_bias(dst) && !ggml_sycl_fattn_rel_routes_ready(dst)) {
        return false;
    }
```

8. Route closures in `ggml_sycl_flash_attn_ext_dispatch_ncols`. Each route below has no rel arm and never will in
   Task 30; each closure carries the comment `// no rel bias arm (llama.cpp-<ticket R>)`:
   - `can_use_esimd_batched_pp` (`:2908`): first statement of the `else` branch is `if (params.rel.table) { return false; }`.
   - `can_use_xmx_v1_runtime` (`:2986`): add `params.rel.table == nullptr &&` as the first term of the return.
   - oneDNN (`:3408`): `if (!safe_decode && g_sycl_fa_onednn_enabled && !g_sycl_paged_v2_enabled && params.rel.table == nullptr) {`
   - The force block (`:3049`): `if (force) {` becomes `if (force && params.rel.table == nullptr) {`. 30g-2 opens it.
   - Entry, the paged V2 condition (`:4427`): add `&& params.rel.table == nullptr`.
   - Entry, the D=512 block (`:4162`): first statement `GGML_ASSERT(params.rel.table == nullptr);`. The supports
     screen already declines it.
   `<ticket R>` is one `task_create`: "SYCL FA: rel bias arms for oneDNN SDPA, ESIMD batched D=64, XMX-v1, paged V2
   and DPAS (kernel gaps; a rel op falls back to the CPU there)".
9. The launcher screen. Each launcher below gets, as its first statement:

```cpp
    GGML_ASSERT(params.rel.table == nullptr && "<launcher>: no rel bias arm (Inkling Task 30<x>, llama.cpp-<id>)");
```

   | launcher | file:line | `<x>`: the task that removes the assert |
   |---|---|---|
   | `launch_fattn_esimd_f16_optimized` | `fattn-esimd-f16.hpp:95` | g-1 |
   | `launch_fattn_vec_f16` | `fattn-vec-f16.hpp:241` | g-1 |
   | `launch_fattn_xmx_v2_decode_m1n64_leaf` | `fattn-xmx-f16-v2.hpp:1572` | g-2 |
   | `launch_fattn_xmx_v2_decode_gqa_leaf` | `fattn-xmx-f16-v2.hpp:2289` | g-2 |
   | `launch_fattn_xmx_v2_decode_gqa_split_leaf` | `fattn-xmx-f16-v2.hpp:2344` | g-2 |
   | `launch_fattn_xmx_v2_f16_leaf` | `fattn-xmx-f16-v2.hpp:1239` | h-1 |
   | `launch_fattn_tile_f16` | `fattn-tile-f16.hpp:419` | h-2 |
   | `launch_fattn_esimd_f16_batched` | `fattn-esimd-f16.hpp:870` | stays (ticket R) |
   | `launch_fattn_xmx_f16` (XMX-v1) | find with `grep -n 'void launch_fattn_xmx_f16' ggml/src/ggml-sycl/fattn-xmx-f16.hpp` | stays (ticket R) |

   The split-first kernel (`:2412`) is launched by `launch_fattn_xmx_v2_decode_gqa_split_leaf`, not by `gqa_leaf`
   (corrected in the 30f spec review), so that launcher carries its own assert and 30g-2 removes both. Its only
   callers are in the `GGML_SYCL_FA_FORCE_PATH` block. The split-merge kernel (`:2220`) reads no scores.
10. `ggml/src/ggml-sycl/CMakeLists.txt`, after the `sycl-kv-room-cost` block (`:2844-2855`):

```cmake
# llama.cpp-vuw7: Inkling's rel bias bucket rule and row lookup (fattn-rel.hpp). SYCL-free header, no -fsycl, links
# nothing. Pins the rule against the API comment in ggml.h.
add_executable(test-fattn-rel-bucket
    tests/test-fattn-rel-bucket.cpp
)
target_include_directories(test-fattn-rel-bucket PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME sycl-fattn-rel-bucket COMMAND test-fattn-rel-bucket)
set_tests_properties(sycl-fattn-rel-bucket PROPERTIES
    LABELS "sycl;fattn;hostonly"
    TIMEOUT 60
)
```

11. `tests/test-sycl-fattn-buffer-owner-source.py`: `STAGE_SLOTS = ("sinks", "mask", "rel_table", "rel_q_pos", "rel_kv_pos")`.
    `tests/test-fattn-thread-local.cpp`: the operand-stage row of `BUFFER_GROUPS` counts 5 buffers.

**RED.** Write both tests first. On the 30b-2 + 30c tree, the host test does not compile (no `fattn-rel.hpp`), and
R2, R3 and R4 fail.

New `ggml/src/ggml-sycl/tests/test-fattn-rel-bucket.cpp`:

```cpp
// fattn-rel.hpp against the rule written in ggml.h for ggml_flash_attn_ext_set_rel_bias. Host only (llama.cpp-vuw7).
#include "fattn-rel.hpp"

#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

// the API comment, written out: d = q - kv in int64; d when kv >= 0 and 0 <= d < n_bucket - 1, else the last bucket
static int32_t ref_bucket(int32_t q, int32_t kv, int32_t n_bucket) {
    if (kv < 0) {
        return n_bucket - 1;
    }
    const long long d = (long long) q - (long long) kv;
    return (d >= 0 && d < n_bucket - 1) ? (int32_t) d : n_bucket - 1;
}

int main() {
    for (int32_t nb : { 1, 2, 1025 }) {
        for (int32_t q = -3; q < 2100; q += 7) {
            for (int32_t kv = -2; kv < 2100; ++kv) {
                CHECK(fattn_rel_bucket(q, kv, nb) == ref_bucket(q, kv, nb));
            }
        }
    }
    // int64 distance: no overflow at the int32 limits
    CHECK(fattn_rel_bucket(INT32_MAX, INT32_MIN + 1, 1025) == 1024);  // kv < 0: last bucket
    CHECK(fattn_rel_bucket(INT32_MIN, INT32_MAX, 1025) == 1024);      // d < 0
    CHECK(fattn_rel_bucket(INT32_MAX, 0, 1025) == 1024);              // d past the table

    // row lookup: table [n_bucket=5, n_head=3, n_q=4, ne3=2], value = flat index
    const int32_t        nb = 5, nh = 3, nq = 4, ns = 2, nkv = 6;
    std::vector<float>   table(nb * nh * nq * ns);
    std::vector<int32_t> q_pos(nq * ns), kv_pos(nkv * ns);
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = (float) i;
    }
    for (int32_t s = 0; s < ns; ++s) {
        for (int32_t i = 0; i < nq; ++i) {
            q_pos[s * nq + i] = 10 * s + i + 2;
        }
        for (int32_t j = 0; j < nkv; ++j) {
            kv_pos[s * nkv + j] = j == 4 ? -1 : 10 * s + j;
        }
    }
    fattn_rel_args rel;
    rel.table = table.data(), rel.q_pos = q_pos.data(), rel.kv_pos = kv_pos.data();
    rel.n_bucket = nb, rel.n_head = nh, rel.n_q = nq, rel.n_kv = nkv;
    for (int32_t s = 0; s < ns; ++s) {
        for (int32_t h = 0; h < nh; ++h) {
            for (int32_t i = 0; i < nq; ++i) {
                const fattn_rel_row r = fattn_rel_row_at(rel, h, i, s);
                for (int32_t j = 0; j < nkv; ++j) {
                    const int32_t b = ref_bucket(q_pos[s * nq + i], kv_pos[s * nkv + j], nb);
                    CHECK(fattn_rel_bias_at(r, j) == table[((s * nq + i) * nh + h) * nb + b]);
                }
            }
        }
    }
    CHECK(fattn_rel_row_at(rel, 0, nq, 0).row == nullptr);  // a query past n_q (a padded tile row) adds nothing
    CHECK(fattn_rel_bias_at(fattn_rel_row_at(fattn_rel_args{}, 0, 0, 0), 3) == 0.0f);  // no table: 0

    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
```

New `tests/test-sycl-fattn-rel-bias-source.py`:

```python
"""Source contract: Inkling's rel bias reaches only SYCL routes that add it (llama.cpp-vuw7..t30h).

Host-only: reads sources. The numbers are checked by test-backend-ops (lead GPU step); this checks the wiring:
  R2. ggml_sycl_flash_attn_ext_supported admits a rel op only through ggml_sycl_fattn_rel_routes_ready(dst);
  R3. the routes with no rel arm are closed to a rel op at dispatch (oneDNN, ESIMD batched, XMX-v1, paged V2);
  R4. every launcher either adds the bias in each kernel it launches (ARMED) or refuses a rel op first;
  R5. (from t30h-2) every launcher the supports check can reach is ARMED and the predicate is true.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYCL = ROOT / "ggml/src/ggml-sycl"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def body(text: str, signature: str) -> str:
    start = text.find(signature)
    if start < 0:
        return ""
    i = text.find("{", start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return ""


def src(name: str) -> str:
    return strip_comments((SYCL / name).read_text())


FATTN = src("fattn.cpp")

# launcher -> (file, signature, kernels it launches)
LAUNCHERS = {
    "esimd": ("fattn-esimd-f16.hpp", "void launch_fattn_esimd_f16_optimized(", ()),
    "vec": ("fattn-vec-f16.hpp", "void launch_fattn_vec_f16(", ("static void flash_attn_vec_f16_kernel(",)),
    "m1n64": ("fattn-xmx-f16-v2.hpp", "static void launch_fattn_xmx_v2_decode_m1n64_leaf(",
              ("static void flash_attn_xmx_v2_decode_m1n64_kernel(",)),
    "gqa": ("fattn-xmx-f16-v2.hpp", "static void launch_fattn_xmx_v2_decode_gqa_leaf(",
            ("static void flash_attn_xmx_v2_decode_gqa_kernel(",
             "static void flash_attn_xmx_v2_decode_gqa_split_first_kernel(")),
    "leaf": ("fattn-xmx-f16-v2.hpp", "static void launch_fattn_xmx_v2_f16_leaf(",
             ("static void flash_attn_xmx_v2_f16_kernel_leaf(",)),
    "tile": ("fattn-tile-f16.hpp", "void launch_fattn_tile_f16(", ("static void flash_attn_tile_f16_kernel(",)),
    "esimd_batched": ("fattn-esimd-f16.hpp", "void launch_fattn_esimd_f16_batched(", ()),
}
NEVER_ARMED = ("esimd_batched",)
# Widened by each arm task: t30f (), t30g-1 esimd vec, t30g-2 + m1n64 gqa, t30h-1 + leaf, t30h-2 + tile.
ARMED = ()
REFUSAL = re.compile(r"GGML_ASSERT\(\s*params\.rel\.table\s*==\s*nullptr")


def armed(name: str) -> bool:
    file, sig, kernels = LAUNCHERS[name]
    text = src(file)
    launcher = body(text, sig)
    if not launcher or REFUSAL.search(launcher):
        return False
    if name == "esimd":  # the kernel is the launcher's own lambda
        return "fattn_rel_row_at(" in launcher and "fattn_rel_bias_at(" in launcher
    if "params.rel" not in launcher:
        return False
    return all("fattn_rel_row_at(" in body(text, k) and "fattn_rel_bias_at(" in body(text, k) for k in kernels)


def refuses(name: str) -> bool:
    file, sig, _ = LAUNCHERS[name]
    launcher = body(src(file), sig)
    return bool(REFUSAL.search(launcher[:400]))


def test_sources_found():
    for name, (file, sig, kernels) in LAUNCHERS.items():
        text = src(file)
        assert body(text, sig), f"{sig} not found in {file}"
        for k in kernels:
            assert body(text, k), f"{k} not found in {file}"


def supports_gate(fattn: str) -> bool:
    supported = body(fattn, "bool ggml_sycl_flash_attn_ext_supported(")
    return bool(re.search(r"ggml_flash_attn_ext_has_rel_bias\(dst\)\s*&&\s*!ggml_sycl_fattn_rel_routes_ready\(dst\)",
                          supported))


def test_r2_supports_gate():
    assert supports_gate(FATTN)


def closures(fattn: str) -> list:
    dispatch = body(fattn, "static void ggml_sycl_flash_attn_ext_dispatch_ncols(")
    missing = []
    for lam in ("auto can_use_esimd_batched_pp", "auto can_use_xmx_v1_runtime"):
        if "params.rel.table" not in body(dispatch, lam):
            missing.append(lam)
    if not re.search(r"g_sycl_fa_onednn_enabled\s*&&\s*!g_sycl_paged_v2_enabled\s*&&\s*params\.rel\.table\s*==\s*nullptr",
                     dispatch):
        missing.append("oneDNN")
    if not re.search(r"should_use_paged_attention_v2\(max_context_len\)\s*&&\s*params\.rel\.table\s*==\s*nullptr", fattn):
        missing.append("paged V2")
    return missing


def test_r3_closures():
    assert closures(FATTN) == []


def test_r4_every_launcher_adds_or_refuses():
    for name in LAUNCHERS:
        if name in ARMED:
            assert armed(name), f"{name} is listed ARMED but does not add the bias in every kernel it launches"
        else:
            assert refuses(name), f"{name} neither adds the bias nor refuses a rel op"
    assert not set(ARMED) & set(NEVER_ARMED)


def test_mutant_r2():
    assert not supports_gate(FATTN.replace("!ggml_sycl_fattn_rel_routes_ready(dst)", "false", 1))


def test_mutant_r3():
    m = FATTN.replace("!g_sycl_paged_v2_enabled && params.rel.table == nullptr", "!g_sycl_paged_v2_enabled", 1)
    assert "oneDNN" in closures(m)


def test_mutant_r4():
    file, sig, _ = LAUNCHERS["tile"]
    text = src(file).replace("params.rel.table == nullptr", "true", 1)
    assert not REFUSAL.search(body(text, sig)[:400])


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
```

Register it in `tests/CMakeLists.txt` next to 30b-1's contract, with `NAME test-sycl-fattn-rel-bias-source` and
`LABEL "sycl;python;source-assert"`.

**GREEN / verification (implementer):**

```bash
cd "$WT"
~/miniconda3/bin/python3 -m pytest -q tests/test-sycl-fattn-rel-bias-source.py    # RED first; then 8 passed
PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev ggml-sycl test-fattn-rel-bucket test-fattn-thread-local
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^(sycl-fattn-rel-bucket|test-sycl-fattn-rel-bias-source|test-sycl-fattn-buffer-owner-source|test-sycl-fattn-src-slots-source|test-sycl-fattn-dpas-source)$' --output-on-failure   # 5/5
clang-format-19 --dry-run -Werror ggml/src/ggml-sycl/fattn-rel.hpp ggml/src/ggml-sycl/tests/test-fattn-rel-bucket.cpp
```

**Gotchas.**
- `fattn-rel.hpp`'s functions are `static inline` with no `SYCL_EXTERNAL`. `SYCL_EXTERNAL` device helpers break
  per-kernel split (memory note). The header includes only `<cstdint>`, so the host test needs no `-fsycl`.
- `fattn_params params;` (`fattn.cpp:3794`) is default-initialised, not value-initialised. `rel`'s member
  initialisers still run, because `fattn_params` already has one (`K_handle_hash = 0`).
- `ggml_sycl_fattn_operand_stage_src` passes a device-USM pointer through with no copy (`fattn.cpp:1039-1041`). The
  table is a compute-buffer activation, so no 48 MiB copy is made. If staging fails, it falls back to the host
  pointer (`:1048-1057`), and the GPU then reads host memory for that op. That is a Known limit, not a regression:
  the mask has the same fallback.
- `ggml_flash_attn_ext_has_rel_bias` comes from `ggml.h`, which `fattn.cpp` already includes through `common.hpp`.
- Nothing reaches a rel op on SYCL after this task: the predicate is `false`. The asserts are the backstop for the
  next tasks.

**Lead GPU step:** none beyond the 30b steps. A non-rel model must be unchanged, so run the Mistral B70 and GPT-OSS
B50 gates once each on the merged tree.

**Commit:** `ggml/src/ggml-sycl/fattn-rel.hpp ggml/src/ggml-sycl/fattn-common.hpp ggml/src/ggml-sycl/common.hpp
ggml/src/ggml-sycl/fattn.cpp ggml/src/ggml-sycl/ggml-sycl.cpp ggml/src/ggml-sycl/fattn-esimd-f16.hpp
ggml/src/ggml-sycl/fattn-vec-f16.hpp ggml/src/ggml-sycl/fattn-xmx-f16-v2.hpp ggml/src/ggml-sycl/fattn-tile-f16.hpp
ggml/src/ggml-sycl/fattn-xmx-f16.hpp ggml/src/ggml-sycl/CMakeLists.txt ggml/src/ggml-sycl/tests/test-fattn-rel-bucket.cpp
tests/test-sycl-fattn-rel-bias-source.py tests/test-sycl-fattn-buffer-owner-source.py tests/test-fattn-thread-local.cpp
tests/CMakeLists.txt`. Message:
`sycl: FA stages Inkling's rel bias and admits it only on routes that add it; none yet (llama.cpp-vuw7)`.

---

### Task 30g-1: SYCL decode arms — ESIMD and VEC

**Track:** C. **Base:** `feat/inkling2` after 30f merged. **Branch:** `task/inkling2-t30g1`. **Depends on:** 30f.
**Build target:** `./scripts/sycl-build.sh --dev ggml-sycl`.

**Why.** Every D=128 single-query op with F16 K/V runs ESIMD (`fattn.cpp:3362`) or VEC (`:3377`). That covers
Inkling's decode on both cards.

**What changes.**
1. `fattn-esimd-f16.hpp`, `launch_fattn_esimd_f16_optimized`.
   - Delete 30f's assert.
   - After `const sycl::half * mask_ptr = ...;` (`:108`), add `const fattn_rel_args rel = params.rel;`. The lambda
     captures by value (`[=]`).
   - After the `mask_base` definition (`:209-213`):

```cpp
                // Inkling's rel bias row of this query and head; a null row adds nothing (fattn-rel.hpp)
                const fattn_rel_row rel_r = fattn_rel_row_at(rel, head, query_idx, sequence);
```

   - At the mask read (`:359-362`), the block becomes:

```cpp
                        // rel bias: after the softcap, before slope*mask (ggml_flash_attn_ext_set_rel_bias).
                        // kv_pos here is the cell index, not a position.
                        score += fattn_rel_bias_at(rel_r, kv_pos);

                        // Apply mask if present (with ALiBi slope)
                        if (mask_base) {
                            score += slope * static_cast<float>(mask_val);
                        }
```

2. `fattn-vec-f16.hpp`.
   - Kernel signature (`:35-55`): add `const fattn_rel_args rel,` before `const sycl::nd_item<3> & item`.
   - In the `j` loop, after `if (q_idx >= ne01) { break; }` (`:108`):

```cpp
        // Inkling's rel bias row of this query and head (fattn-rel.hpp)
        const fattn_rel_row rel_r = fattn_rel_row_at(rel, head, q_idx, sequence);
```

   - Step 4 (`:166-171`): before `if (maskh) {`:

```cpp
            // Step 3b: rel bias, before the mask (ggml_flash_attn_ext_set_rel_bias)
            dot += fattn_rel_bias_at(rel_r, kv);
```

   - Launcher (`:241-291`): delete 30f's assert, add `const fattn_rel_args rel = params.rel;` to the captures
     (`:275`), and pass `rel,` before `item);` in the call (`:290`).
3. `fattn.cpp` `ggml_sycl_fattn_rel_routes_ready`:

```cpp
static bool ggml_sycl_fattn_rel_routes_ready(const ggml_tensor * dst) {
    // t30g-1: a single query with F16 K/V at D <= 256 runs ESIMD decode or VEC (dispatch_ncols), both armed
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    return Q->ne[1] == 1 && Q->ne[0] <= 256 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16;
}
```

4. `tests/test-sycl-fattn-rel-bias-source.py`: `ARMED = ("esimd", "vec")`.

**RED.** Change `ARMED` first. R4 fails ("esimd is listed ARMED but does not add the bias").

**GREEN / verification (implementer):**

```bash
cd "$WT"
~/miniconda3/bin/python3 -m pytest -q tests/test-sycl-fattn-rel-bias-source.py   # 23 passed (30g-1 as committed: the 30f contract plus the decode-arm pins and mutants)
PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev ggml-sycl test-backend-ops
clang-format-19 --dry-run ggml/src/ggml-sycl/fattn-vec-f16.hpp ggml/src/ggml-sycl/fattn-esimd-f16.hpp 2>&1 | grep -c ':[0-9]*:[0-9]*: warning'   # compare with the base count
```

**Gotchas.**
- ESIMD's loop variable `kv_pos` (`:314`) is the cell index into the K/V view. Pass it to `fattn_rel_bias_at` as is;
  the helper reads the position from `rel.kv_pos`.
- The scalar loads `rel_r.row[...]` and `rel_r.kv_pos[...]` in an ESIMD kernel compile the way `mask_base[kv_pos + 1]`
  (`:328`) already does.
- The bias is added only to cells the mask keeps alive: the ESIMD dead-cell `continue` (`:338`) and the VEC one
  (`:142`) come first. Dead cells are decided by the mask only, as the design says.
- A null row adds `0.0f`, so a non-rel op computes `score + 0.0f`, which is bit-equal except that `-0.0f` becomes
  `+0.0f`. Softmax cannot tell them apart. The Mistral and GPT-OSS gates confirm it.

**Lead GPU step (one run per card, each once):**

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 900 ./build/bin/test-backend-ops test -o FLASH_ATTN_EXT -b SYCL0 -p 'nb=1,.*n_bucket=1025' 2>&1 | tee inkling/t30/t30g1-bops-b70.txt
ONEAPI_DEVICE_SELECTOR=level_zero:1 timeout 900 ./build/bin/test-backend-ops test -o FLASH_ATTN_EXT -b SYCL0 -p 'nb=1,.*n_bucket=1025' 2>&1 | tee inkling/t30/t30g1-bops-b50.txt
grep -c 'FLASH_ATTN_EXT.*OK' inkling/t30/t30g1-bops-b70.txt    # 9 cases OK (4 from the loop, the ne3=2 decode, the D=64 decode, the two q_base 0 decodes, D=128 and D=64, and the softcap+ALiBi decode)
grep -c 'not supported' inkling/t30/t30g1-bops-b70.txt         # 0
# ESIMD is on by default, so the two runs above check the ESIMD arm only. One more run checks the VEC arm (a
# different route, not a repeat; GGML_SYCL_FA_FORCE_PATH=vec cannot be used, the forced route is closed to rel ops):
GGML_SYCL_FA_ESIMD=0 ONEAPI_DEVICE_SELECTOR=level_zero:1 timeout 900 ./build/bin/test-backend-ops test -o FLASH_ATTN_EXT -b SYCL0 -p 'nb=1,.*n_bucket=1025' 2>&1 | tee inkling/t30/t30g1-bops-b50-vec.txt
grep -c 'FLASH_ATTN_EXT.*OK' inkling/t30/t30g1-bops-b50-vec.txt    # 9
```

Then the Mistral B70 and GPT-OSS B50 gates, once each. Sample GPU host backing before and after each run.

**Commit:** `ggml/src/ggml-sycl/fattn-esimd-f16.hpp ggml/src/ggml-sycl/fattn-vec-f16.hpp ggml/src/ggml-sycl/fattn.cpp
tests/test-sycl-fattn-rel-bias-source.py`. Message:
`sycl: ESIMD and VEC decode add Inkling's rel bias; SYCL admits single-query rel ops (llama.cpp-j0tt)`.

---

### Task 30g-2: SYCL forced decode arms — XMX-v2 m1n64, gqa and gqa split-first (D=64)

**Track:** C. **Base:** after 30g-1 merged. **Branch:** `task/inkling2-t30g2`. **Depends on:** 30g-1.
**Build target:** `./scripts/sycl-build.sh --dev ggml-sycl`.

**Why.** These three kernels are reached only through `GGML_SYCL_FA_FORCE_PATH`, and only at D=64
(`fattn-xmx-f16-v2.hpp:1303`, `:1621`, `:1904`). Inkling never selects them. They are armed so that a diagnostic
force on a rel op either computes the bias or refuses. This is the design's "30g" list. It is a separate task because it
is a different file from 30g-1 and is only testable under a force.

**What changes.**
1. `fattn-xmx-f16-v2.hpp`.
   - Add `const fattn_rel_args rel,` before `const sycl::nd_item<3> & item` in the three kernels (`:1335`, `:1653`,
     `:1942`).
   - m1n64, after `maskh` (`:1363-1366`):
     `const fattn_rel_row rel_r = fattn_rel_row_at(rel, head, q_abs, sequence);`
   - gqa (`:1683-1687`) and split-first (`:1986-1990`), after `maskh`:
     `const fattn_rel_row rel_r = active ? fattn_rel_row_at(rel, head, q_abs, sequence) : fattn_rel_row{};`
   - In each of the three apply sites (`:1477-1481`, `:1806-1810`, `:2116-2120`), between the softcap and
     `if (maskh) {`:

```cpp
                score += fattn_rel_bias_at(rel_r, kv_abs);  // rel bias, before the mask
```

   - Launchers: `launch_fattn_xmx_v2_decode_m1n64_leaf` (`:1572`), `launch_fattn_xmx_v2_decode_gqa_leaf` (`:2289`)
     and `launch_fattn_xmx_v2_decode_gqa_split_leaf` (`:2344`, the split-first kernel's launcher). Delete 30f's
     assert in all three, capture `const fattn_rel_args rel = params.rel;`, and pass `rel,` before `item` at
     `:1614`, `:2331` and `:2412`. Move the contract's `gqa_split` entry out of NEVER_ARMED with them.
2. `fattn.cpp`, the force block (`:3049`). Replace 30f's `if (force && params.rel.table == nullptr) {` with
   `if (force && (params.rel.table == nullptr || ggml_sycl_fattn_force_path_takes_rel(force))) {`, and above
   `dispatch_ncols`:

```cpp
// The GGML_SYCL_FA_FORCE_PATH names whose kernels add Inkling's rel bias, fallbacks included. A forced rel op with
// any other name takes the normal dispatch. Widened by t30h-1 (the XMX-v2 leaf) and t30h-2 (tile).
static bool ggml_sycl_fattn_force_path_takes_rel(const char * force) {
    static const char * const names[] = {
        "vec", "esimd", "xmx-v2-decode", "xmx-v2-m1n64", "xmx-v2-decode-gqa", "xmx-v2-gqa",
        "xmx-v2-decode-gqa-split-packed", "xmx-v2-decode-gqa-split-packed-k32", "xmx-v2-decode-gqa-split-packed-k16",
        "xmx-v2-gqa-split-packed", "xmx-v2-gqa-split-packed-k32", "xmx-v2-gqa-split-packed-k16",
    };
    for (const char * n : names) {
        if (strcmp(force, n) == 0) {
            return true;
        }
    }
    return false;
}
```

   - Force `"esimd"` reaches `fattn_esimd_f16` for one query, and `can_use_esimd_batched_pp` for more. The batched
     route is closed to rel (30f), so a multi-query forced rel op falls to the normal dispatch.
   - The m1n64, gqa and split names fall back to tile when their kernel declines the shape (`:3132`, `:3154`,
     `:3259`). Tile is armed only in 30h-2. Until then, such a fallback on a rel op hits `launch_fattn_tile_f16`'s 30f
     assert and aborts loudly instead of dropping the bias. That only happens under a diagnostic force.
   - `"onednn"` and `"xmx-v1"` never join the list (R6).
3. `tests/test-sycl-fattn-rel-bias-source.py`: `ARMED = ("esimd", "vec", "m1n64", "gqa")`. Add R6 with its mutant:

```python
def force_names(fattn: str) -> set:
    return set(re.findall(r'"([a-z0-9-]+)"', body(fattn, "static bool ggml_sycl_fattn_force_path_takes_rel(")))


def test_r6_force_names_never_onednn_or_v1():
    names = force_names(FATTN)
    assert names and not names & {"onednn", "xmx-v1"}


def test_mutant_r6():
    m = FATTN.replace('"vec",', '"vec", "onednn",', 1)
    assert force_names(m) & {"onednn"}
```

**RED.** `ARMED` first; R4 fails for `m1n64` and `gqa`.

**GREEN / verification (implementer):** as in 30g-1 (pytest: 30g-1's 23 plus this task's new pins, then build `ggml-sycl test-backend-ops`).

**Gotchas.**
- In gqa and split-first, `head` is `kv_head * gqa_ratio + q_rel` (`:1674`, `:1966`). Inactive sub-groups get an empty
  row, so they never index the table with `head >= ne02`.
- The split-first kernel scores one partition of `XMX_V2_DECODE_BATCH_KV` cells. Its `kv_abs` is already absolute
  (the mask reads `maskh[kv_abs]`), so the same `kv_abs` indexes `rel.kv_pos`.
- The packed-K variants (`PACKED_K`) change only how K is read. The score site is shared.

**Lead GPU step (B70, once per name, D=64 cases only):**

```bash
for p in xmx-v2-m1n64 xmx-v2-gqa xmx-v2-gqa-split-packed; do
  GGML_SYCL_FA_FORCE_PATH=$p ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 900 ./build/bin/test-backend-ops test \
    -o FLASH_ATTN_EXT -b SYCL0 -p 'hsk=64,.*n_bucket=1025' 2>&1 | tee inkling/t30/t30g2-bops-b70-$p.txt
done
```

Expect both D=64 nb=1 cases (q_base 1535 and q_base 0) `OK` in each file. Confirm that the forced kernel ran with
`GGML_SYCL_FA_DISPATCH_DEBUG=1` on every name (`dispatch_debug_kernel` prints `fattn selected [...] <kernel>` to
stderr; `GGML_SYCL_DEBUG` does not gate it). Every name, not the first only: a force that a rel op ignored would fall
to the armed ESIMD decode arm and pass anyway. Measured 2026-11-30 on 8a0f4e258d: 2/2 OK per name, with
`force_xmx_v2_decode_m1n64`, `force_xmx_v2_decode_gqa` and `force_xmx_v2_decode_gqa_split_packed` each selected twice. If a forced name declines the shape and aborts in
`launch_fattn_tile_f16`, that is the backstop working: report it, and do not count it as a pass.

**Commit:** `ggml/src/ggml-sycl/fattn-xmx-f16-v2.hpp ggml/src/ggml-sycl/fattn.cpp
tests/test-sycl-fattn-rel-bias-source.py`. Message:
`sycl: the forced XMX-v2 decode kernels add Inkling's rel bias (llama.cpp-bd21)`.

---

### Task 30h-1: SYCL prompt arm — the XMX-v2 leaf

**Track:** C. **Base:** after 30g-2 merged. **Branch:** `task/inkling2-t30h1`. **Depends on:** 30g-2 (same file).
**Build target:** `./scripts/sycl-build.sh --dev ggml-sycl`.

**Why.** One kernel body, `flash_attn_xmx_v2_f16_kernel_leaf` (`fattn-xmx-f16-v2.hpp:605`), backs every XMX-v2 prompt
variant: `_large`, `_f32sv`, `_f32sv_v8`, ncols 1/2/8/16/32 and TM 8/16. Its one launcher calls it at `:1295`.

**What changes.**
1. Kernel signature: add `const fattn_rel_args rel,` before `const sycl::nd_item<3> & item,` (`:636`).
2. After `sg_q_base` is defined (`:704`) and before the KV-tile loop (`:748`):

```cpp
    // Inkling's rel bias rows of this sub-group's TM queries (fattn-rel.hpp); a row past ne01 is empty
    fattn_rel_row rel_rows[TM];
#    pragma unroll
    for (int r = 0; r < TM; ++r) {
        rel_rows[r] = fattn_rel_row_at(rel, head, ic0 + sg_q_base + r, sequence);
    }
```

3. Phase 4 (`:903-928`). After the softcap and before `if (maskh) {`:

```cpp
                // rel bias, before the mask (ggml_flash_attn_ext_set_rel_bias); cells past ne11 are -FLT_MAX below
                if (kv_start + kv_col + lane < ne11) {
                    lane_QK[r] += fattn_rel_bias_at(rel_rows[r], kv_start + kv_col + lane);
                }
```

4. Launcher `launch_fattn_xmx_v2_f16_leaf` (`:1239`): delete 30f's assert, capture
   `const fattn_rel_args rel = params.rel;`, and pass `rel,` before `item,` at `:1295`.
5. `fattn.cpp` `ggml_sycl_fattn_force_path_takes_rel`: add `"xmx-v2", "xmx-v2-tm16", "xmx-v2-tm8"`. Their tile
   fallbacks (`:3281-3318`) hit tile's assert until 30h-2. 30h-2 adds `"tile"` (`:3346`).
6. `tests/test-sycl-fattn-rel-bias-source.py`: `ARMED = ("esimd", "vec", "m1n64", "gqa", "leaf")`.

**RED.** `ARMED` first; R4 fails for `leaf`.

**GREEN / verification (implementer):** pytest, then build `ggml-sycl`, with the build output captured:

```bash
PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev ggml-sycl 2>&1 | tee "$HOME/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/t30/t30h1-build.txt"
grep -ci 'spill' "$HOME/.claude/tmp/claude-1000/-Apps-llama-cpp/inkling/t30/t30h1-build.txt"   # report the count
```

A nonzero count that names the leaf goes in the report. IGC may stay silent about spills in an AOT build, so a zero
here is not proof; the lead's A/B in 30j is.

**Gotchas.**
- `rel_rows[TM]` costs registers: 24 bytes per row on each lane. At TM=16 that is 384 bytes, which could spill and
  slow every prompt that reaches the leaf, not only Inkling's.
  - Which prompts reach it (30h-1 quality review, llama.cpp-ork9): GPT-OSS's D=64 prompt FA takes the leaf by default
    (`can_use_xmx_v2_d64_batched_pp`, ncols 32, TM 8: 192 bytes per lane). Mistral's prompt FA runs on oneDNN by
    default and never reaches it. The A/B that can show this cost is GPT-OSS pp512 on the B50 and the B70.
  - If the lead's A/B (30j, and the pre-push merged-tree ABBA) shows a GPT-OSS pp512 regression, the fix is to keep only
    `const float * row` and `int32_t q_pos` per row, and the sequence's `kv_pos` pointer once. That also lets
    `kv_pos[kv]` load once per cell instead of TM times. Only a compile-time arm (a template bool or a specialization
    constant) removes the cost entirely; a runtime `if (rel.table)` hoist does not, since the rows stay live.
  - Do it then, not now; the helper API stays.
  - **Executed (Inkling Task 30h-1b, llama.cpp-ldk4).** The pre-push ABBA showed GPT-OSS B50 pp512 -1.5% at d4096 and
    -0.5% at d0. 30h-1b took the compile-time route: the rows, their lookup and the per-cell add compile only into
    the leaf's `has_rel` instantiation, which `launch_fattn_xmx_v2_f16_leaf` runs only for an op with a rel table;
    the other instantiation is the pre-30h-1 leaf body and captures no rel args. A diagnosis A/B of the first commit
    measured +1.3% at d4096; the verdict A/B is in llama.cpp-ldk4. The row trim above no longer concerns ops
    without rel; it remains an option for the rel instantiation's own cost, which 30j measures.
- There is no S4 `-inf` tile skip in this kernel; the design's note about one has nothing to attach to. If one is
  added later, it must read the mask only: the bias never makes a dead cell alive.
- `q_abs >= ne01` rows are set to `-FLT_MAX` before the bias (`:908-911`); `fattn_rel_row_at` also returns an empty
  row for them.

**Lead GPU step:** none of its own. The supports predicate still admits only single-query ops, so no rel prompt op
reaches the leaf until 30h-2. 30h-2's step covers both. Optional: `GGML_SYCL_FA_FORCE_PATH=xmx-v2` with
`-p 'nb=16,.*n_bucket'` would still print "not supported", so it proves nothing. Do not run it.

**Commit:** `ggml/src/ggml-sycl/fattn-xmx-f16-v2.hpp ggml/src/ggml-sycl/fattn.cpp
tests/test-sycl-fattn-rel-bias-source.py`. Message:
`sycl: the XMX-v2 prompt kernel adds Inkling's rel bias (llama.cpp-ork9)`.

---

### Task 30h-2: SYCL prompt arm — tile; SYCL admits every rel op

**Track:** C. **Base:** after 30h-1 merged. **Branch:** `task/inkling2-t30h2`. **Depends on:** 30h-1.
**Build target:** `./scripts/sycl-build.sh --dev ggml-sycl`.

**Why.**
- Tile takes D=128 batches of 2-7 queries (`fattn.cpp:3257-3265`), every shape without XMX, FP8 K/V outside XMX-v2,
  and the forced decode names' fallbacks.
- With tile armed, every route the supports check admits adds the bias.

**What changes.**
1. `fattn-tile-f16.hpp`.
   - Kernel signature (`:66-89`): add `const fattn_rel_args rel,` before `const sycl::nd_item<3> & item,`.
   - In the `q_idx` loop, after `if (ic0 + q_idx >= ne01) continue;` (`:230`):

```cpp
            // Inkling's rel bias row of this query and head (fattn-rel.hpp)
            const fattn_rel_row rel_r = fattn_rel_row_at(rel, head, ic0 + q_idx, sequence);
```

   - Between the softcap (`:247-250`) and the mask (`:255-258`):

```cpp
                    // rel bias, before the mask (ggml_flash_attn_ext_set_rel_bias)
                    dot += fattn_rel_bias_at(rel_r, kv_start + k_idx);
```

   - Launcher (`:419-480`): delete 30f's assert, capture `const fattn_rel_args rel = params.rel;`, and pass `rel,`
     before `item,` (`:471`).
2. `fattn.cpp` `ggml_sycl_fattn_rel_routes_ready` becomes:

```cpp
static bool ggml_sycl_fattn_rel_routes_ready(const ggml_tensor * dst) {
    // t30h-2: every route the supports check admits adds the bias; oneDNN, ESIMD batched, XMX-v1 and paged V2 are
    // closed to a rel op at dispatch, and DPAS and D=512 decline it in this check (ticket R)
    (void) dst;
    return true;
}
```

3. `fattn.cpp` `ggml_sycl_fattn_force_path_takes_rel`: add `"tile"`.
4. `tests/test-sycl-fattn-rel-bias-source.py`: `ARMED = ("esimd", "vec", "m1n64", "gqa", "leaf", "tile")`. Add R5:

```python
def routes_ready_is_true(fattn: str) -> bool:
    b = body(fattn, "static bool ggml_sycl_fattn_rel_routes_ready(")
    return bool(re.search(r"return\s+true\s*;", b)) and "return false" not in b


def test_r5_all_armed():
    assert set(ARMED) == set(LAUNCHERS) - set(NEVER_ARMED)
    assert routes_ready_is_true(FATTN)


def test_mutant_r5():
    assert not routes_ready_is_true(FATTN.replace("return true;", "return false;", 1))
```

**RED.** R5 plus `ARMED` first; R4 fails for `tile` and R5 fails.

**Executed (Inkling Task 30h-2, llama.cpp-baft): what was done differently.**
- The tile arm is compile-time from the start, not the runtime arm of item 1 (owner decision). 30h-1's runtime arm in
  the XMX-v2 leaf cost GPT-OSS D=64 prompt FA on the B50 although GPT-OSS has no rel table; 30h-1b fixed it with a
  compile-time flag (numbers: 30h-1's gotcha note above and llama.cpp-ldk4). `flash_attn_tile_f16_kernel` takes a
  `bool has_rel` template parameter with no default. The row (an empty struct without the flag), its lookup and the
  per-cell add exist only under `if constexpr (has_rel)`. `launch_fattn_tile_f16` runs the `has_rel` instantiation
  exactly for an op with a rel table, through `run_tile` with one lambda per arm, so the other kernel captures no rel
  args.
- The contract pins the tile arm as 30h-1b pinned the leaf: the flag without a default, the add's and the lookup's
  places under `if constexpr (has_rel)`, every rel use inside those blocks, the launcher's pick and the non-rel
  kernel's capture, each with mutants. The leaf's flag, launch and capture helpers are generalized so tile reuses
  them.
- R5's mutant edits the predicate's own body: the plan's `FATTN.replace("return true;", ...)` hits the first
  `return true;` in `fattn.cpp`, which is not the predicate's. R2's decode-only pin and its two mutants are deleted
  (R5 replaces them). R6's early-tile mutant becomes a dropped-tile mutant; the tile refusal mutant now targets ESIMD
  batched.
- `routes_ready`'s comment cites llama.cpp-7bwl for "ticket R", and says DPAS and D=512 decline a rel op in the
  supports check (through `ggml_sycl_fattn_has_rows_rel_or_paged_sources`), not in the predicate.
- Also touched: `tests/test-sycl-window-path-submit-census-source.py` (the tile submit is now keyed
  `launch_fattn_tile_f16/run_tile`) and the static-storage inventory CSV (line numbers only).
- The test-backend-ops generator emits 33 cases with `n_bucket=1025` (20 + 4 + 5 + 1 + 3); the tracker's "32" is a
  miscount.

**GREEN / verification (implementer):** pytest (30g-2's count plus this task's new pins), then build `ggml-sycl test-backend-ops`.

**Gotchas.**
- The mask stride in tile is `ne30` (`:257`). The bias indexes cells by `kv_start + k_idx`, not by a stride.
- With the predicate `true`, a rel op that oneDNN, ESIMD batched, XMX-v1 or paged V2 would have taken falls through
  to XMX-v2 or tile. Check that the fall-through for Inkling's prompt shape (D=128, ne01=512) lands on the leaf, and
  that `GGML_SYCL_DEBUG=1` prints `xmx_v2` (lead GPU step).

**Lead GPU step (each run once, per card):**

```bash
for sel in 0 1; do
  ONEAPI_DEVICE_SELECTOR=level_zero:$sel timeout 900 ./build/bin/test-backend-ops test -o FLASH_ATTN_EXT -b SYCL0 \
    -p 'n_bucket=1025' 2>&1 | tee inkling/t30/t30h2-bops-$sel.txt
done
grep -c 'not supported' inkling/t30/t30h2-bops-0.txt    # 0
```

All 33 cases `OK` on both cards: n_tok 7 runs tile, 16/32/512 run XMX-v2 (B70 and B50 both have XMX), and 1 runs
ESIMD/VEC. Then on the B70 only, `GGML_SYCL_DEBUG=1` on one nb=512 case confirms the kernel name. Then the Mistral B70
and GPT-OSS B50 gates, once each.

**Commit:** `ggml/src/ggml-sycl/fattn-tile-f16.hpp ggml/src/ggml-sycl/fattn.cpp
tests/test-sycl-fattn-rel-bias-source.py`. Message:
`sycl: tile adds Inkling's rel bias; SYCL admits every rel op its routes carry (llama.cpp-baft)`.

---

### Task 30i: The llama switch — Inkling's attention reads the bias inside flash attention

**Track:** D. **Base:** after 30a, 30d and 30h-2 merged. **Branch:** `task/inkling2-t30i`.
**Depends on:** 30a, 30d, 30h-2. **Build target:** `./scripts/sycl-build.sh --dev llama test-inkling2-rel-attn-alloc`.

**Why.** With FA on, the graph stops building the three 48 GiB tensors. The table goes into the op and the mask
stays the raw F16 one. With FA off, the dense path stays exactly as it is.

**What changes.**
1. `src/llama-graph.h`.
   - Above `class llm_graph_context` (find `struct llm_graph_context {` or the class head), add:

```cpp
// Inkling's relative-position bias, read inside flash attention (ggml_flash_attn_ext_set_rel_bias)
struct llm_graph_attn_rel {
    ggml_tensor * table;  // F32 [n_bucket, n_head, n_tokens/n_stream, n_stream]
    ggml_tensor * q_pos;  // I32 [n_tokens/n_stream, n_stream]
    ggml_tensor * kv_pos; // I32 [n_kv, n_stream], -1 for an empty cell
};
```

   - `build_attn_mha` declaration (`:1338-1349`): add a trailing `const llm_graph_attn_rel * rel = nullptr`.
   - `llm_graph_input_mem_hybrid_iswa_rel` (`:782-822`). Its comment becomes:
     `// the KQ masks are always dense (rows == nullptr). With flash attention the op reads the bias at the distance from the query position to the cell position; without it the bias is gathered by distance into a dense per-head mask.`
     Add the members:

```cpp
    // without flash attention: distance from the token to the cell, extent for the empty, future and more distant cells
    ggml_tensor * self_rel_pos     = nullptr; // I32 [n_kv,     n_batch]
    ggml_tensor * self_rel_pos_swa = nullptr; // I32 [n_kv_swa, n_batch]

    // with flash attention: the positions the op takes the distance between
    ggml_tensor * self_q_pos      = nullptr; // I32 [n_batch/n_stream, n_stream]
    ggml_tensor * self_kv_pos     = nullptr; // I32 [n_kv,     n_stream], -1 for an empty cell
    ggml_tensor * self_kv_pos_swa = nullptr; // I32 [n_kv_swa, n_stream]
```

   - The rel `build_attn` overload declaration (`:1546-1559`): the comment becomes
     `// rel_table: the bias of each (token, head) per distance, the last column for an empty, future or more distant cell`.
     Replace the parameter `ggml_tensor * kq_b, // [n_kv, ...]` with
     `ggml_tensor * rel_table, // [n_bucket, n_head_q, n_tokens]`.
2. `src/llama-graph.cpp` `build_attn_mha` (`:3118`).
   - Add the trailing parameter `const llm_graph_attn_rel * rel` (no default in the definition).
   - In the FA branch, after `ggml_flash_attn_ext_add_sinks(cur, sinks);` (`:3209`):

```cpp
        if (rel) {
            GGML_ASSERT(kv_rows == nullptr);
            ggml_flash_attn_ext_set_rel_bias(cur, rel->table, rel->q_pos, rel->kv_pos);
        }
```

   - At the start of the non-FA `else` branch, add
     `GGML_ASSERT(rel == nullptr && "the rel bias is read only by flash attention");`.
3. `build_attn_iswa_impl` (`:3727`): add a trailing `const llm_graph_attn_rel * rel = nullptr`. Pass `rel` as the last
   argument of `gctx.build_attn_mha(...)` (`:3808`). The plain iswa caller (`:3849`) is unchanged.
4. `build_inp_mem_hybrid_iswa_rel` (`:4391-4434`). Replace the two `self_rel_pos` blocks with:

```cpp
    const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;  // as build_attn_inp_kq_mask

    if (cparams.flash_attn) {
        inp->self_q_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, ubatch.n_tokens/n_stream, n_stream);
        ggml_set_input(inp->self_q_pos);
        ggml_set_name(inp->self_q_pos, "attn_inp_q_pos");

        inp->self_kv_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv(), n_stream);
        ggml_set_input(inp->self_kv_pos);
        ggml_set_name(inp->self_kv_pos, "attn_inp_kv_pos");

        inp->self_kv_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv(), n_stream);
        ggml_set_input(inp->self_kv_pos_swa);
        ggml_set_name(inp->self_kv_pos_swa, "attn_inp_kv_pos_swa");
    } else {
        // the two self_rel_pos tensors, as before
    }
```

   The `else` holds the two existing `self_rel_pos` / `self_rel_pos_swa` blocks, moved unchanged.
5. The rel overload body (`:4436-4470`):

```cpp
    const bool is_swa = hparams.is_swa(il);

    auto * inp_attn = inp->get_attn();

    const auto & attn_mask = is_swa ? inp_attn->self_attn_mask_swa : inp_attn->self_attn_mask;

    // TODO: support kv_rows - the positions would follow the kv_rows cell lists
    GGML_ASSERT(attn_mask.rows == nullptr);

    const int64_t n_stream = attn_mask.raw->ne[3];

    if (cparams.flash_attn) {
        // the op reads row (token, head) of the table at the distance to each cell; the mask stays the raw one
        llm_graph_attn_rel rel;
        rel.table  = ggml_reshape_4d(ctx0, rel_table, rel_table->ne[0], rel_table->ne[1], rel_table->ne[2]/n_stream, n_stream);
        rel.q_pos  = inp->self_q_pos;
        rel.kv_pos = is_swa ? inp->self_kv_pos_swa : inp->self_kv_pos;

        return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, wo_s, q_cur, k_cur, v_cur, nullptr, attn_mask.raw, nullptr, sinks, nullptr, kq_scale, il, &rel);
    }

    // without flash attention: the bias gathered by distance into a mask per head
    ggml_tensor * rel_pos = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

    const int64_t n_head   = rel_table->ne[1];
    const int64_t n_tokens = rel_table->ne[2];
    const int64_t n_kv     = rel_pos->ne[0];

    ggml_tensor * kq_b = ggml_get_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, rel_table, 1, 0, 2, 3)), rel_pos);
    kq_b = ggml_reshape_4d(ctx0, kq_b, n_head, n_kv, n_tokens/n_stream, n_stream);
    kq_b = ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 2, 0, 1, 3));
    cb(kq_b, "kq_b", il);

    ggml_tensor * kq_mask = attn_mask.raw;
    if (kq_mask->type != GGML_TYPE_F32) {
        kq_mask = ggml_cast(ctx0, kq_mask, GGML_TYPE_F32);
    }
    kq_mask = ggml_add(ctx0, kq_b, kq_mask);
    cb(kq_mask, "kq_mask_rel_pos", il);

    return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, wo_s, q_cur, k_cur, v_cur, nullptr, kq_mask, nullptr, sinks, nullptr, kq_scale, il);
```

6. `set_input` and `can_reuse` (`:1407-1490`):
   - `set_input`: guard each `self_rel_pos*` call with `if (self_rel_pos && self_rel_pos->buffer)`. Add:

```cpp
    if (self_q_pos && self_q_pos->buffer) {
        GGML_ASSERT(ggml_nelements(self_q_pos) == ubatch->n_tokens);
        ggml_backend_tensor_set(self_q_pos, ubatch->pos, 0, ggml_nbytes(self_q_pos));
    }
    if (self_kv_pos && self_kv_pos->buffer) {
        attn_ctx->get_base()->set_input_kv_pos(self_kv_pos, ubatch);
    }
    if (self_kv_pos_swa && self_kv_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_kv_pos(self_kv_pos_swa, ubatch);
    }
```

   - `can_reuse`: wrap the four `self_rel_pos*` lines in `if (self_rel_pos) { ... }` / `if (self_rel_pos_swa) { ... }`.
     Add:

```cpp
    if (self_q_pos) {
        res &= ggml_nelements(self_q_pos) == params.ubatch.n_tokens;
        res &= self_kv_pos->ne[0]     == attn_ctx->get_base()->get_n_kv();
        res &= self_kv_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
        res &= self_kv_pos->ne[1] == self_q_pos->ne[1] && self_kv_pos_swa->ne[1] == self_q_pos->ne[1];
        res &= self_q_pos->ne[1] == (params.cparams.kv_unified ? 1 : params.ubatch.n_seqs_unq);
    }
```

7. `src/llama-kv-cache.h`: declare `void set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const;` next
   to `set_input_relative_pos`, in `llama_kv_cache` (`:351`) and `llama_kv_cache_context` (`:560`).
   `src/llama-kv-cache.cpp`, after `set_input_relative_pos` (`:2296`):

```cpp
// the position of each cell of the K/V view per stream, -1 for an empty cell; the stream of a row is the one of its
// first token, as in set_input_kq_mask
void llama_kv_cache::set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[1];
    GGML_ASSERT(ubatch->n_tokens % n_stream == 0);
    const int64_t n_tps = ubatch->n_tokens / n_stream;
    std::vector<int32_t> data(n_kv * n_stream);
    for (int64_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[s*n_tps][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            data[s*n_kv + j] = cells.is_empty(j) ? -1 : (int32_t) cells.pos_get(j);
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}
```

   Add the forwarder after `:3408`:
   `void llama_kv_cache_context::set_input_kv_pos(ggml_tensor * dst, const llama_ubatch * ubatch) const { kv->set_input_kv_pos(dst, ubatch); }`
   (formatted like its neighbour).
8. `src/models/inkling2.cpp` (`:355-379`).
   - Delete the `rel_pos`, `n_stream` and `n_kv` locals (`:355-358`), the permute/cont (`:368`) and the gather block
     (`:370-373`).
   - After the `ggml_sub` (`:367`), add `cb(table, "rel_table", il);`.
   - Pass `table` where `kq_b` was passed (`:377-379`).
   - Change the comment above the `ggml_mul_mat` to:
     `// the bias of each (token, head) per distance: r projected on the bias table, with a zero column for the cells past the extent; the attention reads it at the distance to each cell`.
   - If the `attn` local (used only for `n_stream`) is now unused, delete it.
9. `tests/test-inkling2-rel-attn-alloc.cpp` (30a) gains the fused arm:

```cpp
// The graph after llama.cpp-akc9: the table goes into flash attention (ggml_flash_attn_ext_set_rel_bias), the mask is
// the raw F16 one, and the positions are two small inputs.
static ggml_tensor * build_fused(ggml_context * ctx, const layer_weights & w) {
    ggml_tensor * q      = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, N_TOK, N_HEAD, 1), "q");
    ggml_tensor * r      = input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_REL, N_HEAD, N_TOK), "r");
    ggml_tensor * t_sink = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_HEAD, N_TOK), "sink_logit");
    ggml_tensor * mask   = input(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_KV, N_TOK, 1, 1), "attn_inp_kq_mask");
    ggml_tensor * q_pos  = input(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_TOK, 1), "attn_inp_q_pos");
    ggml_tensor * kv_pos = input(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_KV, 1), "attn_inp_kv_pos");
    ggml_tensor * sinks  = input(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_HEAD), "sinks");

    ggml_tensor * table = ggml_mul_mat(ctx, ggml_pad(ctx, w.rel_bias, 0, 1, 0, 0), r);
    table               = ggml_sub(ctx, table, ggml_reshape_3d(ctx, t_sink, 1, N_HEAD, N_TOK));
    table               = ggml_reshape_4d(ctx, table, N_EXTENT + 1, N_HEAD, N_TOK, 1);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, w.k, w.v, mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    ggml_flash_attn_ext_set_rel_bias(out, table, q_pos, kv_pos);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}
```

   In `main`, after the dense check:

```cpp
    const size_t fused = measure(build_fused, w, "fused (llama.cpp-akc9)");
    std::printf("fused: %.1f MiB, %.1fx smaller than dense\n", fused / MIB, (double) dense / fused);
    // the raw F16 mask (1 GiB) is the largest tensor left
    CHECK(fused < (size_t) 2 * 1024 * 1024 * 1024);
```

10. New `tests/test-inkling2-rel-switch-source.py`, registered with `LABEL "python;source-assert"`:

```python
"""Source contract: with flash attention, Inkling's bias is read inside the op, and no dense bias is built
(llama.cpp-akc9). Host-only: reads sources.

  S1. models/inkling2.cpp gathers nothing and names no distance input: it hands the table to build_attn;
  S2. the rel build_attn overload's flash-attention branch passes a llm_graph_attn_rel and gathers nothing;
  S3. build_attn_mha attaches the rel bias to the FLASH_ATTN_EXT it builds;
  S4. the input builds the distance tensors only without flash attention, the positions only with it.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def block_after(text: str, opener: str) -> str:
    start = text.find(opener)
    if start < 0:
        return ""
    i = text.find("{", start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return ""


INKLING = strip_comments((ROOT / "src/models/inkling2.cpp").read_text())
GRAPH = strip_comments((ROOT / "src/llama-graph.cpp").read_text())
REL_OVERLOAD = "llm_graph_context::build_attn(\n        llm_graph_input_mem_hybrid_iswa_rel * inp,"
REL_INPUT = "llm_graph_context::build_inp_mem_hybrid_iswa_rel("
MHA = "ggml_tensor * llm_graph_context::build_attn_mha("


def s1(inkling: str) -> bool:
    return "ggml_get_rows" not in inkling and "self_rel_pos" not in inkling


def s2(graph: str) -> bool:
    fa = block_after(block_after(graph, REL_OVERLOAD), "if (cparams.flash_attn)")
    return bool(fa) and "&rel" in fa and "ggml_get_rows" not in fa


def s3(graph: str) -> bool:
    return "ggml_flash_attn_ext_set_rel_bias(cur, rel->table, rel->q_pos, rel->kv_pos)" in block_after(graph, MHA)


def s4(graph: str) -> bool:
    body = block_after(graph, REL_INPUT)
    fa = block_after(body, "if (cparams.flash_attn)")
    rest = body.replace(fa, "", 1)
    return '"attn_inp_kv_pos"' in fa and '"attn_inp_rel_pos"' not in fa and '"attn_inp_kv_pos"' not in rest


def test_s1():
    assert s1(INKLING)


def test_s2():
    assert s2(GRAPH)


def test_s3():
    assert s3(GRAPH)


def test_s4():
    assert s4(GRAPH)


def test_mutants():
    assert not s1(INKLING + " ggml_get_rows(ctx0, table, rel_pos); ")
    fa = block_after(block_after(GRAPH, REL_OVERLOAD), "if (cparams.flash_attn)")
    assert not s2(GRAPH.replace(fa, fa.replace("&rel", "nullptr"), 1))
    assert not s3(GRAPH.replace("ggml_flash_attn_ext_set_rel_bias(cur,", "(void)(cur,", 1))
    assert not s4(GRAPH.replace('"attn_inp_kv_pos"', '"attn_inp_kv_pos_x"', 1))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
```

   `REL_OVERLOAD` must match the definition's first two lines exactly as the file has them at `:4447-4448`. Copy them
   from the file and check `test_s2` fails on the base before the edit.

**RED.** The switch contract first: S1, S2, S3 and S4 fail on the 30h-2 tree. Then the fused arm in the alloc test:
it compiles, and fails only if the fused graph is not small.

**Executed (Inkling Task 30i, llama.cpp-akc9): what was done differently.**
1. S1 as written above is false on every tree: `build_output` keeps its `ggml_get_rows(ctx0, cur, inp_out_ids)`
   (`src/models/inkling2.cpp:422`), which is not the bias. S1 reads `build_layer` only and also requires the table to
   be what `build_attn` gets (`"table, sinks"`). Its mutant puts the gather inside `build_layer`; a second mutant
   passes `kq_b`. On the 30h-2 tree S1-S4 fail (4 failed, 1 passed); after the switch, 5 passed.
2. `attn` was not a local but a member of `llama_model_inkling2::graph` in `src/models/models.h`. With no reader left,
   the member and its assignment in `build_inputs` are removed, so `models.h` joins the commit.
3. In the FA-off gather (`llama-graph.cpp`, the rel `build_attn`), the local `n_tokens` would hide
   `llm_graph_context::n_tokens`; it is `n_tps = rel_table->ne[2] / n_stream`. Same ops in the same order as the old
   gather in `inkling2.cpp`. The F16 cast of the biased mask is gone because that branch no longer runs under FA.
4. `build_attn_mha` calls `ggml_flash_attn_ext_set_n_kv_max` right after `ggml_flash_attn_ext_add_sinks`; the rel bias
   is attached between the two.
5. The comment on `set_input_kv_pos` names `set_input_attn_mask`; there is no `set_input_kq_mask`.
6. Lines over 120 columns are wrapped: the input class comment in `llama-graph.h`, the `rel.table` reshape and the FA
   return in the rel overload, and the moved `self_rel_pos_swa` line. The new struct and members put two spaces
   before `//` (clang-format's form). The plan's `git grep '"kq_b"'` finds the FA-off gather and 30a's dense baseline
   node in `tests/test-inkling2-rel-attn-alloc.cpp`, nothing else.
7. Format: the new widest parameter type (`const llm_graph_attn_rel *`) moved the name column of `build_attn_mha`'s
   definition and `build_attn_iswa_impl`. Both lists take clang-format-19's form (owner ruling: re-aligning a whole
   list for a new widest type is the file's style). `clang-format-19 --dry-run` counts, base to now: `llama-graph.cpp`
   1237 to 1194, `llama-graph.h` 846 to 844, `llama-kv-cache.h` 131 to 131, `llama-kv-cache.cpp` 541 to 541,
   `inkling2.cpp` 249 to 245, `models.h` 1165 to 1163, the alloc test 0 to 0.

Measured (host, gallocr): `fused (llama.cpp-akc9): compute buffer 1088.9 MiB`, 93.2x smaller than dense (101479.0
MiB). The FA auto probe builds an FA graph, which now carries rel ops; SYCL admits them after 30h-2, so it prints
`Flash Attention enabled`, and a device that declined one would print the "executes on CPU" WARN and keep FA on.

Quality r1: S4 pins all five input names with one mutant per clause (10; each killed by its own clause only) and
S1/S2 gain mutants for `self_rel_pos` and the FA-branch gather (6 passed, not the 5 below); the fused CHECK has a floor
of mask plus table (fails at 1036.0 MiB with `set_rel_bias` dropped); the always-true `ne[1]` reuse check is deleted;
the kv_rows assert has a message; the `set_input_kv_pos` comment is exact; `build_attn_mha`'s declaration is realigned
(`llama-graph.h` 846 to 823).

**GREEN / verification (implementer):**

```bash
cd "$WT"
~/miniconda3/bin/python3 -m pytest -q tests/test-inkling2-rel-switch-source.py    # 5 passed
PATH=$HOME/miniconda3/bin:$PATH ./scripts/sycl-build.sh --dev llama test-inkling2-rel-attn-alloc test-flash-attn-rel-bias
source /opt/intel/oneapi/setvars.sh --force
ctest --test-dir build -R '^(test-inkling2-rel-attn-alloc|test-inkling2-rel-switch-source|test-flash-attn-rel-bias)$' --output-on-failure -V
# expect "fused (llama.cpp-akc9): compute buffer <~1100> MiB" and "fused: ... x smaller than dense"
git grep -n '"kq_b"' -- src tools tests   # only the FA-off gather in llama-graph.cpp
clang-format-19 --dry-run src/llama-graph.cpp 2>&1 | grep -c 'llama-graph.cpp:'    # compare with the base count
```

**Gotchas.**
- `cparams.flash_attn` is final when graphs are built: the auto probe (`llama-context.cpp:2418-2430`) runs first.
  The probe builds a graph with FA on, so it now sees rel FA ops. On SYCL after 30h-2 they are supported. Where a
  device declines one, the probe logs a CPU gap and keeps FA on (`:2418-2430`); it does not turn FA off. Read that
  code once and report what the probe prints for Inkling.
- The table is contiguous after `ggml_sub` (a new tensor), so `ggml_reshape_4d` is a view. Token `i` of stream `s` is
  row `s*n_tps + i`, the order the mask and `q` (`build_attn_mha`'s `ggml_view_4d`, `:3137`) use.
- `ubatch->pos` holds `n_tokens` positions first (M-RoPE would add more; Inkling has one per token). `q_pos` takes
  the first `n_tokens`.
- `set_input_relative_pos` (`llama-kv-cache.cpp:2284`) stays: FA-off uses it.
- The FA-off path's per-head mask stays F32. Before this task it was cast to F16 only under FA, so FA-off arithmetic
  is unchanged.
- The cb names change under FA: no `kq_b` and no `kq_mask_rel_pos` nodes, and a new `rel_table`. A debug script that
  keyed on `kq_b` (check `inkling/lead/*.py` with `grep -l kq_b`) needs the new name. Report any you find; do not edit
  the lead's scripts.

**Lead GPU step (model runs, each once; the first pair loads the model on the CPU only, still lead-only):**
1. CPU reference, FA on against FA off, on the CPU only: identical greedy tokens are expected but not guaranteed
   (F32 table vs a once-rounded F16 mask). Record the first divergence if any.

```bash
timeout 900 ./build/bin/llama-completion -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf --device none -c 8192 -no-cnv \
  -fa on  -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0 > inkling/t30/t30i-cpu-fa-on.txt 2>&1
timeout 900 ./build/bin/llama-completion -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf --device none -c 8192 -no-cnv \
  -fa off -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0 > inkling/t30/t30i-cpu-fa-off.txt 2>&1
grep -cE '^ ?1, 2, 3, 4, 5, 6, 7, 8, 9, 10' inkling/t30/t30i-cpu-fa-on.txt inkling/t30/t30i-cpu-fa-off.txt   # 1 and 1
```

2. `ONEAPI_DEVICE_SELECTOR=level_zero:0,1 timeout 900 ./build/bin/test-llama-archs -a inkling2_loop; echo "rc=$?"`
   (rc=0; `grep -c 'roundtrip not bit-exact'` = 0).

**Commit:** `src/llama-graph.h src/llama-graph.cpp src/llama-kv-cache.h src/llama-kv-cache.cpp src/models/inkling2.cpp
tests/test-inkling2-rel-attn-alloc.cpp tests/test-inkling2-rel-switch-source.py tests/CMakeLists.txt`. Message:
`llama: with flash attention Inkling's rel bias is read inside the op; no dense per-head mask (llama.cpp-akc9)`.

---

## End-to-End Validation (lead, Task 30j)

**Owner:** lead only. **Tree:** `feat/inkling2` with 30a-30i merged, a full build (`./scripts/sycl-build.sh`).
**Base for the A/B:** `db401488b3` (the commit before Task 30's first commit), built in `inkling/wt-base-t30`.
Evidence goes to `docs/backend/data/inkling2/t30-*` and is committed with the closing docs commit.

Steps 3-9 are **lead GPU steps**. Before each device run: `uptime`, `pgrep -af 'codescout|ninja|icpx|ffmpeg'`, take `GPU.lock` with `sycl_lock_take`,
and wait for GPU host backing `< 30 GiB`. Sample it again about 5 s after the run. Each command below runs once.

1. Backend check: `grep -E '^GGML_SYCL:' build/CMakeCache.txt` (`BOOL=ON`),
   `ldd build/bin/llama-completion | grep -cE 'libggml-sycl|libsycl'` (>= 2).
2. Host-only sweep on the merged tree: the two fixed Python sweeps the merge gate uses, plus
   `ctest --test-dir build -R '^(test-flash-attn-rel-bias|test-flash-attn-rel-bias-decline-source|test-inkling2-rel-attn-alloc|test-inkling2-rel-switch-source|sycl-fattn-rel-bucket|test-sycl-fattn-rel-bias-source|test-sycl-fattn-src-slots-source)$' --output-on-failure`
   (7/7).
3. `ONEAPI_DEVICE_SELECTOR=level_zero:0,1 timeout 900 ./build/bin/test-llama-archs -a inkling2_loop; echo "rc=$?"`
   (rc=0).
4. `test-backend-ops` on both cards, `-p 'n_bucket=1025'` (the 30h-2 command), if 30h-2's run predates any later merge
   into `fattn*`.
5. Default-context loads, no `-c`, on each card:

```bash
GGML_SYCL_MOE_MULTI_GPU=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 900 ./build/bin/llama-completion \
  -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -no-cnv -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0 \
  > docs/backend/data/inkling2/t30-default-ctx-b70.txt 2>&1; echo "rc=$?"
```

   And the same with `level_zero:1` into `t30-default-ctx-b50.txt`.
   - Pass: the compute-buffer line no longer shows the 150,637.7 MiB term, and the load either completes or refuses
     on the next blocker by name.
   - The expected blocker is KV room (Known limits). Record the refusal text and the sizes it names. File a ticket
     with them.
   - A load that completes also runs the count gate: `grep -cE '^ ?1, 2, 3, 4, 5, 6, 7, 8, 9, 10'` = 1.
6. Count gate at `-c 8192`: `scripts/sycl-canonical-gates.sh --gate inkling --selector level_zero:0`, and the same with
   `level_zero:1`. PASS on both.
   - If step 5 completed on a card, its 15 tokens must equal the `-c 8192` tokens on that card. Compare the
     continuation text byte for byte.
7. Speed, interleaved ABBA against the base: `inkling/lead/t7a/abba.sh <base tree> <new tree> t30`. That is
   `llama-bench -p 512 -n 128` at `-c 8192` on the B70 for Inkling, Mistral and GPT-OSS. Scoring is fixed in the script:
   - Inkling pp is REAL-UP or NOISE. The dense gather was a real cost, so a NOISE result is acceptable; REAL (down)
     blocks the merge.
   - Mistral and GPT-OSS cells are NOISE or better. They carry no rel op; a REAL there points at the leaf's
     `rel_rows[TM]` registers (30h-1 gotcha).
     - Executed: Inkling Task 30h-1b (llama.cpp-ldk4) compiles the leaf's rel arm only into a `has_rel` instantiation,
       so an op with no rel table no longer carries those registers. A/B result: recorded in llama.cpp-ldk4 by the
       lead.
8. Long-prompt arm: `llama-completion` with `-f docs/backend/data/inkling2/prompt-1208.txt -c 8192 -n 64 --seed 42
   --temp 0 -no-cnv`, base and new, B70, once each, interleaved (base, new). Record the prompt t/s from the timing line
   and whether the continuation stays coherent. If the text differs, record where it first diverges (Known limits:
   F32 bias vs the F16-rounded mask).
9. Mistral B70 and GPT-OSS B50 correctness gates (CLAUDE.md commands), once each.
10. `journalctl -k --since "1 hour ago" --no-pager | grep -iE 'GT reset|guc_id|CAT error|GPU hang'`: empty.
11. Commit the evidence files, a row in `docs/backend/sycl-perf-baselines.md` for Inkling only if step 7 is REAL-UP
    (Mistral and GPT-OSS baselines do not move), and the plan's acceptance block.

### Executed (lead, 2026-12-02, on `dcce9cda2c` = fork/master; base `db401488b3` in `inkling/wt-base-t30`)

Evidence: `docs/backend/data/inkling2/t30-device-dcce9cda2c.txt`, `t30-default-ctx-b70.txt`, `t30-default-ctx-b50.txt`,
`t30-speed-abba-dcce9cda2c.txt`.

1. PASS. `GGML_SYCL:BOOL=ON`, 2 SYCL libraries.
2. PASS. The seven rel-bias ctests pass, 7/7. The two fixed sweeps ran on `c646b4d052` (the same Task 30 content) with
   only the three known reds.
3. Not run. `inkling2_loop` faults the card on trees without Task 30 as well (llama.cpp-wu9h).
4. Covered by 30h-2's run: `FLASH_ATTN_EXT n_bucket=1025` passed 33/33 on both cards, with a binary built after the
   last `fattn*` commit. No `fattn*` file changed after it.
5. As expected. The 150,637.7 MiB term is gone on both cards: the compute slot is 1095.7 MiB on the B70 and
   935.0 MiB on the B50. The load then fails on KV room:
   - B70: 28,672 MB of host KV over 7 demoted layers.
   - B50: 32,768 MB over 8 layers.
   - On both, a 2 GiB `SYCL_KV_Host` host-pinned allocation fails.
   Filed as llama.cpp-ri1g.
6. PASS, with the chat count gate on the B50, the B70 and both cards (`w-pushgate-dcce`). Step 5 completed on
   neither card, so there was nothing to compare.
7. ABBA, 8 reps, 0 of 238 busy samples:
   - Inkling B70 pp512: 752 → 801 t/s, REAL-UP.
   - Inkling B70 tg128: 31.4 → 31.9 t/s, REAL-UP.
   - Mistral B70: NOISE.
   - GPT-OSS B50: MIXED within 0.5%. In the earlier ABBA against master `d4afdf0442` it was flat.
   - Inkling B50 tg128: 13.33 → 12.90 t/s, REAL down, about -3%. The range also holds master merges and 0194, so this
     is filed for a bisect (llama.cpp-3x8s), not charged to Task 30.
8. B70, `prompt-1208.txt`: prompt 444.5 → 482.1 t/s, decode 28.6 → 29.3 t/s. The 64-token text is identical.
9. PASS: Mistral B70 and GPT-OSS B50 (`w-pushgate-dcce`).
10. Clean: no GT reset, CAT error or GPU hang.
11. This block, and the Inkling B70 rows in `docs/backend/sycl-perf-baselines.md`.

---

## Known limits

- **The next blocker at 1M is KV room.**
  - Full-attention KV is 8 cache slots × 4 GiB = 32 GiB at 1,048,576 cells, beside 21.3 GiB of weights. That does
    not fit the B70's ~32.6 GB, let alone the B50.
  - Task 30 removes the compute term (150,637.7 MiB to ~1 GiB). It does not make the default context load. 30j
    records the refusal and files it.
  - Host-demoted full-attention layers then run their attention on the CPU, which is why 30d's arm is a production
    path.
- **Tokens can move against the old path.** The old FA path rounded bias + mask to F16 once per cell. The new one adds
  the F32 bias inside the op. Correctness anchors on the CPU arm (30d) and test-backend-ops (NMSE 5e-4), not on the old
  token stream.
- **The gather cost moved into the kernels.** Each score now reads `kv_pos[kv]` and one table entry, an extra
  indexed load per cell. The 30j A/B measures it. A follow-up could stage the sequence's `kv_pos` in SLM per KV tile in
  the XMX-v2 leaf.
- **Routes without a rel arm** (ticket R): oneDNN SDPA, ESIMD batched D=64, XMX-v1, paged V2 and DPAS. A rel op never
  takes them.
  - DPAS is the only one Inkling can meet: a `q8_0`/`q4_0` KV cache routes there. DPAS declines the op, so a quantised
    KV cache runs Inkling's attention on the CPU.
  - The D=512 routes decline too; Inkling is D=128.
- **The persistent-TG paths refuse any `src[5..8]`** (`ggml-sycl.cpp:128612`, `:130160`). Inkling's decode does not
  take them.
- **The meta backend** asserts on a head-split FA with a rel bias (`ggml-backend-meta.cpp:834`). Splitting the table by
  heads is the fix if a two-card head split ever carries Inkling.
- **Dead kernel fields.** `fattn_params`' paged, sequence-id and multi-token fields have no writer after 30b, and
  `ggml_flash_attn_ext_set_paged_layout` has no caller (ticket P).
- **A staging fallback reads host memory.** If the operand stage cannot allocate, the table, positions or mask are
  read from host memory by the GPU for that op (`fattn.cpp:1048-1057`). This is against the placement ruling; it is
  logged once at WARN.
- **Partition scratch.** The design's risk (2) does not apply. The only FA scratch that scales with `n_kv` is paged
  V2's (`fattn-v2-partition.hpp`). V2 is opt-in and closed to a rel op, and no admitted route allocates per-`n_kv`
  scratch.
- **`kv_rows` with a rel bias** is refused in the API (30c) and in the llama overload (`GGML_ASSERT(attn_mask.rows ==
  nullptr)`).
