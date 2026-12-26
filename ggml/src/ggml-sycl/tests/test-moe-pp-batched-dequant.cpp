// Live check of the type-keyed batched oneDNN MoE prompt executor (llama.cpp-348c).
//
// For each expert type below, one MUL_MAT_ID prompt op runs on a planned model loaded the way libllama loads one:
// the three expert tensors sit in the card's SYCL host buffer type, each is registered (file identity, weight
// identity, host weight, usage) while the load is open, and all are filled before it commits, so the commit's preload
// materializes every expert on the pinned card in the layout the planner chose for that type. On the B50 at this
// shape that is SOA for Q8_0 and Q6_K and AOS for the rest. The shape is test-backend-ops' MUL_MAT_ID (32 experts, 4
// used, k 2048, m 768), run at 64 and 300 tokens. The result is compared with the CPU backend at NMSE <= 5e-4, and the
// log must show the executor ran:
//   * the [PP-MOE] line, once per (device, type, layout), the first time the type-keyed arm runs it (each type
//     here runs in one layout, so once per type): it must appear during the type's first case, not during its
//     second, and exactly once over the run;
//   * a [MOE-PP-ONEDNN-F16-BATCHED] success line during each case (GGML_SYCL_MOE_ROUTE_LOG=1, set below). The
//     backend prints that line at most 96 times per process, so the cases must stay under that cap (static_assert
//     below). Every such line names the case's f16 groups (groups=, group_experts=, buffers=; see below);
//   * no refusal: no "[PP-MOE] refused" (traced under GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED_TRACE=1, set below), no
//     "[MOE-PROMPT-REFUSAL]", no "refusing unplanned PP MoE oneDNN batched scratch", and no "direct MMID route
//     re-entered" (an executor decline that sent a node back to the direct MMID route);
//   * the arm the case's type runs (expect_woq_arm): NVFP4's experts run the arm --arm names (woq when it is not
//     given), the WOQ arm being a GEMM that reads their nibbles and scales in stored order, and every other type here
//     runs the f16 arm. The [PP-MOE] line names the arm, and so does the one "[MOE-EXEC-TRACE] executor" line each
//     dispatch prints (GGML_SYCL_MOE_EXEC_TRACE=1, set below): a case must show exactly one, of its arm. The
//     environment decides the arm (GGML_SYCL_MOE_PP_WOQ and GGML_SYCL_MOE_PP_WOQ_NVFP4, either 0 turning NVFP4's WOQ
//     arm off), so the test fails before any case when --arm and the environment disagree, rather than checking
//     whichever arm the environment happened to give.
//
// The ring is planned the way libllama plans it by default (src/llama-model.cpp): weight slots sized for the MXFP4
// WOQ arm (NVFP4 plans f16 scales, so its slot is larger), about a quarter of every expert in f16. The f16 arm runs
// in that slot, never a wider one: it groups the active experts to fit it, alternating between the slot's two halves,
// each group's dequant chained on the GEMMs that last read its half. At this shape the slot holds 8 f16 experts, and
// every case activates all 32, so a case runs 8 groups of 4 and must name at least three groups; NVFP4's larger slot
// runs fewer groups on the f16 arm, and one on the WOQ arm, which holds every active expert's planes (see
// k_min_groups).
// GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX caps the experts per group. The backend reads it once per process, so the
// capped cases run in child processes: the test runs itself again as --group-cap N for each N in k_group_caps (1 and
// 3), each child runs one Q4_0 case at 300 tokens with the cap at N, and that case must name exactly ceil(32 / N)
// groups of N experts in both halves. A cap of 1 gives the longest chain, 32 groups of one expert.
//
// The skewed cases route as real prompts do, one expert taking every token and the rest fewer. Each runs in a child
// process, as --skew ROWS for each micro-batch in k_skew_rows (1024 and 2048), on a fixture planned for that
// micro-batch. Beyond what every case checks, the executor's activation scratch (the success line's act=) must be under
// half the rectangle's, the token count rounded up to the GEMM row alignment times every expert: the scratch is laid
// out per GEMM group, so a small group costs its own rows and not the busiest expert's.
//
// The wide-phase case runs one phase of more experts than one batched dequant launch takes
// (GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS, 128), in a child process, as --wide-phase N with N k_wide_phase_experts (200):
// a Q4_0 fixture of N experts at k 32, m 4, where the slot holds every expert in f16, so the executor runs one group
// of all N and dequantizes it in two launches, the second at the first's end with the next experts' pointers
// (dequant_phase_batched). Every block's scale is 1 and every activation is -2, -1, 1 or 2, so each weight and each
// dot product is a small integer, exact in f16 and f32 in any summation order. Beyond what every case checks, the
// success line must name the AOS layout the batched kernels take, the batched dequant must have taken every expert
// (the executor trace's batched_dequant=), and every output must equal, bit for bit, the reference built from each
// routed expert's own bytes (ggml's Q4_0 row decode, then an integer dot product).
//
// NVFP4 runs four cases more on its plain fixture, with the activation broadcast, for the GEMM shapes its WOQ arm
// batches: one expert takes every token while the other 31 share the rest, at 64, 128 and 192 tokens, so one GEMM
// group is that one expert at that many rows beside a group of 31 at one aligned block each, and the executor trace
// must name at least those two GEMM groups (gemm_groups=), so the GEMM of a group that starts past expert 0 runs; and
// 64 tokens that each use one expert, all the same one, so a single expert is active.
// NVFP4 runs three cases more, each on a fixture of its own, at 64 tokens with the activation broadcast:
//   * every UE4M3 scale byte of the weight rewritten from a cycle of small ones (zero, subnormals, the NaN code, and
//     their sign-set forms), and again from a cycle of large ones (the largest finite value, its sign-set form, and
//     the NaN code), so each case's whole signal is scaled by those bytes and the NMSE sees how they decode. 0xFF is
//     never written: the CPU decode reads it as 240, the SYCL decode as 0, and no quantizer writes the sign bit;
//   * a fused gate_up tensor (blk.0.ffn_gate_up_exps) beside a down tensor, as Inkling 2 Mini's NVFP4 layers hold
//     them: the executor claims the fused weight as a plain matrix per expert.
// The executor's resident claim takes the fused role for every type it runs, so Q8_0 runs the fused fixture too, at
// 64 tokens with the activation broadcast. At this shape Q8_0 is materialized SOA where NVFP4 is AOS, so the fused
// role meets both of the executor's readers.
// NVFP4 and Q1_0 also have the direct MMID route, which runs ahead of the executor and steps aside for a prompt the
// executor claims while the ring is planned (moe_mmid_direct_defers_to_executor). The success line is what shows it
// stepped aside: had it run the node, no success line would print.
//
// The fixture models the default load only, GGML_SYCL_WEIGHTS_EVICTABLE on. With it off, libllama puts these
// device-planned experts in the device buffer instead, which this fixture does not model: that upload reorders an SOA
// type over the whole tensor and publishes no per-expert records for it, and the claim declines such a layout. So with
// it off the process exits 77 before any case.
//
// Every case runs, and each prints one CASE line naming what it saw; a capped case's exit status is its verdict. The
// process exits 1 if any case failed, 77 when there is no SYCL GPU or the weights are not evictable. Pin one card (the
// registration selects level_zero:1, the B50).
//
// --types NAME[,NAME...] (ggml_type_name spellings, each one of k_types) runs only those types' cases, and the Q4_0
// child cases only when Q4_0 is named. --arm woq|f16, last on the command line, names NVFP4's arm. The first
// registration runs --arm woq; the second runs --types nvfp4 --arm f16 under GGML_SYCL_MOE_PP_WOQ_NVFP4=0, so NVFP4's
// cases run its f16 arm as well.
#include "../../../../tests/test-skip.h"  // LLAMA_TEST_EXIT_SKIP: the one definition of "77 means skip"
#include "async-failure.hpp"
#include "common.hpp"
#include "convert.hpp"
#include "cpu-dispatch.hpp"
#include "cpu-row-workers.hpp"
#include "gemm.hpp"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"
#include "ggml.h"
#include "mem-ops.hpp"
#include "moe-planned-model-fixture.hpp"  // the planned model's shape, experts, inventory and lifecycle
#include "moe-pp-pack.hpp"                // moe_pp_gemm_row_align, moe_pp_phase_uniform_layout
#include "moe-pp-stage-profile.hpp"        // moe_pp_stage_shapes, moe_pp_stage_classify
#include "moe-pp-q8-dot.hpp"
#include "q8-scale-plane.hpp"
#include "unified-cache.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <sycl/sycl.hpp>
#include <vector>

namespace {

constexpr int      k_experts  = 32;
constexpr int      k_used     = 4;
constexpr int      k_in       = 2048;  // k: the expert weight's row length, the activation's width
constexpr int      k_out      = 768;   // m: output rows per expert
constexpr uint32_t k_n_ubatch = 512;
constexpr uint32_t k_n_ctx    = 512;
constexpr double   k_nmse_tol = 5e-4;

constexpr const char * k_tensor_names[3]       = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                                   "blk.0.ffn_down_exps.weight" };
// The fused model's two tensors: the fused gate_up weight the case runs, and the down weight.
constexpr const char * k_fused_tensor_names[2] = { "blk.0.ffn_gate_up_exps.weight", "blk.0.ffn_down_exps.weight" };

// What a fixture loads. SMALL_SCALES and LARGE_SCALES are NVFP4 models; PLAIN and FUSED_GATE_UP take any type.
enum class fixture_variant {
    PLAIN,          // gate, up and down, one quantization shared by all three; the gate runs
    SMALL_SCALES,   // PLAIN with every UE4M3 scale byte rewritten from k_small_scales
    LARGE_SCALES,   // PLAIN with every UE4M3 scale byte rewritten from k_large_scales
    FUSED_GATE_UP,  // a fused gate_up weight and a down weight; the gate_up runs
};

// UE4M3 scale bytes both decodes read alike (ggml_ue4m3_to_fp32 on the CPU, ggml_sycl_ue4m3_to_fp32 on the device):
// zero, subnormals, the NaN code 0x7f (zero in both) and sign-set forms (both ignore the sign); then the largest
// finite value 0x7e, its sign-set form, and an exponent-15 value. Never 0xff, which the two decode differently.
constexpr uint8_t k_small_scales[] = { 0x00, 0x01, 0x02, 0x07, 0x7f, 0x80, 0x81, 0x87 };
constexpr uint8_t k_large_scales[] = { 0x7e, 0xfe, 0x78, 0x7f };

int fixture_tensor_count(fixture_variant variant) {
    return variant == fixture_variant::FUSED_GATE_UP ? 2 : 3;
}

const char * const * fixture_tensor_names(fixture_variant variant) {
    return variant == fixture_variant::FUSED_GATE_UP ? k_fused_tensor_names : k_tensor_names;
}

// Every expert type the batched executor's f16 table takes (moe_pp_batched_f16_supports_layout) that this fixture
// can quantize, each of which must run the executor. The fixture quantizes with no importance matrix, so the table's
// IQ1_S, IQ2_XXS and IQ2_XS, which need one (ggml_quantize_requires_imatrix), are not here; the source gate
// test-sycl-moe-pp-batched-types-source pins that the two lists cover the table between them.
constexpr ggml_type k_types[] = {
    GGML_TYPE_Q4_0,  GGML_TYPE_Q8_0,   GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,  GGML_TYPE_Q6_K,  GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0,  GGML_TYPE_Q5_1,  GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,  GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_M, GGML_TYPE_NVFP4,
};
// The NVFP4 fixtures beyond the plain one, one case each.
constexpr fixture_variant k_nvfp4_variants[]    = { fixture_variant::SMALL_SCALES, fixture_variant::LARGE_SCALES,
                                                    fixture_variant::FUSED_GATE_UP };
constexpr int             k_nvfp4_variant_cases = int(sizeof(k_nvfp4_variants) / sizeof(k_nvfp4_variants[0]));

// NVFP4's routings on its plain fixture beyond make_case's (make_hot_case, make_single_expert_case): the token counts
// of the cases in which one expert takes every token, then the one case with a single active expert.
constexpr int k_nvfp4_hot_rows[]    = { 64, 128, 192 };
constexpr int k_nvfp4_routing_cases = int(sizeof(k_nvfp4_hot_rows) / sizeof(k_nvfp4_hot_rows[0])) + 1;

// The other types that run the fused gate_up fixture, one case each.
constexpr ggml_type k_fused_other_types[] = { GGML_TYPE_Q8_0 };
constexpr int       k_fused_other_cases   = int(sizeof(k_fused_other_types) / sizeof(k_fused_other_types[0]));

// 64 tokens with the activation broadcast to every used expert (gate/up, ne11 1), and 300 tokens with one
// activation row per used expert (down, ne11 k_used).
constexpr int k_cases_per_type = 2;
constexpr int k_cases          = k_cases_per_type * int(sizeof(k_types) / sizeof(k_types[0])) + k_nvfp4_routing_cases +
                        k_nvfp4_variant_cases + k_fused_other_cases;

// The backend prints its [MOE-PP-ONEDNN-F16-BATCHED] success line at most this many times per process (the
// batched_log counter in ggml-sycl.cpp). Each case runs one MUL_MAT_ID op and so prints one line, and a case past the
// cap would print none and read as an executor that did not run.
constexpr int k_route_log_cap = 96;
static_assert(k_cases <= k_route_log_cap, "a case past the route log's cap has no success line to count");

// The fewest f16 groups a case's success line may name at the slot's own grouping. At this shape the MXFP4-sized slot
// that every type but NVFP4 plans holds 8 f16 experts, so such a case runs 8 groups of 4. NVFP4 plans a larger slot for
// its f16 scale plane (983,040 bytes per expert, 10 f16 experts), split into two halves of 5, so its cases on the f16
// arm run 7 groups (6 of 5 and one of 2; moe_pp_batched_f16_plan_groups), still at least k_min_groups. A slot that held
// every expert would run one group, and the case fails rather than pass without the chain. A case of NVFP4's WOQ arm
// names exactly one group instead: that arm repacks every active expert into its own planes in the slot and runs no
// chain. So does a case with one active expert, on either arm.
constexpr size_t k_min_groups = 3;

// The group caps of the capped cases, one Q4_0 case each, each in its own child process (run_child_case).
constexpr int k_group_caps[] = { 1, 3 };
constexpr int k_capped_cases = int(sizeof(k_group_caps) / sizeof(k_group_caps[0]));

// The micro-batches of the skewed cases, one Q4_0 case each, each in its own child process (run_child_case).
constexpr int k_skew_rows[] = { 1024, 2048 };
constexpr int k_skew_cases  = int(sizeof(k_skew_rows) / sizeof(k_skew_rows[0]));

// The wide-phase case (run_wide_phase_case), one Q4_0 case in its own child process: its experts, all active, and the
// fixture's shape. At k 32 and m 4 the planned slot holds 512 bytes per expert, twice an expert in f16 (256 bytes), so
// every active expert fits one group. Each token uses k_used consecutive experts, so k_wide_tokens tokens reach them
// all.
constexpr int k_wide_phase_experts = 200;
constexpr int k_wide_phase_cases   = 1;
constexpr int k_wide_in            = 32;  // one Q4_0 block per row
constexpr int k_wide_out           = 4;
constexpr int k_wide_tokens        = 64;
static_assert(k_wide_phase_experts > int(GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS),
              "the wide phase must hold more experts than one batched dequant launch takes");
static_assert(k_wide_tokens * k_used >= k_wide_phase_experts, "the wide case's tokens must reach every expert");

using moe_planned_fixture::require;

// Every log chunk the backend emits, in order, so a case can count what appeared while it ran. Also echoed to stderr,
// so the run's log carries the backend's own lines.
struct log_capture {
    std::mutex               mu;
    std::vector<std::string> chunks;

    size_t mark() {
        std::lock_guard<std::mutex> lock(mu);
        return chunks.size();
    }

    // Chunks from `from` on that contain every needle.
    size_t count_since(size_t from, std::initializer_list<const char *> needles) {
        std::lock_guard<std::mutex> lock(mu);
        size_t                      n = 0;
        for (size_t i = from; i < chunks.size(); ++i) {
            bool all = true;
            for (const char * needle : needles) {
                all = all && chunks[i].find(needle) != std::string::npos;
            }
            n += all ? 1 : 0;
        }
        return n;
    }

    // Match whole unsigned fields only: e.g. gemm_groups= must not stand in for groups=.
    // Any matching dispatch with a missing, ambiguous or malformed count invalidates the observation.
    size_t min_field_since(size_t from, const char * needle, const char * field) {
        std::lock_guard<std::mutex> lock(mu);
        const std::string           key   = std::string(" ") + field;
        size_t                      least = SIZE_MAX;
        for (size_t i = from; i < chunks.size(); ++i) {
            const auto & line = chunks[i];
            const size_t tag  = line.find(needle);
            if (tag == std::string::npos) {
                continue;
            }
            const size_t at = line.find(key, tag);
            if (at == std::string::npos || line.find(key, at + 1) != std::string::npos) {
                return SIZE_MAX;
            }
            const char * end = line.data() + line.size();
            size_t       value;
            const auto   parsed = std::from_chars(line.data() + at + key.size(), end, value);
            if (parsed.ec != std::errc{} || value == SIZE_MAX ||
                (parsed.ptr != end && *parsed.ptr != ' ' && *parsed.ptr != '\n')) {
                return SIZE_MAX;
            }
            least = std::min(least, value);
        }
        return least;
    }

    // The largest value that follows `field` (such as "act=") in the chunks from `from` on that contain `needle`, or
    // a negative number when none of them carries the field.
    double max_double_field_since(size_t from, const char * needle, const char * field) {
        std::lock_guard<std::mutex> lock(mu);
        double                      most = -1.0;
        for (size_t i = from; i < chunks.size(); ++i) {
            const size_t at = chunks[i].find(needle) != std::string::npos ? chunks[i].find(field) : std::string::npos;
            if (at == std::string::npos) {
                continue;
            }
            const char * digits = chunks[i].c_str() + at + std::strlen(field);
            char *       end    = nullptr;
            const double value  = std::strtod(digits, &end);
            if (end != digits) {
                most = std::max(most, value);
            }
        }
        return most;
    }
};

log_capture g_log;

void log_callback(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (!text) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_log.mu);
        g_log.chunks.emplace_back(text);
    }
    std::fputs(text, stderr);
}

// Rewrites every UE4M3 scale byte of NVFP4 `bytes` from `scales`, in turn. A block is 4 scale bytes, one per
// 16-element sub-block, then 32 bytes of E2M1 nibbles (block_nvfp4 in ggml-common.h).
void rewrite_nvfp4_scales(std::vector<uint8_t> & bytes, const uint8_t * scales, size_t n_scales) {
    constexpr size_t block_bytes = 36;
    constexpr size_t scale_bytes = 4;
    require(ggml_type_size(GGML_TYPE_NVFP4) == block_bytes && bytes.size() % block_bytes == 0,
            "the NVFP4 block is not 4 scale bytes and 32 nibble bytes");
    size_t next = 0;
    for (size_t block = 0; block < bytes.size(); block += block_bytes) {
        for (size_t j = 0; j < scale_bytes; ++j) {
            bytes[block + j] = scales[next++ % n_scales];
        }
    }
}

// Rewrites every Q4_0 block's scale to 1, so each weight is its nibble less 8, an integer from -8 to 7. A block is an
// f16 scale, then 16 bytes of nibbles (block_q4_0 in ggml-common.h).
void rewrite_q4_0_scales_to_one(std::vector<uint8_t> & bytes) {
    constexpr size_t block_bytes = 18;
    require(ggml_type_size(GGML_TYPE_Q4_0) == block_bytes && bytes.size() % block_bytes == 0,
            "the Q4_0 block is not an f16 scale and 16 nibble bytes");
    const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f);
    for (size_t block = 0; block < bytes.size(); block += block_bytes) {
        std::memcpy(bytes.data() + block, &one, sizeof(one));
    }
}

// The planned model a case runs (moe_planned_fixture::planned_model): the variant's expert tensors at this test's
// shape, planned for `n_ubatch` and a context of at least k_n_ctx. The one split is named per type and variant, so no
// two cases' weights share a file identity. The NVFP4 scale variants rewrite every scale byte of the quantized weights
// before they fill the tensors.
moe_planned_fixture::planned_shape fixture_shape(ggml_type type, uint32_t n_ubatch, fixture_variant variant) {
    return { type,
             k_experts,
             k_used,
             k_in,
             k_out,
             fixture_tensor_names(variant),
             fixture_tensor_count(variant),
             std::max(k_n_ctx, n_ubatch),
             n_ubatch };
}

std::string fixture_split_path(ggml_type type, fixture_variant variant) {
    return std::string("test-moe-pp-batched-dequant-") + ggml_type_name(type) + "-" +
           std::to_string(static_cast<int>(variant)) + ".gguf";
}

std::function<void(std::vector<uint8_t> &)> fixture_rewrite(fixture_variant variant) {
    if (variant == fixture_variant::SMALL_SCALES) {
        return [](std::vector<uint8_t> & bytes) {
            rewrite_nvfp4_scales(bytes, k_small_scales, sizeof(k_small_scales));
        };
    }
    if (variant == fixture_variant::LARGE_SCALES) {
        return [](std::vector<uint8_t> & bytes) {
            rewrite_nvfp4_scales(bytes, k_large_scales, sizeof(k_large_scales));
        };
    }
    return {};
}

// The wide-phase case's model: `n_experts` Q4_0 experts at k_wide_in by k_wide_out, gate, up and down, planned like
// every other fixture here.
moe_planned_fixture::planned_shape wide_phase_shape(int n_experts) {
    return { GGML_TYPE_Q4_0, n_experts, k_used, k_wide_in, k_wide_out, k_tensor_names, 3, k_n_ctx, k_n_ubatch };
}

struct lifecycle_fixture : moe_planned_fixture::planned_model {
    lifecycle_fixture(ggml_type       type,
                      std::mt19937 &  rng,
                      uint32_t        n_ubatch = k_n_ubatch,
                      fixture_variant variant  = fixture_variant::PLAIN) :
        planned_model(fixture_shape(type, n_ubatch, variant),
                      fixture_split_path(type, variant),
                      rng,
                      fixture_rewrite(variant)) {}
};

ggml_backend_buffer_t alloc_tensor(ggml_backend_buffer_type_t buft,
                                   ggml_tensor *              tensor,
                                   ggml_backend_buffer_usage  usage) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, tensor));
    if (!buffer) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buffer, usage);
    ggml_backend_tensor_alloc(buffer, tensor, ggml_backend_buffer_get_base(buffer));
    return buffer;
}

struct case_data {
    ggml_type            type;
    int                  n_tokens;
    int                  ne11;  // 1: the activation broadcasts to every used expert (gate/up); k_used: one row each
    std::vector<float>   input;
    std::vector<int32_t> ids;
    int                  n_used          = k_used;     // experts each token uses: the ids' rows
    size_t               min_gemm_groups = 0;          // the fewest GEMM row groups the executor trace may name, 0: any
    int                  n_experts       = k_experts;  // the fixture's shape, at which run_backend builds the op
    int                  n_in            = k_in;
    int                  n_out           = k_out;
    bool                 one_phase       = false;  // every active expert in one f16 group (the wide-phase case)
};

// The experts a case's routing activates.
size_t active_expert_count(const case_data & c) {
    std::vector<bool> active(size_t(c.n_experts), false);
    for (int32_t id : c.ids) {
        active[size_t(id)] = true;
    }
    return size_t(std::count(active.begin(), active.end(), true));
}

case_data make_case(ggml_type type, int n_tokens, int ne11, std::mt19937 & rng) {
    case_data                             c{ type, n_tokens, ne11, {}, {} };
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    c.input.resize(size_t(k_in) * ne11 * n_tokens);
    for (float & v : c.input) {
        v = dist(rng);
    }
    // Distinct experts per token (offsets 0, 8, 16, 24 from a moving base), every expert active, uneven row counts.
    c.ids.resize(size_t(k_used) * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        const int base = (t * 3 + t / 16) % k_experts;
        for (int i = 0; i < k_used; ++i) {
            c.ids[size_t(t) * k_used + i] = (base + i * (k_experts / k_used)) % k_experts;
        }
    }
    return c;
}

// A skewed routing, as real prompts route: expert 0 takes every token, experts 1 to 3 a third each, experts 4 to 10 a
// seventh each, experts 11 to 31 a twenty-first each. Every expert is active and a token's four picks are distinct.
// The rectangle pads all 32 experts to the token count; the packed layout pads four groups to their own heads.
case_data make_skew_case(int n_tokens, std::mt19937 & rng) {
    case_data                             c{ GGML_TYPE_Q4_0, n_tokens, k_used, {}, {} };
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    c.input.resize(size_t(k_in) * k_used * n_tokens);
    for (float & v : c.input) {
        v = dist(rng);
    }
    c.ids.resize(size_t(k_used) * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        c.ids[size_t(t) * k_used + 0] = 0;
        c.ids[size_t(t) * k_used + 1] = 1 + t % 3;
        c.ids[size_t(t) * k_used + 2] = 4 + t % 7;
        c.ids[size_t(t) * k_used + 3] = 11 + t % 21;
    }
    return c;
}

// NVFP4 at `n_tokens` tokens with the activation broadcast, expert 0 taking every token: its GEMM group is that one
// expert at n_tokens rows. The other picks cycle experts 1 to 10, 11 to 20 and 21 to 31, so all 32 are active (from 11
// tokens on), a token's four picks are distinct, and the other 31 fit one aligned block each up to 640 tokens. Each of
// them has under half expert 0's rows, so they start a GEMM group of their own (moe_pp_pack_gemm_groups): at least two.
case_data make_hot_case(int n_tokens, std::mt19937 & rng) {
    case_data                             c{ GGML_TYPE_NVFP4, n_tokens, 1, {}, {} };
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    c.min_gemm_groups = 2;
    c.input.resize(size_t(k_in) * n_tokens);
    for (float & v : c.input) {
        v = dist(rng);
    }
    c.ids.resize(size_t(k_used) * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        c.ids[size_t(t) * k_used + 0] = 0;
        c.ids[size_t(t) * k_used + 1] = 1 + t % 10;
        c.ids[size_t(t) * k_used + 2] = 11 + t % 10;
        c.ids[size_t(t) * k_used + 3] = 21 + t % 11;
    }
    return c;
}

// NVFP4 at 64 tokens with the activation broadcast, each token using one expert, the same one for every token: one
// active expert, so one GEMM of one expert at 64 rows. One used expert per token keeps every token's picks distinct,
// which the executor's packed-row bound assumes.
case_data make_single_expert_case(std::mt19937 & rng) {
    case_data                             c{ GGML_TYPE_NVFP4, 64, 1, {}, {} };
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    c.n_used = 1;
    c.input.resize(size_t(k_in) * c.n_tokens);
    for (float & v : c.input) {
        v = dist(rng);
    }
    c.ids.assign(size_t(c.n_tokens), 5);
    return c;
}

// The wide-phase case: Q4_0 at k_wide_tokens tokens with the activation broadcast, on the wide-phase fixture of
// `n_experts` experts. Token t uses experts 4t to 4t + 3, modulo n_experts, so its picks are distinct and every expert
// is active. Each activation is -2, -1, 1 or 2.
case_data make_wide_phase_case(int n_experts, std::mt19937 & rng) {
    case_data c{ GGML_TYPE_Q4_0, k_wide_tokens, 1, {}, {} };
    c.n_experts = n_experts;
    c.n_in      = k_wide_in;
    c.n_out     = k_wide_out;
    c.one_phase = true;

    constexpr float                    k_values[] = { -2.0f, -1.0f, 1.0f, 2.0f };
    std::uniform_int_distribution<int> pick(0, 3);
    c.input.resize(size_t(c.n_in) * c.n_tokens);
    for (float & v : c.input) {
        v = k_values[pick(rng)];
    }
    c.ids.resize(size_t(c.n_used) * c.n_tokens);
    for (int t = 0; t < c.n_tokens; ++t) {
        for (int i = 0; i < c.n_used; ++i) {
            c.ids[size_t(t) * c.n_used + i] = (t * c.n_used + i) % n_experts;
        }
    }
    return c;
}

// The wide-phase case's reference, from each routed expert's own bytes: ggml's Q4_0 row decode (each weight an
// integer from -8 to 7 under unit scales) and an integer dot product with the token's activation row. Every product
// and partial sum is an integer of at most 16 * k in magnitude (512 at k 32), which f16 and f32 hold exactly up to
// 2048, so the executor's f16 dequant and GEMM give it bit for bit in any summation order. Fails, rather than
// returning an inexact reference, when a weight or an activation is not such an integer or k is too long.
std::vector<float> exact_reference(const std::vector<uint8_t> & weight_bytes, const case_data & c) {
    const ggml_type_traits * traits    = ggml_get_type_traits(c.type);
    const size_t             row_bytes = ggml_row_size(c.type, c.n_in);
    require(traits != nullptr && traits->to_float != nullptr, "no row decode for the wide-phase case's type");
    require(weight_bytes.size() == row_bytes * size_t(c.n_out) * size_t(c.n_experts),
            "the wide-phase weights are not the case's shape");
    require(16 * c.n_in <= 2048, "a wide-phase partial sum could leave f16's exact integers");
    const auto is_small_integer = [](float v, float bound) {
        return v == std::trunc(v) && std::fabs(v) <= bound;
    };
    std::vector<float> row(size_t(c.n_in));
    std::vector<float> ref(size_t(c.n_out) * c.n_used * c.n_tokens);
    for (int t = 0; t < c.n_tokens; ++t) {
        for (int i = 0; i < c.n_used; ++i) {
            const int32_t expert = c.ids[size_t(t) * c.n_used + i];
            const float * x      = c.input.data() + (size_t(t) * c.ne11 + size_t(i % c.ne11)) * c.n_in;
            for (int r = 0; r < c.n_out; ++r) {
                traits->to_float(weight_bytes.data() + (size_t(expert) * c.n_out + r) * row_bytes, row.data(), c.n_in);
                int64_t sum = 0;
                for (int k = 0; k < c.n_in; ++k) {
                    require(is_small_integer(row[k], 8.0f) && is_small_integer(x[k], 2.0f),
                            "a wide-phase weight or activation is not a small integer");
                    sum += int64_t(row[k]) * int64_t(x[k]);
                }
                ref[(size_t(t) * c.n_used + i) * c.n_out + r] = float(sum);
            }
        }
    }
    return ref;
}

// Builds MUL_MAT_ID over the case's input and ids on `backend` and computes it. Fills `out` on success. The SYCL run
// passes the fixture's loaded gate tensor as `loaded_weights`; the CPU reference passes null, and `weight_bytes` go
// into a fresh tensor on the CPU backend.
ggml_status run_backend(ggml_backend_t               backend,
                        ggml_tensor *                loaded_weights,
                        const std::vector<uint8_t> & weight_bytes,
                        const case_data &            c,
                        std::vector<float> &         out) {
    ggml_init_params                                    params = { 1024 * 1024, nullptr, true };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), &ggml_free);
    require(ctx != nullptr, "ggml_init failed");
    ggml_tensor * weights = loaded_weights;
    if (!weights) {
        weights = ggml_new_tensor_3d(ctx.get(), c.type, c.n_in, c.n_out, c.n_experts);
        ggml_set_name(weights, k_tensor_names[0]);
    }
    ggml_tensor * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, c.n_in, c.ne11, c.n_tokens);
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, c.n_used, c.n_tokens);
    ggml_set_name(input, "moe_input");
    ggml_set_name(ids, "moe_ids");
    ggml_tensor * dst = ggml_mul_mat_id(ctx.get(), weights, input, ids);
    ggml_set_name(dst, "moe_out");

    ggml_backend_buffer_type_t         buft    = ggml_backend_get_default_buffer_type(backend);
    std::vector<ggml_backend_buffer_t> buffers = {
        alloc_tensor(buft, input, GGML_BACKEND_BUFFER_USAGE_COMPUTE),
        alloc_tensor(buft, ids, GGML_BACKEND_BUFFER_USAGE_COMPUTE),
        alloc_tensor(buft, dst, GGML_BACKEND_BUFFER_USAGE_COMPUTE),
    };
    if (!loaded_weights) {
        buffers.push_back(alloc_tensor(buft, weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
    }

    struct buffers_guard {
        std::vector<ggml_backend_buffer_t> & b;

        ~buffers_guard() {
            for (ggml_backend_buffer_t buffer : b) {
                if (buffer) {
                    ggml_backend_buffer_free(buffer);
                }
            }
        }
    } guard{ buffers };

    for (ggml_backend_buffer_t buffer : buffers) {
        require(buffer != nullptr, "tensor buffer allocation failed");
    }
    if (!loaded_weights) {
        ggml_backend_tensor_set(weights, weight_bytes.data(), 0, weight_bytes.size());
    }
    ggml_backend_tensor_set(input, c.input.data(), 0, c.input.size() * sizeof(float));
    ggml_backend_tensor_set(ids, c.ids.data(), 0, c.ids.size() * sizeof(int32_t));

    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    if (status == GGML_STATUS_SUCCESS) {
        out.resize(size_t(c.n_out) * c.n_used * c.n_tokens);
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
    }
    return status;
}

double nmse(const std::vector<float> & ref, const std::vector<float> & got) {
    double err = 0.0, norm = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(ref[i]) - double(got[i]);
        err += d * d;
        norm += double(ref[i]) * double(ref[i]);
    }
    return err / (norm > 0.0 ? norm : 1.0);
}

// Whether NVFP4's cases must run the WOQ arm: --arm woq, or no --arm (main). main checks it against the environment
// before any case runs.
bool g_nvfp4_woq = true;

// Whether a case of `type` must run the WOQ arm: NVFP4's when --arm is woq. Every other type here runs the f16 arm.
// The backend also turns NVFP4's arm off for a oneDNN older than 3.13, with a WARN; this host's oneDNN is newer, so a
// case that sees that WARN fails and names it.
bool expect_woq_arm(ggml_type type) {
    return type == GGML_TYPE_NVFP4 && g_nvfp4_woq;
}

// Whether the environment leaves NVFP4's WOQ arm on: GGML_SYCL_MOE_PP_WOQ and GGML_SYCL_MOE_PP_WOQ_NVFP4 read as the
// backend reads them, unset or a nonzero atoi being on.
bool env_runs_nvfp4_woq() {
    const auto on = [](const char * name) {
        const char * value = std::getenv(name);
        return value == nullptr || std::atoi(value) != 0;
    };
    return on("GGML_SYCL_MOE_PP_WOQ") && on("GGML_SYCL_MOE_PP_WOQ_NVFP4");
}

bool env_batches_q8_soa() {
    const char * value = std::getenv("GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED");
    return !(value && std::strcmp(value, "0") == 0);
}

// Runs one case and prints its CASE line. Returns true when it passed. Every count is of the lines that appeared
// while this case ran, except the [PP-MOE] total and the oneDNN version warning, which are over the run so far.
// `first_of_type` is true for the type's first case, the only one in which its [PP-MOE] line may appear. `group_cap`
// is the process's GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX, 0 when it is unset. `got_out`, when given, receives the
// SYCL backend's output.
bool run_case(moe_planned_fixture::planned_model & life,
              ggml_backend_t                       cpu,
              const case_data &                    c,
              bool                                 first_of_type,
              int                                  group_cap,
              std::vector<float> *                 got_out = nullptr) {
    const std::string type_name  = ggml_type_name(c.type);
    const std::string type_field = "type=" + type_name + " ";

    std::vector<float> ref;
    require(run_backend(cpu, nullptr, life.gate_bytes, c, ref) == GGML_STATUS_SUCCESS,
            "CPU reference compute failed for " + type_name);

    const size_t       from = g_log.mark();
    std::vector<float> got;
    const ggml_status  status    = run_backend(life.backend, life.gate, life.gate_bytes, c, got);
    const double       err       = status == GGML_STATUS_SUCCESS ? nmse(ref, got) : NAN;
    const size_t       pp_moe    = g_log.count_since(from, { "[PP-MOE] device=", type_field.c_str() });
    const size_t       pp_total  = g_log.count_since(0, { "[PP-MOE] device=", type_field.c_str() });
    const size_t       batched   = g_log.count_since(from, { "[MOE-PP-ONEDNN-F16-BATCHED] tensor=" });
    const size_t       batch_all = g_log.count_since(0, { "[MOE-PP-ONEDNN-F16-BATCHED] tensor=" });
    const size_t       refused   = g_log.count_since(from, { "[PP-MOE] refused" });
    const size_t       prompt_rf = g_log.count_since(from, { "[MOE-PROMPT-REFUSAL]" });
    const size_t       unplanned = g_log.count_since(from, { "refusing unplanned PP MoE oneDNN batched scratch" });
    const size_t       reentered = g_log.count_since(from, { "direct MMID route re-entered" });
    const size_t       groups    = g_log.min_field_since(from, "[MOE-PP-ONEDNN-F16-BATCHED] tensor=", "groups=");

    // The arm: the [PP-MOE] line, when it prints, and each dispatch's executor trace line name it.
    const bool        want_woq  = expect_woq_arm(c.type);
    const std::string arm_field = std::string("arm=") + (want_woq ? "woq" : "f16") + " ";
    const size_t pp_moe_arm = g_log.count_since(from, { "[PP-MOE] device=", type_field.c_str(), arm_field.c_str() });
    const size_t exec_woq   = g_log.count_since(from, { "[MOE-EXEC-TRACE] executor device", "arm=woq " });
    const size_t exec_f16   = g_log.count_since(from, { "[MOE-EXEC-TRACE] executor device", "arm=f16 " });
    const size_t old_onednn = g_log.count_since(0, { "[PP-MOE] oneDNN ", "older than 3.13" });
    const size_t active     = active_expert_count(c);

    // The GEMM row groups the dispatch ran, which its executor trace line names (not the f16 arm's phases, groups=).
    const size_t gemm_groups = g_log.min_field_since(from, "[MOE-EXEC-TRACE] executor device", "gemm_groups=");

    // The rest of the group plan the success line names, and what a cap must give: every case activates all k_experts
    // experts, so a cap gives ceil(k_experts / cap) groups of that many experts, alternating between both halves.
    const char * success       = "[MOE-PP-ONEDNN-F16-BATCHED] tensor=";
    const size_t group_experts = g_log.min_field_since(from, success, "group_experts=");
    const size_t buffers       = g_log.min_field_since(from, success, "buffers=");
    const size_t want_groups   = group_cap > 0 ? (size_t(k_experts) + size_t(group_cap) - 1) / size_t(group_cap) : 0;

    std::string why;
    if (status != GGML_STATUS_SUCCESS) {
        why += " compute-status";
    } else if (!(std::isfinite(err) && err <= k_nmse_tol)) {
        why += " nmse";
    }
    if (pp_moe != (first_of_type ? 1u : 0u) || pp_total != 1) {
        why += " pp-moe-line";
    } else if (pp_moe_arm != pp_moe) {
        why += " pp-moe-arm";
    }
    if ((want_woq ? exec_woq : exec_f16) != 1 || (want_woq ? exec_f16 : exec_woq) != 0) {
        why += want_woq && old_onednn != 0 ? " arm-onednn-older-than-3.13" : " arm";
    }
    // The per-expert fallback has identical output. Require the trace to show that the batched route actually ran.
    if (c.type == GGML_TYPE_Q8_0 && env_batches_q8_soa() &&
        (g_log.count_since(from, { success, " layout=soa " }) != 1 ||
         g_log.min_field_since(from, "[MOE-EXEC-TRACE] executor device", "batched_dequant=") != active)) {
        why += " q8-soa-batched-dequant";
    }
    if (c.type == GGML_TYPE_IQ4_NL) {
        const char * env      = std::getenv("GGML_SYCL_MOE_PP_IQ4_NL_BATCHED");
        const size_t expected = env && std::strcmp(env, "0") == 0 ? 0 : active;
        const size_t actual   = g_log.min_field_since(from, "[MOE-EXEC-TRACE] executor device", "batched_dequant=");
        std::fprintf(stderr, "IQ4_NL_ROUTE active=%zu batched_dequant=%zu expected=%zu\n", active, actual, expected);
        const char * trace = "[MOE-EXEC-TRACE] executor device";
        if (batched != 1 || g_log.count_since(from, { success, " layout=aos " }) != 1 ||
            g_log.count_since(from, { trace }) != 1 || g_log.min_field_since(from, trace, "experts=") != active ||
            actual != expected) {
            why += " iq4-nl-dequant-route";
        }
    }
    if (batched == 0) {
        // Unreachable while the static_assert above holds, but a cap reached would otherwise read as a skip.
        why += batch_all >= size_t(k_route_log_cap) ? " route-log-cap" : " executor-did-not-run";
    }
    if (refused != 0 || prompt_rf != 0 || unplanned != 0 || reentered != 0) {
        why += " refusal";
    }
    // A success line with no groups= field fails too: the parse returns SIZE_MAX for it, which no minimum catches.
    // The WOQ arm runs one group, and so does a case with one active expert (see k_min_groups) or the wide-phase case.
    const bool one_group = want_woq || active == 1 || c.one_phase;
    if (batched != 0 && groups == SIZE_MAX) {
        why += " groups-field";
    } else if (batched != 0 && group_cap == 0 && one_group && groups != 1) {
        why += " groups";
    } else if (batched != 0 && group_cap == 0 && !one_group && groups < k_min_groups) {
        why += " groups";
    } else if (batched != 0 && group_cap > 0 &&
               (groups != want_groups || group_experts != size_t(group_cap) || buffers != 2)) {
        why += " group-cap";
    }
    // The wide-phase case's one group holds every active expert, in the one buffer of a slot that holds them all.
    if (batched != 0 && c.one_phase && (group_experts != active || buffers != 1)) {
        why += " one-phase";
    }
    // A trace line with no gemm_groups= field reads as SIZE_MAX, so it fails a case with a minimum too.
    if (c.min_gemm_groups > 0 && (gemm_groups == SIZE_MAX || gemm_groups < c.min_gemm_groups)) {
        why += " gemm-groups";
    }
    auto shown = [](size_t field) {
        return field == SIZE_MAX ? size_t(0) : field;
    };
    std::fprintf(stderr,
                 "CASE type=%s tokens=%d ne11=%d used=%d active=%zu cap=%d want_arm=%s status=%d nmse=%.3e "
                 "pp_moe_lines=%zu pp_moe_total=%zu woq_lines=%zu f16_lines=%zu batched_lines=%zu groups=%zu "
                 "group_experts=%zu buffers=%zu gemm_groups=%zu pp_moe_refused=%zu prompt_refusal=%zu "
                 "unplanned_scratch=%zu direct_reentry=%zu -> %s%s\n",
                 type_name.c_str(), c.n_tokens, c.ne11, c.n_used, active, group_cap, want_woq ? "woq" : "f16",
                 static_cast<int>(status), err, pp_moe, pp_total, exec_woq, exec_f16, batched, shown(groups),
                 shown(group_experts), shown(buffers), shown(gemm_groups), refused, prompt_rf, unplanned, reentered,
                 why.empty() ? "PASS" : "FAIL:", why.c_str());
    if (got_out != nullptr) {
        *got_out = std::move(got);
    }
    return why.empty();
}

// Runs the skewed case at `n_tokens` rows and checks, beyond what run_case checks, that the activation scratch the
// executor used is under half the rectangle's (the token count rounded up to the GEMM row alignment, times every
// expert).
bool run_skew_case(lifecycle_fixture & life, ggml_backend_t cpu, int n_tokens, std::mt19937 & rng) {
    const size_t from    = g_log.mark();
    const bool   passed  = run_case(life, cpu, make_skew_case(n_tokens, rng), true, 0);
    const double act_mb  = g_log.max_double_field_since(from, "[MOE-PP-ONEDNN-F16-BATCHED] tensor=", " act=");
    const size_t align   = ggml_sycl::moe_pp_gemm_row_align;
    const double rect_mb = double((size_t(n_tokens) + align - 1) / align * align) * k_experts * k_in *
                           sizeof(ggml_fp16_t) / (1024.0 * 1024.0);
    const bool packed = act_mb >= 0.0 && act_mb < rect_mb / 2.0;
    std::fprintf(stderr, "SKEW tokens=%d act=%.1fMB rectangle=%.1fMB -> %s\n", n_tokens, act_mb, rect_mb,
                 !passed ? "FAIL: case" :
                 packed  ? "PASS" :
                           "FAIL: act-not-packed");
    return passed && packed;
}

// Runs the wide-phase case with `n_experts` experts on a fixture of its own and checks, beyond what run_case checks,
// that the phase ran in the AOS layout the batched kernels take and that the batched dequant took every expert (the
// executor trace's batched_dequant=), so its dequant was ceil(n_experts / 128) launches (the second at the first's
// end, with the next experts' pointers), and that every output equals exact_reference bit for bit. A launch with the
// wrong destination or the wrong experts' pointers leaves some expert's rows wrong.
bool run_wide_phase_case(int n_experts, ggml_backend_t cpu, std::mt19937 & rng) {
    const size_t slot =
        moe_planned_fixture::planned_woq_slot_bytes(GGML_TYPE_Q4_0, k_wide_in, k_wide_out) * size_t(n_experts);
    require(slot / (size_t(k_wide_in) * k_wide_out * sizeof(ggml_fp16_t)) >= size_t(n_experts),
            "the wide-phase slot does not hold every expert in f16, so its experts would not run as one phase");
    moe_planned_fixture::planned_model life(wide_phase_shape(n_experts), "test-moe-pp-batched-dequant-wide-phase.gguf",
                                            rng, rewrite_q4_0_scales_to_one);

    const case_data          c   = make_wide_phase_case(n_experts, rng);
    const std::vector<float> ref = exact_reference(life.gate_bytes, c);

    const size_t       from = g_log.mark();
    std::vector<float> got;
    const bool         passed = run_case(life, cpu, c, true, 0, &got);
    const size_t       aos    = g_log.count_since(from, { "[MOE-PP-ONEDNN-F16-BATCHED] tensor=", " layout=aos " });

    // Every expert went through the batched dequant's launches. A declined launch hands the rest to the per-expert
    // dequant, whose output is the same, so only this count shows that the chunk loop ran past 128 experts.
    const size_t batched_dequant = g_log.min_field_since(from, "[MOE-EXEC-TRACE] executor device", "batched_dequant=");

    // Bits, not values: the reference is exact, so a sign of zero or a last bit that differs is a different result.
    size_t mismatches  = got.size() == ref.size() ? 0 : ref.size();
    int    first_wrong = -1;  // the expert whose row holds the first mismatch
    for (size_t j = 0; j < ref.size() && got.size() == ref.size(); ++j) {
        uint32_t want_bits = 0;
        uint32_t got_bits  = 0;
        std::memcpy(&want_bits, &ref[j], sizeof(want_bits));
        std::memcpy(&got_bits, &got[j], sizeof(got_bits));
        if (want_bits != got_bits && mismatches++ == 0) {
            first_wrong = c.ids[j / size_t(c.n_out)];
        }
    }
    std::fprintf(stderr,
                 "WIDE_PHASE type=q4_0 experts=%d per_launch=%zu aos_lines=%zu batched_dequant=%zu outputs=%zu "
                 "mismatches=%zu first_wrong_expert=%d -> %s\n",
                 n_experts, GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS, aos, batched_dequant, ref.size(), mismatches,
                 first_wrong,
                 !passed                              ? "FAIL: case" :
                 aos != 1                             ? "FAIL: layout" :
                 batched_dequant != size_t(n_experts) ? "FAIL: per-expert-dequant" :
                 mismatches != 0                      ? "FAIL: not-bit-exact" :
                                                        "PASS");
    return passed && aos == 1 && batched_dequant == size_t(n_experts) && mismatches == 0;
}

// Runs one case in a child process: this binary again, as `<flag> <value> --arm <this process's arm>`, so a setting the
// backend reads once per process (the group cap) or a fixture of another micro-batch (the skewed cases) starts from a
// fresh backend. The child inherits this process's environment, so it is given this process's arm too, or its own
// check of --arm against that environment would fail. The child's CASE line shares this process's stderr; its exit
// status is the verdict.
bool run_child_case(const char * flag, int value) {
    const std::string arg = std::to_string(value);
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = fork();
    if (pid == 0) {
        execl("/proc/self/exe", "test-moe-pp-batched-dequant", flag, arg.c_str(), "--arm", g_nvfp4_woq ? "woq" : "f16",
              static_cast<char *>(nullptr));
        _exit(127);
    }
    if (pid < 0) {
        std::fprintf(stderr, "FAIL: fork for the %s %d case failed\n", flag, value);
        return false;
    }
    int        status = 0;
    const bool waited = waitpid(pid, &status, 0) == pid;
    if (waited && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        return true;
    }
    if (!waited) {
        std::fprintf(stderr, "FAIL: waitpid for the %s %d case failed\n", flag, value);
    } else if (WIFEXITED(status)) {
        // 77 is a skip, which this process ruled out before it started the child; 127 is a failed exec.
        std::fprintf(stderr, "FAIL: the %s %d case exited %d\n", flag, value, WEXITSTATUS(status));
    } else {
        std::fprintf(stderr, "FAIL: the %s %d case died on signal %d\n", flag, value,
                     WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    }
    return false;
}

// The names in a --types list, ggml_type_name spellings separated by commas, empty ones included.
std::vector<std::string> type_list_names(const std::string & list) {
    std::vector<std::string> names;
    size_t                   begin = 0;
    while (begin <= list.size()) {
        const size_t end = std::min(list.find(',', begin), list.size());
        names.push_back(list.substr(begin, end - begin));
        begin = end + 1;
    }
    return names;
}

// Whether `filter` (the --types list; empty for every type) takes `type`.
bool filter_takes_type(const std::string & filter, ggml_type type) {
    if (filter.empty()) {
        return true;
    }
    const std::vector<std::string> names = type_list_names(filter);
    return std::find(names.begin(), names.end(), ggml_type_name(type)) != names.end();
}

// Whether every name in a --types list is one of k_types. An empty name (an empty list, or a stray comma) is none.
bool type_list_known(const std::string & list) {
    for (const std::string & name : type_list_names(list)) {
        const bool known = std::any_of(std::begin(k_types), std::end(k_types),
                                       [&](ggml_type type) { return name == ggml_type_name(type); });
        if (!known) {
            return false;
        }
    }
    return true;
}

// Multi-expert batched-vs-single-expert bit-exactness check across NVFP4, Q4_0, Q4_K, Q8_0, IQ3_XXS, IQ4_NL and IQ4_XS
// (so the NVFP4, element-grid, Q4_K and 32-wide block-grid launchers each run), plus mixed-layout fallback. The
// batched launch takes as many experts as its by-value pointer table holds, so its last entry is read. An empty batch,
// one past the table and one holding a null source must each be refused: no event comes back.
constexpr ggml_type k_dequant_parity_types[] = {
    GGML_TYPE_NVFP4,   GGML_TYPE_Q4_0,   GGML_TYPE_Q4_K,   GGML_TYPE_Q8_0,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
};

// --iq4-nl-bench times only conversion of already resident AOS expert pointers, not staging or GEMM. Both
// paths use the same scratch, irrespective of the executor switch. Validate each against the CPU decoder:
// the two SYCL paths share their block decoder, so matching each other alone would not catch a common error.
template <class Alloc, class Upload, class Download>
void bench_iq4_nl(sycl::queue & q,
                  int           device,
                  Alloc         alloc_dev,
                  Upload        copy_h2d,
                  Download      copy_d2h,
                  size_t        k,
                  size_t        rows,
                  size_t        experts) {
    // Match the ring's 256-byte alignment for the Qwen shapes; stress odd half offsets for the small tail case.
    constexpr size_t cap     = GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS;
    const size_t     guard   = experts > cap ? 13 : 128;
    const size_t     elems   = k * rows;
    const size_t     pitch   = ggml_row_size(GGML_TYPE_IQ4_NL, k) * rows + 256;
    const size_t     scratch = experts * elems * sizeof(ggml_fp16_t);
    const size_t     bytes   = scratch + 2 * guard * sizeof(ggml_fp16_t);
    auto             src_h   = alloc_dev(experts * pitch);
    auto             dst_h   = alloc_dev(bytes);
    auto *           src     = static_cast<uint8_t *>(src_h.resolve(device).ptr);
    auto *           dst     = static_cast<sycl::half *>(dst_h.resolve(device).ptr) + guard;

    // Reverse the pointer table, leave gaps and offset the first block within each slot. Vary both scale
    // and nibbles by expert, including across the 128-pointer boundary. All products are exact in f16.
    const auto * traits = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
    require(traits && traits->to_float, "missing IQ4_NL CPU decoder");
    std::vector<uint8_t>      host(experts * pitch, 0xCC);
    std::vector<const void *> ptrs(experts);
    std::vector<float>        decoded(elems);
    std::vector<ggml_fp16_t>  expected(bytes / sizeof(ggml_fp16_t), 0xA5A5);
    for (size_t e = 0; e < experts; ++e) {
        const size_t off = (experts - 1 - e) * pitch + 256;
        ptrs[e]          = src + off;
        for (size_t b = 0; b < elems / QK4_NL; ++b) {
            uint8_t *         block = host.data() + off + b * sizeof(block_iq4_nl);
            const ggml_fp16_t scale = ggml_fp32_to_fp16(float(1 + (b + e) % 15) / 32.0f);
            std::memcpy(block, &scale, sizeof(scale));
            // A byte ramp and a 15-scale cycle repeated every 3840 blocks. Encode the full
            // expert/block index in each group of four bytes so a wrapped row cannot match.
            const uint32_t index = uint32_t(e * (elems / QK4_NL) + b);
            for (size_t j = 0; j < QK4_NL / 2; ++j) {
                const uint32_t word      = index * 0x9e3779b1u + uint32_t(j / 4) * 0x85ebca77u;
                block[sizeof(scale) + j] = uint8_t(word >> (8 * (j % 4)));
            }
        }
        traits->to_float(host.data() + off, decoded.data(), elems);
        ggml_fp32_to_fp16_row(decoded.data(), expected.data() + guard + e * elems, elems);
    }
    copy_h2d(src_h, host.data(), host.size()).wait_and_throw();
    std::vector<ggml_fp16_t> got(expected.size());

    auto run = [&](bool batch, int reps) {
        size_t launches = 0;
        ggml_sycl::mem_fill_async(dst_h, 0xA5, bytes, q).wait_and_throw();
        const auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < reps; ++rep) {
            for (size_t e = 0; e < experts; e += batch ? cap : 1) {
                auto *                     out = dst + e * elems;
                std::optional<sycl::event> ev;
                if (batch) {
                    ev = ggml_sycl_dequant_batch_to_fp16(q, GGML_TYPE_IQ4_NL, GGML_LAYOUT_AOS, ptrs.data() + e,
                                                         std::min(cap, experts - e), out, elems, k, rows, {});
                } else {
                    ev = ggml_sycl_dequant_single_to_fp16(q, GGML_TYPE_IQ4_NL, GGML_LAYOUT_AOS, ptrs[e], out, elems, k,
                                                          rows);
                }
                if (!ev) {
                    q.wait_and_throw();
                    throw std::runtime_error("IQ4_NL benchmark dequant refused");
                }
                ++launches;
            }
        }
        q.wait_and_throw();
        const double wall_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        // Invert every reference byte outside the timer: even a one-byte short readback
        // must not reuse a matching guard or output from the previous arm.
        std::transform(expected.begin(), expected.end(), got.begin(), [](ggml_fp16_t v) { return ggml_fp16_t(~v); });
        copy_d2h(got.data(), dst_h, bytes);
        const auto mismatch = std::mismatch(got.begin(), got.end(), expected.begin());
        if (mismatch.first != got.end()) {
            std::fprintf(stderr, "FAIL: IQ4_NL %s mismatch at half %zu (including guards)\n",
                         batch ? "batch" : "single", size_t(mismatch.first - got.begin()));
            return false;
        }
        if (reps > 1) {
            std::fprintf(stderr,
                         "IQ4_NL_BENCH path=%s k=%zu rows=%zu experts=%zu reps=%d launches=%zu wall_us=%.1f "
                         "us_per_group=%.2f scratch_bytes=%zu guarded_bytes=%zu src_pitch_bytes=%zu "
                         "src_offset_bytes=256 dst_offset_halves=%zu parity=PASS\n",
                         batch ? "batch" : "single", k, rows, experts, reps, launches, wall_us, wall_us / reps, scratch,
                         bytes, pitch, guard);
        }
        return true;
    };
    require(q.is_in_order(), "IQ4_NL benchmark reuses its scratch on an in-order queue");
    require(run(true, 1) && run(false, 1), "IQ4_NL warmup failed");
    for (bool batch : { true, false, false, true }) {
        require(run(batch, 5), "IQ4_NL conversion parity failed");
    }
}

// Match the production ring source. A runtime chunk allocated before host zones exist is
// pinned too, but does not have the owner metadata needed to bypass the host bounce.
ggml_sycl::mem_handle q8_window_source(ggml_sycl::unified_cache & cache, int device, size_t bytes) {
    constexpr size_t mib = 1024 * 1024;
    if (!cache.host_zones_configured()) {
        cache.configure_host_zones(2 * bytes, 2 * mib, 4 * mib, 2 * mib);
    }
    require(cache.host_zones_configured(), "missing host zones");
    ggml_sycl::alloc_request req{};
    req.queue                               = &cache.get_queue();
    req.device                              = device;
    req.size                                = bytes;
    req.intent.role                         = ggml_sycl::alloc_role::WEIGHT;
    req.intent.category                     = ggml_sycl::runtime_category::OTHER;
    req.intent.constraints.must_host_pinned = true;
    req.intent.constraints.use_pinned_pool  = true;
    auto                      host          = ggml_sycl::unified_allocate(req);
    ggml_sycl::alloc_metadata owner{};
    require(host.valid() && host.owner_metadata(&owner) && owner.tier == ggml_sycl::alloc_tier::HOST_PINNED &&
                owner.host_zone == ggml_sycl::host_zone_id::WEIGHT && owner.device == device &&
                owner.role == ggml_sycl::alloc_role::WEIGHT,
            "expected zone-managed WEIGHT owner");
    return host;
}

// Model-free Qwen4 gate/up pipeline. Keep two regions but rotate three different sources, so reading a
// previous fill cannot pass. The output of every submission has its own rows, checked after the drain.
// Only producer marks change between prefetch and observed. Both keep the same consumer marks and barriers.
template <class Alloc, class Upload, class Download>
void bench_q8_windows(ggml_sycl::unified_cache & cache, int device, Alloc alloc_dev, Upload upload, Download download) {
    constexpr size_t k = 2048, n = 512, rows = 24, slots = 32, windows = 32;
    constexpr size_t values = n * rows;
    const size_t     pitch  = ggml_row_size(GGML_TYPE_Q8_0, k);
    const size_t     bytes  = n * pitch;
    auto &           q      = cache.get_queue();
    auto &           bcs    = cache.get_bcs_queue();
    using profiling         = sycl::property::queue::enable_profiling;
    require(q.is_in_order() && bcs.is_in_order() && q != bcs && !bcs.has_property<profiling>(),
            "expected independent ordered compute and unprofiled BCS queues");
    const bool timed = q.has_property<profiling>();
    require(ggml_sycl::pp_q8_dot_supported(ggml_sycl_info().devices[device].xmx_caps, k / 32), "unsupported Q8 tile");
    std::optional<sycl::queue> observer;
    if (timed) {
        observer.emplace(ggml_sycl_make_queue(q.get_context(), q.get_device(), device, default_queue_properties()));
    }
    const auto failures = ggml_sycl_async_failure_snapshot(device);
    ggml_cpu_init();
    const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    require(traits && traits->from_float && traits->vec_dot, "missing CPU Q8 traits");
    auto       host   = q8_window_source(cache, device, 3 * slots * bytes);
    const auto source = host.resolve();
    require(source.ptr && !source.on_device, "pinned staging source unavailable");
    auto *                        weights = static_cast<uint8_t *>(source.ptr);
    std::vector<float>            x(rows * k), w(k), expected(3 * slots * values), actual(windows * slots * values);
    std::vector<uint8_t>          quant(rows * pitch);
    std::vector<mmid_row_mapping> maps(rows);
    std::mt19937                  rng(815);
    std::uniform_real_distribution<float> sample(-0.3f, 0.3f);
    for (auto & v : x) {
        v = sample(rng);
    }
    for (size_t r = 0; r < rows; ++r) {
        maps[r] = { 0, int32_t(rows - 1 - r) };
        traits->from_float(x.data() + maps[r].i2 * k, quant.data() + r * pitch, k);
    }
    for (size_t e = 0; e < 3 * slots; ++e) {
        for (size_t j = 0; j < n; ++j) {
            for (auto & v : w) {
                v = sample(rng);
            }
            auto * weight = weights + e * bytes + j * pitch;
            traits->from_float(w.data(), weight, k);
            for (size_t r = 0; r < rows; ++r) {
                traits->vec_dot(k, &expected[e * values + r * n + j], sizeof(float), weight, 0,
                                quant.data() + r * pitch, 0, 1);
            }
        }
    }
    auto ring    = alloc_dev(2 * slots * bytes);
    auto input   = alloc_dev(x.size() * sizeof(float));
    auto mapping = alloc_dev(maps.size() * sizeof(maps[0]));
    auto output  = alloc_dev(actual.size() * sizeof(float));
    upload(input, x.data(), x.size() * sizeof(float)).wait_and_throw();
    upload(mapping, maps.data(), maps.size() * sizeof(maps[0])).wait_and_throw();
    const auto * src    = static_cast<const char *>(input.resolve(device).ptr);
    const auto * ids    = static_cast<const mmid_row_mapping *>(mapping.resolve(device).ptr);
    const auto * staged = static_cast<const uint8_t *>(ring.resolve(device).ptr);
    auto *       dst    = static_cast<float *>(output.resolve(device).ptr);
    // Serial adds a dependency on the immediately preceding readers. Late submits the next
    // copy after those readers, but waits only for the previous use of its own region.
    enum class path { serial, prefetch, observed, late, bare };
    auto run = [&](path mode, bool warmup) {
        using clock                     = std::chrono::steady_clock;
        const bool               marked = timed && mode != path::bare;
        std::vector<sycl::event> copies[2];
        sycl::event              first[windows], last[windows], readers[windows], consumer[windows], end_mark[windows];
        auto                     stage = [&](size_t i) {
            auto & ready = copies[i % 2];
            ready.clear();
            std::vector<sycl::event> deps;
            if (i >= 2) {
                deps.push_back(readers[i - 2]);
            }
            if (mode == path::observed) {
                std::vector<sycl::event> marks;
                if (i) {
                    marks.push_back(copies[(i - 1) % 2].back());
                }
                ggml_sycl_submit_marker<class q8_free_mark>(*observer, marks);
                marks.insert(marks.end(), deps.begin(), deps.end());
                ggml_sycl_submit_marker<class q8_start_mark>(*observer, marks);
            }
            if (mode == path::serial && i) {
                deps.push_back(readers[i - 1]);
            }
            for (size_t j = 0; j < slots; ++j) {
                ready.push_back(ggml_sycl::mem_copy_async(ring, (i % 2 * slots + j) * bytes, host,
                                                                              (i % 3 * slots + j) * bytes, bytes, bcs, deps));
            }
            if (mode == path::observed) {
                end_mark[i] = ggml_sycl_submit_marker<class q8_end_mark>(*observer, { ready.back() });
            }
        };
        ggml_sycl::mem_fill_async(output, 0xff, actual.size() * sizeof(float), q).wait_and_throw();
        const auto staged_before = ggml_sycl::mem_copy_staged_wait_census_this_thread().staged_h2d;
        const auto begin         = clock::now();
        auto       submitted     = begin;
        try {
            stage(0);
            for (size_t i = 0; i < windows; ++i) {
                const bool early = mode == path::prefetch || mode == path::observed || mode == path::bare;
                if (early && i + 1 < windows) {
                    stage(i + 1);
                }
                if (marked) {
                    consumer[i] = ggml_sycl_submit_marker<class q8_consumer_mark>(q);
                }
                q.ext_oneapi_submit_barrier(copies[i % 2]);
                if (marked) {
                    ggml_sycl_submit_marker<class q8_ready_mark>(q);
                }
                for (size_t j = 0; j < slots; ++j) {
                    auto dot = ggml_sycl::pp_q8_dot(q, staged + (i % 2 * slots + j) * bytes, src, ids,
                                                    dst + (i * slots + j) * values, rows, k, n, 1, k * sizeof(float),
                                                    k * sizeof(float));
                    if (j == 0) {
                        first[i] = dot;
                    }
                    if (j + 1 == slots) {
                        last[i] = dot;
                    }
                }
                readers[i] = q.ext_oneapi_submit_barrier();
                if (!early && i + 1 < windows) {
                    stage(i + 1);
                }
            }
            submitted = clock::now();
            q.wait_and_throw();
            bcs.wait_and_throw();
            if (observer) {
                observer->wait_and_throw();
            }
        } catch (...) {
            // The fixture owns both complete regions and all sources until all submitted work drains.
            q.wait();
            bcs.wait();
            if (observer) {
                observer->wait();
            }
            throw;
        }
        const auto done = clock::now();
        require(ggml_sycl::mem_copy_staged_wait_census_this_thread().staged_h2d == staged_before,
                "window replay took a host bounce");
        require(!ggml_sycl_async_failure_since(failures), "asynchronous window failure");
        download(actual.data(), output, actual.size() * sizeof(float));
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i]) || actual[i] != expected[i % expected.size()]) {
                throw std::runtime_error("window parity failure at float " + std::to_string(i));
            }
        }
        using namespace sycl::info::event_profiling;
        uint64_t gap   = 0;
        size_t   ahead = 0;
        for (size_t i = 1; timed && i < windows; ++i) {
            const auto start = first[i].get_profiling_info<command_start>();
            const auto stop  = last[i - 1].get_profiling_info<command_end>();
            require(stop && start >= stop, "invalid dot timestamps");
            gap += start - stop;
            if (mode == path::observed) {
                const auto copied = end_mark[i].get_profiling_info<command_end>();
                const auto seen   = consumer[i - 1].get_profiling_info<command_end>();
                require(copied && seen, "missing observer timestamp");
                ahead += copied <= seen;
            }
        }
        using ms           = std::chrono::duration<double, std::milli>;
        const char * label = mode == path::bare     ? "bare" :
                             mode == path::serial   ? "serial" :
                             mode == path::late     ? "late" :
                             mode == path::observed ? "observed" :
                                                      "prefetch";
        std::fprintf(stderr,
                     "Q8_WINDOWS mode=%s warmup=%d windows=%zu copies=%zu checked=%zu submit_ms=%.3f "
                     "wall_ms=%.3f profiling=%d gap_ms=%.3f next_mark_ahead=%d parity=PASS\n",
                     label, int(warmup), windows, windows * slots, actual.size(), ms(submitted - begin).count(),
                     ms(done - begin).count(), int(timed), timed ? double(gap) / 1e6 : -1.0,
                     mode == path::observed ? int(ahead) : -1);
    };
    if (!timed) {
        // No producer queue, consumer marks or event timestamp queries in the wall control.
        run(path::bare, true);
        for (path mode : { path::serial, path::bare, path::late, path::late, path::bare, path::serial }) {
            run(mode, false);
        }
        return;
    }
    run(path::observed, true);
    for (path mode : { path::serial, path::bare, path::prefetch, path::observed, path::late, path::late, path::observed,
                       path::prefetch, path::bare, path::serial }) {
        run(mode, false);
    }
}

#if GGML_SYCL_DNNL
#    include "moe-pp-mixed-replay.hpp"
#    include "moe-pp-stage-profile-replay.hpp"
#endif
#include "moe-pp-dequant-variants-replay.hpp"

bool run_dequant_parity_checks(const std::string & types_filter,
                               bool                iq4_bench    = false,
                               bool                q8_dot       = false,
                               bool                q8_windows   = false,
                               const char *        mixed_routes = nullptr,
                               bool                split_replay = false,
                               const char *        stage_routes = nullptr,
                               size_t              stage_group_experts = 34,
                               bool                dequant_variants    = false) {
    try {
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> sycl_backend(ggml_backend_sycl_init(0),
                                                                                 &ggml_backend_free);
        require(sycl_backend != nullptr, "SYCL backend init failed for dequant parity check");
        ggml_sycl::unified_cache * cache = ggml_sycl::get_unified_cache_for_device(0);
        require(cache != nullptr, "SYCL unified cache unavailable for device 0");
        sycl::queue & q      = cache->get_queue();
        const int     device = ggml_sycl_get_device_id_from_queue(q);

        auto alloc_dev = [&](size_t bytes) -> ggml_sycl::mem_handle {
            ggml_sycl::alloc_request req{};
            req.queue                          = &q;
            req.device                         = device;
            req.size                           = bytes;
            req.intent.role                    = ggml_sycl::alloc_role::COMPUTE;
            req.intent.category                = ggml_sycl::runtime_category::COMPUTE;
            req.intent.constraints.must_device = true;
            ggml_sycl::mem_handle         h    = ggml_sycl::unified_allocate(req);
            const ggml_sycl::resolved_ptr r    = h.resolve(device);
            require(h.valid() && r.on_device && r.ptr != nullptr, "device compute allocation failed in dequant parity");
            return h;
        };

        auto copy_h2d = [&](const ggml_sycl::mem_handle & dst_dev, const void * src_host, size_t bytes) -> sycl::event {
            ggml_sycl::mem_handle src_h =
                ggml_sycl_memcpy_handle_for_raw_ptr(src_host, -1, GGML_LAYOUT_AOS, false, false, bytes);
            return ggml_sycl::mem_copy_async(dst_dev, src_h, bytes, q);
        };

        auto copy_d2h = [&](void * dst_host, const ggml_sycl::mem_handle & src_dev, size_t bytes) {
            ggml_sycl::mem_handle dst_h =
                ggml_sycl_memcpy_handle_for_raw_ptr(dst_host, -1, GGML_LAYOUT_AOS, false, false, bytes);
            ggml_sycl::mem_copy_async(dst_h, src_dev, bytes, q).wait_and_throw();
        };

        if (dequant_variants) {
            return bench_dequant_variants(*cache, alloc_dev, copy_h2d, copy_d2h);
        }
        if (stage_routes) {
#if GGML_SYCL_DNNL
            bench_stage_profile(*static_cast<ggml_backend_sycl_context *>(sycl_backend->context), *cache,
                                stage_routes, stage_group_experts, alloc_dev, copy_h2d);
            return true;
#else
            throw std::runtime_error("--stage-profile requires oneDNN");
#endif
        }
        if (mixed_routes) {
#if GGML_SYCL_DNNL
            bench_q8_mixed(*static_cast<ggml_backend_sycl_context *>(sycl_backend->context), *cache, mixed_routes,
                           split_replay, alloc_dev, copy_h2d, copy_d2h);
            return true;
#else
            (void) split_replay;
            throw std::runtime_error("--q8-mixed and --q8-split require oneDNN");
#endif
        }
        if (q8_windows) {
            bench_q8_windows(*cache, device, alloc_dev, copy_h2d, copy_d2h);
            return true;
        }
        if (q8_dot) {
            ggml_cpu_init();
            const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
            require(traits && traits->from_float && traits->vec_dot, "no CPU Q8_0 reference");
            constexpr size_t blocks = ggml_sycl::pp_q8_max_blocks;
            auto             caps   = ggml_sycl_info().devices[device].xmx_caps;
            require(ggml_sycl::pp_q8_dot_supported(caps, blocks), "device cannot launch staged Q8_0 tile");
            caps.max_work_group_size = ggml_sycl::pp_q8_threads - 1;
            require(!ggml_sycl::pp_q8_dot_supported(caps, blocks), "accepted undersized work-group");
            caps.max_work_group_size = ggml_sycl::pp_q8_threads;
            caps.slm_size            = blocks * ggml_sycl::pp_q8_tile_rows * sizeof(ggml_sycl::pp_q8_activation) - 1;
            require(!ggml_sycl::pp_q8_dot_supported(caps, blocks), "accepted insufficient local memory");
            ++caps.slm_size;
            require(ggml_sycl::pp_q8_dot_supported(caps, blocks), "rejected exact tile capacity");
            caps.sub_group_size_count = 1;
            caps.sub_group_sizes[0]   = 16;
            require(!ggml_sycl::pp_q8_dot_supported(caps, blocks), "accepted device without subgroup 32");
            std::mt19937                          rng(805);
            std::uniform_real_distribution<float> sample(-3.0f, 3.0f);
            bool                                  pass = true;
            for (int k : { 32, 512, 2048 }) {
                const int                           n      = k == 32 ? 129 : (k == 512 ? 2048 : 512);
                const size_t                        stride = k + 8;
                const std::vector<mmid_row_mapping> maps   = {
                    { 1, 2 },
                    { 0, 0 },
                    { 3, 1 },
                    { 0, 1 },
                    { 1, 2 }
                };
                // Poison the unused rows too: a partial four-row tile must not write past its expert.
                std::vector<float> x(6 * stride), w(k), out(n * (maps.size() + 3));
                for (auto & v : x) {
                    v = sample(rng);
                }
                std::fill_n(x.begin(), k, 0.0f);
                for (int i = 0; i < k; ++i) {
                    x[2 * stride + i] = i % 32 == 0 ? 127.0f : float(i % 32) - 15.5f;
                }
                const size_t         pitch = ggml_row_size(GGML_TYPE_Q8_0, k);
                std::vector<uint8_t> weights(n * pitch), quant(pitch);
                for (int i = 0; i < n; ++i) {
                    for (auto & v : w) {
                        v = sample(rng);
                    }
                    traits->from_float(w.data(), weights.data() + i * pitch, k);
                }
                auto a = alloc_dev(x.size() * sizeof(float));
                auto b = alloc_dev(weights.size());
                auto m = alloc_dev(maps.size() * sizeof(maps[0]));
                auto y = alloc_dev(out.size() * sizeof(float));
                copy_h2d(a, x.data(), x.size() * sizeof(float)).wait_and_throw();
                copy_h2d(b, weights.data(), weights.size()).wait_and_throw();
                copy_h2d(m, maps.data(), maps.size() * sizeof(maps[0])).wait_and_throw();
                for (size_t rows = 1; rows <= maps.size(); ++rows) {
                    ggml_sycl::mem_fill_async(y, 0xff, out.size() * sizeof(float), q).wait_and_throw();
                    ggml_sycl::pp_q8_dot(q, b.resolve(device).ptr, static_cast<const char *>(a.resolve(device).ptr),
                                         static_cast<const mmid_row_mapping *>(m.resolve(device).ptr),
                                         static_cast<float *>(y.resolve(device).ptr), rows, k, n, 2,
                                         stride * sizeof(float), 2 * stride * sizeof(float))
                        .wait_and_throw();
                    copy_d2h(out.data(), y, out.size() * sizeof(float));
                    size_t mismatches = 0;
                    for (size_t i = 0; i < rows; ++i) {
                        const auto map = maps[i];
                        traits->from_float(x.data() + (map.i2 * 2 + map.i1 % 2) * stride, quant.data(), k);
                        for (int j = 0; j < n; ++j) {
                            float ref = 0;
                            traits->vec_dot(k, &ref, sizeof(ref), weights.data() + j * pitch, 0, quant.data(), 0, 1);
                            mismatches += !std::isfinite(ref) || ref != out[i * n + j];
                        }
                    }
                    for (size_t i = rows * n; i < out.size(); ++i) {
                        mismatches += !std::isnan(out[i]);
                    }
                    std::fprintf(stderr, "Q8_DOT k=%d n=%d elements=%zu mismatches=%zu\n", k, n, rows * n, mismatches);
                    pass &= mismatches == 0;
                }
            }
            return pass;
        }
        if (iq4_bench) {
            // Qwen3.8 gate/up and down at a 68-expert window, then a non-256 multiple and a second launch.
            bench_iq4_nl(q, device, alloc_dev, copy_h2d, copy_d2h, 2560, 640, 68);
            bench_iq4_nl(q, device, alloc_dev, copy_h2d, copy_d2h, 640, 2560, 68);
            bench_iq4_nl(q, device, alloc_dev, copy_h2d, copy_d2h, 96, 3, GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS + 1);
            return true;
        }

        constexpr int64_t n_experts    = static_cast<int64_t>(GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS);
        constexpr int64_t ne00         = 512;
        constexpr int64_t ne01         = 16;
        constexpr int64_t weight_elems = ne00 * ne01;
        constexpr size_t  fp16_bytes =
            static_cast<size_t>(n_experts) * static_cast<size_t>(weight_elems) * sizeof(sycl::half);

        std::mt19937                          rng(2601);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        bool                                  all_ok = true;

        for (ggml_type type : k_dequant_parity_types) {
            if (!filter_takes_type(types_filter, type)) {
                continue;
            }
            const size_t expert_bytes = ggml_row_size(type, ne00) * static_cast<size_t>(ne01);
            const size_t total_bytes  = static_cast<size_t>(n_experts) * expert_bytes;

            std::vector<float> weight_f32(static_cast<size_t>(n_experts) * static_cast<size_t>(weight_elems));
            for (float & v : weight_f32) {
                v = dist(rng);
            }
            std::vector<uint8_t> host_bytes(total_bytes);
            const size_t         written =
                ggml_quantize_chunk(type, weight_f32.data(), host_bytes.data(), 0, n_experts * ne01, ne00, nullptr);
            require(written == host_bytes.size(), std::string("quantize wrote wrong size for ") + ggml_type_name(type));

            ggml_sycl::mem_handle experts_dev_h    = alloc_dev(total_bytes);
            ggml_sycl::mem_handle batched_dst_h    = alloc_dev(fp16_bytes);
            ggml_sycl::mem_handle single_dst_h     = alloc_dev(fp16_bytes);
            auto *                experts_dev_base = static_cast<uint8_t *>(experts_dev_h.resolve(device).ptr);
            auto *                batched_dst      = static_cast<sycl::half *>(batched_dst_h.resolve(device).ptr);
            auto *                single_dst       = static_cast<sycl::half *>(single_dst_h.resolve(device).ptr);

            std::vector<const void *> host_ptrs(static_cast<size_t>(n_experts));
            for (int64_t e = 0; e < n_experts; ++e) {
                host_ptrs[static_cast<size_t>(e)] = experts_dev_base + static_cast<size_t>(e) * expert_bytes;
            }

            sycl::event experts_ev = copy_h2d(experts_dev_h, host_bytes.data(), total_bytes);
            sycl::event fill_b_ev  = ggml_sycl::mem_fill_async(batched_dst_h, 0xA5, fp16_bytes, q);
            sycl::event fill_s_ev  = ggml_sycl::mem_fill_async(single_dst_h, 0x5A, fp16_bytes, q);

            const bool supports = ggml_sycl_dequant_batch_supports_layout(type, GGML_LAYOUT_AOS);
            require(supports, std::string("ggml_sycl_dequant_batch_supports_layout returned false for AOS ") +
                                  ggml_type_name(type));

            // One pointer past the table, none, or a null one among them: each must be refused, returning no event.
            std::vector<const void *> too_many(GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS + 1, host_ptrs[0]);
            require(!ggml_sycl_dequant_batch_to_fp16(q, type, GGML_LAYOUT_AOS, too_many.data(), too_many.size(),
                                                     batched_dst, weight_elems, ne00, ne01, {}),
                    std::string("ggml_sycl_dequant_batch_to_fp16 took more experts than its table for ") +
                        ggml_type_name(type));
            require(!ggml_sycl_dequant_batch_to_fp16(q, type, GGML_LAYOUT_AOS, host_ptrs.data(), 0, batched_dst,
                                                     weight_elems, ne00, ne01, {}),
                    std::string("ggml_sycl_dequant_batch_to_fp16 took an empty batch for ") + ggml_type_name(type));
            std::vector<const void *> with_null = host_ptrs;
            with_null.back()                    = nullptr;
            require(!ggml_sycl_dequant_batch_to_fp16(q, type, GGML_LAYOUT_AOS, with_null.data(), with_null.size(),
                                                     batched_dst, weight_elems, ne00, ne01, {}),
                    std::string("ggml_sycl_dequant_batch_to_fp16 took a null source for ") + ggml_type_name(type));

            const std::optional<sycl::event> batch_ev =
                ggml_sycl_dequant_batch_to_fp16(q, type, GGML_LAYOUT_AOS, host_ptrs.data(), host_ptrs.size(),
                                                batched_dst, weight_elems, ne00, ne01, { experts_ev, fill_b_ev });
            require(batch_ev.has_value(),
                    std::string("ggml_sycl_dequant_batch_to_fp16 returned nullopt for ") + ggml_type_name(type));
            sycl::event(*batch_ev).wait_and_throw();

            fill_s_ev.wait_and_throw();
            for (int64_t e = 0; e < n_experts; ++e) {
                const std::optional<sycl::event> single_ev =
                    ggml_sycl_dequant_single_to_fp16(q, type, GGML_LAYOUT_AOS, host_ptrs[static_cast<size_t>(e)],
                                                     single_dst + e * weight_elems, weight_elems, ne00, ne01);
                require(single_ev.has_value(),
                        std::string("ggml_sycl_dequant_single_to_fp16 returned nullopt for ") + ggml_type_name(type));
                sycl::event(*single_ev).wait_and_throw();
            }

            std::vector<uint16_t> batched_bits(fp16_bytes / sizeof(uint16_t), 0x7E00);
            std::vector<uint16_t> single_bits(batched_bits.size(), 0x7E01);
            copy_d2h(batched_bits.data(), batched_dst_h, fp16_bytes);
            copy_d2h(single_bits.data(), single_dst_h, fp16_bytes);

            size_t mismatches = 0;
            for (size_t i = 0; i < batched_bits.size(); ++i) {
                if (batched_bits[i] != single_bits[i]) {
                    ++mismatches;
                }
            }
            std::fprintf(stderr, "DEQUANT_PARITY type=%s experts=%lld ne00=%lld ne01=%lld mismatches=%zu -> %s\n",
                         ggml_type_name(type), static_cast<long long>(n_experts), static_cast<long long>(ne00),
                         static_cast<long long>(ne01), mismatches, mismatches == 0 ? "PASS" : "FAIL");
            if (mismatches != 0) {
                all_ok = false;
            }
        }

        if (filter_takes_type(types_filter, GGML_TYPE_Q8_0)) {
            const std::vector<layout_mode> uniform_phase = { GGML_LAYOUT_AOS, GGML_LAYOUT_AOS, GGML_LAYOUT_AOS };
            const std::vector<layout_mode> mixed_phase   = { GGML_LAYOUT_AOS, GGML_LAYOUT_SOA, GGML_LAYOUT_AOS,
                                                             GGML_LAYOUT_SOA };
            layout_mode                    detected      = GGML_LAYOUT_SOA;
            require(ggml_sycl::moe_pp_phase_uniform_layout(uniform_phase, 0, uniform_phase.size(), &detected) &&
                        detected == GGML_LAYOUT_AOS,
                    "moe_pp_phase_uniform_layout failed on uniform AOS phase");
            require(!ggml_sycl::moe_pp_phase_uniform_layout(mixed_phase, 0, mixed_phase.size(), &detected),
                    "moe_pp_phase_uniform_layout accepted mixed AOS/SOA phase");
            const std::vector<layout_mode> soa_phase = { GGML_LAYOUT_AOS, GGML_LAYOUT_SOA, GGML_LAYOUT_SOA };
            require(ggml_sycl::moe_pp_phase_uniform_layout(soa_phase, 1, 3, &detected) && detected == GGML_LAYOUT_SOA,
                    "moe_pp_phase_uniform_layout failed on a uniform SOA subrange");
            require(ggml_sycl_dequant_batch_supports_layout(GGML_TYPE_Q8_0, GGML_LAYOUT_SOA) == env_batches_q8_soa(),
                    "Q8_0 SOA batched dequant did not honor its switch");
            require(!ggml_sycl_dequant_batch_supports_layout(GGML_TYPE_Q8_0, GGML_LAYOUT_COALESCED) &&
                        !ggml_sycl_dequant_batch_supports_layout(GGML_TYPE_Q8_0, GGML_LAYOUT_XMX_TILED) &&
                        !ggml_sycl_dequant_batch_supports_layout(GGML_TYPE_Q6_K, GGML_LAYOUT_SOA),
                    "batched dequant claimed an unsupported layout");

            // Independent SOA fixture. Each expert is AOS blocks with scales and quants that differ by row, block and
            // expert, laid out by the host producer of q8-scale-plane.hpp (one matrix of `rows` rows: the scale of
            // block kb of row r is element kb * rows + r of its plane); the reference is ggml's own Q8_0
            // dequantization of those blocks, rounded to f16 to nearest even like the kernel. Reverse the pointer
            // table and leave gaps between experts so no two are adjacent at the dense stride.
            auto check_soa = [&](int64_t k, int64_t rows) {
                constexpr size_t cap   = GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS;
                constexpr size_t slots = cap + 1;
                constexpr size_t guard = 13;  // halves, not bytes
                const size_t     elems = size_t(k * rows);
                const size_t     nb    = elems / QK8_0;
                const size_t     pitch = ggml_row_size(GGML_TYPE_Q8_0, k) * rows + 6;
                const size_t     bytes = (slots * elems + 2 * guard) * sizeof(sycl::half);
                require(k / QK8_0 > 1 && rows > 1, "the Q8_0 SOA fixture cannot tell the scale orders apart");
                auto   src_h = alloc_dev(slots * pitch);
                auto   old_h = alloc_dev(slots * pitch);
                auto   dst_h = alloc_dev(bytes);
                auto   ref_h = alloc_dev(bytes);
                auto * src   = static_cast<uint8_t *>(src_h.resolve(device).ptr);
                auto * old   = static_cast<uint8_t *>(old_h.resolve(device).ptr);
                auto * dst   = static_cast<sycl::half *>(dst_h.resolve(device).ptr) + guard;
                auto * ref   = static_cast<sycl::half *>(ref_h.resolve(device).ptr) + guard;

                std::vector<uint8_t>      host(slots * pitch, 0xCC);
                std::vector<uint8_t>      host_old(slots * pitch, 0xCC);  // the scale plane in block order
                std::vector<const void *> ptrs(slots), old_ptrs(slots);
                std::vector<uint16_t>     expected(bytes / sizeof(sycl::half), 0x5A5A);
                const auto                to_float = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
                std::vector<block_q8_0>   aos(nb);
                for (size_t e = 0; e < slots; ++e) {
                    const size_t off = (slots - 1 - e) * pitch + 2;
                    ptrs[e]          = src + off;
                    old_ptrs[e]      = old + off;
                    for (size_t row = 0; row < size_t(rows); ++row) {
                        for (size_t kb = 0; kb < size_t(k / QK8_0); ++kb) {
                            const size_t b     = row * size_t(k / QK8_0) + kb;
                            const float  sign  = (row + kb + e) % 5 == 0 ? -1.0f : 1.0f;
                            const float  scale = sign * (1.0f + float((row * 7 + kb * 3 + e) % 8) / 8.0f) *
                                                std::ldexp(1.0f, int((row + 2 * kb + e) % 7) - 3);
                            const ggml_fp16_t d = ggml_fp32_to_fp16(scale);
                            std::memcpy(&aos[b].d, &d, sizeof(d));
                            for (size_t j = 0; j < QK8_0; ++j) {
                                aos[b].qs[j] = int8_t(b * 53 + j * 29 + e * 31);
                            }
                        }
                    }
                    ggml_sycl_q8_0_aos_to_soa_kbn_host(host.data() + off, aos.data(), k, rows, rows);
                    std::memcpy(host_old.data() + off, host.data() + off, elems);
                    for (size_t b = 0; b < nb; ++b) {
                        std::memcpy(host_old.data() + off + elems + b * 2, &aos[b].d, 2);
                    }
                    for (size_t b = 0; b < nb; ++b) {
                        float f[QK8_0];
                        to_float(&aos[b], f, QK8_0);
                        for (size_t j = 0; j < QK8_0; ++j) {
                            expected[guard + e * elems + b * QK8_0 + j] = ggml_fp32_to_fp16(f[j]);
                        }
                    }
                }
                copy_h2d(src_h, host.data(), host.size()).wait_and_throw();
                copy_h2d(old_h, host_old.data(), host_old.size()).wait_and_throw();
                auto rejected = [&](size_t count, sycl::half * out, int64_t len, int64_t width, int64_t height) {
                    return !ggml_sycl_dequant_batch_to_fp16(q, GGML_TYPE_Q8_0, GGML_LAYOUT_SOA, ptrs.data(), count, out,
                                                            len, width, height, {});
                };
                require(rejected(slots, dst, elems, k, rows) && rejected(0, dst, elems, k, rows) &&
                            rejected(1, nullptr, elems, k, rows) && rejected(1, dst, elems + 1, k, rows) &&
                            rejected(1, dst, elems, 16, elems / 16) && rejected(1, dst, 0, k, 0) &&
                            rejected(1, dst, elems, INT64_MAX - 31, 2) &&
                            rejected(1, dst, INT64_MAX - 31, INT64_MAX - 31, 1),
                        "Q8_0 SOA accepted an invalid batch or shape");
                const void * last = ptrs[cap - 1];
                ptrs[cap - 1]     = nullptr;
                require(rejected(cap, dst, elems, k, rows), "Q8_0 SOA accepted a null source");
                ptrs[cap - 1] = last;
                if (!env_batches_q8_soa()) {
                    require(rejected(1, dst, elems, k, rows), "Q8_0 SOA launched with its switch off");
                    return;
                }
                // The single-expert path against the same reference, guards included.
                ggml_sycl::mem_fill_async(ref_h, 0x5A, bytes, q).wait_and_throw();
                for (size_t e = 0; e < slots; ++e) {
                    auto ev = ggml_sycl_dequant_single_to_fp16(q, GGML_TYPE_Q8_0, GGML_LAYOUT_SOA, ptrs[e],
                                                               ref + e * elems, elems, k, rows);
                    require(ev.has_value(), "Q8_0 SOA single dequant refused");
                }
                q.wait_and_throw();
                std::vector<uint16_t> got(expected.size());
                copy_d2h(got.data(), ref_h, bytes);
                {
                    size_t mismatches = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        mismatches += got[i] != expected[i];
                    }
                    std::fprintf(stderr,
                                 "DEQUANT_PARITY Q8_0 SOA single experts=%zu ne00=%lld ne01=%lld mismatches=%zu\n",
                                 slots, (long long) k, (long long) rows, mismatches);
                    require(mismatches == 0, "Q8_0 SOA single dequant differs from ggml's dequantization");
                }
                for (size_t count : { size_t(1), cap - 1, cap, slots }) {
                    const auto fill = ggml_sycl::mem_fill_async(dst_h, 0xA5, bytes, q);
                    for (size_t first = 0; first < count; first += cap) {
                        auto ev = ggml_sycl_dequant_batch_to_fp16(q, GGML_TYPE_Q8_0, GGML_LAYOUT_SOA,
                                                                  ptrs.data() + first, std::min(cap, count - first),
                                                                  dst + first * elems, elems, k, rows, { fill });
                        require(ev.has_value(), "Q8_0 SOA batch refused");
                        ev->wait_and_throw();
                    }
                    copy_d2h(got.data(), dst_h, bytes);
                    size_t mismatches = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        const bool written = i >= guard && i < guard + count * elems;
                        mismatches += got[i] != (written ? expected[i] : 0xA5A5);
                    }
                    std::fprintf(stderr, "DEQUANT_PARITY Q8_0 SOA experts=%zu ne00=%lld ne01=%lld mismatches=%zu\n",
                                 count, (long long) k, (long long) rows, mismatches);
                    require(mismatches == 0, "Q8_0 SOA mismatch or guard overwritten");
                }
                // Control: the same blocks with the scale plane in block order. Every expert's output must differ
                // from the reference, or the fixture cannot tell the two orders apart.
                {
                    const auto fill = ggml_sycl::mem_fill_async(dst_h, 0xA5, bytes, q);
                    auto ev = ggml_sycl_dequant_batch_to_fp16(q, GGML_TYPE_Q8_0, GGML_LAYOUT_SOA, old_ptrs.data(), cap,
                                                              dst, elems, k, rows, { fill });
                    require(ev.has_value(), "Q8_0 SOA batch refused the old-order control");
                    ev->wait_and_throw();
                    copy_d2h(got.data(), dst_h, bytes);
                    size_t same = 0;
                    for (size_t e = 0; e < cap; ++e) {
                        same += std::equal(got.begin() + guard + e * elems, got.begin() + guard + (e + 1) * elems,
                                           expected.begin() + guard + e * elems);
                    }
                    std::fprintf(stderr,
                                 "DEQUANT_PARITY Q8_0 SOA old-order control experts=%zu ne00=%lld ne01=%lld "
                                 "experts_matching_reference=%zu\n",
                                 cap, (long long) k, (long long) rows, same);
                    require(same == 0,
                            "the old-order control matches the reference: the fixture cannot tell the "
                            "scale orders apart");
                }
            };
            check_soa(160, 96);
            check_soa(96, 160);
            check_soa(160, 9);  // an odd block count per row and a row count no group of 4 divides
            check_soa(64, 37);

            constexpr int64_t n_mix          = 2;
            const size_t      q8_expert_size = ggml_row_size(GGML_TYPE_Q8_0, ne00) * static_cast<size_t>(ne01);
            const size_t      mix_fp16_bytes =
                static_cast<size_t>(n_mix) * static_cast<size_t>(weight_elems) * sizeof(sycl::half);
            std::vector<float> mix_f32(static_cast<size_t>(n_mix) * static_cast<size_t>(weight_elems));
            for (float & v : mix_f32) {
                v = dist(rng);
            }
            std::vector<uint8_t> mix_aos_host(static_cast<size_t>(n_mix) * q8_expert_size);
            const size_t mix_written = ggml_quantize_chunk(GGML_TYPE_Q8_0, mix_f32.data(), mix_aos_host.data(), 0,
                                                           n_mix * ne01, ne00, nullptr);
            require(mix_written == mix_aos_host.size(), "Q8_0 mixed-layout quantize wrote wrong size");

            ggml_sycl::mem_handle mix_aos_dev_h  = alloc_dev(mix_aos_host.size());
            ggml_sycl::mem_handle exp1_soa_dev_h = alloc_dev(q8_expert_size);
            ggml_sycl::mem_handle fallback_dst_h = alloc_dev(mix_fp16_bytes);
            ggml_sycl::mem_handle ref_dst_h      = alloc_dev(mix_fp16_bytes);

            copy_h2d(mix_aos_dev_h, mix_aos_host.data(), mix_aos_host.size()).wait_and_throw();
            auto * mix_aos_ptr  = static_cast<uint8_t *>(mix_aos_dev_h.resolve(device).ptr);
            void * exp1_soa_ptr = exp1_soa_dev_h.resolve(device).ptr;
            reorder_q8_0_aos_to_soa_kbn_sycl(mix_aos_ptr + q8_expert_size, exp1_soa_ptr, ne00, ne01, ne01, &q);
            q.wait_and_throw();

            std::vector<const void *> mix_ptrs = { mix_aos_ptr, exp1_soa_ptr };

            auto * fallback_dst = static_cast<sycl::half *>(fallback_dst_h.resolve(device).ptr);
            auto * ref_dst      = static_cast<sycl::half *>(ref_dst_h.resolve(device).ptr);
            // The batch API takes one layout. A mixed phase must fail the executor's uniformity check above
            // and use this per-expert fallback, never pass mixed pointers as if both were SOA.

            ggml_sycl::mem_fill_async(fallback_dst_h, 0xA5, mix_fp16_bytes, q).wait_and_throw();
            ggml_sycl::mem_fill_async(ref_dst_h, 0x5A, mix_fp16_bytes, q).wait_and_throw();

            const layout_mode mix_layouts[2] = { GGML_LAYOUT_AOS, GGML_LAYOUT_SOA };
            for (int64_t e = 0; e < n_mix; ++e) {
                const std::optional<sycl::event> ev = ggml_sycl_dequant_single_to_fp16(
                    q, GGML_TYPE_Q8_0, mix_layouts[e], mix_ptrs[static_cast<size_t>(e)],
                    fallback_dst + e * weight_elems, weight_elems, ne00, ne01);
                require(ev.has_value(), "ggml_sycl_dequant_single_to_fp16 failed in mixed-layout fallback");
                sycl::event(*ev).wait_and_throw();

                const std::optional<sycl::event> ref_ev = ggml_sycl_dequant_single_to_fp16(
                    q, GGML_TYPE_Q8_0, GGML_LAYOUT_AOS, mix_aos_ptr + static_cast<size_t>(e) * q8_expert_size,
                    ref_dst + e * weight_elems, weight_elems, ne00, ne01);
                require(ref_ev.has_value(), "ggml_sycl_dequant_single_to_fp16 failed for AOS reference");
                sycl::event(*ref_ev).wait_and_throw();
            }

            std::vector<uint16_t> fb_bits(static_cast<size_t>(n_mix) * static_cast<size_t>(weight_elems));
            std::vector<uint16_t> ref_bits(static_cast<size_t>(n_mix) * static_cast<size_t>(weight_elems));
            copy_d2h(fb_bits.data(), fallback_dst_h, mix_fp16_bytes);
            copy_d2h(ref_bits.data(), ref_dst_h, mix_fp16_bytes);

            size_t mix_mismatches = 0;
            for (size_t i = 0; i < fb_bits.size(); ++i) {
                if (fb_bits[i] != ref_bits[i]) {
                    ++mix_mismatches;
                }
            }
            std::fprintf(stderr, "DEQUANT_PARITY mixed_layout_fallback=Q8_0_AOS+SOA mismatches=%zu -> %s\n",
                         mix_mismatches, mix_mismatches == 0 ? "PASS" : "FAIL");
            if (mix_mismatches != 0) {
                all_ok = false;
            }
        }

        q.wait_and_throw();
        return all_ok;
    } catch (const sycl::exception & e) {
        std::fprintf(stderr, "FAIL: dequant parity SYCL exception: %s\n", e.what());
        return false;
    }
}

}  // namespace

int main(int argc, char ** argv) {
    // A child process (run_child_case) runs one Q4_0 case: with the group cap at argv[2], skewed at argv[2] rows, or
    // with argv[2] experts in one phase. --types limits the run to the types it names. --arm, last when it is given,
    // names NVFP4's arm.
    int          group_cap    = 0;
    int          skew_rows    = 0;
    int          wide_experts = 0;
    std::string  types;
    const char * arm   = "woq";
    int          nargs = argc;
    if (argc >= 3 && std::strcmp(argv[argc - 2], "--arm") == 0) {
        arm   = argv[argc - 1];
        nargs = argc - 2;
    }
    if (std::strcmp(arm, "woq") != 0 && std::strcmp(arm, "f16") != 0) {
        std::fprintf(stderr, "FAIL: --arm takes woq or f16, not %s\n", arm);
        return 1;
    }
    g_nvfp4_woq          = std::strcmp(arm, "woq") == 0;
    const bool iq4_bench = argc == 2 && std::strcmp(argv[1], "--iq4-nl-bench") == 0;
    const bool q8_dot    = argc == 2 && std::strcmp(argv[1], "--q8-dot") == 0;
    const bool q8_windows = argc == 2 && std::strcmp(argv[1], "--q8-windows") == 0;
    const bool split_replay = argc == 3 && std::strcmp(argv[1], "--q8-split") == 0;
    const char * mixed_routes = argc == 3 && (split_replay || std::strcmp(argv[1], "--q8-mixed") == 0) ? argv[2] : nullptr;
    // --stage-profile ROUTES [--group-experts N]: the model-free stage profile of a resident prompt layer-batch.
    const bool   stage_profile = (argc == 3 || argc == 5) && std::strcmp(argv[1], "--stage-profile") == 0;
    const char * stage_routes  = stage_profile ? argv[2] : nullptr;
    size_t       stage_group   = 34;
    if (stage_profile && argc == 5) {
        const int n = std::strcmp(argv[3], "--group-experts") == 0 ? std::atoi(argv[4]) : 0;
        if (n < 1 || n > int(GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS)) {
            std::fprintf(stderr, "FAIL: --group-experts takes a count from 1 to %zu, not %s\n",
                         GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS, argv[4]);
            return 1;
        }
        stage_group = size_t(n);
    }
    // --dequant-variants: the Q8_0 SOA dequant variants against the reference kernel, parity and timing, no model.
    const bool   dequant_variants = argc == 2 && std::strcmp(argv[1], "--dequant-variants") == 0;
    const bool   diagnostic   = iq4_bench || q8_dot || q8_windows || mixed_routes || stage_routes || dequant_variants;
    if (nargs == 3 && std::strcmp(argv[1], "--group-cap") == 0) {
        group_cap = std::atoi(argv[2]);
        if (group_cap < 1) {
            std::fprintf(stderr, "FAIL: --group-cap takes a count of at least 1, not %s\n", argv[2]);
            return 1;
        }
        setenv("GGML_SYCL_MOE_PP_F16_GROUP_EXPERTS_MAX", argv[2], 1);
    } else if (nargs == 3 && std::strcmp(argv[1], "--skew") == 0) {
        skew_rows = std::atoi(argv[2]);
        if (skew_rows < 64) {
            std::fprintf(stderr, "FAIL: --skew takes a row count of at least 64, not %s\n", argv[2]);
            return 1;
        }
    } else if (nargs == 3 && std::strcmp(argv[1], "--wide-phase") == 0) {
        wide_experts = std::atoi(argv[2]);
        if (wide_experts <= int(GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS) || wide_experts > k_wide_tokens * k_used) {
            std::fprintf(stderr, "FAIL: --wide-phase takes an expert count above %zu and at most %d, not %s\n",
                         GGML_SYCL_DEQUANT_BATCH_MAX_EXPERTS, k_wide_tokens * k_used, argv[2]);
            return 1;
        }
    } else if (nargs == 3 && std::strcmp(argv[1], "--types") == 0) {
        types = argv[2];
        if (!type_list_known(types)) {
            std::fprintf(stderr, "FAIL: --types takes this test's type names, separated by commas, not %s\n", argv[2]);
            return 1;
        }
    } else if (nargs != 1 && !diagnostic) {
        std::fprintf(stderr,
                     "usage: %s --iq4-nl-bench | --q8-dot | --q8-windows | --q8-mixed PROMPT_ROUTES | "
                     "--q8-split PROMPT_ROUTES | --dequant-variants | --stage-profile PROMPT_ROUTES [--group-experts N] | "
                     "[--group-cap N | --skew ROWS | --wide-phase "
                     "EXPERTS | "
                     "--types NAME[,NAME...]] [--arm woq|f16]\n",
                     argv[0]);
        return 1;
    }
    // The flag states the arm and the environment decides it, so they must agree: a run that followed the environment
    // would pass on whichever arm it happened to give.
    if (!diagnostic) {
        if (env_runs_nvfp4_woq() != g_nvfp4_woq) {
            std::fprintf(stderr,
                         "FAIL: --arm %s, but GGML_SYCL_MOE_PP_WOQ and GGML_SYCL_MOE_PP_WOQ_NVFP4 turn NVFP4's WOQ "
                         "arm %s\n",
                         arm, g_nvfp4_woq ? "off" : "on");
            return 1;
        }
        // Read once by the backend, so set these before anything touches it.
        setenv("GGML_SYCL_MOE_PP_ONEDNN_F16_BATCHED_TRACE", "1", 1);
        setenv("GGML_SYCL_MOE_ROUTE_LOG", "1", 1);
        setenv("GGML_SYCL_MOE_EXEC_TRACE", "1", 1);
        ggml_log_set(log_callback, nullptr);
    }
    if (stage_routes || dequant_variants) {
        // The batched Q8_0 SOA dequant is gated on this variable, which the backend reads once.
        setenv("GGML_SYCL_MOE_PP_Q8_0_SOA_BATCHED", "1", 1);
    }
    try {
        bool have_gpu = false;
        for (const auto & device : sycl::device::get_devices()) {
            have_gpu |= device.is_gpu();
        }
        if (!have_gpu || ggml_backend_sycl_get_device_count() < 1) {
            std::fprintf(stderr, "SKIP: no usable SYCL GPU\n");
            return LLAMA_TEST_EXIT_SKIP;
        }
        if (diagnostic) {
            return run_dequant_parity_checks({}, iq4_bench, q8_dot, q8_windows, mixed_routes, split_replay, stage_routes,
                                             stage_group, dequant_variants) ?
                       0 :
                       1;
        }
        if (!ggml_backend_sycl_weights_evictable()) {
            std::fprintf(stderr,
                         "SKIP: GGML_SYCL_WEIGHTS_EVICTABLE is off, so libllama would load these experts into the "
                         "device buffer, which this fixture does not model\n");
            return LLAMA_TEST_EXIT_SKIP;
        }
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(
            ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), &ggml_backend_free);
        require(cpu != nullptr, "CPU backend init failed");

        std::mt19937 rng(348);
        if (group_cap > 0) {
            lifecycle_fixture life(GGML_TYPE_Q4_0, rng);
            return run_case(life, cpu.get(), make_case(GGML_TYPE_Q4_0, 300, k_used, rng), true, group_cap) ? 0 : 1;
        }
        if (skew_rows > 0) {
            lifecycle_fixture life(GGML_TYPE_Q4_0, rng, static_cast<uint32_t>(skew_rows));
            return run_skew_case(life, cpu.get(), skew_rows, rng) ? 0 : 1;
        }
        if (wide_experts > 0) {
            return run_wide_phase_case(wide_experts, cpu.get(), rng) ? 0 : 1;
        }
        const auto runs_type = [&](ggml_type type) {
            return filter_takes_type(types, type);
        };
        // The capped, skewed and wide-phase cases first, each in its own process, so this one holds no model while a
        // child runs.
        int failed       = 0;
        int ran_slot     = 0;
        int ran_children = 0;
        if (runs_type(GGML_TYPE_Q4_0)) {
            for (int cap : k_group_caps) {
                if (!run_child_case("--group-cap", cap)) {
                    ++failed;
                }
            }
            for (int rows : k_skew_rows) {
                if (!run_child_case("--skew", rows)) {
                    ++failed;
                }
            }
            if (!run_child_case("--wide-phase", k_wide_phase_experts)) {
                ++failed;
            }
            ran_children = k_capped_cases + k_skew_cases + k_wide_phase_cases;
        }
        for (ggml_type type : k_types) {
            if (!runs_type(type)) {
                continue;
            }
            lifecycle_fixture life(type, rng);
            if (!run_case(life, cpu.get(), make_case(type, 64, 1, rng), true, 0)) {
                ++failed;
            }
            if (!run_case(life, cpu.get(), make_case(type, 300, k_used, rng), false, 0)) {
                ++failed;
            }
            ran_slot += k_cases_per_type;
            if (type != GGML_TYPE_NVFP4) {
                continue;
            }
            // After NVFP4's plain cases, so its [PP-MOE] line has printed and none of these may print another.
            for (int rows : k_nvfp4_hot_rows) {
                if (!run_case(life, cpu.get(), make_hot_case(rows, rng), false, 0)) {
                    ++failed;
                }
            }
            if (!run_case(life, cpu.get(), make_single_expert_case(rng), false, 0)) {
                ++failed;
            }
            ran_slot += k_nvfp4_routing_cases;
        }
        // After NVFP4's plain fixture, so its [PP-MOE] line has printed and none of these may print another.
        if (runs_type(GGML_TYPE_NVFP4)) {
            for (fixture_variant variant : k_nvfp4_variants) {
                lifecycle_fixture life(GGML_TYPE_NVFP4, rng, k_n_ubatch, variant);
                if (!run_case(life, cpu.get(), make_case(GGML_TYPE_NVFP4, 64, 1, rng), false, 0)) {
                    ++failed;
                }
            }
            ran_slot += k_nvfp4_variant_cases;
        }
        // After each type's plain fixture, for the same reason.
        if (std::all_of(std::begin(k_fused_other_types), std::end(k_fused_other_types), runs_type)) {
            for (ggml_type type : k_fused_other_types) {
                lifecycle_fixture life(type, rng, k_n_ubatch, fixture_variant::FUSED_GATE_UP);
                if (!run_case(life, cpu.get(), make_case(type, 64, 1, rng), false, 0)) {
                    ++failed;
                }
            }
            ran_slot += k_fused_other_cases;
        }
        // Run direct batched-vs-single dequant parity after all child-process cases and model fixtures,
        // so parent Level Zero / unified_cache state is never initialized before fork()/execl().
        int ran_parity = 0;
        if (std::any_of(std::begin(k_dequant_parity_types), std::end(k_dequant_parity_types), runs_type)) {
            if (!run_dequant_parity_checks(types)) {
                ++failed;
            }
            ran_parity = 1;
        }
        const int total = ran_slot + ran_children + ran_parity;
        if (failed != 0) {
            std::fprintf(stderr, "FAIL: %d of %d cases failed\n", failed, total);
            return 1;
        }
        std::fprintf(stderr,
                     "PASS: batched MoE prompt executor, %d cases (%d at the slot's own grouping, %d in child "
                     "processes%s)%s%s, NVFP4 on the %s arm\n",
                     total, ran_slot, ran_children, ran_parity ? ", 1 dequant parity" : "",
                     types.empty() ? "" : ", types ", types.c_str(), arm);
        return 0;
    } catch (const sycl::exception & e) {
        std::fprintf(stderr, "SKIP: no usable SYCL GPU: %s\n", e.what());
        return LLAMA_TEST_EXIT_SKIP;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
