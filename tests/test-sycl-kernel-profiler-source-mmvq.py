#!/usr/bin/env python3
from __future__ import annotations

import pathlib
import re
from collections.abc import Iterable

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEADER = ROOT / "ggml" / "src" / "ggml-sycl" / "sycl-kernel-profiler.hpp"
CPP = ROOT / "ggml" / "src" / "ggml-sycl" / "sycl-kernel-profiler.cpp"
COMMON = ROOT / "ggml" / "src" / "ggml-sycl" / "common.hpp"
MMVQ = ROOT / "ggml" / "src" / "ggml-sycl" / "mmvq.cpp"
FATTN = ROOT / "ggml" / "src" / "ggml-sycl" / "fattn.cpp"


def slice_between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    finish = text.index(end, begin + len(start))
    return text[begin:finish]


def test_mmvq_mxfp4_hot_submits_have_named_profile_labels() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    assert "#include \"sycl-kernel-profiler.hpp\"" in mmvq
    for label in [
        "mxfp4.gateup.xmx_tiled_dpas_m2",
        "mxfp4.gateup.xmx_tiled_dpas_m2_tg1_index",
        "mxfp4.gateup.xmx_tiled_dpas_m4",
        "mxfp4.gateup.xmx_tiled_bundle4_m2",
        "mxfp4.down.direct_final_i8",
        "mxfp4.down.direct_final_dpas",
        "mxfp4.down.same_expert_grouped",
        "mxfp4.soa.batched",
        "mxfp4.soa.pair_glu_batched",
    ]:
        assert label in mmvq
    assert mmvq.count("ggml_sycl_profile_submit(") >= 8


def test_active_packed_q8_m2_metadata_preserves_route_context() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    body = slice_between(
        mmvq,
        "static sycl::event mxfp4_pair_glu_xmx_tiled_dpas_m2_sycl",
        "template <int Repeat, int GLU_OP>\nstatic sycl::event mxfp4_pair_glu_gateup_prepack_dpas_sycl",
    )
    assert "mxfp4.gateup.xmx_tiled_dpas_m2" in body
    assert "path=packed-q8-m2" in body
    assert "tiles=" in body
    assert "total_batches=" in body
    assert "mxfp4.gateup.xmx_tiled_dpas_m2_tg1_index" in body
    assert mmvq.count('"mxfp4.gateup.xmx_tiled_dpas_m2_tg1_index"') == 1
    assert "index=tg1" in body
    assert "template <int Repeat, int GLU_OP, bool Prefetch, bool TG1Index>" in mmvq
    assert "if constexpr (TG1Index)" in body
    assert "id   = static_cast<int>(group);" in body
    assert "iid1 = 0;" in body
    assert "ggml_sycl_profile_submit(queue" in body
    assert "h.depends_on(pack_event)" in body


def test_active_packed_q8_m2_tg1_index_variant_is_default_off_decode_only() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    helper_body = slice_between(
        mmvq,
        "static bool mxfp4_moe_gateup_m2_tg1_index_enabled()",
        "\n\nint ggml_sycl_moe_down_sum_q8_soa_tg_rows_per_group_from_env",
    )
    assert 'std::getenv("GGML_SYCL_MOE_GATEUP_M2_TG1_INDEX")' in helper_body
    assert "std::atoi(env) != 0" in helper_body

    submit_body = slice_between(
        mmvq,
        "static sycl::event mxfp4_pair_glu_xmx_tiled_dpas_m2_submit",
        "template <int Repeat, bool Prefetch = false>\nstatic sycl::event mxfp4_pair_glu_xmx_tiled_v2_dpas_m2_submit",
    )
    tg1_guard = "if (mxfp4_moe_gateup_m2_tg1_index_enabled() && n_tokens == 1)"
    assert tg1_guard in submit_body
    assert submit_body.count("if (glu_op == GGML_GLU_OP_SWIGLU_OAI)") == 2
    assert submit_body.index(tg1_guard) < submit_body.rindex("if (glu_op == GGML_GLU_OP_SWIGLU_OAI)")
    assert "mxfp4_pair_glu_xmx_tiled_dpas_m2_sycl<Repeat, GGML_GLU_OP_SWIGLU_OAI, Prefetch, true>" in submit_body
    assert "mxfp4_pair_glu_xmx_tiled_dpas_m2_sycl<Repeat, GGML_GLU_OP_SWIGLU, Prefetch, true>" in submit_body
    assert "mxfp4_pair_glu_xmx_tiled_dpas_m2_sycl<Repeat, GGML_GLU_OP_SWIGLU_OAI, Prefetch, false>" in submit_body
    assert "mxfp4_pair_glu_xmx_tiled_dpas_m2_sycl<Repeat, GGML_GLU_OP_SWIGLU, Prefetch, false>" in submit_body


def test_mmvq_copy_helper_records_named_copy_event() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    body = slice_between(mmvq, "static sycl::event mmvq_submit_memcpy_with_deps", "static void mmvq_memcpy_sync")
    assert "sycl.memcpy.mmvq_with_deps" in body
    assert "ggml_sycl_profile_record_returned_event" in body
    assert "ggml_sycl::mem_copy_async" in body


def test_mmvq_activation_quantize_uses_submit_wrapper_for_host_brackets() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    helper = slice_between(
        mmvq,
        "static sycl::event mmvq_profile_",
        "static const char * mmvq_layout_name",
    )
    assert "static sycl::event mmvq_profile_submit_quantize_activation_q8_soa" in helper
    assert "mxfp4.quantize.activation_q8_soa" in helper
    assert "__builtin_FILE()" in helper
    assert "__builtin_LINE()" in helper
    assert "__builtin_FUNCTION()" in helper
    assert "ggml_sycl_profile_submit(queue" in helper
    assert "file, line, function" in helper
    assert "quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>" in helper
    assert "ggml_sycl_profile_record_returned_event" not in helper
    assert ".wait(" not in helper
    assert "mmvq_profile_record_quantize_activation_q8_soa" not in mmvq
    assert mmvq.count("mmvq_profile_submit_quantize_activation_q8_soa(") == 3


def test_mmvq_active_blind_spots_have_named_profile_labels() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    for label in [
        "mxfp4.quantize.activation_q8_soa",
        "mxfp4.pack_q8.single_col",
        "mxfp4.pack_q8.grouped_chunks",
        "mxfp4.down.zero",
        "mxfp4.down.q8_soa",
        "mxfp4.down.q8_soa_atomic",
        "mxfp4.down.q8_soa_row_group",
        "mxfp4.down.q8_dpas_tile2",
        "mxfp4.down.q8_dpas_tile4",
        "mxfp4.down.weighted_tmp_reduce",
    ]:
        assert label in mmvq

    pack_body = slice_between(
        mmvq,
        "static sycl::event mxfp4_dpas_pack_q8_single_col_groups_sycl",
        "static bool mxfp4_grouped_pack_q8_vector_enabled",
    )
    assert "ggml_sycl_profile_submit(queue" in pack_body
    assert "path=packed-q8;role=pack" in pack_body
    assert ".wait(" not in pack_body

    down_body = slice_between(
        mmvq,
        "class mxfp4_down_sum_q8_soa_kernel;",
        "bool mmvq_moe_batched_dispatch_down_sum_from_cached_q8_mxfp4",
    )
    assert "ggml_sycl_profile_submit(queue" in down_body
    assert "path=q8-soa;role=down" in down_body
    assert ".wait(" not in down_body


def test_mmvq_down_q8_dpas_tile_policy_helpers_have_stable_labels_and_metadata() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    policy_body = slice_between(
        mmvq,
        "int ggml_sycl_moe_down_q8_dpas_tile_from_env",
        "int ggml_sycl_moe_down_cached_q8_soa_tg_variant_from_env",
    )
    assert 'std::getenv("GGML_SYCL_MOE_DOWN_Q8_DPAS_TILE")' in policy_body
    assert "down_layout != GGML_LAYOUT_SOA" in policy_body
    assert "n_tokens != 1" in policy_body
    assert "mxfp4_moe_down_q8_dpas_tile_profile_label" in policy_body
    assert "mxfp4_moe_down_q8_dpas_tile_profile_metadata" in policy_body
    for label in [
        "mxfp4.down.q8_dpas_tile2",
        "mxfp4.down.q8_dpas_tile4",
        "down-q8-dpas-tile2",
        "down-q8-dpas-tile4",
    ]:
        assert label in policy_body
    for metadata in [
        "path=q8-soa;role=down;variant=dpas-tile2",
        "path=q8-soa;role=down;variant=dpas-tile4",
    ]:
        assert metadata in policy_body
    assert "mxfp4.down.q8_soa_row_group" not in policy_body
    assert "mxfp4.down.q8_soa_atomic" not in policy_body
    assert "direct-final" not in policy_body


def test_mmvq_active_direct_q8_soa_down_honors_row_group_variants() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    direct_body = slice_between(
        mmvq,
        "static const bool atomic_reduce = []() {\n        const char * env = std::getenv(\"GGML_SYCL_MOE_DOWN_SUM_DIRECT_ATOMIC\");",
        "    if (completion_event) {\n        *completion_event = event;\n    }",
    )
    assert "GGML_SYCL_MOE_DOWN_SUM_DIRECT_ATOMIC" in direct_body
    assert direct_body.index("if (atomic_reduce)") < direct_body.index("mxfp4_down_sum_q8_soa_atomic_sycl")

    assert "mxfp4_moe_down_sum_q8_soa_tg_active_rows_per_group" in direct_body
    assert "/*is_down_role=*/true, n_tokens" in direct_body
    assert "mxfp4_down_sum_q8_soa_row_group_sycl<2>" in direct_body
    assert "mxfp4_down_sum_q8_soa_row_group_sycl<4>" in direct_body
    assert "GGML_SYCL_MOE_DOWN_Q8_DPAS_TILE" in mmvq
    assert "mxfp4_moe_down_q8_dpas_tile_active" in direct_body
    assert "mxfp4_down_q8_dpas_tile_sycl<2>" in direct_body
    assert "mxfp4_down_q8_dpas_tile_sycl<4>" in direct_body
    assert "mxfp4_down_sum_q8_soa_sycl" in direct_body
    assert direct_body.index("mxfp4_down_sum_q8_soa_atomic_sycl") < direct_body.index(
        "mxfp4_moe_down_sum_q8_soa_tg_active_rows_per_group"
    )
    assert direct_body.index("mxfp4_down_sum_q8_soa_row_group_sycl<2>") < direct_body.index(
        "mxfp4_moe_down_q8_dpas_tile_active"
    )
    assert direct_body.index("mxfp4_moe_down_q8_dpas_tile_active") < direct_body.index(
        "mxfp4_down_sum_q8_soa_sycl"
    )


def test_down_q8_dpas_tile_kernel_is_default_off_and_uses_named_labels() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    down_region = slice_between(
        mmvq,
        "static sycl::event mxfp4_down_sum_q8_soa_sycl",
        "bool mmvq_moe_batched_dispatch_down_sum_from_cached_q8_mxfp4",
    )
    assert "template <int TILE_ROWS>" in down_region
    assert "mxfp4_down_q8_dpas_tile_sycl" in down_region
    assert "mxfp4.down.q8_dpas_tile2" in down_region
    assert "mxfp4.down.q8_dpas_tile4" in down_region
    assert "mxfp4_moe_down_q8_dpas_tile_active" in down_region
    assert "GGML_SYCL_MOE_DOWN_Q8_DPAS_TILE" in mmvq
    assert "mxfp4_down_q8_dpas_tile_sycl<2>" in down_region
    assert "mxfp4_down_q8_dpas_tile_sycl<4>" in down_region
    assert ".wait(" not in down_region


def test_layer_glu_down_tile_bench_depends_on_q8_producer_event() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    layer_body = slice_between(
        mmvq,
        "bool ggml_sycl_mxfp4_layer_glu_down_bench_launch",
        "bool ggml_sycl_mxfp4_mmv_id_bench_launch",
    )
    assert "down_q8_tile_requested = args.down_q8_dpas_tile_rows == 2 || args.down_q8_dpas_tile_rows == 4" in layer_body
    assert "ggml_sycl_submit_marker<mxfp4_layer_glu_down_bench_pair_ready_marker>" in layer_body
    assert "sycl::event down_q8_ready_event" in layer_body
    assert "std::vector<sycl::event> quant_deps" in layer_body
    assert "{ down_q8_ready_event }" in layer_body
    assert "quant_event = quantize_row_q8_1_sycl" in layer_body
    assert "down_q8_ready_event = quant_event" in layer_body
    assert "std::vector<sycl::event> tile_deps" in layer_body
    assert "{ down_q8_ready_event }" in layer_body
    assert "mxfp4_down_q8_dpas_tile_sycl<2>" in layer_body
    assert "mxfp4_down_q8_dpas_tile_sycl<4>" in layer_body
    assert "/*deps=*/&tile_deps" in layer_body
    assert layer_body.index("down_q8_ready_event = quant_event") < layer_body.index(
        "mxfp4_down_q8_dpas_tile_sycl<2>"
    )
    assert ".wait(" not in layer_body


def test_mmv_id_bench_rejects_down_q8_dpas_tile_rows_to_preserve_output_contract() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    mmv_id_body = slice_between(
        mmvq,
        "bool ggml_sycl_mxfp4_mmv_id_bench_launch",
        "bool ggml_sycl_mxfp4_mmv_id_predecoded_bench_launch",
    )
    assert "if (args.down_q8_dpas_tile_rows != 0)" in mmv_id_body
    assert "mxfp4_down_q8_dpas_tile_sycl" not in mmv_id_body
    assert "/*weights=*/nullptr" not in mmv_id_body


# Start/end markers bounding each decode arm's function body, shared by the tests
# below so the boundary specs aren't maintained in two places.
ARM_BOUNDS: dict[str, tuple[str, str]] = {
    "mulmat.mmvq.q4_0_soa": (
        "static void reorder_mul_mat_vec_q4_0_q8_1_sycl",
        "static void reorder_mul_mat_vec_q8_0_q8_1_sycl",
    ),
    "mulmat.mmvq.q8_0_soa": (
        "static void reorder_mul_mat_vec_q8_0_q8_1_sycl",
        "// MXFP4 reorder MMVQ dispatch function",
    ),
    "mulmat.mmvq.q4_0_coalesced": (
        "static void coalesced_mul_mat_vec_q4_0_q8_1_sycl",
        "// Q8_0 Warp-Coalesced MMVQ Kernel",
    ),
    "mulmat.mmvq.q8_0_coalesced": (
        "static void coalesced_mul_mat_vec_q8_0_q8_1_sycl",
        "// MXFP4 Warp-Coalesced MMVQ Kernel",
    ),
    "mulmat.mmvq.q4_0_aos": (
        "static void mul_mat_vec_q4_0_q8_1_sycl",
        "// MoE dispatch: Q4_0 with expert routing via ids tensor (GPU-side, no host sync)",
    ),
    "mulmat.mmvq.q8_0_aos": (
        "static void mul_mat_vec_q8_0_q8_1_sycl",
        "// MoE dispatch: Q8_0 with expert routing via ids tensor (GPU-side, no host sync)",
    ),
    "mulmat.mmvq.q4_k_aos": (
        "static void mul_mat_vec_q4_K_q8_1_sycl",
        "static void reorder_mul_mat_vec_q4_k_q8_1_sycl",
    ),
    "mulmat.mmvq.q4_k_soa": (
        "static void reorder_mul_mat_vec_q4_k_q8_1_sycl",
        "static void mul_mat_vec_q5_K_q8_1_sycl",
    ),
    "mulmat.mmvq.q6_k_soa": (
        "static void reorder_mul_mat_vec_q6_k_q8_1_sycl",
        "static void mul_mat_vec_q6_K_q8_1_sycl",
    ),
}


def arm_bodies(mmvq: str, labels: Iterable[str]) -> dict[str, str]:
    return {label: slice_between(mmvq, *ARM_BOUNDS[label]) for label in labels}


def test_mmvq_q4_0_and_kquant_decode_arms_have_named_profile_labels() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    bodies = arm_bodies(
        mmvq,
        [
            "mulmat.mmvq.q4_0_soa",
            "mulmat.mmvq.q4_0_coalesced",
            "mulmat.mmvq.q4_0_aos",
            "mulmat.mmvq.q4_k_aos",
            "mulmat.mmvq.q4_k_soa",
            "mulmat.mmvq.q6_k_soa",
        ],
    )
    for label, body in bodies.items():
        assert f'"{label}"' in body, f"{label}: missing profile label"
        assert "ggml_sycl_profile_submit(" in body, f"{label}: launch is not wrapped in ggml_sycl_profile_submit"
        assert "stream->submit(" not in body, f"{label}: a bare stream->submit() remains"


def test_mmvq_q4_k_aos_skips_label_construction_when_disabled() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    one_row, rows_end = ARM_BOUNDS["mulmat.mmvq.q4_k_aos"]
    several_rows = "static void mul_mat_vec_q4_K_q8_1_rows_sycl"
    # The arm's two launchers: one activation row, the decode path, then several rows. The second has a kernel for each
    # register file.
    for start, end, kernels in ((one_row, several_rows, 1), (several_rows, rows_end, 2)):
        body = slice_between(mmvq, start, end)
        before, guard, after = body.partition("if (!ggml_sycl_kernel_profile_enabled())")
        assert guard and "return queue.submit(" in before, start
        disabled, closed, enabled = after.partition("}")
        assert closed and "submit(*stream);" in disabled and "return;" in disabled, start
        for token in ("std::to_string(ncols)", "std::to_string(nrows)", "mmvq_profile_label("):
            assert token in enabled and token not in before + disabled, f"{start}: {token}"
        assert "ggml_sycl_profile_submit(*stream, profile_label, submit)" in enabled, start
        assert body.count("cgh.parallel_for<") == kernels, start
        assert ".wait" not in body, start


def test_mmvq_decode_arms_use_shared_helper_with_bytes_set() -> None:
    # The CSV sums per-launch weight bytes over all calls for each shape.
    mmvq = MMVQ.read_text(encoding="utf-8")
    bodies = arm_bodies(mmvq, ARM_BOUNDS)
    # (block_type, QK_constant) the bytes formula must reference for each arm, so a
    # copy-paste that swaps another type's block size into this arm's bytes line is
    # caught rather than merely checking that *some* profile_label.bytes exists.
    bytes_formula = {
        "mulmat.mmvq.q4_0_soa":       ("block_q4_0", "QK4_0"),
        "mulmat.mmvq.q8_0_soa":       ("block_q8_0", "QK8_0"),
        "mulmat.mmvq.q4_0_coalesced": ("block_q4_0", "QK4_0"),
        "mulmat.mmvq.q8_0_coalesced": ("block_q8_0", "QK8_0"),
        "mulmat.mmvq.q4_0_aos":       ("block_q4_0", "QK4_0"),
        "mulmat.mmvq.q8_0_aos":       ("block_q8_0", "QK8_0"),
        "mulmat.mmvq.q4_k_aos":       ("block_q4_K", "QK_K"),
        "mulmat.mmvq.q4_k_soa":       ("block_q4_K", "QK_K"),
        "mulmat.mmvq.q6_k_soa":       ("block_q6_K", "QK_K"),
    }
    assert set(bytes_formula) == set(bodies)
    # The Q4_0 SOA, Q4_0 coalesced and Q4_K AOS arms have two launchers each under one label: one activation row, and
    # several rows in one launch (llama.cpp-typc, llama.cpp-ceoz). Each launcher charges the weight's bytes once.
    launchers = {"mulmat.mmvq.q4_0_soa": 2, "mulmat.mmvq.q4_0_coalesced": 2, "mulmat.mmvq.q4_k_aos": 2}
    for label, body in bodies.items():
        sites = launchers.get(label, 1)
        assert body.count(f'"{label}"') == sites, f"{label}: expected the profile label at {sites} launch site(s)"
        assert "mmvq_profile_label(" in body, f"{label}: does not call the shared mmvq_profile_label() helper"
        assert "profile_label.bytes" in body, f"{label}: does not set profile_label.bytes"
        # Whitespace-proof: match the field assignment regardless of the column
        # alignment clang-format happens to choose, so a hand-assignment reintroduced
        # with different spacing is still caught. Covers all five fields the helper
        # sets (name, category, queue_kind, metadata, device), not just the three
        # that used to be set after the helper call in the pre-conversion code, so a
        # post-call override of e.g. .name or .metadata is caught too.
        for field in ("name", "category", "queue_kind", "metadata", "device"):
            assert not re.search(rf"profile_label\.{field}\s*=", body), f"{label}: still hand-assigns .{field}"

        # One assignment per launcher: re.findall (not re.search, which only reports whether
        # a first match exists) so a stray duplicate assignment left behind by a bad
        # merge or copy-paste is caught rather than silently ignored.
        bytes_assignments = re.findall(r"profile_label\.bytes\s*=\s*([^;]+);", body)
        assert len(bytes_assignments) == sites, (
            f"{label}: expected {sites} profile_label.bytes assignment(s), found {len(bytes_assignments)}"
        )
        block_type, qk_const = bytes_formula[label]
        # Shape, not just presence: (size_t) ncols * nrows * sizeof(<block>) / <QK>,
        # in that order -- so multiplying by QK instead of dividing, dropping the
        # nrows factor, or dropping the (size_t) cast (silently narrowing the
        # product on a 32-bit int before the profiler ever sees it) is caught even
        # though all three still "reference" QK/sizeof().
        shape = re.compile(
            r"\(\s*size_t\s*\)\s*ncols\s*\*\s*nrows\s*\*\s*sizeof\(\s*"
            + re.escape(block_type)
            + r"\s*\)\s*/\s*"
            + re.escape(qk_const)
        )
        for bytes_expr in bytes_assignments:
            assert f"sizeof({block_type})" in bytes_expr, (
                f"{label}: bytes formula does not reference sizeof({block_type}): {bytes_expr!r}"
            )
            assert re.search(rf"\b{qk_const}\b", bytes_expr), (
                f"{label}: bytes formula does not reference {qk_const}: {bytes_expr!r}"
            )
            assert shape.search(bytes_expr), (
                f"{label}: bytes formula does not match the expected "
                f"(size_t) ncols * nrows * sizeof({block_type}) / {qk_const} shape: {bytes_expr!r}"
            )


def test_mmvq_moe_id_kernels_have_named_profile_labels() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")

    generic = slice_between(
        mmvq,
        "static sycl::event mmvq_submit_aos_id_impl",
        "bool mmvq_submit_q1_nvfp4_aos(",
    )
    assert "mmvq_id_aos_profile_name(" in generic
    assert '"mulmat.mmvq.id_aos_"' in mmvq
    assert "ggml_type_name(type)" in mmvq
    assert "mmvq_id_profile_metadata(ncols, nrows_per_expert, total_batches)" in generic
    assert '";total_batches="' in mmvq and '"ncols="' in mmvq and '";nrows_per_expert="' in mmvq
    assert "ggml_sycl_profile_submit(q" in generic

    for label, start, end in [
        ("mulmat.mmvq.id_aos_q4_0", "static void mul_mat_vec_q4_0_q8_1_id_sycl", "static void mul_mat_vec_q4_1_q8_1_sycl"),
        ("mulmat.mmvq.id_aos_q8_0", "static void mul_mat_vec_q8_0_q8_1_id_sycl", "static void mul_mat_vec_q2_K_q8_1_sycl"),
        (
            "mulmat.mmvq.id_soa_mxfp4_pair",
            "static void reorder_mul_mat_vec_mxfp4_q8_1_id_pair_sycl",
            "reorder_mul_mat_vec_mxfp4_q8_1_id_pair_glu_sycl_rows",
        ),
    ]:
        body = slice_between(mmvq, start, end)
        assert label in body, label
        assert "ggml_sycl_profile_submit(*stream" in body, label
        assert "mmvq_id_profile_metadata(ncols, nrows_per_expert, total_batches)" in body, label
    assert mmvq.count('"mulmat.mmvq.id_soa_mxfp4_coalesced"') == 1
    # The per-expert SOA kernel is one template over the block type: its launcher takes its labels from the type's
    # traits, and a planted fault submits under its own label, only in the private build, so a profile never counts the
    # mutant's launches as the kernel's.
    soa = slice_between(
        mmvq, "static bool mul_mat_vec_q_q8_1_soa_id_sycl", "static void mul_mat_vec_mxfp4_q8_1_soa_id_kernel("
    )
    assert "const char * profile_name = traits::profile_name;" in soa
    assert "ggml_sycl_profile_submit(*stream" in soa
    assert "mmvq_id_profile_metadata(ncols, nrows_per_expert, total_batches)" in soa
    assert soa.count("traits::mutant_profile_name") == 1
    before_switch = soa[: soa.index("traits::mutant_profile_name")]
    assert before_switch.rfind("#if defined(GGML_SYCL_PRIVATE_TESTING)") > before_switch.rfind("#endif"), (
        "the mutant profile label must be taken in the private build only"
    )
    for type_name, label_type in [("Q8_0", "q8_0"), ("Q6_K", "q6_K")]:
        traits = slice_between(mmvq, f"struct mmvq_soa_id_traits<GGML_TYPE_{type_name}>", "};")
        label = f'"mulmat.mmvq.id_soa_{label_type}"'
        mutant_label = f'"mulmat.mmvq.id_soa_{label_type}_mutant_wrong_scale"'
        assert mmvq.count(label) == 1 and traits.count(label) == 1, f"{type_name} profile label"
        assert mmvq.count(mutant_label) == 1 and traits.count(mutant_label) == 1, f"{type_name} mutant profile label"
        before_mutant = traits[: traits.index(mutant_label)]
        assert before_mutant.rfind("#if defined(GGML_SYCL_PRIVATE_TESTING)") > before_mutant.rfind("#endif"), (
            "the mutant profile label must sit in the private build only"
        )
    mxfp4_aos = slice_between(mmvq, "static void mul_mat_vec_mxfp4_q8_1_id_sycl", "template <bool VECTOR_QS_LOAD = false>")
    assert "mulmat.mmvq.id_aos_mxfp4" in mxfp4_aos
    assert "ggml_sycl_profile_submit(*stream" in mxfp4_aos
    assert "mmvq_id_profile_metadata(ncols, nrows_per_expert, total_batches)" in mxfp4_aos
    helpers = slice_between(mmvq, "static std::string mmvq_id_profile_metadata", "static sycl::event mmvq_profile_submit_quantize")
    assert helpers.count("ggml_sycl_kernel_profile_enabled()") == 2


if __name__ == "__main__":
    import sys

    failures = 0
    for fn_name, fn in sorted(list(globals().items())):
        if fn_name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {fn_name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {fn_name}: {exc}")
    if failures:
        print(f"{failures} test(s) failed")
        sys.exit(1)
    print("all tests passed")

