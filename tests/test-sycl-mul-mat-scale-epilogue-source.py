#!/usr/bin/env python3
"""The SYCL backend computes upstream's scaled matmuls instead of declining them.

Upstream 309dc3403a and a386950136 moved weight quantization scales into the matmul ops: ggml_mul_mat_ext puts
scale_a and scale_b in MUL_MAT's src[2] and src[3], ggml_mul_mat_id_ext puts them in MUL_MAT_ID's src[3] and src[4]
(ggml_get_src_scale, ggml-impl.h), and llama-graph builds every projection with the _ext form. Declining every node
with a scale sent Inkling's experts to the CPU backend (B50 prompt 137 -> 34 t/s). The pins:

  A. Admission. ggml_sycl_op_core_semantics_supported asks ggml_sycl_mul_mat_scales_supported for MUL_MAT and
     MUL_MAT_ID. It admits an F32, contiguous scale_a and an F32 scale_b on an F32 dst, and declines a split or
     tensor-parallel weight, whose per-device row slices the epilogue does not index.
  B. Device epilogue. ggml_sycl_mul_mat_scale_epilogue multiplies dst by scale_a: per element with ggml's modulo
     broadcast for MUL_MAT, per expert through ids for MUL_MAT_ID ([n_out, n_as] per channel and expert, n_as values
     per expert, or one value), where a negative id skips its row before any scale is read. The arithmetic is in
     ggml_sycl_scale_epilogue_element, which the kernel and the host task share, and is pinned as written, with the
     mode choice (scalar and per-channel MUL_MAT scales read directly), the 32-bit index check and the [ne2*ne3, ne1,
     ne0] grid that hands each work-group one row. It publishes the deferred CPU-expert and secondary scatters into
     dst first, reads ids through the MoE ids staging, and launches through ggml_sycl_profile_submit.
  C. Call sites. It runs once per node, after the whole node's matmul: in compute_forward_impl's MUL_MAT and
     MUL_MAT_ID cases, and in the weight-owner and activation routes inside their target scope, before their wait.
     Never inside ggml_sycl_mul_mat or ggml_sycl_mul_mat_id: the latter calls the former per expert on row views,
     and the direct-reentry wrapper can run the latter twice.
  D. Host epilogue. cpu_mul_mat (cpu-dispatch.cpp) scales its host output inside run_mul_mat, before the output is
     flushed to the device, from a host copy of scale_a it takes before any staging; it declines to the device route
     when it has no host copy. Its modulo index arithmetic is pinned as written.
  E. Fusion gates. Every matcher that folds a matmul into other work refuses a node with scale_a: the TG router and
     MUL_MAT+ADD fusions, RMS_NORM+MUL+MUL_MAT, the per-projection matcher, the FFN gate+up+GLU fusion, the three MoE
     gate/up/GLU/down pair admissions (prompt, decode, segment), and persistent TG. So does the XMX sorted MoE path
     (try_xmx_sorted_moe), which holds the product in f16: unscaled it is ~1e4 times the result for Inkling's scales
     and overflows.
  F. Route pre-checks. The weight-owner and activation routes move a MUL_MAT to another device, where the epilogue
     runs after the matmul and aborts on a scale_a it cannot find, too late to decline. Each asks
     ggml_sycl_mul_mat_scale_reachable for its target first (memory that resolves there, or a host buffer, the
     epilogue's own lookup) and declines with `handled` still false, before it stages anything.

A mutant per claim. Text only: no build, no device, no model. Pytest-style: registered with llama_test_pytest.
"""

from sycl_gate import body, first_missing, mutate, norm, ordered, read

SYCL = read("ggml/src/ggml-sycl/ggml-sycl.cpp")
CPU = read("ggml/src/ggml-sycl/cpu-dispatch.cpp")

EPILOGUE = "ggml_sycl_mul_mat_scale_epilogue"


def mutate_in(text: str, signature: str, old: str, new: str, count: int = 1) -> str:
    """`text` (normalized) with `old` replaced `count` times (-1: every time) inside the body that opens with
    `signature`: the anchors these claims read recur elsewhere in the file, where a file-wide replace would plant the
    mutant in the wrong function."""
    n = norm(text)
    b = body(n, signature)
    assert old in b, f"mutant precondition: {old!r} is not in the body of {signature!r}"
    return n.replace(b, b.replace(old, new, count), 1)


EPILOGUE_DECL = "static void ggml_sycl_mul_mat_scale_epilogue(ggml_backend_sycl_context & ctx, ggml_tensor * dst);"
EPILOGUE_SIG = "static void ggml_sycl_mul_mat_scale_epilogue(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {"
HAS_SCALE = "ggml_sycl_mul_mat_has_scale("
PAIR_HAS_SCALE = "moe_gate_up_pair_has_scale(pair)"


# ---- A. admission ---------------------------------------------------------------------------------------------------

CORE_SIG = "static bool ggml_sycl_op_core_semantics_supported(const ggml_tensor * op) {"
SCALES_SIG = "static bool ggml_sycl_mul_mat_scales_supported(const ggml_tensor * op) {"
MUL_MAT_CASE = ("case GGML_OP_MUL_MAT: return ggml_prec_get_src(op, 1) != GGML_PREC_BF16 && "
                "ggml_prec_get_src(op, 1) != GGML_PREC_F32 && ggml_sycl_mul_mat_scales_supported(op);")
MUL_MAT_ID_CASE = ("case GGML_OP_MUL_MAT_ID: return op->src[1]->type == GGML_TYPE_F32 && "
                   "ggml_sycl_mul_mat_scales_supported(op);")
SCALES_ANCHORS = (
    "const ggml_tensor * scale_a = ggml_get_src_scale(op, 0);",
    "const ggml_tensor * scale_b = ggml_get_src_scale(op, 1);",
    "scale_b != nullptr && scale_b->type != GGML_TYPE_F32",
    "scale_a->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale_a)",
    "op->type != GGML_TYPE_F32 || op->nb[0] != sizeof(float)",
    "g_sycl_tp_config.enabled && g_sycl_tp_config.world_size > 1",
    "const ggml_backend_buffer_t weight_buffer = op->src[0]->buffer;",
    "ggml_backend_buffer_is_sycl_split(weight_buffer) || ggml_backend_buffer_is_sycl_tp(weight_buffer)",
    "ggml_backend_buffer_is_sycl_split(scale_a->buffer)",
)


def claim_admission(sycl: str) -> bool:
    n = norm(sycl)
    core = body(n, CORE_SIG)
    scales = body(n, SCALES_SIG)
    return (MUL_MAT_CASE in core and MUL_MAT_ID_CASE in core and "ggml_get_src_scale" not in core
            and all(a in scales for a in SCALES_ANCHORS)
            # ROPE stays first: tests/test-sycl-op-support-predicates.py reads the ROPE case up to MUL_MAT.
            and ordered(core, "case GGML_OP_ROPE:", "case GGML_OP_MUL_MAT:", "case GGML_OP_MUL_MAT_ID:"))


def test_admission():
    n = norm(SYCL)
    assert claim_admission(SYCL), first_missing(
        "ggml-sycl.cpp: ggml_sycl_op_core_semantics_supported and ggml_sycl_mul_mat_scales_supported",
        body(n, CORE_SIG) + body(n, SCALES_SIG), MUL_MAT_CASE, MUL_MAT_ID_CASE, *SCALES_ANCHORS, signature=CORE_SIG)


def test_admission_mutants():
    # the old blanket decline
    assert not claim_admission(mutate(SYCL, "ggml_sycl_mul_mat_scales_supported(op);",
                                      "ggml_get_src_scale(op, 0) == nullptr;"))
    # a non-F32 or strided scale admitted
    assert not claim_admission(mutate_in(SYCL, SCALES_SIG,
                                         "scale_a->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale_a)",
                                         "scale_a->type != GGML_TYPE_F32"))
    # a split weight admitted
    assert not claim_admission(mutate_in(SYCL, SCALES_SIG, "ggml_backend_buffer_is_sycl_split(scale_a->buffer)",
                                         "false"))
    assert not claim_admission(mutate_in(SYCL, SCALES_SIG,
                                         "g_sycl_tp_config.enabled && g_sycl_tp_config.world_size > 1", "false"))
    # a split or tensor-parallel weight admitted
    assert not claim_admission(mutate_in(SYCL, SCALES_SIG, "ggml_backend_buffer_is_sycl_tp(weight_buffer)", "false"))
    assert not claim_admission(mutate_in(SYCL, SCALES_SIG, "ggml_backend_buffer_is_sycl_split(weight_buffer)",
                                         "false"))


# ---- B. the device epilogue -----------------------------------------------------------------------------------------

EPILOGUE_ANCHORS = (
    "const ggml_tensor * scale = ggml_get_src_scale(dst, 0);",
    "if (scale == nullptr) { return; }",
    "flush_pending_cpu_scatter();",
    "flush_pending_secondary_scatter()",
    "ggml_sycl_get_moe_ids_device_ptr_exact(ctx, ids,",
    "ggml_sycl_profile_submit(*stream, label,",
    "ggml_sycl::retain_handles_until_event(",
    "ggml_sycl_set_tensor_ready_event(dst, ctx.device, done, stream);",
)
ELEMENT_SIG = "static inline void ggml_sycl_scale_epilogue_element("
WITH_MODE_SIG = "template <typename F> static void ggml_sycl_scale_epilogue_with_mode("
MODES = ("ID", "SCALAR", "CHANNEL", "BROADCAST")
ELEMENT_CALL = "ggml_sycl_scale_epilogue_element<m>(dst_ptr, scale_ptr, ids_ptr, sh, i0, i1, i2, i3);"
# The index arithmetic, as ggml-cpu's ggml_compute_forward_mul_mat_scale and ggml_compute_forward_mul_mat_id_scale
# (ggml-cpu.c) index, in ggml_sycl_scale_epilogue_element, which the kernel and the host task share: dst element
# (i0, i1, i2, i3) through dst's strides; MUL_MAT_ID's expert from ids (i1, i2), then its row of a
# per-channel-and-expert scale, its one value of a per-expert scale, or the single value; MUL_MAT's modulo broadcast
# over every dimension, with the scalar and per-channel cases read directly. Each extent is narrowed from its own field.
ELEMENT_ANCHORS = (
    "const idx_t s1 = static_cast<idx_t>(sh.s1);",
    "const idx_t s2 = static_cast<idx_t>(sh.s2);",
    "const idx_t s3 = static_cast<idx_t>(sh.s3);",
    "float & v = dst_d[i0 + i1 * s1 + i2 * s2 + i3 * s3];",
    "if constexpr (mode == GGML_SYCL_SCALE_EPILOGUE_MODE_ID) {",
    "const idx_t ne0 = static_cast<idx_t>(sh.ne0);",
    "const idx_t ids_s0 = static_cast<idx_t>(sh.ids_s0);",
    "const idx_t ids_s1 = static_cast<idx_t>(sh.ids_s1);",
    "const idx_t n_as = static_cast<idx_t>(sh.n_as);",
    "const bool per_ch_exp = sh.per_ch_exp;",
    "const bool per_expert = sh.per_expert;",
    "const int32_t expert = ids_d[i1 * ids_s0 + i2 * ids_s1];",
    "v *= scale_d[per_ch_exp ? i0 + expert * ne0 : (per_expert ? expert : 0)];",
    "} else if constexpr (mode == GGML_SYCL_SCALE_EPILOGUE_MODE_SCALAR) { v *= scale_d[0]; }",
    "else if constexpr (mode == GGML_SYCL_SCALE_EPILOGUE_MODE_CHANNEL) { v *= scale_d[i0]; } else {",
    "const idx_t sne0 = static_cast<idx_t>(sh.sne0);",
    "const idx_t sne1 = static_cast<idx_t>(sh.sne1);",
    "const idx_t sne2 = static_cast<idx_t>(sh.sne2);",
    "const idx_t sne3 = static_cast<idx_t>(sh.sne3);",
    "v *= scale_d[i0 % sne0 + (i1 % sne1) * sne0 + (i2 % sne2) * sne0 * sne1 + (i3 % sne3) * sne0 * sne1 * sne2];",
)
# Per element, in the kernel and the host task alike: the expert is read from ids, and a negative or out-of-range one
# returns before the scale is indexed (the ID branch's own read: the other modes' reads follow it in the text).
KERNEL_ORDER = ("const int32_t expert = ids_d[", "if (expert < 0 || expert >= n_as) { return; }",
                "v *= scale_d[per_ch_exp ?")
# The node's shape, the mode, the index width and the launch, in the epilogue: per-channel-and-expert is [ne0, n_as];
# a scalar MUL_MAT scale has one value, a per-channel one exactly ne0 along dim 0; 32-bit only when every offset fits;
# a [ne2*ne3, ne1, ne0] grid whose work-group ids give the row, split into (i2, i3) only when ne3 > 1, in work-groups
# of at most 256 (the device allows 1024) rounded up to whole 32-lane sub-groups; the kernel and the host task both
# dispatch on the node's mode; an empty dst launches nothing; the ids copy's ready event is a dependency of both.
SETUP_ANCHORS = (
    "const int64_t n = ggml_nelements(dst); if (n == 0) { return; }",
    "if (ids_ready != sycl::event{}) { deps.push_back(ids_ready); }",
    "const int64_t ne0 = dst->ne[0];",
    "const int64_t n_as = dst->src[0]->ne[2];",
    "sh.ne0 = ne0;",
    "sh.ne1 = dst->ne[1];",
    "sh.ne2 = dst->ne[2];",
    "sh.ne3 = dst->ne[3];",
    "sh.s1 = dst->nb[1] / static_cast<int64_t>(sizeof(float));",
    "sh.s2 = dst->nb[2] / static_cast<int64_t>(sizeof(float));",
    "sh.s3 = dst->nb[3] / static_cast<int64_t>(sizeof(float));",
    "sh.sne0 = scale->ne[0];",
    "sh.sne1 = scale->ne[1];",
    "sh.sne2 = scale->ne[2];",
    "sh.sne3 = scale->ne[3];",
    "sh.ids_s0 = ids_s0;",
    "sh.ids_s1 = ids_s1;",
    "sh.n_as = n_as;",
    "sh.per_ch_exp = scale->ne[0] == ne0 && scale->ne[1] == n_as;",
    "sh.per_expert = ggml_nelements(scale) == n_as;",
    "const int64_t n_scale = ggml_nelements(scale);",
    "ggml_sycl_scale_epilogue_mode mode = GGML_SYCL_SCALE_EPILOGUE_MODE_BROADCAST;",
    "if (is_id) { mode = GGML_SYCL_SCALE_EPILOGUE_MODE_ID; } "
    "else if (n_scale == 1) { mode = GGML_SYCL_SCALE_EPILOGUE_MODE_SCALAR; } "
    "else if (scale->ne[0] == ne0 && n_scale == ne0) { mode = GGML_SYCL_SCALE_EPILOGUE_MODE_CHANNEL; }",
    "const int64_t dst_last = (sh.ne0 - 1) + (sh.ne1 - 1) * sh.s1 + (sh.ne2 - 1) * sh.s2 + (sh.ne3 - 1) * sh.s3;",
    "const int64_t ids_last = is_id ? (sh.ne1 - 1) * sh.ids_s0 + (sh.ne2 - 1) * sh.ids_s1 : 0;",
    "const bool index_32 = dst_last <= INT32_MAX && n_scale <= INT32_MAX && ids_last <= INT32_MAX && "
    "sh.ne2 * sh.ne3 <= INT32_MAX;",
    "const int64_t wg = std::min<int64_t>(256, (ne0 + 31) / 32 * 32);",
    "const int64_t groups0 = (ne0 + wg - 1) / wg;",
    "const sycl::range<3> local(1, 1, wg);",
    "const sycl::range<3> global(sh.ne2 * sh.ne3, sh.ne1, groups0 * wg);",
    "cgh.parallel_for<ggml_sycl_mul_mat_scale_epilogue_kernel<m, idx_t>>(sycl::nd_range<3>(global, local),",
    "const idx_t i0 = static_cast<idx_t>(item.get_global_id(2)); if (i0 >= static_cast<idx_t>(sh.ne0)) { return; }",
    "const idx_t i1 = static_cast<idx_t>(item.get_group(1));",
    "const idx_t i23 = static_cast<idx_t>(item.get_group(0));",
    "const idx_t ne2 = static_cast<idx_t>(sh.ne2);",
    "const idx_t i2 = sh.ne3 == 1 ? i23 : i23 % ne2;",
    "const idx_t i3 = sh.ne3 == 1 ? 0 : i23 / ne2;",
    "ggml_sycl_scale_epilogue_with_mode(mode, [&](auto mode_tag) { if (index_32) { scale_rows(mode_tag, int32_t{}); } "
    "else { scale_rows(mode_tag, int64_t{}); }",
    "cgh.host_task([=]() { ggml_sycl_scale_epilogue_with_mode(mode, [&](auto mode_tag) {",
    "for (int64_t i3 = 0; i3 < sh.ne3; ++i3) { for (int64_t i2 = 0; i2 < sh.ne2; ++i2) { "
    "for (int64_t i1 = 0; i1 < sh.ne1; ++i1) { for (int64_t i0 = 0; i0 < sh.ne0; ++i0) { " + ELEMENT_CALL,
)


def claim_epilogue(sycl: str) -> bool:
    n = norm(sycl)
    b = body(n, EPILOGUE_SIG)
    e = body(n, ELEMENT_SIG)
    w = body(n, WITH_MODE_SIG)
    cases = all("case GGML_SYCL_SCALE_EPILOGUE_MODE_%s: f(std::integral_constant<ggml_sycl_scale_epilogue_mode, "
                "GGML_SYCL_SCALE_EPILOGUE_MODE_%s>{}); break;" % (mode, mode) in w for mode in MODES)
    return (EPILOGUE_DECL in n and all(a in b for a in EPILOGUE_ANCHORS) and all(a in b for a in SETUP_ANCHORS)
            and all(a in e for a in ELEMENT_ANCHORS) and ordered(e, *KERNEL_ORDER) and cases
            # the kernel and the host task scale through the one element function, and nothing else does
            and b.count(ELEMENT_CALL) == 2 and "scale_d[" not in b
            # both wait for the staging copies and the ids copy
            and b.count("cgh.depends_on(deps);") == 2
            # the deferred writes into dst land before the kernel that scales it
            and ordered(b, "flush_pending_cpu_scatter();", "ggml_sycl_profile_submit(")
            and ordered(b, "flush_pending_secondary_scatter()", "ggml_sycl_profile_submit("))


def test_epilogue():
    n = norm(SYCL)
    assert claim_epilogue(SYCL), first_missing(
        "ggml-sycl.cpp: ggml_sycl_mul_mat_scale_epilogue, ggml_sycl_scale_epilogue_element and "
        "ggml_sycl_scale_epilogue_with_mode", body(n, EPILOGUE_SIG) + body(n, ELEMENT_SIG) + body(n, WITH_MODE_SIG),
        EPILOGUE_DECL, *EPILOGUE_ANCHORS, *SETUP_ANCHORS, *ELEMENT_ANCHORS, *KERNEL_ORDER, signature=EPILOGUE_SIG)


def test_epilogue_mutants():
    # scale_a[-1] read: the skip removed
    assert not claim_epilogue(mutate_in(SYCL, ELEMENT_SIG, "if (expert < 0 || expert >= n_as) { return; }", ""))
    # the skip after the read
    skip = "if (expert < 0 || expert >= n_as) { return; }"
    moved = mutate_in(SYCL, ELEMENT_SIG, skip, "")
    first_scale = moved.index("scale_d[", moved.index("const int32_t expert = ids_d["))
    end = moved.index(";", first_scale) + 1
    assert not claim_epilogue(moved[:end] + " " + skip + moved[end:])
    # a deferred CPU-expert scatter left pending: it would land after the scaling and overwrite it
    assert not claim_epilogue(mutate_in(SYCL, EPILOGUE_SIG, "flush_pending_cpu_scatter();", "(void) 0;"))
    # unprofiled launches (the kernel's and the host task's)
    assert not claim_epilogue(mutate_in(SYCL, EPILOGUE_SIG, "ggml_sycl_profile_submit(*stream, label,",
                                        "ggml_sycl_unprofiled(*stream, label,", count=-1))


def test_epilogue_index_mutants():
    for old, new in (
            # the per-expert row of a per-channel-and-expert scale dropped: every expert reads expert 0's row
            ("scale_d[per_ch_exp ? i0 + expert * ne0 :", "scale_d[per_ch_exp ? i0 :"),
            # a per-expert scale read by channel
            ("(per_expert ? expert : 0)", "(per_expert ? i0 : 0)"),
            # MUL_MAT's row term without its row stride
            ("(i1 % sne1) * sne0 +", "(i1 % sne1) +"),
            # no modulo on the channel: a broadcast scale read past its end
            ("v *= scale_d[i0 % sne0 +", "v *= scale_d[i0 +"),
            # the ids strides swapped
            ("ids_d[i1 * ids_s0 + i2 * ids_s1]", "ids_d[i1 * ids_s1 + i2 * ids_s0]"),
            # dst indexed as packed rows
            ("dst_d[i0 + i1 * s1 + i2 * s2 + i3 * s3]", "dst_d[i0 + i1 * s1]"),
            # a stride narrowed from the wrong field
            ("static_cast<idx_t>(sh.s2)", "static_cast<idx_t>(sh.s1)"),
            # the per-channel kernel reads one value, the scalar one reads by channel
            ("{ v *= scale_d[i0]; }", "{ v *= scale_d[0]; }"),
            ("{ v *= scale_d[0]; }", "{ v *= scale_d[i0]; }"),
    ):
        assert not claim_epilogue(mutate_in(SYCL, ELEMENT_SIG, old, new)), old


def test_epilogue_setup_mutants():
    for old, new in (
            # the per-channel-and-expert shape tested against the token count
            ("scale->ne[1] == n_as;", "scale->ne[1] == sh.ne1;"),
            # the ids and dst strides taken from the wrong field
            ("sh.ids_s0 = ids_s0;", "sh.ids_s0 = ids_s1;"),
            ("sh.s2 = dst->nb[2]", "sh.s2 = dst->nb[1]"),
            # the per-channel kernel for any scale as wide as dst's rows, a scalar kernel for any one-wide scale
            ("else if (scale->ne[0] == ne0 && n_scale == ne0)", "else if (scale->ne[0] == ne0)"),
            ("else if (n_scale == 1)", "else if (scale->ne[0] == 1)"),
            # 32-bit indices without checking dst's last offset
            ("const bool index_32 = dst_last <= INT32_MAX && ", "const bool index_32 = "),
            # the row index split the wrong way, or not at all
            ("const idx_t i2 = sh.ne3 == 1 ? i23 : i23 % ne2;", "const idx_t i2 = sh.ne3 == 1 ? i23 : i23 / ne2;"),
            ("const idx_t i3 = sh.ne3 == 1 ? 0 : i23 / ne2;", "const idx_t i3 = 0;"),
            # i1 taken from the row dimension
            ("static_cast<idx_t>(item.get_group(1))", "static_cast<idx_t>(item.get_group(0))"),
            # a grid without dst's dim 3
            ("global(sh.ne2 * sh.ne3,", "global(sh.ne2,"),
            # the padding work-items of the last group write past the row
            ("if (i0 >= static_cast<idx_t>(sh.ne0)) { return; }", ""),
            # the host task's own arithmetic instead of the shared element function
            ("for (int64_t i0 = 0; i0 < sh.ne0; ++i0) { " + ELEMENT_CALL,
             "for (int64_t i0 = 0; i0 < sh.ne0; ++i0) { dst_ptr[i0] *= scale_ptr[0];"),
            # always 64-bit
            ("if (index_32) { scale_rows(mode_tag, int32_t{}); }",
             "if (index_32) { scale_rows(mode_tag, int64_t{}); }"),
            # the kernel or the host task dispatched on a fixed mode instead of the node's
            ("ggml_sycl_scale_epilogue_with_mode(mode, [&](auto mode_tag) { if (index_32)",
             "ggml_sycl_scale_epilogue_with_mode(GGML_SYCL_SCALE_EPILOGUE_MODE_BROADCAST, [&](auto mode_tag) { "
             "if (index_32)"),
            ("cgh.host_task([=]() { ggml_sycl_scale_epilogue_with_mode(mode,",
             "cgh.host_task([=]() { ggml_sycl_scale_epilogue_with_mode(GGML_SYCL_SCALE_EPILOGUE_MODE_BROADCAST,"),
            # a work-group over the device's 1024 (the launch throws), or not a whole number of sub-groups
            ("std::min<int64_t>(256,", "std::min<int64_t>(2048,"),
            ("(ne0 + 31) / 32 * 32)", "(ne0 + 31))"),
            # an empty dst launched anyway
            ("if (n == 0) { return; }", ""),
            # the kernel not ordered after the ids copy, or after anything it was handed
            ("{ deps.push_back(ids_ready); }", "{ }"),
            ("cgh.depends_on(deps);", ""),
    ):
        assert not claim_epilogue(mutate_in(SYCL, EPILOGUE_SIG, old, new)), old
    # a mode dispatched to another mode's kernel
    assert not claim_epilogue(mutate_in(SYCL, WITH_MODE_SIG,
                                        "f(std::integral_constant<ggml_sycl_scale_epilogue_mode, "
                                        "GGML_SYCL_SCALE_EPILOGUE_MODE_SCALAR>{});",
                                        "f(std::integral_constant<ggml_sycl_scale_epilogue_mode, "
                                        "GGML_SYCL_SCALE_EPILOGUE_MODE_CHANNEL>{});"))


# ---- C. call sites --------------------------------------------------------------------------------------------------

IMPL_SIG = "static bool ggml_sycl_compute_forward_impl(ggml_backend_sycl_context & ctx, struct ggml_tensor * dst) try {"
SWITCH_MUL_MAT = "ggml_sycl_mul_mat(ctx, dst->src[0], dst->src[1], dst); ggml_sycl_mul_mat_scale_epilogue(ctx, dst);"
SWITCH_MUL_MAT_ID = ("ggml_sycl_mul_mat_id_with_direct_reentry(ctx, dst); ggml_sycl_moe_down_shadow_compare(ctx, dst); "
                     "ggml_sycl_mul_mat_scale_epilogue(ctx, dst); ggml_sycl_moe_stream_layer_done(ctx, dst); break;")
OWNER_SIG = "static bool ggml_sycl_try_route_mul_mat_weight_owner(ggml_backend_sycl_context & ctx,"
OWNER_CALL = ("scoped_context_device route_ctx(ctx, target, target_queue); "
              "ggml_sycl_mul_mat(ctx, weight, src1, dst, nullptr); ggml_sycl_mul_mat_scale_epilogue(ctx, dst); "
              "target_queue->wait_and_throw();")
ACTIVATION_SIG = "static bool ggml_sycl_try_route_mul_mat_activation(ggml_backend_sycl_context & ctx,"
ACTIVATION_CALL = ("scoped_context_device route_ctx(ctx, target); "
                   "ggml_sycl_mul_mat(ctx, dst->src[0], dst->src[1], dst, nullptr); "
                   "ggml_sycl_mul_mat_scale_epilogue(ctx, dst); ctx.stream(target, 0)->wait();")
MUL_MAT_SIG = ("static void ggml_sycl_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, "
               "const ggml_tensor * src1, ggml_tensor * dst, const layout_mode * forced_layout = nullptr) {")
MUL_MAT_ID_SIG = "static void ggml_sycl_mul_mat_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst) try {"


def claim_call_sites(sycl: str) -> bool:
    n = norm(sycl)
    impl = body(n, IMPL_SIG)
    calls = n.count(EPILOGUE + "(ctx, dst);")
    return (SWITCH_MUL_MAT in impl and SWITCH_MUL_MAT_ID in impl
            and OWNER_CALL in body(n, OWNER_SIG) and ACTIVATION_CALL in body(n, ACTIVATION_SIG)
            and calls == 4
            and body(n, MUL_MAT_SIG) != "" and EPILOGUE not in body(n, MUL_MAT_SIG)
            and body(n, MUL_MAT_ID_SIG) != "" and EPILOGUE not in body(n, MUL_MAT_ID_SIG))


def test_call_sites():
    n = norm(SYCL)
    assert claim_call_sites(SYCL), first_missing(
        "ggml-sycl.cpp: compute_forward_impl's switch and the weight-owner and activation routes",
        body(n, IMPL_SIG) + body(n, OWNER_SIG) + body(n, ACTIVATION_SIG), SWITCH_MUL_MAT, SWITCH_MUL_MAT_ID,
        OWNER_CALL, ACTIVATION_CALL)


def test_call_site_mutants():
    assert not claim_call_sites(mutate(SYCL, SWITCH_MUL_MAT, "ggml_sycl_mul_mat(ctx, dst->src[0], dst->src[1], dst);"))
    assert not claim_call_sites(mutate(SYCL,
                                       " ggml_sycl_mul_mat_scale_epilogue(ctx, dst); ggml_sycl_moe_stream_layer_done",
                                       " ggml_sycl_moe_stream_layer_done"))
    assert not claim_call_sites(mutate(SYCL, "ggml_sycl_mul_mat(ctx, weight, src1, dst, nullptr); "
                                             "ggml_sycl_mul_mat_scale_epilogue(ctx, dst);",
                                       "ggml_sycl_mul_mat(ctx, weight, src1, dst, nullptr);"))
    # after the activation route's wait, outside its target scope
    assert not claim_call_sites(mutate(SYCL,
                                       "ggml_sycl_mul_mat_scale_epilogue(ctx, dst); ctx.stream(target, 0)->wait();",
                                       "ctx.stream(target, 0)->wait(); ggml_sycl_mul_mat_scale_epilogue(ctx, dst);"))


# ---- F. the routes' pre-checks --------------------------------------------------------------------------------------

REACHABLE_SIG = "static bool ggml_sycl_mul_mat_scale_reachable(const ggml_tensor * dst, int device) {"
REACHABLE_ANCHORS = (
    "const ggml_tensor * scale = ggml_get_src_scale(dst, 0);",
    "if (scale == nullptr || ggml_sycl_resolve(scale, device).ptr != nullptr) { return true; }",
    "return scale->buffer != nullptr && ggml_backend_buffer_is_host(scale->buffer);",
)
# The epilogue's own lookup, which the pre-check mirrors: a scale that resolves on the device, else a host buffer.
LOCATE = ("const ggml_sycl::resolved_ptr r = ggml_sycl_resolve(t, device);",
          "if (t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) { GGML_ABORT(")
OWNER_PRECHECK = "if (!ggml_sycl_mul_mat_scale_reachable(dst, weight_owner)) { return false; }"
ACTIVATION_PRECHECK = "if (!ggml_sycl_mul_mat_scale_reachable(dst, src1_owner)) { return false; }"
HANDLED = "*handled = true;"


def claim_route_prechecks(sycl: str) -> bool:
    n = norm(sycl)
    reachable = body(n, REACHABLE_SIG)
    owner = body(n, OWNER_SIG)
    activation = body(n, ACTIVATION_SIG)
    return (all(a in reachable for a in REACHABLE_ANCHORS) and ordered(body(n, EPILOGUE_SIG), *LOCATE)
            # before the route claims the node: every staging in either route comes after that
            and ordered(owner, OWNER_PRECHECK, HANDLED, "src1_h.allocate(")
            and ordered(activation, ACTIVATION_PRECHECK, HANDLED, "dst_h.allocate("))


def test_route_prechecks():
    n = norm(SYCL)
    assert claim_route_prechecks(SYCL), first_missing(
        "ggml-sycl.cpp: ggml_sycl_mul_mat_scale_reachable and the weight-owner and activation routes",
        body(n, REACHABLE_SIG) + body(n, OWNER_SIG) + body(n, ACTIVATION_SIG) + body(n, EPILOGUE_SIG),
        *REACHABLE_ANCHORS, OWNER_PRECHECK, ACTIVATION_PRECHECK, *LOCATE, signature=REACHABLE_SIG)


def test_route_precheck_mutants():
    # either route without its pre-check
    assert not claim_route_prechecks(mutate_in(SYCL, OWNER_SIG, OWNER_PRECHECK, ""))
    assert not claim_route_prechecks(mutate_in(SYCL, ACTIVATION_SIG, ACTIVATION_PRECHECK, ""))
    # the pre-check asks the context's device, not the route's target
    assert not claim_route_prechecks(mutate_in(SYCL, OWNER_SIG, "(dst, weight_owner))", "(dst, ctx.device))"))
    assert not claim_route_prechecks(mutate_in(SYCL, ACTIVATION_SIG, "(dst, src1_owner))", "(dst, ctx.device))"))
    # after the route has claimed the node, so a decline leaves `handled` true
    moved = mutate_in(SYCL, OWNER_SIG, OWNER_PRECHECK, "")
    assert not claim_route_prechecks(mutate_in(moved, OWNER_SIG, "const int target = weight_owner; if (handled) { " +
                                               HANDLED + " }", "const int target = weight_owner; if (handled) { " +
                                               HANDLED + " } " + OWNER_PRECHECK))
    # a scale in no host buffer passes
    assert not claim_route_prechecks(mutate_in(SYCL, REACHABLE_SIG, REACHABLE_ANCHORS[2], "return true;"))
    assert not claim_route_prechecks(mutate_in(SYCL, REACHABLE_SIG, "ggml_sycl_resolve(scale, device).ptr != nullptr",
                                               "true"))


# ---- D. the host epilogue -------------------------------------------------------------------------------------------

CPU_MUL_MAT_SIG = "static bool cpu_mul_mat(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {"
CPU_SCALE_SIG = "static void cpu_mul_mat_apply_scale("
CPU_SCALE_TAKE = "if (!cpu_mul_mat_host_scale(dst, device, &scale_a)) { return false; }"
CPU_LAMBDA_OPEN = "auto run_mul_mat = [=]() {"
CPU_SCALE_CALL = "cpu_mul_mat_apply_scale(dst, scale_a, dst_data, ldc, M, N, ne12, ne13, nb2, nb3);"
# ggml's modulo broadcast over cpu_mul_mat's output: element n of row m of batch (i12, i13), n along dst's ne0.
CPU_INDEX_ANCHORS = (
    "float * dst_batch = reinterpret_cast<float *>(static_cast<char *>(dst_data) + i12 * nb2 + i13 * nb3);",
    "const float * scale_batch = scale_a.data() + (i12 % sne2) * sne0 * sne1 + (i13 % sne3) * sne0 * sne1 * sne2;",
    "const float * scale_row = scale_batch + (m % sne1) * sne0;",
    "dst_batch[m * ldc + n] *= scale_row[n % sne0];",
)


def claim_host_epilogue(cpu: str) -> bool:
    n = norm(cpu)
    b = body(n, CPU_MUL_MAT_SIG)
    lam = body(b, CPU_LAMBDA_OPEN)
    return (CPU_SCALE_SIG in n and CPU_SCALE_TAKE in b and CPU_SCALE_CALL in lam
            and all(a in body(n, CPU_SCALE_SIG) for a in CPU_INDEX_ANCHORS)
            # the host copy of the scale is taken before any staging, so a decline stages nothing
            and ordered(b, CPU_SCALE_TAKE, "staging_begin_op();")
            # after every GEMM of the node, at the end of the lambda
            and lam.rstrip("} ").endswith(CPU_SCALE_CALL))


def test_host_epilogue():
    n = norm(CPU)
    assert claim_host_epilogue(CPU), first_missing(
        "cpu-dispatch.cpp: body of cpu_mul_mat", body(n, CPU_MUL_MAT_SIG), CPU_SCALE_TAKE, CPU_LAMBDA_OPEN,
        CPU_SCALE_CALL, signature=CPU_MUL_MAT_SIG)
    assert claim_host_epilogue(CPU), first_missing("cpu-dispatch.cpp: body of cpu_mul_mat_apply_scale",
                                                   body(n, CPU_SCALE_SIG), *CPU_INDEX_ANCHORS, signature=CPU_SCALE_SIG)


def test_host_epilogue_mutants():
    assert not claim_host_epilogue(mutate(CPU, CPU_SCALE_CALL, ""))
    assert not claim_host_epilogue(mutate(CPU, CPU_SCALE_TAKE, ""))
    for old, new in (
            # the channel read by row
            ("scale_row[n % sne0]", "scale_row[m % sne0]"),
            # the row term without its row stride
            ("(m % sne1) * sne0", "(m % sne1)"),
            # the batch dimensions without modulo: a per-channel scale read past its end
            ("(i12 % sne2) * sne0 * sne1", "i12 * sne0 * sne1"),
            # the output row stride taken as packed
            ("dst_batch[m * ldc + n]", "dst_batch[m * N + n]"),
    ):
        assert not claim_host_epilogue(mutate_in(CPU, CPU_SCALE_SIG, old, new)), old


# ---- E. fusion gates ------------------------------------------------------------------------------------------------

GATED = {
    "static bool ggml_sycl_try_fuse_tg_router_f32_add_argsort(": HAS_SCALE + "mul)",
    "static bool ggml_sycl_try_fuse_tg_mul_mat_add(": HAS_SCALE + "mul)",
    "static bool ggml_sycl_can_fuse_rmsnorm_mulmat(": HAS_SCALE + "mulmat)",
    "static bool can_fuse_all_projections(": HAS_SCALE + "mulmat)",
    "static bool can_fuse_ffn(": HAS_SCALE + "gate_mulmat) || " + HAS_SCALE + "up_mulmat)",
    "static bool moe_graph_pair_can_fuse_segment(": PAIR_HAS_SCALE,
    "static bool graph_has_only_persistent_ops(": HAS_SCALE + "node)",
    # the f16 product would overflow before the epilogue scales it back
    "static bool try_xmx_sorted_moe(": "if (" + HAS_SCALE + "dst)) { return reject_xmx(\"scaled-f16-output\"); }",
}
PAIR_SCALE_SIG = "static bool moe_gate_up_pair_has_scale(const moe_gate_up_pair & pair) {"
HAS_SCALE_SIG = "static bool ggml_sycl_mul_mat_has_scale(const ggml_tensor * node) {"
PP_TOPOLOGY = "const bool topology_ok = !" + PAIR_HAS_SCALE + " &&"
DECODE_TOPOLOGY = "const bool decode_pair_topology_ok = !" + PAIR_HAS_SCALE + " &&"


def claim_fusion_gates(sycl: str) -> bool:
    n = norm(sycl)
    if "ggml_get_src_scale(node, 0) != nullptr" not in body(n, HAS_SCALE_SIG):
        return False
    pair = body(n, PAIR_SCALE_SIG)
    if not all(HAS_SCALE + "pair." + role + ")" in pair for role in ("gate_dst", "up_dst", "down_dst")):
        return False
    for sig, gate in GATED.items():
        if gate not in body(n, sig):
            return False
    return PP_TOPOLOGY in n and DECODE_TOPOLOGY in n


def test_fusion_gates():
    n = norm(SYCL)
    where = "ggml-sycl.cpp: the fusion matchers"
    for sig, gate in GATED.items():
        assert gate in body(n, sig), first_missing(where + " (" + sig + ")", body(n, sig), gate, signature=sig)
    assert claim_fusion_gates(SYCL), first_missing(where, n, HAS_SCALE_SIG, PAIR_SCALE_SIG, PP_TOPOLOGY,
                                                   DECODE_TOPOLOGY)


def test_fusion_gate_mutants():
    for sig, gate in GATED.items():
        b = body(norm(SYCL), sig)
        mutant = norm(SYCL).replace(b, b.replace(gate, "false", 1), 1)
        assert not claim_fusion_gates(mutant), sig
    assert not claim_fusion_gates(mutate(SYCL, PP_TOPOLOGY, "const bool topology_ok ="))
    assert not claim_fusion_gates(mutate(SYCL, DECODE_TOPOLOGY, "const bool decode_pair_topology_ok ="))
    assert not claim_fusion_gates(mutate(SYCL, HAS_SCALE + "pair.down_dst)", "false"))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
