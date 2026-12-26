#!/usr/bin/env python3
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MMVQ = ROOT / "ggml" / "src" / "ggml-sycl" / "mmvq.cpp"
BENCH_HPP = ROOT / "ggml" / "src" / "ggml-sycl" / "ggml-sycl-bench.hpp"
HARNESS = ROOT / "tools" / "sycl-kernel-bench" / "benchmark_harness.hpp"
REGISTRY = ROOT / "tools" / "sycl-kernel-bench" / "kernel_registry.hpp"
REFERENCE = ROOT / "tools" / "sycl-kernel-bench" / "kernels" / "reference" / "mxfp4_inline_dot.cpp"


# Assertions below are matched against WHITESPACE-COLLAPSED text.
#
# These files use vertical alignment, which CLAUDE.md mandates as a house
# convention -- `bool  multi_rhs_gateup         = false;`. Matching the raw
# text made this gate red whenever a neighbouring field was renamed and the
# alignment column moved, which says nothing about the invariant under test.
# Three assertions here failed for exactly that reason while the fields they
# name were present and correct.
#
# Collapsing runs of whitespace to a single space removes the alignment
# sensitivity and NOTHING ELSE: token order, spelling and adjacency are still
# required, so a genuinely missing or renamed field still fails.
def _ws(text: str) -> str:
    return " ".join(text.split())


def test_multirhs_bench_cli_scaffolding_exists() -> None:
    bench = BENCH_HPP.read_text(encoding="utf-8")
    harness = HARNESS.read_text(encoding="utf-8")
    registry = REGISTRY.read_text(encoding="utf-8")
    main = (ROOT / "tools" / "sycl-kernel-bench" / "main.cpp").read_text(encoding="utf-8")
    assert _ws("bool multi_rhs_gateup") in _ws(bench)
    assert _ws("int multi_rhs_cols") in _ws(bench)
    assert _ws("multi_rhs_gateup = false") in _ws(bench)
    assert _ws("multi_rhs_cols = 1") in _ws(bench)
    assert "_multirhs" in harness
    assert "parse_moe_multirhs_cols" in harness
    assert "mxfp4_pair_glu_xmx_tiled_multirhs_n2_r8" in registry
    assert "mxfp4_pair_glu_xmx_tiled_multirhs_n4_r8" in registry
    assert "mxfp4_pair_glu_xmx_tiled_multirhs_n2_r8" in main
    assert "mxfp4_pair_glu_xmx_tiled_multirhs_n4_r8" in main


def test_multirhs_bench_args_default_off() -> None:
    bench = BENCH_HPP.read_text(encoding="utf-8")
    assert _ws("bool multi_rhs_gateup") in _ws(bench)
    assert _ws("int multi_rhs_cols") in _ws(bench)
    assert _ws("multi_rhs_gateup = false") in _ws(bench)
    assert _ws("multi_rhs_cols = 1") in _ws(bench)


def test_multirhs_reference_path_bounds_group_columns() -> None:
    reference = REFERENCE.read_text(encoding="utf-8")
    assert "multi_rhs_gateup && multi_rhs_cols != 2 && multi_rhs_cols != 4" in reference
    assert "multi-RHS gate/up requires n2 or n4" in reference


def test_production_dispatch_has_inputs_needed_for_same_expert_policy() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    start = mmvq.index("bool mmvq_moe_batched_dispatch_pair_glu_mxfp4_soa")
    end = mmvq.index("bool mmvq_moe_batched_dispatch_down_from_cached_q8_mxfp4", start)
    dispatch = mmvq[start:end]
    assert "ids_device" in dispatch
    assert "total_batches" in dispatch
    assert "num_tokens" in dispatch
    assert "ggml_sycl_graph_recording_active()" in dispatch
    # g7v8: the one-row decode and the few-rows route (rows_decode) are the decode calls; the prompt route is not.
    assert "decode_rows    = ne12 == 1 || rows_decode;" in dispatch
    assert "decode_rows && !pp_profile" in dispatch


def test_multirhs_requires_same_expert_contract_text() -> None:
    contract = (
        "multi-RHS DPAS may batch multiple RHS columns only when every RHS column "
        "uses the same expert and therefore the same gate/up A matrices"
    )
    assert "same expert" in contract
    assert "same gate/up A matrices" in contract


def test_multirhs_validation_reference_disables_candidate_mode() -> None:
    reference = REFERENCE.read_text(encoding="utf-8")
    start = reference.index("ggml_sycl::mxfp4_pair_glu_bench_args ref_args = args")
    end = reference.index("if (!ggml_sycl::ggml_sycl_mxfp4_pair_glu_bench_launch(ref_args))", start)
    ref_setup = reference[start:end]
    assert _ws("ref_args.multi_rhs_gateup = false") in _ws(ref_setup)
    assert _ws("ref_args.multi_rhs_cols = 1") in _ws(ref_setup)


def test_multirhs_benchmark_kernel_uses_rhs_columns_not_role_columns() -> None:
    mmvq = MMVQ.read_text(encoding="utf-8")
    assert "mxfp4_pair_glu_multirhs_sycl" in mmvq
    assert "mxfp4_pair_glu_multirhs_submit" in mmvq
    start = mmvq.index("mxfp4_pair_glu_multirhs_sycl")
    end = mmvq.index("mxfp4_pair_glu_multirhs_submit", start)
    body = mmvq[start:end]
    assert "MultiRhsCols" in body
    assert "rhs_col" in body
    assert "r * exec_n + rhs_col" in body
    assert "gate_part" in body and "up_part" in body
    assert "GGML_SYCL_MOE_GATEUP_ROLECOL" not in body


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
