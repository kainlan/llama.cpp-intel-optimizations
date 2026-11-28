#!/bin/bash
# Failing-first records for t31w's minor findings, all host-only (zone-sizing has no device code).
# Item 1: HEAD's test-zone-sizing.cpp case lines compiled against an older tree's zone-sizing (names that tree lacks
# taken from glue-*.hpp, built from its own functions), run once; and the same lines against HEAD's own zone-sizing
# with nothing glued, as the positive control (must PASS).
# Items 2 and 3: the whole host test of the RED commit (test added, fix not yet) and of its GREEN commit.
# usage: run-red.sh HEAD_SHA
RED=<lead-scratchpad>/t31w-minors/red
WT=<lead-scratchpad>/wt-t31w
HEAD_SHA=$1
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
set -u
cd "$WT" || exit 2
TEST=$RED/test-zone-sizing@$HEAD_SHA.cpp
git show "$HEAD_SHA:ggml/src/ggml-sycl/tests/test-zone-sizing.cpp" > "$TEST"
: > "$RED/empty-glue.hpp"

tree_of() {  # rev -> extracted tree dir
    local dir=$RED/tree-$1
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        git archive "$1" ggml/src/ggml-sycl ggml/include | tar -x -C "$dir"
    fi
    echo "$dir"
}

compile_run() {  # tree test_cpp label  (inside a log block)
    local D=$1/ggml/src/ggml-sycl
    local FLAGS="-DGGML_SCHED_MAX_COPIES=4 -DGGML_SYCL_F16 -DGGML_SYCL_SUPPORT_XMX -DGGML_SYCL_WARP_SIZE=32 -DZONE_SIZING_STANDALONE=1 -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -I$D -I$D/.. -I$D/../../include -I$RED -O3 -DNDEBUG -std=gnu++17 -Wall -Wextra -Wno-unused-function -Wno-unused-variable -Wno-unused-parameter -Wno-unused-lambda-capture"
    local OBJ; OBJ=$(mktemp -d "$RED/obj.XXXX")
    if icpx $FLAGS -c "$2" -o "$OBJ/t.o" && icpx $FLAGS -c "$D/zone-sizing.cpp" -o "$OBJ/z.o" &&
       icpx "$OBJ/t.o" "$OBJ/z.o" -o "$RED/$3.bin"; then
        echo "== run"
        "$RED/$3.bin"
        echo "== exit $?"
    else
        echo "== COMPILE FAILED"
    fi
    rm -rf "$OBJ"
}

summarize() {  # label
    grep -E '^(FAIL|PASS|glue:|== exit|== COMPILE|ALL|All)' "$RED/$1.log" | sed "s|^|$1: |"
}

run_case() {  # label rev first last glue names
    local label=$1 rev=$2 first=$3 last=$4 glue=$5 names=$6
    local tree; tree=$(tree_of "$rev")
    {
        echo "== $label: $TEST lines $first-$last against $rev's zone-sizing ($(git log -1 --format='%h %s' "$rev"))"
        echo "== glue: $glue"
        python3 "$RED/mk-harness.py" "$TEST" "$first" "$last" "$glue" "$names" "$RED/$label.cpp"
        compile_run "$tree" "$RED/$label.cpp" "$label"
    } > "$RED/$label.log" 2>&1
    summarize "$label"
}

run_whole() {  # label rev: the rev's own test-zone-sizing.cpp against the rev's own zone-sizing
    local label=$1 rev=$2
    local tree; tree=$(tree_of "$rev")
    {
        echo "== $label: test-zone-sizing at $rev ($(git log -1 --format='%h %s' "$rev"))"
        compile_run "$tree" "$tree/ggml/src/ggml-sycl/tests/test-zone-sizing.cpp" "$label"
    } > "$RED/$label.log" 2>&1
    summarize "$label"
}

GLUED_A="zone_dequant_f16_inputs,zone_dequant_f16_pairs_add,zone_dequant_f16_planned_at"
GLUED_B="zone_dequant_f16_planned_at_merged,zone_dense_scratch_largest_ubatch"
GLUED_C="zone_dequant_f16_inputs,zone_dequant_f16_pairs_add,zone_dequant_f16_planned_for_owner,zone_onednn_pp_admission_moves,zone_onednn_pp_admission_moves_open,zone_onednn_pp_admission_of,zone_onednn_pp_admission_next"

# Item 1. (a) Case 14q's M1 block against b5b0daaed's single pair; (b) Case 14r against b98615804's union snapshot;
# (c) Case 14p's first scene, F1's key verdict at 1918, against 5f32487b0, where no zone sizing re-plans a model.
run_case item1a-14q-vs-b5b0daaed    b5b0daaed   2080 2144 glue-a.hpp "$GLUED_A"
run_case item1a-14q-control-head    "$HEAD_SHA" 2080 2144 empty-glue.hpp ""
run_case item1b-14r-vs-b98615804    b98615804   2206 2298 glue-b.hpp "$GLUED_B"
run_case item1b-14r-control-head    "$HEAD_SHA" 2206 2298 empty-glue.hpp ""
run_case item1c-f1-14p-vs-5f32487b0 5f32487b0   1854 1922 glue-c.hpp "$GLUED_C"
run_case item1c-f1-14p-control-head "$HEAD_SHA" 1854 1922 empty-glue.hpp ""
# Items 2 and 3: RED commit, then GREEN commit.
run_whole item2-red-109f01b2f   109f01b2f
run_whole item2-green-c937566a8 c937566a8
run_whole item3-red-89a07d76a   89a07d76a
run_whole item3-green-4b8781160 4b8781160
