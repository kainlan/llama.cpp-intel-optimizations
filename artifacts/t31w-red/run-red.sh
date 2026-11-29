#!/bin/bash
# Failing-first records for t31w's minor findings, all host-only: zone-sizing has no device code, and nothing here
# touches a GPU.
# Item 1: case lines of test-zone-sizing.cpp at CASES_REV compiled against an older tree's zone-sizing (names that
#   tree lacks taken from glue-*.hpp, built from its own functions), run once; and the same lines against CASES_REV's
#   own zone-sizing with nothing glued, as the positive control (must PASS).
# Items 2 and 3: the whole host test of a RED commit (test added, fix not yet) and of its GREEN commit.
# Item 4: the whole host test of a commit against its own zone-sizing with one line mutated; the same mutant under the
#   test as it stood before that commit, to show the gap the commit closed; and the commit unmutated (must PASS).
# Item 5: the same for a compile-time guard: the commit's test against its own header with the guard removed.
#
# usage: RED=<output directory> [WT=<checkout>] bash run-red.sh
#   RED  receives the extracted trees, the generated harnesses, the binaries, the logs and summary.txt
#   WT   a checkout whose history holds every revision named below (default: the checkout the shell is in)
RED=${RED:?set RED to an output directory}
WT=${WT:-$(git rev-parse --show-toplevel)}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
set -u
mkdir -p "$RED"
cd "$WT" || exit 2

# The item-1 line ranges below are this revision's lines of test-zone-sizing.cpp.
CASES_REV=c922e97f0
TEST=$RED/test-zone-sizing@$CASES_REV.cpp
git show "$CASES_REV:ggml/src/ggml-sycl/tests/test-zone-sizing.cpp" > "$TEST"
: > "$RED/empty-glue.hpp"

FLAGS=(-DGGML_SCHED_MAX_COPIES=4 -DGGML_SYCL_F16 -DGGML_SYCL_SUPPORT_XMX -DGGML_SYCL_WARP_SIZE=32
       -DZONE_SIZING_STANDALONE=1 -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -O3 -DNDEBUG -std=gnu++17
       -Wall -Wextra -Wno-unused-function -Wno-unused-variable -Wno-unused-parameter -Wno-unused-lambda-capture)

# Replace OLD with NEW in FILE, refusing unless OLD occurs exactly once.
MUTATE_ONCE='import sys, pathlib
p = pathlib.Path(sys.argv[1])
t = p.read_text()
old, new = sys.argv[2], sys.argv[3]
if t.count(old) != 1:
    sys.exit("mutant anchor matched %d times in %s" % (t.count(old), p))
p.write_text(t.replace(old, new))'

tree_of() {  # rev -> extracted tree dir
    local dir=$RED/tree-$1
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        git archive "$1" ggml/src/ggml-sycl ggml/include | tar -x -C "$dir"
    fi
    echo "$dir"
}

mutant_tree() {  # rev tag file old new -> a copy of rev's tree with OLD replaced by NEW once in FILE
    local rev=$1 tag=$2 file=$3 old=$4 new=$5
    local dir=$RED/tree-$rev-$tag
    if [ ! -d "$dir" ]; then
        cp -r "$(tree_of "$rev")" "$dir"
        if ! python3 -c "$MUTATE_ONCE" "$dir/$file" "$old" "$new"; then
            rm -rf "$dir"
            return 1
        fi
    fi
    echo "$dir"
}

compile_run() {  # tree test_cpp label  (inside a log block)
    local D=$1/ggml/src/ggml-sycl
    local INC=(-I"$D" -I"$D/.." -I"$D/../../include" -I"$HERE" -I"$RED")
    local OBJ; OBJ=$(mktemp -d "$RED/obj.XXXX")
    if icpx "${FLAGS[@]}" "${INC[@]}" -c "$2" -o "$OBJ/t.o" &&
       icpx "${FLAGS[@]}" "${INC[@]}" -c "$D/zone-sizing.cpp" -o "$OBJ/z.o" &&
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
    grep -E '^(FAIL|PASS|glue:|== exit|== COMPILE|ALL|All)|static assertion failed' "$RED/$1.log" | sed "s|^|$1: |"
}

run_case() {  # label rev first last glue names
    local label=$1 rev=$2 first=$3 last=$4 glue=$5 names=$6
    local tree; tree=$(tree_of "$rev")
    {
        echo "== $label: $TEST lines $first-$last against $rev's zone-sizing ($(git log -1 --format='%h %s' "$rev"))"
        echo "== glue: $glue"
        python3 "$HERE/mk-harness.py" "$TEST" "$first" "$last" "$glue" "$names" "$RED/$label.cpp"
        compile_run "$tree" "$RED/$label.cpp" "$label"
    } > "$RED/$label.log" 2>&1
    summarize "$label"
}

run_whole() {  # label rev [tree]: the rev's own test-zone-sizing.cpp against the tree (default: the rev's own)
    local label=$1 rev=$2
    local tree=${3:-$(tree_of "$rev")}
    {
        echo "== $label: test-zone-sizing at $rev ($(git log -1 --format='%h %s' "$rev")) against $tree"
        compile_run "$tree" "$tree/ggml/src/ggml-sycl/tests/test-zone-sizing.cpp" "$label"
    } > "$RED/$label.log" 2>&1
    summarize "$label"
}

run_mutant() {  # label rev tag file old new: the rev's own test against its own tree with the mutant applied
    local label=$1 rev=$2
    local tree
    if ! tree=$(mutant_tree "$rev" "$3" "$4" "$5" "$6"); then
        echo "$label: == MUTANT ANCHOR MISSING"
        return
    fi
    run_whole "$label" "$rev" "$tree"
}

GLUED_A="zone_dequant_f16_inputs,zone_dequant_f16_pairs_add,zone_dequant_f16_planned_at"
GLUED_B="zone_dequant_f16_planned_at_merged,zone_dense_scratch_largest_ubatch"
GLUED_C="zone_dequant_f16_inputs,zone_dequant_f16_pairs_add,zone_dequant_f16_planned_for_owner"
GLUED_C+=",zone_onednn_pp_admission_moves,zone_onednn_pp_admission_moves_open,zone_onednn_pp_admission_of"
GLUED_C+=",zone_onednn_pp_admission_next"

{
# Item 1. (a) Case 14q's M1 block against b5b0daaed's single pair; (b) Case 14r against b98615804's union snapshot;
# (c) Case 14p's first scene, F1's key verdict at 1918, against 5f32487b0, where no zone sizing re-plans a model.
run_case item1a-14q-vs-b5b0daaed         b5b0daaed    2080 2144 glue-a.hpp     "$GLUED_A"
run_case item1a-14q-control-c922e97f0    "$CASES_REV" 2080 2144 empty-glue.hpp ""
run_case item1b-14r-vs-b98615804         b98615804    2206 2298 glue-b.hpp     "$GLUED_B"
run_case item1b-14r-control-c922e97f0    "$CASES_REV" 2206 2298 empty-glue.hpp ""
run_case item1c-f1-14p-vs-5f32487b0      5f32487b0    1854 1922 glue-c.hpp     "$GLUED_C"
run_case item1c-f1-14p-control-c922e97f0 "$CASES_REV" 1854 1922 empty-glue.hpp ""

# Items 2 and 3: RED commit, then GREEN commit.
run_whole item2-red-109f01b2f   109f01b2f
run_whole item2-green-c937566a8 c937566a8
run_whole item3-red-89a07d76a   89a07d76a
run_whole item3-green-4b8781160 4b8781160

# Item 4: 194a6502e pins the next admission over a zone kept short by equality. The mutant tests the zone against the
# live pair plus its full Graph floor, which sends a 230 MiB zone holding a 187 MiB pair to the live plan over the
# planned zone. e9a0ace45, the commit before, asserted only that the kept-short plan holds no more copies.
ZS_CPP=ggml/src/ggml-sycl/zone-sizing.cpp
HOLDS_OLD="const bool zone_holds_live = in.capacity_bytes >= in.live.bare_bytes;"
HOLDS_NEW="const bool zone_holds_live = in.capacity_bytes >= in.live.bare_bytes + in.live.graph_floor_bytes;"
run_mutant item4-floor-mutant-194a6502e  194a6502e floor-mutant "$ZS_CPP" "$HOLDS_OLD" "$HOLDS_NEW"
run_mutant item4-floor-mutant-e9a0ace45  e9a0ace45 floor-mutant "$ZS_CPP" "$HOLDS_OLD" "$HOLDS_NEW"
run_whole  item4-control-194a6502e       194a6502e

# Item 5: d3f3fcba7 makes zone_onednn_pp_admission_next_inputs no aggregate, so a positional brace list does not
# compile, and its test pins that with a static_assert. The mutant removes the constructor that makes it so.
ZS_HPP=ggml/src/ggml-sycl/zone-sizing.hpp
run_mutant item5-aggregate-mutant-d3f3fcba7 d3f3fcba7 aggregate-mutant "$ZS_HPP" \
           "zone_onednn_pp_admission_next_inputs() {}" ""
run_whole  item5-control-d3f3fcba7          d3f3fcba7
} | tee "$RED/summary.txt"
