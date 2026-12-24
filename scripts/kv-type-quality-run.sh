#!/usr/bin/env bash
# kv-type-quality-run.sh -- does a KV cache type keep Qwen4's quality against F16, on the CPU backend?
# Method, bar and results: docs/backend/data/qwen4-nvfp4-kv.md.
#
# CPU only: it refuses a SYCL build. It still loads a ~60 GB model once per arm, so run it from the lead
# session, one instance at a time, detached (it takes hours):
#
#   nohup setsid scripts/kv-type-quality-run.sh --build-dir <cpu-build> --out <dir> > run.log 2>&1 &
#
# A finished arm (its .npz exists) is not run again, so a stopped run resumes. --dry-run prints the model
# commands and runs nothing. A raw logits file is deleted as soon as it has been reduced.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOL="$ROOT_DIR/scripts/kv-type-quality.py"
MODEL="/models/Qwen4-35B-A3B-Unbound-GGUF-v1.2/Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf"
CORPUS_COMMIT="7f6cba97b3"
BUILD_DIR=""
OUT=""
DRY=0
THREADS=""
CONTEXTS="2048 32768"

while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --out)       OUT="$2"; shift 2 ;;
        --model)     MODEL="$2"; shift 2 ;;
        --threads)   THREADS="$2"; shift 2 ;;
        --contexts)  CONTEXTS="$2"; shift 2 ;;
        --dry-run)   DRY=1; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -n "$BUILD_DIR" ] && [ -n "$OUT" ] || { echo "usage: $0 --build-dir DIR --out DIR [--dry-run]" >&2; exit 2; }
grep -q '^GGML_SYCL:BOOL=OFF' "$BUILD_DIR/CMakeCache.txt" || { echo "$BUILD_DIR is not a CPU-only build" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "no model at $MODEL" >&2; exit 77; }
# an inherited LLAMA_ARG_* would change an arm without showing in its command line
for v in $(compgen -e | grep -E '^LLAMA_(ARG_|KV_)' || true); do unset "$v"; done

mkdir -p "$OUT"
free_gib=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc '0-9')
[ "$DRY" = 1 ] || [ "$free_gib" -ge 40 ] || { echo "need 40 GiB free under $OUT, have $free_gib" >&2; exit 2; }

run() {
    echo "+ $*"
    [ "$DRY" = 1 ] || "$@"
}

run python3 "$TOOL" corpus --commit "$CORPUS_COMMIT" --out "$OUT/corpus.txt" --codes "$OUT/codes.json"
if [ "$DRY" = 1 ]; then
    DIGIT_IDS="<digit ids>"
    echo "+ $BUILD_DIR/bin/llama-tokenize -m $MODEL -p 0123456789 --ids --no-bos"
else
    DIGIT_IDS=$("$BUILD_DIR/bin/llama-tokenize" -m "$MODEL" -p 0123456789 --ids --no-bos 2>"$OUT/tokenize.log" | tail -1)
    echo "digit ids: $DIGIT_IDS"
fi

# arm <name> <ctx> <chunks> <type> <rows: on|off> <reference arm>
# The reference arm reduces against itself; every other arm reduces against its reference's raw file.
arm() {
    local name=$1 ctx=$2 chunks=$3 type=$4 rows=$5 ref=$6
    local raw="$OUT/$name.logits" env_rows=() threads=()
    if [ "$DRY" = 0 ] && [ -f "$OUT/$name.npz" ]; then echo "$name: done"; return 0; fi
    if [ "$DRY" = 0 ] && [ "$name" != "$ref" ] && [ ! -f "$OUT/$ref.logits" ]; then
        echo "$name needs $ref.logits; delete $ref.npz and run again" >&2; return 1
    fi
    [ "$rows" = on ] || env_rows=(env LLAMA_KV_ROWS_DISABLE=1)
    [ -z "$THREADS" ] || threads=(-t "$THREADS")
    echo "+ ${env_rows[*]} llama-perplexity $name: -c $ctx --chunks $chunks -ctk $type -ctv $type"
    if [ "$DRY" = 0 ]; then
        "${env_rows[@]}" "$BUILD_DIR/bin/llama-perplexity" -m "$MODEL" -f "$OUT/corpus.txt" -c "$ctx" -b 2048 -ub 512 \
            --chunks "$chunks" -ctk "$type" -ctv "$type" -fa on "${threads[@]}" --save-all-logits "$raw" \
            > "$OUT/$name.log" 2>&1
        python3 "$TOOL" extract "$raw" --ref "$OUT/$ref.logits" --out "$OUT/$name.npz"
        [ "$name" = "$ref" ] || rm -- "$raw"
    fi
}

score() {  # score <ref> <min recall items> <NAME>...
    local ref=$1 items=$2 name args=()
    shift 2
    for name in "$@"; do args+=(--arm "$name=$OUT/$name.npz=$OUT/$name.log"); done
    run python3 "$TOOL" compare --ref "$OUT/$ref.npz" --ref-log "$OUT/$ref.log" "${args[@]}" \
        --codes "$OUT/codes.json" --digit-ids "$DIGIT_IDS" --min-recall-items "$items"
}

for ctx in $CONTEXTS; do
    case "$ctx" in
        2048)  chunks=24; items=0 ;;
        32768) chunks=2;  items=40 ;;
        *) echo "no plan for context $ctx" >&2; exit 2 ;;
    esac
    # Default pair: the attention the CPU backend runs, which rounds the query to Q8_0 when K is quantized.
    ref="f16-$ctx"
    arm "$ref"            "$ctx" "$chunks" f16   on "$ref"
    arm "f16-repeat-$ctx" "$ctx" "$chunks" f16   on "$ref"
    arm "q8_0-$ctx"       "$ctx" "$chunks" q8_0  on "$ref"
    arm "nvfp4-$ctx"      "$ctx" "$chunks" nvfp4 on "$ref"
    [ "$DRY" = 1 ] || rm -f -- "$OUT/$ref.logits"
    score "$ref" "$items" "f16-repeat-$ctx" "q8_0-$ctx" "nvfp4-$ctx"
    # Storage-only pair: the mask path, whose attention leaves the query in F32 (storage error alone).
    ref="f16-mask-$ctx"
    arm "$ref"            "$ctx" "$chunks" f16   off "$ref"
    arm "nvfp4-mask-$ctx" "$ctx" "$chunks" nvfp4 off "$ref"
    [ "$DRY" = 1 ] || rm -f -- "$OUT/$ref.logits"
    score "$ref" "$items" "nvfp4-mask-$ctx"
done
