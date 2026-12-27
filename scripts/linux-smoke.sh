#!/usr/bin/env bash
# Fast host-only checks. Run from the repository root, or pass --pre-push
# with Git's ref updates on stdin to test committed trees instead.
set -euo pipefail

smoke() {
    g++ -std=c++17 -fsyntax-only -Isrc -Iinclude -Iggml/include -Icommon -Iggml/src src/llama-model.cpp
    g++ -std=c++17 -fsyntax-only -Werror=missing-declarations -DGGML_USE_CPU -DGGML_USE_SYCL \
        -Iggml/include -Iggml/src ggml/src/ggml-backend-reg.cpp
    g++ -std=c++17 -fsyntax-only -Werror=missing-field-initializers \
        -Iggml/include -Iggml/src -Iggml/src/ggml-cpu ggml/src/ggml-cpu/repack.cpp
    python3 -B -m pytest -q -p no:cacheprovider \
        tests/test-llama-context-cpu-only-compile.py tests/test-sycl-load-measure-source.py
}

check_tip() (
    # Only export the source and tests needed here. Never stash or change the checkout.
    tree=$(mktemp -d "${TMPDIR:-/tmp}/llama-smoke.XXXXXXXX")
    trap 'rm -rf -- "$tree"' EXIT
    git archive "$1" src include common ggml/include ggml/src tools/imatrix/imatrix.cpp \
        tests/test-llama-context-cpu-only-compile.py tests/test-sycl-load-measure-source.py \
        tests/test-sycl-reserve-state-source.py | tar -x -C "$tree"
    cd "$tree"
    smoke
)

case ${1:-} in
    '') smoke ;;
    --pre-push)
        while read -r local_ref tip remote_ref base; do
            [[ $remote_ref == refs/heads/* && $local_ref != '(delete)' ]] || continue
            if [[ $base =~ ^0+$ ]] || ! git cat-file -e "$base^{commit}" 2>/dev/null; then
                # A new branch or unknown remote tip has no local push baseline.
                git show --check --format= "$tip"
            else
                git diff --check "$base" "$tip"
            fi
            check_tip "$tip" </dev/null
        done
        ;;
    *) echo "Usage: $0 [--pre-push]" >&2; exit 2 ;;
esac
