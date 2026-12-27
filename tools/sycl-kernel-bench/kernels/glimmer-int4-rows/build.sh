#!/bin/bash
# Build the int4 few-row probe and its host checks. Deliberately outside CMake, like kernels/glimmer-pp.
# usage: build.sh <out-dir> <build-dir with bin/libggml-base.so> [host|all]
# A ggml-base only build is enough: cmake -S . -B B -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C B ggml-base
# A SYCL build (bin/libggml-sycl-prompt.so) adds the backend's own kernels to the walk mode (--walk).
# The probe is AOT for the B70 (bmg-g31, large GRF where a kernel spills at 128) and JIT for every other device.
set -e -o pipefail
src=$(dirname "$(readlink -f "$0")")
root=$(cd "$src/../../../.." && pwd)
out=${1:?usage: build.sh <out-dir> <build-dir> [host|all]}
ggml=$(readlink -f "${2:?usage: build.sh <out-dir> <build-dir> [host|all]}")
what=${3:-all}
mkdir -p "$out"
inc=(-I"$root/ggml/include" -I"$root/ggml/src" -I"$src")
lib=(-L"$ggml/bin" -lggml-base -lpthread -Wl,-rpath,"$ggml/bin")

g++ -std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror "${inc[@]}" "$src/check-host.cpp" "${lib[@]}" \
    -o "$out/int4-check-host"
echo "built $out/int4-check-host"
[ "$what" = host ] && exit 0

source /opt/intel/oneapi/setvars.sh --force > /dev/null
backend=()
[ -e "$ggml/bin/libggml-sycl-prompt.so" ] && backend=(-DPROBE_BACKEND_KERNELS -lggml-sycl-prompt)
icpx -std=c++17 -O3 -Xarch_host -march=native -fsycl -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div \
    -fsycl-device-code-split=per_kernel -fsycl-targets=spir64_gen,spir64 \
    -Xsycl-target-backend=spir64_gen '-device bmg-g31 -options "-ze-opt-enable-auto-large-GRF-mode"' \
    -Wall -Wextra "${inc[@]}" "$src/int4-rows.cpp" "${lib[@]}" "${backend[@]}" -o "$out/int4-rows"
echo "built $out/int4-rows"
