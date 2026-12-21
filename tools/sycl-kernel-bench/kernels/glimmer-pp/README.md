# Glimmer PP512: B70 diagnostic, not a backend

This preserves the device kernel from sections 45–47 of the
[Glimmer measurements](../../../../docs/plans/2026-12-19-muse-glimmer-sycl.md).
It is deliberately outside CMake. The reduction order is an empirical
match for four descriptors on one installation, **not** part of the oneDNN
API. A change to the compiler, driver, library, device, descriptor or
queue requires a new differential test. Do not dispatch from the shape or
driver string alone. In particular, the map fails for K/V.

## Offline checks

From the repo root, with `D` an empty scratch build directory:

```sh
src=tools/sycl-kernel-bench/kernels/glimmer-pp
g++ -std=c++17 -O2 -Wall -Wextra -Werror "$src/check-split.cpp" -o "$D/check"
"$D/check"
source /opt/intel/oneapi/setvars.sh --force
TMPDIR="$D" icpx -std=c++17 -O3 -fp-model=precise -fPIC -shared -fsycl \
    -fsycl-targets=spir64_gen -Xsycl-target-backend \
    '-device bmg-g31 -options "-ze-opt-enable-auto-large-GRF-mode"' \
    -Iggml/src/ggml-sycl "$src/glimmer-pp.cpp" -o "$D/libexperiment.so"
```

The host check covers 156 up/gate, 52 down and 52 O tiles (31 splits
per shape), swapped row halves as negative controls, and linear Q/gate.
It checks indexing, not floating-point equivalence. With oneAPI 2026.2,
the embedded G31 ELF section `.text._ZTSN4xmx25ReuseILi4ELi4ELi16ELi2ELi3EEE`
has 31,168 bytes, SHA256
`b1cd2c1c5af63bb7828f299da412a9faae0b2f9d66817c9807084412ccc44d6f`.
This is the measured device text, not a hash of the host DSO. Removing
the unused pointer shifts the K and N argument registers and changes it.

## Caller contract for an isolated experiment

The external entry takes a pointer to a live in-order SYCL queue, an
N-by-K Q4_K AOS weight base, a 512-by-K half activation base, a writable
512-by-N float output base, K and N. All views are contiguous, disjoint,
device-resident, 64-byte aligned and backed by live owners through completion.
The output is also temporary storage for the prefix. Submission is asynchronous.
The entry does not check allocation extents, lifetimes, graph use or layout.

The original scratch-only caller in `ggml_sycl_op_mul_mat_sycl` replaced
weight expansion and GEMM **after** the ordinary activation conversion,
on the context main queue, with deterministic oneDNN selected. It required
full unsplit rows, base-address resolution, planned activation scratch,
default precision and F32 graph input/output. No new device allocation.
Only B70 G31, Level Zero driver 1.18.40734+11, oneDNN 3.13.2 and the
Glimmer Q4 fixture were measured. `GLIMMER_R0NK=guarded` is a diagnostic
interlock in this DSO, not a llama.cpp option.

Use the repository GPU safety protocol and the single-library layout in
[verification traps §13](../../../../docs/backend/sycl-verification-traps.md).
Require all 40 rows of the section 13 differential capture, including graph
replay and the window crossing, before timing. Expect 102 up/gate, 51 down,
103 Q/gate and 51 O submissions per complete 512-row batch. Reject a
nonzero exit even if the process printed timings.
