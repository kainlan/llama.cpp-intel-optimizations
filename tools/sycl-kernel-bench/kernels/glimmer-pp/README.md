# Glimmer PP512: B70 diagnostic, not a backend

This preserves the device kernels from sections 45–47, 54 and 56–57 of the
[Glimmer measurements](../../../../docs/plans/2026-12-19-muse-glimmer-sycl.md).
It is deliberately outside CMake. The reduction order is an empirical
match for five descriptors on one installation, **not** part of the oneDNN
API. A change to the compiler, driver, library, device, descriptor or
queue requires a new differential test. Do not dispatch from the shape or
driver string alone. The four-shape split map fails for K/V; the fifth
descriptor has its own entry and an eight-way ordered reduction.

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
python3 -B "$src/check-isa.py" "$D/libexperiment.so"   # requires pyelftools
```

The Python check scans the uncompressed embedded GPU ELF images in this
oneAPI build. It rejects missing, duplicate or changed measured sections.
Matching device text does not check the host submission or graph schedule.

The host check covers 156 up/gate, 52 down and 52 O tiles (31 splits
per shape), swapped row halves as negative controls, and linear Q/gate.
For K/V it checks contiguous coverage of all 208 K32 steps and a
counterexample to reversing the fold. It does not establish floating-point
equivalence. With oneAPI 2026.2,
the embedded G31 ELF section `.text._ZTSN4xmx25ReuseILi4ELi4ELi16ELi2ELi3EEE`
has 31,168 bytes, SHA256
`b1cd2c1c5af63bb7828f299da412a9faae0b2f9d66817c9807084412ccc44d6f`.
This is the measured device text, not a hash of the host DSO. Removing
the unused pointer shifts the K and N argument registers and changes it.

The other G31 sections and SHA256 digests are:

- `.text._ZTSN4xmx28EpilogueILi4ELi4ELi16ELi2ELi3ELb0EEE` (41,408 bytes):
  `ad29454490b0bb26dda9a3d63dbbb947365de66a0859dd3bafa8e10b22adaec0`

- `.text._ZTSN4xmx25JointILi4ELi4ELi16ELi2ELi3ELb0EEE` (32,256 bytes):
  `b164cd8effb6f4cb4f3ce51c993419d866ec3f0525e90e952c5b3b2647cc8c5f`
- `.text._ZTSN4xmx22KVILi0EEE` (19,968 bytes):
  `9493e3956c83eb6bbfcd61848c01645f57b29c3d0306b5f56859f556a1c1bdbf`
- `.text._ZTSN4xmx24FoldILi0EEE` (1,408 bytes):
  `1503cff2941c66cd3ef44b2d6681afd079d8c9d49380725af1f6edb2ccfd80c1`

## Caller contract for an isolated experiment

`glimmer_pp_experiment` takes a pointer to a live in-order SYCL queue, an
N-by-K Q4_K AOS weight base, a 512-by-K half activation base, a writable
512-by-N float output base, K and N. All views are contiguous, disjoint,
device-resident, 64-byte aligned and backed by live owners through completion.
The output is also temporary storage for the prefix. Submission is asynchronous.
The entry does not check allocation extents, lifetimes, graph use or layout.

`glimmer_kv(queue, w, a, scratch, out)` takes one K **or** V matrix
(N=256, K=6656), with the same queue, input, output and lifetime rules.
Scratch must be a separate 64-byte-aligned device region of at least
4 MiB (eight 512×256 FP32 leaves). It stays live through the merge.
This exceeds the size of a single expanded weight matrix. Check the
actual planned capacity, not the size of the current weight. The measured
caller reused the larger src0 dequantization slot in queue order.

`glimmer_gate_swiglu(queue, w, a, up, prefix, down_input)` replaces
the FFN gate projection and SwiGLU, **not** the up or down projections.
Run up first. Supply the same 512×6656 half input, gate weights, the
512×19968 float up result and a separate 512×19968 float region for
partial sums. The latter is **not** a valid gate result on return.
Only the 512×19968 half input for down is produced. Its destination
must be disjoint from all of the above: the gate still reads the norm
input while it writes the down input. The scratch graph used the
planned src0 slot for the latter, never the src1 norm slot. Require
an unobserved gate and SwiGLU with no external consumers (section 56).
Expect 51 such submissions per full batch, counted within the 102
up/gate products, not in addition to them.

Alternatively, `glimmer_joint_swiglu(queue, w, wu, a, prefix, up_prefix,
down_input)` replaces **both** input projections and SwiGLU. Pass gate
weights first and up weights second. No prior up launch. Both prefixes
are writable, mutually disjoint 512×19968 float regions, not returned
graph results. The two projections must share the same activation and
cuts. The same observation, allocation and alignment restrictions apply
to both. Each of the 51 submissions counts as two logical products.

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
103 Q/gate and 51 O submissions per complete 512-row batch. With
section 54 enabled, also require 104 K/V submissions per batch. Reject a
nonzero exit even if the process printed timings.
