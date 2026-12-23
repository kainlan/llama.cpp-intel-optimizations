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

## Reconstructing the section 57 graph (diagnostic only)

Use a **separate disposable checkout** of this revision and a separate
build. Nothing in the ordinary build applies `graph.patch`. Applying it
changes the Glimmer graph builder even without the kernel interlock.
Do not install or distribute this build. Use the normal shared Release
SYCL configuration with graph support, deterministic oneDNN and F16.
After the offline checks above, use absolute scratch paths `D` and `B`
(the latter a new build directory), from the disposable checkout:

```sh
git apply --check "$src/graph.patch" && git apply "$src/graph.patch"
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
    -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON \
    -DGGML_SYCL_ONECCL=ON -DoneCCL_DIR="$CCL_ROOT/lib/cmake/oneCCL" \
    -DGLIMMER_DIAGNOSTIC_LIBRARY="$D/libexperiment.so"
cmake --build "$B" --target llama-bench llama-cli llama-completion
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude -Iggml/include \
    "$src/capture.cpp" -L"$B/bin" -Wl,-rpath-link,"$B/bin" \
    -lllama -lggml -lggml-base -ldl -o "$B/bin/capture"
export LD_LIBRARY_PATH="$D:$B/bin:$LD_LIBRARY_PATH"
test "$B/bin/libggml-sycl.so" -ef "$B/bin/libggml-sycl.so.1"
ldd -r "$B/bin/capture"
```

Stop on any error or loader mismatch. Check that the diagnostic DSO,
patched libllama and exactly one patched SYCL backend are loaded.
The overlay uses `caller.hpp` only in eager execution. It declines
incomplete FFNs instead of emulating the older partial-fusion variants.
K/V reuse the same leaves in queue order. Down may reuse dead graph
storage but may not overwrite its weights. The caller retains the
leases through the final projection or fold, not just the cast or
the joint submission. O uses the ordinary matrix bindings after the
activation cast. Trying to admit O only at the eager sibling matcher
gave byte-identical logits but **zero** experimental O submissions.

**Manual GPU gate, not a build step.** Follow CLAUDE.md for GPU.lock,
preflight, host backing and bench-guard. Run only once on a changed
build, not once per validation step. Use the pinned B70 Q4 model from
section 12. Verify `docs/development/HOWTO-add-model.md` has SHA256
`69912ff14b12f6fa58428e2775e23819fcd4dbc921825694fd2a1c2dec09aa1c`.
Set `ONEAPI_DEVICE_SELECTOR=level_zero:0`, `GGML_SYCL_GRAPH_DIAG=1` and
`GLIMMER_R0NK=guarded` for the capture. The command **inside** the
guard is `timeout 320 "$B/bin/capture" --guarded-b70 docs/development/HOWTO-add-model.md "$L/capture.bin"`,
where `L` is a fresh logs directory. Save the guard output as
`$L/capture.log`. Require successful exit and inspect loaded paths.
Then run offline:

```sh
python3 -B "$src/check-capture.py" "$L/capture.bin" "$L/capture.log"
```

The file includes the complete header, input IDs, positions and FP32
logits. The reference digest covers the entire file. A byte match
alone does not show that the overlay ran: require 153 joint calls,
312 K/V calls, the full projection counts, three decode recordings
and 30 replays. The checker also pairs every overlay switch with its
counter (section "Switches and hook counters" below); pass `--legacy`
only for a capture taken before ur0k, whose library printed no switches. Do not time a build that fails this check or any of
the three short controls in section 57. Do not leave graph diagnostics
on for timing.

## Attention row tiles and mask staging (cue2)

Two diagnostics in `graph.patch`, both off by default. `GLIMMER_FA_TILE=<128|256>`
runs the oneDNN attention in row tiles, each against the K columns its rows can
attend. It reads the mask and accepts only a host-readable 512x512 FP16 causal mask at
start position 0; any other shape runs as before. `GLIMMER_MASK_ONCE=1` stages each
distinct mask once per graph instead of once per layer.

`mask-probe` measures both without a model (`--all` adds the declined shapes),
`check-mask` checks the predicate and tile ranges on the host. B70, start 0,
us per layer: one 512-row call 166.8, 128-row tiles 115.3 with every K column and
116.4 with bounded K, 256-row bounded tiles 119.4. All exact on six operand sets.
So the gain comes from splitting the rows, not from the shorter K range. 64 and 32
rows are slower than 128, and most of those arms change output bits. At starts 528
and 1040 and local 4096 the bounded arms change bits, so the hook declines there.
Staging once saves 1.36 ms per prompt of 52 layers at start 0.

In the model (B70, PP512, one run per arm in the order base, all, tile, norm,
mask and back): base 1821.8 and 1823.5 t/s, tiles 1840.8 and 1844.6, mask once 1834.8 and
1829.8, all three hooks (with the norm below) 1889.6 and 1891.2. TG stays at 33.1 to 33.4.

## Fused post norm, residual, pre norm and half cast (9io2)

`GLIMMER_NORM=1` in `graph.patch`, off by default, starts the fused group one step earlier,
at the post norm. One kernel (`norm.hpp`) then replaces the RMS norm with residual, the next
RMS norm and the F32 to F16 cast. `norm-plan.hpp` decides if a site may use it;
`check-norm` covers its decline reasons on the host. The library prints `9IO2 norm=<calls>`
at exit: 101 per 512-token prompt. A zero means that the hook did not run.

`norm-probe` compares every F32 and half bit with the backend's own kernels, without a
model. `norm-reference.cpp` includes `norm.cpp` of the backend, so compile it with the
flags of that file in `compile_commands.json` of a SYCL build (WARP size, fast fp-model),
plus `-Iggml/src -I"$src"`, to `$D/norm-reference.o`. Compile the probe itself precise:

```bash
AOT=(-fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend
     '-device bmg-g31 -options "-ze-opt-enable-auto-large-GRF-mode"')
TMPDIR="$D" icpx -std=c++17 -O3 -fp-model=precise -fPIC "${AOT[@]}" \
    -Iggml/src/ggml-sycl -I"$src" -c "$src/norm-probe.cpp" -o "$D/norm-probe.o"
TMPDIR="$D" icpx -std=c++17 -fPIC "${AOT[@]}" -Wl,--gc-sections \
    "$D/norm-probe.o" "$D/norm-reference.o" -o "$D/norm-probe"
ONEAPI_DEVICE_SELECTOR=level_zero:0 "$D/norm-probe" 1e-5 16   # last line: norm-probe PASS
```

B70: all 12 cases exact, the three negative controls differ, 158.1 us of kernels per site
becomes 101.2 us. In the model, PP512 goes from 1821.8 and 1823.5 t/s to 1873.5 and 1862.4.

## Optional projection profile (section 69)

For a separate **capture only** build, add `-DGLIMMER_CAPTURE_EVENTS`
to both the diagnostic DSO and capture compiler commands. Append
`"$D/libexperiment.so"` to the capture link line. Recheck the five
device text hashes and loader paths. Use only this serial capture
client with the instrumented library, not a server or benchmark.
Also set `GGML_SYCL_QUEUE_PROFILING=1` for the guarded capture above.
Pass `--events` to the offline checker. A missing batch, wrong order,
overlap or negative outside time rejects the profile.

Each row reports nanoseconds except for the start token index.
Single letters are kernel durations: Q includes the attention gate,
L and F are K/V leaves and folds, O is attention output, J is the
joint gate/up/SwiGLU kernel and D is down. Pairs are summed gaps
from the end of one event to the start of the next, **not idle
time**. Outside is process-to-logits wall time minus the first-to-last
device span. The host queries events after ordinary logits readback.
These instrumented batches include cold costs and different KV
lengths; they do not replace the unprofiled PP512 benchmark.

## Model-free replay of the 51 real FFNs (fvwu)

`replay.cpp` rebuilds the dependent train of sections 42 and 59 without a model:
51 layers of real norm, SwiGLU and down data (the section 42 fixture `F`, one
file of 51 × 11 × 512 × 6656 FP32, 7,647,264,768 bytes, SHA256
`5b8bf064c501878dc2e77c18981e519d56b99cd5a57090939cc640c98b0ee4bf`) and the 153
raw Q4_K weights read from the pinned GGUF `M`
(`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`). It calls the committed
`glimmer_joint_swiglu` and `glimmer_project` from `libexperiment.so` through
`experiment.hpp`; the pinned device text is unchanged. The joint kernel is submitted through
`glimmer_joint`, the C++ entry that returns the kernel's own event (`glimmer_joint_swiglu` is a thin C
wrapper over it); the last event of a queue can be a marker, not the kernel, and counted that way the
joint time falls into the gaps. The fixture is streamed one layer at a time and read once: its SHA256 is
taken on a second thread while the layers load (SHA extensions when the CPU has them), and the digest is
compared with the pin before any kernel is submitted. The half-expansion audit runs on up to 8 threads.
Only the expected half and down outputs (1.7 GB) stay in host memory. Device modes print `load: ... s`.
`replay-offsets.inc` holds the pinned absolute offsets of each layer's `ffn_up`,
`ffn_gate` and `ffn_down` tensors.

```sh
src=tools/sycl-kernel-bench/kernels/glimmer-pp
F=<repo>/.codescout/scratch/llama.cpp-5umx-logs/realCapture70.bin.ffn   # read only, never copy
M=/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
source /opt/intel/oneapi/setvars.sh --force
# libexperiment.so as in the offline checks above, then:
TMPDIR="$D" icpx -std=c++17 -O3 -fsycl -Iggml/src/ggml-sycl -I"$src" "$src/replay.cpp" \
    "$D/libexperiment.so" -Wl,-rpath,"$D" -o "$D/replay"
"$D/replay" --self-test "$D/selftest"     # host only: synthetic refusals, D an empty directory
"$D/replay" --check-fixture "$F" "$M"     # host only, no SYCL queue
```

`--check-fixture` checks the file size and SHA256, then reads tensor names,
shapes, type (Q4_K), extents and data offsets out of the GGUF metadata and compares
them with the pins. It refuses a wrong size, hash, name, shape, type or offset, and a
tensor that ends beyond the file. Exit codes: 0 pass, **77 fixture or GGUF missing
(not a pass)**, 1 refused, 2 error, 3 wrong bits, 4 negative control matched, 5 usage.

Device modes need the lead's GPU protocol (GPU.lock, host-backing guard,
`ONEAPI_DEVICE_SELECTOR=level_zero:0`, `GLIMMER_R0NK=guarded`; the library
refuses any other device or driver). Each runs `--check-fixture` first.

- `--parity [--arms a,b]`: 24 warm FFNs, poison every output and guard, then the 51
  dependent FFNs on one in-order queue. Every half input to down and every down
  output must match the fixture bit for bit, the 128-element guards must stay
  poison and the F32 SwiGLU storage (`mid`) must stay untouched. It also audits
  the float to half expansion of every norm and SwiGLU value against an independent
  software conversion and the Q4_K scales of the first up and down weights.
- `--parity-negative`: the same run on a build whose K cuts are removed. It must
  differ in both half inputs and down outputs, else exit 4. Build it from the same
  sources with the cuts forced off (`check-isa.py` rejects this library: the joint
  section changes, which is the point):

  ```sh
  TMPDIR="$D" icpx -std=c++17 -O3 -fp-model=precise -fPIC -shared -fsycl \
      -fsycl-targets=spir64_gen -Xsycl-target-backend \
      '-device bmg-g31 -options "-ze-opt-enable-auto-large-GRF-mode"' \
      -Iggml/src/ggml-sycl -include "$PWD/$src/replay-nocut.hpp" \
      "$src/glimmer-pp.cpp" -o "$D/libnocut.so"
  TMPDIR="$D" icpx -std=c++17 -O3 -fsycl -Iggml/src/ggml-sycl -I"$src" "$src/replay.cpp" \
      "$D/libnocut.so" -Wl,-rpath,"$D" -o "$D/replay-nocut"
  ```

- `--all [--arms a,b] [--rounds n]`: `--parity` and then `--time` on one load of the fixture (one
  process, one weight upload, all arms); timing starts only when every arm passed parity.
- `--time [--arms a,b] [--rounds n]`: first one verified (untimed) control-parity
  train per arm, then timed rounds (default 1; 2 when several arms) that each warm 24 FFNs,
  poison, run the train with a frequency sampler and verify again. Odd rounds run
  the arms in reverse order. It needs `GLIMMER_FREQ_DIR` (the i915/xe `gt` frequency
  directory with `max_freq`, `act_freq` and `throttle/status`). One line per round:
  `events` is the number of ordered events (102 for two launches per FFN, 153 for three), `ns` is
  first start to last end of them, including gaps, `joint`, `down` and `gap` are sums in ns,
  `inner` is the gap inside the down span of a checkpointed FFN (first down launch start to last
  down end), `host` is the submit-to-wait wall time, `mhz` the mean of the interior frequency
  samples and `samples`/`sum_mhz`/`flags` the samples themselves. A run is refused (exit 1, no PASS
  line, the numbers in the message) when events overlap or run out of order, a joint or down span
  is shorter than 0.5 ms (a marker instead of the kernel), a split down launch is shorter than
  20 us, the gaps exceed 5% of the span, or the device span differs from the host span by more
  than 5%. Fewer than 32 samples or any wrong bit also fail the run. `--self-test` feeds the
  arithmetic (`train_times`) the numbers of the run that was wrongly accepted (joint 5942 ns for
  51 kernels, 107 ms of gaps), a plausible two-launch train and a three-launch train.
- `--shapes F M [--rounds n]`: the five projection shapes of the model (q 6656x4096, o 4096x6656,
  up 6656x19968, down 19968x6656 and K/V through `glimmer_project_kv`), each as the control
  against itself (ahead 0 must be deterministic) and, in a build with hints, against the
  hinted kernels for 2, 4 and 6 panels. The control must be finite and mostly nonzero. The
  time is the median of the end-time differences of 33 back-to-back launches behind a 4-launch
  backlog; the queue must stay dry of submission (`submit*2 < backlog`). Lines `TIME` and
  `SUMMARY` (ratio to the control) are the result.

Arms are rows of `ARMS` in `replay.cpp`: a function that submits one FFN for a
`Job` and returns its two or three events. `joint` is the control. A new variant adds
one row; the harness, parity and timing stay. The other rows:

- `ckpt`: the down projection in two launches. The prefix reduces K panels 0 to 19 of each
  tile and leaves the FP32 accumulator in the output (`glimmer_down_prefix`); the rest launch
  (`glimmer_down_rest`) continues from it. Tile tables come from `glimmer_down_plan(20, 32)`,
  uploaded once; the rig needs at least 32 eligible slots. It must match the control bit for bit.
- `ckpt-restart`: the negative control: the second launch starts its accumulation from zero and
  adds the prefix afterwards, so the sum is reassociated. It runs only through
  `--parity-negative`: down must differ (`down_wrong > 0`) while the half inputs match
  (`half_wrong == 0`), else exit 4. `--parity`, `--time` and `--all` refuse it.
- Under `-DGLIMMER_HINTS` (build the library **and** `replay` with the flag; `replay` has no hint
  arms otherwise): `hint2/4/6` (joint and down hinted), `hintj2/4/6` (joint only),
  `hintd2/4/6` (down only) and `ckpt2/4/6` (checkpointed down with hints).

Never run these on a card without the lead's GPU protocol.

Measured on the B70: every arm above is bit exact over the 51 FFNs, and `ckpt-restart` differs in
down as intended. None beats `joint`. Guard-valid run, 4 interleaved rounds, median span in ms and
median paired difference: joint 179.02, hint6 179.56 (+0.75), ckpt4 183.21 (+4.18). An earlier run
was cut by its time limit after 5 complete rounds, so take it as support only: hint2 +3.43,
hint4 +2.75, hint6 +0.70, ckpt +4.55, ckpt2 +4.13, ckpt4 +3.60, ckpt6 +4.49. The checkpoint costs
its time inside the two down launches, not between them (12 to 15 us of gap in the whole train).
`--shapes`, 3 rounds, ratio of hinted to control for 2, 4 and 6 panels: q 0.936, 0.936, 0.928
(faster in every round, 7 to 18 us of about 240 for 6 panels), o 0.998, 1.003, 1.007,
up 1.078, 1.004, 0.991, down 1.006, 1.012, 0.995, K/V 0.996, 1.000, 1.000. All bits equal.
Only the q shape (Q and the attention gate) has a hint worth trying in the model.

`check-isa.py --checkpoint` (add `--hints` for a hinted library) audits the checkpoint kernels
(and the hinted K/V ones) against the control: no send kind the control does not issue, no
declared scratch buffer, so a register spill in a split kernel is refused. The pinned five device
text hashes stay the control.

## Optional node trace and warm repeats (section 71)

Apply `trace.patch` after `graph.patch` in the same disposable checkout, for a
capture build only. It marks the head of the eager node loop and three points
in the attention path. The capture then also runs three empty-prefix PP512
batches after a context reset and compares each output row with the first.
Use `--warm` instead of `--events` in the offline check. It requires all six
batches, one oneDNN attention call per layer, projections that do not cross a
mark and charges that add up to the device span.

A mark is not free: the runtime may submit a marker command of about 3 us to
answer it. The checker prices it from the nodes that only view a tensor and
subtracts it in the role table. Never benchmark a build with this patch.

## Switches and hook counters (ur0k)

`switches.hpp` is the one parser of the overlay switches, used by `graph.patch`, `caller.hpp`
and the library. `GLIMMER_BEST=1` turns on every exact, faster hook: `GLIMMER_FA_TILE=128`,
`GLIMMER_MASK_ONCE=1`, `GLIMMER_NORM=1` and `GLIMMER_QHINT=1`. A single switch that is set wins,
so `GLIMMER_BEST=1 GLIMMER_QHINT=0` is BEST without the Q hint. A flag is on only for the text `1`.
FFN hints, checkpoints, 32 and 64-row tiles and K bounding are not in: slower or not exact (§72).

`GLIMMER_QHINT=1` runs the 6-panel weight hint (`glimmer_project_hint(..., 6, false, ...)`)
instead of `glimmer_project` for the q shape (k 6656, n 4096: Q and the attention gate), with
the same operands and one launch each. In the replay it took 0.928 of the control in 3 of 3
rounds, bits equal (p1vl). It needs the library built with `-DGLIMMER_HINTS`; without that the
backend logs a warning, keeps the control and the counter stays zero.

At exit the library prints the switches as parsed and one counter per hook:

```
GLIMMER switches best=1 fa_tile=128 mask_once=1 norm=1 qhint=1 hints_built=1
9IO2 norm=<fused norm kernels>            101 per 512-row batch when on
QHINT q=<hinted q-shape launches>         103 per 512-row batch when on
FATILE ops=<attention ops run in tiles>   52 per start-0 batch when on
MASKONCE staged=<masks staged> reused=<staged masks reused>
```

The hinted launches are already in `U5WR qg`: the hint replaces the control launch, it adds
none, so the logical counts (102 up/gate, 51 down, 103 Q/gate, 51 O per batch) hold in every
arm. `check-capture.py` refuses a hook that is on with a zero or short counter (for the mask: fewer
than two staged per batch, or not 25 reuses for each), a hook that is off with a nonzero one, the Q hint without a hinted library and a missing or doubled report
line. `python3 -B "$src/check-capture.py" --self-test` runs those rules on synthetic reports.

Build the library for the overlay with the hints and audit it:

```sh
TMPDIR="$D" icpx -std=c++17 -O3 -fp-model=precise -fPIC -shared -fsycl -DGLIMMER_HINTS \
    -fsycl-targets=spir64_gen -Xsycl-target-backend \
    '-device bmg-g31 -options "-ze-opt-enable-auto-large-GRF-mode"' \
    -Iggml/src/ggml-sycl "$src/glimmer-pp.cpp" -o "$D/libexperiment.so"
python3 -B "$src/check-isa.py" --hints "$D/libexperiment.so"   # five controls unchanged, hints audited
```

Capture and timing use the same library and the same overlay build. For timing, do not
apply `trace.patch`, do not define `GLIMMER_CAPTURE_EVENTS` and leave
`GGML_SYCL_FA_DISPATCH_DEBUG` and `GGML_SYCL_GRAPH_DIAG` unset.

## Qualification windows (ur0k)

`qualify.cpp` loads the model once and builds one context as llama-bench builds the pp512
test of `-p 512 -n 128 -b 512 -ub 512 -t 4 -fa on` (n_ctx 512, F16 K/V, a 4-thread pool).
Each window clears the memory, times PP512 (one ubatch), clears it again and times TG128 from
position 0, one synchronized step per token. Unlike llama-bench, TG runs in the same n_ctx 512
context instead of a second one of 128. The same fixed tokens feed every window. It prints every
window with a hash of its logits, windows 1 and 2 as first and 3 onward as settled, the settled
minimum and the minimum over all windows. Thresholds, unrounded: PP 512 / 173.153296875 ms =
2956.92 t/s; TG 0.8 x 608 GB/s / 14,916,685,472 bytes = 32.6078 t/s (§12, the self-test of
`scripts/glimmer-roofline.py`). A missed threshold is named and exits 0; any window whose hash
differs from window 1 exits 3; an error exits 2. One run is one observation of N windows in one
load, not repeated model launches.

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude -Iggml/include \
    "$src/qualify.cpp" -L"$B/bin" -Wl,-rpath-link,"$B/bin" \
    -lllama -lggml -lggml-base -ldl -o "$B/bin/qualify"
# lead only, inside the guard, with GLIMMER_R0NK=guarded and the arm's switches:
ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 300 "$B/bin/qualify" --guarded-b70 --windows 10
```

## Compressed-weight hints (9w2k, code shape only)

Build the diagnostic library with `-DGLIMMER_HINTS` and run `check-isa.py --hints`
(needs `iga64`). Six kernels ask for packed weights 2, 4 or 6 K256 panels early.
Workers 8 to 13, which issue no demand load at that point, each send one 48-byte
by 32-row strip, so no strip is requested twice by a group. The check requires
the five unchanged controls and, in each variant, exactly one block load to the
null register with every other send, DPAS and barrier count equal to its control.
The `project` template gained a parameter; the control device text did not change.
No speed has been measured. Section 36 lost time with *activation* prefetch.

## Int8 trial: Q4_K weights expanded to int8, one scale per 256 block (kmr2)

`int8-ffn.cpp` is an isolated kernel pair for the 51 FFNs of the replay: the same operands as the FP16 control
(512 rows, raw AOS Q4_K weights, joint K 6656 N 19968 with SwiGLU to half, down K 19968 N 6656). The activation is
quantised to int8 (one scale `d_a` per 256 columns, the Q8_K rule). Each Q4_K block of 256 weights of one output
column is expanded to int8 `n` with ONE scale `d_w`, so that `w ~ n * d_w`. A K256 block is then eight chained int8
dpas into one int32 accumulator, one conversion and one scaled add: `acc += float(P) * d_a * d_w`. There is no
per-group integer scale step and no minimum term (plan sections 75, 77). This replaces the 2sde kernels (a scale step
per K32 group plus an FP16 minimum dpas per two blocks), which measured 175 to 192 ms (plan section 76). It is not a
backend path and not in `libexperiment.so` (`check-isa.py` pins that library's five sections).

### Design, in one paragraph

32 threads per work-group own 512 rows (16 rows each, TM 2 x 8); a joint work-group covers 16 outputs of gate and up
(TJ 2), a down work-group 32. The weight expansion is shared through SLM, double-buffered with split barriers
(fence, signal, loads of the next steps, wait): in step m every thread expands a slice of block m+1 and stores it to
the other bank, then the 8-group dpas chain of block m reads the int8 B operand from SLM. The expansion is integer
only (round 2; round 1 went through float and measured 161 to 173 ms). Per block: `amax` is the largest `|w|`, taken
from the ends of each group's range (group scale times 0 and times 15, minus its minimum), so the 256 weights are not
scanned; `dw = amax / 127`; `s = 32512 * (1 / amax)`; per group the pair `a = rne(ds * s)`, `b = rne(128 - dm * s)` as
16-bit integers (`ds = d * sc`, `dm = dmin * mn`); and each weight is `n = int16(q * a + b) >> 8`, the high byte of a
16-bit wrapping multiply-add on the nibble `q`. That is three word instructions per 32 lanes, no float conversion, no
clamp (the exact value never leaves -32392 .. 32648); the error is 0.531 step at most (half a step plus 0.031 of
rounding in `a` and `b`). A block with `amax = 0` has `s = 0` and gives zeros, not NaN. The work is split in three
stages over a pipeline of steps (the lead's round-2 plan: one spare stage so that no thread does a long stage twice):
stage A (threads with `hi = 0`, step m+3) decodes the header of block m+3 (`ds`, `dm`, the group extremes) into a small
SLM meta bank; stage A2 (threads with `hi = 1`, step m+2) takes the block extreme, then `s`, `a`, `b` and `dw` and
publishes the pair as 16-bit words; stage B (all threads, step m+1) expands one nibble half of one payload quad from
the pair. Stage code runs after the dpas of the block are issued and before the first read of a chain result (the
systolic pipe drains meanwhile). Mode `reg` replaces every weight, header and SLM feed with registers (no loads, no
barriers; wrong results; timing only, the "no-loop-loads" upper bound). Mode `feed` runs the whole loop with the same
slab loads, activation loads, barriers and accumulation, with the expansion done once before it and no weight loads
inside it (wrong results; timing only). Mode `neg` adds 7 to one scale (block 0, group 3) in the expansion only: the
negative control of the accuracy check.

Round 3 (`ftxq`) adds arms for the stall (the model section below has the hypotheses and the predictions). `feed-nobar`
takes the barriers out of `feed`. `feed-32r` and `feed-32r-nobar` give a thread 32 rows (TM 4, 16 threads per
work-group) instead of 16. `feed-256` keeps 64 registers live through the feed loop so
that it compiles at the 256-GRF file of the full kernel. `noload`, `noexp` and `nostage` take, from the full kernel, the
weight and header loads, the expansion (the raw payload is stored), and the stage code (the loads stay and are folded
into one register chain). `early` signals the barrier behind the stage stores and the dpas issue instead of before the
loads; `32r` and `32r-early` are the full kernel with the 32-row thread. Only `int8`, `int8-early`, `int8-32r` and
`int8-32r-early` are exact: each is checked against the host reference and compared with the control like `int8`, and
the others are timing only.

### Instruction budget (written before any round-2 timing; measured on the device text)

`check-int8-isa.py` reads the GEN assembly of every Gemm variant and counts the hot loop (two K256 blocks = 64 int8
dpas, 128 for the wide `32r` arms; 256 GRF in full and neg, 128 in reg and feed; no scratch message in any variant). The static count
adds both `hi` paths of the stage code; a thread runs one of them. The dynamic bounds walk every branch path of the
loop in the device text of the joint kernel (`cfg2.py` in the logs of this round): fewest and most instructions a
thread can run per hot loop.

| variant | dpas | static ALU (joint / down) | dynamic ALU, fewest to most | send | sync |
|---|---|---|---|---|---|
| round 1 full (float expansion) | 64 | 585 | 585 (nearly branch free) | 70 | 51 |
| round 2 full, stages before the dpas | 64 | 645 / 613 | 317 to 506 | 88 | 55 to 57 |
| round 2 full, stages behind the dpas issue | 64 | 621 / 589 | 274 to 484 | 88 | 46 to 47 |
| feed (new arm) | 64 | 259 | 259 | 50 | 32 to 34 |
| reg (no loop loads) | 64 | 217 | 217 | 10 | 12 to 15 |

What the device text shows: the expansion compiled to 32-lane word instructions (shr, and, mad, shr, bfn per register
of the payload: no float and no byte round trip). The 32 dpas of a block issue in groups of four to five with a
`sync.nop` or an SLM send between the groups; the chain-result reads (the conversion and the scaled add, about 107
ALU per block) come after the last dpas and wait for the pipe to drain. In round 1 the stage code was in front of the
dpas, so the thread ran its ALU before and after the systolic work and never in its shadow; it is now between the
dpas and the result reads (round 2 text: the block of 32 dpas holds 32 ALU and the 107 of the epilogue are in one
block behind the stage code). Whether the hardware hides stage ALU there is what the `int8` against `int8-feed` arms
will say; the compiler does not interleave across the stage branches, so the overlap is only what the program order
gives.

### Model, corrected with the round 1 and round 2 measurements (and the round 3 arms)

Floor: a K16 int8 dpas of this shape is 4096 multiply-accumulates at 256 per clock = 16 cycles, so the hot loop is
1024 cycles of systolic work (the lead's unit: real cycles divided by about 4.4; a work-group's hot loop is 4096 real
cycles at the floor), 51 x 832 core-panels x 4096 cycles = 77.9 ms at 2231 MHz (62.1 ms at 2800 MHz); the quantisers
add about 3.5 ms.

The round 1 prediction (109 to 117 ms from 2.4 to 2.6 clocks per hidden ALU instruction) and the round 2 prediction
(a line of 0.19 ms per ALU instruction of the hot loop, 115 to 148 ms) were both refuted. The line fitted two points
and was the model of record for one round; the round 2 measurement broke it: `int8` went from 585 ALU to 400 to 484
dynamic ALU and from 161 to 173 ms to 159 to 172 ms, no change. Two different expansion codes (the float one and the
integer one, 585 against 621 static ALU) cost the same cycles, so the expansion ALU is not what limits the loop. The
measured points, in the lead's cycles per hot loop (floor 1024) and ms for the 51 FFNs:

| arm | hot-loop ALU | send | sync | cycles | ms |
|---|---|---|---|---|---|
| exact joint (FP16 control) | 1009 | | | 2352 to 2362 | 178.9 to 180.1 |
| int8, round 1 (float expansion) | 585 | 70 | 51 | 2193 to 2229 | 161 to 173 |
| int8, round 2 (integer expansion) | 621 | 88 | 46 | 2202 to 2238 | 158.6 to 171.7 |
| int8-feed (loop with the SLM feed, barriers, activation loads; expansion done once) | 259 | 50 | 32 to 34 | 1609 to 1620 | 114.0 to 129.8 |
| int8-reg (no loop loads, no barriers) | 217 | 10 | 12 to 15 | 1155 | 93.8 to 99.9 |

Two gaps follow, and neither is ALU:

- feed minus reg, about 455 cycles: the shared-memory reads of the B operand and the activation, and the barriers (42
  more ALU instructions would be 40 to 80 cycles at one to two clocks each);
- full minus feed, about 610 cycles: the producer side, which is the stage code, the weight and header loads and the
  pay/hdr hand-over (about 360 ALU more, and again two thirds of the gap are not instructions).

A consistent reading is that the loop is limited by what the threads of a core wait for, not by what they execute.
Round 3 (`ftxq`) tests three hypotheses with one build each, written down before any measurement:

- **A, shared-memory (SLM/L1) bandwidth.** At the current shape a work-group reads, per hot loop, the B operand of two
  K256 blocks for 32 threads and the activation fragments: 768 KiB per work-group hot loop. At 128 B per clock
  per core that bounds the loop at about 1536 units, just under the measured feed
  arm (1609 to 1620): the feed arm alone would be explained by SLM bandwidth, with nothing left for barriers. A
  thread that owns 32 rows and two column fragments (TM 4, TJ 2; 16 threads per work-group, `32r`) reads each B fragment once for four row tiles instead of two: 512 KiB per hot loop, bound exactly
  1024, the floor, if 128 B per clock is the limit. This is the change of tile shape the screen asks for;
  `int8-32r` is the full kernel with it.
- **B, barrier lockstep.** All 32 threads wait for the slowest one at one split barrier per K256 block, and the signal
  issues after the stage stores, so the wait is exposed. `int8-feed-nobar` removes fence, signal and wait from the feed
  arm (a shared-memory-only fence stays, so that the compiler does not hoist the reads of a pair of blocks and spill;
  the version without it spilled 7 to 12 KiB). `int8-early` and `int8-32r-early` move the signal to behind the stages
  and the dpas issue, which is the best a real kernel can do.
- **C, weight-load timing.** The pay and header loads are issued between signal and wait and consumed two steps later;
  if they are late the stage waits. `int8-noload` keeps the stages but takes the loads out (wrong results; timing only),
  `int8-noexp` stores the raw payload instead of the expansion, `int8-nostage` removes the stages and keeps the loads.

An occupancy confound sits under the feed arm. `check-spill.py` shows grf_count 128 for `reg` and `feed` (the compiler's
auto-large-GRF mode picked the small file: two work-groups per core) and 256 for `full` and `neg` (one work-group per
core), so `feed minus reg` includes the overlap of two groups' barrier waits that the full kernel does not have, and
`full minus feed` includes the loss of it. The `grf_size<256>` property does not force 256; `int8-feed-256` therefore
keeps 64 GRF (a `simd<U, 1024>` loaded from SLM before the loop and folded into the accumulator after it) alive across
the feed loop: it compiles at 256 GRF with no scratch, as the full kernel does. If it rises toward `int8`, occupancy
and barrier bubbles explain the gap and the producer side is not the real cost. `32r` at 256 GRF puts
two work-groups of 16 threads on a core, the same 32 threads as one narrow group.

The static counts of the new variants (hot loop; `check-int8-isa.py`; joint / down where they differ):

| arm | dpas | static ALU | send | sync |
|---|---|---|---|---|
| int8 (full) | 64 | 648 / 616 | 88 | 43 to 47 |
| int8-feed | 64 | 259 | 50 | 32 to 34 |
| int8-feed-nobar | 64 | 255 | 48 | 30 to 32 |
| int8-feed-256 | 64 | 258 | 50 | 36 to 38 |
| int8-feed-32r | 128 | 458 | 58 | 36 to 43 |
| int8-feed-32r-nobar | 128 | 454 | 56 | 34 to 41 |
| int8-noload | 64 | 603 / 567 | 84 | 46 to 47 |
| int8-noexp | 64 | 520 / 488 | 80 | 47 to 50 |
| int8-nostage | 64 | 356 / 324 | 54 | 37 to 41 |
| int8-early | 64 | 648 / 616 | 88 | 45 to 47 |
| int8-32r | 128 | 837 / 775 | 96 | 57 to 62 |
| int8-32r-early | 128 | 837 / 775 | 96 | 58 to 63 |

`int8` (MODE_FULL) now has 27 more static ALU than the round 2 kernel (648 against 621): the block now loads the
activation through two 2D payloads shared with the wide arms and the roles are decoded for both shapes; the extra
instructions were not isolated. It is the same algorithm; read round 3 timing against a re-run of round 2's `int8` in the same interleave, not against the
158.6 to 171.7 ms.

Predictions for round 3, in the lead's cycles per hot loop (floor 1024), written before the lead measures:

| arm | prediction | what a result means |
|---|---|---|
| `int8-feed-nobar` | 1350 to 1600 | A fall of 100 to 250 from feed (1609 to 1620): barrier lockstep (B) is part of the gap; no fall: B is not the cause |
| `int8-feed-32r` | 1050 to 1500 | Near 1100: the B operand traffic was the cost (A); near 1600: SLM bandwidth is not the limit |
| `int8-feed-32r-nobar` | 1030 to 1400 | The reachable floor of this feed shape |
| `int8-feed-256` | 1610 to 2000 | A rise toward full (2200): the feed gap was occupancy and the full kernel's cost is not the producer |
| `int8-noload` | close to full, 2100 to 2200 | Close to full: the weight loads are not late (C is wrong) |
| `int8-noexp` | close to full, 2050 to 2200 | Close to full: the expansion is not the cost, as the two earlier expansion codes showed |
| `int8-nostage` | between feed and full, 1700 to 1950 | Where full minus feed goes when the stages are off |
| `int8-early` | 2000 to 2200 | A small gain (the signal hides behind the dpas) |
| `int8-32r` | 1700 to 2000 | A large part of A, if A is the cause |
| `int8-32r-early` | 1450 to 1700 | The 110 ms screen is about 1450 at 2231 MHz; this is the arm that targets it |

These are guesses with a stated spread, not the model: the first model was a line through two points and failed at the
first point it was not fitted to, so the readings that decide the next step are the differences (feed against
feed-nobar, feed-32r against feed, feed-256 against feed, full against nostage), not the predicted levels.

### One scale per 32 columns (the second arm the lead offered): left out

Plan section 75 measured the whole-FFN quality: one scale per 256 gives mean KL 0.0011 and 98.2 % same top token, one
scale per 32 gives 0.0003 and 99.2 %. With one scale per 32 the int32 accumulation across groups is no longer
possible (each group result needs its own conversion and multiply), about 31 ALU per int8 dpas, so it does not fit
the 110 ms screen in any scenario above; the arm is not built.

### Building and running

```sh
src=tools/sycl-kernel-bench/kernels/glimmer-pp
source /opt/intel/oneapi/setvars.sh --force
# host reference check (no device): the weight rule on extreme and random blocks, the reference against ggml's own
# Q4_K x Q8_K dot, the device emulation and the wrong-scale control; needs a built libggml-base.so (BIN) and two ggml
# sources compiled as plain C
mkdir -p "$D/q"
cc -O2 -std=gnu11 -c ggml/src/ggml-cpu/quants.c -Iggml/src -Iggml/include -Iggml/src/ggml-cpu -o "$D/q/quants.o"
cc -O2 -std=gnu11 -c ggml/src/ggml-quants.c -Iggml/src -Iggml/include -o "$D/q/ggml-quants.o"
g++ -std=c++17 -O2 -Wall -I"$src" "$src/int8-ref-check.cpp" "$D/q/quants.o" "$D/q/ggml-quants.o" \
    -L"$BIN" -lggml-base -Wl,-rpath,"$BIN" -o "$D/int8-ref-check" && "$D/int8-ref-check"
# the kernel library, same flags as libexperiment.so
TMPDIR="$D" icpx -std=c++17 -O3 -fp-model=precise -fPIC -shared -fsycl -fsycl-targets=spir64_gen \
    -Xsycl-target-backend '-device bmg-g31 -options "-ze-opt-enable-auto-large-GRF-mode"' \
    -Iggml/src/ggml-sycl -I"$src" "$src/int8-ffn.cpp" -o "$D/libint8ffn.so"
python3 "$src/check-spill.py" "$D/libint8ffn.so" 'int8|Gemm|Quantize'   # 256 GRF (128 reg, feed, feed-nobar), no scratch
python3 "$src/check-int8-isa.py" "$D/libint8ffn.so"                      # the table above, 0 spill messages
# replay is linked with both libraries
TMPDIR="$D" icpx -std=c++17 -O3 -fsycl -Iggml/src/ggml-sycl -I"$src" "$src/replay.cpp" \
    "$D/libexperiment.so" "$D/libint8ffn.so" -Wl,-rpath,"$D" -o "$D/replay"
"$D/replay" --int8-weights "$M"   # host only (CPU read of the GGUF): the weight rule on the real Q4_K weights
```

`check-int8-isa.py` needs pyelftools and the Intel GPU disassembler (`iga64`) from the oneAPI environment.

Host-side results of this session (no device): `int8-ref-check` passes (309,072 blocks of the weight rule, `n` within
-127..127, worst `|n * d_w - w|` 0.5311 steps against the 0.55 rule; ggml cross-check worst 0.546 of its tolerance;
device emulation worst 0.090 of its bound; the wrong-scale control leaves the fp32 noise of the emulation in 391 of 400
trials, and the exact-value bound in none).
`replay --int8-weights` on `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (layers 0, 25, 50; up, gate, down; 519,168 blocks
each) passes: no `n` out of range, no non-finite value, no block further than 0.55 steps from the Q4_K weight (worst
0.5273; zero blocks: none; up to 63,748 blocks per tensor carry an element whose result may flip with the device's
last-bit rounding of `a` or `b`, which the emulation budget includes), and 96 sampled dot products per tensor stay
within 0.082 of the rounding bound. `replay --self-test` passes.

`replay --int8 F M [--rounds n]` (device mode, the lead's GPU protocol; default 3 rounds) runs these phases in
order; a failed check sets the exit code and the later phases still run, except that a control parity failure ends
the run:

1. Control parity: the FP16 train on the 51 FFNs must still equal the fixture bit for bit (exit 3 if not).
2. Quantiser check on layers 0, 25 and 50, both shapes (the norm output K 6656 and the captured SwiGLU K 19968): the
   device `q` and `d` against the host Q8_K rule. Ties of `rne` that fall on the other side are counted
   (`tie_flips`) and are not errors; any other difference is.
3. Joint and down against the host reference (`int8-ref.hpp`) on the same three layers, at a sampled grid plus the
   edge and spot columns. Each sample has two budgets: the bound of the reference with exact arithmetic (plus the
   weight rounding to `n * d_w`, the float accumulation per block, the half result and 2^-18 for the fast exp2 and
   reciprocal of SwiGLU) and the emulation one (the reference that rounds the way the kernel does). `MODE_NEG` is the
   negative control: every sample where the emulated wrong scale moves the value by more than four emulation budgets
   must leave the emulation budget on the device (at least 20 such samples are required); otherwise exit 3. The
   difference from the FP16 control on the same layer is printed as relative L2 and max |diff|.
4. Timing, interleaved, `rounds` rounds of all arms in an alternating (forward, then reverse) order: `joint` (the
   FP16 control, 2 events per FFN), `int8` (4 events per FFN: quantiser, joint, quantiser, down), `int8-feed` (the
   whole loop with the expansion done once before it: it prices the SLM feed and the barriers), `int8-reg` (the
   no-loop-loads arm) and the round 3 arms (`int8-feed-nobar`, `-feed-32r`, `-feed-32r-nobar`, `-feed-256`, `-noload`,
   `-noexp`, `-nostage`, `-early`, `-32r`, `-32r-early`); only `int8`, `-early`, `-32r` and `-32r-early` give right
   results and are compared with the control, the others are wrong by construction. `GLIMMER_I8_ARMS=a,b,...` (the
   row names as printed, for example `GLIMMER_I8_ARMS=int8-feed,int8-feed-nobar,int8-feed-32r`) keeps only those rows; `joint` and
   `int8` stay in as the control and the anchor, and an unknown name is refused. The train verdict is the replay's own (gaps and inner
   time under 5 %, quantiser events at least 2 us, GEMM events at least 0.5 ms). After every `int8` train the
   whole-FFN output of all 51 layers is compared with the control (`half_rel_l2`, `down_rel_l2` on every row; sanity
   limits 0.05 for the SwiGLU half and 0.10 for the down output, exit 3 above them or on a non-finite value).

Exit codes as the replay above: 0 pass, 1 refused, 2 error, 3 mismatch (or a control parity, quantiser, sanity limit
or negative control failure), 77 fixture or GGUF missing. The device path has not run.

GPU run list (lead, one run, no repeat; GPU run time not measured; the estimate is a few minutes, dominated by loading the fixture and the 51
layers of weights, since the trains themselves are well under a second each):

```sh
GLIMMER_R0NK=guarded GLIMMER_FREQ_DIR=<dir> ONEAPI_DEVICE_SELECTOR=level_zero:0 "$D/replay" --int8 "$F" "$M" --rounds 3
# the stall arms alone (the rest of the phases still run; fewer rows, a shorter timing phase)
GLIMMER_I8_ARMS=int8-feed,int8-reg,int8-feed-nobar,int8-feed-32r,int8-feed-32r-nobar,int8-feed-256,int8-noload,int8-noexp,int8-nostage,int8-early,int8-32r,int8-32r-early \
GLIMMER_R0NK=guarded GLIMMER_FREQ_DIR=<dir> ONEAPI_DEVICE_SELECTOR=level_zero:0 "$D/replay" --int8 "$F" "$M" --rounds 3
```

### Open follow-ups

Round 3 changes the tile shape (`32r`), the barrier placement (`early`) and prices the pieces (see the model above). If
`32r-early` reaches the screen, the next step is to make it the default and re-check the accuracy gates on it; if
`feed-256` rises to `int8`, the feed arm was an occupancy artefact and the producer side is the real cost.

Round 2 took the byte conversions out (the 286 movs of round 1) and moved half of the expansion's second stage to a
spare stage. If `int8` minus `int8-feed` is still the large part: interleave the stage slices between the dpas groups
in the source (the stage branches keep the compiler from doing it); expand once per work-group pair instead of per
thread slice; 4-bit dense systolic (u4/s4 dpas) would halve the weight feed. A 7-bit activation variant was rejected
for accuracy.
