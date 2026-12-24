# Muse Glimmer 1.5 30B: five SYCL optimization tracks

**Execution update · llama.cpp-2xxj.** See [results and four-cell decision](2026-12-19-muse-glimmer-sycl.md#11-integration-decision-b7km). Tests and checked Q8 conversion helpers landed. No runtime optimization cleared promotion; the full head reservation remains required. The gate templates below record the original plan, not a list of passing tests.

**Original plan · 2026-12-19 · llama.cpp-t09w.** Goal: improve useful prompt and decode speed on B70 and B50 without losing output coverage, correctness, or fit. Anchors refer to `305d88e2e5`; re-resolve symbols on the execution base. **E** = [profile and prior experiments](2026-12-19-muse-glimmer-sycl.md), especially §6 (`llama.cpp-yqhs`, measurements at `e8bc4b5a6c`). **S** = `ggml/src/ggml-sycl`. PP512 = processing 512 input tokens; TG128 = generating 128 tokens.

## Recommendation and alternatives

Start with **T and H**, not a new GPU kernel. Use C as an independent host control. Let the P and D feasibility checks stop work early. These are graph-off diagnostics, not predicted graph-on rates:

| Track | Evidence | Decision to make |
|---|---|---|
| T · separate thread widths | B70 Q8 4→16 workers: PP 59.47→128.28, TG 7.70→6.45 tokens/s. B50 Q8 PP 10.50→24.85, TG 2.10→1.88. | Can one CLI process keep the faster prompt and faster decode? B50 Q4 TG went the other way; no common preset assumed. |
| H · bounded Q8 output | 45/52 blocks on B70, 13/52 on B50. Full FP16 head 2,565.1 MiB; ordinary largest observed conversion 253.5 MiB. | Can the planner place additional blocks while supporting **every** output request? |
| C · CPU Q8 batch | B50 Q8: 39 CPU blocks, 20.119 of 20.601 s PP in CPU graphs. tinyBLAS accounts for ~76% of sampled CPU work, not 76% of wall. | Can a different **measured** kernel or packing policy lower wall time after worker tuning? |
| P · Q4 prompt overlap | Resident B70: 208.8 ms conversion out of ~533 ms PP, 172.2 ms in FFN weights. | Can conversion of the next immutable weight overlap the current GEMM within one extra slot? |
| D · Q4 down reduction | B70 FFN matvecs account for 65.7% of TG wall, but down is only a subset. Equal-byte down vs gate/up: 260 vs 301 GB/s. | Can cooperation **within** a row reduce the long reduction enough to matter? |

**Alternatives.** A settings-only release is the lowest-risk fallback; it cannot reduce CPU layers. The recommended staged approach isolates wins and preserves general fallback. A global change to dispatch or packing would make attribution and rollback difficult: prior Q4 MMQ spent 4,868 vs 533 ms on PP and row packing failed its TG gate. Do not revive those changes, enable the broken old PP pipeline, tune attention first, drop the full-head reservation on the strength of a chat trace, or change quantization, model graph, KV semantics, driver headroom or system settings. No public API, format or data migration.

## Architecture and invariants

- **T / C.** Use existing CLI controls; `llama-bench` sets both widths alike. Keep prompts byte-identical and record token counts after templating, actual pool widths, masks and CPU participation. Compare 4/16 against 16/16 for PP and 4/4 for TG, plus 8/8 on verified P cores. Require mixed PP and TG each within 5% of the corresponding faster control and better combined time than fixed widths for the declared prompt/decode mix; otherwise publish the tradeoff. Use a matched longer prompt ending in the same arithmetic question; short chat alone is correctness, not PP512. Reuse E §6 split timing in a diagnostic tree only. CPU spans are synchronous; split preparation includes waits. No summing host and device durations. C compares separate builds with `GGML_LLAMAFILE` and `GGML_CPU_REPACK` varied individually; do not mistake a compiled option for a selected route.
- **H.** First trace the actual output weight, not an attention output or a guessed name. Use the existing role classifier and resolved layout; require a whole, supported, single-device weight and proven executor coverage. A hybrid model can still have an unsplit GPU head. CPU-only, split, tied, strided, overridden precision, unsupported build/layout, missing owner or unproven capture path retains the existing plan and route. For a certified weight, tile **vocabulary rows**, not tokens or K. At K=6656 and N=202048, 12 × 16384 plus 5440 rows cover the head. For row r and tile length t use checked 2Kt bytes, full source plane offsets, output base + r floats and the caller's full leading dimension. No new full result buffer. Keep activations live across the ordered GEMMs. Prove full vs tiled under the old budget **before** H4. H4 must bind the eligibility promise for the entire plan lifetime: a runtime-only test cannot justify a smaller load-time reserve. If an ordinary legal request might need the old full path, keep its full reserve. Never execute it with tile capacity. Preflight all descriptors; unexpected plan violations fail by name before submission. A late execution failure fails the graph, not a partial retry.
- **H accounting.** Change only the eligible weight term, then use existing maximum, pair, owner merge, alignment, ubatch, hold and spill logic. Do not subtract the theoretical saving from a budget. The observed 803.5/1221.1 MiB shared protections are **not** additive windfalls. Check both planner passes, graph-entry demand, actual capacity and competing contexts. Compare predicted vs actual before accepting an extra block. No dependence on knowing future output count.
- **P.** Only immutable, resolved, contiguous Q4_K AOS FFN weights on the proven legacy oneDNN PP path. Keep the old `GGML_SYCL_PP_PIPELINE` off (E §4; S/ggml-sycl.cpp:2585,2609,86271). Use the ordinary planned src0 slot on the in-order compute queue and at most one extra planned slot for lookahead. A safe first schedule overlaps alternating pairs: convert A normally, submit B to the side queue while GEMM A runs, consume B on compute, repeat. Never let the side queue overwrite the ordinary slot. For the extra slot: source-ready **and** last-reader completion → conversion → dependent GEMM → next reuse. Query-only, no-submit and cancellation are distinct from a completed reader. Keep leases through the last actual event, including discarded speculative conversions. Key by context/device, graph generation, node, owner, layout, range and shape; do not match by address alone. On mismatch or cancellation retire asynchronously and use normal independent scratch. No wait, unsignalled reuse, raw USM, per-op whole-weight pool copy or persistent FP16 replica. Decline during capture/replay unless explicitly proven; never force graphs off for speed. If the ordinary slot cannot safely coexist with one extra slot, stop.
- **D.** Keep the Q8 low-row rule unchanged; 6656 rows already supply parallelism. Compare a two-subgroup reduction over disjoint lane steps against the existing four-accumulator AOS dot. For scale only, E §3 measured 235.46 ms down over 16 tokens. At ~62 ms/token that is f≈0.24, not 0.657. Raising bandwidth from 260 to 301 GB/s alone implies only ~3.4% end-to-end at that fraction; 10% would need ~1.6× down speed. These are cross-run estimates. D0 must replace them with same-run data. Preserve fused residual indexing, partial slices and fallback. No model-name dispatch.

## Dependency graph and file ownership

Y = closed `llama.cpp-yqhs`. Arrows are prerequisites; exact IDs and gates follow. F collects **decisions**, not five mandatory features.

```text
Y → T0 → T1 ────────────────────────────────────────┐
Y → H0 → H1 → H2 → H3 → H4 → H5 (+T1) ─────────────┤
Y → C0 → C1 (+T1) → C2 → C3 ───────────────────────┤→ F
Y → P0 → {P1, P2} → P3 → P4 ───────────────────────┤
Y → D0 → D1 → D2 → D3 ─────────────────────────────┘
```

22 execution IDs: 16 mechanical (73%), 2 bounded and 4 hardest. Start T0/H0; C0, P0 and D0 are independently ready. Each track owns its named sections only. Separate worktrees for conflicting experiments; the lead serializes edits to shared files at integration: C0 then H3 then D2 in `tests/test-backend-ops.cpp`; H then P in the planner, conversion, GEMM and dispatch files. Rebase and recheck overlapping hunks, never wholesale replace. E is append-only via the lead after evidence review; workers can return results on their own ticket. F owns final docs and the combined decision, not speculative code.

After authorization, claim the existing ID. Use `codescout scratch new worktree --task <id> --owner <name> --branch <branch>` and separate scratch build/log/tmp directories. Avoid three concurrent cold builds. Implementer records RED, minimal change and GREEN; independent tester inspects the diff, runs host checks, challenges controls and hands device cases to the lead. Review H layout/plan agreement, P lifetime and D barriers independently. A negative spike is a valid result: close dependent experiments explicitly as not pursued with the evidence, not as passed. Keep fixes and retries on the same ID. If a prerequisite is inconclusive, keep the branch blocked. Commit compact evidence before removing scratch with `codescout scratch remove <path>`.

## Verification contract and gate shell

**Future execution only.** Commands below are individual gate templates, **not** a suite or a loop. A gate is necessary, not sufficient: require its unit's witnesses and acceptance checks. Reuse an existing valid result for the same binary, inputs and settings; never repeat a GPU model test. Use separate workloads for diagnostics and qualification. No unattended GPU work. Select a unique A per command and preserve stdout, stderr and guard verdict separately. Only the lead runs a GPU command, any model load, `test-backend-ops` (even CPU) or ctest. Before dispatch changes are committed, run the guarded Mistral completion and timed GPT-OSS chat gates per [CLAUDE.md](../../CLAUDE.md) and [canonical runner](../../scripts/sycl-canonical-gates.sh) on B50. The runner supplies timeouts, not the global lock or bench guard. Wrap one named gate at a time, e.g. `guard bash scripts/sycl-canonical-gates.sh --build-dir "$B" --gate mistral --selector level_zero:1`. Verify B70 Mistral and current [performance guardrails](../backend/sycl-perf-baselines.md) before promotion.

Set B, L and TMPDIR to absolute isolated build, log and temp paths. For shared builds take BUILD.lock. Source oneAPI and verify SYCL cache and linked libraries after configuring. Build only needed targets. Before each device invocation: check `uptime`, `pgrep -af 'codescout|ninja|icpx|ffmpeg'`, driver, faults, free VRAM and selector mapping. Export ONEAPI_DEVICE_SELECTOR=level_zero:0 (B70) **or** level_zero:1 (B50) after verification. Take global `/Apps/llama.cpp/GPU.lock` via `scripts/sycl-lock.sh`; require GPU host backing <30 GiB after acquisition, escalate after ten minutes. Monitor with `scripts/sycl-host-backing.sh`, abort above ~100 GiB, sample again five seconds after exit and release the lock. Stop on guard refusal, fault, reset, invalid timestamps for the measured operations, empty results, unexpected backend or skip. Only exit 0, VALID and complete case counts qualify. Follow CLAUDE.md after any forced stop.

Use E’s pinned GGUFs in /models, F = full model path, A = unique arm name, REF = matched capture stem. Use default headroom, no layer override, default graph policy, flash attention on and identical power/placement unless placement itself is the variable. Do not copy E’s earlier 3072 MiB override. MASK and BMASK are topology-verified hex masks. PROMPT is fixed across arms. Use the E correctness question ("What is 17 plus 25? Reply with just the decimal number.") and require final `to=user` payload `42`, not a match inside reasoning. For wall measurements use a matched tokenized prompt, not the short question. Set W to the fixed benchmark width (4 for resident Q4, 8 or 16 for CPU comparisons). For mixed-width E2E use `chat`, not `bench`.

```bash
source /opt/intel/oneapi/setvars.sh --force
./scripts/sycl-build.sh -B "$B" llama-cli llama-completion llama-bench llama-perplexity \
    test-arg-parser test-backend-ops test-zone-sizing test-mmvq-launch-geometry
guard() { bash scripts/bench-guard.sh --max-wait 30 --budget 900 --log "$L/$A.guard" -- "$@"; }
zone() { "$B/bin/test-zone-sizing"; }
owners() {
    python3 tests/test-sycl-f16-arm-owner-source.py --self-test &&
    python3 tests/test-sycl-dequant-f16-aos-plan-source.py --self-test
}
scale() {
    c++ -std=c++17 -Iggml/src tests/test-sycl-q8-scale-plane-index.cpp -o "$TMPDIR/scale" &&
    "$TMPDIR/scale"
}
gemm() { /usr/bin/python3 -m pytest -q tests/test-sycl-kernel-profiler-source-gemm.py; }
geometry() {
    "$B/bin/test-mmvq-launch-geometry" &&
    python3 tests/test-sycl-mmvq-launch-geometry-contract.py --self-test &&
    /usr/bin/python3 -m pytest -q tests/test-sycl-kernel-profiler-source-mmvq.py
}
chat() {
    guard "$B/bin/llama-cli" -m "$F" -c 4096 -b 512 -ub 512 -fa on -v \
        -t "$1" -tb "$2" -C "$MASK" -Cb "$BMASK" --cpu-strict 1 --cpu-strict-batch 1 \
        -st --simple-io --no-display-prompt --chat-template-kwargs '{"reasoning_effort":"low"}' \
        --reasoning-format none -p "$PROMPT" -n 128 --seed 42 --temp 0
}
bench() {
    guard "$B/bin/llama-bench" -m "$F" -p 512 -n 128 -b 512 -ub 512 \
        -t "$W" -C "$MASK" --cpu-strict 1 -fa on -r 1 -o jsonl -v
}
capture() {
    guard python3 scripts/sycl-logit-oracle.py capture --perplexity-bin "$B/bin/llama-perplexity" \
        --model "$F" --device "$ONEAPI_DEVICE_SELECTOR" --out "$L/$A.json" --kld-out "$L/$A.kld"
}
compare() {
    python3 scripts/sycl-logit-oracle.py compare "$L/$REF.json" "$L/$A.json" --tol 0 &&
    cmp "$L/$REF.kld" "$L/$A.kld"
}
cpu() {
    GGML_TEST_GLIMMER_MATMUL=1 GGML_TEST_GLIMMER_CPU_THREADS="$W" GGML_TEST_SEED=42 \
        A="$A-$1" guard "$B/bin/test-backend-ops" "$1" -b CPU -o MUL_MAT -j 1 \
        -p 'type_a=q8_0,type_b=f32,m=(19968|6656|4096|256),n=512,k=(6656|19968|4096),'
}
head_case() {
    GGML_TEST_GLIMMER_HEAD=1 GGML_TEST_SEED=42 guard "$B/bin/test-backend-ops" test \
        -b SYCL0 -o MUL_MAT -p 'type_a=q8_0,type_b=f32,m=202048,n=(17|64),k=6656,' -j 1
}
down() {
    GGML_TEST_GLIMMER_DOWN=1 GGML_TEST_SEED=42 guard "$B/bin/test-backend-ops" test \
        -b SYCL0 -o MUL_MAT,MUL_MAT_ADD -p 'type_a=q4_K,.*m=(6656|6653),n=1,k=19968,' -j 1
}
```

The three new test variables above are **proposed test contracts** for C0, H3 and D2, not existing production flags. Run head cases only with verified memory room, one case at a time if needed, never in the default sweep. Check test counts, effective widths, layout, real submits and variant names, not just status. Host scale/index and source tests cannot replace device comparisons. For P0 and D0 use `bench` only for the matched model witness if the model-free spike merits it. For queue diagnostics use E §6 raw profiling settings in a separate subshell. Measure device interval intersection, not overlapping host submits. Verify graph record/replay counts, changed inputs and stable bindings; graph enabled is not proof of replay.

**Numerics.** Freeze seed 42, inputs, build flags and thresholds before measuring. Require bitwise parity for schedule-only changes with identical placement. H3 compares the complete raw product (including low-ranked vocabulary entries, first/last tiles and intervening rows) against untiled on the same route. A nonzero difference requires separate arithmetic qualification, not a relaxed scheduling test. The oracle's default 64-token capture compares top eight; `cmp` also checks all **quantized scored** entries and headers, not every raw logit. H5 needs both proofs. Compare placements separately from tiling: moving CPU layers may change arithmetic. For a declared arithmetic change require finite outputs, existing op NMSE limits, exact greedy tokens and predeclared elementwise checks on the same quantized inputs (initial candidate vs baseline bound `abs(delta) <= 1e-2 + 1e-4*abs(ref)`); investigate outliers, never widen after seeing results. Use an independent scalar or reference backend and an intentional corrupt-tail control. For changed placement report full-row deviations against the reference separately; do not label failed exact parity as a pass. Include PP tail, decode, graph on/off, multi-output, and prompts spanning positions 2047–2049 around the sliding window. Verify default context as well as explicit 4096; never shorten a failing workload to claim fit.

**Promotion.** For each branch retain the immediate pre-change revision, matched candidate, actual route, guard verdict, power/throttle, host load, selector, flags, placement, output and timing distributions. Interleave distinct matched workloads and report uncertainty. Do not repeat GPU loads for variance. Require independent corroboration across distinct valid workloads, at least 10% targeted end-to-end gain outside spread for kernel promotion, no repeatable other-phase or control loss and no canonical regression. For H require the additional residency and wall checks in H5; T is advice only. If evidence cannot establish those conditions, retain defaults, publish the negative or inconclusive result and do not revise baselines. Any opt-in must be disabled by default, documented with owner, accounting, incompatibilities and rollback. No permanent tuning flag is required: prefer paired isolated builds. F's four cells are B70/B50 × Q4/Q8; show isolated and combined outcomes or a reason no candidate survived.

## Execution briefs

All IDs are in the llama.cpp tracker. **After** uses the graph labels above. Files are ownership boundaries or read-only anchors for experiments; the listed gate functions are defined above. See the architecture contract for each track's mandatory failure cases.

### T0 · llama.cpp-ocdd — Pin independent decode and batch arguments

**Tier: mechanical** · **After:** Y

- **Scope:** `tests/test-arg-parser.cpp:291`; `common/arg.cpp:1522,1533,1588,1608`
- **RED:** The existing assertion checks only -t. Add a fresh-params case that fails if -tb overwrites decode or either affinity mask/strict flag leaks.
- **Acceptance:** Parse 4/16 and distinct masks, reverse order and omitted batch controls. Preserve inherited defaults. No new CLI flag. Confirm assertions actually run. Test independent -t/-tb and batch mask retention; leave post-parse normalization to T1.
- **Gate:** `guard "$B/bin/test-arg-parser"`

### T1 · llama.cpp-f2a1 — Glimmer hybrid: qualify separate PP and decode thread/affinity settings

**Tier: mechanical** · **After:** T0

- **Scope:** `common/arg.cpp:1533`; `tools/llama-bench/llama-bench.cpp:2190,2220`; `E:193`
- **RED:** No combined-width observation exists; both bench phases set the same two widths. Reject bench output as proof of mixed widths.
- **Acceptance:** Lead: graph-on CLI on B70/B50 Q8 and B50 Q4, fixed 4/4 and 16/16, mixed 4/16 and eight verified P-core control. Match prompts, masks, placement and host load; witness effective widths and CPU split p50/p95, time to first token, PP and TG. Require exact final recipient. Publish per-cell recommendation or inconclusive, never a global default.
- **Gate:** `chat 4 16`

### H0 · llama.cpp-yqw6 — Spike: trace Q8 head callers and tile eligibility

**Tier: mechanical** · **After:** Y

- **Scope:** `S/ggml-sycl.cpp:64101,64455,86223,126547`; `S/unified-cache.cpp:37663`; `S/gemm.hpp:419`; `E:193`
- **RED:** A last-token MMVQ trace proves nothing about multi-output routes or the loaded head layout. Fail the coverage table on unknown consumers.
- **Acceptance:** Lead: identify actual pointer layout, row range, ldc, alignment, graph and owner for chat, multi-output/all logits, embedding or head bypass, mixed CPU/GPU, split and tied controls. Map each reachable path to tiled or full before load; record query-only versus execute and tail descriptor support. Unknown means full, not an assumed SOA head. Keep a route/owner matrix as a tracker attachment or in E.
- **Gate:** `capture`

### H1 · llama.cpp-o56h — Define checked head tile bounds and demand fixtures

**Tier: mechanical** · **After:** H0

- **Scope:** `S/zone-sizing.hpp:462`; `S/zone-sizing.cpp:663,850`; `S/tests/test-zone-sizing.cpp:2797`
- **RED:** Add RED bounds cases for partial last tile, overflow and a non-head maximum larger than one tile. Keep the original full-reserve fixture.
- **Acceptance:** Implement pure checked arithmetic only: 16,384-row cap, 208 MiB per full tile, 5,440-row tail; 253.5 MiB non-head floor in this inventory. Check 0, 1, cap±1, odd rows, invalid K, mixed owners and unsupported routes. No production decrease.
- **Gate:** `zone`

### H2 · llama.cpp-6y23 — Convert Q8 head row windows without shifting scale planes

**Tier: hardest** · **After:** H1

- **Scope:** `S/convert.cpp:1180,1288,1371`; `S/convert.hpp:224`; `tests/test-sycl-q8-scale-plane-index.cpp:140`; `S/q8-scale-plane.hpp:32`
- **RED:** Binary layout risk: introduce distinct scales at nonzero row offsets. A tile-relative SOA scale base must fail, even when tile zero looks plausible.
- **Acceptance:** Implement only layouts proven by H0. Use full-plane addressing and compact destination; AOS offsets in blocks, coalesced only with proven mapping. Compare every converted half and canary to independent reference including last partial tile. Preserve full conversion and event accounting; reject unknown layout.
- **Gate:** `scale`

### H3 · llama.cpp-uzww — Exercise the complete Q8 head product before reducing reservations

**Tier: hardest** · **After:** H2

- **Scope:** `tests/test-backend-ops.cpp:6628,14744`; `S/ggml-sycl.cpp:64125,64455,64569,86223`; `S/gemm.hpp:407,621`
- **RED:** GPU layout/stride risk. The opt-in head is n=1 only. Add isolated multi-output weight-backed cases; fail without a tiled route witness or on a wrong second-column stride.
- **Acceptance:** Under full reservation, convert activations once, reuse src0 in order, preserve full ldc and offset dst by output row. Preflight tile/tail and reject unsupported routes before submit. Compare every float including tail, with baseline and CPU; cover capture/rebind and declined scratch. No partial-product fallback. Keep n=1 unchanged. Use the dedicated H3 opt-in, not C0’s perf list. Proposed test variable: GGML_TEST_GLIMMER_HEAD.
- **Gate:** `head_case`

### H4 · llama.cpp-rpr5 — Glimmer Q8: model bounded full-logits head tiles in the shared placement plan

**Tier: bounded** · **After:** H3

- **Scope:** `S/unified-cache.cpp:3845,3910,37663`; `S/ggml-sycl.cpp:16335,16843,21214,126547`; `S/zone-sizing.cpp:209`; `S/tests/test-zone-sizing.cpp:2797`
- **RED:** Open design choice: can load-time policy certify every future use? Force a declined layout and changed ubatch; fail on a short reserve or divergence between dry plan, load, graph walk and executor.
- **Acceptance:** Use one eligibility decision from H0–H3 on both passes. Recompute maxima, merged demand, runtime and shared spill protection; account for source activations, other owners and all rungs. If certification is impossible retain full and stop. Reject a late breach before submit, never grow unplanned. Give predicted resident blocks for both cards.
- **Gate:** `zone && owners`

### H5 · llama.cpp-wzc5 — Qualify Q8 residency and all-logits behavior on both cards

**Tier: mechanical** · **After:** H4, T1

- **Scope:** `E:193`; `scripts/sycl-logit-oracle.py:400,412`; `S/ggml-sycl.cpp:126547`; `S/unified-cache.cpp:22838`
- **RED:** Reject a memory win with identical packing, a hidden raw allocation, a top-k-only comparison or a mismatch between predicted and actual layer counts.
- **Acceptance:** Lead: compare full versus bounded at fixed widths, -c 4096 with ub 64 and 512 plus default-context control. Record plan/peak/hold/spill, splits, actual blocks, head route, all raw head outputs from H3 and all scored rows, graph on/off, embedding and chat. Require at least one extra resident block on a target, no fit regression and improved wall there. Use the saved .kld from the same capture, not another load.
- **Gate:** `capture && compare`

### C0 · llama.cpp-w951 — Expose actual Q8 PP shapes and worker count in CPU perf tests

**Tier: mechanical** · **After:** Y

- **Scope:** `tests/test-backend-ops.cpp:14744,17134,18128,18607`; `ggml/src/ggml-cpu/ggml-cpu.cpp:255`
- **RED:** Perf and eval use different lists. Demonstrate the missing case or unwitnessed width; -j is test parallelism, not the CPU thread count.
- **Acceptance:** Share the opt-in non-head shapes with perf; expose a test-only positive width override at the backend setter, print actual requested setting and verify worker participation. Preserve defaults, reject invalid inputs, require five distinct n=512 shapes and independent reference checks. Proposed test variable: GGML_TEST_GLIMMER_CPU_THREADS.
- **Gate:** `cpu test && cpu perf`

### C1 · llama.cpp-zqwo — Glimmer B50 Q8: profile and compare CPU Q8_0 batch kernels on actual FFN shapes

**Tier: mechanical** · **After:** C0, T1

- **Scope:** `ggml/src/ggml-cpu/CMakeLists.txt:84,629`; `ggml/src/ggml-cpu/ggml-cpu.c:1423,1504`; `ggml/src/ggml-cpu/llamafile/sgemm.cpp:1898,2069,4610`; `E:205`
- **RED:** Sample shares do not compare kernels. Reject pairs that resolve to the same implementation or silently skip a shape.
- **Acceptance:** Compare stock, LLAMAFILE off and supported repack controls one variable at a time, matching 8/16-worker affinity. Verify actual symbols, converted RHS, quantization, packing, steady compute, RSS, startup and tails. Weight by observed calls, not a mean of ratios. Record a winner or explicit stop.
- **Gate:** `cpu perf`

### C2 · llama.cpp-l3ul — Trial only a measured Q8 batch-kernel winner

**Tier: bounded** · **After:** C1

- **Scope:** `ggml/src/ggml-cpu/ggml-cpu.c:1497`; `ggml/src/ggml-cpu/llamafile/sgemm.cpp:1916,2069,4606`; `tests/test-backend-ops.cpp:14744`
- **RED:** Choice depends on C1: default tinyBLAS versus an observed faster existing path or a narrowly justified microtile. No measured lead means no patch.
- **Acceptance:** Isolate CPU Q8_0 batch dispatch by ISA, layout and shape. Cover aligned FFN, attention, odd/tail columns, unsupported ISA and n=1 fallback. Compare all values with independent CPU reference; no duplicated persistent weights, new blanket switches or TG change.
- **Gate:** `cpu test && cpu perf`

### C3 · llama.cpp-zkmp — Check CPU candidate against B50 Q8 end to end

**Tier: mechanical** · **After:** C2

- **Scope:** `E:205`; `ggml/src/ggml-cpu/llamafile/sgemm.cpp:4610`; `ggml/src/ggml-backend.cpp:3224`
- **RED:** A microkernel speedup with no reduction in CPU graph time fails.
- **Acceptance:** Lead: hold original placement and T1 widths constant on B50 Q8, measure PP512, TG128, split time, affinity, RSS, load cost and greedy output. Check B70 Q8 and B50 Q4 controls. Keep H4 out of this comparison; combined placement belongs to F.
- **Gate:** `bench`

### P0 · llama.cpp-p90b — Spike: prove overlap eligibility and queue progress

**Tier: mechanical** · **After:** Y

- **Scope:** `S/ggml-sycl.cpp:2609,63999,86271,119572,121562`; `S/gemm.hpp:407,531`; `S/convert.cpp:261`; `E:171`
- **RED:** The old opt-in consumes at a different site and drains on misses and graph end. No evidence that the legacy production route admits concurrent work.
- **Acceptance:** Lead: scratch-only replay of matched AOS gate/up/down shapes, label real events, prove common context, producer readiness, concurrent progress and consumer order under default graph policy. Account for contention and barriers. If no reachable non-recording route or insufficient overlap for the PP gate, stop.
- **Gate:** `bench`

### P1 · llama.cpp-gjvo — Forward conversion dependencies through the legacy GEMM adapter

**Tier: mechanical** · **After:** P0

- **Scope:** `S/gemm.hpp:407,609`; `S/convert.cpp:261`; `S/convert.hpp:21`; `tests/test-sycl-kernel-profiler-source-gemm.py:98`
- **RED:** Require a real Q4_K AOS conversion event and incoming reuse edge; row_gemm currently hardcodes empty deps. A mutant dropping either edge must fail.
- **Acceptance:** Preserve existing callers and profiling. Provide a dependency-aware adapter to existing gemm; forward deps on primitive creation and hits, distinguish query-only, actual event and decline. Keep the old conversion signature via a wrapper. No waits.
- **Gate:** `gemm && ./scripts/sycl-build.sh -B "$B" ggml-sycl`

### P2 · llama.cpp-0vtp — Budget exactly one extra Q4_K conversion slot

**Tier: mechanical** · **After:** P0

- **Scope:** `S/ggml-sycl.cpp:16582,16850,19197,21209`; `S/unified-cache.cpp:3910,4304`; `S/tests/test-zone-sizing.cpp:2797`; `S/zone-sizing.cpp:850`
- **RED:** RED dry/load divergence, arithmetic overflow, dual pipeline activation, or second charge to the same zone. Test a one-byte-short budget.
- **Acceptance:** Separate default-off trial using current planned scratch authority; count one extra maximum eligible FFN (253.5 MiB before rounding), not two or a full head. Include hold, ubatch and merged-owner checks. Exclude the old pipeline. If admission costs placement or KV, do not arm; ordinary plan stays unchanged.
- **Gate:** `zone && owners`

### P3 · llama.cpp-jx95 — Order prefetch, compute and retirement across queues

**Tier: hardest** · **After:** P1, P2

- **Scope:** `S/ggml-sycl.cpp:3904,64027,64554,119572,121562`; `S/common.hpp:8032`; `tests/test-sycl-f16-arm-owner-source.py:273`; `tests/test-sycl-kernel-profiler-source-gemm.py:98`
- **RED:** Lifetime risk: inject delayed producer/reader, skip, stale binding, declined GEMM, graph cancellation and two interleaved contexts. Fail early overwrite or release, even with profiling off.
- **Acceptance:** Use per-context slots and leases, not old thread-local state. Apply the plan’s P contract. Witness both event edges, retention on cancellation and exact baseline output. Force capture, mismatched layout and exhausted slot to prove serial fallback. No host sync, per-op allocation, or speculation across uncertain producers.
- **Gate:** `gemm && owners`

### P4 · llama.cpp-ek9y — Glimmer Q4_K PP: qualify bounded next-weight conversion overlap for legacy oneDNN AOS

**Tier: mechanical** · **After:** P3

- **Scope:** `E:171,193`; `docs/backend/sycl-env-vars.md:130,871`; `S/ggml-sycl.cpp:64569`
- **RED:** Overlapping submit timestamps, or an improvement only with graphs disabled, fail.
- **Acceptance:** Lead: B70 Q4 compare identical placement and PP512; require measured device intersection and shorter critical path, no new memory exits, exact all-row and last-row output, SWA and TG checks. Verify B50 Q4 capacity and GPT-OSS/Mistral. Document opt-in only if retained. Stop below promotion gate.
- **Gate:** `bench`

### D0 · llama.cpp-bgao — Spike: bound the Q4_K FFN down reduction opportunity

**Tier: mechanical** · **After:** Y

- **Scope:** `E:135,193`; `S/mmvq.cpp:2953,5398,23435`; `S/mmvq-launch-geometry.hpp:126`
- **RED:** Matching 301 GB/s alone cannot deliver 10% TG. Fail a proposal extrapolating from all FFN time to down alone.
- **Acceptance:** Lead: isolate down-only fraction f on target; bound speedup by 1/(1-f+f/s). Scratch probe two cooperating subgroups per row against production rotating weights. Require a credible route to the stated TG gate; otherwise record the bound and stop before production wiring. Do not change Q8 few-row policy. Use a model-free device fixture before spending a model run.
- **Gate:** `bench`

### D1 · llama.cpp-3mlc — Specify Q4_K split-reduction geometry and tail coverage

**Tier: mechanical** · **After:** D0

- **Scope:** `S/mmvq-launch-geometry.hpp:114,126`; `S/tests/test-mmvq-launch-geometry.cpp:106`; `tests/test-sycl-mmvq-launch-geometry-contract.py:314`
- **RED:** Existing Q8 chunks stay at one for rows >= compute units. RED on a skipped or duplicate block, odd final step, or padded row writing output.
- **Acceptance:** Separate checked two-way partition of existing lane steps for 78 Q4_K blocks at K=19968. Prove exact coverage and one writer including odd slices; guard subgroup capability, alignment, zero and short K. Gate/up, non-AOS, Q8, ID and unsupported cases keep prior dispatch.
- **Gate:** `geometry`

### D2 · llama.cpp-5wts — Prototype Q4_K AOS down projection with a cooperative reduction

**Tier: hardest** · **After:** D1

- **Scope:** `S/mmvq.cpp:2953,5398,23435`; `tests/test-sycl-kernel-profiler-source-mmvq.py:21`; `tests/test-backend-ops.cpp:9792,14744`; `tests/test-sycl-mmvq-q8-0-column-split.cpp:203 (reference only)`
- **RED:** Barrier and fused-store risk. Add opt-in full and sliced CPU-reference comparisons, a nonzero strided residual and padded sentinel. Prove a duplicate add or divergent barrier fails.
- **Acceptance:** Use the existing dot helper, combine subgroup partials once in workgroup memory, all lanes reach barriers, only one writer adds the residual using its byte stride and row base. Label actual submit, preserve unprofiled fast path. No global partial buffer. Require finite elementwise results and guard integrity. Proposed test variable: GGML_TEST_GLIMMER_DOWN.
- **Gate:** `geometry && down`

### D3 · llama.cpp-3glk — Qualify Q4_K FFN down decode or retire the prototype

**Tier: mechanical** · **After:** D2

- **Scope:** `E:135,193`; `S/mmvq.cpp:5416`; `S/ggml-sycl.cpp:111910`
- **RED:** Reject missing variant witness, lower microseconds without a TG gain, or a change to gate/up.
- **Acceptance:** Lead: real consumer counts, total weight bytes/device ns, p50/p95 for down vs gate/up, and graph-on TG128 on B70. Check B50 Q4 and B70 PP, fused/unfused, greedy, logits and fallback. Record stop if below threshold; no blanket kernel switch.
- **Gate:** `bench`

### F · llama.cpp-b7km — Integrate only qualifying tracks and publish the four-cell decision

**Tier: mechanical** · **After:** T1, H5, C3, P4, D3

- **Scope:** `E:193`; `docs/backend/sycl-env-vars.md:130,871`; `docs/backend/sycl-perf-baselines.md:163 (read only)`; `scripts/sycl-canonical-gates.sh:10 (read only)`
- **RED:** Reject any missing disposition, stacked result without isolated evidence, omitted negative control, skipped test or undocumented trial switch.
- **Acceptance:** Lead integrates only proven deltas from reviewed branches, otherwise preserves baseline. Recheck interactions, especially changed CPU share after H4 and scratch after P2. Publish four-cell results, selectors, effective knobs, context, correctness, memory, provenance and rollback. Remove rejected experiments from the landing diff. No global change on diagnostic evidence.
- **Gate:** `git diff --check && owners && gemm && geometry`
