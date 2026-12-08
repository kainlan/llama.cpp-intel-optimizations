# AGENTS.md

**`CLAUDE.md` is the source of truth for this repository.** Read it first. This
file holds only the material that is *not* there.

This file used to mirror ~70% of `CLAUDE.md` — build commands, architecture,
verification gates, device selection, performance tables, environment variables.
That duplication was removed on 2026-07-25 because it had actively caused harm:
one copy was corrected for the B580→B70 hardware change on 2026-07-24 and this
one was not, so for five weeks it described a GPU that was not installed and
carried a GPT-OSS throughput row of `~66 PP512 / ~17 TG128` against an actual
~1400 / ~44 — an error of 21× that a reader had no way to spot from context.

Duplicated numbers rot silently, because two documents cannot disagree loudly.

## Where things live now

| You want | Read |
|---|---|
| Build, test, format commands | `CLAUDE.md` → *Build Commands* |
| Directory layout, key binaries, SYCL backend files | `CLAUDE.md` → *Project Architecture* |
| Memory-ownership contract (unified cache, `mem_handle`) | `CLAUDE.md` → *SYCL Memory Ownership*; enforceable version in `docs/design/sycl-canonical-memory-architecture.md` |
| ggml naming/matmul conventions | `CLAUDE.md` → *ggml Conventions* |
| Model paths, correctness gates, `llama-bench` traps | `CLAUDE.md` → *Verification Commands & Correctness Gates* |
| GPT-OSS prompt/template rules, sources | `CLAUDE.md` → *GPT-OSS Prompt Template Rule*; full rationale and the seven checked sources in `docs/backend/gpt-oss-testing.md` |
| Device selection, PCI/DRM mapping, hang hazards | `CLAUDE.md` → *SYCL Device Selection* |
| Patched compute-runtime, P2P topology | `CLAUDE.md`; install/rollback detail in `docs/backend/compute-runtime.md` |
| Throughput figures and regression guardrails | `docs/backend/sycl-perf-baselines.md` (the numeric gate), summarised in `CLAUDE.md` |
| Environment variables | `docs/backend/sycl-env-vars.md` (240+ vars), load-bearing subset in `CLAUDE.md` |
| Hard-won rules (safety, workflow, architecture) | `CLAUDE.md` → *Hard-Won Rules* |
| Live debugging state, bisects, regression hunts | the codescout task tracker (`task_list`, `task_show`) — **not a document** |

## Upstream policy carried forward (19bc41dbb and aa16847d7c merges)

Upstream's own `AGENTS.md` (revamped upstream in bf79dbbcd, extended by
aa16847d7c) says it applies to ggml-org/llama.cpp and that forks are exempt, so
this fork does not carry its text. The policy facts below matter only when work
is prepared for upstream:

- Do not write PR descriptions, commit messages or reviewer responses for an
  upstream submission, and never `git push` or `gh pr create` to upstream on
  the user's behalf: upstream treats automated submissions as grounds for a
  contributor ban.
- A commit made for upstream on the user's behalf carries
  `Assisted-by: <assistant name>`, not `Co-authored-by:`.
- Reuse upstream's existing test infrastructure rather than adding new files
  under `tests/`.
- Upstream ships reusable task recipes under `skills/` (e.g.
  `skills/add-new-model/SKILL.md`, `skills/code-review/SKILL.md`,
  `skills/slice-model/SKILL.md`) — check there before hand-deriving a
  workflow they already cover.
- Before an upstream PR: check for duplicate work in its issues and open PRs,
  run upstream's `skills/code-review/SKILL.md` on the full diff, keep one
  logical change per PR, and do not open one-off PRs for tiny edits. A
  contributor with no merged upstream PR may have only one open PR at a time.
- Upstream's code style for a submission: ASCII only in code and comments (no
  em dash, arrows or other Unicode symbols), short comments without a fixed
  wrap column, and public text ends with a `_Written with <assistant name>_`
  footer and fills the PR template's AI usage disclosure truthfully.

## Intel Arc GPU Memory Architecture (Critical for Multi-GPU)

On Intel Arc discrete GPUs (Xe architecture), there are two GPU address
translation tables:

- **GGTT** (Global Graphics Translation Table): 32-bit, 4 GB address space.
  Reserved for **kernel/privileged** resources only (GuC firmware, display
  engine).  User-space USM allocations do **NOT** consume GGTT aperture.

- **PPGTT** (Per-Process GTT): 48-bit, 256 TB address space per process.
  This is where **all user-space allocations** (device, host, shared USM)
  are mapped.  The PPGTT is effectively unlimited for practical purposes.

**Implication**: USM host memory (`sycl::malloc_host` / `zeMemAllocHost`) is
mapped through the PPGTT, not the GGTT.  There is no GGTT aperture constraint
on pinned host memory, even in multi-GPU setups.  Do NOT cap pinned host
memory budgets based on GGTT size estimates — the previous code that did this
reduced pinned budgets from 128 GB to ~1.9 GB in multi-GPU, preventing large
model support for no valid reason.

The previous multi-GPU hang was caused by a `ggml_sycl_info()` re-entry
deadlock (calling a function with a C++ static-init guard from within the
function that fills that static), NOT by GGTT overflow.

Source: Intel GPU PRM Vol06 "Memory Views"; Level Zero Core Spec §Memory;
Xe kernel driver documentation (`Documentation/gpu/xe/xe_mm.rst`).

## Profiling

VTune GPU offload example:

```bash
source /opt/intel/oneapi/setvars.sh --force
GGML_SYCL_DEVICE=0 ONEAPI_DEVICE_SELECTOR=level_zero:0 \
vtune -collect gpu-offload -knob enable-stack-collection=true \
  -result-dir /tmp/vtune_llama \
  -- ./build/bin/llama-bench \
    -m /models/mistral-7b-v0.1.Q4_0.gguf -p 64 -n 8 --tg-batch 4 -ngl 99 -fa 1
```

If VTune only shows memcpy tasks, use PTI and UR tracers for kernel time and
launch shapes. **The full tracer setup is not currently documented anywhere** —
this section previously pointed at `CLAUDE.md` for it, which has never contained
it. If you work it out, write it down here.

Profiling runs are throughput measurements: check for competing load first
(`uptime`, `pgrep -af 'codescout|ninja|icpx|ffmpeg'`), and remember `llama-bench`
discards all `GGML_LOG_INFO` without `-v`.

## Professional Engineering Standards

Spinach Rule: when you detect a visible flaw the user may not see, correction is
mandatory. **Do not optimize for agreement** — that is the whole instruction, and
it is the part that runs against the grain.

This is not decorative. Every significant defect found in the path-scoped zone
sizing work (2026-07-25) surfaced because an implementer declined to execute an
instruction that did not match the code — a plan that named the wrong sizing
site, a guard that did not exist, a formula that was arithmetically wrong. Each
pushed back with evidence rather than preference, which is what made the
objection actionable instead of a negotiation.

## Landing the Plane (Session Completion)

When ending a work session, complete all steps below.

1. File issues for remaining work in the codescout tracker (`task_create`)
2. Run quality gates if code changed
3. Update task status — reset any `in_progress` task you are no longer working
   on back to `open`; `in_progress` is a lease, not a label
4. Commit your work. **Push only if the user asked you to, or ask them** —
   pushing is the repository owner's call, especially on a long-lived feature
   branch. Do not treat a successful push as a completion criterion.

```bash
git status                            # the work is committed: this is the gate
git pull --rebase && git push         # ONLY when pushing was asked for
```

5. Clean up stale stashes or branches where appropriate
6. Verify all intended changes are committed
7. Hand off remaining context

Critical rules:

- Do not stop with work uncommitted
- Do not leave the push question hanging. Either push (because it was asked
  for), or say plainly that you are leaving it committed and unpushed, and why.
  "Ready to push when you are" is the one answer that is not an answer.
- If a push you were asked to make fails, resolve it and retry — do not report
  the session landed

> **Note on pushing:** an older form of this checklist made `git push` a hard
> completion criterion, and step 4 still read as an unconditional push long after
> that was retired — so the checklist told you to push while this note told you
> it was not your call. Step 4 now carries the ruling directly.
