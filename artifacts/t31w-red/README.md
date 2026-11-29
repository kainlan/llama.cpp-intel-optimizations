# llama.cpp-t31w failing-first records (2026-11-28)

Failing-first evidence for the dense f16 plan's fixes and for two tests the code-quality review tightened.
Each record is host-only: `zone-sizing.cpp` has no device code, and nothing here touches a GPU.

## How a record is built

`run-red.sh` builds four kinds of record.

- Item 1 takes a line range of `ggml/src/ggml-sycl/tests/test-zone-sizing.cpp` at `c922e97f0` (the
  script's `CASES_REV`; the ranges are that revision's lines). It compiles the range against an older tree's
  `zone-sizing.hpp`/`zone-sizing.cpp`, extracted with `git archive`. `mk-harness.py` writes the harness.
  - Names the older tree does not have are rewritten from `ggml_sycl::` to `glue::`. Every other name is
    the older tree's own.
  - Each `glue-*.hpp` shim is built from the older tree's own functions. The header comment of each shim
    names which functions it uses and why.
  - A `#line` directive makes every failing `CHECK` print its line number in the `c922e97f0` test file.
  - Positive control: the same lines, with nothing glued, compiled against `c922e97f0`'s own zone-sizing.
    It must PASS; otherwise the harness, not the old tree, is at fault.
- Items 2 and 3 compile a commit's whole `test-zone-sizing.cpp` against that commit's own tree.
- Items 4 and 5 compile a commit's whole test against its own tree with one line of the source replaced
  (exactly one match, or the record is refused). A control compiles the same commit unmutated.

## What each log proves

Item 1, against older trees:

- `item1a-14q-vs-b5b0daaed.log`: Case 14q's M1 block, lines 2080-2144, against b5b0daaed, which folds every
  eligible op into one f16 pair (`glue-a.hpp`, then `glue-single-pair.hpp`). FAIL at `:2117`: the plan holds
  X's weight beside Y's row, not M's own pair.
- `item1b-14r-vs-b98615804.log`: Case 14r, lines 2206-2298, against b98615804, which unions the owners'
  pairs into one snapshot (`glue-b.hpp`). FAIL at `:2250`: at 1024 rows every op of both models fits, yet the
  unioned snapshot still plans an f16 copy. The checks at 2242 and 2247 pass first.
- `item1c-f1-14p-vs-5f32487b0.log`: Case 14p's first scene, lines 1854-1922, against 5f32487b0, where no
  zone sizing re-plans a running model (`glue-c.hpp`). FAIL at `:1919`, the key assertion: while B's load
  moves the zone plan, A's live context does not hold ffn_down's (112, 28) MiB.
- `item1*-control-c922e97f0.log`: the same three ranges against `c922e97f0`. All PASS.

Items 2 and 3, the round's own RED and GREEN commits:

- `item2-red-109f01b2f.log`: FAIL at `:2030`. After both sizings settled, the settle that read the older
  zone state won, and A's live context no longer holds ffn_down's (112, 28) MiB, which the zone refuses.
- `item2-green-c937566a8.log`: PASS.
- `item3-red-89a07d76a.log`: FAIL at `:2337`. A load that can only rebuild the zone plans an f16 copy the
  rebuilt zone supplies.
- `item3-green-4b8781160.log`: PASS.

Item 4, Case 14p's kept-short scene. `194a6502e` pins the next admission over a zone kept short by equality.
The mutant makes `zone_onednn_pp_admission_next` test the zone against the live pair plus its full Graph
floor, which sends a 230 MiB zone holding a 187 MiB pair to the live plan over the planned zone.

- `item4-floor-mutant-194a6502e.log`: FAIL at `:1994`: the next admission is not the kept-short plan's.
- `item4-floor-mutant-e9a0ace45.log`: PASS. The commit before asserted only that the kept-short plan holds
  no more copies, which the mutant also satisfies. This is the gap `194a6502e` closed.
- `item4-control-194a6502e.log`: PASS.

Item 5, the inputs of `zone_onednn_pp_admission_next`. `d3f3fcba7` gives the struct a user-provided
constructor, so it is no aggregate and a positional brace list does not compile. Its test pins that with
a `static_assert`. The mutant removes the constructor.

- `item5-aggregate-mutant-d3f3fcba7.log`: COMPILE FAILED at `:1907`, the `static_assert`.
- `item5-control-d3f3fcba7.log`: PASS.

`summary.txt` is the summary `run-red.sh` prints for all fifteen logs.

## Rerunning

You need oneAPI (`icpx`), `python3`, and a checkout whose history contains the revisions named above.

```bash
RED=<an output directory> WT=<the checkout> bash artifacts/t31w-red/run-red.sh
```

`WT` defaults to the checkout the shell is in. The script reads `mk-harness.py` and the `glue-*.hpp` shims
from its own directory. It writes the extracted trees, the generated harness `.cpp` files, the binaries,
the logs and `summary.txt` into `RED`. None of those generated files are committed here. In the committed
logs and summary, the output directory reads `<RED>` and the checkout reads `<WT>`.
