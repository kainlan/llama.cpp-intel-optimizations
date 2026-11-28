# llama.cpp-t31w failing-first records (2026-11-28)

Failing-first evidence for the dense f16 plan's three earlier fixes, recorded after the fact for the
minor-findings round. Each record is host-only: `zone-sizing.cpp` has no device code, and nothing here
touches a GPU.

## How a record is built

`run-red.sh HEAD_SHA` takes a line range of `ggml/src/ggml-sycl/tests/test-zone-sizing.cpp` at `HEAD_SHA`
(the records used `c922e97f0`) and compiles it against an older tree's `zone-sizing.hpp`/`zone-sizing.cpp`,
extracted with `git archive` (`mk-harness.py` writes the harness).

- Names the older tree does not have are rewritten from `ggml_sycl::` to `glue::`. Every other name is the
  older tree's own.
- Each `glue-*.hpp` shim is built from the older tree's own functions. The header comment of each shim
  names which functions it uses and why.
- A `#line` directive makes every failing `CHECK` print its line number in the HEAD test file.
- Positive control: the same lines, with nothing glued, compiled against HEAD's own zone-sizing. It must
  PASS; otherwise the harness, not the old tree, is at fault.

## What each log proves

| log | lines of the HEAD test | compiled against | result |
|-----|-----------------|------------------|--------|
| `item1a-14q-vs-b5b0daaed.log` | Case 14q, M1 block, 2080-2144 | b5b0daaed: one f16 pair folded from every eligible op (`glue-a.hpp` -> `glue-single-pair.hpp`) | FAIL `:2117`: the plan holds X's weight beside Y's row, not M's own pair |
| `item1a-14q-control-head.log` | same | HEAD | PASS |
| `item1b-14r-vs-b98615804.log` | Case 14r, 2206-2298 | b98615804: owners' pairs unioned into one snapshot (`glue-b.hpp`) | FAIL `:2250`: at 1024 rows every op of both models fits, yet the unioned snapshot still plans an f16 copy (2242 and 2247 pass first) |
| `item1b-14r-control-head.log` | same | HEAD | PASS |
| `item1c-f1-14p-vs-5f32487b0.log` | Case 14p first scene, 1854-1922 | 5f32487b0: no zone sizing re-plans a running model (`glue-c.hpp`) | FAIL `:1919`, the key assertion: while B's load moves the zone plan, A's live context does not hold ffn_down's (112, 28) MiB |
| `item1c-f1-14p-control-head.log` | same | HEAD | PASS |

The round's own RED and GREEN commits, each running its own whole `test-zone-sizing.cpp` against its own tree:

| log | result |
|-----|--------|
| `item2-red-109f01b2f.log` | FAIL `:2030`: after both sizings settled, the settle that read the older zone state won, and A's live context no longer holds ffn_down's (112, 28) MiB, which the zone refuses |
| `item2-green-c937566a8.log` | PASS |
| `item3-red-89a07d76a.log` | FAIL `:2337`: a load that can only rebuild the zone plans an f16 copy the rebuilt zone supplies |
| `item3-green-4b8781160.log` | PASS |

`summary.txt` is the grep of all ten logs that `run-red.sh` prints.

## Rerunning

You need oneAPI (`icpx`), `python3`, and a checkout whose history contains the revisions named above.

```bash
source /opt/intel/oneapi/setvars.sh --force
mkdir -p <scratch>/red && cp artifacts/t31w-red/{run-red.sh,mk-harness.py,glue-*.hpp} <scratch>/red/
# Edit lines 8-9 of <scratch>/red/run-red.sh: RED=<scratch>/red, WT=<the checkout>.
bash <scratch>/red/run-red.sh c922e97f0
```

The script writes the extracted trees, the generated harness `.cpp` files, the binaries and the logs into
`RED`, and prints the summary. None of those generated files are committed here. Line numbers refer to
`test-zone-sizing.cpp` at `c922e97f0`. A later HEAD that moves the cases needs new ranges on the
`run_case` lines.
