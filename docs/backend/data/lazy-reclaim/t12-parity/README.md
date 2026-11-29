# Parity report runs of the mapped-expert drop spike

The scored lines and runner records behind the parity rows of `docs/backend/sycl-mapped-expert-drop-spike.md`. The
whole logs stay in the lead's scratchpad; these files are what the doc's rows rely on.

Per run, three files named `<arm>-<commit>`:

- `.line`: the one `[EXPERT-MAPPED-PARITY]` line, as the run printed it (taken from the run's log).
- `.run`: the lead runner's record of the run: the tree (`HEAD=`), the host load, the VRAM preflight, host backing
  before, at peak and settled, the command's exit code (`CMD_RC`) and the count of kernel GPU-fault lines.
- `.chain.out`: the lead chain's record of that arm: the start time and driver, the runner record, the arm's result,
  the parity line again, and the chain's own scoring (`lines=`, `partition=`, `skipped_or_failed=`).

Every run was made once, under `GPU.lock`, with `ONEAPI_DEVICE_SELECTOR` pinning one card, driver
`26.44.40734.10-1~26.04~ppa2`.

| files | commit built | card | command |
|-------|--------------|------|---------|
| `parity-gptoss-b50-5034b7549.*` | `5034b7549` | B50 (`level_zero:1`) | `GGML_SYCL_EXPERT_MAPPED_PARITY=1 llama-cli -m /models/gpt-oss-20b-mxfp4.gguf -lm mmap -st --simple-io --no-display-prompt --chat-template-kwargs '{"reasoning_effort":"medium"}' --reasoning-format none --reasoning-budget 0 -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 48 --seed 42 --temp 0` |
| `parity-inkling-b70-a86de6f4c.*` | `a86de6f4c` | B70 (`level_zero:0`) | `GGML_SYCL_EXPERT_MAPPED_PARITY=1 GGML_SYCL_MOE_MULTI_GPU=0 llama-completion -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -lm mmap -c 8192 -no-cnv -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0` |
| `flip-inkling-b70-a86de6f4c.*` | `a86de6f4c` | B70 (`level_zero:0`) | the Inkling command with `GGML_SYCL_EXPERT_MAPPED_PARITY=flip` |

The builds of `5034b7549` and `a86de6f4c` read every device expert that has its own owner at offset 0 of that owner,
and print no `not_located` field. Later builds read at the entry's own place within its owner. The two reads are the
same for an owner that starts at its entry. The two Inkling runs captured stdout and stderr into one log.
