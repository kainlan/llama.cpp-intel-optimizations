# Parity report and bounce probe runs of the mapped-expert drop spike

The scored lines and runner records behind the parity and bounce rows of
`docs/backend/sycl-mapped-expert-drop-spike.md`. The whole logs are not committed: they stay in the lead session's
scratchpad, under `lazy-reclaim-exec/evidence-t12/lead-<commit>/`. These files are what the doc's rows rely on.

Per run, files named `<arm>-<commit>`:

- `.line`: the one `[EXPERT-MAPPED-PARITY]` or `[BOUNCE-PROBE]` line, as the run printed it (taken from the run's
  log; a bounce line starts at its tag).
- `.answer` (model runs only): the run's answer lines, each prefixed with its line number in the run's log, as
  `grep -n` prints it.
- `.cases` (bounce runs only): the probe case's lines and the binary's verdict, and on the B70 every failed case's
  first line and its `FAILED` line, each prefixed with its log line number.
- `.run`: the lead runner's record of the run: the tree (`HEAD=`), the count of running `ninja` processes when the
  run started (`ninja=`), the host load, the VRAM preflight, host backing before, at peak and settled, the command's
  exit code (`CMD_RC`) and the count of kernel GPU-fault lines. A parity line counts bytes, not time, so a build
  beside the run does not change it. A bounce probe's timings are a different matter: both bounce runs had `ninja=0`,
  as did every parity run except the GPT-OSS one (`ninja=1`).
- `.chain.out`: the lead chain's record of that arm: the start time and driver, the runner record, the arm's result,
  the scored line again, and for a parity arm the chain's own scoring (`lines=`, `partition=`, `skipped_or_failed=`).

Every run was made once, under `GPU.lock`, with `ONEAPI_DEVICE_SELECTOR` pinning one card, driver
`26.44.40734.10-1~26.04~ppa2`, and 0 kernel GPU-fault lines.

| files | commit built | card | command |
|-------|--------------|------|---------|
| `parity-gptoss-b50-5034b7549.*` | `5034b7549` | B50 (`level_zero:1`) | `GGML_SYCL_EXPERT_MAPPED_PARITY=1 llama-cli -m /models/gpt-oss-20b-mxfp4.gguf -lm mmap -st --simple-io --no-display-prompt --chat-template-kwargs '{"reasoning_effort":"medium"}' --reasoning-format none --reasoning-budget 0 -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 48 --seed 42 --temp 0` |
| `parity-inkling-b70-a86de6f4c.*`, `parity-inkling-b70-6bee32d88.*` | `a86de6f4c`, `6bee32d88` | B70 (`level_zero:0`) | `GGML_SYCL_EXPERT_MAPPED_PARITY=1 GGML_SYCL_MOE_MULTI_GPU=0 llama-completion -m /models/Inkling-2-Mini-UD-Q8_K_XL.gguf -lm mmap -c 8192 -no-cnv -p '1, 2, 3, 4, 5,' -n 15 --seed 42 --temp 0` |
| `flip-inkling-b70-a86de6f4c.*`, `flip-inkling-b70-6bee32d88.*` | `a86de6f4c`, `6bee32d88` | B70 (`level_zero:0`) | the Inkling command with `GGML_SYCL_EXPERT_MAPPED_PARITY=flip` |
| `parity-qwen-b70-6bee32d88.*` | `6bee32d88` | B70 (`level_zero:0`) | `GGML_SYCL_EXPERT_MAPPED_PARITY=1 llama-cli -m /models/Qwen3.8-Flash-Next-GGUF/exps-IQ4_NL/Qwen3.8-Flash-Next-exps-IQ4_NL-00001-of-00006.gguf -lm mmap -st --simple-io --no-display-prompt -p 'Count from 1 to 5. Answer with only: 1, 2, 3, 4, 5' -n 48 --seed 42 --temp 0` |
| `bounce-b50-6bee32d88.*` | `6bee32d88` | B50 (`level_zero:1`, the registration's pin) | `ctest --test-dir build -R '^sycl-moe-expert-loan$' -V` |
| `bounce-b70-6bee32d88.*` | `6bee32d88` | B70 (`level_zero:0`) | `ONEAPI_DEVICE_SELECTOR=level_zero:0 GGML_SYCL_STRICT_LEASES=1 timeout 300 ./build/bin/test-moe-expert-loan` |

How the builds differ. The builds of `5034b7549` and `a86de6f4c` read every source with one
`mem_copy_async(stage, 0, s.device, 0, s.bytes, ...)`. There `s.device` was either the entry's `direct_alloc_owner`,
read from offset 0 of the owner, or, for an entry without one, whatever handle `make_copy_handle_for_raw_ptr` made
at the entry's address, a DIRECT handle included. Those builds print no `not_located` field. The build of
`6bee32d88` reads an owned entry through a slice of its owner at the entry's own offset. It reads an entry without
an owner only through a chunk lease that resolves at the entry's address with an extent covering its bytes; anything
else counts `not_located`. For an owner that starts at its entry, the two owned reads are the same.

The Inkling runs, at both commits, captured stdout and stderr into one log, so their answer is split across two
lines. The Qwen3.8 run spent its `-n 48` tokens thinking, and its answer stops after `1`. The parity line is printed
at model teardown, from the device and mapped bytes, and does not depend on the answer.

`bounce-b70-6bee32d88` exited 1 (`CMD_RC=1`, `SOME TESTS FAILED`): five of the binary's 52 cases failed on the B70.
Every one failed with a `FAILED: the WEIGHT zone took ...` message about 1 MiB fillers, which stop at 16384
(16 GiB). Its `.cases` file lists them. Those cases are older than the bounce probe; the one named in `llama.cpp-kkid`
is `evict_room_is_not_an_admit_in_the_same_call`. The probe's own case printed `PASSED`, so its line is a valid
measurement. The ctest registration pins the B50, where the same binary exits 0.
