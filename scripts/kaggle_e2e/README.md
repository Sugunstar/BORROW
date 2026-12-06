# Kaggle batch E2E

Runs one `borrow_serv.py` profile on Kaggle GPU T4 x2, exercises the
OpenAI-compatible API from inside the kernel, and writes `e2e_result.json`.

## Build

```bash
python scripts/kaggle_e2e/build.py --profile inkling-mini-200k
```

This writes the self-contained `e2e.py` (server source + harness) and
`kernel-metadata.json` (GPU T4 x2, internet on, private).

## Run

```bash
kaggle kernels push -p scripts/kaggle_e2e --accelerator NvidiaTeslaT4 -t 3600
kaggle kernels logs -f maakio/borrow-e2e
kaggle kernels output maakio/borrow-e2e -p /tmp/opencode/borrow-e2e
```

## Watch and auto-stop

Never let a run burn quota. The watcher drops a kernel that errors, stalls, or
waits too long in the queue:

```bash
flock /tmp/opencode/gpu python scripts/kaggle_e2e/watch.py maakio/borrow-e2e \
  --queue-max 45 --stall-max 8 --poll 30
```

- error marker in logs → delete, exit 1
- no new log output for `--stall-max` minutes → delete, exit 3
- queued longer than `--queue-max` minutes → delete, exit 2
- complete → download output, exit 0

`kaggle` has no cancel command, so the watcher deletes the kernel to stop the
run. Rebuild and push to recreate it.

## Profiles

Rebuild and push again for another engine:

```bash
python scripts/kaggle_e2e/build.py --profile inkling-mini-strata-200k
kaggle kernels push -p scripts/kaggle_e2e --accelerator NvidiaTeslaT4 -t 3600
```

`BORROW_E2E_LONG=1` cannot be set through kernel metadata; uncomment the
`long_context` check in `harness.py` or bake the env into `build.py` if you
want the ~22K-token prefill test.

## Notes

- `kernels push` uploads the whole directory; `e2e.py` is self-contained anyway.
- Each run starts from a clean Kaggle disk, so models download again.
- Stop after the run; the tunnel and key die with the session.
