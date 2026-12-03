# Kaggle T4×2 measured results

All runs: Kaggle `GPU T4 x2`, 2×15,360 MiB, ~31 GiB RAM, CUDA 12.8, driver 580.x.
Checks: `/health`, `/v1/models`, chat, streaming, tool call, tunnel, 128-token speed probe.

| Date | Profile | Context | Decode | VRAM per GPU | Notes |
|---|---|---:|---:|---:|---|
| 2026-12-03 | `inkling-mini-200k` (llama.cpp) | 200K | 22.2 tok/s | 17.9 GB total | health/chat/stream/tools pass |
| 2026-12-03 | `inkling-mini-strata-200k` | 200K | 17.9 tok/s | ~6 GB | 128K needle `SECRET-7391` recalled |
| 2026-12-03 | `inkling-mini-strata-32k-sm75` | 32K | 20.2 tok/s | 6.0 / 6.4 GB | sm_75 kernels + split engine, tunnel up |

## Findings

- The pinned llama.cpp runtime needed Kaggle's pip CUDA libraries on `LD_LIBRARY_PATH`;
  without them ggml silently drops the CUDA backend and prints only `(none)`.
- Strata's default Cloudflare path uses QUIC, which Kaggle drops. Setting
  `TUNNEL_TRANSPORT_PROTOCOL=http2` makes the tunnel come up.
- 32K + sm_75 kernels + split engine gives +13% over 200K, not 40 tok/s.
  Memory is not the limit (~6 GB of 16 GB per card); kernel/model throughput is.
- 40 tok/s remains a target, not a measured result. Next candidate is
  `tonykee/Strata-2080ti22x2`, which carries unmerged decode PR #646
  (+39–72% claimed on 2080 Ti) and must be validated on T4.

## Reproduce

```bash
python scripts/kaggle_e2e/build.py --profile inkling-mini-strata-32k-sm75 \
  --id maakio/borrow-e2e-sm75
kaggle kernels push -p scripts/kaggle_e2e --accelerator NvidiaTeslaT4 -t 1800
flock /tmp/opencode/gpu python scripts/kaggle_e2e/watch.py maakio/borrow-e2e-sm75 \
  --queue-max 10 --stall-max 8
```
