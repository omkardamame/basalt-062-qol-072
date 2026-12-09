# Basalt v0.6.2+QoL-072 for Qwen4-35B-A3B (16 GB Blackwell)

An isolated maintenance branch of [jesdga95/basalt](https://github.com/jesdga95/basalt) combining **`v0.6.2` (`6f472f6`)** with **9 `v0.7.1` QoL backports** and **12 `v0.7.2` bug-fix & QoL backports** (`3fd5abe3e`), preserving `v0.6.2`'s full single-card decode throughput (`516.2 t/s` mean on `N=332`) on the **46.2 GB RadixArk NVFP4 + Q8_0 PLE** pack while keeping `864K` (`884,736`) `int8` KV, GPU dynamic vision, and zero lossy flags.

## Why this branch exists
Upstream `v0.7.0`–`v0.7.2` introduced a ~9–13% decode regression (`450.5–470.0 t/s` vs `515.8 t/s`) on packs with `Q6_K`/`Q8_0` dense projections and `BF16` hyper-connections (see upstream `#1587`), while the smaller `34.4 GB` `IQ4_NL` PLE pack loses 4–7 pp on `bfcl_v4` tool calling (`75.8–79.2%` vs `81.7–83.3%`). This branch backports safe `serve/` and host-side fixes without touching the `v0.6.2` decode kernels.

## Artifact & Pack Details
- **Pack:** `Qwen4-35B-A3B-RadixArk-NVFP4.basalt` (`46,176,597,864` bytes / `43.0 GiB`)
- **SHA-256:** `ee4d78e1dddf6905fb0426b62c3d8fc91a5ff3e64a0a642cd7dbeffa0507aee6`
- **Composition:** Calibrated NVFP4 routed experts (`RadixArk/Qwen4-35B-A3B-NVFP4`), `Q6_K`/`Q8_0` dense projections, `BF16` hyper-connections, `21.8 GB` `Q8_0` PLE n-gram table (`--ple-io direct`, 0 VRAM / 0 RAM), bundled DFlash 2 (`--spec 8 --suffix-draft 2`) + MTP drafter, and BF16 vision tower.
- **License & Attribution:** Basalt engine code is MIT (`jesdga95/basalt`). `Qwen/Qwen4-35B-A3B` is Apache-2.0. `RadixArk/Qwen4-35B-A3B-Dflash2` omits a `LICENSE` file on Hugging Face; credit goes to Qwen, RadixArk, and `jesdga95/basalt`.

## Verified Benchmarks (RTX 5070 Ti 16 GB, 30 GiB RAM, `--kv int8 --max-context 884736 --spec 8 --suffix-draft 2 --vision dynamic --ple-row-cache 4194304 --conversation-cache-mib 1024 --conversation-cache-disk-mib 0 --vram-reserve-mib 384 --max-running 1`)

- **Python unit tests (`serve/tests`):** `1,929` passed, `0` failed.
- **Stage 2 (`N=332`, `0` HTTP errors):**

| Engine + Pack | Total (`N=332`) | `bfcl_v4` (`120`) | Mean Decode (`tg`) | Mean DFlash Acc | `820K` `pp` / `tg` | `12MP` Vision |
|---|---:|---:|---:|---:|---:|---|
| **`basalt-062-qol-072` + RadixArk (`46.2 GB`)** | **255/332 (76.8%)** | **98/120 (81.7%)** | **516.2 t/s** | 80.2% | 5,695 / 133.1 t/s | PASS |
| `basalt-062-qol` + RadixArk (`46.2 GB`, control) | 258/332 (77.7%) | 99/120 (82.5%) | 515.8 t/s | 79.9% | 5,696 / 133.0 t/s | 8,903 pp (PASS) |
| Upstream `v0.7.2` + RadixArk (`46.2 GB`) | 257/332 (77.4%) | 95/120 (79.2%) | 470.0 t/s (`-8.9%`) | 80.6% | 8,979 / 148.2 t/s | 10,893 pp (PASS) |
| Upstream `v0.7.2` + `09bc931b` (`34.4 GB` NVFP4) | 252/332 (75.9%) | 91/120 (75.8%) | 518.9 t/s | 80.4% | 11,688 / 150.5 t/s | 16,651 pp (PASS) |
| Upstream `v0.7.2` + `70435cde` (`61.9 GB` MXFP8) | — (S1 only) | — | 75–225 t/s (S1) | — | 2,021 / 22.1 t/s | 4,497 pp (PASS) |

## Build & Run

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="qwen4exp;inkling2"
cmake --build build -j4
```

Copy `deploy/16gb-qwen4/basalt_presets.example.json` and `deploy/16gb-qwen4/basalt.service.example`, update the pack/cache/API-key paths, and start `basalt serve`.
