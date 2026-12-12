# Basalt v0.6.2+QoL-072 — Qwen4-35B-A3B (16 GB Blackwell)

> **TL;DR:** `516.2 tok/s` average decode (`N=332`), `864K` (`884,736`) `int8` KV context, `81.7%` tool calling (`BFCL v4`), GPU vision, zero lossy flags — on a 16 GB RTX 5070 Ti (`13.5 GiB` VRAM + `5.9 GiB` RAM).

- **Engine:** `v0.6.2` (`6f472f6`) + **9 `v0.7.1` QoL** + **12 `v0.7.2` bug-fix/QoL backports** (`1,929` unit tests PASS)
- **Pack:** [`omkardamame/Qwen4-35B-A3B-RadixArk-NVFP4-Basalt`](https://huggingface.co/omkardamame/Qwen4-35B-A3B-RadixArk-NVFP4-Basalt) (`46.2 GB`, SHA-256 `ee4d78e1dddf6905fb0426b62c3d8fc91a5ff3e64a0a642cd7dbeffa0507aee6`)

---

## Quick Start (5 Steps)

### 1. Clone & Build
```bash
git clone https://github.com/omkardamame/basalt-062-qol-072.git
cd basalt-062-qol-072
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="qwen4exp;inkling2"
cmake --build build -j4
```

### 2. Python Environment (`basalt serve` wrapper)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Download & Verify Pack (`46.2 GB`)
```bash
.venv/bin/pip install huggingface_hub
.venv/bin/hf download omkardamame/Qwen4-35B-A3B-RadixArk-NVFP4-Basalt Qwen4-35B-A3B-RadixArk-NVFP4.basalt --local-dir ./models
echo "ee4d78e1dddf6905fb0426b62c3d8fc91a5ff3e64a0a642cd7dbeffa0507aee6  ./models/Qwen4-35B-A3B-RadixArk-NVFP4.basalt" | sha256sum -c -
```

### 4. Configure
```bash
cp deploy/16gb-qwen4/basalt_presets.example.json basalt_presets.json
```
Edit `basalt_presets.json`:
- Set `"model"` to the absolute path of `./models/Qwen4-35B-A3B-RadixArk-NVFP4.basalt`.
- Set `"expert-profile-save"` to a writable path (e.g. `~/.cache/basalt/qwen4.prof`), or remove that key.

### 5. Run & Verify
```bash
./bin/basalt serve --config ./basalt_presets.json --python ./.venv/bin/python3
```
Check health in another terminal:
```bash
curl -s http://127.0.0.1:8080/health
```
*(Optional systemd unit template: `deploy/16gb-qwen4/basalt.service.example`.)*

---

## Why This Setup?

- **Why `v0.6.2+QoL-072` over upstream `v0.7.0–v0.7.2`:** Upstream `v0.7.x` loses ~9–13% decode speed (`442–470 tok/s` vs `516 tok/s`) on packs with `Q6_K` dense weights and `BF16` hyper-connections (upstream `#1587`). This fork keeps `v0.6.2` decode kernels untouched while backporting safe `v0.7.1`/`v0.7.2` fixes.
- **Why `46.2 GB` RadixArk over `34.4 GB` NVFP4:** Shrinking to `34.4 GB` compresses the 20.5B n-gram table (PLE) to 4.5-bit (`IQ4_NL`) and hyper-connections to `FP8`, dropping `BFCL v4` tool calling by 3.3–7.5 pp (`75.8–79.2%` vs `81.7–83.3%`).

---

## Verified Benchmarks (RTX 5070 Ti 16 GB, `N=332`, `temperature=0`, `0` HTTP errors)

| Setup (Engine + Pack) | Overall (`N=332`) | Tool Calling (`BFCL v4`) | Coding (`LiveCodeBench v6`) | Math (`AIME 2025`) | Avg Decode |
|---|---:|---:|---:|---:|---:|
| **Basalt v0.6.2+QoL-072 + RadixArk (46.2 GB, This Repo)** | **255/332 (76.8%)** | **98/120 (81.7%)** | 13/30 (43.3%) | 25/30 (83.3%) | **516.2 tok/s** |
| Basalt v0.6.2+QoL + RadixArk (46.2 GB, Prior Baseline) | 258/332 (77.7%) | 99/120 (82.5%) | 13/30 (43.3%) | 26/30 (86.7%) | 515.8 tok/s |
| Basalt v0.6.2+QoL + `aktor-lab` Pack B-Q6K (46.2 GB) | 256/332 (77.1%) | 98/120 (81.7%) | 12/30 (40.0%) | 22/30 (73.3%) | 512.7 tok/s |
| Upstream v0.7.2 + RadixArk (46.2 GB) | 257/332 (77.4%) | 95/120 (79.2%) | **16/30 (53.3%)** | 25/30 (83.3%) | 470.0 tok/s |
| Upstream v0.7.2 + Official NVFP4 (34.4 GB) | 252/332 (75.9%) | 91/120 (75.8%) | 14/30 (46.7%) | **27/30 (90.0%)** | **518.9 tok/s** |

- **Long-context (`820K` fill):** `5,695 tok/s` prefill, `133.1 tok/s` decode (`PASS`).
- **12 MP Vision:** `PASS`.
- **Reasoning effort A/B (`high` vs `xhigh`, `N=76`):** Tied at `53/76 (69.7%)`.

## Licenses & Attribution
- **Basalt engine:** MIT (`jesdga95/basalt`)
- **Base model:** Apache-2.0 (`Qwen/Qwen4-35B-A3B`)
- **NVFP4 & DFlash 2 weights:** `RadixArk/Qwen4-35B-A3B-NVFP4` & `RadixArk/Qwen4-35B-A3B-Dflash2` (`Dflash2` omits a `LICENSE` file on Hugging Face)

## 2026-12-12 Update (`v0.6.2+QoL-073` + CUDA 13.5.1 + `PR #2366` & `PR #2362`)

- **7 `v0.7.3` agentic/tool/health backports:** `#1795` non-strict `additionalProperties` anti-loop fix, XML tool grammar fixes (`99ce33fdf`, `aa9651e3f`), Responses cut-off tool call & `allowed_tools` (`2ffd71e11`, `bfda9142f`), `//` config comments (`e77dcdc48`), `--health-loading 503` (`e4c59959f`).
- **2 unmerged perf PRs backported:** `PR #2366` (fixes off-by-one so `--suffix-draft` skips the DFlash 2 GPU launch on `--spec 8`, bit-identical greedy SHA) + `PR #2362` (retries short expert-cache regrow after deep-context KV shrink).
- **16 GB headless tuning:** `vram-reserve-mib: 192` (down from `384`), `conversation-cache-mib: 2048`, `health-loading: 503`, `Swap: 0B`, systemd `OOMScoreAdjust=-900`, `Nice=-10`, `LimitMEMLOCK=infinity`.
- **Verified gains on RTX 5070 Ti 16 GB (CUDA 13.5.1, `int8` KV, zero lossy flags):**
  - `code_fresh`: `411.9 → 455.8 t/s` (`+10.5%`), `math_xhigh`: `551.3 → 575.3 t/s` (`+4.4%`)
  - Long-context decode: `128K` `228.7 → 243.7 t/s` (`+6.6%`), `256K` `219.4 → 234.5 t/s` (`+6.9%`), `384K` `191.8 → 202.8–233.5 t/s` (`+5.7% to +21.8%`), `512K` `175.5 → 188.2 t/s` (`+7.2%`), `820K` needle (`PEREGRINE-9`) + 12MP vision PASS with `0` OOM.
  - Interleaved `PR #2366 + #2362` A/B/A: `suffix_edit` `589.4 → 595.5 t/s` (peak `604.6`, bit-exact SHA), blended agentic prompt `350.6 → 360.6 t/s` (`+2.8%`).
  - Quality gate: Stage 2 `N=332` `255/332 (76.8%, p=1.000)`, `bfcl_v4` A/B `98/120 (81.7%)` vs `94/120 (78.3%)` on `062-qol-072`.
  - Upstream `v0.7.3` (`int8` & `nvfp4` KV) benchmarked and rejected (`#1587` still open; `062-qol` leads by `+8% to +44%` decode across `0K–384K`).
