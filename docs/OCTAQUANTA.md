# OctaQuanta (`ODCE8`) — Developer & User Guide

**OctaQuanta** is an **architecture-general** `llama.cpp` inference fork implementing **ODCE8** — Tier 1 2-bit (`E8/4E8`) and 3-bit (`E8/8E8`) **E8 Voronoi lattice vector quantization**, plus Tier 2 Gaussian-matched **QuIP# `E8P12`** (`2.0 bpw`) and **QTIP Trellis-Coded Quantization** (`2.5` & `3.0 bpw`), all paired with a matrix-free Kronecker Randomized Hadamard Transform (`RHT`) and optional low-rank FP16 `H-SVD` residuals.

It works generically across **Dense and Mixture-of-Experts (MoE)** LLM architectures supported by `llama.cpp`, enabling large models to fit in significantly less VRAM with high accuracy and native fused GPU/CPU execution.

### Ecosystem Links
- **Inference Runtime (this repo):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp)
- **Strata Inference Fork (`.strata v1.1`, CUDA/ROCm/SYCL/Metal/CPU):** [`mhndayesh/octaquanta-Strata`](https://github.com/mhndayesh/octaquanta-Strata) (`odce8-q4lite` branch)
- **Strata Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata)
- **Pre-Quantized Models (Hugging Face Collection):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta) *(one repository per base model holding all its OctaQuanta variants)*
- **Quantization & GGUF Export Toolkit:** [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta) *(companion Python package — kept separate so this C/C++/HIP/CUDA fork stays lean and easy to rebase onto upstream `ggml-org/llama.cpp`)*
- **AI Agent Setup Guide:** **[`docs/AGENT_SETUP.md`](AGENT_SETUP.md)** *(copy-paste prompt + cross-vendor decision tree for AMD, NVIDIA, Intel, Apple Silicon, and CPU)*
- **Underlying Research & ODC Paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)

---

## Table of Contents

1. [How OctaQuanta (`ODCE8`) Quantization Works](#how-octaquanta-odce8-quantization-works)
2. [Architecture-General Integration](#architecture-general-integration)
3. [Reference Model Variants & Verified Benchmarks](#reference-model-variants--verified-benchmarks)
4. [Building from Source](#building-from-source)
5. [Running Models](#running-models)
6. [Runtime Environment Variables](#runtime-environment-variables)
7. [Developer Specification (GGML / GGUF Format)](#developer-specification-ggml--gguf-format)
8. [Codebase Map](#codebase-map)
9. [Syncing with Upstream `llama.cpp`](#syncing-with-upstream-llamacpp)

---

## How OctaQuanta (`ODCE8`) Quantization Works

Standard scalar quantization rounds each weight individually. OctaQuanta jointly quantizes **8-dimensional weight vectors** on the **E8 lattice**, which has the densest sphere packing in 8 dimensions:

1. **Kronecker Randomized Hadamard Transform (`RHT`)**
   - Applies an orthogonal sign flip + fast Hadamard transform (`O(d log d)`, zero extra weight matrix) to spread outlier coordinates evenly across each weight block.
   - Supported dimensions: any positive integer `d = m × 2^k` where `m ∈ {1, 3}` (enforced consistently across forward and inverse transforms in both CPU and GPU backends).
2. **8D Lattice & Trellis Vector Quantization**
   - **Tier 1 (`E8` Voronoi):** `ODCE8_3B` (`44`, `3.03125 bpw`, `194 B/512 w`), `ODCE8_2B` (`45`, `2.03125 bpw`, `130 B/512 w`), and `ODCE8_3B_128` (`46`, `3.125 bpw`, `50 B/128 w` with fused 128-pt inverse RHT on CPU decode).
   - **Tier 2 (Gaussian-Matched, `QK=256` with `fp16 D + 4× u8` per-64 sub-scales):**
     - **`ODCE8_E8P12` (`47`, `2.0 bpw`, `70 B/256 w`):** Exact QuIP# `E8P12` (`65,536/65,536` unique points, `2 KiB` LDS bit-31 parity LUT).
     - **`ODCE8_QTIP25` (`48`, `2.5 bpw`, `86 B/256 w`):** QTIP TCQ (`K=5`, `S=256` trellis, `256 B` Gaussian `int8` LUT + 4-op ALU hash).
     - **`ODCE8_QTIP30` (`49`, `3.0 bpw`, `102 B/256 w`):** QTIP TCQ (`K=6`, `S=256` trellis, `256 B` Gaussian `int8` LUT + 4-op ALU hash).
3. **Optional Low-Rank FP16 `H-SVD` Residual**
   - Sensitive dense projections can store compact low-rank factors `A` (`[r, out]`, `F16`) and `B` (`[in, r]`, `F16`).
   - Computed inside a fused epilogue: `y = RHT_inv(W_e8 @ RHT(x)) + A @ (B @ x)`.
4. **Native Fused Execution & Runtime Optimizations**
   - Weights stay compressed in VRAM and decode directly in registers/WMMA.
   - **Tier 2 decode/prefill:** Template-specialized zero-spill `RB=1` pre-quantized `Q8_G64` MoE decode (`E8P12 Dec1 154.2 → 92.8 µs`), portable `odce8_dp4a` + RDNA4 `WMMA_I8` prefill (`2.5–3.1×` `PF128`), and `NT=1..4` multi-token weight reuse for `lm_head` & MTP verification.
   - **`S-004` Tiered `lm_head` (`ODCE8_TIERED_HEAD=32768`):** 3-slice `INT8` hot + `Q4_G64` cold + `INT8` special tail (`926 → 558 µs`, `1.65×` faster, `0.00` WT2 PPL loss).
   - **`S-005` `Q4_G64` MTP Draft Head (`ODCE8_MTP_HEAD_Q4=1`):** `498.7 µs` (`1.86×` faster) paired with device-resident `pending_h` (`llama_copy_embeddings_nextn_row` async D2D copy, `Mix` `MTP n=2: 110.99 → 112.05 t/s`).
   - **Multi-GPU `-sm layer` (`T-017`):** `odce8_rht_signs_by_buft` allocates one `I8` sign copy per unique device buffer type + CPU (matching `prism.hadamard.signs`), fixing cross-GPU logit corruption (`QTIP-3.0` 2× GPU PPL `285015.85 → 7.2318`, `tg128` `27.48 → 77.36 t/s`, **`2.82×`** faster).
   - On NVIDIA CUDA, uses portable `width=32` warp primitives with full `F16`/`BF16`/`F32` conversion support; on CPU, runs universal `ggml_vec_dot_odce8_*_f32` kernels (`-ngl 0 --no-repack`).

---

## Architecture-General Integration

No model-specific edits are required to run a new architecture with OctaQuanta weights:

- **Dynamic RHT signs (`src/llama-model.cpp`):** `load_tensors_odce8()` scans GGUF metadata and loads *every* `odce8.rht_signs.<dim>` KV array present (any supported dimension `d`).
- **Thread-safe Engram signs (`ggml/src/ggml-quants.c`):** `odce8.engram_rht_signs` is reference-counted across loaded models, rejecting conflicting sign vectors instead of corrupting an already-loaded model.
- **Automatic `H-SVD` residuals (`src/llama-model.cpp`):** `create_tensor()` automatically attaches `<weight>.odc_a` / `<weight>.odc_b` whenever present on any `ODCE8_3B` or `ODCE8_2B` 2D projection.
- **Automatic mixed `2B`/`3B` MoE experts (`src/llama-model.cpp`, `src/llama-graph.cpp`):** `create_tensor()` automatically detects `.weight_2b` alongside `ffn_{gate,up,down}_exps.weight`, and the shared `build_moe_ffn()` path dispatches fused `ODCE8` MoE kernels (using a 1-launch fused softmax router fast-path when eligible, or the architecture's standard gating/grouping/biases otherwise).
- **Full LoRA compatibility (`src/llama-graph.cpp`):** `build_lora_mm()` applies active LoRA adapters on top of the base `ODCE8` (+ `H-SVD`) output using the unrotated input.

---

## Reference Model Variants & Verified Benchmarks

The first verified reference suite uses **`Qwen4-35B-A3B`** (40-layer hybrid MoE) packaged in 5 OctaQuanta variants (2 GGUF shards each; large Engram/PLE lookup table lives in host RAM/SSD while active model weights fit on a single 16 GB GPU).

| Variant | Total Size (GiB) | Layout |
| --- | ---: | --- |
| **`OQ2_3_Compact`** | `22.32` | Mixed 2-bit/3-bit experts (`~12.6 GiB` active GPU footprint) |
| **`OQ3_UltraSmall`** | `21.87` | 3-bit experts + `ODCE8_3B_128` compressed CPU Engram/PLE table |
| **`OQ3_Light`** | `24.68` | 3-bit experts + compact INT4-class dense/dict weights |
| **`OQ3_Balanced`** | `25.15` | 3-bit experts + balanced dense weights |
| **`OQ3_HQ`** | `33.87` | 3-bit experts + `Q8_0` dense projections (use `-ctk q8_0 -ctv q8_0` on 16 GB GPUs) |

Measured on **1× 16 GB AMD Radeon RX 9070 XT (`gfx1201`)** vs **2× RX 9070 XT Unsloth `UD-Q4_K_M` (`-sm layer`)**.
- **WikiText-2 Perplexity:** `llama-perplexity`, `-c 512 --chunks 60` (`30,720` tokens)
- **GSM8K (`50q`):** greedy `temp=0.0`, `enable_thinking=False` (`MTP(2)` enabled for OctaQuanta)
- **16-Prompt Smoke Suite:** 8 Python live unit tests, 4 Math, 2 Logic, 2 SQL/JSON (`temp=0.0`, `enable_thinking=False`)

| Model | GPUs | WT2 PPL | `ΔPPL` vs Q4 | `GSM8K (50q)` | 16-Prompt *(loops)* | `pp128` (`t/s`) | `pp512` (`t/s`) | `tg128` (`t/s`) | `MTP(2)` Dec (`t/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`OQ2_3_Compact`** (`ODCE8_HOT_CACHE_MB=auto`) | **1** | `8.0946 ± 0.1797` | `+0.93` (`+13.0%`) | `45/50` (`90.0%`) | **`16/16`** (`0`) | `1039.93–1047.66` | `1722.45–1723.88` | `71.92–72.28` | **`99.93`** |
| **`OQ3_HQ`** (`ODCE8_HOT_CACHE_MB=auto`, `-ctk/-ctv q8_0`) | **1** | **`7.5018 ± 0.1653`** | **`+0.34` (`+4.7%`)** | `46/50` (`92.0%`) | **`16/16`** (`0`) | **`1241.29`** | `1606.29–1957.39` | **`82.30–85.63`** | **`81.16`** |
| **`OQ3_Balanced`** | **1** | `7.5597 ± 0.1668` | `+0.40` (`+5.5%`) | `47/50` (`94.0%`) | **`16/16`** (`0`) | `918.41` | `1569.47` | `65.09` | `74.38` |
| **`OQ3_UltraSmall`** | **1** | `7.5750 ± 0.1673` | `+0.41` (`+5.8%`) | **`49/50` (`98.0%`)** | **`16/16`** (`0`) | `797.58` | `1361.64` | `63.24` | `70.56` |
| **`OQ3_Light`** | **1** | `7.8506 ± 0.1746` | `+0.69` (`+9.6%`) | `48/50` (`96.0%`) | **`16/16`** (`0`) | `922.18` | `1570.21` | `66.38` | `63.08` |
| Unsloth `UD-Q4_K_M` *(baseline)* | 2 | `7.1628 ± 0.1558` | `0.00` (`0.0%`) | `47/50` (`94.0%`) | `16/16` (`0`) | `742.69` | `1260.75` | `62.29–74.19` | — |

### Tier 2 (`v4`) Benchmarks & WikiText-2 PPL (`Qwen4-35B-A3B`)

Exact `wikitext-2-raw-v1` test split (`60 × 512` tokens, second-half `256..511`, `n=15,360` scored tokens) with `ODCE8_TIERED_HEAD=32768`, `ODCE8_MTP_HEAD_Q4=1` on RX 9070 XT (`gfx1201`):

| Model | GPUs | Shard-1 (GiB) | WT2 PPL (`± SE`) | `ΔPPL` vs FP8 | `ΔPPL` vs Q4 | `pp512` (`t/s`) | `tg128` (`t/s`) | `MTP(2)` Dec (`Accept %`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Official `Qwen4-35B-A3B-FP8`* | 1 | `56.03` *(full)* | `7.2061 ± 0.1576` | `0.0000` | `+0.0433` | — | — | — |
| *Unsloth `UD-Q4_K_M`* | 2 | `22.04` | `7.1628 ± 0.1558` | `-0.0433` | `0.0000` | `1260.75` | `62.29–74.19` | — |
| **`qwen4_v4_qtip30_mtp25`** | 2 | `15.12` | **`7.2318 ± 0.1571`** | **`+0.0257`** (`+0.36%`) | **`+0.0690`** | `1782.46` | `77.36` | `48.69` (`26.8%`) |
| **`qwen4_v4_qtip25`** (`Q5_K` / `mtp25`) | **1** | `13.51` / `13.25` | **`7.3402 ± 0.1602`** | `+0.1341` (`+1.86%`) | `+0.1774` | **`2210.29`** / `1844.15` | `96.55` / `94.56` | `100.17` (`57.9%`) / `91.78` |
| **`qwen4_v4_mix_e8p12_qtip30`** (`Q5_K` / `mtp25`) | **1** | `13.36` / `13.09` | `7.4689 ± 0.1619` *(S-004)* | `+0.2628` (`+3.65%`) | `+0.3061` | `1962.34` / `1910.35` | `97.33` / `98.99` | **`112.05`** (`67.3%`) / `103.34` |
| **`qwen4_v4_e8p12_mtp25`** | **1** | **`11.37`** | `7.7112 ± 0.1688` | `+0.5051` (`+7.01%`) | `+0.5484` | `1976.66` | **`100.40`** | `106.63` (`61.5%`) |

*(Full `Q8_0` head on `Mix` scored `7.4785 ± 0.1624` — confirming `S-004` tiered 32k `lm_head` has zero PPL loss.)*

### Notes & Recommendations

- **Tier 2 (`v4`) variant selection (recommended):**
  - **`qwen4_v4_e8p12_mtp25`** (`11.37 GiB` s1, 1× 16 GB GPU): Fastest plain decode (`100.40 t/s`) & smallest footprint (`106.63 t/s` MTP(2), `7.7112` WT2 PPL — beats old Tier 1 `OQ2_3_Compact` by `-0.38` PPL).
  - **`qwen4_v4_mix_e8p12_qtip30`** (`13.09–13.36 GiB` s1, 1× 16 GB GPU): Best all-rounder (`112.05 t/s` MTP(2) with `Q5_K blk.40`, `7.4689` WT2 PPL with `S-004` tiered 32k head).
  - **`qwen4_v4_qtip25`** (`13.25–13.51 GiB` s1, 1× 16 GB GPU): Best single-GPU WT2 PPL (`7.3402`, `+0.1341` vs FP8) and fastest prefill (`pp512=2210.29 t/s`).
  - **`qwen4_v4_qtip30_mtp25`** (`15.12 GiB` s1, 2× 16 GB `-sm layer`): Near-lossless quality (**`7.2318`** WT2 PPL, `+0.0257` vs official FP8) at `77.36 t/s` `tg128`.
- **INT8 dictionary advantage (Tier 1):** Keeping the embedding / `lm_head` dictionary in `INT8` (`OQ3_UltraSmall` `7.5750` PPL, `OQ3_Balanced` `7.5597` PPL) saves **`~0.28–0.30` PPL** over the `INT4` dictionary in `OQ3_Light` (`7.8506` PPL).
- **Variant selection:** **`OQ3_HQ`** for best quality (`+4.7%` PPL vs `UD-Q4_K_M`, `92.9 t/s` GSM8K); **`OQ3_UltraSmall`** for best disk-size-to-quality ratio (`21.87 GiB`, `49/50` = `98.0%` GSM8K); **`OQ3_Balanced`** for balanced 3-bit quality/speed; **`OQ2_3_Compact`** for lowest active VRAM (`12.45 GB`) and highest single-GPU headroom (`99.93 t/s` MTP(2) peak).
- **Thinking mode (`<think>`):** Quick smoke-verified on `OQ2_3_Compact` (`llama-server`, `enable_thinking=True`, `temp=0.0`, `max_tokens=1024`) — cleanly generated reasoning (`562` completion tokens, `finish_reason=stop`, `80.5 t/s`, `324/474` MTP(2) draft acceptance) and answered `$0.05` on the bat-and-ball test. Quantization calibration and primary benchmarks were run in non-thinking mode; long multi-thousand-token `<think>` chains are still lightly tested.

> Stock `llama.cpp` builds and unmodified GUIs (such as stock LM Studio) do not recognize `GGML_TYPE_ODCE8_*` tensor types yet. Use `llama-server`, `llama-cli`, or `llama-bench` built from this fork.

---

## 1-Click Prebuilt Release & Auto-Detect Launcher

No compiler required on Windows — grab the latest prerelease from **[GitHub Releases (`v0.1.0-experimental`)](https://github.com/mhndayesh/octaquanta-llama.cpp/releases/tag/v0.1.0-experimental)**:

| Asset | Target Hardware | Contents |
| --- | --- | --- |
| `octaquanta-llama-v0.1.0-win-x64-rocm-gfx1201.zip` | AMD Radeon RX 9070 / 9070 XT (`gfx1201`) | `bin/rocm/` (with bundled ROCm runtime DLLs) + `bin/cpu/` AVX2 fallback + 1-click launcher |
| `octaquanta-llama-v0.1.0-win-x64-cpu-avx2.zip` | Universal Windows x86-64 CPU (AVX2) | `bin/cpu/` + 1-click launcher |

1. Extract the zip anywhere.
2. Double-click **`Start-OctaQuanta-Chat.bat`**.
3. The launcher detects your CPU, RAM, and GPU, picks the best backend, lets you choose a local `.gguf` or download any `Qwen4-35B-A3B` variant from Hugging Face (`curl.exe -L -C -` with resume), applies tuned flags (`ODCE8_HOT_CACHE_MB=auto`, `MTP(2)`, and `-ctk/-ctv q8_0` for `OQ3_HQ` on `<= 16.5 GiB` GPUs), waits for `/health`, and opens `http://127.0.0.1:8080` in your browser.

For source builds (NVIDIA CUDA, older AMD `gfx*` arches, or Linux/macOS):
- **Windows:** `scripts\octaquanta\octaquanta-build.ps1` (auto-detects VS2022/2019, CMake, Ninja, `nvcc`, or ROCm SDK)
- **Linux / macOS:** `scripts/octaquanta/octaquanta-launch.sh` (auto-detects NVIDIA/ROCm/Metal/CPU and builds if `llama-server` is missing)

---

## Building from Source

### AMD ROCm (Linux)

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DGGML_HIP_GRAPHS=ON \
  -DAMDGPU_TARGETS=gfx1201 \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release --target llama-server llama-cli llama-bench -j
```

*(Replace `gfx1201` with your GPU architecture if different, e.g. `gfx1100`, `gfx942`.)*

### AMD ROCm (Windows — Clang + Ninja)

Initialize VS2022 Build Tools (`vcvars64.bat`), set `ROCM_ROOT` to your ROCm SDK directory (`<ROCM_ROOT>`), and ensure `<ROCM_CORE_BIN>` / `<ROCM_ROOT>/bin` / `<ROCM_ROOT>/lib/llvm/bin` are on `PATH`.

```bat
cmake -S . -B build-hip-win -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER="<ROCM_ROOT>/lib/llvm/bin/clang.exe" ^
  -DCMAKE_CXX_COMPILER="<ROCM_ROOT>/lib/llvm/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER="<ROCM_ROOT>/lib/llvm/bin/clang++.exe" ^
  -DCMAKE_LINKER="<ROCM_ROOT>/lib/llvm/bin/lld-link.exe" ^
  -DCMAKE_PREFIX_PATH="<ROCM_ROOT>" ^
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 ^
  -DGPU_TARGETS=gfx1201 ^
  -DAMDGPU_TARGETS=gfx1201 ^
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="<ROCM_ROOT>" ^
  -DCMAKE_HIP_FLAGS="--rocm-path=<ROCM_ROOT> --rocm-device-lib-path=<ROCM_ROOT>/lib/llvm/amdgcn/bitcode" ^
  -DGGML_HIP=ON ^
  -DGGML_HIP_GRAPHS=ON ^
  -DGGML_HIP_NO_VMM=ON ^
  -DGGML_CUDA_NO_PEER_COPY=ON ^
  -DGGML_CUDA_FA_ALL_QUANTS=OFF ^
  -DGGML_NATIVE=OFF ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=ON ^
  -DLLAMA_CURL=OFF ^
  -DBUILD_SHARED_LIBS=OFF

cmake --build build-hip-win --target llama-server llama-cli llama-bench -j 12
```

> **Runtime tip (Windows):** Add your ROCm runtime DLL directory (e.g., `_rocm_sdk_core/bin`) to `PATH` when launching from a fresh shell.

### NVIDIA CUDA (Linux & Windows)

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release --target llama-server llama-cli llama-bench -j
```

*(On multi-GPU Windows WDDM setups, add `-DGGML_CUDA_NO_PEER_COPY=ON`.)*

### Universal CPU (x86 / ARM)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release --target llama-server llama-cli llama-bench -j
```

Run with `-ngl 0 --no-repack`.

---

## Running Models

### `llama-server` (Web Chat UI + OpenAI API)

```bash
./build/bin/llama-server \
  -m <path/to/model.gguf> \
  -ngl 99 -c 4096 \
  --host 127.0.0.1 --port 8080
```

For models that include native MTP layers (e.g., `Qwen4-35B-A3B`), add `--spec-type draft-mtp --spec-draft-n-max 2`.
For **`OQ3_HQ`** on a 16 GB GPU, add `-ctk q8_0 -ctv q8_0`.

### `llama-cli` & `llama-bench`

```bash
./build/bin/llama-cli -m <path/to/model.gguf> -ngl 99 -c 4096 -p "Explain the E8 lattice in two sentences."
./build/bin/llama-bench -m <path/to/model.gguf> -ngl 99 -p 128,512 -n 128 -r 3
./build/bin/llama-cli -m <path/to/model.gguf> -ngl 0 --no-repack -c 2048 -n 64 -p "Hello"
```

---

## Runtime Environment Variables

| Variable | Default | Values / Description |
| --- | --- | --- |
| `ODCE8_HOT_CACHE_MB` | `auto` | `auto`, `0` (disabled), or integer MiB. Bit-exact pre-decoded `int8` hot-weight VRAM cache (2.4 GiB WDDM safety margin, graph-capture safe, auto-invalidated on buffer free/tensor write). |
| `ODCE8_HOT_CACHE_MODE` | `all` | `all` \| `dense` \| `moe` — controls which projections populate the `int8` hot-weight cache. |
| `ODCE8_TIERED_HEAD` | **`32768`** | Auto-enabled `S-004` 3-slice tiered `lm_head` (`INT8` hot + `Q4_G64` cold + `INT8` special tail; `1.65×` faster, `0.00` PPL loss). Set `0` to disable. |
| `ODCE8_MTP_HEAD_Q4` | **`1`** | Auto-enabled `S-005` `Q4_G64` MTP draft head (`1.86×` faster draft head). Set `0` to disable. |
| `ODCE8_WMMA_I8` | `1` | Enables portable INT8 activation quantization + RDNA4 INT8 WMMA prefill (`0` uses FP16 WMMA). |
| `ODCE8_MOE_MIN_WEIGHT` | `0.00` | Lossless by default (`0.00`). Opt-in MoE router weight pruning threshold. |
| `ODCE8_MOE_MIN_K` | `1` | Minimum active experts kept when `ODCE8_MOE_MIN_WEIGHT > 0`. |
| `ODCE8_PROFILE` | unset | Set to `1` to print per-op GPU timing telemetry for ODCE8 kernels. |
| `ODCE8_PROFILE_JSON` | unset | File path for structured JSON profiling telemetry when `ODCE8_PROFILE=1`. |
| `ODCE8_GRAPH_STATS` | unset | Set to `1` to print CUDA/HIP graph capture and launch statistics. |

---

## Developer Specification (GGML / GGUF Format)

### Tensor Types (`ggml/include/ggml.h`, `ggml/src/ggml-common.h`)

| Enum | ID | Block (`QK`) | Bytes / Block | Effective bpw | Struct Layout |
| --- | ---: | ---: | ---: | ---: | --- |
| `GGML_TYPE_ODCE8_3B` | `44` | `512` | `194` | `3.03125` | `ggml_half d; uint8_t qs[192];` — 64× 24-bit `E8/8E8` Voronoi codes |
| `GGML_TYPE_ODCE8_2B` | `45` | `512` | `130` | `2.03125` | `ggml_half d; uint8_t qs[128];` — 64× 16-bit `E8/4E8` Voronoi codes |
| `GGML_TYPE_ODCE8_3B_128` | `46` | `128` | `50` | `3.125` | `ggml_half d; uint8_t qs[48];` — 16× 24-bit `E8/8E8` Voronoi codes (+ 128-pt `RHT_inv` on CPU decode) |
| `GGML_TYPE_ODCE8_E8P12` | `47` | `256` | `70` | `2.1875` | `fp16 D; u8 sub[4]; u8 qs[64];` — QuIP# `E8P12` (`65,536` unique points, 2 KiB LDS LUT) |
| `GGML_TYPE_ODCE8_QTIP25` | `48` | `256` | `86` | `2.6875` | `fp16 D; u8 sub[4]; u8 qs[80];` — QTIP TCQ `K=5` (`S=256` trellis, 256 B Gaussian LUT) |
| `GGML_TYPE_ODCE8_QTIP30` | `49` | `256` | `102` | `3.1875` | `fp16 D; u8 sub[4]; u8 qs[96];` — QTIP TCQ `K=6` (`S=256` trellis, 256 B Gaussian LUT) |

### Custom GGML Ops (`ggml/include/ggml.h`)

- `GGML_OP_ODCE8_RHT` — matrix-free Kronecker Randomized Hadamard Transform (`inv=0` forward, `inv=1` inverse)
- `GGML_OP_ODCE8_RHT_SWIGLU_RHT` — fused inverse RHT → SwiGLU → forward RHT for MoE intermediate activations
- `GGML_OP_ODCE8_MOE_GATE_UP` — fused MoE gate+up matmul supporting homogeneous `ODCE8_3B` or mixed `3B`/`2B` experts
- `GGML_OP_ODCE8_MOE_DOWN_ACCUM` — fused MoE down projection + weighted accumulation supporting homogeneous or mixed `3B`/`2B` experts
- `GGML_OP_ODCE8_MOE_ROUTER` — fused 1-warp softmax top-K router (with opt-in `ODCE8_MOE_MIN_WEIGHT` / `ODCE8_MOE_MIN_K`)
- `GGML_OP_ODCE8_RHT_INV_ADD_HSVD` — fused inverse RHT + low-rank FP16 H-SVD residual add (`y = RHT_inv(y_rot) + A @ B @ x`)

### GGUF Metadata Keys & Auxiliary Tensors

- **Metadata KV arrays (`int8[]`):**
  - `odce8.rht_signs.<dim>` — RHT sign vectors for any supported dimension `d = m × 2^k`, `m ∈ {1, 3}` (loaded dynamically into `llama_model::odce8_rht_signs`)
  - `odce8.engram_rht_signs` — optional 128-element sign vector for `ODCE8_3B_128` CPU decode (refcounted across models)
- **Auxiliary tensor suffixes:**
  - `<weight>.odc_a` (`[r, out]`, `F16`) and `<weight>.odc_b` (`[in, r]`, `F16`) — optional low-rank H-SVD residual factors
  - `ffn_{gate,up,down}_exps.weight_2b` (`[.., n_cold]`, `ODCE8_2B`) — optional cold-expert 2-bit split paired with `weight` (`[.., n_hot]`, `ODCE8_3B`)

---

## Codebase Map

Total delta vs upstream `ggml-org/llama.cpp` (`9c6a37d`): **~20 files** (core logic isolated in `odce8.cu`).

| Area | Files | Purpose |
| --- | --- | --- |
| Core types & ops | `ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml.c`, `ggml/src/ggml-quants.{h,c}` | `ODCE8_*` type IDs, block structs, refcounted Engram signs, CPU reference quant/dequant, op constructors with RHT-dim & contiguity checks |
| CPU backend | `ggml/src/ggml-cpu/ggml-cpu.{c,cpp}`, `ggml/src/ggml-cpu/ops.{h,cpp}`, `ggml/src/ggml-cpu/quants.{h,c}` | `ggml_vec_dot_odce8_*_f32`, safe `GGML_OP_ADD` guard, atomic router config, CPU implementations of all 6 ops |
| GPU backend (CUDA/HIP) | `ggml/src/ggml-cuda/odce8.{cuh,cu}`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/mm.cu`, `ggml/src/ggml-cuda/convert.cu` | E8/4E8 LUT, low-VGPR 3-bit dot, warp FWHT RHT, RDNA4 INT8/FP16 WMMA prefill, F16/BF16/F32 converters, lifetime-safe `int8` hot-weight cache |
| General model & graph | `src/llama-model.{h,cpp}`, `src/llama-graph.cpp`, `src/models/qwen4exp.cpp` | Per-`buft` `odce8_rht_signs_by_buft` multi-GPU signs, auto H-SVD / `weight_2b` loading, shared `build_moe_ffn` & LoRA-safe `build_lora_mm`, `qwen4exp` shared-expert RHT reuse |
| Device-resident MTP | `include/llama.h`, `src/llama-context.{h,cpp}`, `common/speculative.cpp` | `llama_copy_embeddings_nextn_row` async D2D `ggml_view_2d` copy + `ev_h_nextn_written` sync + `pending_in_dev` in `common_speculative_impl_draft_mtp` |

---

## Syncing with Upstream `llama.cpp`

```bash
git remote -v              # origin = mhndayesh/octaquanta-llama.cpp, upstream = ggml-org/llama.cpp
git fetch upstream
git checkout octaquanta
git rebase upstream/master
```
