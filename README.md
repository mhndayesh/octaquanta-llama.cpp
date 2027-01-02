# OctaQuanta (`ODCE8`) — `llama.cpp` Fork

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange) [![HF Collection](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/collections/mhndayesh/octaquanta) [![HF Qwen4 GGUF](https://img.shields.io/badge/HF-Qwen4--35B%20GGUF-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) [![HF Qwen4 Strata](https://img.shields.io/badge/HF-Qwen4--35B%20Strata-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) [![HF Muse-1.5 GGUF](https://img.shields.io/badge/HF-Muse--1.5--30B%20GGUF-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF) [![HF Muse-1.5 Strata](https://img.shields.io/badge/HF-Muse--1.5--30B%20Strata-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata) [![GitHub OctaQuanta](https://img.shields.io/badge/GitHub-OctaQuanta-181717?logo=github)](https://github.com/mhndayesh/OctaQuanta) [![GitHub Strata Fork](https://img.shields.io/badge/GitHub-octaquanta--Strata-181717?logo=github)](https://github.com/mhndayesh/octaquanta-Strata)

![OctaQuanta (ODCE8) Tier 2 v5](docs/assets/octaquanta_v5_hero.png)

> [!WARNING]
> **Experimental:** OctaQuanta (`ODCE8`) is under active development. GGUF tensor layouts, kernel flags, and benchmarks may evolve.

> [!NOTE]
> **AMD CDNA, RDNA1, RDNA2 & RDNA3/3.5 Support (`T-021`/`T-022`) — No Real Non-RDNA4 Benchmarks Yet:**
> Full build & kernel support covers **AMD CDNA** (`gfx906`, `gfx90a`, `gfx942`), **RDNA1** (`gfx1010`), **RDNA2** (`gfx1030`–`gfx1036`, RX 6600–6950 XT), and **RDNA3 / RDNA3.5** (`gfx1100`–`gfx1103`, `gfx1151`, RX 7600–7900 XTX, Strix Halo) using the **exact same `v5` `.gguf` model files** (`6.25 KiB` LDS-tiled `dp4a` prefill on RDNA2, dual-arch `WMMA` on RDNA3/3.5, `-FatBuild` 9-arch support, Intel Arc SYCL/XPU auto-detect launcher).
> **Limitation:** **No real RDNA1/2/3 or CDNA hardware benchmarks have been measured yet** — all published live speed and PPL numbers were measured on **AMD RDNA4 (`RX 9070 XT`, `gfx1201`)**. Other arches were verified via cross-compilation, ISA inspection, and forced-kernel execution on RDNA4. Community benchmark reports are welcome.

An **architecture-general** `llama.cpp` inference fork adding native **OctaQuanta (`ODCE8`)** quantization — **Tier 1** 2-bit / 3-bit **E8 Voronoi lattice** (`GGML_TYPE_ODCE8_3B=44`, `2B=45`, `3B_128=46`), **Tier 2** Gaussian-matched **QuIP# `E8P12`** (`47`) & **QTIP TCQ** (`48/49`, `2.5` & `3.0 bpw`), and **4-bit `S4_K` (`GGML_TYPE_ODCE8_S4K=50`)** — with **Block-256 RHT** & **GeGLU** for **Dense, MoE, and DeepSeek MLA LLMs**.

### Published Flagship Models (Hugging Face)

All published model repositories live in the **[`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta)** Hugging Face collection *(one repo per base model containing all its OctaQuanta variants)*. Any other supported Dense, MoE, or MLA model can be quantized locally via `octaquanta-quantize` in [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta):

| Base Model | Type | Format | OctaQuanta Variants | Hugging Face Repo |
| --- | --- | --- | --- | --- |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | GGUF (`llama.cpp`) | 7 Tier 2 (`v5`) variants (11 folders: 4×2 + `fast_mix`, `ultra_lite`, `ultra`) | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) |
| **`Qwen4-35B-A3B`** | MoE (`35B-A3B`) | Strata (`.strata v1.1` & `v2`) | 7 Tier 2 (`v5`) `.strata` variants (incl. `fast_mix`, `ultra_lite`, `ultra`) + shared PLE & MTP *(pairs with [`mhndayesh/octaquanta-Strata`](https://github.com/mhndayesh/octaquanta-Strata))* | [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) |
| **`Muse-Glimmer-1.5-30B`** | Dense (`30B`) | GGUF (`llama.cpp`) | 5 `e4l4` variants (`s4k`, `qtip30`, `qtip_mix`, `qtip25`, `e8p12`) + `mmproj-F16` | [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF) |
| **`Muse-Glimmer-1.5-30B`** | Dense (`30B`) | Strata (`.strata v2`) | 5 `.strata v2` variants (`s4k`, `qtip30`, `qtip_mix`, `qtip25`, `e8p12`) + tokenizer/config | [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata) |

![Qwen4-35B-A3B Quality vs Size](docs/assets/bench_quality_vs_size.png)

![octaquanta-llama.cpp Speed Benchmarks](docs/assets/bench_llamacpp_speed.png)

![Usable 8K and 16K Real-Context Benchmarks](docs/assets/bench_context_8k_16k.png)

> **T-026 Flash Attention KV & 8K/16K Verification:** Vectorized `__align__(16)` `uint4` LUT loads (`odce8.cu`, `scratch_ops=0` on `gfx1030`/`gfx1100`/`gfx1201`) and compiled/verified all **10 valid Flash Attention KV pairs** (`f16`, `bf16`, `q8_0`, `q8_0-q4_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `f16-q8_0`, `q8_0-f16`). All 7 `v5` models passed **`5/5` buried needles at 3K, 8K (`7,135`-tok), and 16K (`14,855`-tok)** contexts (`0` echoes, `0` loops), with up to **`3,434 t/s` `pp16384`** (`q4_0` KV on `Ultra`). Full methodology, JSON & sanitized logs: [`OctaQuanta/audits/t026_logs/README.md`](https://github.com/mhndayesh/OctaQuanta/blob/main/audits/t026_logs/README.md).

### Dense Benchmarks — `Muse-Glimmer-1.5-30B` (`T-035` / `v0.5.1`)

Verified on `meta-models/Muse-Glimmer-1.5-30B` (27.85B Dense text LM, RX 9070 XT 16 GB, `gfx1201`, `-ngl 99 -fa 1 -ub 512 -r 2`; **always use `-ub 512` on Windows 16 GB WDDM** because `-ub 1024` triggers WDDM eviction). All 5 `e4l4` variants fit **100% in 16 GB VRAM** with zero `-ot` CPU offload, using Block-256 GPU RHT, `64×128` Dense WMMA, fused Dense FFN (`ggml_odce8_rht_act_rht_split`), pure 32-bit `__funnelshift_r` QTIP extractors, `BS=512` persistent pair-LUT decode (`dmode=5`), and persistent AutoTune v4 cache (`ODCE8_AUTOTUNE` / `OCTAQUANTA_CACHE_DIR`). Full report: [`OctaQuanta/benchmarks/T031_MUSE15_REPORT.md`](https://github.com/mhndayesh/OctaQuanta/blob/main/benchmarks/T031_MUSE15_REPORT.md).

| Variant (`e4l4`) | Size (GiB) | WikiText-2 `60×512` PPL | 1-GPU `pp512 / tg128` | 2-GPU `pp2048 / tg128` (`-sm layer -ts 1/1`) |
| --- | :---: | :---: | :---: | :---: |
| **Meta Official `INT4-Q4_K`** | `14.60` | `6.8444` | `1,494.0 / 37.7` | `2,173.2 / 31.2` |
| **`muse15_s4k`** | **`13.78`** (`-0.82`) | **`6.7764`** *(beats Meta!)* | `1,176.7 / 37.0` | `1,751.4 / 35.6` |
| **`muse15_qtip30`** | `10.87` (`-3.73`) | `6.9520` | `1,038.6 / 29.3` | `1,547.9 / 28.5` |
| **`muse15_qtip_mix`** | `10.19` (`-4.41`) | `7.0435` | `1,033.4 / 28.6` | `1,538.8 / 26.1` |
| **`muse15_qtip25`** | `9.42` (`-5.18`) | `7.2505` | `1,023.3 / 28.6` | `1,524.4 / 27.4` |
| **`muse15_e8p12`** | **`7.96`** (`-6.64`) | `8.0740` | **`1,247.1 / 42.4`** (`+12.5%` vs Meta) | `1,850.3 / 41.9` (`+34.2%` vs Meta) |

> **`T-040` / `T-041` (`v0.5.4`) Lossless Speedup Stack & Portability Fixes:** Adds per-graph `odce8_rht_cache` dedup, 1-VGPR odd-symmetric `QTIP` `reglut` (`dmode=6/7`, AutoTune `v5`, `llama_odce8_v5_*.cfg`), single-pass sliding QTIP edge decode + AVX2+FMA/NEON `vec_dot`/FWHT-256/`KT*I` MoE (`e8p12` 28t CPU `pp64` `34.96 → 39.19`, `tg16` **`0.35 → 0.70`, `2.00×`**), `32×68` Metal/SYCL tiled GEMM padding, file-scope `__constant__` QTIP half-LUT for strict `nvcc`, and `__aarch64__` guard on `vaddvq_f32`. Post-CR RX 9070 XT GPU 0: `e8p12` **`1,252.2 / 42.7`**, `s4k` `1,178.5 / 37.1`, `qtip30` `1,039.5 / 29.3` (`+3.3%` pp), `qtip_mix` `1,046.6 / 28.9`, `qtip25` `1,048.9 / 28.6` (`+3.2%` pp).

![Muse-Glimmer-1.5-30B Size & Quality vs. Meta BF16 and INT4-Q4_K](docs/assets/muse15_quality_vs_size.png)

![octaquanta-llama.cpp Muse-Glimmer-1.5-30B Speed vs. Meta INT4-Q4_K](docs/assets/muse15_llamacpp_speed.png)

#### Community NVIDIA Hardware Benchmark (`RTX 5070 Ti 16 GB`, `CUDA 13.1`, PR [#1](https://github.com/mhndayesh/octaquanta-llama.cpp/pull/1) by `@Aishor`)

Measured on Windows 11, driver `581.80`, `CUDA 13.1`, `llama-server`, **`32,768` ctx filled (`32,240` prompt + `512` gen)**, `-fa on -ub 512`, KV `f16`:

| Variant (`e4l4` GGUF) | Prompt (tok/s) | Generation (tok/s) | VRAM (MiB) | Notes |
| --- | :---: | :---: | :---: | --- |
| **`muse15_s4k`** | **`1,220`** | `46.6` | `14,586` | Best quality (`6.7764` PPL) |
| **`muse15_qtip30`** | `612` | `41.4` | `11,608` | `ODCE8_CUDA_IMMA=0`: `224` pp / `40.9` tg (**2.73× IMMA speedup**) |
| **`muse15_qtip_mix`** | `730` | `40.3` | `10,910` | Balanced Dense |
| **`muse15_qtip25`** | `894` | `38.4` | `10,118` | Compact Dense |
| **`muse15_e8p12`** | `1,118` | **`60.4`** | **`8,630`** | Fastest & smallest |

### What It Does & How It Works
Instead of rounding each weight independently like standard scalar quantization, OctaQuanta quantizes weights in **8-dimensional lattice groups**:
1. **Block-256 & Kronecker Randomized Hadamard Transform (`RHT`)** — a fast, matrix-free `O(d log d)` orthogonal rotation spreads outlier weights evenly across coordinates. **Block-256 RHT** (`odce8.rht_block_size = 256`) supports *any* dim divisible by 256 (with legacy full-dim `m × 2^k`, `m ∈ {1, 3}` retained for backward compatibility).
2. **8D E8 Voronoi Lattice Packing (`ODCE8_3B` / `ODCE8_2B`)** — packs 8 rotated weights jointly onto nested `E8/8E8` (**3.03125 bpw**) or `E8/4E8` (**2.03125 bpw**) Voronoi lattice points with GPTQ error feedback.
3. **Optional Low-Rank FP16 `H-SVD` Residual** — adds back the top singular directions (`y = RHT_inv(W_e8 @ RHT(x)) + A @ B @ x`) in a fused epilogue for sensitive dense projections.
4. **Native Fused Execution (No Full-Weight Materialization)** — decodes directly in registers/WMMA across **4 GPU backends + CPU**: AMD ROCm/HIP (`gfx1030..gfx1201` fat build, `T-023` `QTIP-2.5` 16 KiB pair-LUT + 256 B LDS `QTIP` prefill/decode, `T-024` SWAR `S4_K` + templated WMMA prefill giving up to **`2,388 t/s` `pp512` / `103.3 t/s` `tg128`** on `E8P12`, **`2,291 t/s` `pp512`** on `QTIP-2.5`, and **`2,184 t/s` `pp512` / `85.1 t/s` plain / `79.9 t/s` MTP2** on `Ultra` PPL `7.178`, `gfx1201` INT8 WMMA + 1× GPU HIP Graphs, `S-004` tiered `lm_head`, `S-005` `Q4_G64` MTP draft head, async D2D `h_nextn` persistence, and per-`buft` multi-GPU `-sm layer` RHT signs; multi-GPU Windows ROCm graphs intentionally off per `T-019`), NVIDIA CUDA (portable `width=32` warp kernels + Tensor Core INT8 IMMA on `sm_75+`, `ODCE8_CUDA_IMMA=0` to disable), Apple Silicon Metal (`ggml-metal/kernels/odce8.metal`, all 7 types `44..50` + all 6 ops + `32×32` `simdgroup_float8x8`), Intel Arc SYCL (`ggml-sycl/odce8.{hpp,cpp}`, all 7 types `44..50` + all 6 ops + SLM-tiled `32×32` GEMM), optional bit-exact `int8` hot-weight VRAM cache, and universal CPU fallback (`-ngl 0 --no-repack`).

### General Architecture Support (`T-028` / `T-031` / `T-032`)
Works generically for **Dense (`llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2`, `gemma3`, `muse_glimmer`), MoE (`qwen3_moe`, `mixtral`, `qwen4exp`), and DeepSeek MLA (`deepseek_v2`, `deepseek_v3`)** models — quantize any supported HF checkpoint with `octaquanta-quantize` in [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta):
- Supports **4-vendor native GPU execution (`T-032`)** via `.github/workflows/octaquanta-4vendor-ci.yml`: **AMD ROCm/HIP** (live-verified on RX 9070 XT `gfx1201`), **NVIDIA CUDA** (INT8 IMMA `sm_75+`, `ODCE8_CUDA_IMMA=0`, **community-verified on RTX 5070 Ti `CUDA 13.1`**, PR [#1](https://github.com/mhndayesh/octaquanta-llama.cpp/pull/1)), **Apple Silicon Metal** (`odce8.metal`, all 7 types `44..50` + 6 ops + `32×32` `simdgroup_float8x8`), and **Intel Arc SYCL** (`odce8.{hpp,cpp}`, all 7 types `44..50` + 6 ops + SLM-tiled `32×32` GEMM). *Verification status: AMD RDNA4 (`gfx1201`) is live-verified; NVIDIA CUDA IMMA (`octaquanta-llama.cpp`) is community-verified on RTX 5070 Ti (`CUDA 13.1`); Apple Metal, Intel SYCL, and non-RDNA4 AMD are host-emulated math-parity verified & CI-wired (awaiting community hardware validation).*
- Supports both **Block-256 RHT** (`odce8.rht_block_size = 256`, any dim divisible by 256) and legacy full-dim `m ∈ {1, 3} × 2^k` RHT, plus **GeGLU (`LLM_FFN_GELU`)** alongside SwiGLU in CPU/CUDA/HIP kernels
- Dense RDNA3/4 INT8 WMMA prefill (`64×128`/`128×128`), fused Dense FFN (`ggml_odce8_rht_act_rht_split`), pure 32-bit `__funnelshift_r` QTIP extractors, `BS=512` persistent pair-LUT decode (`dmode=5`), and persistent AutoTune v4 cache (`ODCE8_AUTOTUNE`, `OCTAQUANTA_CACHE_DIR`)
- Automatically loads any `odce8.rht_signs.<dim>` metadata key (per unique device `buft` + CPU) and refcounted `odce8.engram_rht_signs`
- Automatically attaches `.odc_a` / `.odc_b` H-SVD residuals to any `ODCE8_3B` / `ODCE8_2B` projection
- Automatically loads mixed hot-3-bit / cold-2-bit MoE experts (`.weight_2b`) and dispatches fused `ODCE8` MoE kernels in the shared `build_moe_ffn()` path (with full LoRA adapter and `cur_rot` guards)

### Companion Repositories
- **Pre-Quantized Models (Hugging Face Collection):** [`mhndayesh/octaquanta`](https://huggingface.co/collections/mhndayesh/octaquanta) *(one repository per base model containing all OctaQuanta variants)*
- **Strata Inference Fork (`.strata v1.1` & `v2`, CUDA/ROCm/SYCL/Metal/CPU):** [`mhndayesh/octaquanta-Strata`](https://github.com/mhndayesh/octaquanta-Strata) (`odce8-q4lite` branch)
- **Quantization, GGUF Export & Tooling:** [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta) *(keeps this C/C++/HIP/CUDA fork lean and easy to rebase onto upstream `ggml-org/llama.cpp`)*
- **Underlying Research & ODC Architecture Paper:** [`mhndayesh/AtomODM-on-demand-construct`](https://github.com/mhndayesh/AtomODM-on-demand-construct)

### 1-Click Prebuilt Download (Windows) & Auto-Detect Launcher

No compiler needed on Windows: download the latest zip from **[GitHub Releases (`v0.5.4`)](https://github.com/mhndayesh/octaquanta-llama.cpp/releases/tag/v0.5.4)**, extract it, and double-click **`Start-OctaQuanta-Chat.bat`**:

- **`octaquanta-llama-v0.5.4-win-x64-rocm-rdna234.zip`** — 9-arch AMD RDNA2/3/3.5/4 (`gfx1030..gfx1201`) with bundled ROCm runtime DLLs + built-in CPU (AVX2) fallback
- **`octaquanta-llama-v0.5.4-win-x64-cpu-avx2.zip`** — Universal x86-64 CPU (AVX2)

The launcher automatically detects your CPU, RAM, and GPU, selects the best backend (`rocm` / `cuda` / `sycl` / `cpu`), lets you pick a local `.gguf` or download any **`Qwen4-35B-A3B`** Tier 2 (`v5`) or **`Muse-Glimmer-1.5-30B`** (`e4l4`) variant directly from Hugging Face, applies tuned flags (`ODCE8_HOT_CACHE_MB=auto`, `ODCE8_AUTOTUNE=auto`, `-ub 512` for `Muse-Glimmer-1.5-30B` on Windows 16 GB WDDM, `MTP(2)` for `Qwen4`, and `-ctk/-ctv q8_0` for `qwen4_v5_qtip30` on 16 GB GPUs), starts `llama-server`, and opens the Web Chat UI in your browser.

On Linux/macOS (or to build from source on Windows for NVIDIA CUDA / other AMD GPUs), use the auto-detect scripts in `scripts/octaquanta/`:

```bash
# Linux / macOS auto-detect launch (auto-builds if needed)
./scripts/octaquanta/octaquanta-launch.sh
```

```powershell
# Windows source auto-build (auto-detects CUDA / ROCm / CPU)
.\scripts\octaquanta\octaquanta-build.ps1
```

### Quickstart (Manual Build)

```bash
# Build (AMD ROCm example — see docs/OCTAQUANTA.md for Windows, CUDA, and CPU)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS=gfx1201
cmake --build build --config Release --target llama-server llama-cli llama-bench -j

# Serve any OctaQuanta GGUF (built-in Web Chat UI at http://127.0.0.1:8080 + OpenAI API)
./build/bin/llama-server -m <path/to/model.gguf> -ngl 99 -c 4096 --host 127.0.0.1 --port 8080
```

Reference benchmarks (`Qwen4-35B-A3B` Tier 2 `v5` incl. `qwen4_v5_ultra` beating FP8 vs. official BF16 & FP8, zero manual `ODCE8_*` env vars; automatic Windows ROCm multi-GPU HIP Graph safety), full build instructions, runtime flags, and the GGML/GGUF developer specification are in **[docs/OCTAQUANTA.md](docs/OCTAQUANTA.md)**. For a copy-paste AI agent setup prompt across AMD, NVIDIA, Intel, Apple Silicon, and CPU, see **[docs/AGENT_SETUP.md](docs/AGENT_SETUP.md)**.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
