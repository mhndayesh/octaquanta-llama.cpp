# OctaQuanta (`ODCE8`) — Developer & User Guide

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange) [![HF Collection](https://img.shields.io/badge/Hugging%20Face-Collection-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/collections/mhndayesh/octaquanta) [![HF Qwen4 GGUF](https://img.shields.io/badge/HF-Qwen4--35B%20GGUF-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) [![HF Qwen4 Strata](https://img.shields.io/badge/HF-Qwen4--35B%20Strata-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) [![HF Muse-1.5 GGUF](https://img.shields.io/badge/HF-Muse--1.5--30B%20GGUF-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF) [![HF Muse-1.5 Strata](https://img.shields.io/badge/HF-Muse--1.5--30B%20Strata-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata) [![GitHub OctaQuanta](https://img.shields.io/badge/GitHub-OctaQuanta-181717?logo=github)](https://github.com/mhndayesh/OctaQuanta) [![GitHub Strata Fork](https://img.shields.io/badge/GitHub-octaquanta--Strata-181717?logo=github)](https://github.com/mhndayesh/octaquanta-Strata)

![OctaQuanta (ODCE8) Tier 2 v5](assets/octaquanta_v5_hero.png)

> [!NOTE]
> **AMD CDNA, RDNA1, RDNA2, RDNA3/3.5 & 4-Vendor GPU Support (`T-021`/`T-022`/`T-032`) — No Real Non-RDNA4 Benchmarks Yet:** Full codepath and multi-arch build support covers **AMD** CDNA (`gfx906`/`gfx90a`/`gfx942`), RDNA1 (`gfx1010`), RDNA2 (`gfx1030`–`gfx1036`), RDNA3/3.5 (`gfx1100`–`gfx1103`, `gfx1151`), and RDNA4 (`gfx1200`/`gfx1201`), plus **NVIDIA CUDA** (INT8 IMMA `sm_75+`), **Apple Silicon Metal** (`ggml-metal/kernels/odce8.metal`), **Intel Arc SYCL** (`ggml-sycl/odce8.{hpp,cpp}`), and **CPU** using the exact same `v5` `.gguf` files (CI: `.github/workflows/octaquanta-4vendor-ci.yml`). **Limitation:** AMD RDNA4 (`RX 9070 XT`, `gfx1201`) is live-verified; NVIDIA IMMA, Apple Metal, and Intel SYCL are host-emulated math-parity verified & CI-wired (no real non-RDNA4 hardware benchmarks yet).

**OctaQuanta** is an **architecture-general** `llama.cpp` inference fork implementing **ODCE8** — Tier 1 2-bit (`E8/4E8`) and 3-bit (`E8/8E8`) **E8 Voronoi lattice vector quantization**, plus Tier 2 Gaussian-matched **QuIP# `E8P12`** (`2.0 bpw`) and **QTIP Trellis-Coded Quantization** (`2.5` & `3.0 bpw`), all paired with a matrix-free Kronecker Randomized Hadamard Transform (`RHT`) and optional low-rank FP16 `H-SVD` residuals.

It works generically across **Dense and Mixture-of-Experts (MoE)** LLM architectures supported by `llama.cpp`, enabling large models to fit in significantly less VRAM with high accuracy and native fused GPU/CPU execution.

### Ecosystem Links
- **Inference Runtime (this repo):** [`mhndayesh/octaquanta-llama.cpp`](https://github.com/mhndayesh/octaquanta-llama.cpp)
- **Strata Inference Fork (`.strata v1.1` & `v2` — Dense, MoE, DeepSeek MLA, Qwen4; CUDA/ROCm/SYCL/Metal/CPU):** [`mhndayesh/octaquanta-Strata`](https://github.com/mhndayesh/octaquanta-Strata) (`odce8-q4lite` branch)
- **Strata Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-Strata) · [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-Strata)
- **GGUF Models (Hugging Face):** [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) · [`mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF)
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

1. **Block-256 & Kronecker Randomized Hadamard Transform (`RHT`)**
   - Applies an orthogonal sign flip + fast Hadamard transform (`O(d log d)`, zero extra weight matrix) to spread outlier coordinates evenly across each weight block.
   - Supports **Block-256 RHT** (`odce8.rht_block_size = 256`, any dim divisible by 256) and legacy full-dim `d = m × 2^k` where `m ∈ {1, 3}` consistently across forward/inverse transforms on CPU, CUDA, and HIP.
2. **8D Lattice & Trellis Vector Quantization**
   - **Tier 1 (`E8` Voronoi):** `ODCE8_3B` (`44`, `3.03125 bpw`, `194 B/512 w`), `ODCE8_2B` (`45`, `2.03125 bpw`, `130 B/512 w`), and `ODCE8_3B_128` (`46`, `3.125 bpw`, `50 B/128 w` with fused 128-pt inverse RHT on CPU decode).
   - **Tier 2 (Gaussian-Matched, `QK=256` with `fp16 D + 4× u8` per-64 sub-scales):**
     - **`ODCE8_E8P12` (`47`, `2.0 bpw`, `70 B/256 w`):** Exact QuIP# `E8P12` (`65,536/65,536` unique points, `2 KiB` LDS bit-31 parity LUT).
     - **`ODCE8_QTIP25` (`48`, `2.5 bpw`, `86 B/256 w`):** QTIP TCQ (`K=5`, `S=256` trellis, `256 B` Gaussian `int8` LUT + 4-op ALU hash).
     - **`ODCE8_QTIP30` (`49`, `3.0 bpw`, `102 B/256 w`):** QTIP TCQ (`K=6`, `S=256` trellis, `256 B` Gaussian `int8` LUT + 4-op ALU hash).
     - **`ODCE8_S4K` (`50`, `4.1875 bpw`, `134 B/256 w`):** 4-bit RHT+GPTQ (`qwen4_v5_ultra`, **beats Official FP8 at `7.183` WT2 PPL**).
3. **Optional Low-Rank FP16 `H-SVD` Residual**
   - Sensitive dense projections can store compact low-rank factors `A` (`[r, out]`, `F16`) and `B` (`[in, r]`, `F16`).
   - Computed inside a fused epilogue: `y = RHT_inv(W_e8 @ RHT(x)) + A @ (B @ x)`.
4. **Native Fused Execution & Runtime Optimizations**
   - Weights stay compressed in VRAM and decode directly in registers/WMMA.
   - **Tier 2 decode/prefill:** Template-specialized zero-spill `RB=1` pre-quantized `Q8_G64` MoE decode (`E8P12 Dec1 154.2 → 92.8 µs`), portable `odce8_dp4a` + RDNA4 `WMMA_I8` prefill (`2.5–3.1×` `PF128`), and `NT=1..4` multi-token weight reuse for `lm_head` & MTP verification.
   - **`S-004` Tiered `lm_head` (`ODCE8_TIERED_HEAD=32768`):** 3-slice `INT8` hot + `Q4_G64` cold + `INT8` special tail (`926 → 558 µs`, `1.65×` faster, `0.00` WT2 PPL loss).
   - **`S-005` `Q4_G64` MTP Draft Head (`ODCE8_MTP_HEAD_Q4=1`):** `498.7 µs` (`1.86×` faster) paired with device-resident `pending_h` (`llama_copy_embeddings_nextn_row` async D2D copy, `Mix` `MTP(2): 109.3 t/s` live re-bench).
   - **Multi-GPU `-sm layer` (`T-017`):** `odce8_rht_signs_by_buft` allocates one `I8` sign copy per unique device buffer type + CPU (matching `prism.hadamard.signs`), fixing cross-GPU logit corruption (`QTIP-3.0` 2× GPU PPL `285015.85 → 7.2318`, `tg128` `27.48 → 77.36 t/s`, **`2.82×`** faster).
   - On NVIDIA CUDA, uses portable `width=32` warp primitives with full `F16`/`BF16`/`F32` conversion support; on CPU, runs universal `ggml_vec_dot_odce8_*_f32` kernels (`-ngl 0 --no-repack`).

---

## Architecture-General Integration (`T-028` / `T-031`)

No model-specific edits are required to run a new architecture with OctaQuanta weights. Quantize any supported **Dense (`llama`, `mistral`, `qwen2`, `smollm3`, `qwen3`, `gemma2`, `gemma3`, `muse_glimmer`), MoE (`qwen3_moe`, `mixtral`, `qwen4exp`), or DeepSeek MLA (`deepseek_v2`, `deepseek_v3`)** checkpoint with `octaquanta-quantize` in [`mhndayesh/OctaQuanta`](https://github.com/mhndayesh/OctaQuanta):

- **Block-256 RHT & GeGLU (`src/llama-model.cpp`, `src/llama-graph.cpp`, `ggml/src/ggml-cuda/odce8.cu`, `ggml/src/ggml-metal/kernels/odce8.metal`, `ggml/src/ggml-sycl/odce8.{hpp,cpp}`, `ggml/src/ggml-cpu/ops.cpp`):** Reads `odce8.rht_block_size` (`0` = legacy full-dim, `256` = Block-256 Hadamard) and dispatches SwiGLU or GeGLU (`LLM_FFN_GELU`) via `ggml_odce8_rht_ext` / `ggml_odce8_rht_act_rht` across **CPU, ROCm/HIP, CUDA/IMMA, Metal, and SYCL** (with GPU Block-256 RHT, `64×128`/`128×128` Dense WMMA, fused Dense FFN `ggml_odce8_rht_act_rht_split` reusing `GGML_OP_ODCE8_RHT_SWIGLU_RHT`, pure 32-bit `__funnelshift_r` QTIP extractors, `BS=512` persistent pair-LUT decode `dmode=5`, and persistent AutoTune v4 cache via `ODCE8_AUTOTUNE` / `OCTAQUANTA_CACHE_DIR`, `T-035`).
- **Dynamic RHT signs (`src/llama-model.cpp`):** `load_tensors_odce8()` scans GGUF metadata and loads *every* `odce8.rht_signs.<dim>` KV array present (normalized per unique device `buft` + `dev_output` + CPU).
- **Thread-safe Engram signs (`ggml/src/ggml-quants.c`):** `odce8.engram_rht_signs` is reference-counted across loaded models, rejecting conflicting sign vectors instead of corrupting an already-loaded model.
- **Automatic `H-SVD` residuals (`src/llama-model.cpp`):** `create_tensor()` automatically attaches `<weight>.odc_a` / `<weight>.odc_b` whenever present on any `ODCE8_3B` or `ODCE8_2B` 2D projection.
- **Automatic mixed `2B`/`3B` MoE experts (`src/llama-model.cpp`, `src/llama-graph.cpp`):** `create_tensor()` automatically detects `.weight_2b` alongside `ffn_{gate,up,down}_exps.weight`, and the shared `build_moe_ffn()` path dispatches fused `ODCE8` MoE kernels (with LoRA adapter and `cur_rot` guards, using a 1-launch fused softmax router fast-path when eligible or the architecture's standard gating/grouping/biases otherwise).
- **Full LoRA compatibility (`src/llama-graph.cpp`):** `build_lora_mm()` applies active LoRA adapters on top of the base `ODCE8` (+ `H-SVD`) output using the unrotated input.

---

## Reference Model Variants & Verified Benchmarks

The published **`Qwen4-35B-A3B`** Tier 2 (`v5`) suite lives at [`mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF`](https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF) — **7 verified variants (11 folders)** (`T-025`): 4 `2–3 bit` variants × 2 `blk.40` MTP flavors (`Q5_K` & calibrated `_mtp25`) plus promoted **`qwen4_v5_fast_mix`**, **`qwen4_v5_ultra_lite`**, and **`qwen4_v5_ultra`**.

![Qwen4-35B-A3B Quality vs Size](assets/bench_quality_vs_size.png)

![octaquanta-llama.cpp Speed Benchmarks](assets/bench_llamacpp_speed.png)

![Usable 8K and 16K Real-Context Benchmarks](assets/bench_context_8k_16k.png)

### Quick Variant Picker (`v5` — `v0.3.0` / `T-026` 9-Arch Fat Build)
- **`qwen4_v5_e8p12` (`12.49 GB` / `12.21 GB` `_mtp25` s1, 1× 16 GB):** Smallest & fastest (**`102.8 t/s`** plain / `92.4` @ 8K / `88.6–90.5` @ 16K, **`7.4808`** WT2 PPL `q4_0`).
- **`qwen4_v5_fast_mix` (`14.06 GB` s1, `E8P12 + S4_K`, 1× 16 GB, *promoted*):** **Fastest 1× 16 GB GGUF** (**`102.5 t/s`** plain / `91.8` @ 8K / `86.1` @ 16K; `109.9 t/s` MTP2; `7.3622` PPL `q8v4`).
- **`qwen4_v5_mix_e8p12_qtip30` (`14.34 GB` / `14.06 GB` `_mtp25` s1, 1× 16 GB):** Balanced all-rounder (`96.8 t/s` plain / `88.1` @ 8K / `83.6` @ 16K, **`7.3119`** WT2 PPL `q8v4`).
- **`qwen4_v5_qtip25` (`14.51 GB` / `14.22 GB` `_mtp25` s1, 1× 16 GB):** Best single-GPU perplexity (**`7.2809`** WT2 PPL `q8_0`, `94.8 t/s` plain / `87.6` @ 8K / `83.9` @ 16K; `105.5 t/s` `_mtp25`).
- **`qwen4_v5_qtip30` (`16.52 GB` / `16.24 GB` `_mtp25` s1, 2× 16 GB `-sm layer`):** **Beats Official FP8** (**`7.1815`** WT2 PPL `q8v4`; `74.6` plain / `68.7` @ 8K / `63.1–66.4` @ 16K, `3,314` `pp16384`).
- **`qwen4_v5_ultra_lite` (`17.83 GB` s1, `QTIP-3.0 + S4_K`, 2× 16 GB `-sm layer`, *promoted*):** Near-Ultra (`84.1` plain / `70.6` @ 8K / `70.9` @ 16K, `3,342` `pp16384`, **`7.2256`** PPL).
- **`qwen4_v5_ultra` (`20.26 GB` s1 + `11.52 GB` s2, `ODCE8_S4K=50`, 2× 16 GB `-sm layer`):** **Best quality — beats Official FP8** (**`7.1689`** WT2 PPL `q8_0` / `7.1656` `f16` vs FP8 `7.2061`; `84.4` plain / `75.9` @ 8K / `72.5–73.9` @ 16K, **`3,434`** `pp16384`).

- **Flash Attention KV (`T-026`):** All 10 valid `-fa 1 -ctk/-ctv` pairs verified (`f16`, `bf16`, `q8_0`, `q8_0-q4_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `f16-q8_0`, `q8_0-f16`). All 7 models passed `5/5` buried needles at 3K, 8K, and 16K (`0` echoes, `0` loops).

- **Multi-GPU safety (`T-017` / `T-019`):** `odce8_rht_signs_by_buft` allocates one sign copy per device buffer type, and Windows ROCm multi-GPU HIP Graph replay is auto-disabled (`ODCE8_FORCE_MULTIGPU_GRAPHS=1` to override).

> Stock `llama.cpp` builds and unmodified GUIs (such as stock LM Studio) do not recognize `GGML_TYPE_ODCE8_*` tensor types yet. Use `llama-server`, `llama-cli`, or `llama-bench` built from this fork.

### Dense Benchmarks — `Muse-Glimmer-1.5-30B` (`T-035` / `v0.5.1`)

Verified on `meta-models/Muse-Glimmer-1.5-30B` (27.85B Dense text LM, RX 9070 XT 16 GB, `gfx1201`, `-ngl 99 -fa 1 -ub 512 -r 2`; **always use `-ub 512` on Windows 16 GB WDDM** because `-ub 1024` triggers WDDM eviction). All 5 `e4l4` variants fit **100% in 16 GB VRAM** with zero `-ot` CPU offload, using pure 32-bit `__funnelshift_r` QTIP extractors, `BS=512` persistent pair-LUT decode (`dmode=5`), and persistent AutoTune v4 cache (`ODCE8_AUTOTUNE`).

| Variant (`e4l4`) | Size (GiB) | WikiText-2 `60×512` PPL | 1-GPU `pp512 / tg128` | 2-GPU `pp2048 / tg128` (`-sm layer -ts 1/1`) |
| --- | :---: | :---: | :---: | :---: |
| **Meta Official `INT4-Q4_K`** | `14.60` | `6.8444` | `1,494.0 / 37.7` | `2,173.2 / 31.2` |
| **`muse15_s4k`** | **`13.78`** (`-0.82`) | **`6.7764`** *(beats Meta!)* | `1,176.7 / 37.0` | `1,751.4 / 35.6` |
| **`muse15_qtip30`** | `10.87` (`-3.73`) | `6.9520` | `1,038.6 / 29.3` | `1,547.9 / 28.5` |
| **`muse15_qtip_mix`** | `10.19` (`-4.41`) | `7.0435` | `1,033.4 / 28.6` | `1,538.8 / 26.1` |
| **`muse15_qtip25`** | `9.42` (`-5.18`) | `7.2505` | `1,023.3 / 28.6` | `1,524.4 / 27.4` |
| **`muse15_e8p12`** | **`7.96`** (`-6.64`) | `8.0740` | **`1,247.1 / 42.4`** (`+12.5%` vs Meta) | `1,850.3 / 41.9` (`+34.2%` vs Meta) |

> **`T-040` / `T-041` (`v0.5.4`) Lossless Speedup Stack & Portability Fixes:** Adds per-graph `odce8_rht_cache` dedup, 1-VGPR odd-symmetric `QTIP` `reglut` (`dmode=6/7`, AutoTune `v5`, `llama_odce8_v5_*.cfg`), single-pass sliding QTIP edge decode + AVX2+FMA/NEON `vec_dot`/FWHT-256/`KT*I` MoE (`e8p12` 28t CPU `pp64` `34.96 → 39.19`, `tg16` **`0.35 → 0.70`, `2.00×`**), `32×68` Metal/SYCL tiled GEMM padding, file-scope `__constant__` QTIP half-LUT for strict `nvcc`, and `__aarch64__` guard on `vaddvq_f32`. Post-CR RX 9070 XT GPU 0: `e8p12` **`1,252.2 / 42.7`**, `s4k` `1,178.5 / 37.1`, `qtip30` `1,039.5 / 29.3` (`+3.3%` pp), `qtip_mix` `1,046.6 / 28.9`, `qtip25` `1,048.9 / 28.6` (`+3.2%` pp).

![Muse-Glimmer-1.5-30B Size & Quality vs. Meta BF16 and INT4-Q4_K](assets/muse15_quality_vs_size.png)

![octaquanta-llama.cpp Muse-Glimmer-1.5-30B Speed vs. Meta INT4-Q4_K](assets/muse15_llamacpp_speed.png)

#### Community NVIDIA Hardware Benchmark (`RTX 5070 Ti 16 GB`, `CUDA 13.1`, PR [#1](https://github.com/mhndayesh/octaquanta-llama.cpp/pull/1) by `@Aishor`)

Measured on Windows 11, driver `581.80`, `CUDA 13.1`, `llama-server`, **`32,768` ctx filled (`32,240` prompt + `512` gen)**, `-fa on -ub 512`, KV `f16`:

| Variant (`e4l4` GGUF) | Prompt (tok/s) | Generation (tok/s) | VRAM (MiB) | Notes |
| --- | :---: | :---: | :---: | --- |
| **`muse15_s4k`** | **`1,220`** | `46.6` | `14,586` | Best quality (`6.7764` PPL) |
| **`muse15_qtip30`** | `612` | `41.4` | `11,608` | `ODCE8_CUDA_IMMA=0`: `224` pp / `40.9` tg (**2.73× IMMA speedup**) |
| **`muse15_qtip_mix`** | `730` | `40.3` | `10,910` | Balanced Dense |
| **`muse15_qtip25`** | `894` | `38.4` | `10,118` | Compact Dense |
| **`muse15_e8p12`** | `1,118` | **`60.4`** | **`8,630`** | Fastest & smallest |

---

## 1-Click Prebuilt Release & Auto-Detect Launcher

No compiler required on Windows — grab the latest release from **[GitHub Releases (`v0.5.4`)](https://github.com/mhndayesh/octaquanta-llama.cpp/releases/tag/v0.5.4)**:

| Asset | Target Hardware | Contents |
| --- | --- | --- |
| `octaquanta-llama-v0.5.4-win-x64-rocm-rdna234.zip` | 9-arch AMD RDNA2/3/3.5/4 (`gfx1030..gfx1201`) | `bin/rocm/` (with bundled ROCm runtime DLLs) + `bin/cpu/` AVX2 fallback + 1-click launcher |
| `octaquanta-llama-v0.5.4-win-x64-cpu-avx2.zip` | Universal Windows x86-64 CPU (AVX2) | `bin/cpu/` + 1-click launcher |

1. Extract the zip anywhere.
2. Double-click **`Start-OctaQuanta-Chat.bat`**.
3. The launcher detects your CPU, RAM, and GPU, picks the best backend, lets you choose a local `.gguf` or download any `Qwen4-35B-A3B` Tier 2 (`v5`) or `Muse-Glimmer-1.5-30B` (`e4l4`) variant from Hugging Face (`curl.exe -L -C -` with resume), applies tuned flags (`ODCE8_HOT_CACHE_MB=auto`, `ODCE8_AUTOTUNE=auto`, `-ub 512` for `Muse-Glimmer-1.5-30B` on Windows 16 GB WDDM, `MTP(2)` for `Qwen4`, and `-ctk/-ctv q8_0` for `qwen4_v5_qtip30` on `<= 16.5 GiB` GPUs), waits for `/health`, and opens `http://127.0.0.1:8080` in your browser.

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
  -DGGML_CUDA_FA_ALL_QUANTS=ON ^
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

### Apple Silicon Metal (macOS — `T-032`)

```bash
cmake -S . -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-metal --target llama-server llama-cli llama-bench -j "$(sysctl -n hw.ncpu)"
```

*(Native `ggml-metal/kernels/odce8.metal` supports all 7 ODCE8 types `44..50` + all 6 ops + `32×32` `simdgroup_float8x8`. Host-emulated parity verified & CI-wired.)*

### Intel Arc SYCL (Linux & Windows — oneAPI 2026.1, `T-032`)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SYCL=ON -DGGML_SYCL_F16=ON \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-sycl --target llama-server llama-cli llama-bench -j "$(nproc)"
```

*(Native `ggml-sycl/odce8.{hpp,cpp}` supports all 7 ODCE8 types `44..50` + all 6 ops + SLM-tiled `32×32` GEMM. Host-emulated parity verified & CI-wired.)*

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
For **`qwen4_v5_qtip30`** on a 16 GB GPU, add `-ctk q8_0 -ctv q8_0` (or `-sm layer` across 2× 16 GB GPUs).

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
| `ODCE8_CUDA_IMMA` | `1` *(on `sm_75+`)* | Enables NVIDIA Tensor Core INT8 IMMA GEMM dispatch on `sm_75+` (`T-032`). Set `0` to disable. |
| `ODCE8_AUTOTUNE` | `auto` | Dense hardware auto-tuner (`auto` \| `0` \| `force`); persists `llama_odce8_v4_*.cfg` profiles (`T-035`; rejects `TILE=2`, validates headers, 8-iter warmup, atomic writes). |
| `OCTAQUANTA_CACHE_DIR` | platform default | Override persistent AutoTune cache directory (`%LOCALAPPDATA%\OctaQuanta\cache` on Windows, `$XDG_CACHE_HOME/octaquanta` on Linux/macOS). |
| `ODCE8_FUSED_DENSE_FFN` | `1` | Enables fused Dense FFN RHT+act+RHT (`ggml_odce8_rht_act_rht_split`). Set `0` to disable. |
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
| `GGML_TYPE_ODCE8_S4K` | `50` | `256` | `134` | `4.1875` | `fp16 D; u8 sub[4]; u8 qs[128];` — 4-bit RHT+GPTQ `S4_K` |

### Custom GGML Ops (`ggml/include/ggml.h`)

- `GGML_OP_ODCE8_RHT` — matrix-free Kronecker Randomized Hadamard Transform (`inv=0` forward, `inv=1` inverse)
- `GGML_OP_ODCE8_RHT_SWIGLU_RHT` — fused inverse RHT → SwiGLU → forward RHT for MoE intermediate activations (`ggml_odce8_rht_act_rht_split` also reuses this op for fused Dense FFN SwiGLU / GeGLU)
- `GGML_OP_ODCE8_MOE_GATE_UP` — fused MoE gate+up matmul supporting homogeneous `ODCE8_3B` or mixed `3B`/`2B` experts
- `GGML_OP_ODCE8_MOE_DOWN_ACCUM` — fused MoE down projection + weighted accumulation supporting homogeneous or mixed `3B`/`2B` experts
- `GGML_OP_ODCE8_MOE_ROUTER` — fused 1-warp softmax top-K router (with opt-in `ODCE8_MOE_MIN_WEIGHT` / `ODCE8_MOE_MIN_K`)
- `GGML_OP_ODCE8_RHT_INV_ADD_HSVD` — fused inverse RHT + low-rank FP16 H-SVD residual add (`y = RHT_inv(y_rot) + A @ B @ x`)

### GGUF Metadata Keys & Auxiliary Tensors

- **Metadata KV arrays (`int8[]`) & scalars:**
  - `odce8.rht_block_size` (`uint32`) — `256` for Block-256 RHT (`0` / absent = legacy full-dim)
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
