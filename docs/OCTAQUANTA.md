# OctaQuanta (`ODCE8`) — Developer & User Guide

**OctaQuanta** is a `llama.cpp` inference fork implementing **ODCE8** — 2-bit (`E8/4E8`) and 3-bit (`E8/8E8`) E8 Voronoi lattice quantization combined with a matrix-free Kronecker Randomized Hadamard Transform (`RHT`), optional low-rank FP16 `H-SVD` residuals, and native `Qwen4` Multi-Token Prediction (`MTP`) speculative decoding.

It enables 35B-class MoE models like **`Qwen4-35B-A3B`** to fit and run on a **single 16 GB GPU** while matching 2-GPU 4-bit GGUF accuracy (`16/16`, `0` loops).

> **Note:** This repository is strictly the lean **C/C++/HIP/CUDA inference fork** (19 files touched vs upstream `ggml-org/llama.cpp`). The Python quantization, GGUF export, and metadata tools live in the separate companion **`OctaQuanta`** repository so this fork stays clean and easy to rebase onto upstream `llama.cpp`.

---

## Table of Contents

1. [Model Variants (`Qwen4-35B-A3B`)](#model-variants-qwen4-35b-a3b)
2. [Verified Benchmarks](#verified-benchmarks)
3. [Building from Source](#building-from-source)
4. [Running Models](#running-models)
5. [Runtime Environment Variables](#runtime-environment-variables)
6. [Developer Specification (GGML / GGUF Format)](#developer-specification-ggml--gguf-format)
7. [Codebase Map](#codebase-map)
8. [Syncing with Upstream `llama.cpp`](#syncing-with-upstream-llamacpp)

---

## Model Variants (`Qwen4-35B-A3B`)

All variants are split into 2 GGUF shards. On `Qwen4-35B-A3B`, the large Engram/PLE lookup table lives in host RAM/SSD while the active model weights fit on a single 16 GB GPU.

| Variant | Total Size (GiB) | Description | Recommended Use |
| --- | ---: | --- | --- |
| **`OQ2_3_Compact`** | `22.32` | Mixed 2-bit/3-bit experts (`ODCE8_2B` + `ODCE8_3B`, `~12.6 GiB` active GPU footprint) | Fastest on 1× 16 GB GPU; leaves VRAM headroom for hot-weight cache & MTP |
| **`OQ3_UltraSmall`** | `21.87` | 3-bit experts + `ODCE8_3B_128` compressed CPU Engram/PLE table | Smallest total disk footprint |
| **`OQ3_Light`** | `24.68` | 3-bit experts + compact INT4-class dense/dict weights | Low-memory 3-bit option |
| **`OQ3_Balanced`** | `25.15` | 3-bit experts + balanced dense weights | Strong quality/speed balance on 1× 16 GB GPU |
| **`OQ3_HQ`** | `33.87` | 3-bit experts + `Q8_0` dense projections | Highest quality; use `-ctk q8_0 -ctv q8_0` on 16 GB GPUs |

> Stock `llama.cpp` builds and unmodified GUIs (such as stock LM Studio) do not recognize `GGML_TYPE_ODCE8_*` tensor types yet. Use `llama-server`, `llama-cli`, or `llama-bench` built from this fork.

---

## Verified Benchmarks

Measured on **1× 16 GB AMD Radeon RX 9070 XT (`gfx1201`)** vs **2× RX 9070 XT Unsloth `UD-Q4_K_M` (`-sm layer`)**.
Same 16-prompt accuracy suite (8 Python live unit tests, 4 Math, 2 Logic, 2 SQL/JSON, greedy `temp=0`, `enable_thinking=False`).

| Model | GPUs | Accuracy *(loops)* | `pp128` (`t/s`) | `pp512` (`t/s`) | `tg128` (`t/s`) | `MTP(2)` Dec (`t/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`OQ2_3_Compact`** (`ODCE8_HOT_CACHE_MB=auto`) | **1** | **`16/16`** (`0`) | `1039.93–1047.66` | `1722.45–1723.88` | `71.92–72.28` | **`99.93`** |
| **`OQ3_HQ`** (`ODCE8_HOT_CACHE_MB=auto`, `-ctk/-ctv q8_0`) | **1** | **`16/16`** (`0`) | **`1241.29`** | `1606.29–1957.39` | **`82.30–85.63`** | **`81.16`** |
| **`OQ3_Balanced`** | **1** | **`16/16`** (`0`) | `918.41` | `1569.47` | `65.09` | `74.38` |
| **`OQ3_UltraSmall`** | **1** | **`16/16`** (`0`) | `797.58` | `1361.64` | `63.24` | `70.56` |
| **`OQ3_Light`** | **1** | **`16/16`** (`0`) | `922.18` | `1570.21` | `66.38` | `63.08` |
| Unsloth `UD-Q4_K_M` *(baseline)* | 2 | `16/16` (`0`) | `742.69` | `1260.75` | `62.29–74.19` | — |

---

## Building from Source

### AMD ROCm (Linux)

Replace `gfx1201` with your GPU architecture if different (e.g., `gfx1100`, `gfx1201`, `gfx942`).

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

### AMD ROCm (Windows — Clang + Ninja)

Initialize a VS2022 x64 Developer Shell (`vcvars64.bat`), set `ROCM_ROOT` to your ROCm SDK directory (e.g., `<ROCM_ROOT>`), and add `<ROCM_CORE_BIN>` / `<ROCM_ROOT>/bin` / `<ROCM_ROOT>/lib/llvm/bin` to `PATH`.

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

> **Runtime tip (Windows):** In a fresh shell, ensure your ROCm runtime DLL directory (e.g., `<ROCM_ROOT>/bin` or `_rocm_sdk_core/bin`) is on `PATH` before launching `llama-server.exe`.

### NVIDIA CUDA (Linux & Windows)

`odce8.cu` uses portable `width=32` warp primitives for both CUDA and HIP backends.

```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release --target llama-server llama-cli llama-bench -j
```

*(On multi-GPU Windows WDDM setups, add `-DGGML_CUDA_NO_PEER_COPY=ON` to avoid peer-copy issues.)*

### Universal CPU (x86 / ARM)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release --target llama-server llama-cli llama-bench -j
```

Run with `-ngl 0 --no-repack` to use the universal `ggml_vec_dot_odce8_*_f32` CPU kernels.

---

## Running Models

### `llama-server` (Built-in Web Chat UI + OpenAI API)

```bash
./build/bin/llama-server \
  -m <path/to/Qwen4-35B-A3B-OQ2_3_Compact-22GB-00001-of-00002.gguf> \
  -ngl 99 -c 4096 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --host 127.0.0.1 --port 8080
```

Then open `http://127.0.0.1:8080` in your browser.
For **`OQ3_HQ`** on a 16 GB GPU, add `-ctk q8_0 -ctv q8_0` to keep the KV cache comfortably within VRAM.

### `llama-cli`

```bash
./build/bin/llama-cli \
  -m <path/to/Qwen4-35B-A3B-OQ2_3_Compact-22GB-00001-of-00002.gguf> \
  -ngl 99 -c 4096 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  -p "Explain the E8 lattice in two sentences."
```

### `llama-bench`

```bash
./build/bin/llama-bench \
  -m <path/to/Qwen4-35B-A3B-OQ2_3_Compact-22GB-00001-of-00002.gguf> \
  -ngl 99 -p 128,512 -n 128 -r 3
```

### Pure CPU Mode

```bash
./build/bin/llama-cli \
  -m <path/to/model.gguf> \
  -ngl 0 --no-repack -c 2048 -n 64 \
  -p "Hello"
```

---

## Runtime Environment Variables

| Variable | Default | Values / Description |
| --- | --- | --- |
| `ODCE8_HOT_CACHE_MB` | `auto` | `auto`, `0` (disabled), or integer MiB. Bit-exact pre-decoded `int8` hot-weight VRAM cache with a 2.4 GiB WDDM safety margin (graph-capture safe). |
| `ODCE8_HOT_CACHE_MODE` | `all` | `all` \| `dense` \| `moe` — controls which projections populate the `int8` hot-weight cache. |
| `ODCE8_WMMA_I8` | `1` | Enables portable INT8 activation quantization + RDNA4 INT8 WMMA prefill (`0` falls back to FP16 WMMA). |
| `ODCE8_MOE_MIN_WEIGHT` | `0.00` | Lossless by default (`0.00`). Opt-in MoE router weight pruning threshold. |
| `ODCE8_MOE_MIN_K` | `0` | Optional minimum number of active experts kept when `ODCE8_MOE_MIN_WEIGHT > 0`. |
| `ODCE8_PROFILE` | unset | Set to `1` to print per-op GPU timing telemetry for ODCE8 kernels. |
| `ODCE8_PROFILE_JSON` | unset | File path to write structured JSON profiling telemetry when `ODCE8_PROFILE=1`. |
| `ODCE8_GRAPH_STATS` | unset | Set to `1` to print CUDA/HIP graph capture and launch statistics. |

---

## Developer Specification (GGML / GGUF Format)

### Tensor Types (`ggml/include/ggml.h`, `ggml/src/ggml-common.h`)

| Enum | ID | Block (`QK`) | Bytes / Block | Effective bpw | Struct Layout |
| --- | ---: | ---: | ---: | ---: | --- |
| `GGML_TYPE_ODCE8_3B` | `44` | `512` | `194` | `3.03125` | `ggml_half d; uint8_t qs[192];` — 64× 24-bit `E8/8E8` Voronoi codes |
| `GGML_TYPE_ODCE8_2B` | `45` | `512` | `130` | `2.03125` | `ggml_half d; uint8_t qs[128];` — 64× 16-bit `E8/4E8` Voronoi codes |
| `GGML_TYPE_ODCE8_3B_128` | `46` | `128` | `50` | `3.125` | `ggml_half d; uint8_t qs[48];` — 16× 24-bit `E8/8E8` Voronoi codes (+ 128-pt `RHT_inv` on CPU decode) |

### Custom GGML Ops (`ggml/include/ggml.h`)

- `GGML_OP_ODCE8_RHT` — matrix-free Kronecker Randomized Hadamard Transform (`inv=0` forward, `inv=1` inverse)
- `GGML_OP_ODCE8_RHT_SWIGLU_RHT` — fused inverse RHT → SwiGLU → forward RHT for MoE intermediate activations
- `GGML_OP_ODCE8_MOE_GATE_UP` — fused MoE gate+up matmul supporting mixed `ODCE8_3B` (hot) and `ODCE8_2B` (cold) experts
- `GGML_OP_ODCE8_MOE_DOWN_ACCUM` — fused MoE down projection + weighted accumulation supporting mixed `3B`/`2B` experts
- `GGML_OP_ODCE8_MOE_ROUTER` — fused 1-warp softmax top-K router (with opt-in `ODCE8_MOE_MIN_WEIGHT` / `ODCE8_MOE_MIN_K`)
- `GGML_OP_ODCE8_RHT_INV_ADD_HSVD` — fused inverse RHT + low-rank FP16 H-SVD residual add (`y = RHT_inv(y_rot) + A @ B @ x`)

### GGUF Metadata Keys & Auxiliary Tensors

- **Metadata KV arrays (`int8[]`):**
  - `odce8.rht_signs.{256,512,1024,2048,4096}` — RHT sign vectors loaded into tiny `GGML_TYPE_I8` device tensors in `llama_model::odce8_rht_signs`
  - `odce8.engram_rht_signs` — 128-element sign vector for `ODCE8_3B_128` Engram/PLE CPU decode
- **Auxiliary tensor suffixes:**
  - `<weight>.odc_a` (`[r, out]`, `F16`) and `<weight>.odc_b` (`[in, r]`, `F16`) — optional low-rank H-SVD residual factors
  - `ffn_{gate,up,down}_exps.weight_2b` (`[.., n_cold]`, `ODCE8_2B`) — cold-expert 2-bit split paired with `weight` (`[.., n_hot]`, `ODCE8_3B`)

---

## Codebase Map

Total delta vs upstream `ggml-org/llama.cpp` (`9c6a37d`): **19 files (`+4,769 / -10` lines)**.

| Area | Files | Purpose |
| --- | --- | --- |
| Core types & ops | `ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml.c`, `ggml/src/ggml-quants.{h,c}` | `ODCE8_*` type IDs, block structs, CPU reference quant/dequant, op constructors |
| CPU backend | `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/ops.{h,cpp}`, `ggml/src/ggml-cpu/quants.{h,c}` | `ggml_vec_dot_odce8_*_f32` and CPU implementations of all 6 `GGML_OP_ODCE8_*` ops |
| GPU backend (CUDA/HIP) | `ggml/src/ggml-cuda/odce8.{cuh,cu}`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/mm.cu`, `ggml/src/ggml-cuda/convert.cu` | E8/4E8 LUT, low-VGPR 3-bit dot, warp FWHT RHT, RDNA4 INT8/FP16 WMMA prefill, bit-exact `int8` hot-weight cache, profiling telemetry |
| Model & graph | `src/llama-model.{h,cpp}`, `src/llama-graph.cpp`, `src/models/qwen4exp.cpp` | Metadata loading, `H-SVD` & mixed `2B`/`3B` expert tensor wiring, fused `qwen4exp` graph path |

---

## Syncing with Upstream `llama.cpp`

```bash
git remote -v              # origin = mhndayesh/octaquanta-llama.cpp, upstream = ggml-org/llama.cpp
git fetch upstream
git checkout octaquanta
git rebase upstream/master
```

Because `ODCE8` changes are localized primarily inside `ggml/src/ggml-cuda/odce8.cu` and small guards in `qwen4exp.cpp` / `ggml-cuda.cu`, rebasing onto upstream `master` stays straightforward.
