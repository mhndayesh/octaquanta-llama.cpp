#!/usr/bin/env bash
set -euo pipefail

# OctaQuanta (ODCE8) auto-detect launcher & builder for Linux / macOS.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
BACKEND="auto"
MODEL=""
PORT=8080
CTX=4096
NGL=99
NO_BROWSER=0
DETECT_ONLY=0
DRY_RUN=0
NO_MTP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)       MODEL="$2"; shift 2 ;;
    --backend)     BACKEND="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --ctx)         CTX="$2"; shift 2 ;;
    --ngl)         NGL="$2"; shift 2 ;;
    --models-dir)  MODELS_DIR="$2"; shift 2 ;;
    --no-browser)  NO_BROWSER=1; shift ;;
    --detect-only) DETECT_ONLY=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    --no-mtp)      NO_MTP=1; shift ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

OS_NAME="$(uname -s)"
if command -v nproc >/dev/null 2>&1; then
  CPU_CORES="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then
  CPU_CORES="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
else
  CPU_CORES=4
fi

DETECTED_BACKEND="cpu"
GPU_DESC="None"
GPU_VRAM_GB=0
GPU_COUNT=0
GFX_ARCH=""
RAM_TOTAL_GB=0

if [[ -r /proc/meminfo ]]; then
  RAM_KB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || echo 0)"
  if [[ "$RAM_KB" -gt 0 ]]; then
    RAM_TOTAL_GB="$(( (RAM_KB + 524288) / 1048576 ))"
  fi
elif command -v sysctl >/dev/null 2>&1; then
  RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  if [[ "$RAM_BYTES" -gt 0 ]]; then
    RAM_TOTAL_GB="$(( (RAM_BYTES + 536870912) / 1073741824 ))"
  fi
fi

if [[ "$OS_NAME" == "Darwin" ]] && [[ "$(uname -m)" == "arm64" ]]; then
  DETECTED_BACKEND="metal"
  GPU_DESC="Apple Silicon Metal"
  GPU_COUNT=1
else
  if command -v nvidia-smi >/dev/null 2>&1; then
    NV_LINES="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null || true)"
    if [[ -n "$NV_LINES" ]]; then
      DETECTED_BACKEND="cuda"
      GPU_COUNT="$(printf '%s\n' "$NV_LINES" | grep -c . || echo 0)"
      NV_LINE="$(printf '%s\n' "$NV_LINES" | head -n1)"
      GPU_DESC="$(echo "$NV_LINE" | cut -d',' -f1 | xargs)"
      VRAM_MB="$(echo "$NV_LINE" | cut -d',' -f2 | xargs)"
      GPU_VRAM_GB="$(( (VRAM_MB + 512) / 1024 ))"
    fi
  fi
  if [[ "$DETECTED_BACKEND" != "cuda" ]] && command -v rocminfo >/dev/null 2>&1; then
    ROCM_ARCHES="$(rocminfo 2>/dev/null | awk '
      /^\*+[[:space:]]*$/ || /^Agent[[:space:]]+[0-9]+/ {
        if (is_gpu && arch != "") print arch
        is_gpu = 0; arch = ""
      }
      /Device Type:/ { is_gpu = ($0 ~ /GPU/) }
      /^[[:space:]]*Name:[[:space:]]*gfx[0-9a-z]+/ {
        for (i = 1; i <= NF; i++) if ($i ~ /^gfx[0-9a-z]+$/) { arch = $i; break }
      }
      END {
        if (is_gpu && arch != "") print arch
      }' || true)"
    if [[ -n "$ROCM_ARCHES" ]]; then
      # Prefer discrete / non-gfx1036 arches over low-VRAM integrated GPU agents
      GFX_ARCH="$(printf '%s\n' "$ROCM_ARCHES" | awk '$0 != "gfx1036" { print; found=1; exit } END { if (!found) exit 1 }' || printf '%s\n' "$ROCM_ARCHES" | head -n1)"
      GPU_COUNT="$(printf '%s\n' "$ROCM_ARCHES" | grep -c -v '^gfx1036$' || true)"
      if [[ "$GPU_COUNT" -le 0 ]]; then GPU_COUNT="$(printf '%s\n' "$ROCM_ARCHES" | grep -c . || echo 1)"; fi
      DETECTED_BACKEND="rocm"
      GPU_DESC="AMD ROCm (${GFX_ARCH}, ${GPU_COUNT} GPU)"
      if command -v rocm-smi >/dev/null 2>&1; then
        VRAM_BYTES="$(rocm-smi --showmeminfo vram 2>/dev/null | grep -i 'Total Memory (B)' | grep -oE '[0-9]+$' | sort -nr | head -n1 || true)"
        if [[ -n "$VRAM_BYTES" ]]; then
          GPU_VRAM_GB="$(( (VRAM_BYTES + 536870912) / 1073741824 ))"
        fi
      fi
    fi
  fi
  if [[ "$DETECTED_BACKEND" == "cpu" ]]; then
    INTEL_GPU=""
    if command -v sycl-ls >/dev/null 2>&1; then
      INTEL_GPU="$(sycl-ls 2>/dev/null | grep -i 'Intel.*\(Arc\|Data Center\|GPU\)' | head -n1 || true)"
    fi
    if [[ -z "$INTEL_GPU" ]] && command -v lspci >/dev/null 2>&1; then
      INTEL_GPU="$(lspci 2>/dev/null | grep -iE 'VGA|Display|3D' | grep -i 'Intel.*Arc' | head -n1 || true)"
    fi
    if [[ -n "$INTEL_GPU" ]]; then
      DETECTED_BACKEND="sycl"
      GPU_DESC="Intel Arc / XPU (${INTEL_GPU})"
      GPU_COUNT=1
    fi
  fi
fi

if [[ "$BACKEND" == "auto" ]]; then
  BACKEND="$DETECTED_BACKEND"
fi

echo "====================================================="
echo "  OctaQuanta (ODCE8) - Auto-Detect Chat Launcher"
echo "====================================================="
echo "OS      : ${OS_NAME} (${CPU_CORES} threads, ${RAM_TOTAL_GB} GB RAM)"
echo "GPU     : ${GPU_DESC} (${GPU_VRAM_GB} GB VRAM, count=${GPU_COUNT})"
echo "Backend : ${BACKEND}"
if [[ "$BACKEND" == "rocm" || "$BACKEND" == "cuda" || "$BACKEND" == "sycl" || "$BACKEND" == "metal" ]]; then
  if [[ "$GPU_VRAM_GB" -ge 22 ]] || ( [[ "$GPU_COUNT" -ge 2 ]] && [[ "$GPU_VRAM_GB" -ge 15 ]] ); then
    echo "Rec     : qwen4_v5_ultra / qwen4_v5_qtip30 (MoE) or muse15_s4k (Dense, beats Meta INT4!)"
  elif [[ "$GPU_VRAM_GB" -ge 15 ]]; then
    echo "Rec     : muse15_s4k / muse15_e8p12 (Dense 30B) or qwen4_v5_mix_e8p12_qtip30 / qwen4_v5_qtip25 (MoE 35B)"
  elif [[ "$GPU_VRAM_GB" -gt 0 ]]; then
    echo "Rec     : muse15_e8p12 (7.96 GiB Dense) or qwen4_v5_e8p12_mtp25 (smallest VRAM footprint for <=12 GB cards)"
  fi
fi

if [[ "$DETECT_ONLY" -eq 1 ]]; then
  exit 0
fi

SERVER_BIN=""
CANDS=(
  "${ROOT_DIR}/bin/${BACKEND}/llama-server"
  "${ROOT_DIR}/build-${BACKEND}/bin/llama-server"
)
if [[ "$BACKEND" == "rocm" ]]; then
  for hc in "${ROOT_DIR}"/build-hip-*/bin/llama-server; do
    [[ -e "$hc" ]] && CANDS+=("$hc")
  done
fi
CANDS+=("${ROOT_DIR}/build/bin/llama-server")
for cand in "${CANDS[@]}"; do
  if [[ -x "$cand" ]]; then
    if [[ "$BACKEND" == "rocm" ]] && [[ -n "$GFX_ARCH" ]]; then
      TGT_FILE="$(dirname "$cand")/rocm-targets.txt"
      if [[ -f "$TGT_FILE" ]] && ! grep -q "$GFX_ARCH" "$TGT_FILE"; then
        continue
      fi
    fi
    SERVER_BIN="$cand"
    break
  fi
done

if [[ -z "$SERVER_BIN" ]]; then
  if ! command -v cmake >/dev/null 2>&1; then
    echo "Error: llama-server not found and cmake is not installed." >&2
    exit 1
  fi
  BUILD_DIR="${ROOT_DIR}/build-${BACKEND}"
  CMAKE_FLAGS=(-S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TESTS=OFF)
  case "$BACKEND" in
    rocm)
      CMAKE_FLAGS+=(-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA_ALL_QUANTS=ON)
      [[ -n "$GFX_ARCH" ]] && CMAKE_FLAGS+=(-DAMDGPU_TARGETS="$GFX_ARCH")
      ;;
    cuda)
      CMAKE_FLAGS+=(-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON)
      ;;
    sycl)
      if ! command -v icpx >/dev/null 2>&1 && [[ -f /opt/intel/oneapi/setvars.sh ]]; then
        # shellcheck disable=SC1091
        source /opt/intel/oneapi/setvars.sh --force >/dev/null
      fi
      CMAKE_FLAGS+=(-DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx)
      ;;
    metal)
      CMAKE_FLAGS+=(-DGGML_METAL=ON)
      ;;
  esac
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DryRun] Would run: cmake ${CMAKE_FLAGS[*]}"
  else
    cmake "${CMAKE_FLAGS[@]}"
    cmake --build "$BUILD_DIR" --config Release --target llama-server llama-cli llama-bench -j "$CPU_CORES"
    SERVER_BIN="${BUILD_DIR}/bin/llama-server"
    if [[ "$BACKEND" == "rocm" ]] && [[ -n "$GFX_ARCH" ]] && [[ -d "${BUILD_DIR}/bin" ]]; then
      printf '%s\n' "$GFX_ARCH" > "${BUILD_DIR}/bin/rocm-targets.txt"
    fi
  fi
fi

if [[ -z "$MODEL" ]]; then
  mkdir -p "$MODELS_DIR"
  HF_BASE="https://huggingface.co/mhndayesh/Qwen4-35B-A3B-OctaQuanta-GGUF/resolve/main"
  HF_MUSE_BASE="https://huggingface.co/mhndayesh/Muse-Glimmer-1.5-30B-OctaQuanta-GGUF/resolve/main"
  echo ""
  echo "Select OctaQuanta model variant to download (or pass --model /path/to.gguf):"
  echo "  --- Qwen4-35B-A3B (MoE, Tier 2 v5) ---"
  echo "  [1] qwen4_v5_mix_e8p12_qtip30       (25.8 GB total, 14.3 GB s1 - best 1x 16 GB all-rounder, 7.331 PPL)"
  echo "  [2] qwen4_v5_e8p12                  (24.0 GB total, 12.5 GB s1 - fastest/smallest 1x 16 GB, 100.2 t/s MTP)"
  echo "  [3] qwen4_v5_qtip25                 (26.0 GB total, 14.5 GB s1 - best 1x 16 GB WT2 PPL 7.299)"
  echo "  [4] qwen4_v5_qtip30                 (28.0 GB total, 16.5 GB s1 - near-FP8 7.237 PPL, 24 GB+ / 2x 16 GB)"
  echo "  [5] qwen4_v5_mix_e8p12_qtip30_mtp25 (25.5 GB total, 14.1 GB s1 - Mix calibrated MTP -283 MB, 54% accept)"
  echo "  [6] qwen4_v5_e8p12_mtp25            (23.7 GB total, 12.2 GB s1 - E8P12 calibrated MTP -283 MB VRAM)"
  echo "  [7] qwen4_v5_qtip25_mtp25           (25.7 GB total, 14.2 GB s1 - QTIP-2.5 calibrated MTP 97.6 t/s, 67% accept)"
  echo "  [8] qwen4_v5_qtip30_mtp25           (27.7 GB total, 16.2 GB s1 - QTIP-3.0 calibrated MTP 61.0 t/s 2x GPU, 63% accept)"
  echo "  [9] qwen4_v5_ultra                  (31.8 GB total, 20.3 GB s1 - 4-bit S4_K, beats FP8 7.166 PPL, 24 GB+ / 2x 16 GB)"
  echo "  [10] qwen4_v5_fast_mix              (25.6 GB total, 14.1 GB s1 - E8P12+S4_K, fastest 1x 16 GB MTP 109.9 t/s, 7.374 PPL)"
  echo "  [11] qwen4_v5_ultra_lite            (29.3 GB total, 17.8 GB s1 - QTIP-3.0+S4_K, beats FP8 7.199 PPL, 87.0 t/s MTP2)"
  echo "  --- Muse-Glimmer-1.5-30B (Dense, single-file e4l4 GGUF) ---"
  echo "  [12] muse15_s4k                     (14.80 GB / 13.78 GiB - 4-bit S4_K, 6.776 PPL, beats Meta INT4!)"
  echo "  [13] muse15_qtip30                  (11.68 GB / 10.87 GiB - QTIP-3.0, 6.952 PPL, 1x 16 GB)"
  echo "  [14] muse15_qtip_mix                (10.94 GB / 10.19 GiB - 2.5/3.0 Mix, 7.044 PPL, 1x 16 GB)"
  echo "  [15] muse15_qtip25                  (10.11 GB / 9.42 GiB  - QTIP-2.5, 7.251 PPL, 1x 16 GB)"
  echo "  [16] muse15_e8p12                   (8.55 GB / 7.96 GiB   - E8P12 2-bit, fastest 1,250/44.2 t/s!)"
  read -r -p "Choice [1-16]: " CHOICE
  IS_SINGLE_FILE=0
  case "$CHOICE" in
    1) VAR="qwen4_v5_mix_e8p12_qtip30" ;;
    2) VAR="qwen4_v5_e8p12" ;;
    3) VAR="qwen4_v5_qtip25" ;;
    4) VAR="qwen4_v5_qtip30" ;;
    5) VAR="qwen4_v5_mix_e8p12_qtip30_mtp25" ;;
    6) VAR="qwen4_v5_e8p12_mtp25" ;;
    7) VAR="qwen4_v5_qtip25_mtp25" ;;
    8) VAR="qwen4_v5_qtip30_mtp25" ;;
    9) VAR="qwen4_v5_ultra" ;;
    10) VAR="qwen4_v5_fast_mix" ;;
    11) VAR="qwen4_v5_ultra_lite" ;;
    12) VAR="muse15_s4k"; IS_SINGLE_FILE=1 ;;
    13) VAR="muse15_qtip30"; IS_SINGLE_FILE=1 ;;
    14) VAR="muse15_qtip_mix"; IS_SINGLE_FILE=1 ;;
    15) VAR="muse15_qtip25"; IS_SINGLE_FILE=1 ;;
    16) VAR="muse15_e8p12"; IS_SINGLE_FILE=1 ;;
    *) echo "Invalid choice" >&2; exit 1 ;;
  esac
  DEST="${MODELS_DIR}/${VAR}"
  mkdir -p "$DEST"
  if [[ "$IS_SINGLE_FILE" -eq 1 ]]; then
    FILE="${VAR}.gguf"
    curl -L -C - --fail --progress-bar -o "${DEST}/${FILE}" "${HF_MUSE_BASE}/${FILE}"
    MODEL="${DEST}/${FILE}"
  else
    for s in 00001-of-00002 00002-of-00002; do
      FILE="${VAR}-${s}.gguf"
      curl -L -C - --fail --progress-bar -o "${DEST}/${FILE}" "${HF_BASE}/${VAR}/${FILE}"
    done
    MODEL="${DEST}/${VAR}-00001-of-00002.gguf"
  fi
fi

ARGS=(-m "$MODEL" -c "$CTX" --host 127.0.0.1 --port "$PORT")
MODEL_LC="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')"
if [[ "$BACKEND" == "cpu" ]]; then
  ARGS+=(-ngl 0 --no-repack -t "$CPU_CORES")
  echo "[OctaQuanta] Running CPU fallback (-ngl 0 --no-repack). Guide: docs/AGENT_SETUP.md"
elif [[ "$BACKEND" == "vulkan" ]]; then
  ARGS+=(-ngl 0 --no-repack -t "$CPU_CORES")
  echo "[OctaQuanta Note] Native ODCE8 GPU kernels target AMD ROCm/HIP, NVIDIA CUDA, Apple Silicon Metal, and Intel Arc SYCL."
  echo "[OctaQuanta Note] Falling back to CPU (-ngl 0 --no-repack) for Vulkan. Guide: docs/AGENT_SETUP.md"
elif [[ "$BACKEND" == "metal" ]] || [[ "$BACKEND" == "sycl" ]]; then
  ARGS+=(-ngl "$NGL" --flash-attn on)
  if [[ "$MODEL_LC" == *"qwen4"* ]] && [[ "$NO_MTP" -eq 0 ]]; then
    ARGS+=(--spec-type draft-mtp --spec-draft-n-max 2)
  fi
  echo "[OctaQuanta] Native ODCE8 ${BACKEND} kernels enabled (host-emulated parity verified & CI-wired; pass --backend cpu for CPU fallback). Guide: docs/AGENT_SETUP.md"
else
  ARGS+=(-ngl "$NGL" --flash-attn on)
  export ODCE8_HOT_CACHE_MB="${ODCE8_HOT_CACHE_MB:-auto}"
  export ODCE8_TIERED_HEAD="${ODCE8_TIERED_HEAD:-32768}"
  export ODCE8_MTP_HEAD_Q4="${ODCE8_MTP_HEAD_Q4:-1}"
  export ODCE8_AUTOTUNE="${ODCE8_AUTOTUNE:-auto}"
  IS_MUSE15=0
  if [[ "$MODEL_LC" == *"muse15"* || "$MODEL_LC" == *"muse-glimmer"* || "$MODEL_LC" == *"muse_glimmer"* ]]; then
    IS_MUSE15=1
  fi
  IS_LARGE=0
  if [[ "$IS_MUSE15" -eq 0 ]] && ( [[ "$MODEL_LC" == *"oq3_hq"* || "$MODEL_LC" == *"ultra"* ]] || ( [[ "$MODEL_LC" == *"qtip30"* ]] && [[ "$MODEL_LC" != *"mix_e8p12_qtip30"* ]] ) ); then
    IS_LARGE=1
  fi
  VIS_ENV_VAL=""
  if [[ "$BACKEND" == "rocm" ]]; then
    VIS_ENV_VAL="${HIP_VISIBLE_DEVICES:-}"
  elif [[ "$BACKEND" == "cuda" ]]; then
    VIS_ENV_VAL="${CUDA_VISIBLE_DEVICES:-}"
  fi
  if [[ -n "$VIS_ENV_VAL" ]]; then
    # Count valid device entries up to the first negative/invalid index (matching CUDA/HIP semantics), capped at GPU_COUNT
    VIS_COUNT=0
    IFS=',' read -r -a _VIS_ARR <<< "$VIS_ENV_VAL"
    for _vd in "${_VIS_ARR[@]}"; do
      _vd="${_vd#"${_vd%%[![:space:]]*}"}"
      _vd="${_vd%"${_vd##*[![:space:]]}"}"
      [[ -z "$_vd" ]] && break
      if [[ "$_vd" =~ ^- ]] || [[ "$_vd" == "-1" ]]; then
        break
      fi
      if [[ "$_vd" =~ ^[0-9]+$ ]] && [[ "$GPU_COUNT" -gt 0 ]] && [[ "$_vd" -ge "$GPU_COUNT" ]]; then
        break
      fi
      VIS_COUNT=$((VIS_COUNT + 1))
    done
    if [[ "$GPU_COUNT" -gt 0 ]] && [[ "$VIS_COUNT" -gt "$GPU_COUNT" ]]; then
      VIS_COUNT="$GPU_COUNT"
    fi
  else
    VIS_COUNT="$GPU_COUNT"
  fi
  USE_MULTI_LAYER=0
  if [[ "$IS_LARGE" -eq 1 ]] && [[ "$VIS_COUNT" -ge 2 ]] && [[ "$GPU_VRAM_GB" -le 16 ]] && [[ "$GPU_VRAM_GB" -gt 0 ]]; then
    ARGS+=(-sm layer)
    USE_MULTI_LAYER=1
    echo "[OctaQuanta] Multi-GPU (${VIS_COUNT}x ${GPU_VRAM_GB} GB) detected with large variant: enabling -sm layer."
  elif [[ "$USE_MULTI_LAYER" -eq 0 ]] && [[ "$GPU_VRAM_GB" -gt 0 ]] && [[ "$GPU_VRAM_GB" -le 13 ]] && [[ "$MODEL_LC" == *"qwen4"* ]]; then
    ARGS+=(-ctk q8_0 -ctv q8_0)
    echo "[OctaQuanta Tip] ${GPU_VRAM_GB} GB GPU detected: enabling -ctk/-ctv q8_0 to save VRAM. Recommended variant: e8p12_mtp25."
  elif [[ "$IS_LARGE" -eq 1 ]] && [[ "$GPU_VRAM_GB" -le 16 ]] && [[ "$GPU_VRAM_GB" -gt 0 ]]; then
    ARGS+=(-ctk q8_0 -ctv q8_0)
    echo "[OctaQuanta Tip] 16 GB GPU with large variant: enabling -ctk/-ctv q8_0. For full speed on qtip30/ultra, use 2x GPU (-sm layer) or a Tier 2 13.1-13.5 GiB variant (mix/qtip25/e8p12)."
  fi
  if [[ "$IS_MUSE15" -eq 1 ]] && [[ "$GPU_VRAM_GB" -gt 0 ]] && [[ "$GPU_VRAM_GB" -le 16 ]]; then
    ARGS+=(-ub 512)
  fi
  if [[ "$MODEL_LC" == *"qwen4"* ]] && [[ "$NO_MTP" -eq 0 ]]; then
    ARGS+=(--spec-type draft-mtp --spec-draft-n-max 2)
  fi
  echo "[OctaQuanta] Auto-optimizations: HOT_CACHE=${ODCE8_HOT_CACHE_MB}, TIERED_HEAD=${ODCE8_TIERED_HEAD} (S-004), MTP_HEAD_Q4=${ODCE8_MTP_HEAD_Q4} (S-005), AUTOTUNE=${ODCE8_AUTOTUNE}. Override any with =0. Guide: docs/AGENT_SETUP.md"
fi

echo "Binary  : ${SERVER_BIN:-<to-be-built>}"
echo "Args    : ${ARGS[*]}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  exit 0
fi

"$SERVER_BIN" "${ARGS[@]}" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT INT TERM

HEALTHY=0
for _ in $(seq 1 180); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Error: llama-server exited early." >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    HEALTHY=1
    URL="http://127.0.0.1:${PORT}"
    echo "Ready! Chat UI: ${URL}"
    if [[ "$NO_BROWSER" -eq 0 ]]; then
      if command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL" >/dev/null 2>&1 || true
      elif command -v open >/dev/null 2>&1; then open "$URL" >/dev/null 2>&1 || true
      fi
    fi
    break
  fi
  sleep 1
done

if [[ "$HEALTHY" -ne 1 ]]; then
  echo "Error: Timed out waiting for llama-server /health on port ${PORT}." >&2
  kill "$SERVER_PID" 2>/dev/null || true
  exit 1
fi

wait "$SERVER_PID"
