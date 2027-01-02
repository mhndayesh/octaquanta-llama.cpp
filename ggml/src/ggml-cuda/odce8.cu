#include "odce8.cuh"
#include "common-arch.cuh"

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>

// =========================================================================
// Portable CUDA / HIP Warp Shuffle Helpers (width=32 for RDNA/CDNA/NVIDIA)
// =========================================================================

static __device__ __forceinline__ float odce8_shfl_xor(float v, int mask) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFU, v, mask, 32);
#endif
}

static __device__ __forceinline__ float odce8_shfl(float v, int src_lane) {
#if defined(GGML_USE_HIP)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFU, v, src_lane, 32);
#endif
}

static __device__ __forceinline__ int odce8_shfl_xor_i32(int v, int mask) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFU, v, mask, 32);
#endif
}

static __device__ __forceinline__ int odce8_shfl_i32(int v, int src_lane) {
#if defined(GGML_USE_HIP)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFU, v, src_lane, 32);
#endif
}

static __device__ __forceinline__ float odce8_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float o = odce8_shfl_xor(v, mask);
        if (o > v) v = o;
    }
    return v;
}

// =========================================================================
// Exact E8 Voronoi Lattice Device Decoders (3-bit E8/8E8 & 2-bit E8/4E8)
// + Per-Device 512 KiB 2-bit LUT & Zero-Array Low-VGPR 3-bit Fused Dot
// =========================================================================

static std::atomic<uint64_t *> g_odce8_2b_lut[GGML_CUDA_MAX_DEVICES];
static std::mutex g_odce8_2b_lut_mtx;

static inline bool odce8_stream_is_capturing(cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
           cap_status != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
           cap_status != cudaStreamCaptureStatusNone;
#endif
}

static inline bool odce8_is_rdna4_dev(const ggml_backend_cuda_context & ctx) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc);
#else
    GGML_UNUSED(ctx);
    return false;
#endif
}

static inline bool odce8_is_rdna3_dev(const ggml_backend_cuda_context & ctx) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return GGML_CUDA_CC_IS_RDNA3(cc);
#else
    GGML_UNUSED(ctx);
    return false;
#endif
}

static inline bool odce8_is_rdna2_dev(const ggml_backend_cuda_context & ctx) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return GGML_CUDA_CC_IS_RDNA2(cc);
#else
    GGML_UNUSED(ctx);
    return false;
#endif
}

static inline bool odce8_force_dp4a_tiled() {
    static const bool f = []() {
        const char * env = std::getenv("ODCE8_FORCE_DP4A_TILED");
        return env != nullptr && env[0] == '1';
    }();
    return f;
}

static inline bool odce8_has_amd_wmma_dev(const ggml_backend_cuda_context & ctx) {
    return !odce8_force_dp4a_tiled() && (odce8_is_rdna4_dev(ctx) || odce8_is_rdna3_dev(ctx));
}

#if !defined(GGML_USE_HIP)
static __global__ void k_odce8_cuda_imma_compiled_probe(int * out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = 1;
#else
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = 0;
#endif
}
#endif

static inline void odce8_ensure_qtip_pair_luts(int dev, cudaStream_t stream = nullptr);
static inline void odce8_ensure_e8p12_const(int dev, cudaStream_t stream = nullptr);

static inline bool odce8_has_cuda_imma_dev(ggml_backend_cuda_context & ctx) {
#if !defined(GGML_USE_HIP)
    if (odce8_force_dp4a_tiled()) return false;
    static const bool env_on = []() {
        const char * env = std::getenv("ODCE8_CUDA_IMMA");
        return !(env != nullptr && env[0] == '0');
    }();
    if (!env_on) return false;
    const int dev = ctx.device;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return false;
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING) return false;
    static std::atomic<int> probe_ok[GGML_CUDA_MAX_DEVICES]{};
    int st = probe_ok[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int prev_phys = 0;
        const bool have_prev = (cudaGetDevice(&prev_phys) == cudaSuccess);
        const int phys = ggml_cuda_info().devices[dev].physical_device;
        ggml_cuda_set_device(dev);
        cudaFuncAttributes attr{};
        const cudaError_t ae = cudaFuncGetAttributes(&attr, k_odce8_cuda_imma_compiled_probe);
        if (ae != cudaSuccess) (void) cudaGetLastError();
        if (have_prev && phys != prev_phys) (void) cudaSetDevice(prev_phys);
        const bool compiled_ok = (ae == cudaSuccess) && (attr.binaryVersion >= 75) &&
                                 (attr.ptxVersion == 0 || attr.ptxVersion >= 75);
        st = compiled_ok ? 1 : -1;
        probe_ok[dev].store(st, std::memory_order_release);
    }
    return st == 1;
#else
    GGML_UNUSED(ctx);
    return false;
#endif
}

static inline void odce8_log_device_once(ggml_backend_cuda_context & ctx) {
    static std::atomic<bool> logged[GGML_CUDA_MAX_DEVICES];
    const int dev = ctx.device;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return;
    if (logged[dev].exchange(true, std::memory_order_relaxed)) return;

    const int phys = ggml_cuda_info().devices[dev].physical_device;
    int prev_phys = 0;
    const bool have_prev = (cudaGetDevice(&prev_phys) == cudaSuccess);
    if (have_prev && phys != prev_phys) ggml_cuda_set_device(dev);
    cudaDeviceProp prop{};
    const bool has_prop = (cudaGetDeviceProperties(&prop, phys) == cudaSuccess);
    size_t free_b = 0, total_b = 0;
    const bool has_mem = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
    if (have_prev && phys != prev_phys) (void) cudaSetDevice(prev_phys);
    if (!odce8_stream_is_capturing(ctx.stream())) {
        odce8_ensure_qtip_pair_luts(dev, ctx.stream());
        odce8_ensure_e8p12_const(dev, ctx.stream());
    }

    const char * path = "CUDA dp4a-tiled";
#if defined(GGML_USE_HIP)
    if (odce8_force_dp4a_tiled()) {
        path = "HIP dp4a-tiled (forced)";
    } else if (odce8_is_rdna4_dev(ctx)) {
        path = "RDNA4 WMMA";
    } else if (odce8_is_rdna3_dev(ctx)) {
        path = "RDNA3/3.5 WMMA";
    } else if (odce8_is_rdna2_dev(ctx)) {
        path = "RDNA2 dp4a-tiled";
    } else {
        path = "HIP dp4a-tiled";
    }
    const char * arch = has_prop ? prop.gcnArchName : "gfx?";
#else
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (odce8_force_dp4a_tiled()) {
        path = "CUDA dp4a-tiled (forced)";
    } else if (odce8_has_cuda_imma_dev(ctx)) {
        path = (cc >= GGML_CUDA_CC_AMPERE) ? "CUDA IMMA (m16n8k32)" : "CUDA IMMA (m8n8k16)";
    }
    char arch_buf[32];
    if (has_prop) {
        std::snprintf(arch_buf, sizeof(arch_buf), "sm_%d%d", prop.major, prop.minor);
    } else {
        std::snprintf(arch_buf, sizeof(arch_buf), "sm_?");
    }
    const char * arch = arch_buf;
#endif
    const char * hc_env = std::getenv("ODCE8_HOT_CACHE_MB");
    const char * hc_str = (hc_env && hc_env[0] != '\0') ? hc_env : "auto";
    const char * th_env = std::getenv("ODCE8_TIERED_HEAD");
    const char * th_str = (th_env && th_env[0] != '\0') ? th_env : "32768";
    const char * mtp_env = std::getenv("ODCE8_MTP_HEAD_Q4");
    const char * mtp_str = (mtp_env && mtp_env[0] != '\0') ? mtp_env : "1";

    GGML_LOG_INFO("[OctaQuanta ODCE8] dev=%d '%s' (%s) | path=%s | VRAM %.2f/%.2f GiB | hot_cache_mb=%s tiered_head=%s mtp_head_q4=%s\n",
                  dev, has_prop ? prop.name : "unknown", arch, path,
                  has_mem ? (double) free_b / (1024.0 * 1024.0 * 1024.0) : 0.0,
                  has_mem ? (double) total_b / (1024.0 * 1024.0 * 1024.0) : 0.0,
                  hc_str, th_str, mtp_str);
}

// =========================================================================
// Iter 8 (Option 5): Bit-Exact Pre-Decoded int8 Hot-Weight VRAM Cache
// Stores exact int8_t(2 * p[i]) in [-8..+8] + ggml_half block scales (0.5f * d)
// Safe WDDM budget via ODCE8_HOT_CACHE_MB (auto | 0 | N) & ODCE8_HOT_CACHE_MODE (all | dense | moe)
// =========================================================================

struct Odce8I8CacheEntry {
    int8_t    * qs = nullptr;
    ggml_half * ds = nullptr;
    int         n_cached = 0;   // number of cached experts (1 for 2D dense)
    size_t      sig_elems = 0;  // M * K * n_hot
    size_t      src_bytes = 0;  // byte span of source weight tensor in device memory
    size_t      bytes_used = 0; // total device bytes allocated for qs + ds
};

struct Odce8TieredHeadEntry {
    uint32_t * cold_q4 = nullptr;
    half     * cold_sc = nullptr;
    int        hot = 0;
    int        cold = 0;
    int        tail = 0;
    int        K = 0;
    int        M = 0;
    size_t     src_bytes = 0;
    bool       failed = false;
};

struct Odce8MtpHeadQ4Entry {
    uint32_t * hot_q4 = nullptr;
    half     * hot_sc = nullptr;
    uint32_t * cold_q4 = nullptr;
    half     * cold_sc = nullptr;
    uint32_t * tail_q4 = nullptr;
    half     * tail_sc = nullptr;
    bool       owns_cold = false;
    int        hot = 0;
    int        cold = 0;
    int        tail = 0;
    int        eff = 0;
    int        K = 0;
    int        M = 0;
    size_t     src_bytes = 0;
    bool       failed = false;
};

static std::unordered_map<const void *, Odce8I8CacheEntry> g_odce8_i8_cache[GGML_CUDA_MAX_DEVICES];
static std::unordered_map<const void *, Odce8TieredHeadEntry> g_odce8_tiered_head_cache[GGML_CUDA_MAX_DEVICES];
static std::unordered_map<const void *, Odce8MtpHeadQ4Entry> g_odce8_mtp_head_cache[GGML_CUDA_MAX_DEVICES];
static size_t g_odce8_cache_used[GGML_CUDA_MAX_DEVICES]   = {0};
static size_t g_odce8_cache_budget[GGML_CUDA_MAX_DEVICES] = {0};
static bool   g_odce8_cache_init[GGML_CUDA_MAX_DEVICES]   = {false};
static std::mutex g_odce8_cache_mtx;

void ggml_cuda_odce8_invalidate_range(int device, const void * base, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || base == nullptr || size == 0) {
        return;
    }
    const uintptr_t r0 = (uintptr_t) base;
    const uintptr_t r1 = (r0 + size >= r0) ? (r0 + size) : UINTPTR_MAX;
    std::lock_guard<std::mutex> lock(g_odce8_cache_mtx);
    bool freed_any = false;
    int prev_dev = -1;
    auto ensure_dev = [&]() {
        if (!freed_any) {
            (void) cudaGetDevice(&prev_dev);
            ggml_cuda_set_device(device);
            freed_any = true;
        }
    };
    auto & map = g_odce8_i8_cache[device];
    for (auto it = map.begin(); it != map.end(); ) {
        const uintptr_t e0 = (uintptr_t) it->first;
        const size_t elen = it->second.src_bytes ? it->second.src_bytes : 1;
        const uintptr_t e1 = (e0 + elen >= e0) ? (e0 + elen) : UINTPTR_MAX;
        if (e0 < r1 && r0 < e1) {
            if (it->second.qs != nullptr || it->second.ds != nullptr) {
                ensure_dev();
                if (it->second.qs != nullptr) (void) cudaFree(it->second.qs);
                if (it->second.ds != nullptr) (void) cudaFree(it->second.ds);
            }
            if (g_odce8_cache_used[device] >= it->second.bytes_used) {
                g_odce8_cache_used[device] -= it->second.bytes_used;
            } else {
                g_odce8_cache_used[device] = 0;
            }
            it = map.erase(it);
        } else {
            ++it;
        }
    }
    auto & mtp_map = g_odce8_mtp_head_cache[device];
    for (auto it = mtp_map.begin(); it != mtp_map.end(); ) {
        const uintptr_t e0 = (uintptr_t) it->first;
        const size_t elen = it->second.src_bytes ? it->second.src_bytes : 1;
        const uintptr_t e1 = (e0 + elen >= e0) ? (e0 + elen) : UINTPTR_MAX;
        if (e0 < r1 && r0 < e1) {
            ensure_dev();
            if (it->second.hot_q4)  (void) cudaFree(it->second.hot_q4);
            if (it->second.hot_sc)  (void) cudaFree(it->second.hot_sc);
            if (it->second.owns_cold && it->second.cold_q4) (void) cudaFree(it->second.cold_q4);
            if (it->second.owns_cold && it->second.cold_sc) (void) cudaFree(it->second.cold_sc);
            if (it->second.tail_q4) (void) cudaFree(it->second.tail_q4);
            if (it->second.tail_sc) (void) cudaFree(it->second.tail_sc);
            it = mtp_map.erase(it);
        } else {
            ++it;
        }
    }
    auto & th_map = g_odce8_tiered_head_cache[device];
    for (auto it = th_map.begin(); it != th_map.end(); ) {
        const uintptr_t e0 = (uintptr_t) it->first;
        const size_t elen = it->second.src_bytes ? it->second.src_bytes : 1;
        const uintptr_t e1 = (e0 + elen >= e0) ? (e0 + elen) : UINTPTR_MAX;
        if (e0 < r1 && r0 < e1) {
            ensure_dev();
            if (it->second.cold_q4) (void) cudaFree(it->second.cold_q4);
            if (it->second.cold_sc) (void) cudaFree(it->second.cold_sc);
            it = th_map.erase(it);
        } else {
            ++it;
        }
    }
    const int phys_dev = ggml_cuda_info().devices[device].physical_device;
    if (freed_any && prev_dev >= 0 && prev_dev != phys_dev) {
        (void) cudaSetDevice(prev_dev);
    }
    if (map.empty()) {
        g_odce8_cache_used[device] = 0;
        g_odce8_cache_init[device] = false;
    }
}

static inline int odce8_hot_cache_mode() {
    // 0 = all (dense + moe), 1 = dense only, 2 = moe only
    static const int mode = []() {
        const char * env = std::getenv("ODCE8_HOT_CACHE_MODE");
        if (env && std::strcmp(env, "dense") == 0) return 1;
        if (env && std::strcmp(env, "moe") == 0) return 2;
        return 0;
    }();
    return mode;
}

static inline size_t odce8_hot_cache_budget_bytes(int dev) {
    if (g_odce8_cache_init[dev]) return g_odce8_cache_budget[dev];
    g_odce8_cache_init[dev] = true;
    const char * env = std::getenv("ODCE8_HOT_CACHE_MB");
    if (env && env[0] == '0' && env[1] == '\0') {
        g_odce8_cache_budget[dev] = 0;
        return 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        g_odce8_cache_budget[dev] = 0;
        return 0;
    }
    size_t budget = 0;
    if (env == nullptr || std::strcmp(env, "auto") == 0) {
        const bool is_small_8g  = (total_b > 0 && total_b <= (size_t)  9 * 1024 * 1024 * 1024);
        const bool is_small_12g = (total_b > 0 && total_b <= (size_t) 13 * 1024 * 1024 * 1024);
        const size_t min_free = is_small_8g ? ((size_t) 1400 * 1024 * 1024) : (is_small_12g ? ((size_t) 1900 * 1024 * 1024) : ((size_t) 2800 * 1024 * 1024));
        const size_t margin   = is_small_8g ? ((size_t) 1200 * 1024 * 1024) : (is_small_12g ? ((size_t) 1536 * 1024 * 1024) : ((size_t) 2400 * 1024 * 1024));
        const size_t cap      = is_small_8g ? ((size_t)  512 * 1024 * 1024) : (is_small_12g ? ((size_t) 1024 * 1024 * 1024) : ((size_t) 2600 * 1024 * 1024));
        if (free_b > min_free) {
            budget = std::min(cap, free_b - margin);
        }
    } else {
        long mb = std::strtol(env, nullptr, 10);
        if (mb > 0) {
            const size_t req      = (size_t) mb * 1024 * 1024;
            const size_t min_free = (size_t) 1800 * 1024 * 1024;
            const size_t margin   = (size_t) 1600 * 1024 * 1024;
            if (free_b > min_free) {
                budget = std::min(req, free_b - margin);
            }
        }
    }
    g_odce8_cache_budget[dev] = budget;
    return budget;
}

static __device__ __forceinline__ void odce8_decode_3bytes_dev(uint8_t b0, uint8_t b1, uint8_t b2, float out8[8]);

static __global__ void k_odce8_predecode_3b_to_i8(
        const block_odce8_3b * __restrict__ x,
        int8_t               * __restrict__ qs,
        ggml_half            * __restrict__ ds,
        int64_t n_blocks) {
    const int64_t e8_idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e8_idx >= n_blocks * 64) return;
    const int64_t blk = e8_idx >> 6;
    const int sub     = (int) (e8_idx & 63);
    if (sub == 0) {
        ds[blk] = x[blk].d;
    }
    const uint8_t * p3 = x[blk].qs + sub * 3;
    float p[8];
    odce8_decode_3bytes_dev(p3[0], p3[1], p3[2], p);
    uint64_t packed = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed |= ((uint64_t)(uint8_t)(int8_t) __float2int_rn(2.0f * p[i])) << (i * 8);
    }
    ((uint64_t *) qs)[e8_idx] = packed;
}

static __device__ __forceinline__ float odce8_dot16_i8(
        const int8_t * q16, float4 x0, float4 x1, float4 x2, float4 x3) {
    const uint4 r = *(const uint4 *) q16;
    return (float)(int8_t)(r.x)       * x0.x + (float)(int8_t)(r.x >> 8)  * x0.y
         + (float)(int8_t)(r.x >> 16) * x0.z + (float)(int8_t)(r.x >> 24) * x0.w
         + (float)(int8_t)(r.y)       * x1.x + (float)(int8_t)(r.y >> 8)  * x1.y
         + (float)(int8_t)(r.y >> 16) * x1.z + (float)(int8_t)(r.y >> 24) * x1.w
         + (float)(int8_t)(r.z)       * x2.x + (float)(int8_t)(r.z >> 8)  * x2.y
         + (float)(int8_t)(r.z >> 16) * x2.z + (float)(int8_t)(r.z >> 24) * x2.w
         + (float)(int8_t)(r.w)       * x3.x + (float)(int8_t)(r.w >> 8)  * x3.y
         + (float)(int8_t)(r.w >> 16) * x3.z + (float)(int8_t)(r.w >> 24) * x3.w;
}

static inline const Odce8I8CacheEntry * odce8_get_or_build_i8_cache(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * t,
        bool is_moe) {
    if (!t || t->type != GGML_TYPE_ODCE8_3B) return nullptr;
    const int dev = ctx.device;
    const int mode = odce8_hot_cache_mode();
    if (is_moe && mode == 1) return nullptr;
    if (!is_moe && mode == 2) return nullptr;

    const int K = (int) t->ne[0];
    const int M = (int) t->ne[1];
    const int n_hot = (int) t->ne[2];
    const int n_blk = K / QK_ODCE8;
    const size_t sig = (size_t) M * K * n_hot;

    // Fast path lookup
    {
        std::lock_guard<std::mutex> lock(g_odce8_cache_mtx);
        const size_t budget = odce8_hot_cache_budget_bytes(dev);
        if (budget == 0) return nullptr;
        auto it = g_odce8_i8_cache[dev].find(t->data);
        if (it != g_odce8_i8_cache[dev].end()) {
            if (it->second.sig_elems == sig && it->second.n_cached > 0) {
                return &it->second;
            }
            return nullptr; // already tried and skipped
        }
    }

    // NEVER allocate during HIP/CUDA graph capture!
    if (odce8_stream_is_capturing(ctx.stream())) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_odce8_cache_mtx);
    auto it = g_odce8_i8_cache[dev].find(t->data);
    if (it != g_odce8_i8_cache[dev].end()) {
        return (it->second.n_cached > 0 && it->second.sig_elems == sig) ? &it->second : nullptr;
    }

    const size_t src_bytes = ggml_nbytes(t);
    auto record_skip = [&]() {
        Odce8I8CacheEntry skip;
        skip.sig_elems = sig;
        skip.src_bytes = src_bytes;
        g_odce8_i8_cache[dev][t->data] = skip;
    };

    const size_t budget = g_odce8_cache_budget[dev];
    const size_t used   = g_odce8_cache_used[dev];
    if (used >= budget) {
        record_skip();
        return nullptr;
    }
    const size_t rem = budget - used;
    const size_t bytes_per_exp_qs = (size_t) M * K;
    const size_t bytes_per_exp_ds = (size_t) M * n_blk * sizeof(ggml_half);
    const size_t bytes_per_exp    = bytes_per_exp_qs + bytes_per_exp_ds;

    int n_to_cache = n_hot;
    if (is_moe) {
        const size_t dense_reserve = (mode == 0) ? (size_t) 750 * 1024 * 1024 : 0;
        const size_t moe_budget    = (budget > dense_reserve) ? (budget - dense_reserve) : 0;
        // 40 layers * 3 MoE tensors (gate, up, down) -> even per-layer share
        const size_t per_tensor_budget = moe_budget / 120;
        const int cap_exp = (int) (per_tensor_budget / bytes_per_exp);
        n_to_cache = std::min(n_to_cache, cap_exp);
    }
    const int fit_exp = (int) (rem / bytes_per_exp);
    n_to_cache = std::min(n_to_cache, fit_exp);

    if (n_to_cache <= 0) {
        record_skip();
        return nullptr;
    }

    const size_t qs_bytes = bytes_per_exp_qs * (size_t) n_to_cache;
    const size_t ds_bytes = bytes_per_exp_ds * (size_t) n_to_cache;
    int8_t * d_qs = nullptr;
    ggml_half * d_ds = nullptr;
    if (cudaMalloc(&d_qs, qs_bytes) != cudaSuccess) {
        record_skip();
        return nullptr;
    }
    if (cudaMalloc(&d_ds, ds_bytes) != cudaSuccess) {
        (void) cudaFree(d_qs);
        record_skip();
        return nullptr;
    }

    const int64_t n_blocks = (int64_t) n_to_cache * M * n_blk;
    const int64_t n_e8 = n_blocks * 64;
    k_odce8_predecode_3b_to_i8<<<(n_e8 + 255) / 256, 256, 0, ctx.stream()>>>(
        (const block_odce8_3b *) t->data, d_qs, d_ds, n_blocks);
    CUDA_CHECK(cudaGetLastError());
    // Ensure pre-decoded cache is visible to all streams on this device before publishing
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    Odce8I8CacheEntry entry;
    entry.qs         = d_qs;
    entry.ds         = d_ds;
    entry.n_cached   = n_to_cache;
    entry.sig_elems  = sig;
    entry.src_bytes  = src_bytes;
    entry.bytes_used = qs_bytes + ds_bytes;
    auto ins = g_odce8_i8_cache[dev].emplace(t->data, entry);
    g_odce8_cache_used[dev] += entry.bytes_used;
    return &ins.first->second;
}

static __device__ __forceinline__ void odce8_nearest_d8_dev(const float x[8], float z[8]) {
    float sum_z = 0.0f;
    float max_abs_diff = -1.0f;
    int max_idx = 0;
    float max_diff = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float zi = rintf(x[i]);
        float d = x[i] - zi;
        float ad = fabsf(d);
        z[i] = zi;
        sum_z += zi;
        if (ad > max_abs_diff) {
            max_abs_diff = ad;
            max_idx = i;
            max_diff = d;
        }
    }
    int si = (int) rintf(sum_z);
    if (si & 1) {
        z[max_idx] += (max_diff >= 0.0f) ? 1.0f : -1.0f;
    }
}

static __device__ __forceinline__ void odce8_nearest_e8_dev(const float x[8], float p[8]) {
    float p1[8], p2[8], xm[8];
    odce8_nearest_d8_dev(x, p1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) xm[i] = x[i] - 0.5f;
    odce8_nearest_d8_dev(xm, p2);
    float d1 = 0.0f, d2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p2[i] += 0.5f;
        float e1 = x[i] - p1[i];
        float e2 = x[i] - p2[i];
        d1 += e1 * e1;
        d2 += e2 * e2;
    }
    if (d1 <= d2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = p1[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = p2[i];
    }
}

static __device__ __forceinline__ void odce8_decode_3bytes_dev(uint8_t b0, uint8_t b1, uint8_t b2, float out8[8]) {
    uint32_t bits = (uint32_t) b0 | ((uint32_t) b1 << 8) | ((uint32_t) b2 << 16);
    float u0 = (float) (bits & 7U);
    float u1 = (float) ((bits >> 3) & 7U);
    float u2 = (float) ((bits >> 6) & 7U);
    float u3 = (float) ((bits >> 9) & 7U);
    float u4 = (float) ((bits >> 12) & 7U);
    float u5 = (float) ((bits >> 15) & 7U);
    float u6 = (float) ((bits >> 18) & 7U);
    float u7 = (float) ((bits >> 21) & 7U);
    float h = 0.5f * u7;
    float q[8], q8[8], c[8];
    q[0] = (2.0f * u0 - u1) + h;
    q[1] = (u1 - u2) + h;
    q[2] = (u2 - u3) + h;
    q[3] = (u3 - u4) + h;
    q[4] = (u4 - u5) + h;
    q[5] = (u5 - u6) + h;
    q[6] = u6 + h;
    q[7] = h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) q8[i] = q[i] * 0.125f;
    odce8_nearest_e8_dev(q8, c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out8[i] = q[i] - 8.0f * c[i];
}

static __device__ __forceinline__ void odce8_decode_2bytes_dev(uint8_t b0, uint8_t b1, float out8[8]) {
    uint32_t bits = (uint32_t) b0 | ((uint32_t) b1 << 8);
    float u0 = (float) (bits & 3U);
    float u1 = (float) ((bits >> 2) & 3U);
    float u2 = (float) ((bits >> 4) & 3U);
    float u3 = (float) ((bits >> 6) & 3U);
    float u4 = (float) ((bits >> 8) & 3U);
    float u5 = (float) ((bits >> 10) & 3U);
    float u6 = (float) ((bits >> 12) & 3U);
    float u7 = (float) ((bits >> 14) & 3U);
    float h = 0.5f * u7;
    float q[8], q4[8], c[8];
    q[0] = (2.0f * u0 - u1) + h;
    q[1] = (u1 - u2) + h;
    q[2] = (u2 - u3) + h;
    q[3] = (u3 - u4) + h;
    q[4] = (u4 - u5) + h;
    q[5] = (u5 - u6) + h;
    q[6] = u6 + h;
    q[7] = h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) q4[i] = q[i] * 0.25f;
    odce8_nearest_e8_dev(q4, c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out8[i] = q[i] - 4.0f * c[i];
}

// 512 KiB LUT initializer: packs 8 x int8_t(rintf(2.0f * p[i])) in [-4..+4]
static __global__ void k_init_odce8_2b_lut(uint64_t * __restrict__ lut) {
    const uint32_t code = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (code >= 65536U) return;
    float p[8];
    odce8_decode_2bytes_dev((uint8_t)(code & 0xFFU), (uint8_t)(code >> 8), p);
    uint64_t packed = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint64_t b = (uint64_t) (uint8_t) (int8_t) rintf(2.0f * p[i]);
        packed |= (b << (i * 8));
    }
    lut[code] = packed;
}

static inline const uint64_t * odce8_get_2b_lut(ggml_backend_cuda_context & ctx) {
    const int dev = ctx.device;
    uint64_t * ptr = g_odce8_2b_lut[dev].load(std::memory_order_acquire);
    if (ptr == nullptr) {
        std::lock_guard<std::mutex> lock(g_odce8_2b_lut_mtx);
        ptr = g_odce8_2b_lut[dev].load(std::memory_order_relaxed);
        if (ptr == nullptr) {
            ggml_cuda_set_device(dev);
            CUDA_CHECK(cudaMalloc(&ptr, 65536ULL * sizeof(uint64_t)));
            k_init_odce8_2b_lut<<<256, 256, 0, ctx.stream()>>>(ptr);
            CUDA_CHECK(cudaGetLastError());
            if (!odce8_stream_is_capturing(ctx.stream())) {
                // Ensure LUT is fully initialized before any other stream reads it
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            }
            g_odce8_2b_lut[dev].store(ptr, std::memory_order_release);
        }
    }
    return ptr;
}

// Register-only 2-bit LUT dot product (multiply block scale by 0.5f!)
static __device__ __forceinline__ float odce8_dot8_2b_lut(
        uint16_t code16, const uint64_t * __restrict__ lut, float4 x0, float4 x1) {
    const uint64_t packed = __ldg(&lut[code16]);
    const uint32_t lo = (uint32_t) packed;
    const uint32_t hi = (uint32_t) (packed >> 32);
    return (float) (int8_t) (lo)        * x0.x
         + (float) (int8_t) (lo >> 8)   * x0.y
         + (float) (int8_t) (lo >> 16)  * x0.z
         + (float) (int8_t) (lo >> 24)  * x0.w
         + (float) (int8_t) (hi)        * x1.x
         + (float) (int8_t) (hi >> 8)   * x1.y
         + (float) (int8_t) (hi >> 16)  * x1.z
         + (float) (int8_t) (hi >> 24)  * x1.w;
}

static __device__ __forceinline__ void odce8_unpack_2b_lut(
        uint16_t code16, const uint64_t * __restrict__ lut, float out8[8]) {
    const uint64_t packed = __ldg(&lut[code16]);
    const uint32_t lo = (uint32_t) packed;
    const uint32_t hi = (uint32_t) (packed >> 32);
    out8[0] = (float) (int8_t) (lo);
    out8[1] = (float) (int8_t) (lo >> 8);
    out8[2] = (float) (int8_t) (lo >> 16);
    out8[3] = (float) (int8_t) (lo >> 24);
    out8[4] = (float) (int8_t) (hi);
    out8[5] = (float) (int8_t) (hi >> 8);
    out8[6] = (float) (int8_t) (hi >> 16);
    out8[7] = (float) (int8_t) (hi >> 24);
}

// Zero-array, low-VGPR exact 3-bit E8/8E8 fused decode-and-dot
static __device__ __forceinline__ void odce8_e8_dot_step(
        float qi, float xi,
        float & q_dot,
        float & sum_z1, float & d1, float & c1_dot, float & max_ad1, float & max_x1,
        float & sum_z2, float & d2, float & c2_dot, float & max_ad2, float & max_x2) {
    q_dot += qi * xi;
    const float q8 = qi * 0.125f;

    const float z1 = rintf(q8);
    const float e1 = q8 - z1;
    const float ae1 = fabsf(e1);
    sum_z1 += z1;
    d1 += e1 * e1;
    c1_dot += z1 * xi;
    if (ae1 > max_ad1) {
        max_ad1 = ae1;
        max_x1 = (e1 >= 0.0f) ? xi : -xi;
    }

    const float xm = q8 - 0.5f;
    const float z2 = rintf(xm);
    const float e2 = xm - z2;
    const float ae2 = fabsf(e2);
    sum_z2 += z2;
    d2 += e2 * e2;
    c2_dot += (z2 + 0.5f) * xi;
    if (ae2 > max_ad2) {
        max_ad2 = ae2;
        max_x2 = (e2 >= 0.0f) ? xi : -xi;
    }
}

static __device__ __forceinline__ float odce8_dot8_3b_fast(uint32_t bits, float4 x0, float4 x1) {
    const float u0 = (float) (bits & 7U);
    const float u1 = (float) ((bits >> 3) & 7U);
    const float u2 = (float) ((bits >> 6) & 7U);
    const float u3 = (float) ((bits >> 9) & 7U);
    const float u4 = (float) ((bits >> 12) & 7U);
    const float u5 = (float) ((bits >> 15) & 7U);
    const float u6 = (float) ((bits >> 18) & 7U);
    const float h  = 0.5f * (float) ((bits >> 21) & 7U);

    float q_dot = 0.0f;
    float sum_z1 = 0.0f, d1 = 0.0f, c1_dot = 0.0f, max_ad1 = -1.0f, max_x1 = 0.0f;
    float sum_z2 = 0.0f, d2 = 0.0f, c2_dot = 0.0f, max_ad2 = -1.0f, max_x2 = 0.0f;

    odce8_e8_dot_step((2.0f * u0 - u1) + h, x0.x, q_dot, sum_z1, d1, c1_dot, max_ad1, max_x1, sum_z2, d2, c2_dot, max_ad2, max_x2);
    odce8_e8_dot_step((u1 - u2) + h,        x0.y, q_dot, sum_z1, d1, c1_dot, max_ad1, max_x1, sum_z2, d2, c2_dot, max_ad2, max_x2);
    odce8_e8_dot_step((u2 - u3) + h,        x0.z, q_dot, sum_z1, d1, c1_dot, max_ad1, max_x1, sum_z2, d2, c2_dot, max_ad2, max_x2);
    odce8_e8_dot_step((u3 - u4) + h,        x0.w, q_dot, sum_z1, d1, c1_dot, max_ad1, max_x1, sum_z2, d2, c2_dot, max_ad2, max_x2);
    odce8_e8_dot_step((u4 - u5) + h,        x1.x, q_dot, sum_z1, d1, c1_dot, max_ad1, max_x1, sum_z2, d2, c2_dot, max_ad2, max_x2);
    odce8_e8_dot_step((u5 - u6) + h,        x1.y, q_dot, sum_z1, d1, c1_dot, max_ad1, max_x1, sum_z2, d2, c2_dot, max_ad2, max_x2);
    odce8_e8_dot_step(u6 + h,               x1.z, q_dot, sum_z1, d1, c1_dot, max_ad1, max_x1, sum_z2, d2, c2_dot, max_ad2, max_x2);
    odce8_e8_dot_step(h,                    x1.w, q_dot, sum_z1, d1, c1_dot, max_ad1, max_x1, sum_z2, d2, c2_dot, max_ad2, max_x2);

    if (((int) rintf(sum_z1)) & 1) {
        d1 += 1.0f - 2.0f * max_ad1;
        c1_dot += max_x1;
    }
    if (((int) rintf(sum_z2)) & 1) {
        d2 += 1.0f - 2.0f * max_ad2;
        c2_dot += max_x2;
    }
    return q_dot - 8.0f * ((d1 <= d2) ? c1_dot : c2_dot);
}

// Helper to unpack a contiguous pair of 3-bit codes (6 bytes = 3 uint16_t)
static __device__ __forceinline__ void odce8_load_3b_pair(
        const uint8_t * qs, int lane, uint32_t & bits0, uint32_t & bits1) {
    const uint16_t * qs16 = (const uint16_t *) qs + 3 * lane;
    const uint32_t w0 = qs16[0];
    const uint32_t w1 = qs16[1];
    const uint32_t w2 = qs16[2];
    bits0 = w0 | ((w1 & 0xFFU) << 16);
    bits1 = (w1 >> 8) | (w2 << 8);
}

static __device__ __forceinline__ void odce8_decode_3bits_dev(uint32_t bits, float out8[8]) {
    odce8_decode_3bytes_dev((uint8_t)(bits & 0xFFU), (uint8_t)((bits >> 8) & 0xFFU), (uint8_t)((bits >> 16) & 0xFFU), out8);
}

// =========================================================================
// Kernel 1: Coalesced Dequantization (for hipBLAS/cuBLAS WMMA prefill)
// =========================================================================

static __device__ __forceinline__ float odce8_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += odce8_shfl_xor(v, mask);
    }
    return v;
}

template <typename dst_t>
static __device__ __forceinline__ dst_t odce8_cast(float v);
template <>
__device__ __forceinline__ float odce8_cast<float>(float v) { return v; }
template <>
__device__ __forceinline__ half odce8_cast<half>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ nv_bfloat16 odce8_cast<nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename dst_t>
static __global__ void k_dequant_odce8_3b(const block_odce8_3b * __restrict__ x, dst_t * __restrict__ y, int64_t n_blocks) {
    const int64_t e8_idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e8_idx >= n_blocks * 64) return;
    const int64_t blk = e8_idx >> 6;
    const int sub = (int) (e8_idx & 63);
    const float d = __half2float(x[blk].d);
    const uint8_t * p3 = x[blk].qs + sub * 3;
    float p[8];
    odce8_decode_3bytes_dev(p3[0], p3[1], p3[2], p);
    dst_t * out = y + e8_idx * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = odce8_cast<dst_t>(p[i] * d);
    }
}

template <typename dst_t>
static __global__ void k_dequant_odce8_2b(const block_odce8_2b * __restrict__ x, dst_t * __restrict__ y, int64_t n_blocks) {
    const int64_t e8_idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e8_idx >= n_blocks * 64) return;
    const int64_t blk = e8_idx >> 6;
    const int sub = (int) (e8_idx & 63);
    const float d = __half2float(x[blk].d);
    const uint8_t * p2 = x[blk].qs + sub * 2;
    float p[8];
    odce8_decode_2bytes_dev(p2[0], p2[1], p);
    dst_t * out = y + e8_idx * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = odce8_cast<dst_t>(p[i] * d);
    }
}

void ggml_cuda_dequantize_odce8_3b_f16(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8;
    const int64_t n_e8 = nb * 64;
    k_dequant_odce8_3b<half><<<(n_e8 + 255) / 256, 256, 0, stream>>>((const block_odce8_3b *) vx, y, nb);
}
void ggml_cuda_dequantize_odce8_2b_f16(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8;
    const int64_t n_e8 = nb * 64;
    k_dequant_odce8_2b<half><<<(n_e8 + 255) / 256, 256, 0, stream>>>((const block_odce8_2b *) vx, y, nb);
}
void ggml_cuda_dequantize_odce8_3b_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8;
    const int64_t n_e8 = nb * 64;
    k_dequant_odce8_3b<nv_bfloat16><<<(n_e8 + 255) / 256, 256, 0, stream>>>((const block_odce8_3b *) vx, y, nb);
}
void ggml_cuda_dequantize_odce8_2b_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8;
    const int64_t n_e8 = nb * 64;
    k_dequant_odce8_2b<nv_bfloat16><<<(n_e8 + 255) / 256, 256, 0, stream>>>((const block_odce8_2b *) vx, y, nb);
}
void ggml_cuda_dequantize_odce8_3b_f32(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8;
    const int64_t n_e8 = nb * 64;
    k_dequant_odce8_3b<float><<<(n_e8 + 255) / 256, 256, 0, stream>>>((const block_odce8_3b *) vx, y, nb);
}
void ggml_cuda_dequantize_odce8_2b_f32(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8;
    const int64_t n_e8 = nb * 64;
    k_dequant_odce8_2b<float><<<(n_e8 + 255) / 256, 256, 0, stream>>>((const block_odce8_2b *) vx, y, nb);
}

// =========================================================================
// Tier 2 Codecs: QuIP# E8P12 (47, 70 B/256) & QTIP-2.5/3.0 (48/49, 86/102 B/256)
// Portable across AMD ROCm/HIP and NVIDIA CUDA (bit-exact with Strata v1.1 S-003)
// =========================================================================

alignas(16) static __device__ __constant__ int8_t c_odce8_qtip_lut[256] = {
    -127, -111, -103,  -97,  -93,  -89,  -86,  -83,  -81,  -79,  -77,  -75,  -73,  -71,  -70,  -68,
     -67,  -65,  -64,  -63,  -62,  -61,  -60,  -59,  -57,  -57,  -56,  -55,  -54,  -53,  -52,  -51,
     -50,  -49,  -49,  -48,  -47,  -46,  -46,  -45,  -44,  -43,  -43,  -42,  -41,  -41,  -40,  -39,
     -39,  -38,  -37,  -37,  -36,  -36,  -35,  -34,  -34,  -33,  -33,  -32,  -32,  -31,  -31,  -30,
     -29,  -29,  -28,  -28,  -27,  -27,  -26,  -26,  -25,  -25,  -24,  -24,  -23,  -23,  -22,  -22,
     -21,  -21,  -20,  -20,  -19,  -19,  -18,  -18,  -17,  -17,  -17,  -16,  -16,  -15,  -15,  -14,
     -14,  -13,  -13,  -12,  -12,  -12,  -11,  -11,  -10,  -10,   -9,   -9,   -8,   -8,   -8,   -7,
      -7,   -6,   -6,   -5,   -5,   -5,   -4,   -4,   -3,   -3,   -2,   -2,   -2,   -1,   -1,    0,
       0,    1,    1,    2,    2,    2,    3,    3,    4,    4,    5,    5,    5,    6,    6,    7,
       7,    8,    8,    8,    9,    9,   10,   10,   11,   11,   12,   12,   12,   13,   13,   14,
      14,   15,   15,   16,   16,   17,   17,   17,   18,   18,   19,   19,   20,   20,   21,   21,
      22,   22,   23,   23,   24,   24,   25,   25,   26,   26,   27,   27,   28,   28,   29,   29,
      30,   31,   31,   32,   32,   33,   33,   34,   34,   35,   36,   36,   37,   37,   38,   39,
      39,   40,   41,   41,   42,   43,   43,   44,   45,   46,   46,   47,   48,   49,   49,   50,
      51,   52,   53,   54,   55,   56,   57,   57,   59,   60,   61,   62,   63,   64,   65,   67,
      68,   70,   71,   73,   75,   77,   79,   81,   83,   86,   89,   93,   97,  103,  111,  127
};

alignas(16) static __device__ uint16_t d_odce8_qtip25_pair[8192];
alignas(16) static __device__ uint16_t d_odce8_qtip30_pair[16384];
static __constant__ uint2 c_odce8_e8p12_tab_x2[256];
static std::atomic<bool> g_odce8_qtip_pair_ready[GGML_CUDA_MAX_DEVICES];
static std::atomic<bool> g_odce8_e8p12_const_ready[GGML_CUDA_MAX_DEVICES];
static std::mutex g_odce8_qtip_pair_mtx;

static inline uint32_t odce8_qtip_hash_host(uint32_t u) {
    uint32_t h = u * 0x9E3779B1u;
    h ^= (h >> 16);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13);
    return h;
}

static const int8_t k_odce8_qtip_lut_host[256] = {
    -127, -111, -103,  -97,  -93,  -89,  -86,  -83,  -81,  -79,  -77,  -75,  -73,  -71,  -70,  -68,
     -67,  -65,  -64,  -63,  -62,  -61,  -60,  -59,  -57,  -57,  -56,  -55,  -54,  -53,  -52,  -51,
     -50,  -49,  -49,  -48,  -47,  -46,  -46,  -45,  -44,  -43,  -43,  -42,  -41,  -41,  -40,  -39,
     -39,  -38,  -37,  -37,  -36,  -36,  -35,  -34,  -34,  -33,  -33,  -32,  -32,  -31,  -31,  -30,
     -29,  -29,  -28,  -28,  -27,  -27,  -26,  -26,  -25,  -25,  -24,  -24,  -23,  -23,  -22,  -22,
     -21,  -21,  -20,  -20,  -19,  -19,  -18,  -18,  -17,  -17,  -17,  -16,  -16,  -15,  -15,  -14,
     -14,  -13,  -13,  -12,  -12,  -12,  -11,  -11,  -10,  -10,   -9,   -9,   -8,   -8,   -8,   -7,
      -7,   -6,   -6,   -5,   -5,   -5,   -4,   -4,   -3,   -3,   -2,   -2,   -2,   -1,   -1,    0,
       0,    1,    1,    2,    2,    2,    3,    3,    4,    4,    5,    5,    5,    6,    6,    7,
       7,    8,    8,    8,    9,    9,   10,   10,   11,   11,   12,   12,   12,   13,   13,   14,
      14,   15,   15,   16,   16,   17,   17,   17,   18,   18,   19,   19,   20,   20,   21,   21,
      22,   22,   23,   23,   24,   24,   25,   25,   26,   26,   27,   27,   28,   28,   29,   29,
      30,   31,   31,   32,   32,   33,   33,   34,   34,   35,   36,   36,   37,   37,   38,   39,
      39,   40,   41,   41,   42,   43,   43,   44,   45,   46,   46,   47,   48,   49,   49,   50,
      51,   52,   53,   54,   55,   56,   57,   57,   59,   60,   61,   62,   63,   64,   65,   67,
      68,   70,   71,   73,   75,   77,   79,   81,   83,   86,   89,   93,   97,  103,  111,  127
};

static inline void odce8_ensure_qtip_pair_luts(int dev, cudaStream_t stream) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return;
    if (stream != nullptr && odce8_stream_is_capturing(stream)) return;
    if (g_odce8_qtip_pair_ready[dev].load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(g_odce8_qtip_pair_mtx);
    if (g_odce8_qtip_pair_ready[dev].load(std::memory_order_relaxed)) return;
    uint16_t h_p25[8192];
    for (uint32_t u = 0; u < 8192; ++u) {
        const uint32_t h = odce8_qtip_hash_host(u);
        const uint32_t b0 = (uint32_t) (uint8_t) k_odce8_qtip_lut_host[h & 0xFFu];
        const uint32_t b1 = (uint32_t) (uint8_t) k_odce8_qtip_lut_host[(h >> 8) & 0xFFu];
        h_p25[u] = (uint16_t) (b0 | (b1 << 8));
    }
    uint16_t h_p30[16384];
    for (uint32_t u = 0; u < 16384; ++u) {
        const uint32_t h = odce8_qtip_hash_host(u);
        const uint32_t b0 = (uint32_t) (uint8_t) k_odce8_qtip_lut_host[h & 0xFFu];
        const uint32_t b1 = (uint32_t) (uint8_t) k_odce8_qtip_lut_host[(h >> 8) & 0xFFu];
        h_p30[u] = (uint16_t) (b0 | (b1 << 8));
    }
    int cur = 0;
    (void) cudaGetDevice(&cur);
    const int phys = ggml_cuda_info().devices[dev].physical_device;
    if (phys != cur) ggml_cuda_set_device(dev);
    if (stream != nullptr) {
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipMemcpyToSymbolAsync(HIP_SYMBOL(d_odce8_qtip25_pair), h_p25, sizeof(h_p25), 0, hipMemcpyHostToDevice, stream));
        CUDA_CHECK(hipMemcpyToSymbolAsync(HIP_SYMBOL(d_odce8_qtip30_pair), h_p30, sizeof(h_p30), 0, hipMemcpyHostToDevice, stream));
#else
        CUDA_CHECK(cudaMemcpyToSymbolAsync(d_odce8_qtip25_pair, h_p25, sizeof(h_p25), 0, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyToSymbolAsync(d_odce8_qtip30_pair, h_p30, sizeof(h_p30), 0, cudaMemcpyHostToDevice, stream));
#endif
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(d_odce8_qtip25_pair), h_p25, sizeof(h_p25)));
        CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(d_odce8_qtip30_pair), h_p30, sizeof(h_p30)));
#else
        CUDA_CHECK(cudaMemcpyToSymbol(d_odce8_qtip25_pair, h_p25, sizeof(h_p25)));
        CUDA_CHECK(cudaMemcpyToSymbol(d_odce8_qtip30_pair, h_p30, sizeof(h_p30)));
#endif
        if (!odce8_stream_is_capturing(0)) {
            CUDA_CHECK(cudaStreamSynchronize(0));
        }
    }
    if (phys != cur) (void) cudaSetDevice(cur);
    g_odce8_qtip_pair_ready[dev].store(true, std::memory_order_release);
}

static std::atomic<uint32_t *> g_odce8_e8p12_tab[GGML_CUDA_MAX_DEVICES];
static std::mutex g_odce8_e8p12_mtx;

static inline void odce8_ensure_e8p12_const(int dev, cudaStream_t stream) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return;
    if (stream != nullptr && odce8_stream_is_capturing(stream)) return;
    if (g_odce8_e8p12_const_ready[dev].load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(g_odce8_e8p12_mtx);
    if (g_odce8_e8p12_const_ready[dev].load(std::memory_order_relaxed)) return;
    struct Cand { int n2; uint8_t v[8]; };
    Cand cands[1024]; int cnt = 0;
    const uint8_t vals[4] = {1, 3, 5, 7};
    for (int i0 = 0; i0 < 4; ++i0) for (int i1 = 0; i1 < 4; ++i1) for (int i2 = 0; i2 < 4; ++i2) for (int i3 = 0; i3 < 4; ++i3)
    for (int i4 = 0; i4 < 4; ++i4) for (int i5 = 0; i5 < 4; ++i5) for (int i6 = 0; i6 < 4; ++i6) for (int i7 = 0; i7 < 4; ++i7) {
        const int n2 = vals[i0]*vals[i0] + vals[i1]*vals[i1] + vals[i2]*vals[i2] + vals[i3]*vals[i3]
                     + vals[i4]*vals[i4] + vals[i5]*vals[i5] + vals[i6]*vals[i6] + vals[i7]*vals[i7];
        if (n2 <= 48 && cnt < 1024) {
            cands[cnt].n2 = n2;
            cands[cnt].v[0] = vals[i0]; cands[cnt].v[1] = vals[i1]; cands[cnt].v[2] = vals[i2]; cands[cnt].v[3] = vals[i3];
            cands[cnt].v[4] = vals[i4]; cands[cnt].v[5] = vals[i5]; cands[cnt].v[6] = vals[i6]; cands[cnt].v[7] = vals[i7];
            ++cnt;
        }
    }
    std::sort(cands, cands + cnt, [](const Cand & a, const Cand & b) {
        if (a.n2 != b.n2) return a.n2 < b.n2;
        for (int j = 0; j < 8; ++j) if (a.v[j] != b.v[j]) return a.v[j] < b.v[j];
        return false;
    });
    uint2 h_x2[256];
    for (int i = 0; i < 256; ++i) {
        uint8_t par = 0;
        for (int j = 0; j < 8; ++j) par ^= (uint8_t) ((cands[i].v[j] >> 1) & 1u);
        uint32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, cands[i].v, 4);
        std::memcpy(&w1, cands[i].v + 4, 4);
        h_x2[i] = make_uint2((w0 << 1) | ((uint32_t) (par & 1u) << 31), w1 << 1);
    }
    int cur = 0;
    (void) cudaGetDevice(&cur);
    const int phys = ggml_cuda_info().devices[dev].physical_device;
    if (phys != cur) ggml_cuda_set_device(dev);
    if (stream != nullptr) {
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipMemcpyToSymbolAsync(HIP_SYMBOL(c_odce8_e8p12_tab_x2), h_x2, sizeof(h_x2), 0, hipMemcpyHostToDevice, stream));
#else
        CUDA_CHECK(cudaMemcpyToSymbolAsync(c_odce8_e8p12_tab_x2, h_x2, sizeof(h_x2), 0, cudaMemcpyHostToDevice, stream));
#endif
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
#if defined(GGML_USE_HIP)
        CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_odce8_e8p12_tab_x2), h_x2, sizeof(h_x2)));
#else
        CUDA_CHECK(cudaMemcpyToSymbol(c_odce8_e8p12_tab_x2, h_x2, sizeof(h_x2)));
#endif
        if (!odce8_stream_is_capturing(0)) {
            CUDA_CHECK(cudaStreamSynchronize(0));
        }
    }
    if (phys != cur) (void) cudaSetDevice(cur);
    g_odce8_e8p12_const_ready[dev].store(true, std::memory_order_release);
}

static const uint32_t * odce8_get_e8p12_tab(ggml_backend_cuda_context & ctx) {
    const int dev = ctx.device;
    const int phys = ggml_cuda_info().devices[dev].physical_device;
    if (phys < 0 || phys >= GGML_CUDA_MAX_DEVICES) return nullptr;
    uint32_t * p = g_odce8_e8p12_tab[phys].load(std::memory_order_acquire);
    if (p) return p;
    std::lock_guard<std::mutex> lk(g_odce8_e8p12_mtx);
    p = g_odce8_e8p12_tab[phys].load(std::memory_order_relaxed);
    if (p) return p;
    struct Cand { int n2; uint8_t v[8]; };
    Cand cands[1024];
    int cnt = 0;
    const uint8_t vals[4] = {1, 3, 5, 7};
    for (int i0 = 0; i0 < 4; ++i0) for (int i1 = 0; i1 < 4; ++i1) for (int i2 = 0; i2 < 4; ++i2) for (int i3 = 0; i3 < 4; ++i3)
    for (int i4 = 0; i4 < 4; ++i4) for (int i5 = 0; i5 < 4; ++i5) for (int i6 = 0; i6 < 4; ++i6) for (int i7 = 0; i7 < 4; ++i7) {
        const int n2 = vals[i0]*vals[i0] + vals[i1]*vals[i1] + vals[i2]*vals[i2] + vals[i3]*vals[i3]
                     + vals[i4]*vals[i4] + vals[i5]*vals[i5] + vals[i6]*vals[i6] + vals[i7]*vals[i7];
        if (n2 <= 48 && cnt < 1024) {
            cands[cnt].n2 = n2;
            cands[cnt].v[0]=vals[i0]; cands[cnt].v[1]=vals[i1]; cands[cnt].v[2]=vals[i2]; cands[cnt].v[3]=vals[i3];
            cands[cnt].v[4]=vals[i4]; cands[cnt].v[5]=vals[i5]; cands[cnt].v[6]=vals[i6]; cands[cnt].v[7]=vals[i7];
            ++cnt;
        }
    }
    std::sort(cands, cands + cnt, [](const Cand & a, const Cand & b) {
        if (a.n2 != b.n2) return a.n2 < b.n2;
        for (int j = 0; j < 8; ++j) if (a.v[j] != b.v[j]) return a.v[j] < b.v[j];
        return false;
    });
    uint32_t h_tab[512];
    for (int i = 0; i < 256; ++i) {
        uint8_t par = 0;
        for (int j = 0; j < 8; ++j) par ^= (uint8_t) ((cands[i].v[j] >> 1) & 1u);
        uint32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, cands[i].v, 4);
        std::memcpy(&w1, cands[i].v + 4, 4);
        h_tab[2 * i] = w0 | ((uint32_t) (par & 1u) << 31);
        h_tab[2 * i + 1] = w1;
    }
    int cur = 0;
    (void) cudaGetDevice(&cur);
    if (phys != cur) ggml_cuda_set_device(dev);
    uint32_t * d_tab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tab, 2048));
    if (!odce8_stream_is_capturing(ctx.stream())) {
        CUDA_CHECK(cudaMemcpyAsync(d_tab, h_tab, 2048, cudaMemcpyHostToDevice, ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    } else {
        CUDA_CHECK(cudaMemcpy(d_tab, h_tab, 2048, cudaMemcpyHostToDevice));
    }
    if (phys != cur) (void) cudaSetDevice(cur);
    g_odce8_e8p12_tab[phys].store(d_tab, std::memory_order_release);
    return d_tab;
}

static __device__ __forceinline__ uint32_t odce8_swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

static __device__ __forceinline__ uint32_t odce8_ld16_dev(const uint8_t * p) {
    return (uint32_t) (*reinterpret_cast<const uint16_t *>(p));
}

static __device__ __forceinline__ uint32_t odce8_qtip_hash_dev(uint32_t u) {
    uint32_t h = u * 0x9E3779B1u;
    h ^= (h >> 16);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13);
    return h;
}

static __device__ __forceinline__ void odce8_e8p12_decode_lane_i8(
        const uint8_t * pl, int lane, const uint32_t * tab, uint32_t & w0, uint32_t & w1) {
    const uint32_t v = odce8_ld16_dev(pl + 2 * lane);
    const uint32_t idx = v & 0xFFu, flags = v >> 8;
    const uint32_t sg7 = flags & 0x7Fu;
    const uint32_t raw0 = tab[idx * 2];
    const uint32_t m1 = tab[idx * 2 + 1] << 1;
    const uint32_t par = raw0 >> 31;
    const uint32_t m0 = (raw0 & 0x7FFFFFFFu) << 1;
    const uint32_t bit7 = ((uint32_t) __popc(sg7) ^ par) & 1u;
    const uint32_t sg = sg7 | (bit7 << 7);
    const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
    const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
    const uint32_t q0 = odce8_swar_sub4(m0 ^ n0, n0);
    const uint32_t q1 = odce8_swar_sub4(m1 ^ n1, n1);
    if (flags & 0x80u) {
        w0 = q0 - 0x01010101u;
        w1 = q1 - 0x01010101u;
    } else {
        w0 = q0 + 0x01010101u;
        w1 = q1 + 0x01010101u;
    }
}

static __device__ __forceinline__ void odce8_fill_qtip_lut(int8_t * s_qlut, int tid, int nt) {
    const uint4 * src = reinterpret_cast<const uint4 *>(c_odce8_qtip_lut);
    uint4 * dst = reinterpret_cast<uint4 *>(s_qlut);
    for (int i = tid; i < 16; i += nt) dst[i] = src[i];
    __syncthreads();
}

static __device__ __forceinline__ void odce8_fill_e8p12_tab(uint32_t * s_tab, const uint32_t * e8p12_tab, int tid, int nt) {
    const uint4 * src = reinterpret_cast<const uint4 *>(e8p12_tab);
    uint4 * dst = reinterpret_cast<uint4 *>(s_tab);
    for (int i = tid; i < 128; i += nt) dst[i] = src[i];
    __syncthreads();
}

static __device__ __forceinline__ void odce8_qtip_extract_e5_32(
        const uint8_t * pl, int lane, uint32_t e[6]) {
    uint32_t win;
    if (lane == 0) {
        const uint32_t u = odce8_ld16_dev(pl) | (odce8_ld16_dev(pl + 2) << 16);
        win = (u & 0xFFFFFu) << 10;
    } else {
        const int bit0 = lane * 20 - 10, h0 = bit0 >> 4, sh = bit0 & 15;
        const uint32_t w_lo = odce8_ld16_dev(pl + h0 * 2) | (odce8_ld16_dev(pl + h0 * 2 + 2) << 16);
        win = (sh <= 2) ? ((w_lo >> sh) & 0x3FFFFFFFu)
                        : (((w_lo >> sh) | (odce8_ld16_dev(pl + h0 * 2 + 4) << (32 - sh))) & 0x3FFFFFFFu);
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
}

static __device__ __forceinline__ void odce8_qtip_extract_e6_32(
        const uint8_t * pl, int lane, uint32_t e[6]) {
    uint32_t lo32, hi32;
    if (lane == 0) {
        const uint32_t u = odce8_ld16_dev(pl) | (odce8_ld16_dev(pl + 2) << 16);
        lo32 = (u & 0xFFFFFFu) << 12;
        hi32 = (u & 0xFFFFFFu) >> 20;
    } else {
        const int bit0 = lane * 24 - 12, h0 = bit0 >> 4, sh = bit0 & 15;
        const uint32_t w0 = odce8_ld16_dev(pl + h0 * 2) | (odce8_ld16_dev(pl + h0 * 2 + 2) << 16);
        const uint32_t w1 = odce8_ld16_dev(pl + h0 * 2 + 4);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        lo32 = __funnelshift_r(w0, w1, sh);
#else
        lo32 = sh ? ((w0 >> sh) | (w1 << (32 - sh))) : w0;
#endif
        hi32 = w1 >> sh;
    }
    e[0] = lo32 & 63u;
    e[1] = (lo32 >> 6) & 63u;
    e[2] = (lo32 >> 12) & 63u;
    e[3] = (lo32 >> 18) & 63u;
    e[4] = (lo32 >> 24) & 63u;
    e[5] = ((lo32 >> 30) | (hi32 << 2)) & 63u;
}

template <int K>
static __device__ __forceinline__ void odce8_qtip_decode_lane_i8(
        const uint8_t * pl, int lane, const int8_t * lut, uint32_t & w0, uint32_t & w1) {
    uint32_t e[6];
    if constexpr (K == 5) {
        odce8_qtip_extract_e5_32(pl, lane, e);
    } else {
        odce8_qtip_extract_e6_32(pl, lane, e);
    }
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t u = (K == 6)
            ? (((e[s] & 3u) << 12) | (e[s + 1] << 6) | e[s + 2])
            : (((((e[s] << K) | e[s + 1]) & 0xFFu) << K) | e[s + 2]);
        const uint32_t h = odce8_qtip_hash_dev(u);
        const uint32_t b0 = (uint32_t) (uint8_t) lut[h & 0xFFu];
        const uint32_t b1 = (uint32_t) (uint8_t) lut[(h >> 8) & 0xFFu];
        if (s < 2) lo |= (b0 << (16 * s)) | (b1 << (16 * s + 8));
        else       hi |= (b0 << (16 * (s - 2))) | (b1 << (16 * (s - 2) + 8));
    }
    w0 = lo;
    w1 = hi;
}

template <int TYPE>
static __host__ __device__ __forceinline__ constexpr int odce8_t2_sb_bytes() {
    return TYPE == 47 ? 70 : (TYPE == 48 ? 86 : (TYPE == 50 ? 134 : 102));
}

template <int TYPE>
static __host__ __device__ __forceinline__ constexpr float odce8_t2_scale_mul() {
    return TYPE == 50 ? 0.5f : 1.0f;
}

static __device__ __forceinline__ void odce8_s4k_decode_lane_i8(
        const uint8_t * pl, int lane, uint32_t & w0, uint32_t & w1) {
    // 4 bytes (2x aligned uint16_t on 134B superblock) -> 8 signed int8 (2*q - 15) in [-15..+15]
    // paired with odce8_t2_scale_mul<50>() == 0.5f so (0.5*eff)*(2*q-15) == eff*(q-7.5)
    const uint32_t u = odce8_ld16_dev(pl + lane * 4) | (odce8_ld16_dev(pl + lane * 4 + 2) << 16);
    const uint32_t u_lo = u & 0xFFFFu;
    const uint32_t u_hi = u >> 16;
    const uint32_t lo4 = (u_lo & 0x000Fu) | ((u_lo & 0x00F0u) << 4) | ((u_lo & 0x0F00u) << 8) | ((u_lo & 0xF000u) << 12);
    const uint32_t hi4 = (u_hi & 0x000Fu) | ((u_hi & 0x00F0u) << 4) | ((u_hi & 0x0F00u) << 8) | ((u_hi & 0xF000u) << 12);
    w0 = odce8_swar_sub4(lo4 << 1, 0x0F0F0F0Fu);
    w1 = odce8_swar_sub4(hi4 << 1, 0x0F0F0F0Fu);
}

template <int K>
static __device__ __forceinline__ void odce8_qtip_decode_lane_pairlut_i8(
        const uint8_t * pl, int lane, const uint16_t * pair_lut, uint32_t & w0, uint32_t & w1) {
    uint32_t e[6];
    if constexpr (K == 5) {
        uint32_t win;
        if (lane == 0) {
            const uint32_t u = odce8_ld16_dev(pl) | (odce8_ld16_dev(pl + 2) << 16);
            win = (u & 0xFFFFFu) << 10;
        } else {
            const int bit0 = lane * 20 - 10, h0 = bit0 >> 4, sh = bit0 & 15;
            const uint32_t w_lo = odce8_ld16_dev(pl + h0 * 2) | (odce8_ld16_dev(pl + h0 * 2 + 2) << 16);
            win = (sh <= 2) ? ((w_lo >> sh) & 0x3FFFFFFFu)
                            : (((w_lo >> sh) | (odce8_ld16_dev(pl + h0 * 2 + 4) << (32 - sh))) & 0x3FFFFFFFu);
        }
        #pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        uint64_t win64;
        if (lane == 0) {
            const uint32_t u = odce8_ld16_dev(pl) | (odce8_ld16_dev(pl + 2) << 16);
            win64 = (uint64_t) (u & 0xFFFFFFu) << 12;
        } else {
            const int bit0 = lane * 24 - 12, h0 = bit0 >> 4, sh = bit0 & 15;
            const uint64_t raw = (uint64_t) odce8_ld16_dev(pl + h0 * 2)
                               | ((uint64_t) odce8_ld16_dev(pl + h0 * 2 + 2) << 16)
                               | ((uint64_t) odce8_ld16_dev(pl + h0 * 2 + 4) << 32);
            win64 = raw >> sh;
        }
        #pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = (uint32_t) ((win64 >> (6 * i)) & 0x3Full);
    }
    const uint32_t u0 = ((((e[0] << K) | e[1]) & 0xFFu) << K) | e[2];
    const uint32_t u1 = ((((e[1] << K) | e[2]) & 0xFFu) << K) | e[3];
    const uint32_t u2 = ((((e[2] << K) | e[3]) & 0xFFu) << K) | e[4];
    const uint32_t u3 = ((((e[3] << K) | e[4]) & 0xFFu) << K) | e[5];
    const uint32_t p0 = (uint32_t) __ldg(pair_lut + u0);
    const uint32_t p1 = (uint32_t) __ldg(pair_lut + u1);
    const uint32_t p2 = (uint32_t) __ldg(pair_lut + u2);
    const uint32_t p3 = (uint32_t) __ldg(pair_lut + u3);
    w0 = p0 | (p1 << 16);
    w1 = p2 | (p3 << 16);
}

template <int TYPE, bool UsePairLut = false>
static __device__ __forceinline__ void odce8_t2_decode_lane(
        const uint8_t * pl, int lane, const uint32_t * tab, uint32_t & w0, uint32_t & w1,
        const int8_t * qlut = nullptr) {
    if constexpr (TYPE == 47) {
        odce8_e8p12_decode_lane_i8(pl, lane, tab, w0, w1);
    } else if constexpr (TYPE == 48) {
        if constexpr (UsePairLut) odce8_qtip_decode_lane_pairlut_i8<5>(pl, lane, d_odce8_qtip25_pair, w0, w1);
        else                      odce8_qtip_decode_lane_i8<5>(pl, lane, qlut ? qlut : c_odce8_qtip_lut, w0, w1);
    } else if constexpr (TYPE == 50) {
        odce8_s4k_decode_lane_i8(pl, lane, w0, w1);
    } else {
        odce8_qtip_decode_lane_i8<6>(pl, lane, qlut ? qlut : c_odce8_qtip_lut, w0, w1);
    }
}

template <typename T>
static __device__ __forceinline__ T odce8_from_f32(float v);
template <> __device__ __forceinline__ float       odce8_from_f32<float>(float v)       { return v; }
template <> __device__ __forceinline__ half        odce8_from_f32<half>(float v)        { return __float2half(v); }
template <> __device__ __forceinline__ nv_bfloat16 odce8_from_f32<nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename T, int TYPE>
static __global__ void k_dequant_odce8_t2(
        const uint8_t * __restrict__ x,
        T * __restrict__ y,
        const uint32_t * __restrict__ e8p12_tab,
        int64_t nb) {
    __shared__ __align__(16) uint32_t s_tab[512];
    if constexpr (TYPE == 47) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    } else if constexpr (TYPE == 48 || TYPE == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), threadIdx.x, blockDim.x);
    }
    const int64_t g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nb * 32) return;
    const int64_t sb = g >> 5;
    const int lane = (int) (g & 31);
    const uint8_t * blk = x + sb * odce8_t2_sb_bytes<TYPE>();
    const float d = __half2float(*reinterpret_cast<const half *>(blk));
    const float eff = d * ((float) blk[2 + (lane >> 3)] / 255.0f) * odce8_t2_scale_mul<TYPE>();
    uint32_t w0 = 0, w1 = 0;
    odce8_t2_decode_lane<TYPE, false>(blk + 6, lane, s_tab, w0, w1, reinterpret_cast<const int8_t *>(s_tab));
    T * out = y + g * 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j]     = odce8_from_f32<T>((float) (int8_t) ((w0 >> (8 * j)) & 0xFFu) * eff);
        out[j + 4] = odce8_from_f32<T>((float) (int8_t) ((w1 >> (8 * j)) & 0xFFu) * eff);
    }
}

static const uint32_t * odce8_get_e8p12_tab_cur() {
    int phys = 0;
    (void) cudaGetDevice(&phys);
    if (phys < 0 || phys >= GGML_CUDA_MAX_DEVICES) return nullptr;
    uint32_t * p = g_odce8_e8p12_tab[phys].load(std::memory_order_acquire);
    if (p) return p;
    std::lock_guard<std::mutex> lk(g_odce8_e8p12_mtx);
    p = g_odce8_e8p12_tab[phys].load(std::memory_order_relaxed);
    if (p) return p;
    struct Cand { int n2; uint8_t v[8]; };
    Cand cands[1024]; int cnt = 0;
    const uint8_t vals[4] = {1, 3, 5, 7};
    for (int i0=0;i0<4;++i0) for (int i1=0;i1<4;++i1) for (int i2=0;i2<4;++i2) for (int i3=0;i3<4;++i3)
    for (int i4=0;i4<4;++i4) for (int i5=0;i5<4;++i5) for (int i6=0;i6<4;++i6) for (int i7=0;i7<4;++i7) {
        const int n2 = vals[i0]*vals[i0]+vals[i1]*vals[i1]+vals[i2]*vals[i2]+vals[i3]*vals[i3]
                     + vals[i4]*vals[i4]+vals[i5]*vals[i5]+vals[i6]*vals[i6]+vals[i7]*vals[i7];
        if (n2 <= 48 && cnt < 1024) {
            cands[cnt].n2 = n2;
            cands[cnt].v[0]=vals[i0]; cands[cnt].v[1]=vals[i1]; cands[cnt].v[2]=vals[i2]; cands[cnt].v[3]=vals[i3];
            cands[cnt].v[4]=vals[i4]; cands[cnt].v[5]=vals[i5]; cands[cnt].v[6]=vals[i6]; cands[cnt].v[7]=vals[i7];
            ++cnt;
        }
    }
    std::sort(cands, cands + cnt, [](const Cand & a, const Cand & b) {
        if (a.n2 != b.n2) return a.n2 < b.n2;
        for (int j=0;j<8;++j) if (a.v[j] != b.v[j]) return a.v[j] < b.v[j];
        return false;
    });
    uint32_t h_tab[512];
    for (int i=0;i<256;++i) {
        uint8_t par = 0; for (int j=0;j<8;++j) par ^= (uint8_t)((cands[i].v[j]>>1)&1u);
        uint32_t w0=0,w1=0; std::memcpy(&w0,cands[i].v,4); std::memcpy(&w1,cands[i].v+4,4);
        h_tab[2*i] = w0 | ((uint32_t)(par&1u)<<31); h_tab[2*i+1] = w1;
    }
    uint32_t * d_tab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tab, 2048));
    CUDA_CHECK(cudaMemcpy(d_tab, h_tab, 2048, cudaMemcpyHostToDevice));
    g_odce8_e8p12_tab[phys].store(d_tab, std::memory_order_release);
    return d_tab;
}

void ggml_cuda_dequantize_odce8_e8p12_f16(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<half, 47><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, odce8_get_e8p12_tab_cur(), nb);
}
void ggml_cuda_dequantize_odce8_qtip25_f16(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<half, 48><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}
void ggml_cuda_dequantize_odce8_qtip30_f16(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<half, 49><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}
void ggml_cuda_dequantize_odce8_s4k_f16(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<half, 50><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}
void ggml_cuda_dequantize_odce8_e8p12_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<nv_bfloat16, 47><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, odce8_get_e8p12_tab_cur(), nb);
}
void ggml_cuda_dequantize_odce8_qtip25_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<nv_bfloat16, 48><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}
void ggml_cuda_dequantize_odce8_qtip30_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<nv_bfloat16, 49><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}
void ggml_cuda_dequantize_odce8_s4k_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<nv_bfloat16, 50><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}
void ggml_cuda_dequantize_odce8_e8p12_f32(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<float, 47><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, odce8_get_e8p12_tab_cur(), nb);
}
void ggml_cuda_dequantize_odce8_qtip25_f32(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<float, 48><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}
void ggml_cuda_dequantize_odce8_qtip30_f32(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<float, 49><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}
void ggml_cuda_dequantize_odce8_s4k_f32(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_ODCE8_SB;
    k_dequant_odce8_t2<float, 50><<<(nb * 32 + 255) / 256, 256, 0, stream>>>((const uint8_t *) vx, y, nullptr, nb);
}

static __device__ __forceinline__ int odce8_dp4a(int a, int b, int c) {
#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4_M) || defined(RDNA4))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(GGML_USE_HIP) && (defined(RDNA2) || defined(CDNA) || defined(__gfx906__))
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif !defined(GGML_USE_HIP) && (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += (int)(int8_t)(a)       * (int)(int8_t)(b);
    r += (int)(int8_t)(a >> 8)  * (int)(int8_t)(b >> 8);
    r += (int)(int8_t)(a >> 16) * (int)(int8_t)(b >> 16);
    r += (int)(int8_t)(a >> 24) * (int)(int8_t)(b >> 24);
    return r;
#endif
}

static inline bool odce8_t2_use_q8() {
    static const bool enabled = []() {
        const char * env = std::getenv("ODCE8_T2_Q8");
        return (env == nullptr || env[0] != '0');
    }();
    return enabled;
}

// In-register per-64 Q8 activation quantizer for 8 lanes per 64-weight group (lane 8g..8g+7)
static __device__ __forceinline__ void odce8_quant8_inreg(
        float4 xa, float4 xb, uint32_t & xq0, uint32_t & xq1, float & x_scale) {
    float am = fmaxf(fmaxf(fabsf(xa.x), fabsf(xa.y)), fmaxf(fabsf(xa.z), fabsf(xa.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(xb.x), fabsf(xb.y)), fmaxf(fabsf(xb.z), fabsf(xb.w))));
    am = fmaxf(am, odce8_shfl_xor(am, 1));
    am = fmaxf(am, odce8_shfl_xor(am, 2));
    am = fmaxf(am, odce8_shfl_xor(am, 4));
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    x_scale = am * (1.0f / 127.0f);
    auto qclamp = [&](float v) -> uint32_t {
        int q = __float2int_rn(v * inv);
        q = max(-127, min(127, q));
        return (uint32_t)(uint8_t)q;
    };
    xq0 = qclamp(xa.x) | (qclamp(xa.y) << 8) | (qclamp(xa.z) << 16) | (qclamp(xa.w) << 24);
    xq1 = qclamp(xb.x) | (qclamp(xb.y) << 8) | (qclamp(xb.z) << 16) | (qclamp(xb.w) << 24);
}

// Per-64 INT8 activation quantizer aligned with Tier 2 sub[0..3] (vectorized float4 + uint32_t).
// Grid: (K / 256, n_rows), Block: (128) = 4 warps = 4 groups of 64 elements.
static __global__ void __launch_bounds__(128) k_odce8_quant_x_i8_g64(
        const float * __restrict__ x,
        int8_t      * __restrict__ x_q,
        float       * __restrict__ x_sc,
        int n_grp, int n_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = blockIdx.x * 4 + warp;
    const int row  = blockIdx.y;
    if (row >= n_rows) return;
    const size_t base = ((size_t) row * n_grp + g) * 64;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float am = 0.0f;
    if (lane < 16) {
        v = *reinterpret_cast<const float4 *>(x + base + lane * 4);
        am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    }
    am = fmaxf(am, odce8_shfl_xor(am, 8));
    am = fmaxf(am, odce8_shfl_xor(am, 4));
    am = fmaxf(am, odce8_shfl_xor(am, 2));
    am = fmaxf(am, odce8_shfl_xor(am, 1));
    if (lane == 0) x_sc[(size_t) row * n_grp + g] = am * (1.0f / 127.0f);
    if (lane < 16) {
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const uint32_t q0 = (uint32_t) (uint8_t) max(-127, min(127, __float2int_rn(v.x * inv)));
        const uint32_t q1 = (uint32_t) (uint8_t) max(-127, min(127, __float2int_rn(v.y * inv)));
        const uint32_t q2 = (uint32_t) (uint8_t) max(-127, min(127, __float2int_rn(v.z * inv)));
        const uint32_t q3 = (uint32_t) (uint8_t) max(-127, min(127, __float2int_rn(v.w * inv)));
        *reinterpret_cast<uint32_t *>(x_q + base + lane * 4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

template <int TYPE>
static __device__ __forceinline__ float odce8_t2_row_dot_q8_preq(
        const uint8_t * wp, int nsb,
        const int8_t  * x_q, const float * x_sc,
        const uint32_t * s_e8p12, int lane, const int8_t * s_qlut = nullptr) {
    const int g = lane >> 3;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    float acc = 0.0f;
    #pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = wp + (size_t) sb * SB;
        const float eff = __half2float(*reinterpret_cast<const half *>(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f)) * odce8_t2_scale_mul<TYPE>();
        uint32_t w0 = 0, w1 = 0;
        odce8_t2_decode_lane<TYPE, true>(blk + 6, lane, s_e8p12, w0, w1, s_qlut);
        const int2 xq = *reinterpret_cast<const int2 *>(x_q + sb * 256 + lane * 8);
        const float xs = x_sc[sb * 4 + g];
        int isum = odce8_dp4a((int) w0, xq.x, 0);
        isum = odce8_dp4a((int) w1, xq.y, isum);
        acc = fmaf(eff * xs, (float) isum, acc);
    }
    return odce8_warp_sum(acc);
}

template <int TYPE>
static __global__ void __launch_bounds__(128) k_odce8_t2_mul_mat_vec_q8(
        const uint8_t  * __restrict__ W,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ dst,
        int M, int K) {
    __shared__ __align__(16) uint32_t s_tab[512];
    if constexpr (TYPE == 47) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    } else if constexpr (TYPE == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), threadIdx.x, blockDim.x);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x * 4 + warp;
    const int tok  = blockIdx.y;
    if (row >= M) return;
    const int nsb = K / QK_ODCE8_SB;
    const int n_grp = nsb * 4;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const uint8_t * rp = W + (size_t) row * nsb * SB;
    const float v = odce8_t2_row_dot_q8_preq<TYPE>(
        rp, nsb, x_q + (size_t) tok * K, x_sc + (size_t) tok * n_grp, s_tab, lane,
        reinterpret_cast<const int8_t *>(s_tab));
    if (lane == 0) dst[(size_t) tok * M + row] = v;
}

template <int TYPE>
static __global__ void __launch_bounds__(128) k_odce8_t2_mul_mat_vec(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ x,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ dst,
        int M, int K) {
    __shared__ __align__(16) uint32_t s_tab[512];
    if constexpr (TYPE == 47) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    } else if constexpr (TYPE == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), threadIdx.x, blockDim.x);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    const int tok = blockIdx.y;
    if (row >= M) return;
    const int nsb = K / QK_ODCE8_SB;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const uint8_t * rp = W + (size_t) row * nsb * SB;
    const float * xt = x + (size_t) tok * K;
    float acc = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = rp + (size_t) sb * SB;
        const float d = __half2float(*reinterpret_cast<const half *>(blk));
        const float eff = d * ((float) blk[2 + (lane >> 3)] / 255.0f) * odce8_t2_scale_mul<TYPE>();
        uint32_t w0 = 0, w1 = 0;
        odce8_t2_decode_lane<TYPE, true>(blk + 6, lane, s_tab, w0, w1, reinterpret_cast<const int8_t *>(s_tab));
        const float4 xa = *reinterpret_cast<const float4 *>(xt + sb * 256 + lane * 8);
        const float4 xb = *reinterpret_cast<const float4 *>(xt + sb * 256 + lane * 8 + 4);
        float s = 0.0f;
        s = fmaf((float) (int8_t) (w0),       xa.x, s);
        s = fmaf((float) (int8_t) (w0 >> 8),  xa.y, s);
        s = fmaf((float) (int8_t) (w0 >> 16), xa.z, s);
        s = fmaf((float) (int8_t) (w0 >> 24), xa.w, s);
        s = fmaf((float) (int8_t) (w1),       xb.x, s);
        s = fmaf((float) (int8_t) (w1 >> 8),  xb.y, s);
        s = fmaf((float) (int8_t) (w1 >> 16), xb.z, s);
        s = fmaf((float) (int8_t) (w1 >> 24), xb.w, s);
        acc = fmaf(eff, s, acc);
    }
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += odce8_shfl_xor(acc, o);
    if (lane == 0) dst[(size_t) tok * M + row] = acc;
}

// =========================================================================
// Kernel 2: Register-Only Dense ODCE8 GEMV (ncols_dst <= 8)
// 4 warps/block (128 threads), 1 warp (32 lanes) per output row, LDS x cache
// =========================================================================

// =========================================================================
// Kernel 2b: Ultra-fast F16 tiny GEMV (fixes 23 us hipBLAS cliff on H-SVD core_b!)
// Grid: ((M + 3) / 4, 1, 1), Block: (128, 1, 1) -> 4 warps = 4 rows/block
// =========================================================================

static __global__ void __launch_bounds__(128) k_f16_gemv_tiny(
        const half  * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        int M, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const half * wr = w + (size_t) row * K;
    const int K4 = K >> 2;
    const float4 * x4 = (const float4 *) x;
    float acc = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 xv = x4[i];
        const half2 h0 = *(const half2 *) (wr + i * 4);
        const half2 h1 = *(const half2 *) (wr + i * 4 + 2);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        acc += f0.x * xv.x + f0.y * xv.y + f1.x * xv.z + f1.y * xv.w;
    }
    acc = odce8_warp_sum(acc);
    if (lane == 0) dst[row] = acc;
}

void ggml_cuda_op_odce8_f16_gemv_tiny(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    k_f16_gemv_tiny<<<(M + 3) / 4, 128, 0, ctx.stream()>>>(
        (const half *) src0->data, (const float *) src1->data, (float *) dst->data, M, K);
    CUDA_CHECK(cudaGetLastError());
}



template <bool IS_2B>
static __global__ void __launch_bounds__(128) k_odce8_mul_mat_vec(
        const uint8_t * __restrict__ w,
        const float * __restrict__ x,
        const uint64_t * __restrict__ lut2b,
        float * __restrict__ dst,
        int M, int K, int n_blk) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int t       = blockIdx.y;
    if (row >= M) return;

    const float4 * xt4 = (const float4 *) (x + (size_t) t * K);
    const size_t blk_sz = IS_2B ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const uint8_t * wrow = w + (size_t) row * n_blk * blk_sz;
    float acc = 0.0f;

    for (int b = 0; b < n_blk; ++b) {
        const uint8_t * bp = wrow + (size_t) b * blk_sz;
        const float d = IS_2B ? (0.5f * __half2float(*(const ggml_half *) bp))
                              : __half2float(*(const ggml_half *) bp);
        const uint8_t * qs = bp + 2;
        const int x_base4 = b * 128 + lane * 4;
        const float4 x0 = xt4[x_base4 + 0];
        const float4 x1 = xt4[x_base4 + 1];
        const float4 x2 = xt4[x_base4 + 2];
        const float4 x3 = xt4[x_base4 + 3];
        float b_acc;
        if constexpr (IS_2B) {
            const uint16_t * qs16 = (const uint16_t *) qs + 2 * lane;
            b_acc = odce8_dot8_2b_lut(qs16[0], lut2b, x0, x1)
                  + odce8_dot8_2b_lut(qs16[1], lut2b, x2, x3);
        } else {
            uint32_t bits0, bits1;
            odce8_load_3b_pair(qs, lane, bits0, bits1);
            b_acc = odce8_dot8_3b_fast(bits0, x0, x1)
                  + odce8_dot8_3b_fast(bits1, x2, x3);
        }
        acc += b_acc * d;
    }

    acc = odce8_warp_sum(acc);
    if (lane == 0) {
        dst[(size_t) t * M + row] = acc;
    }
}

static __global__ void __launch_bounds__(128) k_odce8_mul_mat_vec_i8_cached(
        const int8_t    * __restrict__ qs,
        const ggml_half * __restrict__ ds,
        const float     * __restrict__ x,
        float           * __restrict__ dst,
        int M, int K, int n_blk) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int t       = blockIdx.y;
    if (row >= M) return;

    const float4    * xt4  = (const float4 *) (x + (size_t) t * K);
    const int8_t    * wrow = qs + (size_t) row * K;
    const ggml_half * drow = ds + (size_t) row * n_blk;
    float acc = 0.0f;

    for (int b = 0; b < n_blk; ++b) {
        const float d = 0.5f * __half2float(drow[b]);
        const int x_base4 = b * 128 + lane * 4;
        const float b_acc = odce8_dot16_i8(
            wrow + b * 512 + lane * 16,
            xt4[x_base4 + 0], xt4[x_base4 + 1], xt4[x_base4 + 2], xt4[x_base4 + 3]);
        acc += b_acc * d;
    }

    acc = odce8_warp_sum(acc);
    if (lane == 0) {
        dst[(size_t) t * M + row] = acc;
    }
}

static __device__ __forceinline__ float odce8_div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

static __device__ __forceinline__ void odce8_fill_e8p12_tab_x2(uint2 * s_tab, const uint32_t * e8p12_tab, int tid, int nt) {
    for (int i = tid; i < 256; i += nt) {
        const uint32_t raw0 = e8p12_tab[i * 2];
        const uint32_t raw1 = e8p12_tab[i * 2 + 1];
        s_tab[i] = make_uint2(((raw0 & 0x7FFFFFFFu) << 1) | (raw0 & 0x80000000u), raw1 << 1);
    }
}

static __device__ __forceinline__ void odce8_fill_pair_lut_u4(uint16_t * dst, const uint16_t * src, int n_u16, int tid, int nt) {
    const int n_u4 = n_u16 >> 3;
    const uint4 * s4 = reinterpret_cast<const uint4 *>(src);
    uint4 * d4 = reinterpret_cast<uint4 *>(dst);
    for (int i = tid; i < n_u4; i += nt) d4[i] = s4[i];
}

template <int TYPE, bool UseLdsPairLut>
static __host__ __device__ __forceinline__ constexpr size_t odce8_t2_lut_bytes() {
    return (TYPE == 47) ? 0
         : (TYPE == 48) ? (UseLdsPairLut ? (8192 * sizeof(uint16_t)) : 0)
         : (TYPE == 49) ? (UseLdsPairLut ? (16384 * sizeof(uint16_t)) : 0)
         : 0;
}

template <int TYPE, bool UseLdsPairLut>
static __device__ __forceinline__ void odce8_t2_fill_codec_lut(void * s_lut, const uint32_t * /*e8p12_tab*/, int tid, int nt) {
    if constexpr (TYPE == 48 && UseLdsPairLut) {
        odce8_fill_pair_lut_u4(static_cast<uint16_t *>(s_lut), d_odce8_qtip25_pair, 8192, tid, nt);
        __syncthreads();
    } else if constexpr (TYPE == 49 && UseLdsPairLut) {
        odce8_fill_pair_lut_u4(static_cast<uint16_t *>(s_lut), d_odce8_qtip30_pair, 16384, tid, nt);
        __syncthreads();
    }
}

static __device__ __forceinline__ void odce8_e8p12_decode_fast(uint32_t v, const uint2 * s_tab, uint32_t & w0, uint32_t & w1) {
    const uint32_t idx = v & 0xFFu, flags = v >> 8;
    const uint32_t sg7 = flags & 0x7Fu;
    const uint2 mv = s_tab[idx];
    const uint32_t par = mv.x >> 31;
    const uint32_t m0 = mv.x & 0x7FFFFFFFu;
    const uint32_t m1 = mv.y;
    const uint32_t bit7 = ((uint32_t) __popc(sg7) ^ par) & 1u;
    const uint32_t sg = sg7 | (bit7 << 7);
    const uint32_t b0 = ((sg & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t n0 = b0 * 255u;
    const uint32_t b1 = (((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t n1 = b1 * 255u;
    const uint32_t x0 = m0 ^ n0;
    const uint32_t x1 = m1 ^ n1;
    if (flags & 0x80u) {
        w0 = x0 - (0x01010101u ^ b0);
        w1 = x1 - (0x01010101u ^ b1);
    } else {
        w0 = x0 + (0x01010101u + b0);
        w1 = x1 + (0x01010101u + b1);
    }
}

template <int K>
static __device__ __forceinline__ void odce8_qtip_unpack_win_lds(
        uint32_t u0, uint32_t u1, int lane, const uint16_t * s_pair, const int8_t * s_qlut,
        bool use_pair, uint32_t & w0, uint32_t & w1) {
    constexpr int max_h = (K == 5) ? 42 : 50;
    auto fetch_h = [&](int idx) -> uint32_t {
        const int c = (idx < max_h) ? idx : max_h;
        const uint32_t lo = (uint32_t) odce8_shfl_i32((int) u0, c & 31);
        const uint32_t hi = (uint32_t) odce8_shfl_i32((int) u1, c & 31);
        return (c < 32) ? lo : hi;
    };
    uint32_t e[6];
    if constexpr (K == 5) {
        const int bit0 = (lane == 0) ? 0 : (lane * 20 - 10);
        const int h0 = bit0 >> 4;
        const int sh = bit0 & 15;
        const uint32_t h_a = fetch_h(3 + h0);
        const uint32_t h_b = fetch_h(3 + h0 + 1);
        const uint32_t h_c = fetch_h(3 + h0 + 2);
        const uint32_t w_lo = h_a | (h_b << 16);
        uint32_t win = (sh <= 2) ? ((w_lo >> sh) & 0x3FFFFFFFu)
                                 : (((w_lo >> sh) | (h_c << (32 - sh))) & 0x3FFFFFFFu);
        if (lane == 0) win = (w_lo & 0xFFFFFu) << 10;
        #pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = (win >> (5 * i)) & 0x1Fu;
    } else {
        const int bit0 = (lane == 0) ? 0 : (lane * 24 - 12);
        const int h0 = bit0 >> 4;
        const int sh = bit0 & 15;
        const uint32_t h_a = fetch_h(3 + h0);
        const uint32_t h_b = fetch_h(3 + h0 + 1);
        const uint32_t h_c = fetch_h(3 + h0 + 2);
        const uint64_t raw = (uint64_t) h_a | ((uint64_t) h_b << 16) | ((uint64_t) h_c << 32);
        uint64_t win64 = raw >> sh;
        if (lane == 0) win64 = (raw & 0xFFFFFFULL) << 12;
        #pragma unroll
        for (int i = 0; i < 6; ++i) e[i] = (uint32_t) ((win64 >> (6 * i)) & 0x3FULL);
    }
    if (use_pair) {
        const uint32_t u_0 = ((((e[0] << K) | e[1]) & 0xFFu) << K) | e[2];
        const uint32_t u_1 = ((((e[1] << K) | e[2]) & 0xFFu) << K) | e[3];
        const uint32_t u_2 = ((((e[2] << K) | e[3]) & 0xFFu) << K) | e[4];
        const uint32_t u_3 = ((((e[3] << K) | e[4]) & 0xFFu) << K) | e[5];
        w0 = (uint32_t) s_pair[u_0] | ((uint32_t) s_pair[u_1] << 16);
        w1 = (uint32_t) s_pair[u_2] | ((uint32_t) s_pair[u_3] << 16);
    } else {
        uint32_t lo = 0u, hi = 0u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t u = ((((e[s] << K) | e[s + 1]) & 0xFFu) << K) | e[s + 2];
            const uint32_t h = odce8_qtip_hash_dev(u);
            const uint32_t b0 = (uint32_t) (uint8_t) s_qlut[h & 0xFFu];
            const uint32_t b1 = (uint32_t) (uint8_t) s_qlut[(h >> 8) & 0xFFu];
            if (s < 2) lo |= (b0 << (16 * s)) | (b1 << (16 * s + 8));
            else       hi |= (b0 << (16 * (s - 2))) | (b1 << (16 * (s - 2) + 8));
        }
        w0 = lo;
        w1 = hi;
    }
}

template <int TYPE, bool UseLdsPairLut>
static __device__ __forceinline__ void odce8_t2_load_sb_and_decode(
        const uint8_t * blk, int lane, const void * s_lut, float & eff, uint32_t & w0, uint32_t & w1) {
    const int g = lane >> 3;
    const float d = __half2float(*reinterpret_cast<const half *>(blk));
    eff = d * odce8_div255((uint32_t) blk[2 + g]) * odce8_t2_scale_mul<TYPE>();

    if constexpr (TYPE == 47) {
        const uint32_t v = odce8_ld16_dev(blk + 6 + 2 * lane);
        odce8_e8p12_decode_fast(v, c_odce8_e8p12_tab_x2, w0, w1);
    } else if constexpr (TYPE == 48) {
        if constexpr (UseLdsPairLut) {
            const uint16_t * s_pair = static_cast<const uint16_t *>(s_lut);
            uint32_t e[6];
            odce8_qtip_extract_e5_32(blk + 6, lane, e);
            const uint32_t u0 = ((((e[0] << 5) | e[1]) & 0xFFu) << 5) | e[2];
            const uint32_t u1 = ((((e[1] << 5) | e[2]) & 0xFFu) << 5) | e[3];
            const uint32_t u2 = ((((e[2] << 5) | e[3]) & 0xFFu) << 5) | e[4];
            const uint32_t u3 = ((((e[3] << 5) | e[4]) & 0xFFu) << 5) | e[5];
            w0 = (uint32_t) s_pair[u0] | ((uint32_t) s_pair[u1] << 16);
            w1 = (uint32_t) s_pair[u2] | ((uint32_t) s_pair[u3] << 16);
        } else {
            // 256B constant scalar LUT: 0 B LDS, 0 L0 thrash (vs 16KB/32KB global pair-LUT)
            odce8_qtip_decode_lane_i8<5>(blk + 6, lane, c_odce8_qtip_lut, w0, w1);
        }
    } else if constexpr (TYPE == 49) {
        if constexpr (UseLdsPairLut) {
            const uint16_t * s_pair = static_cast<const uint16_t *>(s_lut);
            uint32_t e[6];
            odce8_qtip_extract_e6_32(blk + 6, lane, e);
            const uint32_t u0 = ((e[0] & 3u) << 12) | (e[1] << 6) | e[2];
            const uint32_t u1 = ((e[1] & 3u) << 12) | (e[2] << 6) | e[3];
            const uint32_t u2 = ((e[2] & 3u) << 12) | (e[3] << 6) | e[4];
            const uint32_t u3 = ((e[3] & 3u) << 12) | (e[4] << 6) | e[5];
            w0 = (uint32_t) s_pair[u0] | ((uint32_t) s_pair[u1] << 16);
            w1 = (uint32_t) s_pair[u2] | ((uint32_t) s_pair[u3] << 16);
        } else {
            odce8_qtip_decode_lane_i8<6>(blk + 6, lane, c_odce8_qtip_lut, w0, w1);
        }
    } else {
        odce8_s4k_decode_lane_i8(blk + 6, lane, w0, w1);
    }
}

// ZERO-LDS, ZERO-__syncthreads(), ZERO-shuffle direct decode GEMV (max occupancy on RDNA4!)
template <int TYPE, int RB>
static __global__ void __launch_bounds__(128) k_odce8_t2_mul_mat_vec_q8_nolut(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ x_q,
        const float   * __restrict__ x_sc,
        float * __restrict__ dst,
        int M, int K) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = ((int) blockIdx.x * 4 + warp) * RB;
    if (row0 >= M) return;
    const int g = lane >> 3;
    const int nsb = K / QK_ODCE8_SB;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const size_t row_bytes = (size_t) nsb * SB;
    float acc[RB];
    #pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

    #pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const int2 xq = *reinterpret_cast<const int2 *>(x_q + sb * 256 + lane * 8);
        const float xs = x_sc[sb * 4 + g];
        #pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (RB > 1 && row >= M) continue;
            const uint8_t * blk = W + (size_t) row * row_bytes + (size_t) sb * SB;
            float eff;
            uint32_t w0, w1;
            odce8_t2_load_sb_and_decode<TYPE, false>(blk, lane, nullptr, eff, w0, w1);
            int isum = odce8_dp4a((int) w0, xq.x, 0);
            isum = odce8_dp4a((int) w1, xq.y, isum);
            acc[r] = fmaf(eff * xs, (float) isum, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RB; ++r) {
        const int row = row0 + r;
        if (RB > 1 && row >= M) continue;
        const float v = odce8_warp_sum(acc[r]);
        if (lane == 0) dst[row] = v;
    }
}

template <int TYPE>
static __global__ void __launch_bounds__(128) k_odce8_t2_mul_mat_vec_q8_fast(
        const uint8_t  * __restrict__ W,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ dst,
        int M, int K) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    odce8_t2_fill_codec_lut<TYPE, false>(s_tab, e8p12_tab, tid, 128);
    const int row = (int) blockIdx.x * 4 + warp;
    if (row >= M) return;
    const int g = lane >> 3;
    const int nsb = K / QK_ODCE8_SB;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const uint8_t * rp = W + (size_t) row * nsb * SB;
    float acc = 0.0f;
    #pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = rp + (size_t) sb * SB;
        float eff;
        uint32_t w0, w1;
        odce8_t2_load_sb_and_decode<TYPE, false>(blk, lane, s_tab, eff, w0, w1);
        const int2 xq = *reinterpret_cast<const int2 *>(x_q + sb * 256 + lane * 8);
        const float xs = x_sc[sb * 4 + g];
        int isum = odce8_dp4a((int) w0, xq.x, 0);
        isum = odce8_dp4a((int) w1, xq.y, isum);
        acc = fmaf(eff * xs, (float) isum, acc);
    }
    const float v = odce8_warp_sum(acc);
    if (lane == 0) dst[row] = v;
}

template <int TYPE, int RB, bool UseLdsPairLut>
static __global__ void __launch_bounds__(128) k_odce8_t2_mul_mat_vec_q8_persist(
        const uint8_t  * __restrict__ W,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ dst,
        int M, int K) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    void * s_lut = smem_raw;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    odce8_t2_fill_codec_lut<TYPE, UseLdsPairLut>(s_lut, e8p12_tab, tid, 128);

    const int g = lane >> 3;
    const int nsb = K / QK_ODCE8_SB;
    const int n_grp = nsb * 4;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const size_t row_bytes = (size_t) nsb * SB;
    const int tok = blockIdx.y;
    const int8_t * xq_t = x_q + (size_t) tok * K;
    const float  * xs_t = x_sc + (size_t) tok * n_grp;
    float * dst_t = dst + (size_t) tok * M;
    const int step = (int) gridDim.x * 4 * RB;

    for (int row0 = ((int) blockIdx.x * 4 + warp) * RB; row0 < M; row0 += step) {
        float acc[RB];
        #pragma unroll
        for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

        for (int sb = 0; sb < nsb; ++sb) {
            const int2 xq = *reinterpret_cast<const int2 *>(xq_t + sb * 256 + lane * 8);
            const float xs = xs_t[sb * 4 + g];
            #pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int row = row0 + r;
                if (row >= M) continue;
                const uint8_t * blk = W + (size_t) row * row_bytes + (size_t) sb * SB;
                float eff;
                uint32_t w0, w1;
                odce8_t2_load_sb_and_decode<TYPE, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                int isum = odce8_dp4a((int) w0, xq.x, 0);
                isum = odce8_dp4a((int) w1, xq.y, isum);
                acc[r] = fmaf(eff * xs, (float) isum, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (row >= M) continue;
            const float v = odce8_warp_sum(acc[r]);
            if (lane == 0) dst_t[row] = v;
        }
    }
}

// 16-warp (BS=512) Persistent Grid-Stride Decode GEMV (N == 1) sharing one 16/32 KiB LDS pair-LUT
template <int TYPE>
static __global__ void __launch_bounds__(512) k_odce8_t2_mul_mat_vec_q8_persist512(
        const uint8_t  * __restrict__ W,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ dst,
        int M, int K) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    void * s_lut = smem_raw;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    odce8_t2_fill_codec_lut<TYPE, true>(s_lut, e8p12_tab, tid, 512);

    const int g = lane >> 3;
    const int nsb = K / QK_ODCE8_SB;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const size_t row_bytes = (size_t) nsb * SB;
    const int step = (int) gridDim.x * 16;

    for (int row = (int) blockIdx.x * 16 + warp; row < M; row += step) {
        float acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const int2 xq = *reinterpret_cast<const int2 *>(x_q + sb * 256 + lane * 8);
            const float xs = x_sc[sb * 4 + g];
            const uint8_t * blk = W + (size_t) row * row_bytes + (size_t) sb * SB;
            float eff;
            uint32_t w0, w1;
            odce8_t2_load_sb_and_decode<TYPE, true>(blk, lane, s_lut, eff, w0, w1);
            int isum = odce8_dp4a((int) w0, xq.x, 0);
            isum = odce8_dp4a((int) w1, xq.y, isum);
            acc = fmaf(eff * xs, (float) isum, acc);
        }
        const float v = odce8_warp_sum(acc);
        if (lane == 0) dst[row] = v;
    }
}

// 100% odd-symmetric half of c_odce8_qtip_lut[0..127] packed as 1 uint32_t per lane (0 B LDS, 0 bank conflicts).
// Roundtrip verified: 0 mismatches across all 256 indices (Wave32 RDNA, Wave64 CDNA, CUDA, Metal, SYCL).
alignas(16) static __device__ __constant__ uint32_t c_odce8_qtip_half_lut[32] = {
    0x9F999181u, 0xADAAA7A3u, 0xB5B3B1AFu, 0xBCBAB9B7u, 0xC1C0BFBDu, 0xC5C4C3C2u, 0xC9C8C7C7u, 0xCDCCCBCAu,
    0xD0CFCFCEu, 0xD3D2D2D1u, 0xD6D5D5D4u, 0xD9D8D7D7u, 0xDBDBDAD9u, 0xDEDDDCDCu, 0xE0DFDFDEu, 0xE2E1E1E0u,
    0xE4E4E3E3u, 0xE6E6E5E5u, 0xE8E8E7E7u, 0xEAEAE9E9u, 0xECECEBEBu, 0xEEEEEDEDu, 0xF0EFEFEFu, 0xF2F1F1F0u,
    0xF4F3F3F2u, 0xF5F5F4F4u, 0xF7F7F6F6u, 0xF9F8F8F8u, 0xFBFAFAF9u, 0xFCFCFBFBu, 0xFEFEFDFDu, 0x00FFFFFEu,
};

static __device__ __forceinline__ uint32_t odce8_qtip_half_lut_word(int lane) {
    return c_odce8_qtip_half_lut[lane & 31];
}

static __device__ __forceinline__ uint32_t odce8_shfl_u32_w32(uint32_t v, int src_lane) {
#if defined(GGML_USE_HIP)
    return static_cast<uint32_t>(__shfl(static_cast<int>(v), src_lane, 32));
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane, 32);
#endif
}

static __device__ __forceinline__ uint32_t odce8_qtip_reglut_byte(uint32_t lut_reg, uint32_t idx) {
    const uint32_t flip = idx & 0x80u;
    const uint32_t i7 = flip ? (255u - idx) : idx;
    const uint32_t w = odce8_shfl_u32_w32(lut_reg, static_cast<int>(i7 >> 2));
    const int sv = static_cast<int>(static_cast<int8_t>((w >> ((i7 & 3u) * 8u)) & 0xFFu));
    return static_cast<uint32_t>(static_cast<uint8_t>(flip ? -sv : sv));
}

// Coalesced QTIP decoder: 1-VGPR odd-symmetric LUT via width-32 shuffle (0 B LDS, 0 bank conflicts, 0 constant loads).
template <int K>
static __device__ __forceinline__ void odce8_qtip_decode_lane_reglut_i8(
        const uint8_t * pl, int lane, uint32_t lut_reg, uint32_t & w0, uint32_t & w1) {
    uint32_t e[6];
    if constexpr (K == 5) {
        odce8_qtip_extract_e5_32(pl, lane, e);
    } else {
        odce8_qtip_extract_e6_32(pl, lane, e);
    }
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t u = (K == 6)
            ? (((e[s] & 3u) << 12) | (e[s + 1] << 6) | e[s + 2])
            : (((((e[s] << K) | e[s + 1]) & 0xFFu) << K) | e[s + 2]);
        const uint32_t h = odce8_qtip_hash_dev(u);
        const uint32_t b0 = odce8_qtip_reglut_byte(lut_reg, h & 0xFFu);
        const uint32_t b1 = odce8_qtip_reglut_byte(lut_reg, (h >> 8) & 0xFFu);
        if (s < 2) lo |= (b0 << (16 * s)) | (b1 << (16 * s + 8));
        else       hi |= (b0 << (16 * (s - 2))) | (b1 << (16 * (s - 2) + 8));
    }
    w0 = lo;
    w1 = hi;
}

template <int TYPE, int RB>
static __global__ void __launch_bounds__(128) k_odce8_t2_mul_mat_vec_q8_reglut(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ x_q,
        const float   * __restrict__ x_sc,
        float * __restrict__ dst,
        int M, int K) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = ((int) blockIdx.x * 4 + warp) * RB;
    if (row0 >= M) return;
    const int g = lane >> 3;
    const int nsb = K / QK_ODCE8_SB;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const size_t row_bytes = (size_t) nsb * SB;
    const uint32_t lut_reg = odce8_qtip_half_lut_word(lane);
    float acc[RB];
    #pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

    #pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const int2 xq = *reinterpret_cast<const int2 *>(x_q + sb * 256 + lane * 8);
        const float xs = x_sc[sb * 4 + g];
        #pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = row0 + r;
            if (RB > 1 && row >= M) continue;
            const uint8_t * blk = W + (size_t) row * row_bytes + (size_t) sb * SB;
            const float eff = __half2float(__ushort_as_half(static_cast<unsigned short>(odce8_ld16_dev(blk))))
                            * odce8_div255(blk[2 + g]) * odce8_t2_scale_mul<TYPE>();
            uint32_t w0, w1;
            if constexpr (TYPE == 48) {
                odce8_qtip_decode_lane_reglut_i8<5>(blk + 6, lane, lut_reg, w0, w1);
            } else {
                odce8_qtip_decode_lane_reglut_i8<6>(blk + 6, lane, lut_reg, w0, w1);
            }
            int isum = odce8_dp4a((int) w0, xq.x, 0);
            isum = odce8_dp4a((int) w1, xq.y, isum);
            acc[r] = fmaf(eff * xs, (float) isum, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < RB; ++r) {
        const int row = row0 + r;
        if (RB > 1 && row >= M) continue;
        const float v = odce8_warp_sum(acc[r]);
        if (lane == 0) dst[row] = v;
    }
}

struct Odce8T2TuneCfg {
    int decode_mode = 0;      // 0=direct, 1=persist_rb1, 2=persist_rb2, 3=nolut_rb1, 4=nolut_rb2, 5=persist512_pairlut, 6=reglut_rb1, 7=reglut_rb2
    int decode_blocks = 256;
    int decode_pairlut = 0;
    int prefill_pairlut = 0;
    int wmma_mode = 0;        // 0=tiled, 1=legacy
    int prefill_tile = 1;     // 0=32x128, 1=64x128 (2=128x128 disabled due to VGPR spilling)
    bool loaded = false;
};

static inline bool odce8_t2_valid_tune_cfg(const Odce8T2TuneCfg & c) {
    return c.decode_mode >= 0 && c.decode_mode <= 7 &&
           c.decode_blocks >= 32 && c.decode_blocks <= 16384 &&
           (c.decode_pairlut == 0 || c.decode_pairlut == 1) &&
           (c.prefill_pairlut == 0 || c.prefill_pairlut == 1) &&
           (c.wmma_mode == 0 || c.wmma_mode == 1) &&
           (c.prefill_tile == 0 || c.prefill_tile == 1);
}

static Odce8T2TuneCfg g_odce8_t2_tune[GGML_CUDA_MAX_DEVICES][4]; // idx = type - 47 (47..50)
static std::mutex g_odce8_t2_tune_mtx;

static Odce8T2TuneCfg odce8_t2_default_tune(int type, int cu_count) {
    Odce8T2TuneCfg t;
    t.decode_mode = 3; // nolut_rb1 default (0 LDS, 0 sync, 0 shuffles)
    t.decode_blocks = std::max(64, cu_count * 4);
    t.decode_pairlut = (type == 48) ? 1 : 0;
    t.prefill_pairlut = 0;
    t.wmma_mode = 0;
    t.prefill_tile = 1; // 64x128 default on RDNA4
    return t;
}

static std::string odce8_cache_dir() {
    if (const char * e = std::getenv("OCTAQUANTA_CACHE_DIR")) {
        if (e[0] != '\0') return std::string(e);
    }
#if defined(_WIN32)
    if (const char * e = std::getenv("LOCALAPPDATA")) {
        if (e[0] != '\0') return std::string(e) + "\\OctaQuanta\\cache";
    }
    return "octaquanta_cache";
#else
    if (const char * e = std::getenv("XDG_CACHE_HOME")) {
        if (e[0] != '\0') return std::string(e) + "/octaquanta";
    }
    if (const char * e = std::getenv("HOME")) {
        if (e[0] != '\0') return std::string(e) + "/.cache/octaquanta";
    }
    return ".octaquanta_cache";
#endif
}

static inline void odce8_ev_create(cudaEvent_t * ev) {
#if defined(GGML_USE_HIP)
    (void) hipEventCreate(ev);
#else
    (void) cudaEventCreate(ev);
#endif
}

static inline float odce8_ev_elapsed(cudaEvent_t e0, cudaEvent_t e1) {
    float ms = 1e9f;
#if defined(GGML_USE_HIP)
    (void) hipEventElapsedTime(&ms, e0, e1);
#else
    (void) cudaEventElapsedTime(&ms, e0, e1);
#endif
    return ms;
}

template <int TYPE>
static float odce8_t2_bench_dec(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int dmode, int blocks, int pairlut, cudaStream_t stream) {
    auto launch = [&]() {
        if (dmode == 3) {
            dim3 grid((M + 3) / 4, 1, 1);
            k_odce8_t2_mul_mat_vec_q8_nolut<TYPE, 1><<<grid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
        } else if (dmode == 4) {
            dim3 grid((M + 7) / 8, 1, 1);
            k_odce8_t2_mul_mat_vec_q8_nolut<TYPE, 2><<<grid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
        } else if ((dmode == 6 || dmode == 7) && (TYPE == 48 || TYPE == 49)) {
            if constexpr (TYPE == 48 || TYPE == 49) {
                if (dmode == 6) {
                    dim3 grid((M + 3) / 4, 1, 1);
                    k_odce8_t2_mul_mat_vec_q8_reglut<TYPE, 1><<<grid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
                } else {
                    dim3 grid((M + 7) / 8, 1, 1);
                    k_odce8_t2_mul_mat_vec_q8_reglut<TYPE, 2><<<grid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
                }
            }
        } else if (dmode == 5 && (TYPE == 48 || TYPE == 49)) {
            if constexpr (TYPE == 48 || TYPE == 49) {
                const int nblk = std::min(blocks, (M + 15) / 16);
                dim3 grid(nblk, 1, 1);
                constexpr size_t kS = odce8_t2_lut_bytes<TYPE, true>();
                k_odce8_t2_mul_mat_vec_q8_persist512<TYPE><<<grid, 512, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
            }
        } else if (dmode == 0) {
            dim3 grid((M + 3) / 4, 1, 1);
            if constexpr (TYPE == 49) {
                k_odce8_t2_mul_mat_vec_q8_fast<TYPE><<<grid, 128, 0, stream>>>(W, x_q, x_sc, e12, dst, M, K);
            } else {
                k_odce8_t2_mul_mat_vec_q8<TYPE><<<grid, 128, 0, stream>>>(W, x_q, x_sc, e12, dst, M, K);
            }
        } else {
            const bool is_rb2 = (dmode == 2);
            const int nblk = is_rb2 ? std::min(blocks, (M + 7) / 8) : std::min(blocks, (M + 3) / 4);
            dim3 grid(nblk, 1, 1);
            if constexpr (TYPE == 48 || TYPE == 49) {
                if (pairlut) {
                    constexpr size_t kS = odce8_t2_lut_bytes<TYPE, true>();
                    if (is_rb2) k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 2, true><<<grid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
                    else        k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 1, true><<<grid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
                } else {
                    constexpr size_t kS = odce8_t2_lut_bytes<TYPE, false>();
                    if (is_rb2) k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 2, false><<<grid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
                    else        k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 1, false><<<grid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
                }
            } else {
                constexpr size_t kS = odce8_t2_lut_bytes<TYPE, true>();
                if (is_rb2) k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 2, true><<<grid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
                else        k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 1, true><<<grid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
            }
        }
    };
    (void) cudaGetLastError();
    launch();
    launch();
    if (cudaGetLastError() != cudaSuccess) return 1e9f;
    cudaEvent_t ev0, ev1;
    odce8_ev_create(&ev0); odce8_ev_create(&ev1);
    (void) cudaEventRecord(ev0, stream);
    for (int i = 0; i < 12; ++i) launch();
    const bool launch_ok = (cudaGetLastError() == cudaSuccess);
    (void) cudaEventRecord(ev1, stream);
    const bool sync_ok = launch_ok && (cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 1e9f;
    if (sync_ok) {
        ms = odce8_ev_elapsed(ev0, ev1);
    } else {
        (void) cudaGetLastError();
    }
    (void) cudaEventDestroy(ev0); (void) cudaEventDestroy(ev1);
    return ms;
}

template <int TYPE>
static void odce8_t2_launch_wmma_tiled(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int nsb, int use_pair, int tile_mode, cudaStream_t stream);

template <int TYPE>
static void odce8_t2_launch_cuda_imma_tiled(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int nsb, int use_pair, int tile_mode, cudaStream_t stream);

template <int TYPE>
static float odce8_t2_bench_pf(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int use_pair, int tile_mode, bool use_cuda_imma, cudaStream_t stream) {
    const int nsb = K / QK_ODCE8_SB;
    (void) cudaGetLastError();
    if (use_cuda_imma) {
        odce8_t2_launch_cuda_imma_tiled<TYPE>(W, x_q, x_sc, e12, dst, M, K, T, nsb, use_pair, tile_mode, stream);
    } else {
        odce8_t2_launch_wmma_tiled<TYPE>(W, x_q, x_sc, e12, dst, M, K, T, nsb, use_pair, tile_mode, stream);
    }
    if (cudaGetLastError() != cudaSuccess) return 1e9f;
    cudaEvent_t ev0, ev1;
    odce8_ev_create(&ev0); odce8_ev_create(&ev1);
    (void) cudaEventRecord(ev0, stream);
    for (int i = 0; i < 4; ++i) {
        if (use_cuda_imma) {
            odce8_t2_launch_cuda_imma_tiled<TYPE>(W, x_q, x_sc, e12, dst, M, K, T, nsb, use_pair, tile_mode, stream);
        } else {
            odce8_t2_launch_wmma_tiled<TYPE>(W, x_q, x_sc, e12, dst, M, K, T, nsb, use_pair, tile_mode, stream);
        }
    }
    const bool launch_ok = (cudaGetLastError() == cudaSuccess);
    (void) cudaEventRecord(ev1, stream);
    const bool sync_ok = launch_ok && (cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 1e9f;
    if (sync_ok) {
        ms = odce8_ev_elapsed(ev0, ev1);
    } else {
        (void) cudaGetLastError();
    }
    (void) cudaEventDestroy(ev0); (void) cudaEventDestroy(ev1);
    return ms;
}

template <int TYPE>
static Odce8T2TuneCfg odce8_t2_get_tune(
        ggml_backend_cuda_context & ctx,
        const uint8_t * W, int M, int K, int T_hint, bool is_prefill) {
    (void) T_hint;
    (void) is_prefill;
    const int dev = ctx.device;
    const int idx = TYPE - 47;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || idx < 0 || idx >= 4) {
        return odce8_t2_default_tune(TYPE, 64);
    }
    if (g_odce8_t2_tune[dev][idx].loaded) return g_odce8_t2_tune[dev][idx];

    static const int at_mode = []() {
        const char * e = std::getenv("ODCE8_AUTOTUNE");
        if (e && e[0] == '0') return 0;
        if (e && std::strcmp(e, "force") == 0) return 2;
        return 1;
    }();
    cudaDeviceProp prop{};
    const int phys = ggml_cuda_info().devices[dev].physical_device;
    int cu_count = 64;
    std::string arch = "gpu";
    if (cudaGetDeviceProperties(&prop, phys) == cudaSuccess) {
        cu_count = std::max(1, prop.multiProcessorCount);
#if defined(GGML_USE_HIP)
        if (prop.gcnArchName[0] != '\0') arch = prop.gcnArchName;
        const auto colon = arch.find(':');
        if (colon != std::string::npos) arch = arch.substr(0, colon);
#else
        arch = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
#endif
    }
    if (at_mode == 0) {
        std::lock_guard<std::mutex> lk(g_odce8_t2_tune_mtx);
        g_odce8_t2_tune[dev][idx] = odce8_t2_default_tune(TYPE, cu_count);
        g_odce8_t2_tune[dev][idx].loaded = true;
        return g_odce8_t2_tune[dev][idx];
    }

    const std::string cdir = odce8_cache_dir();
    char fname[128];
    std::snprintf(fname, sizeof(fname), "llama_odce8_v5_%s_cu%d_t%d.cfg", arch.c_str(), cu_count, TYPE);
    const std::filesystem::path cpath = std::filesystem::path(cdir) / fname;

    // Fast path: load cached profile (< 1 ms)
    std::error_code ec;
    if (at_mode != 2 && std::filesystem::exists(cpath, ec) && !ec) {
        std::lock_guard<std::mutex> lk(g_odce8_t2_tune_mtx);
        if (g_odce8_t2_tune[dev][idx].loaded) return g_odce8_t2_tune[dev][idx];
        std::ifstream ifs(cpath);
        std::string line;
        bool ok_hdr = false;
        bool ok_arch = false;
        bool ok_cu = false;
        bool ok_type = false;
        Odce8T2TuneCfg cfg = odce8_t2_default_tune(TYPE, cu_count);
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "schema=5") ok_hdr = true;
            else if (line == ("gpu_arch=" + arch)) ok_arch = true;
            else if (line == ("cu_count=" + std::to_string(cu_count))) ok_cu = true;
            else if (line == ("type=" + std::to_string(TYPE))) ok_type = true;
            else if (std::sscanf(line.c_str(), "cfg=%d,%d,%d,%d,%d,%d",
                     &cfg.decode_mode, &cfg.decode_blocks, &cfg.decode_pairlut, &cfg.prefill_pairlut, &cfg.wmma_mode, &cfg.prefill_tile) == 6) {
                cfg.loaded = odce8_t2_valid_tune_cfg(cfg);
            }
        }
        if (ok_hdr && ok_arch && ok_cu && ok_type && cfg.loaded) {
            g_odce8_t2_tune[dev][idx] = cfg;
            GGML_LOG_INFO("[OctaQuanta AutoTune] Loaded cached profile v4 (t=%d, %s, %d CUs, dm=%d, tile=%d, pair=%d) from %s\n",
                          TYPE, arch.c_str(), cu_count, cfg.decode_mode, cfg.prefill_tile, cfg.prefill_pairlut, cpath.string().c_str());
            return cfg;
        }
    }

    // Never auto-tune during graph capture or on tiny matrices
    if (odce8_stream_is_capturing(ctx.stream()) || M < 4096 || K < 4096 || W == nullptr) {
        return odce8_t2_default_tune(TYPE, cu_count);
    }

    std::lock_guard<std::mutex> lk(g_odce8_t2_tune_mtx);
    if (g_odce8_t2_tune[dev][idx].loaded) return g_odce8_t2_tune[dev][idx];

    const int tm = std::min(M, 6656);
    const int tt = 512;
    const int nsb = K / QK_ODCE8_SB;
    const int n_grp = nsb * 4;
    int8_t * d_xq = nullptr;
    float  * d_xs = nullptr;
    float  * d_out = nullptr;
    if (cudaMalloc(&d_xq, (size_t) tt * K) != cudaSuccess ||
        cudaMalloc(&d_xs, (size_t) tt * n_grp * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_out, (size_t) tt * tm * sizeof(float)) != cudaSuccess) {
        if (d_xq) (void) cudaFree(d_xq);
        if (d_xs) (void) cudaFree(d_xs);
        if (d_out) (void) cudaFree(d_out);
        g_odce8_t2_tune[dev][idx] = odce8_t2_default_tune(TYPE, cu_count);
        g_odce8_t2_tune[dev][idx].loaded = true;
        return g_odce8_t2_tune[dev][idx];
    }
    cudaStream_t stream = ctx.stream();
    const uint32_t * e12 = (TYPE == 47) ? odce8_get_e8p12_tab(ctx) : nullptr;
    (void) cudaMemsetAsync(d_xq, 0x01, (size_t) tt * K, stream);
    (void) cudaMemsetAsync(d_xs, 0x00, (size_t) tt * n_grp * sizeof(float), stream);

    cudaEvent_t t0, t1;
    odce8_ev_create(&t0); odce8_ev_create(&t1);
    (void) cudaEventRecord(t0, stream);

    Odce8T2TuneCfg best = odce8_t2_default_tune(TYPE, cu_count);
    const int b4 = std::max(64, cu_count * 4);
    const int b8 = std::max(128, cu_count * 8);
    // Warm up GPU clocks before timing micro-benchmarks
    for (int wi = 0; wi < 8; ++wi) {
        dim3 wgrid((tm + 3) / 4, 1, 1);
        k_odce8_t2_mul_mat_vec_q8_nolut<TYPE, 1><<<wgrid, 128, 0, stream>>>(W, d_xq, d_xs, d_out, tm, K);
    }
    (void) cudaStreamSynchronize(stream);
    float best_dec = 1e9f;
    auto try_d = [&](int dm, int blk, int pl) {
        const float ms = odce8_t2_bench_dec<TYPE>(W, d_xq, d_xs, e12, d_out, tm, K, dm, blk, pl, stream);
        if (ms < best_dec) { best_dec = ms; best.decode_mode = dm; best.decode_blocks = blk; best.decode_pairlut = pl; }
    };
    try_d(0, b4, 0);
    try_d(3, b4, 0); // nolut_rb1 (0 LDS, 0 sync, 0 shuffles)
    try_d(4, b4, 0); // nolut_rb2 (0 LDS, 0 sync, 0 shuffles)
    if constexpr (TYPE == 48 || TYPE == 49) {
        try_d(2, b8, 1);
        try_d(5, b4, 1);
        if constexpr (TYPE == 48) try_d(5, b8, 1);
        try_d(6, b4, 0); // 1-VGPR odd-symmetric register LUT (0 B LDS, 0 bank conflicts)
        try_d(7, b4, 0); // 1-VGPR odd-symmetric register LUT RB=2
    } else {
        try_d(2, b8, 0);
    }
    const bool use_amd_wmma = odce8_has_amd_wmma_dev(ctx);
    const bool use_cuda_imma = odce8_has_cuda_imma_dev(ctx);
    if (use_amd_wmma || use_cuda_imma) {
        float best_pf = 1e9f;
        auto try_pf = [&](int tile, int pl) {
            const float ms = odce8_t2_bench_pf<TYPE>(W, d_xq, d_xs, e12, d_out, tm, K, tt, pl, tile, use_cuda_imma, stream);
            if (ms < best_pf) { best_pf = ms; best.prefill_tile = tile; best.prefill_pairlut = pl; }
        };
        try_pf(0, 0);
        try_pf(1, 0);
        if constexpr (TYPE == 48 || TYPE == 49) {
            try_pf(0, 1);
            try_pf(1, 1);
        }
    }
    best.wmma_mode = 0;
    best.loaded = true;

    (void) cudaEventRecord(t1, stream);
    (void) cudaEventSynchronize(t1);
    const float tune_ms = odce8_ev_elapsed(t0, t1);
    (void) cudaEventDestroy(t0); (void) cudaEventDestroy(t1);
    (void) cudaFree(d_xq); (void) cudaFree(d_xs); (void) cudaFree(d_out);

    g_odce8_t2_tune[dev][idx] = best;
    try {
        std::filesystem::create_directories(cdir);
        static std::atomic<uint64_t> s_tmp_seq{0};
#if defined(_WIN32)
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        const unsigned long long seq = static_cast<unsigned long long>(s_tmp_seq.fetch_add(1, std::memory_order_relaxed));
        const std::filesystem::path tmp_path = cpath.string() + ".tmp." + std::to_string(pid) + "." + std::to_string(seq) + "." + std::to_string(TYPE);
        bool wrote = false;
        {
            std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
            if (ofs) {
                ofs << "schema=5\n"
                    << "gpu_arch=" << arch << "\n"
                    << "cu_count=" << cu_count << "\n"
                    << "type=" << TYPE << "\n"
                    << "cfg=" << best.decode_mode << "," << best.decode_blocks << ","
                    << best.decode_pairlut << "," << best.prefill_pairlut << "," << best.wmma_mode << "," << best.prefill_tile << "\n";
                ofs.flush();
                wrote = ofs.good();
            }
        }
        if (wrote) {
            std::error_code rec;
            std::filesystem::rename(tmp_path, cpath, rec);
            if (rec) {
                std::error_code rm_ec;
                std::filesystem::remove(cpath, rm_ec);
                rec.clear();
                std::filesystem::rename(tmp_path, cpath, rec);
            }
            if (rec) {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_path, rm_ec);
            } else {
                GGML_LOG_INFO("[OctaQuanta AutoTune] Tuned & cached v4 (t=%d, %s, %d CUs, dm=%d, tile=%d, pair=%d) in %.0f ms -> %s\n",
                              TYPE, arch.c_str(), cu_count, best.decode_mode, best.prefill_tile, best.prefill_pairlut, tune_ms, cpath.string().c_str());
            }
        } else {
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
        }
    } catch (...) {
    }
    return best;
}

template <int TYPE>
static void odce8_t2_launch_vec_q8(
        ggml_backend_cuda_context & ctx,
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, cudaStream_t stream) {
    static const int env_no_p = []() { const char * e = std::getenv("ODCE8_T2_NO_PERSIST"); return e ? ((e[0] == '1') ? 1 : 0) : -1; }();
    static const int env_rb2  = []() { const char * e = std::getenv("ODCE8_T2_GEMV_RB2");   return e ? ((e[0] == '1') ? 1 : 0) : -1; }();
    static const int env_blk  = []() { const char * e = std::getenv("ODCE8_T2_PERSIST_BLOCKS"); return e ? std::atoi(e) : 0; }();
    static const int env_pl25 = []() { const char * e = std::getenv("ODCE8_T2_QTIP25_PAIRLUT"); return e ? ((e[0] == '0') ? 0 : 1) : -1; }();
    static const int env_pl30 = []() { const char * e = std::getenv("ODCE8_T2_QTIP30_PAIRLUT"); return e ? ((e[0] == '0') ? 0 : 1) : -1; }();

    static const int env_dmode = []() { const char * e = std::getenv("ODCE8_T2_DMODE"); return e ? std::atoi(e) : -1; }();
    const Odce8T2TuneCfg cfg = odce8_t2_get_tune<TYPE>(ctx, W, M, K, T, false);
    int dmode = (env_dmode >= 0) ? env_dmode : cfg.decode_mode;
    if (env_dmode < 0) {
        if (env_no_p == 1) dmode = 0;
        else if (env_no_p == 0 && dmode == 0) dmode = (env_rb2 == 1) ? 2 : 1;
        if (env_rb2 == 1 && (dmode == 1 || dmode == 2)) dmode = 2;
        else if (env_rb2 == 0 && (dmode == 1 || dmode == 2)) dmode = 1;
    }

    if (T == 1 && dmode == 3) {
        dim3 ngrid((M + 3) / 4, 1, 1);
        k_odce8_t2_mul_mat_vec_q8_nolut<TYPE, 1><<<ngrid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
        return;
    }
    if (T == 1 && dmode == 4) {
        dim3 ngrid((M + 7) / 8, 1, 1);
        k_odce8_t2_mul_mat_vec_q8_nolut<TYPE, 2><<<ngrid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
        return;
    }
    if (T == 1 && (dmode == 6 || dmode == 7)) {
        if constexpr (TYPE == 48 || TYPE == 49) {
            if (dmode == 6) {
                dim3 rgrid((M + 3) / 4, 1, 1);
                k_odce8_t2_mul_mat_vec_q8_reglut<TYPE, 1><<<rgrid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
            } else {
                dim3 rgrid((M + 7) / 8, 1, 1);
                k_odce8_t2_mul_mat_vec_q8_reglut<TYPE, 2><<<rgrid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
            }
            return;
        }
    }
    if (T == 1 && dmode == 5) {
        if constexpr (TYPE == 48 || TYPE == 49) {
            if (M >= 1024) {
                const int max_b = (env_blk > 0) ? env_blk : cfg.decode_blocks;
                const int nblk = std::min(max_b, (M + 15) / 16);
                dim3 pgrid(nblk, 1, 1);
                constexpr size_t kS = odce8_t2_lut_bytes<TYPE, true>();
                k_odce8_t2_mul_mat_vec_q8_persist512<TYPE><<<pgrid, 512, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
                return;
            }
            dim3 rgrid((M + 3) / 4, 1, 1);
            k_odce8_t2_mul_mat_vec_q8_reglut<TYPE, 1><<<rgrid, 128, 0, stream>>>(W, x_q, x_sc, dst, M, K);
            return;
        }
    }
    if (T == 1 && (dmode == 1 || dmode == 2)) {
        const int max_b = (env_blk > 0) ? env_blk : cfg.decode_blocks;
        const bool is_rb2 = (dmode == 2);
        const int nblk = is_rb2 ? std::min(max_b, (M + 7) / 8) : std::min(max_b, (M + 3) / 4);
        dim3 pgrid(nblk, 1, 1);
        if constexpr (TYPE == 48 || TYPE == 49) {
            const int ep = (TYPE == 48) ? env_pl25 : env_pl30;
            const int use_p = (ep >= 0) ? ep : cfg.decode_pairlut;
            if (use_p) {
                constexpr size_t kS = odce8_t2_lut_bytes<TYPE, true>();
                if (is_rb2) k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 2, true><<<pgrid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
                else        k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 1, true><<<pgrid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
            } else {
                constexpr size_t kS = odce8_t2_lut_bytes<TYPE, false>();
                if (is_rb2) k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 2, false><<<pgrid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
                else        k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 1, false><<<pgrid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
            }
        } else {
            constexpr size_t kS = odce8_t2_lut_bytes<TYPE, true>();
            if (is_rb2) k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 2, true><<<pgrid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
            else        k_odce8_t2_mul_mat_vec_q8_persist<TYPE, 1, true><<<pgrid, 128, kS, stream>>>(W, x_q, x_sc, e12, dst, M, K);
        }
        return;
    }
    if (T == 1 && TYPE == 49) {
        dim3 fgrid((M + 3) / 4, 1, 1);
        k_odce8_t2_mul_mat_vec_q8_fast<TYPE><<<fgrid, 128, 0, stream>>>(W, x_q, x_sc, e12, dst, M, K);
        return;
    }
    dim3 grid((M + 3) / 4, T, 1);
    k_odce8_t2_mul_mat_vec_q8<TYPE><<<grid, 128, 0, stream>>>(W, x_q, x_sc, e12, dst, M, K);
}

void ggml_cuda_op_odce8_mul_mat_vec(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    odce8_log_device_once(ctx);
    if ((src0->type == GGML_TYPE_ODCE8_QTIP25 || src0->type == GGML_TYPE_ODCE8_QTIP30) &&
        !odce8_stream_is_capturing(ctx.stream())) {
        odce8_ensure_qtip_pair_luts(ctx.device, ctx.stream());
    }
    if (src0->type == GGML_TYPE_ODCE8_E8P12 && !odce8_stream_is_capturing(ctx.stream())) {
        odce8_ensure_e8p12_const(ctx.device, ctx.stream());
    }
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int T = (int) src1->ne[1];
    const int n_blk = K / QK_ODCE8;
    dim3 grid((M + 3) / 4, T, 1);
    dim3 block(128, 1, 1);
    cudaStream_t stream = ctx.stream();
    if (src0->type == GGML_TYPE_ODCE8_E8P12 || src0->type == GGML_TYPE_ODCE8_QTIP25 || src0->type == GGML_TYPE_ODCE8_QTIP30 || src0->type == GGML_TYPE_ODCE8_S4K) {
        if (odce8_t2_use_q8()) {
            const int nsb = K / QK_ODCE8_SB;
            const int n_grp = nsb * 4;
            ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * K);
            ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_grp);
            dim3 qgrid(nsb, T, 1);
            k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) src1->data, x_q.get(), x_sc.get(), n_grp, T);
            if (src0->type == GGML_TYPE_ODCE8_E8P12) {
                odce8_t2_launch_vec_q8<47>(ctx, (const uint8_t *) src0->data, x_q.get(), x_sc.get(), odce8_get_e8p12_tab(ctx), (float *) dst->data, M, K, T, stream);
            } else if (src0->type == GGML_TYPE_ODCE8_QTIP25) {
                odce8_t2_launch_vec_q8<48>(ctx, (const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, stream);
            } else if (src0->type == GGML_TYPE_ODCE8_S4K) {
                odce8_t2_launch_vec_q8<50>(ctx, (const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, stream);
            } else {
                odce8_t2_launch_vec_q8<49>(ctx, (const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, stream);
            }
        } else {
            if (src0->type == GGML_TYPE_ODCE8_E8P12) {
                k_odce8_t2_mul_mat_vec<47><<<grid, block, 0, stream>>>(
                    (const uint8_t *) src0->data, (const float *) src1->data, odce8_get_e8p12_tab(ctx), (float *) dst->data, M, K);
            } else if (src0->type == GGML_TYPE_ODCE8_QTIP25) {
                k_odce8_t2_mul_mat_vec<48><<<grid, block, 0, stream>>>(
                    (const uint8_t *) src0->data, (const float *) src1->data, nullptr, (float *) dst->data, M, K);
            } else if (src0->type == GGML_TYPE_ODCE8_S4K) {
                k_odce8_t2_mul_mat_vec<50><<<grid, block, 0, stream>>>(
                    (const uint8_t *) src0->data, (const float *) src1->data, nullptr, (float *) dst->data, M, K);
            } else {
                k_odce8_t2_mul_mat_vec<49><<<grid, block, 0, stream>>>(
                    (const uint8_t *) src0->data, (const float *) src1->data, nullptr, (float *) dst->data, M, K);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (src0->type == GGML_TYPE_ODCE8_2B) {
        const uint64_t * lut2b = odce8_get_2b_lut(ctx);
        k_odce8_mul_mat_vec<true><<<grid, block, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, lut2b, (float *) dst->data, M, K, n_blk);
    } else {
        const Odce8I8CacheEntry * ce = odce8_get_or_build_i8_cache(ctx, src0, false);
        if (ce) {
            k_odce8_mul_mat_vec_i8_cached<<<grid, block, 0, stream>>>(
                ce->qs, ce->ds, (const float *) src1->data, (float *) dst->data, M, K, n_blk);
        } else {
            k_odce8_mul_mat_vec<false><<<grid, block, 0, stream>>>(
                (const uint8_t *) src0->data, (const float *) src1->data, nullptr, (float *) dst->data, M, K, n_blk);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}



// =========================================================================
// Kernel 3: Matrix-Free Kronecker Hadamard Transform (RHT)
// =========================================================================

static __device__ __forceinline__ float odce8_warp_fwht32(float v, int lane) {
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = odce8_shfl_xor(v, s);
        v = (lane & s) ? (o - v) : (v + o);
    }
    return v;
}

static __global__ void k_odce8_rht(
        const float * __restrict__ x,
        const int8_t * __restrict__ signs,
        float * __restrict__ out,
        int dim, int m, int p2, int inv) {
    extern __shared__ float sh[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int64_t row = blockIdx.x;
    const float * xb = x + row * dim;
    float * ob = out + row * dim;
    const float inv_sqrt_p2 = rsqrtf((float) p2);

    int step_start = 1;
    int step_shift = 0;

    if (m == 1 && (p2 & 31) == 0) {
        // 5-stage warp-register FWHT (eliminates 5 __syncthreads barriers!)
        for (int i = tid; i < p2; i += blockDim.x) {
            float v = (inv == 0) ? (xb[i] * (float) signs[i]) : xb[i];
            sh[i] = odce8_warp_fwht32(v, lane);
        }
        step_start = 32;
        step_shift = 5;
        __syncthreads();
    } else {
        if (inv == 0) {
            for (int i = tid; i < dim; i += blockDim.x) {
                sh[i] = xb[i] * (float) signs[i];
            }
        } else {
            for (int i = tid; i < dim; i += blockDim.x) {
                sh[i] = xb[i];
            }
        }
        __syncthreads();

        if (inv != 0 && m == 3) {
            const float c00 = 0.5773502691896258f;
            const float c10 = 0.7071067811865475f;
            const float c20 = 0.4082482904638630f;
            const float c21 = -0.8164965809277260f;
            for (int j = tid; j < p2; j += blockDim.x) {
                float y0 = sh[j], y1 = sh[p2 + j], y2 = sh[2 * p2 + j];
                sh[j]          = c00 * y0 + c10 * y1 + c20 * y2;
                sh[p2 + j]     = c00 * y0            + c21 * y2;
                sh[2 * p2 + j] = c00 * y0 - c10 * y1 + c20 * y2;
            }
            __syncthreads();
        }
    }

    const int half_p2 = p2 >> 1;
    for (int step = step_start; step < p2; step <<= 1, ++step_shift) {
        const int mask = step - 1;
        for (int pair_idx = tid; pair_idx < half_p2; pair_idx += blockDim.x) {
            int i0 = ((pair_idx >> step_shift) << (step_shift + 1)) | (pair_idx & mask);
            int i1 = i0 + step;
            for (int r = 0; r < m; ++r) {
                int off = r * p2;
                float a = sh[off + i0];
                float c = sh[off + i1];
                sh[off + i0] = a + c;
                sh[off + i1] = a - c;
            }
        }
        __syncthreads();
    }

    if (inv == 0) {
        if (m == 1) {
            for (int j = tid; j < p2; j += blockDim.x) ob[j] = sh[j] * inv_sqrt_p2;
        } else if (m == 3) {
            const float c00 = 0.5773502691896258f;
            const float c10 = 0.7071067811865475f;
            const float c20 = 0.4082482904638630f;
            const float c21 = -0.8164965809277260f;
            for (int j = tid; j < p2; j += blockDim.x) {
                float v0 = sh[j] * inv_sqrt_p2;
                float v1 = sh[p2 + j] * inv_sqrt_p2;
                float v2 = sh[2 * p2 + j] * inv_sqrt_p2;
                ob[j]          = c00 * (v0 + v1 + v2);
                ob[p2 + j]     = c10 * (v0 - v2);
                ob[2 * p2 + j] = c20 * (v0 + v2) + c21 * v1;
            }
        }
    } else {
        for (int i = tid; i < dim; i += blockDim.x) {
            ob[i] = sh[i] * inv_sqrt_p2 * (float) signs[i];
        }
    }
}

static __global__ void __launch_bounds__(256) k_odce8_rht_b256(
        const float * __restrict__ x,
        const int8_t * __restrict__ signs,
        float * __restrict__ out,
        int dim, int inv) {
    __shared__ float sh[256];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int64_t row = blockIdx.x;
    const int chunk   = blockIdx.y;
    const int off     = chunk * 256;
    const float * xb  = x + row * dim + off;
    float * ob        = out + row * dim + off;
    const int8_t * sb = signs + off;

    const float v = (inv == 0) ? (xb[tid] * (float) sb[tid]) : xb[tid];
    sh[tid] = odce8_warp_fwht32(v, lane);
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            const float a = sh[i0];
            const float c = sh[i1];
            sh[i0] = a + c;
            sh[i1] = a - c;
        }
        __syncthreads();
    }

    const float val = sh[tid] * 0.0625f;
    ob[tid] = (inv == 0) ? val : (val * (float) sb[tid]);
}

void ggml_cuda_op_odce8_rht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * signs = dst->src[1];
    const int inv = ggml_get_op_params_i32(dst, 0);
    const int blk = ggml_get_op_params_i32(dst, 1);
    const int dim = (int) x->ne[0];
    const int64_t nrows = ggml_nelements(x) / dim;
    if (blk == 256) {
        dim3 grid((unsigned int) nrows, (unsigned int) (dim / 256), 1);
        k_odce8_rht_b256<<<grid, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const int8_t *) signs->data, (float *) dst->data, dim, inv);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int p2 = dim & -dim;
    const int m = dim / p2;
    k_odce8_rht<<<nrows, 256, (size_t) dim * sizeof(float), ctx.stream()>>>(
        (const float *) x->data, (const int8_t *) signs->data, (float *) dst->data, dim, m, p2, inv);
    CUDA_CHECK(cudaGetLastError());
}



// =========================================================================
// Kernel 3b: Super-Fused RHT_inv + H-SVD (core_a @ hb) Add
// Replaces 3 launches (RHT_inv + MUL_MAT[f16] + ADD) with 1 launch!
// 100% portable CUDA/HIP for decode (T <= 8) and non-RDNA4 prefill fallback.
// =========================================================================

static __global__ void k_odce8_rht_inv_add_hsvd(
        const float  * __restrict__ y_rot,
        const int8_t * __restrict__ signs,
        const half   * __restrict__ core_a,
        const float  * __restrict__ hb,
        float        * __restrict__ out,
        int M, int r, int m_fac, int p2) {
    extern __shared__ float smem[];
    float * sh = smem;
    float * sh_hb = smem + M;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int64_t row = blockIdx.x;
    const float * xb = y_rot + row * M;
    const float * hrow = hb + row * r;
    float * ob = out + row * M;
    const float inv_sqrt_p2 = rsqrtf((float) p2);

    for (int j = tid; j < r; j += blockDim.x) {
        sh_hb[j] = hrow[j];
    }

    int step_start = 1;
    int step_shift = 0;

    if (m_fac == 1 && (p2 & 31) == 0) {
        for (int i = tid; i < p2; i += blockDim.x) {
            sh[i] = odce8_warp_fwht32(xb[i], lane);
        }
        step_start = 32;
        step_shift = 5;
        __syncthreads();
    } else {
        for (int i = tid; i < M; i += blockDim.x) {
            sh[i] = xb[i];
        }
        __syncthreads();

        if (m_fac == 3) {
            const float c00 = 0.5773502691896258f;
            const float c10 = 0.7071067811865475f;
            const float c20 = 0.4082482904638630f;
            const float c21 = -0.8164965809277260f;
            for (int j = tid; j < p2; j += blockDim.x) {
                float y0 = sh[j], y1 = sh[p2 + j], y2 = sh[2 * p2 + j];
                sh[j]          = c00 * y0 + c10 * y1 + c20 * y2;
                sh[p2 + j]     = c00 * y0            + c21 * y2;
                sh[2 * p2 + j] = c00 * y0 - c10 * y1 + c20 * y2;
            }
            __syncthreads();
        }
    }

    const int half_p2 = p2 >> 1;
    for (int step = step_start; step < p2; step <<= 1, ++step_shift) {
        const int mask = step - 1;
        for (int pair_idx = tid; pair_idx < half_p2; pair_idx += blockDim.x) {
            int i0 = ((pair_idx >> step_shift) << (step_shift + 1)) | (pair_idx & mask);
            int i1 = i0 + step;
            for (int q = 0; q < m_fac; ++q) {
                int off = q * p2;
                float a = sh[off + i0];
                float c = sh[off + i1];
                sh[off + i0] = a + c;
                sh[off + i1] = a - c;
            }
        }
        __syncthreads();
    }

    const bool even_r = ((r & 1) == 0);
    for (int i = tid; i < M; i += blockDim.x) {
        float h_acc = 0.0f;
        const half * ar = core_a + (size_t) i * r;
        if (even_r) {
            const half2 * ar2 = (const half2 *) ar;
            const int r2 = r >> 1;
            for (int j = 0; j < r2; ++j) {
                const float2 af = __half22float2(ar2[j]);
                h_acc += af.x * sh_hb[j * 2 + 0] + af.y * sh_hb[j * 2 + 1];
            }
        } else {
            for (int j = 0; j < r; ++j) {
                h_acc += __half2float(ar[j]) * sh_hb[j];
            }
        }
        ob[i] = sh[i] * inv_sqrt_p2 * (float) signs[i] + h_acc;
    }
}

#if defined(AMD_WMMA_AVAILABLE)

using odce8_halfx8_t  = __attribute__((ext_vector_type(8))) _Float16;
using odce8_floatx8_t = __attribute__((ext_vector_type(8))) float;
using odce8_i32x2_t   = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using odce8_i32x8_t   = __attribute__((__vector_size__(8 * sizeof(int)))) int;
#if defined(AMD_WMMA_128B_AVAILABLE)
using odce8_afrag_f16_t = odce8_halfx8_t;
using odce8_afrag_i8_t  = odce8_i32x2_t;
#elif defined(AMD_WMMA_256B_AVAILABLE)
using odce8_halfx16_t   = __attribute__((ext_vector_type(16))) _Float16;
using odce8_i32x4_t     = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using odce8_afrag_f16_t = odce8_halfx16_t;
using odce8_afrag_i8_t  = odce8_i32x4_t;
#endif

static __device__ __forceinline__ int odce8_wmma_row_off(int l, int half_id) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    return half_id * 8 + l;
#else
    return 2 * l + half_id;
#endif
}

static __device__ __forceinline__ odce8_afrag_f16_t odce8_wmma_make_a_f16(odce8_halfx8_t h, int half_id) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    (void) half_id;
    return h;
#else
    odce8_halfx16_t out;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = (float) h[i];
        const float p = odce8_shfl_xor(v, 16);
        out[i]     = (_Float16) (half_id ? p : v);
        out[i + 8] = (_Float16) (half_id ? v : p);
    }
    return out;
#endif
}

static __device__ __forceinline__ odce8_afrag_i8_t odce8_wmma_make_a_i8_ptr(const int8_t * w_k16, int half_id) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    return *reinterpret_cast<const odce8_i32x2_t *>(w_k16 + half_id * 8);
#else
    (void) half_id;
    return *reinterpret_cast<const odce8_i32x4_t *>(w_k16);
#endif
}

static __device__ __forceinline__ odce8_afrag_i8_t odce8_wmma_make_a_i8(uint32_t w0, uint32_t w1, int half_id) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    (void) half_id;
    odce8_i32x2_t v = {(int) w0, (int) w1};
    return v;
#else
    const int p0 = odce8_shfl_xor_i32((int) w0, 16);
    const int p1 = odce8_shfl_xor_i32((int) w1, 16);
    odce8_i32x4_t v = half_id
        ? odce8_i32x4_t{p0, p1, (int) w0, (int) w1}
        : odce8_i32x4_t{(int) w0, (int) w1, p0, p1};
    return v;
#endif
}

static __device__ __forceinline__ odce8_i32x8_t odce8_wmma_i8_mma(
        odce8_afrag_i8_t a_frag, const int8_t * x_row_k16, bool valid_t, odce8_i32x8_t acc, int half_id) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    const odce8_i32x2_t b_frag = valid_t
        ? *reinterpret_cast<const odce8_i32x2_t *>(x_row_k16 + half_id * 8)
        : odce8_i32x2_t{0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag, true, b_frag, acc, true);
#else
    (void) half_id;
    const odce8_i32x4_t b_frag = valid_t
        ? *reinterpret_cast<const odce8_i32x4_t *>(x_row_k16)
        : odce8_i32x4_t{0, 0, 0, 0};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, acc, true);
#endif
}

static __device__ __forceinline__ odce8_floatx8_t odce8_wmma_f16_mma_f32x(
        odce8_afrag_f16_t a_frag, const float * x_row_k16, bool valid_t, odce8_floatx8_t acc, int half_id) {
#if defined(AMD_WMMA_128B_AVAILABLE)
    odce8_halfx8_t bf = {0, 0, 0, 0, 0, 0, 0, 0};
    if (valid_t) {
        const float4 v0 = *reinterpret_cast<const float4 *>(x_row_k16 + half_id * 8);
        const float4 v1 = *reinterpret_cast<const float4 *>(x_row_k16 + half_id * 8 + 4);
        bf[0] = (_Float16) v0.x; bf[1] = (_Float16) v0.y;
        bf[2] = (_Float16) v0.z; bf[3] = (_Float16) v0.w;
        bf[4] = (_Float16) v1.x; bf[5] = (_Float16) v1.y;
        bf[6] = (_Float16) v1.z; bf[7] = (_Float16) v1.w;
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, bf, acc);
#else
    (void) half_id;
    odce8_halfx16_t bf = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (valid_t) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 v = *reinterpret_cast<const float4 *>(x_row_k16 + s * 4);
            bf[s * 4 + 0] = (_Float16) v.x;
            bf[s * 4 + 1] = (_Float16) v.y;
            bf[s * 4 + 2] = (_Float16) v.z;
            bf[s * 4 + 3] = (_Float16) v.w;
        }
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, bf, acc);
#endif
}

static __device__ __forceinline__ odce8_halfx8_t odce8_zero_half8() {
    odce8_halfx8_t z = {0, 0, 0, 0, 0, 0, 0, 0};
    return z;
}

static __device__ __forceinline__ odce8_floatx8_t odce8_zero_float8() {
    odce8_floatx8_t z = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    return z;
}

#endif // AMD_WMMA_AVAILABLE

static __global__ void __launch_bounds__(128) k_f16_gemm_wmma_add(
        const half  * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        int M, int K, int T) {
#if defined(AMD_WMMA_AVAILABLE)
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < M) ? my_row : (M - 1);

    const int tb = (int) blockIdx.y * 64;
    int t_idx[4];
    bool has_t[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int ti = tb + it * 16 + l16;
        t_idx[it] = (ti < T) ? ti : -1;
        has_t[it] = (tb + it * 16 < T);
    }

    const half * wrow = w + (size_t) row_safe * K;
    const int n_steps = K >> 4;

    odce8_floatx8_t c[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) c[it] = odce8_zero_float8();

    for (int step = 0; step < n_steps; ++step) {
        const int k16_base = step * 16;
#if defined(AMD_WMMA_128B_AVAILABLE)
        const uint4 raw = *reinterpret_cast<const uint4 *>(wrow + k16_base + half_id * 8);
        const odce8_afrag_f16_t a_frag = *reinterpret_cast<const odce8_afrag_f16_t *>(&raw);
#else
        const uint4 raw0 = *reinterpret_cast<const uint4 *>(wrow + k16_base);
        const uint4 raw1 = *reinterpret_cast<const uint4 *>(wrow + k16_base + 8);
        odce8_afrag_f16_t a_frag;
        __builtin_memcpy(reinterpret_cast<char *>(&a_frag), &raw0, 16);
        __builtin_memcpy(reinterpret_cast<char *>(&a_frag) + 16, &raw1, 16);
#endif
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (has_t[it]) {
                c[it] = odce8_wmma_f16_mma_f32x(
                    a_frag,
                    (t_idx[it] >= 0) ? (x + (size_t) t_idx[it] * K + k16_base) : nullptr,
                    t_idx[it] >= 0,
                    c[it],
                    half_id);
            }
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (t_idx[it] >= 0) {
            float * outp = dst + (size_t) t_idx[it] * M + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < M) outp[r_off] += c[it][l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, x, dst, M, K, T);
    NO_DEVICE_CODE;
#endif
}

// Fast parallel F16 GEMV with += epilogue (for M > 512 in decode: spreads rows across all CUs!)
static __global__ void __launch_bounds__(128) k_f16_gemv_add(
        const half  * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        int M, int K, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int t       = blockIdx.y;
    if (row >= M || t >= T) return;

    const half * wr = w + (size_t) row * K;
    const int K4 = K >> 2;
    const float4 * x4 = (const float4 *) (x + (size_t) t * K);
    float acc = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 xv = x4[i];
        const half2 h0 = *(const half2 *) (wr + i * 4);
        const half2 h1 = *(const half2 *) (wr + i * 4 + 2);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        acc += f0.x * xv.x + f0.y * xv.y + f1.x * xv.z + f1.y * xv.w;
    }
    acc = odce8_warp_sum(acc);
    if (lane == 0) dst[(size_t) t * M + row] += acc;
}

void ggml_cuda_op_odce8_rht_inv_add_hsvd(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * y_rot  = dst->src[0];
    const ggml_tensor * signs  = dst->src[1];
    const ggml_tensor * core_a = dst->src[2];
    const ggml_tensor * hb     = dst->src[3];
    const int M = (int) y_rot->ne[0];
    const int r = (int) core_a->ne[0];
    const int p2 = M & -M;
    const int m_fac = M / p2;
    const int64_t T = ggml_nelements(y_rot) / M;
    cudaStream_t stream = ctx.stream();

    if (T > 8 && odce8_has_amd_wmma_dev(ctx) && (M % 16) == 0 && (r % 16) == 0) {
        // Prefill RDNA4 fast path: RHT_inv into dst + WMMA += epilogue (zero separate ADD!)
        k_odce8_rht<<<T, 256, (size_t) M * sizeof(float), stream>>>(
            (const float *) y_rot->data, (const int8_t *) signs->data, (float *) dst->data, M, m_fac, p2, 1);
        dim3 grid((M + 63) / 64, (int) ((T + 63) / 64), 1);
        k_f16_gemm_wmma_add<<<grid, 128, 0, stream>>>(
            (const half *) core_a->data, (const float *) hb->data, (float *) dst->data, M, r, (int) T);
    } else if (T <= 8 && M > 512 && (r & 3) == 0) {
        // Decode large M (2048/4096): RHT_inv + full-CU parallel GEMV += epilogue (zero separate ADD!)
        k_odce8_rht<<<T, 256, (size_t) M * sizeof(float), stream>>>(
            (const float *) y_rot->data, (const int8_t *) signs->data, (float *) dst->data, M, m_fac, p2, 1);
        dim3 grid((M + 3) / 4, (int) T, 1);
        k_f16_gemv_add<<<grid, 128, 0, stream>>>(
            (const half *) core_a->data, (const float *) hb->data, (float *) dst->data, M, r, (int) T);
    } else {
        // Decode small M (<= 512): 1 single fused launch! (Also portable non-RDNA4 fallback)
        k_odce8_rht_inv_add_hsvd<<<T, 256, (size_t) (M + r) * sizeof(float), stream>>>(
            (const float *) y_rot->data, (const int8_t *) signs->data,
            (const half *) core_a->data, (const float *) hb->data, (float *) dst->data,
            M, r, m_fac, p2);
    }
    CUDA_CHECK(cudaGetLastError());
}



// =========================================================================
// Kernel 4: Super-Fused RHT_inv -> SiLU(g)*u -> RHT_fwd (1 launch for all T)
// =========================================================================

static __device__ __forceinline__ float odce8_act_eval(float g, int act_type) {
    if (act_type == 1) {
        // GELU (tanh approximation, Gemma/PyTorch gelu_pytorch_tanh)
        return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
    }
    return g / (1.0f + expf(-g));
}

static __global__ void __launch_bounds__(256) k_odce8_rht_act_rht_b256(
        const float * __restrict__ g_rot,
        const float * __restrict__ u_rot,
        const int8_t * __restrict__ signs,
        float * __restrict__ act_rot,
        int I, int act_type) {
    __shared__ float sh_g[256];
    __shared__ float sh_u[256];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int64_t idx = blockIdx.x;
    const int off     = blockIdx.y * 256;
    const float * gb  = g_rot + idx * I + off;
    const float * ub  = u_rot + idx * I + off;
    const int8_t * sb = signs + off;

    sh_g[tid] = odce8_warp_fwht32(gb[tid], lane);
    sh_u[tid] = odce8_warp_fwht32(ub[tid], lane);
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            float ga = sh_g[i0], gc = sh_g[i1];
            sh_g[i0] = ga + gc;
            sh_g[i1] = ga - gc;
            float ua = sh_u[i0], uc = sh_u[i1];
            sh_u[i0] = ua + uc;
            sh_u[i1] = ua - uc;
        }
        __syncthreads();
    }

    const float sf = (float) sb[tid];
    const float g  = sh_g[tid] * 0.0625f * sf;
    const float u  = sh_u[tid] * 0.0625f * sf;
    const float a  = odce8_act_eval(g, act_type) * u;
    sh_g[tid] = odce8_warp_fwht32(a * sf, lane);
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int step = 32 << s;
        if (tid < 128) {
            const int mask = step - 1;
            const int i0 = ((tid >> (5 + s)) << (6 + s)) | (tid & mask);
            const int i1 = i0 + step;
            float ga = sh_g[i0], gc = sh_g[i1];
            sh_g[i0] = ga + gc;
            sh_g[i1] = ga - gc;
        }
        __syncthreads();
    }

    act_rot[idx * I + off + tid] = sh_g[tid] * 0.0625f;
}

static __global__ void k_odce8_rht_swiglu_rht(
        const float * __restrict__ g_rot,
        const float * __restrict__ u_rot,
        const int8_t * __restrict__ signs,
        float * __restrict__ act_rot,
        int I, int act_type) {
    extern __shared__ float smem[];
    float * sh_g = smem;
    float * sh_u = smem + I;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int64_t idx = blockIdx.x;
    const float * gb = g_rot + idx * I;
    const float * ub = u_rot + idx * I;
    const float inv_sqrt_I = rsqrtf((float) I);

    const bool use_warp32 = ((I & 31) == 0);
    int step_start = use_warp32 ? 32 : 1;
    int shift0     = use_warp32 ? 5  : 0;

    if (use_warp32) {
        for (int i = tid; i < I; i += 256) {
            sh_g[i] = odce8_warp_fwht32(gb[i], lane);
            sh_u[i] = odce8_warp_fwht32(ub[i], lane);
        }
    } else {
        for (int i = tid; i < I; i += 256) {
            sh_g[i] = gb[i];
            sh_u[i] = ub[i];
        }
    }
    __syncthreads();

    // RHT_inv (FWHT along I, power of 2)
    const int half_I = I >> 1;
    int shift = shift0;
    for (int step = step_start; step < I; step <<= 1, ++shift) {
        const int mask = step - 1;
        for (int p = tid; p < half_I; p += 256) {
            int i0 = ((p >> shift) << (shift + 1)) | (p & mask);
            int i1 = i0 + step;
            float ga = sh_g[i0], gc = sh_g[i1];
            sh_g[i0] = ga + gc;
            sh_g[i1] = ga - gc;
            float ua = sh_u[i0], uc = sh_u[i1];
            sh_u[i0] = ua + uc;
            sh_u[i1] = ua - uc;
        }
        __syncthreads();
    }

    // act(g_inv) * u_inv * sign_i -> optional warp32 FWHT for RHT_fwd
    if (use_warp32) {
        for (int i = tid; i < I; i += 256) {
            float s = (float) signs[i];
            float g = sh_g[i] * inv_sqrt_I * s;
            float u = sh_u[i] * inv_sqrt_I * s;
            float a = odce8_act_eval(g, act_type) * u;
            sh_g[i] = odce8_warp_fwht32(a * s, lane);
        }
    } else {
        for (int i = tid; i < I; i += 256) {
            float s = (float) signs[i];
            float g = sh_g[i] * inv_sqrt_I * s;
            float u = sh_u[i] * inv_sqrt_I * s;
            float a = odce8_act_eval(g, act_type) * u;
            sh_g[i] = a * s;
        }
    }
    __syncthreads();

    // RHT_fwd (FWHT along I)
    shift = shift0;
    for (int step = step_start; step < I; step <<= 1, ++shift) {
        const int mask = step - 1;
        for (int p = tid; p < half_I; p += 256) {
            int i0 = ((p >> shift) << (shift + 1)) | (p & mask);
            int i1 = i0 + step;
            float a = sh_g[i0], c = sh_g[i1];
            sh_g[i0] = a + c;
            sh_g[i1] = a - c;
        }
        __syncthreads();
    }

    float * ob = act_rot + idx * I;
    for (int i = tid; i < I; i += 256) {
        ob[i] = sh_g[i] * inv_sqrt_I;
    }
}

void ggml_cuda_op_odce8_rht_swiglu_rht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * gu_rot = dst->src[0];
    const ggml_tensor * signs  = dst->src[1];
    const ggml_tensor * up_rot = dst->src[2];
    const int act_type = ggml_get_op_params_i32(dst, 0);
    const int blk      = ggml_get_op_params_i32(dst, 1);
    const int I = (int) gu_rot->ne[0];
    const int64_t KT = gu_rot->ne[1] * gu_rot->ne[2];
    const float * g_ptr = (const float *) gu_rot->data;
    const float * u_ptr = up_rot ? (const float *) up_rot->data : (g_ptr + KT * I);
    if (blk == 256) {
        dim3 grid((unsigned int) KT, (unsigned int) (I / 256), 1);
        k_odce8_rht_act_rht_b256<<<grid, 256, 0, ctx.stream()>>>(
            g_ptr, u_ptr, (const int8_t *) signs->data, (float *) dst->data, I, act_type);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    k_odce8_rht_swiglu_rht<<<KT, 256, (size_t) (2 * I) * sizeof(float), ctx.stream()>>>(
        g_ptr, u_ptr, (const int8_t *) signs->data, (float *) dst->data, I, act_type);
    CUDA_CHECK(cudaGetLastError());
}



// =========================================================================
// Kernel 5: Fused Top-K MoE Gate OR Up (Regime 1 decode: T <= 8, HIP Graph!)
// Split grid: ((I + 3) / 4, 2 * K, T), Block: (128, 1, 1) -> 4 warps = 4 rows/blk
// blockIdx.y < K -> gate; blockIdx.y >= K -> up
// =========================================================================

template <bool HAS_2B, bool HAS_CACHE>
static __global__ void __launch_bounds__(128) k_odce8_moe_gate_up_decode(
        const uint8_t   * __restrict__ g3,
        const uint8_t   * __restrict__ u3,
        const uint8_t   * __restrict__ g2,
        const uint8_t   * __restrict__ u2,
        const int8_t    * __restrict__ g_cqs,
        const ggml_half * __restrict__ g_cds,
        const int8_t    * __restrict__ u_cqs,
        const ggml_half * __restrict__ u_cds,
        int n_cached,
        const float     * __restrict__ x_rot,
        const int32_t   * __restrict__ ids,
        const uint64_t  * __restrict__ lut2b,
        float           * __restrict__ gu_rot,
        int n_hot, int n_total, int H, int I, int n_blk, int K, int T,
        int id_stride, int id_offset) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const bool is_up  = ((int) blockIdx.y >= K);
    const int k       = is_up ? (blockIdx.y - K) : blockIdx.y;
    const int t       = blockIdx.z;
    if (row >= I) return;

    const int32_t e = ids[(size_t) t * id_stride + id_offset + k];
    float acc = 0.0f;

    if (e >= 0 && e < n_total) {
        const float4 * xt4 = (const float4 *) (x_rot + (size_t) t * H);
        if constexpr (HAS_CACHE) {
            if (e < n_cached) {
                const int8_t    * wrow = (is_up ? u_cqs : g_cqs) + ((size_t) e * I + row) * H;
                const ggml_half * drow = (is_up ? u_cds : g_cds) + ((size_t) e * I + row) * n_blk;
                for (int b = 0; b < n_blk; ++b) {
                    const float d = 0.5f * __half2float(drow[b]);
                    const int x_base4 = b * 128 + lane * 4;
                    acc += odce8_dot16_i8(
                        wrow + b * 512 + lane * 16,
                        xt4[x_base4 + 0], xt4[x_base4 + 1], xt4[x_base4 + 2], xt4[x_base4 + 3]) * d;
                }
                acc = odce8_warp_sum(acc);
                if (lane == 0) {
                    const size_t KT = (size_t) K * T;
                    const size_t idx = (size_t) t * K + k;
                    gu_rot[(is_up ? (KT + idx) : idx) * I + row] = acc;
                }
                return;
            }
        }
        const bool is_2b = HAS_2B && (e >= n_hot);
        const int slot = HAS_2B ? (is_2b ? (e - n_hot) : e) : e;
        const size_t blk_sz = is_2b ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
        const size_t row_off = ((size_t) slot * I + row) * n_blk * blk_sz;
        const uint8_t * wp = (is_up ? (is_2b ? u2 : u3) : (is_2b ? g2 : g3)) + row_off;

        for (int b = 0; b < n_blk; ++b) {
            const uint8_t * bp = wp + (size_t) b * blk_sz;
            const float d = is_2b ? (0.5f * __half2float(*(const ggml_half *) bp))
                                  : __half2float(*(const ggml_half *) bp);
            const uint8_t * qs = bp + 2;
            const int x_base4 = b * 128 + lane * 4;
            const float4 x0 = xt4[x_base4 + 0];
            const float4 x1 = xt4[x_base4 + 1];
            const float4 x2 = xt4[x_base4 + 2];
            const float4 x3 = xt4[x_base4 + 3];
            float b_acc;
            if constexpr (HAS_2B) {
                if (is_2b) {
                    const uint16_t * qs16 = (const uint16_t *) qs + 2 * lane;
                    b_acc = odce8_dot8_2b_lut(qs16[0], lut2b, x0, x1)
                          + odce8_dot8_2b_lut(qs16[1], lut2b, x2, x3);
                } else {
                    uint32_t bits0, bits1;
                    odce8_load_3b_pair(qs, lane, bits0, bits1);
                    b_acc = odce8_dot8_3b_fast(bits0, x0, x1)
                          + odce8_dot8_3b_fast(bits1, x2, x3);
                }
            } else {
                uint32_t bits0, bits1;
                odce8_load_3b_pair(qs, lane, bits0, bits1);
                b_acc = odce8_dot8_3b_fast(bits0, x0, x1)
                      + odce8_dot8_3b_fast(bits1, x2, x3);
            }
            acc += b_acc * d;
        }
    }

    acc = odce8_warp_sum(acc);
    if (lane == 0) {
        const size_t KT = (size_t) K * T;
        const size_t idx = (size_t) t * K + k;
        gu_rot[(is_up ? (KT + idx) : idx) * I + row] = acc;
    }
}

// =========================================================================
// Kernel 2c: Specialized Qwen4 Hyper-Connection Q8_0 GEMVs (T == 1)
// =========================================================================

static __device__ __forceinline__ float odce8_q8_0_block_dot(
        const block_q8_0 * blk, const float4 * x4) {
    const float d = __half2float(blk->d);
    const int16_t * qs16 = (const int16_t *) blk->qs;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 xv = x4[i];
        const int16_t p0 = qs16[i * 2 + 0];
        const int16_t p1 = qs16[i * 2 + 1];
        s += (float) (int8_t) (p0 & 0xFF) * xv.x
           + (float) (int8_t) (p0 >> 8)   * xv.y
           + (float) (int8_t) (p1 & 0xFF) * xv.z
           + (float) (int8_t) (p1 >> 8)   * xv.w;
    }
    return s * d;
}

// Targets 8192x260 (hc_down_inject): 4 warps/row, 1 row/block
static __global__ void __launch_bounds__(128) k_q8_0_gemv_thin_m(
        const block_q8_0 * __restrict__ w,
        const float      * __restrict__ x,
        float            * __restrict__ dst,
        int M, int n_blk) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const block_q8_0 * wrow = w + (size_t) row * n_blk;
    const float4 * x4 = (const float4 *) x;
    float acc = 0.0f;
    for (int b = tid; b < n_blk; b += 128) {
        acc += odce8_q8_0_block_dot(wrow + b, x4 + b * 8);
    }
    acc = odce8_warp_sum(acc);
    __shared__ float ws[4];
    if (lane == 0) ws[warp_id] = acc;
    __syncthreads();
    if (tid == 0) {
        dst[row] = ws[0] + ws[1] + ws[2] + ws[3];
    }
}

// Targets 256x8192 (hc_up): K==256 -> 8 Q8_0 blocks/row, 1 block/lane -> 4 rows/warp, 16 rows/block
static __global__ void __launch_bounds__(128) k_q8_0_gemv_thin_k(
        const block_q8_0 * __restrict__ w,
        const float      * __restrict__ x,
        float            * __restrict__ dst,
        int M) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int sub_row = lane >> 3;   // 0..3
    const int blk_idx = lane & 7;    // 0..7
    const int row     = blockIdx.x * 16 + warp_id * 4 + sub_row;
    const bool valid  = (row < M);

    const float4 * x4 = (const float4 *) x + blk_idx * 8;
    float v = valid ? odce8_q8_0_block_dot(w + (size_t) row * 8 + blk_idx, x4) : 0.0f;
    v += odce8_shfl_xor(v, 4);
    v += odce8_shfl_xor(v, 2);
    v += odce8_shfl_xor(v, 1);
    if (valid && blk_idx == 0) dst[row] = v;
}

void ggml_cuda_op_odce8_q8_0_gemv_thin_m(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    k_q8_0_gemv_thin_m<<<M, 128, 0, ctx.stream()>>>(
        (const block_q8_0 *) src0->data, (const float *) src1->data, (float *) dst->data, M, K / QK8_0);
    CUDA_CHECK(cudaGetLastError());
}



void ggml_cuda_op_odce8_q8_0_gemv_thin_k(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int M = (int) src0->ne[1];
    k_q8_0_gemv_thin_k<<<(M + 15) / 16, 128, 0, ctx.stream()>>>(
        (const block_q8_0 *) src0->data, (const float *) src1->data, (float *) dst->data, M);
    CUDA_CHECK(cudaGetLastError());
}



// =========================================================================
// Kernel 7: Fused 1-Warp MoE Router (SOFT_MAX + TOP_K + Renorm + Opt-in Prune)
// Output: F32 [2 * K, T] -> [0..K-1] = weights, [K..2K-1] = bitcast int32 ids
// 100% portable CUDA/HIP (width=32 warp shuffle), supports n_expert <= 256
// =========================================================================

static __global__ void __launch_bounds__(128) k_odce8_moe_router(
        const float * __restrict__ logits,
        float       * __restrict__ out_f,
        int n_expert, int K, int T,
        float min_weight, int min_k) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int t       = blockIdx.x * 4 + warp_id;
    if (t >= T) return;

    const float * lp = logits + (size_t) t * n_expert;
    float p[8];
    float local_max = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        if (e < n_expert) {
            const float v = lp[e];
            p[i] = v;
            if (v > local_max) local_max = v;
        } else {
            p[i] = -INFINITY;
        }
    }
    const float max_v = odce8_warp_max(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        if (e < n_expert) {
            const float ev = expf(p[i] - max_v);
            p[i] = ev;
            local_sum += ev;
        } else {
            p[i] = 0.0f;
        }
    }
    const float inv_sum = 1.0f / fmaxf(odce8_warp_sum(local_sum), 1e-30f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] *= inv_sum;
    }

    float   top_p[8];
    int32_t top_e[8];

    for (int k = 0; k < K; ++k) {
        float best_p = -1.0f;
        int   best_e = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            if (e < n_expert && (p[i] > best_p || (p[i] == best_p && e < best_e))) {
                best_p = p[i];
                best_e = e;
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float op = odce8_shfl_xor(best_p, mask);
            const int   oe = odce8_shfl_xor_i32(best_e, mask);
            if (op > best_p || (op == best_p && oe < best_e)) {
                best_p = op;
                best_e = oe;
            }
        }
        const float win_p = odce8_shfl(best_p, 0);
        const int   win_e = odce8_shfl_i32(best_e, 0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lane + i * 32 == win_e) {
                p[i] = -1.0f;
            }
        }
        if (lane == 0 && k < 8) {
            top_p[k] = win_p;
            top_e[k] = win_e;
        }
    }

    if (lane == 0) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += top_p[k];
        if (s < 6.103515625e-5f) s = 6.103515625e-5f;
        if (min_weight > 0.0f) {
            bool dropped = false;
            for (int k = min_k; k < K; ++k) {
                if (top_p[k] / s < min_weight) {
                    top_p[k] = 0.0f;
                    top_e[k] = -1;
                    dropped = true;
                }
            }
            if (dropped) {
                s = 0.0f;
                for (int k = 0; k < K; ++k) s += top_p[k];
                if (s < 6.103515625e-5f) s = 6.103515625e-5f;
            }
        }
        float   * dst_f = out_f + (size_t) t * (2 * K);
        int32_t * dst_i = (int32_t *) dst_f;
        const float inv_s = 1.0f / s;
        for (int k = 0; k < K; ++k) {
            dst_f[k]     = top_p[k] * inv_s;
            dst_i[K + k] = top_e[k];
        }
    }
}

void ggml_cuda_op_odce8_moe_router(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const int n_expert = (int) logits->ne[0];
    const int T        = (int) logits->ne[1];
    const int K        = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(n_expert <= 256 && K <= 8);

    struct odce8_router_cfg {
        float min_weight;
        int   min_k;
    };
    static const odce8_router_cfg cfg = []() {
        const char * mw = std::getenv("ODCE8_MOE_MIN_WEIGHT");
        const char * mk = std::getenv("ODCE8_MOE_MIN_K");
        return odce8_router_cfg {
            mw ? std::strtof(mw, nullptr) : 0.0f,
            mk ? std::atoi(mk) : 1,
        };
    }();
    const int eff_min_k = (cfg.min_k < 1) ? 1 : ((cfg.min_k > K) ? K : cfg.min_k);

    k_odce8_moe_router<<<(T + 3) / 4, 128, 0, ctx.stream()>>>(
        (const float *) logits->data, (float *) dst->data,
        n_expert, K, T, cfg.min_weight, eff_min_k);
    CUDA_CHECK(cudaGetLastError());
}



// =========================================================================
// 100% GPU-Side Zero-Host-Sync Expert Bucketing (1 block of 256 threads)
// =========================================================================

static __global__ void k_odce8_bucket_experts(
        const int32_t * __restrict__ ids,
        const float   * __restrict__ weights,
        int32_t * __restrict__ exp_offsets,  // [n_total + 1]
        int32_t * __restrict__ exp_cursor,   // [n_total]
        int32_t * __restrict__ b_tok,        // [KT]
        int32_t * __restrict__ b_slot,       // [KT]
        float   * __restrict__ b_wt,         // [KT]
        int n_total, int K, int T,
        int id_stride, int id_offset, int wt_stride, int wt_offset) {
    const int tid = threadIdx.x;
    const int KT = K * T;
    __shared__ int32_t sh_cnt[256];
    __shared__ int32_t sh_off[256];
    __shared__ int32_t sh_cur[256];

    if (tid < n_total) sh_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < KT; i += blockDim.x) {
        const int t = i / K;
        const int k = i % K;
        const int32_t e = ids[t * id_stride + id_offset + k];
        if (e >= 0 && e < n_total) atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();

    // Exclusive scan on single thread (256 elems, < 1 us!)
    if (tid == 0) {
        int32_t sum = 0;
        for (int e = 0; e < n_total; ++e) {
            sh_off[e] = sum;
            sh_cur[e] = sum;
            exp_offsets[e] = sum;
            sum += sh_cnt[e];
        }
        exp_offsets[n_total] = sum;
    }
    __syncthreads();

    for (int i = tid; i < KT; i += blockDim.x) {
        const int t = i / K;
        const int k = i % K;
        const int32_t e = ids[t * id_stride + id_offset + k];
        if (e >= 0 && e < n_total) {
            int32_t pos = atomicAdd(&sh_cur[e], 1);
            b_tok[pos]  = t;
            b_slot[pos] = i;
            if (weights) b_wt[pos] = weights[t * wt_stride + wt_offset + k];
        }
    }
    (void) exp_cursor;
}

// =========================================================================
// RDNA4 (gfx1201) Native WMMA 16x16x16 FP16->FP32 Prefill Kernels
// Exact 1:1 lane-to-E8-group mapping, zero LDS, zero HBM temp, zero sync!
// =========================================================================

#if defined(AMD_WMMA_AVAILABLE)

static __device__ __forceinline__ uint32_t odce8_load_3b_single(
        const uint8_t * qs, int step, int half_id) {
    const uint16_t * qs16 = (const uint16_t *) qs + 3 * step;
    const uint32_t w0 = qs16[0];
    const uint32_t w1 = qs16[1];
    if (half_id == 0) {
        return w0 | ((w1 & 0xFFU) << 16);
    } else {
        const uint32_t w2 = qs16[2];
        return (w1 >> 8) | (w2 << 8);
    }
}

static __device__ __forceinline__ odce8_halfx8_t odce8_decode_3b_to_half8(uint32_t bits) {
    float p[8];
    odce8_decode_3bits_dev(bits, p);
    odce8_halfx8_t h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = (_Float16) p[i];
    }
    return h;
}

static __device__ __forceinline__ odce8_halfx8_t odce8_unpack_2b_to_half8(
        uint16_t code16, const uint64_t * __restrict__ lut) {
    const uint64_t packed = __ldg(&lut[code16]);
    const uint32_t lo = (uint32_t) packed;
    const uint32_t hi = (uint32_t) (packed >> 32);
    odce8_halfx8_t h;
    h[0] = (_Float16) (float) (int8_t) (lo);
    h[1] = (_Float16) (float) (int8_t) (lo >> 8);
    h[2] = (_Float16) (float) (int8_t) (lo >> 16);
    h[3] = (_Float16) (float) (int8_t) (lo >> 24);
    h[4] = (_Float16) (float) (int8_t) (hi);
    h[5] = (_Float16) (float) (int8_t) (hi >> 8);
    h[6] = (_Float16) (float) (int8_t) (hi >> 16);
    h[7] = (_Float16) (float) (int8_t) (hi >> 24);
    return h;
}

static __device__ __forceinline__ odce8_halfx8_t odce8_load_f32_to_half8(const float * p) {
    const float4 v0 = *(const float4 *) p;
    const float4 v1 = *(const float4 *) (p + 4);
    odce8_halfx8_t h;
    h[0] = (_Float16) v0.x;
    h[1] = (_Float16) v0.y;
    h[2] = (_Float16) v0.z;
    h[3] = (_Float16) v0.w;
    h[4] = (_Float16) v1.x;
    h[5] = (_Float16) v1.y;
    h[6] = (_Float16) v1.z;
    h[7] = (_Float16) v1.w;
    return h;
}

#endif // AMD_WMMA_AVAILABLE

// =========================================================================
// Iter 7C: Portable Per-Block INT8 Quantizer + RDNA4 INT8 WMMA (254 TOPS!)
// =========================================================================

static inline bool odce8_use_wmma_i8() {
    static const bool enabled = []() {
        const char * env = std::getenv("ODCE8_WMMA_I8");
        return (env == nullptr || env[0] != '0');
    }();
    return enabled;
}

// Grid: (n_blk, n_rows), Block: (128) -> 1 block per 512-element QK_ODCE8 block
static __global__ void __launch_bounds__(128) k_odce8_quant_x_i8(
        const float * __restrict__ x,
        int8_t      * __restrict__ x_q,
        float       * __restrict__ x_sc,
        int n_blk, int n_rows) {
    const int b   = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const float4 * x4 = (const float4 *) (x + ((size_t) row * n_blk + b) * 512);
    const float4 v = x4[tid];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = odce8_warp_max(amax);

    __shared__ float sh_amax[4];
    if (lane == 0) sh_amax[warp_id] = amax;
    __syncthreads();

    const float blk_amax = fmaxf(fmaxf(sh_amax[0], sh_amax[1]), fmaxf(sh_amax[2], sh_amax[3]));
    const float scale = blk_amax * (1.0f / 127.0f);
    const float inv_scale = (blk_amax > 0.0f) ? (127.0f / blk_amax) : 0.0f;
    if (tid == 0) {
        x_sc[(size_t) row * n_blk + b] = scale;
    }

    int q0 = __float2int_rn(v.x * inv_scale);
    int q1 = __float2int_rn(v.y * inv_scale);
    int q2 = __float2int_rn(v.z * inv_scale);
    int q3 = __float2int_rn(v.w * inv_scale);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    q2 = max(-127, min(127, q2));
    q3 = max(-127, min(127, q3));
    const uint32_t packed = (uint32_t)(uint8_t)q0
                          | ((uint32_t)(uint8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)q3 << 24);
    ((uint32_t *) (x_q + ((size_t) row * n_blk + b) * 512))[tid] = packed;
}

#if defined(AMD_WMMA_AVAILABLE)

static __device__ __forceinline__ odce8_i32x2_t odce8_zero_i32x2() {
    odce8_i32x2_t z = {0, 0};
    return z;
}

static __device__ __forceinline__ odce8_i32x8_t odce8_zero_i32x8() {
    odce8_i32x8_t z = {0, 0, 0, 0, 0, 0, 0, 0};
    return z;
}

static __device__ __forceinline__ odce8_i32x2_t odce8_decode_3b_to_i8x8(uint32_t bits) {
    float p[8];
    odce8_decode_3bits_dev(bits, p);
    uint32_t lo = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo |= ((uint32_t)(uint8_t)(int8_t) __float2int_rn(2.0f * p[i]))     << (i * 8);
        hi |= ((uint32_t)(uint8_t)(int8_t) __float2int_rn(2.0f * p[i + 4])) << (i * 8);
    }
    odce8_i32x2_t v = {(int) lo, (int) hi};
    return v;
}

static __device__ __forceinline__ odce8_i32x2_t odce8_unpack_2b_to_i8x8(
        uint16_t code16, const uint64_t * __restrict__ lut) {
    const uint64_t packed = __ldg(&lut[code16]);
    odce8_i32x2_t v = {(int)(uint32_t) packed, (int)(uint32_t)(packed >> 32)};
    return v;
}

#endif // AMD_WMMA_AVAILABLE

// Kernel A-I8: Dense ODCE8 INT8 WMMA Prefill (254 TOPS, NT=2)
template <bool IS_2B>
static __global__ void __launch_bounds__(128) k_odce8_mul_mat_wmma_i8(
        const uint8_t  * __restrict__ w,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        const uint64_t * __restrict__ lut2b,
        float          * __restrict__ dst,
        int M, int K, int T, int n_blk) {
#if defined(AMD_WMMA_AVAILABLE)
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < M) ? my_row : (M - 1);

    const int t0_idx = blockIdx.y * 32 + l16;
    const int t1_idx = blockIdx.y * 32 + 16 + l16;
    const int t0 = (t0_idx < T) ? t0_idx : -1;
    const int t1 = (t1_idx < T) ? t1_idx : -1;
    const bool has_t1 = ((int) blockIdx.y * 32 + 16 < T);

    const size_t blk_sz = IS_2B ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const uint8_t * wrow = w + (size_t) row_safe * n_blk * blk_sz;

    odce8_floatx8_t c0 = odce8_zero_float8();
    odce8_floatx8_t c1 = odce8_zero_float8();

    for (int b = 0; b < n_blk; ++b) {
        const uint8_t * bp = wrow + (size_t) b * blk_sz;
        const float d_my_row = (my_row < M) ? (0.5f * __half2float(*(const ggml_half *) bp)) : 0.0f;
        const float xs0 = (t0 >= 0) ? x_sc[(size_t) t0 * n_blk + b] : 0.0f;
        const float xs1 = (t1 >= 0) ? x_sc[(size_t) t1 * n_blk + b] : 0.0f;
        const uint8_t * qs = bp + 2;

        odce8_i32x8_t blk_c0 = odce8_zero_i32x8();
        odce8_i32x8_t blk_c1 = odce8_zero_i32x8();

        for (int step = 0; step < 32; ++step) {
            odce8_i32x2_t a_raw;
            if constexpr (IS_2B) {
                const uint16_t code16 = ((const uint16_t *) qs)[step * 2 + half_id];
                a_raw = odce8_unpack_2b_to_i8x8(code16, lut2b);
            } else {
                const uint32_t bits = odce8_load_3b_single(qs, step, half_id);
                a_raw = odce8_decode_3b_to_i8x8(bits);
            }
            const odce8_afrag_i8_t a_frag = odce8_wmma_make_a_i8((uint32_t) a_raw[0], (uint32_t) a_raw[1], half_id);
            const int x_k16 = b * 512 + step * 16;
            blk_c0 = odce8_wmma_i8_mma(a_frag, (t0 >= 0) ? (x_q + (size_t) t0 * K + x_k16) : nullptr, t0 >= 0, blk_c0, half_id);
            if (has_t1) {
                blk_c1 = odce8_wmma_i8_mma(a_frag, (t1 >= 0) ? (x_q + (size_t) t1 * K + x_k16) : nullptr, t1 >= 0, blk_c1, half_id);
            }
        }

        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float dr = odce8_shfl(d_my_row, odce8_wmma_row_off(l, half_id));
            c0[l] += (float) blk_c0[l] * (dr * xs0);
            if (has_t1) c1[l] += (float) blk_c1[l] * (dr * xs1);
        }
    }

    if (t0 >= 0) {
        float * out0 = dst + (size_t) t0 * M + row_base;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r_off = odce8_wmma_row_off(l, half_id);
            if (row_base + r_off < M) out0[r_off] = c0[l];
        }
    }
    if (t1 >= 0) {
        float * out1 = dst + (size_t) t1 * M + row_base;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r_off = odce8_wmma_row_off(l, half_id);
            if (row_base + r_off < M) out1[r_off] = c1[l];
        }
    }
#else
    GGML_UNUSED_VARS(w, x_q, x_sc, lut2b, dst, M, K, T, n_blk);
    NO_DEVICE_CODE;
#endif
}

// Kernel A-I8-Cached: Dense ODCE8 INT8 WMMA Prefill directly from pre-decoded int8 cache (0 E8 ALU!)
static __global__ void __launch_bounds__(128) k_odce8_mul_mat_wmma_i8_cached(
        const int8_t    * __restrict__ qs,
        const ggml_half * __restrict__ ds,
        const int8_t    * __restrict__ x_q,
        const float     * __restrict__ x_sc,
        float           * __restrict__ dst,
        int M, int K, int T, int n_blk) {
#if defined(AMD_WMMA_AVAILABLE)
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < M) ? my_row : (M - 1);

    const int t0_idx = blockIdx.y * 32 + l16;
    const int t1_idx = blockIdx.y * 32 + 16 + l16;
    const int t0 = (t0_idx < T) ? t0_idx : -1;
    const int t1 = (t1_idx < T) ? t1_idx : -1;
    const bool has_t1 = ((int) blockIdx.y * 32 + 16 < T);

    const int8_t    * wrow = qs + (size_t) row_safe * K;
    const ggml_half * drow = ds + (size_t) row_safe * n_blk;

    odce8_floatx8_t c0 = odce8_zero_float8();
    odce8_floatx8_t c1 = odce8_zero_float8();

    for (int b = 0; b < n_blk; ++b) {
        const float d_my_row = (my_row < M) ? (0.5f * __half2float(drow[b])) : 0.0f;
        const float xs0 = (t0 >= 0) ? x_sc[(size_t) t0 * n_blk + b] : 0.0f;
        const float xs1 = (t1 >= 0) ? x_sc[(size_t) t1 * n_blk + b] : 0.0f;

        odce8_i32x8_t blk_c0 = odce8_zero_i32x8();
        odce8_i32x8_t blk_c1 = odce8_zero_i32x8();

        for (int step = 0; step < 32; ++step) {
            const int x_k16 = b * 512 + step * 16;
            const odce8_afrag_i8_t a_frag = odce8_wmma_make_a_i8_ptr(wrow + x_k16, half_id);
            blk_c0 = odce8_wmma_i8_mma(a_frag, (t0 >= 0) ? (x_q + (size_t) t0 * K + x_k16) : nullptr, t0 >= 0, blk_c0, half_id);
            if (has_t1) {
                blk_c1 = odce8_wmma_i8_mma(a_frag, (t1 >= 0) ? (x_q + (size_t) t1 * K + x_k16) : nullptr, t1 >= 0, blk_c1, half_id);
            }
        }

        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float dr = odce8_shfl(d_my_row, odce8_wmma_row_off(l, half_id));
            c0[l] += (float) blk_c0[l] * (dr * xs0);
            if (has_t1) c1[l] += (float) blk_c1[l] * (dr * xs1);
        }
    }

    if (t0 >= 0) {
        float * out0 = dst + (size_t) t0 * M + row_base;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r_off = odce8_wmma_row_off(l, half_id);
            if (row_base + r_off < M) out0[r_off] = c0[l];
        }
    }
    if (t1 >= 0) {
        float * out1 = dst + (size_t) t1 * M + row_base;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r_off = odce8_wmma_row_off(l, half_id);
            if (row_base + r_off < M) out1[r_off] = c1[l];
        }
    }
#else
    GGML_UNUSED_VARS(qs, ds, x_q, x_sc, dst, M, K, T, n_blk);
    NO_DEVICE_CODE;
#endif
}

// Kernel B-I8: MoE Gate OR Up INT8 WMMA Prefill (254 TOPS, NT=2, optional bit-exact int8 cache)
template <bool HAS_CACHE>
static __global__ void __launch_bounds__(128) k_odce8_moe_gate_up_wmma_i8(
        const uint8_t   * __restrict__ g3,
        const uint8_t   * __restrict__ u3,
        const uint8_t   * __restrict__ g2,
        const uint8_t   * __restrict__ u2,
        const int8_t    * __restrict__ g_cqs,
        const ggml_half * __restrict__ g_cds,
        const int8_t    * __restrict__ u_cqs,
        const ggml_half * __restrict__ u_cds,
        int n_cached,
        const int8_t    * __restrict__ x_q,
        const float     * __restrict__ x_sc,
        const int32_t   * __restrict__ exp_offsets,
        const int32_t   * __restrict__ b_tok,
        const int32_t   * __restrict__ b_slot,
        const uint64_t  * __restrict__ lut2b,
        float           * __restrict__ gu_rot,
        int n_hot, int /*n_total*/, int H, int I, int n_blk, int64_t KT) {
#if defined(AMD_WMMA_AVAILABLE)
    const int e   = blockIdx.y;
    const int beg = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (beg >= end) return;

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < I) ? my_row : (I - 1);

    const bool is_up    = (blockIdx.z == 1);
    const bool is_cache = HAS_CACHE && (e < n_cached);
    const bool is_2b    = !is_cache && (e >= n_hot && g2 != nullptr);
    const int slot_e    = is_2b ? (e - n_hot) : e;
    const size_t blk_sz  = is_2b ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const size_t row_off = ((size_t) slot_e * I + row_safe) * n_blk * blk_sz;
    const uint8_t   * wp   = (is_up ? (is_2b ? u2 : u3) : (is_2b ? g2 : g3)) + row_off;
    const int8_t    * cqs  = HAS_CACHE ? ((is_up ? u_cqs : g_cqs) + ((size_t) e * I + row_safe) * H) : nullptr;
    const ggml_half * cds  = HAS_CACHE ? ((is_up ? u_cds : g_cds) + ((size_t) e * I + row_safe) * n_blk) : nullptr;
    const size_t out_base  = is_up ? (size_t) KT : 0;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const bool has_t1 = (p0 + 16 < end);
        const int i0 = p0 + l16;
        const int i1 = p0 + 16 + l16;
        const int t0 = (i0 < end) ? b_tok[i0]  : -1;
        const int s0 = (i0 < end) ? b_slot[i0] : -1;
        const int t1 = (i1 < end) ? b_tok[i1]  : -1;
        const int s1 = (i1 < end) ? b_slot[i1] : -1;

        odce8_floatx8_t c0 = odce8_zero_float8();
        odce8_floatx8_t c1 = odce8_zero_float8();

        for (int b = 0; b < n_blk; ++b) {
            const float xs0 = (t0 >= 0) ? x_sc[(size_t) t0 * n_blk + b] : 0.0f;
            const float xs1 = (t1 >= 0) ? x_sc[(size_t) t1 * n_blk + b] : 0.0f;
            float d_my_row;
            const uint8_t * qs = nullptr;
            if (is_cache) {
                d_my_row = (my_row < I) ? (0.5f * __half2float(cds[b])) : 0.0f;
            } else {
                const uint8_t * bp = wp + (size_t) b * blk_sz;
                d_my_row = (my_row < I) ? (0.5f * __half2float(*(const ggml_half *) bp)) : 0.0f;
                qs = bp + 2;
            }

            odce8_i32x8_t blk_c0 = odce8_zero_i32x8();
            odce8_i32x8_t blk_c1 = odce8_zero_i32x8();

            for (int step = 0; step < 32; ++step) {
                const int x_k16 = b * 512 + step * 16;
                odce8_afrag_i8_t a_frag;
                if (is_cache) {
                    a_frag = odce8_wmma_make_a_i8_ptr(cqs + x_k16, half_id);
                } else if (is_2b) {
                    const uint16_t code16 = ((const uint16_t *) qs)[step * 2 + half_id];
                    const odce8_i32x2_t ar = odce8_unpack_2b_to_i8x8(code16, lut2b);
                    a_frag = odce8_wmma_make_a_i8((uint32_t) ar[0], (uint32_t) ar[1], half_id);
                } else {
                    const uint32_t bits = odce8_load_3b_single(qs, step, half_id);
                    const odce8_i32x2_t ar = odce8_decode_3b_to_i8x8(bits);
                    a_frag = odce8_wmma_make_a_i8((uint32_t) ar[0], (uint32_t) ar[1], half_id);
                }
                blk_c0 = odce8_wmma_i8_mma(a_frag, (t0 >= 0) ? (x_q + (size_t) t0 * H + x_k16) : nullptr, t0 >= 0, blk_c0, half_id);
                if (has_t1) {
                    blk_c1 = odce8_wmma_i8_mma(a_frag, (t1 >= 0) ? (x_q + (size_t) t1 * H + x_k16) : nullptr, t1 >= 0, blk_c1, half_id);
                }
            }

            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float dr = odce8_shfl(d_my_row, odce8_wmma_row_off(l, half_id));
                c0[l] += (float) blk_c0[l] * (dr * xs0);
                if (has_t1) c1[l] += (float) blk_c1[l] * (dr * xs1);
            }
        }

        if (s0 >= 0) {
            float * out0 = gu_rot + (out_base + (size_t) s0) * I + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < I) out0[r_off] = c0[l];
            }
        }
        if (s1 >= 0) {
            float * out1 = gu_rot + (out_base + (size_t) s1) * I + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < I) out1[r_off] = c1[l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(g3, u3, g2, u2, g_cqs, g_cds, u_cqs, u_cds, n_cached, x_q, x_sc, exp_offsets, b_tok, b_slot, lut2b, gu_rot, n_hot, H, I, n_blk, KT);
    NO_DEVICE_CODE;
#endif
}

// Kernel C-I8: MoE Down + Weighted Accum INT8 WMMA Prefill (254 TOPS, NT=2, optional bit-exact int8 cache)
// NOTE: x_q and x_sc are indexed by s0/s1 (b_slot), NOT t0/t1!
template <bool HAS_CACHE>
static __global__ void __launch_bounds__(128) k_odce8_moe_down_wmma_i8(
        const uint8_t   * __restrict__ d3,
        const uint8_t   * __restrict__ d2,
        const int8_t    * __restrict__ d_cqs,
        const ggml_half * __restrict__ d_cds,
        int n_cached,
        const int8_t    * __restrict__ x_q,
        const float     * __restrict__ x_sc,
        const int32_t   * __restrict__ exp_offsets,
        const int32_t   * __restrict__ b_tok,
        const int32_t   * __restrict__ b_slot,
        const float     * __restrict__ b_wt,
        const uint64_t  * __restrict__ lut2b,
        float           * __restrict__ out,
        int n_hot, int /*n_total*/, int H, int I, int n_blk) {
#if defined(AMD_WMMA_AVAILABLE)
    const int e   = blockIdx.y;
    const int beg = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (beg >= end) return;

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < H) ? my_row : (H - 1);

    const bool is_cache = HAS_CACHE && (e < n_cached);
    const bool is_2b    = !is_cache && (e >= n_hot && d2 != nullptr);
    const int slot_e    = is_2b ? (e - n_hot) : e;
    const size_t blk_sz = is_2b ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const uint8_t   * dp  = (is_2b ? d2 : d3) + ((size_t) slot_e * H + row_safe) * n_blk * blk_sz;
    const int8_t    * cqs = HAS_CACHE ? (d_cqs + ((size_t) e * H + row_safe) * I) : nullptr;
    const ggml_half * cds = HAS_CACHE ? (d_cds + ((size_t) e * H + row_safe) * n_blk) : nullptr;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const bool has_t1 = (p0 + 16 < end);
        const int i0 = p0 + l16;
        const int i1 = p0 + 16 + l16;
        const int t0 = (i0 < end) ? b_tok[i0]  : -1;
        const int s0 = (i0 < end) ? b_slot[i0] : -1;
        const float w0 = (i0 < end) ? b_wt[i0] : 0.0f;
        const int t1 = (i1 < end) ? b_tok[i1]  : -1;
        const int s1 = (i1 < end) ? b_slot[i1] : -1;
        const float w1 = (i1 < end) ? b_wt[i1] : 0.0f;

        odce8_floatx8_t c0 = odce8_zero_float8();
        odce8_floatx8_t c1 = odce8_zero_float8();

        for (int b = 0; b < n_blk; ++b) {
            const float xs0 = (s0 >= 0) ? x_sc[(size_t) s0 * n_blk + b] : 0.0f;
            const float xs1 = (s1 >= 0) ? x_sc[(size_t) s1 * n_blk + b] : 0.0f;
            float d_my_row;
            const uint8_t * qs = nullptr;
            if (is_cache) {
                d_my_row = (my_row < H) ? (0.5f * __half2float(cds[b])) : 0.0f;
            } else {
                const uint8_t * bp = dp + (size_t) b * blk_sz;
                d_my_row = (my_row < H) ? (0.5f * __half2float(*(const ggml_half *) bp)) : 0.0f;
                qs = bp + 2;
            }

            odce8_i32x8_t blk_c0 = odce8_zero_i32x8();
            odce8_i32x8_t blk_c1 = odce8_zero_i32x8();

            for (int step = 0; step < 32; ++step) {
                const int x_k16 = b * 512 + step * 16;
                odce8_afrag_i8_t a_frag;
                if (is_cache) {
                    a_frag = odce8_wmma_make_a_i8_ptr(cqs + x_k16, half_id);
                } else if (is_2b) {
                    const uint16_t code16 = ((const uint16_t *) qs)[step * 2 + half_id];
                    const odce8_i32x2_t ar = odce8_unpack_2b_to_i8x8(code16, lut2b);
                    a_frag = odce8_wmma_make_a_i8((uint32_t) ar[0], (uint32_t) ar[1], half_id);
                } else {
                    const uint32_t bits = odce8_load_3b_single(qs, step, half_id);
                    const odce8_i32x2_t ar = odce8_decode_3b_to_i8x8(bits);
                    a_frag = odce8_wmma_make_a_i8((uint32_t) ar[0], (uint32_t) ar[1], half_id);
                }
                blk_c0 = odce8_wmma_i8_mma(a_frag, (s0 >= 0) ? (x_q + (size_t) s0 * I + x_k16) : nullptr, s0 >= 0, blk_c0, half_id);
                if (has_t1) {
                    blk_c1 = odce8_wmma_i8_mma(a_frag, (s1 >= 0) ? (x_q + (size_t) s1 * I + x_k16) : nullptr, s1 >= 0, blk_c1, half_id);
                }
            }

            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float dr = odce8_shfl(d_my_row, odce8_wmma_row_off(l, half_id));
                c0[l] += (float) blk_c0[l] * (dr * xs0);
                if (has_t1) c1[l] += (float) blk_c1[l] * (dr * xs1);
            }
        }

        if (t0 >= 0) {
            float * out0 = out + (size_t) t0 * H + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < H) atomicAdd(&out0[r_off], c0[l] * w0);
            }
        }
        if (t1 >= 0) {
            float * out1 = out + (size_t) t1 * H + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < H) atomicAdd(&out1[r_off], c1[l] * w1);
            }
        }
    }
#else
    GGML_UNUSED_VARS(d3, d2, d_cqs, d_cds, n_cached, x_q, x_sc, exp_offsets, b_tok, b_slot, b_wt, lut2b, out, n_hot, H, I, n_blk);
    NO_DEVICE_CODE;
#endif
}

// Kernel A: Dense ODCE8 WMMA Prefill (T > 8), NT = 2 (32 tok/warp, 64 x 32/block)
template <bool IS_2B>
static __global__ void __launch_bounds__(128) k_odce8_mul_mat_wmma(
        const uint8_t  * __restrict__ w,
        const float    * __restrict__ x,
        const uint64_t * __restrict__ lut2b,
        float          * __restrict__ dst,
        int M, int K, int T, int n_blk) {
#if defined(AMD_WMMA_AVAILABLE)
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < M) ? my_row : (M - 1);

    const int t0_idx = blockIdx.y * 32 + l16;
    const int t1_idx = blockIdx.y * 32 + 16 + l16;
    const int t0 = (t0_idx < T) ? t0_idx : -1;
    const int t1 = (t1_idx < T) ? t1_idx : -1;
    const bool has_t1 = ((int) blockIdx.y * 32 + 16 < T);

    const size_t blk_sz = IS_2B ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const uint8_t * wrow = w + (size_t) row_safe * n_blk * blk_sz;

    odce8_floatx8_t c0 = odce8_zero_float8();
    odce8_floatx8_t c1 = odce8_zero_float8();

    for (int b = 0; b < n_blk; ++b) {
        const uint8_t * bp = wrow + (size_t) b * blk_sz;
        const float d_my_row = (my_row < M)
            ? (IS_2B ? 0.5f * __half2float(*(const ggml_half *) bp)
                     : __half2float(*(const ggml_half *) bp))
            : 0.0f;
        const uint8_t * qs = bp + 2;

        odce8_floatx8_t blk_c0 = odce8_zero_float8();
        odce8_floatx8_t blk_c1 = odce8_zero_float8();

        for (int step = 0; step < 32; ++step) {
            odce8_halfx8_t a_raw;
            if constexpr (IS_2B) {
                const uint16_t code16 = ((const uint16_t *) qs)[step * 2 + half_id];
                a_raw = odce8_unpack_2b_to_half8(code16, lut2b);
            } else {
                const uint32_t bits = odce8_load_3b_single(qs, step, half_id);
                a_raw = odce8_decode_3b_to_half8(bits);
            }
            const odce8_afrag_f16_t a_frag = odce8_wmma_make_a_f16(a_raw, half_id);
            const int x_k16 = b * 512 + step * 16;
            blk_c0 = odce8_wmma_f16_mma_f32x(a_frag, (t0 >= 0) ? (x + (size_t) t0 * K + x_k16) : nullptr, t0 >= 0, blk_c0, half_id);
            if (has_t1) {
                blk_c1 = odce8_wmma_f16_mma_f32x(a_frag, (t1 >= 0) ? (x + (size_t) t1 * K + x_k16) : nullptr, t1 >= 0, blk_c1, half_id);
            }
        }

        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float dr = odce8_shfl(d_my_row, odce8_wmma_row_off(l, half_id));
            c0[l] += blk_c0[l] * dr;
            if (has_t1) c1[l] += blk_c1[l] * dr;
        }
    }

    if (t0 >= 0) {
        float * out0 = dst + (size_t) t0 * M + row_base;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r_off = odce8_wmma_row_off(l, half_id);
            if (row_base + r_off < M) out0[r_off] = c0[l];
        }
    }
    if (t1 >= 0) {
        float * out1 = dst + (size_t) t1 * M + row_base;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r_off = odce8_wmma_row_off(l, half_id);
            if (row_base + r_off < M) out1[r_off] = c1[l];
        }
    }
#else
    GGML_UNUSED_VARS(w, x, lut2b, dst, M, K, T, n_blk);
    NO_DEVICE_CODE;
#endif
}

// Kernel B: MoE Gate OR Up WMMA Prefill (T > 8)
// Grid: ((I + 63) / 64, n_total, 2), Block: (128, 1, 1)
static __global__ void __launch_bounds__(128) k_odce8_moe_gate_up_wmma(
        const uint8_t  * __restrict__ g3,
        const uint8_t  * __restrict__ u3,
        const uint8_t  * __restrict__ g2,
        const uint8_t  * __restrict__ u2,
        const float    * __restrict__ x_rot,
        const int32_t  * __restrict__ exp_offsets,
        const int32_t  * __restrict__ b_tok,
        const int32_t  * __restrict__ b_slot,
        const uint64_t * __restrict__ lut2b,
        float          * __restrict__ gu_rot,
        int n_hot, int /*n_total*/, int H, int I, int n_blk, int64_t KT) {
#if defined(AMD_WMMA_AVAILABLE)
    const int e   = blockIdx.y;
    const int beg = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (beg >= end) return;

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < I) ? my_row : (I - 1);

    const bool is_up   = (blockIdx.z == 1);
    const bool is_2b   = (e >= n_hot && g2 != nullptr);
    const int slot_e   = is_2b ? (e - n_hot) : e;
    const size_t blk_sz  = is_2b ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const size_t row_off = ((size_t) slot_e * I + row_safe) * n_blk * blk_sz;
    const uint8_t * wp = (is_up ? (is_2b ? u2 : u3) : (is_2b ? g2 : g3)) + row_off;
    const size_t out_base = is_up ? (size_t) KT : 0;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const bool has_t1 = (p0 + 16 < end);
        const int i0 = p0 + l16;
        const int i1 = p0 + 16 + l16;
        const int t0 = (i0 < end) ? b_tok[i0]  : -1;
        const int s0 = (i0 < end) ? b_slot[i0] : -1;
        const int t1 = (i1 < end) ? b_tok[i1]  : -1;
        const int s1 = (i1 < end) ? b_slot[i1] : -1;

        odce8_floatx8_t c0 = odce8_zero_float8();
        odce8_floatx8_t c1 = odce8_zero_float8();

        for (int b = 0; b < n_blk; ++b) {
            const uint8_t * bp = wp + (size_t) b * blk_sz;
            const float d_my_row = (my_row < I)
                ? (is_2b ? 0.5f * __half2float(*(const ggml_half *) bp)
                         : __half2float(*(const ggml_half *) bp))
                : 0.0f;
            const uint8_t * qs = bp + 2;

            odce8_floatx8_t blk_c0 = odce8_zero_float8();
            odce8_floatx8_t blk_c1 = odce8_zero_float8();

            for (int step = 0; step < 32; ++step) {
                odce8_halfx8_t a_raw;
                if (is_2b) {
                    const uint16_t code16 = ((const uint16_t *) qs)[step * 2 + half_id];
                    a_raw = odce8_unpack_2b_to_half8(code16, lut2b);
                } else {
                    const uint32_t bits = odce8_load_3b_single(qs, step, half_id);
                    a_raw = odce8_decode_3b_to_half8(bits);
                }
                const odce8_afrag_f16_t a_frag = odce8_wmma_make_a_f16(a_raw, half_id);
                const int x_k16 = b * 512 + step * 16;
                blk_c0 = odce8_wmma_f16_mma_f32x(a_frag, (t0 >= 0) ? (x_rot + (size_t) t0 * H + x_k16) : nullptr, t0 >= 0, blk_c0, half_id);
                if (has_t1) {
                    blk_c1 = odce8_wmma_f16_mma_f32x(a_frag, (t1 >= 0) ? (x_rot + (size_t) t1 * H + x_k16) : nullptr, t1 >= 0, blk_c1, half_id);
                }
            }

            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float dr = odce8_shfl(d_my_row, odce8_wmma_row_off(l, half_id));
                c0[l] += blk_c0[l] * dr;
                if (has_t1) c1[l] += blk_c1[l] * dr;
            }
        }

        if (s0 >= 0) {
            float * out0 = gu_rot + (out_base + (size_t) s0) * I + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < I) out0[r_off] = c0[l];
            }
        }
        if (s1 >= 0) {
            float * out1 = gu_rot + (out_base + (size_t) s1) * I + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < I) out1[r_off] = c1[l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(g3, u3, g2, u2, x_rot, exp_offsets, b_tok, b_slot, lut2b, gu_rot, n_hot, H, I, n_blk, KT);
    NO_DEVICE_CODE;
#endif
}

// Kernel C: MoE Down + Weighted Accum WMMA Prefill (T > 8)
// Grid: ((H + 63) / 64, n_total, 1), Block: (128, 1, 1)
static __global__ void __launch_bounds__(128) k_odce8_moe_down_wmma(
        const uint8_t  * __restrict__ d3,
        const uint8_t  * __restrict__ d2,
        const float    * __restrict__ act_rot,
        const int32_t  * __restrict__ exp_offsets,
        const int32_t  * __restrict__ b_tok,
        const int32_t  * __restrict__ b_slot,
        const float    * __restrict__ b_wt,
        const uint64_t * __restrict__ lut2b,
        float          * __restrict__ out,
        int n_hot, int /*n_total*/, int H, int I, int n_blk) {
#if defined(AMD_WMMA_AVAILABLE)
    const int e   = blockIdx.y;
    const int beg = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (beg >= end) return;

    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < H) ? my_row : (H - 1);

    const bool is_2b   = (e >= n_hot && d2 != nullptr);
    const int slot_e   = is_2b ? (e - n_hot) : e;
    const size_t blk_sz = is_2b ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const uint8_t * dp = (is_2b ? d2 : d3) + ((size_t) slot_e * H + row_safe) * n_blk * blk_sz;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const bool has_t1 = (p0 + 16 < end);
        const int i0 = p0 + l16;
        const int i1 = p0 + 16 + l16;
        const int t0 = (i0 < end) ? b_tok[i0]  : -1;
        const int s0 = (i0 < end) ? b_slot[i0] : -1;
        const float w0 = (i0 < end) ? b_wt[i0] : 0.0f;
        const int t1 = (i1 < end) ? b_tok[i1]  : -1;
        const int s1 = (i1 < end) ? b_slot[i1] : -1;
        const float w1 = (i1 < end) ? b_wt[i1] : 0.0f;

        odce8_floatx8_t c0 = odce8_zero_float8();
        odce8_floatx8_t c1 = odce8_zero_float8();

        for (int b = 0; b < n_blk; ++b) {
            const uint8_t * bp = dp + (size_t) b * blk_sz;
            const float d_my_row = (my_row < H)
                ? (is_2b ? 0.5f * __half2float(*(const ggml_half *) bp)
                         : __half2float(*(const ggml_half *) bp))
                : 0.0f;
            const uint8_t * qs = bp + 2;

            odce8_floatx8_t blk_c0 = odce8_zero_float8();
            odce8_floatx8_t blk_c1 = odce8_zero_float8();

            for (int step = 0; step < 32; ++step) {
                odce8_halfx8_t a_raw;
                if (is_2b) {
                    const uint16_t code16 = ((const uint16_t *) qs)[step * 2 + half_id];
                    a_raw = odce8_unpack_2b_to_half8(code16, lut2b);
                } else {
                    const uint32_t bits = odce8_load_3b_single(qs, step, half_id);
                    a_raw = odce8_decode_3b_to_half8(bits);
                }
                const odce8_afrag_f16_t a_frag = odce8_wmma_make_a_f16(a_raw, half_id);
                const int x_k16 = b * 512 + step * 16;
                blk_c0 = odce8_wmma_f16_mma_f32x(a_frag, (s0 >= 0) ? (act_rot + (size_t) s0 * I + x_k16) : nullptr, s0 >= 0, blk_c0, half_id);
                if (has_t1) {
                    blk_c1 = odce8_wmma_f16_mma_f32x(a_frag, (s1 >= 0) ? (act_rot + (size_t) s1 * I + x_k16) : nullptr, s1 >= 0, blk_c1, half_id);
                }
            }

            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float dr = odce8_shfl(d_my_row, odce8_wmma_row_off(l, half_id));
                c0[l] += blk_c0[l] * dr;
                if (has_t1) c1[l] += blk_c1[l] * dr;
            }
        }

        if (t0 >= 0) {
            float * out0 = out + (size_t) t0 * H + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < H) atomicAdd(&out0[r_off], c0[l] * w0);
            }
        }
        if (t1 >= 0) {
            float * out1 = out + (size_t) t1 * H + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < H) atomicAdd(&out1[r_off], c1[l] * w1);
            }
        }
    }
#else
    GGML_UNUSED_VARS(d3, d2, act_rot, exp_offsets, b_tok, b_slot, b_wt, lut2b, out, n_hot, H, I, n_blk);
    NO_DEVICE_CODE;
#endif
}

// Kernel D: Batched F32 M==1 Dot Product (targets shared expert gate 2048x1, T > 8)
static __global__ void __launch_bounds__(128) k_f32_gemv_m1_batched(
        const float * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        int K, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int tok     = blockIdx.x * 4 + warp_id;
    if (tok >= T) return;

    const float4 * w4 = (const float4 *) w;
    const float4 * x4 = (const float4 *) (x + (size_t) tok * K);
    const int K4 = K >> 2;
    float acc = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 wv = w4[i];
        const float4 xv = x4[i];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = odce8_warp_sum(acc);
    if (lane == 0) dst[tok] = acc;
}

void ggml_cuda_op_odce8_f32_gemv_m1_batched(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int K = (int) src0->ne[0];
    const int T = (int) src1->ne[1];
    k_f32_gemv_m1_batched<<<(T + 3) / 4, 128, 0, ctx.stream()>>>(
        (const float *) src0->data, (const float *) src1->data, (float *) dst->data, K, T);
    CUDA_CHECK(cudaGetLastError());
}



// Kernel D2: Portable F32 GEMV for MoE Router (2048x256, T <= 8)
static __global__ void __launch_bounds__(128) k_f32_gemv_small_m(
        const float * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        int M, int K, int T) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int t       = blockIdx.y;
    if (row >= M || t >= T) return;

    const float4 * w4 = (const float4 *) (w + (size_t) row * K);
    const float4 * x4 = (const float4 *) (x + (size_t) t * K);
    const int K4 = K >> 2;
    float acc = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 wv = w4[i];
        const float4 xv = x4[i];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = odce8_warp_sum(acc);
    if (lane == 0) dst[(size_t) t * M + row] = acc;
}

void ggml_cuda_op_odce8_f32_gemv_small_m(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int T = (int) src1->ne[1];
    dim3 grid((M + 3) / 4, T, 1);
    k_f32_gemv_small_m<<<grid, 128, 0, ctx.stream()>>>(
        (const float *) src0->data, (const float *) src1->data, (float *) dst->data, M, K, T);
    CUDA_CHECK(cudaGetLastError());
}



// Kernel D3: AMD RDNA3/RDNA4 WMMA F32->F16 x F32->F16 -> F32 for MoE Router Prefill (2048x256, T > 8)
static __global__ void __launch_bounds__(128) k_f32_gemm_wmma(
        const float * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        int M, int K, int T) {
#if defined(AMD_WMMA_AVAILABLE)
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < M) ? my_row : (M - 1);

    const int tb = (int) blockIdx.y * 64;
    int t_idx[4];
    bool has_t[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int ti = tb + it * 16 + l16;
        t_idx[it] = (ti < T) ? ti : -1;
        has_t[it] = (tb + it * 16 < T);
    }

    const float * wrow = w + (size_t) row_safe * K;
    const int n_steps = K >> 4;

    odce8_floatx8_t c[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) c[it] = odce8_zero_float8();

    for (int step = 0; step < n_steps; ++step) {
        const int k16_base = step * 16;
#if defined(AMD_WMMA_128B_AVAILABLE)
        const odce8_afrag_f16_t a_frag = odce8_load_f32_to_half8(wrow + k16_base + half_id * 8);
#else
        odce8_afrag_f16_t a_frag;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 v = *reinterpret_cast<const float4 *>(wrow + k16_base + s * 4);
            a_frag[s * 4 + 0] = (_Float16) v.x;
            a_frag[s * 4 + 1] = (_Float16) v.y;
            a_frag[s * 4 + 2] = (_Float16) v.z;
            a_frag[s * 4 + 3] = (_Float16) v.w;
        }
#endif
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (has_t[it]) {
                c[it] = odce8_wmma_f16_mma_f32x(
                    a_frag,
                    (t_idx[it] >= 0) ? (x + (size_t) t_idx[it] * K + k16_base) : nullptr,
                    t_idx[it] >= 0,
                    c[it],
                    half_id);
            }
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (t_idx[it] >= 0) {
            float * outp = dst + (size_t) t_idx[it] * M + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < M) outp[r_off] = c[it][l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, x, dst, M, K, T);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_op_odce8_f32_gemm_wmma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!odce8_has_amd_wmma_dev(ctx)) {
        return false;
    }
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int T = (int) src1->ne[1];
    dim3 grid((M + 63) / 64, (T + 63) / 64, 1);
    dim3 block(128, 1, 1);
    k_f32_gemm_wmma<<<grid, block, 0, ctx.stream()>>>(
        (const float *) src0->data, (const float *) src1->data, (float *) dst->data, M, K, T);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Kernel E: AMD RDNA3/RDNA4 WMMA F16 x F32 -> F32 for H-SVD Prefill (T > 8, NT = 4 -> 64x64/block)
static __global__ void __launch_bounds__(128) k_f16_gemm_wmma(
        const half  * __restrict__ w,
        const float * __restrict__ x,
        float       * __restrict__ dst,
        int M, int K, int T) {
#if defined(AMD_WMMA_AVAILABLE)
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < M) ? my_row : (M - 1);

    const int tb = (int) blockIdx.y * 64;
    int t_idx[4];
    bool has_t[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int ti = tb + it * 16 + l16;
        t_idx[it] = (ti < T) ? ti : -1;
        has_t[it] = (tb + it * 16 < T);
    }

    const half * wrow = w + (size_t) row_safe * K;
    const int n_steps = K >> 4;

    odce8_floatx8_t c[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) c[it] = odce8_zero_float8();

    for (int step = 0; step < n_steps; ++step) {
        const int k16_base = step * 16;
#if defined(AMD_WMMA_128B_AVAILABLE)
        const uint4 raw = *reinterpret_cast<const uint4 *>(wrow + k16_base + half_id * 8);
        const odce8_afrag_f16_t a_frag = *reinterpret_cast<const odce8_afrag_f16_t *>(&raw);
#else
        const uint4 raw0 = *reinterpret_cast<const uint4 *>(wrow + k16_base);
        const uint4 raw1 = *reinterpret_cast<const uint4 *>(wrow + k16_base + 8);
        odce8_afrag_f16_t a_frag;
        __builtin_memcpy(reinterpret_cast<char *>(&a_frag), &raw0, 16);
        __builtin_memcpy(reinterpret_cast<char *>(&a_frag) + 16, &raw1, 16);
#endif
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (has_t[it]) {
                c[it] = odce8_wmma_f16_mma_f32x(
                    a_frag,
                    (t_idx[it] >= 0) ? (x + (size_t) t_idx[it] * K + k16_base) : nullptr,
                    t_idx[it] >= 0,
                    c[it],
                    half_id);
            }
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (t_idx[it] >= 0) {
            float * outp = dst + (size_t) t_idx[it] * M + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < M) outp[r_off] = c[it][l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, x, dst, M, K, T);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_op_odce8_f16_gemm_wmma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!odce8_has_amd_wmma_dev(ctx)) {
        return false;
    }
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int T = (int) src1->ne[1];
    dim3 grid((M + 63) / 64, (T + 63) / 64, 1);
    dim3 block(128, 1, 1);
    k_f16_gemm_wmma<<<grid, block, 0, ctx.stream()>>>(
        (const half *) src0->data, (const float *) src1->data, (float *) dst->data, M, K, T);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Dense AMD RDNA3/RDNA4 INT8 WMMA Prefill for Tier 2 (47/48/49, NT=2, direct-to-VGPR)
template <int TYPE>
static __global__ void __launch_bounds__(128) k_odce8_t2_mul_mat_wmma_i8(
        const uint8_t  * __restrict__ w,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        const uint32_t * __restrict__ e8p12_tab,
        float          * __restrict__ dst,
        int M, int K, int T, int nsb) {
#if defined(AMD_WMMA_AVAILABLE)
    __shared__ __align__(16) uint32_t s_tab[512];
    if constexpr (TYPE == 47) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    } else if constexpr (TYPE == 48 || TYPE == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), threadIdx.x, blockDim.x);
    }
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < M) ? my_row : (M - 1);

    const int t0_idx = blockIdx.y * 32 + l16;
    const int t1_idx = blockIdx.y * 32 + 16 + l16;
    const int t0 = (t0_idx < T) ? t0_idx : -1;
    const int t1 = (t1_idx < T) ? t1_idx : -1;
    const bool has_t1 = ((int) blockIdx.y * 32 + 16 < T);
    const int n_grp = nsb * 4;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const uint8_t * wrow = w + (size_t) row_safe * nsb * SB;

    odce8_floatx8_t c0 = odce8_zero_float8();
    odce8_floatx8_t c1 = odce8_zero_float8();

    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = wrow + (size_t) sb * SB;
        const float d_row = (my_row < M) ? __half2float(*reinterpret_cast<const half *>(blk)) : 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float eff_row = d_row * ((float) blk[2 + g] * (1.0f / 255.0f)) * odce8_t2_scale_mul<TYPE>();
            const float xs0 = (t0 >= 0) ? x_sc[(size_t) t0 * n_grp + sb * 4 + g] : 0.0f;
            const float xs1 = (t1 >= 0) ? x_sc[(size_t) t1 * n_grp + sb * 4 + g] : 0.0f;
            odce8_i32x8_t blk_c0 = odce8_zero_i32x8();
            odce8_i32x8_t blk_c1 = odce8_zero_i32x8();
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                uint32_t w0 = 0, w1 = 0;
                odce8_t2_decode_lane<TYPE, false>(blk + 6, g * 8 + step * 2 + half_id, s_tab, w0, w1,
                                                  reinterpret_cast<const int8_t *>(s_tab));
                const odce8_afrag_i8_t a_frag = odce8_wmma_make_a_i8(w0, w1, half_id);
                const int x_k16 = sb * 256 + g * 64 + step * 16;
                blk_c0 = odce8_wmma_i8_mma(a_frag, (t0 >= 0) ? (x_q + (size_t) t0 * K + x_k16) : nullptr, t0 >= 0, blk_c0, half_id);
                if (has_t1) {
                    blk_c1 = odce8_wmma_i8_mma(a_frag, (t1 >= 0) ? (x_q + (size_t) t1 * K + x_k16) : nullptr, t1 >= 0, blk_c1, half_id);
                }
            }
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float er = odce8_shfl(eff_row, odce8_wmma_row_off(l, half_id));
                c0[l] += (float) blk_c0[l] * (er * xs0);
                if (has_t1) c1[l] += (float) blk_c1[l] * (er * xs1);
            }
        }
    }
    if (t0 >= 0) {
        float * out0 = dst + (size_t) t0 * M + row_base;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r_off = odce8_wmma_row_off(l, half_id);
            if (row_base + r_off < M) out0[r_off] = c0[l];
        }
    }
    if (t1 >= 0) {
        float * out1 = dst + (size_t) t1 * M + row_base;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int r_off = odce8_wmma_row_off(l, half_id);
            if (row_base + r_off < M) out1[r_off] = c1[l];
        }
    }
#else
    GGML_UNUSED_VARS(w, x_q, x_sc, e8p12_tab, dst, M, K, T, nsb);
    NO_DEVICE_CODE;
#endif
}

// RDNA2 / Non-WMMA LDS-Tiled NT=16 Q8 dp4a Dense Prefill for Tier 2 (47/48/49)
// Stages 16 tokens in 6.25 KiB LDS and decodes each weight superblock ONCE per 16 tokens!
template <int TYPE>
static __global__ void __launch_bounds__(256) k_odce8_t2_mul_mat_dp4a_tiled(
        const uint8_t  * __restrict__ w,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        const uint32_t * __restrict__ e8p12_tab,
        float          * __restrict__ dst,
        int M, int K, int T, int nsb) {
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ uint32_t s_xq[16][64];   // [tok][lane * 2 + w] -> 256 int8s = 64 u32s (4 KiB)
    __shared__ float    s_xs[16][4];    // [tok][g 0..3] (256 B)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (TYPE == 47) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, tid, 256);
    } else if constexpr (TYPE == 48 || TYPE == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), tid, 256);
    }
    const int t_base = blockIdx.y * 16;
    const int cnt = min(16, T - t_base);
    if (cnt <= 0) return;
    const int row   = blockIdx.x * 8 + warp;
    const int n_grp = nsb * 4;
    const int g     = lane >> 3;
    constexpr int SB = odce8_t2_sb_bytes<TYPE>();
    const uint8_t * wrow = w + (size_t) min(row, M - 1) * nsb * SB;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        for (int m = warp; m < cnt; m += 8) {
            const int2 qv = *reinterpret_cast<const int2 *>(x_q + (size_t) (t_base + m) * K + sb * 256 + lane * 8);
            s_xq[m][lane * 2 + 0] = (uint32_t) qv.x;
            s_xq[m][lane * 2 + 1] = (uint32_t) qv.y;
            if ((lane & 7) == 0) s_xs[m][g] = x_sc[(size_t) (t_base + m) * n_grp + sb * 4 + g];
        }
        __syncthreads();
        if (row < M) {
            const uint8_t * blk = wrow + (size_t) sb * SB;
            const float eff = __half2float(*reinterpret_cast<const half *>(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f)) * odce8_t2_scale_mul<TYPE>();
            uint32_t w0 = 0, w1 = 0;
            odce8_t2_decode_lane<TYPE, false>(blk + 6, lane, s_tab, w0, w1, reinterpret_cast<const int8_t *>(s_tab));
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m >= cnt) break;
                int isum = odce8_dp4a((int) w0, (int) s_xq[m][lane * 2 + 0], 0);
                isum = odce8_dp4a((int) w1, (int) s_xq[m][lane * 2 + 1], isum);
                acc[m] = fmaf(eff * s_xs[m][g], (float) isum, acc[m]);
            }
        }
        __syncthreads();
    }
    if (row < M) {
        for (int m = 0; m < cnt; ++m) {
            const float v = odce8_warp_sum(acc[m]);
            if (lane == 0) dst[(size_t) (t_base + m) * M + row] = v;
        }
    }
}

static inline bool odce8_is_tier2_type(ggml_type t) {
    return t == GGML_TYPE_ODCE8_E8P12 || t == GGML_TYPE_ODCE8_QTIP25 || t == GGML_TYPE_ODCE8_QTIP30 || t == GGML_TYPE_ODCE8_S4K;
}

// LDS-Tiled Coalesced RDNA4/RDNA3 INT8 WMMA Prefill GEMM for Tier 2 (47/48/49/50)
// Supports 32x64 (128t), 32x128 (256t), 64x128 (256t, 4 C-tiles/w), and 128x128 (256t, 8 C-tiles/w)!
template <int TYPE, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
static __global__ void __launch_bounds__((BM / (16 * WM_TILES)) * (BN / (16 * WN_TILES)) * 32) k_odce8_t2_mul_mat_wmma_tiled(
        const uint8_t  * __restrict__ w,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        const uint32_t * __restrict__ e8p12_tab,
        float          * __restrict__ dst,
        int M, int K, int T, int nsb) {
#if defined(AMD_WMMA_AVAILABLE)
    constexpr int kWarpsM = BM / (16 * WM_TILES);
    constexpr int kWarpsN = BN / (16 * WN_TILES);
    constexpr int kWarps  = kWarpsM * kWarpsN;
    constexpr int kBS     = kWarps * 32;

    constexpr int kGChunk = 1;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t * s_w   = reinterpret_cast<int8_t *>(smem_raw);
    int8_t * s_xq  = s_w + (4 * BM * 72);
    float  * s_eff = reinterpret_cast<float *>(s_xq + (kGChunk * BN * 72));
    float  * s_xs  = s_eff + (4 * BM);
    void   * s_lut = reinterpret_cast<void *>(s_xs + (kGChunk * BN));

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_l  = lane >> 3;
    const int in_g = (lane & 7) * 8;
    odce8_t2_fill_codec_lut<TYPE, UseLdsPairLut>(s_lut, e8p12_tab, tid, kBS);

    const int wm = warp / kWarpsN;
    const int wn = warp % kWarpsN;
    const int l16 = lane & 15;
    const int half_id = lane >> 4;
    const int row_base = (int) blockIdx.x * BM;
    const int t_base   = (int) blockIdx.y * BN;
    const int n_grp = nsb * 4;
    constexpr size_t SB = (size_t) odce8_t2_sb_bytes<TYPE>();
    const size_t row_bytes = (size_t) nsb * SB;

    odce8_floatx8_t c[WM_TILES][WN_TILES];
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            c[mi][ni] = odce8_zero_float8();
        }
    }

    for (int sb = 0; sb < nsb; ++sb) {
        // Phase A: each warp decodes 1 contiguous row per iteration (100% coalesced W load)
        for (int r = warp; r < BM; r += kWarps) {
            const int gr = row_base + r;
            if (gr < M) {
                const uint8_t * blk = w + (size_t) gr * row_bytes + (size_t) sb * SB;
                float eff;
                uint32_t w0, w1;
                odce8_t2_load_sb_and_decode<TYPE, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                *reinterpret_cast<uint2 *>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(w0, w1);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = eff;
            } else {
                *reinterpret_cast<uint2 *>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(0u, 0u);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int g0 = 0; g0 < 4; g0 += kGChunk) {
            // Phase B: coalesced 128-bit uint4 loads of (kGChunk * BN * 64 B) into s_xq
            for (int c_g = 0; c_g < kGChunk; ++c_g) {
                const int g_ld = g0 + c_g;
                const int k_g_base = sb * 256 + g_ld * 64;
                int8_t * s_xq_g = s_xq + c_g * BN * 72;
                float  * s_xs_g = s_xs + c_g * BN;
                for (int idx = tid; idx < BN * 4; idx += kBS) {
                    const int tok_l = idx >> 2;
                    const int u4_l  = idx & 3;
                    const int gt = t_base + tok_l;
                    uint4 val = make_uint4(0u, 0u, 0u, 0u);
                    if (gt < T) {
                        val = *reinterpret_cast<const uint4 *>(x_q + (size_t) gt * K + k_g_base + u4_l * 16);
                    }
                    uint2 * dst2 = reinterpret_cast<uint2 *>(s_xq_g + tok_l * 72 + u4_l * 16);
                    dst2[0] = make_uint2(val.x, val.y);
                    dst2[1] = make_uint2(val.z, val.w);
                }
                if (tid < BN) {
                    const int gt = t_base + tid;
                    s_xs_g[tid] = (gt < T) ? x_sc[(size_t) gt * n_grp + sb * 4 + g_ld] : 0.0f;
                }
            }
            __syncthreads();

            // Phase C: pure LDS -> WMMA compute across kGChunk groups per barrier!
            const int w_r_base = wm * (16 * WM_TILES);
            const int w_t_base = wn * (16 * WN_TILES);
            #pragma unroll
            for (int c_g = 0; c_g < kGChunk; ++c_g) {
                const int g = g0 + c_g;
                const int8_t * s_xq_g = s_xq + c_g * BN * 72;
                const float  * s_xs_g = s_xs + c_g * BN;
                float er_tab[WM_TILES][8];
                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int mr = g * BM + w_r_base + mi * 16;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        er_tab[mi][l] = s_eff[mr + odce8_wmma_row_off(l, half_id)];
                    }
                }
#if defined(AMD_WMMA_128B_AVAILABLE)
                odce8_i32x2_t a_frag[WM_TILES][4];
                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int8_t * ap = s_w + ((g * BM + w_r_base + mi * 16 + l16) * 72) + half_id * 8;
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        a_frag[mi][step] = *reinterpret_cast<const odce8_i32x2_t *>(ap + step * 16);
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int tn = w_t_base + ni * 16 + l16;
                    const float xsn = s_xs_g[tn];
                    const int8_t * bp = s_xq_g + tn * 72 + half_id * 8;
                    odce8_i32x8_t blk_c[WM_TILES];
                    #pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) blk_c[mi] = odce8_zero_i32x8();
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        const odce8_i32x2_t b_frag = *reinterpret_cast<const odce8_i32x2_t *>(bp + step * 16);
                        #pragma unroll
                        for (int mi = 0; mi < WM_TILES; ++mi) {
                            blk_c[mi] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a_frag[mi][step], true, b_frag, blk_c[mi], false);
                        }
                    }
                    #pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            c[mi][ni][l] = fmaf((float) blk_c[mi][l], er_tab[mi][l] * xsn, c[mi][ni][l]);
                        }
                    }
                }
#else
                #pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    const int tn = w_t_base + ni * 16 + l16;
                    const float xsn = s_xs_g[tn];
                    const int8_t * bp = s_xq_g + tn * 72;
                    odce8_i32x8_t blk_c[WM_TILES];
                    #pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) blk_c[mi] = odce8_zero_i32x8();
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        const uint2 * bp2 = reinterpret_cast<const uint2 *>(bp + step * 16);
                        const uint2 b0 = bp2[0], b1 = bp2[1];
                        const odce8_i32x4_t b_frag = { (int) b0.x, (int) b0.y, (int) b1.x, (int) b1.y };
                        #pragma unroll
                        for (int mi = 0; mi < WM_TILES; ++mi) {
                            const int8_t * ap = s_w + ((g * BM + w_r_base + mi * 16 + l16) * 72) + step * 16;
                            const uint2 * ap2 = reinterpret_cast<const uint2 *>(ap);
                            const uint2 a0 = ap2[0], a1 = ap2[1];
                            const odce8_i32x4_t a_frag = { (int) a0.x, (int) a0.y, (int) a1.x, (int) a1.y };
                            blk_c[mi] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, blk_c[mi], false);
                        }
                    }
                    #pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            c[mi][ni][l] = fmaf((float) blk_c[mi][l], er_tab[mi][l] * xsn, c[mi][ni][l]);
                        }
                    }
                }
#endif
            }
            __syncthreads();
        }
    }

    const int w_r_base = row_base + wm * (16 * WM_TILES);
    const int w_t_base = t_base + wn * (16 * WN_TILES);
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int ti = w_t_base + ni * 16 + l16;
        if (ti < T) {
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_base_m = w_r_base + mi * 16;
                float * out_p = dst + (size_t) ti * M + r_base_m;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int r_off = odce8_wmma_row_off(l, half_id);
                    if (r_base_m + r_off < M) out_p[r_off] = c[mi][ni][l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, x_q, x_sc, e8p12_tab, dst, M, K, T, nsb);
    NO_DEVICE_CODE;
#endif
}

template <int TYPE, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
static void odce8_t2_launch_wmma_cfg(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int nsb, cudaStream_t stream) {
    constexpr int kThr = (BM / (16 * WM_TILES)) * (BN / (16 * WN_TILES)) * 32;
    constexpr int kGChunk = 1;
    constexpr size_t kLut = odce8_t2_lut_bytes<TYPE, UseLdsPairLut>();
    constexpr size_t kSmem = (4 * BM * 72) + (kGChunk * BN * 72) + (4 * BM + kGChunk * BN) * sizeof(float) + kLut;
    static_assert(kSmem <= 65536, "LDS exceeds 64 KiB limit");
    static std::atomic<bool> attr_set{false};
    if constexpr (kSmem > 48 * 1024) {
        if (!attr_set.load(std::memory_order_relaxed)) {
            (void) cudaFuncSetAttribute(
                reinterpret_cast<const void *>(k_odce8_t2_mul_mat_wmma_tiled<TYPE, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
            attr_set.store(true, std::memory_order_relaxed);
        }
    }
    dim3 grid((M + BM - 1) / BM, (T + BN - 1) / BN, 1);
    k_odce8_t2_mul_mat_wmma_tiled<TYPE, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut><<<grid, kThr, kSmem, stream>>>(
        W, x_q, x_sc, e12, dst, M, K, T, nsb);
}

template <int TYPE, bool UseLdsPairLut>
static void odce8_t2_launch_wmma_tiled_impl(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int nsb, int tile_mode, cudaStream_t stream) {
    if (T >= 96) {
        if (tile_mode == 2 && M >= 128) {
            // BM=128 never uses 16/32 KB LDS pair-LUT (exceeds 64 KB)
            odce8_t2_launch_wmma_cfg<TYPE, 128, 128, 2, 4, false>(W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
        } else if (tile_mode >= 1 && M >= 64) {
            odce8_t2_launch_wmma_cfg<TYPE, 64, 128, 1, 4, UseLdsPairLut>(W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
        } else {
            odce8_t2_launch_wmma_cfg<TYPE, 32, 128, 1, 2, UseLdsPairLut>(W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
        }
    } else {
        odce8_t2_launch_wmma_cfg<TYPE, 32, 64, 1, 2, UseLdsPairLut>(W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
    }
}

template <int TYPE>
static void odce8_t2_launch_wmma_tiled(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int nsb, int use_pair, int tile_mode, cudaStream_t stream) {
    if constexpr (TYPE == 48 || TYPE == 49) {
        if (use_pair && tile_mode != 2) odce8_t2_launch_wmma_tiled_impl<TYPE, true>(W, x_q, x_sc, e12, dst, M, K, T, nsb, tile_mode, stream);
        else                            odce8_t2_launch_wmma_tiled_impl<TYPE, false>(W, x_q, x_sc, e12, dst, M, K, T, nsb, tile_mode, stream);
    } else {
        odce8_t2_launch_wmma_tiled_impl<TYPE, false>(W, x_q, x_sc, e12, dst, M, K, T, nsb, tile_mode, stream);
    }
}

// =========================================================================
// NVIDIA Tensor Core INT8 IMMA (mma.sync.aligned.m16n8k32 / sm_75 4x m8n8k16)
// =========================================================================
static __device__ __forceinline__ void odce8_cuda_mma16832_s8(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(GGML_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif !defined(GGML_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // Turing sm_75: 4x m8n8k16 matches m16n8k32 register layout identically (cf. mma.cuh)
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a[3]), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
#endif
}

template <int TYPE, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
static __global__ void __launch_bounds__((BM / (16 * WM_TILES)) * (BN / (8 * WN_TILES)) * 32) k_odce8_t2_mul_mat_cuda_imma_tiled(
        const uint8_t * __restrict__ w,
        const int8_t  * __restrict__ x_q,
        const float   * __restrict__ x_sc,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ dst,
        int M, int K, int T, int nsb) {
#if !defined(GGML_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int kWarpsM = BM / (16 * WM_TILES);
    constexpr int kWarpsN = BN / (8 * WN_TILES);
    constexpr int kWarps  = kWarpsM * kWarpsN;
    constexpr int kBS     = kWarps * 32;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    int8_t * s_w   = reinterpret_cast<int8_t *>(smem_raw);
    int8_t * s_xq  = s_w + (4 * BM * 72);
    float  * s_eff = reinterpret_cast<float *>(s_xq + (BN * 72));
    float  * s_xs  = s_eff + (4 * BM);
    void   * s_lut = reinterpret_cast<void *>(s_xs + BN);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_l  = lane >> 3;
    const int in_g = (lane & 7) * 8;
    odce8_t2_fill_codec_lut<TYPE, UseLdsPairLut>(s_lut, e8p12_tab, tid, kBS);

    const int wm = warp / kWarpsN;
    const int wn = warp % kWarpsN;
    const int group_id = lane >> 2;      // 0..7
    const int tid_in_grp = lane & 3;     // 0..3
    const int row_base = blockIdx.x * BM;
    const int t_base   = blockIdx.y * BN;
    const int n_grp    = nsb * 4;
    constexpr size_t kSbB = (size_t) odce8_t2_sb_bytes<TYPE>();
    const size_t row_bytes = (size_t) nsb * kSbB;

    float c[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            c[mi][ni][0] = 0.0f; c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f; c[mi][ni][3] = 0.0f;
        }
    }

    for (int sb = 0; sb < nsb; ++sb) {
        for (int r = warp; r < BM; r += kWarps) {
            const int gr = row_base + r;
            if (gr < M) {
                const uint8_t * blk = w + (size_t) gr * row_bytes + (size_t) sb * kSbB;
                float eff;
                uint32_t w0, w1;
                odce8_t2_load_sb_and_decode<TYPE, UseLdsPairLut>(blk, lane, s_lut, eff, w0, w1);
                *reinterpret_cast<uint2 *>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(w0, w1);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = eff;
            } else {
                *reinterpret_cast<uint2 *>(s_w + ((g_l * BM + r) * 72) + in_g) = make_uint2(0u, 0u);
                if ((lane & 7) == 0) s_eff[g_l * BM + r] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int grp_idx = sb * 4 + g;
            const int k_grp_off = grp_idx * 64;
            for (int idx = tid; idx < BN * 8; idx += kBS) {
                const int tok_l = idx >> 3;
                const int u2_l  = idx & 7;
                const int gt = t_base + tok_l;
                uint2 val = make_uint2(0u, 0u);
                if (gt < T) {
                    val = *reinterpret_cast<const uint2 *>(x_q + (size_t) gt * K + k_grp_off + u2_l * 8);
                }
                *reinterpret_cast<uint2 *>(s_xq + tok_l * 72 + u2_l * 8) = val;
            }
            if (tid < BN) {
                const int gt = t_base + tid;
                s_xs[tid] = (gt < T) ? x_sc[(size_t) gt * n_grp + grp_idx] : 0.0f;
            }
            __syncthreads();

            const int w_r_base = wm * (16 * WM_TILES);
            const int w_t_base = wn * (8 * WN_TILES);
            const int k_col0 = tid_in_grp * 4;
            #pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = w_t_base + ni * 8;
                const int tn = c0 + group_id;
                const float xs0 = s_xs[c0 + tid_in_grp * 2 + 0];
                const float xs1 = s_xs[c0 + tid_in_grp * 2 + 1];
                int acc[WM_TILES][4];
                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    acc[mi][0] = 0; acc[mi][1] = 0; acc[mi][2] = 0; acc[mi][3] = 0;
                }
                #pragma unroll
                for (int k_off = 0; k_off < 64; k_off += 32) {
                    const int8_t * bp = s_xq + tn * 72 + k_off + k_col0;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(bp);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(bp + 16);
                    #pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        const int r_a0 = g * BM + w_r_base + mi * 16 + group_id;
                        const int8_t * ap0 = s_w + r_a0 * 72 + k_off + k_col0;
                        const int8_t * ap1 = s_w + (r_a0 + 8) * 72 + k_off + k_col0;
                        uint32_t a[4];
                        a[0] = *reinterpret_cast<const uint32_t *>(ap0);
                        a[1] = *reinterpret_cast<const uint32_t *>(ap1);
                        a[2] = *reinterpret_cast<const uint32_t *>(ap0 + 16);
                        a[3] = *reinterpret_cast<const uint32_t *>(ap1 + 16);
                        odce8_cuda_mma16832_s8(acc[mi], a, b0, b1);
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int er_base = g * BM + w_r_base + mi * 16 + group_id;
                    const float er0 = s_eff[er_base];
                    const float er1 = s_eff[er_base + 8];
                    c[mi][ni][0] = fmaf((float) acc[mi][0], er0 * xs0, c[mi][ni][0]);
                    c[mi][ni][1] = fmaf((float) acc[mi][1], er0 * xs1, c[mi][ni][1]);
                    c[mi][ni][2] = fmaf((float) acc[mi][2], er1 * xs0, c[mi][ni][2]);
                    c[mi][ni][3] = fmaf((float) acc[mi][3], er1 * xs1, c[mi][ni][3]);
                }
            }
            __syncthreads();
        }
    }

    const int w_r_base = row_base + wm * (16 * WM_TILES);
    const int w_t_base = t_base + wn * (8 * WN_TILES);
    #pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int t0 = w_t_base + ni * 8 + tid_in_grp * 2;
        const int t1 = t0 + 1;
        #pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            const int r0 = w_r_base + mi * 16 + group_id;
            const int r1 = r0 + 8;
            if (t0 < T) {
                if (r0 < M) dst[(size_t) t0 * M + r0] = c[mi][ni][0];
                if (r1 < M) dst[(size_t) t0 * M + r1] = c[mi][ni][2];
            }
            if (t1 < T) {
                if (r0 < M) dst[(size_t) t1 * M + r0] = c[mi][ni][1];
                if (r1 < M) dst[(size_t) t1 * M + r1] = c[mi][ni][3];
            }
        }
    }
#else
    GGML_UNUSED_VARS(w, x_q, x_sc, e8p12_tab, dst, M, K, T, nsb);
#endif
}

template <int TYPE, int BM, int BN, int WM_TILES, int WN_TILES, bool UseLdsPairLut>
static void odce8_t2_launch_cuda_imma_cfg(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int nsb, cudaStream_t stream) {
    constexpr int kThr = (BM / (16 * WM_TILES)) * (BN / (8 * WN_TILES)) * 32;
    constexpr size_t kLut = odce8_t2_lut_bytes<TYPE, UseLdsPairLut>();
    constexpr size_t kSmem = (4 * BM * 72) + (BN * 72) + (4 * BM + BN) * sizeof(float) + kLut;
    static_assert(kSmem <= 65536, "SMEM exceeds 64 KiB limit");
    static std::atomic<int> attr_state[GGML_CUDA_MAX_DEVICES]{};
    if constexpr (kSmem > 48 * 1024) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
            int st = attr_state[dev].load(std::memory_order_relaxed);
            if (st == 0) {
                const cudaError_t ae = cudaFuncSetAttribute(
                    reinterpret_cast<const void *>(k_odce8_t2_mul_mat_cuda_imma_tiled<TYPE, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut>),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmem);
                if (ae == cudaSuccess) {
                    st = 1;
                } else {
                    (void) cudaGetLastError();
                    st = -1;
                }
                attr_state[dev].store(st, std::memory_order_relaxed);
            }
            if (st < 0) {
                if constexpr (UseLdsPairLut) {
                    odce8_t2_launch_cuda_imma_cfg<TYPE, BM, BN, WM_TILES, WN_TILES, false>(
                        W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
                }
                return;
            }
        }
    }
    dim3 grid((M + BM - 1) / BM, (T + BN - 1) / BN, 1);
    k_odce8_t2_mul_mat_cuda_imma_tiled<TYPE, BM, BN, WM_TILES, WN_TILES, UseLdsPairLut><<<grid, kThr, kSmem, stream>>>(
        W, x_q, x_sc, e12, dst, M, K, T, nsb);
}

template <int TYPE, bool UseLdsPairLut>
static void odce8_t2_launch_cuda_imma_tiled_impl(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int nsb, int tile_mode, cudaStream_t stream) {
    if (T >= 96) {
        if (tile_mode == 2 && M >= 128) {
            odce8_t2_launch_cuda_imma_cfg<TYPE, 128, 128, 2, 8, false>(W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
        } else if (tile_mode >= 1 && M >= 64) {
            odce8_t2_launch_cuda_imma_cfg<TYPE, 64, 128, 1, 8, UseLdsPairLut>(W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
        } else {
            odce8_t2_launch_cuda_imma_cfg<TYPE, 32, 128, 1, 4, UseLdsPairLut>(W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
        }
    } else {
        odce8_t2_launch_cuda_imma_cfg<TYPE, 32, 64, 1, 4, UseLdsPairLut>(W, x_q, x_sc, e12, dst, M, K, T, nsb, stream);
    }
}

template <int TYPE>
static void odce8_t2_launch_cuda_imma_tiled(
        const uint8_t * W, const int8_t * x_q, const float * x_sc, const uint32_t * e12,
        float * dst, int M, int K, int T, int nsb, int use_pair, int tile_mode, cudaStream_t stream) {
    if constexpr (TYPE == 48 || TYPE == 49) {
        if (use_pair && tile_mode != 2) odce8_t2_launch_cuda_imma_tiled_impl<TYPE, true>(W, x_q, x_sc, e12, dst, M, K, T, nsb, tile_mode, stream);
        else                            odce8_t2_launch_cuda_imma_tiled_impl<TYPE, false>(W, x_q, x_sc, e12, dst, M, K, T, nsb, tile_mode, stream);
    } else {
        odce8_t2_launch_cuda_imma_tiled_impl<TYPE, false>(W, x_q, x_sc, e12, dst, M, K, T, nsb, tile_mode, stream);
    }
}

bool ggml_cuda_op_odce8_mul_mat_wmma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    odce8_log_device_once(ctx);
    if ((src0->type == GGML_TYPE_ODCE8_QTIP25 || src0->type == GGML_TYPE_ODCE8_QTIP30) &&
        !odce8_stream_is_capturing(ctx.stream())) {
        odce8_ensure_qtip_pair_luts(ctx.device, ctx.stream());
    }
    if (src0->type == GGML_TYPE_ODCE8_E8P12 && !odce8_stream_is_capturing(ctx.stream())) {
        odce8_ensure_e8p12_const(ctx.device, ctx.stream());
    }
    if (odce8_is_tier2_type(src0->type)) {
        const int K = (int) src0->ne[0];
        const int M = (int) src0->ne[1];
        const int T = (int) src1->ne[1];
        if ((K % QK_ODCE8_SB) != 0 || M <= 0 || T <= 0) return false;
        const int nsb = K / QK_ODCE8_SB;
        const int n_grp = nsb * 4;
        cudaStream_t stream = ctx.stream();
        if (odce8_has_cuda_imma_dev(ctx) && odce8_use_wmma_i8() && T >= 16) {
            static const int env_pl25 = []() { const char * e = std::getenv("ODCE8_T2_QTIP25_PAIRLUT"); return e ? ((e[0] == '0') ? 0 : 1) : -1; }();
            static const int env_pl30 = []() { const char * e = std::getenv("ODCE8_T2_QTIP30_PAIRLUT"); return e ? ((e[0] == '0') ? 0 : 1) : -1; }();
            static const int env_tile = []() { const char * e = std::getenv("ODCE8_T2_TILE"); return e ? std::atoi(e) : -1; }();
            ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * K);
            ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_grp);
            dim3 qgrid(nsb, T, 1);
            k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) src1->data, x_q.get(), x_sc.get(), n_grp, T);
            if (src0->type == GGML_TYPE_ODCE8_E8P12) {
                const auto cfg = odce8_t2_get_tune<47>(ctx, (const uint8_t *) src0->data, M, K, T, true);
                const int tm = (env_tile >= 0) ? env_tile : cfg.prefill_tile;
                odce8_t2_launch_cuda_imma_tiled<47>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), odce8_get_e8p12_tab(ctx), (float *) dst->data, M, K, T, nsb, cfg.prefill_pairlut, tm, stream);
            } else if (src0->type == GGML_TYPE_ODCE8_QTIP25) {
                const auto cfg = odce8_t2_get_tune<48>(ctx, (const uint8_t *) src0->data, M, K, T, true);
                const int up = (env_pl25 >= 0) ? env_pl25 : cfg.prefill_pairlut;
                const int tm = (env_tile >= 0) ? env_tile : cfg.prefill_tile;
                odce8_t2_launch_cuda_imma_tiled<48>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb, up, tm, stream);
            } else if (src0->type == GGML_TYPE_ODCE8_S4K) {
                const auto cfg = odce8_t2_get_tune<50>(ctx, (const uint8_t *) src0->data, M, K, T, true);
                const int tm = (env_tile >= 0) ? env_tile : cfg.prefill_tile;
                odce8_t2_launch_cuda_imma_tiled<50>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb, cfg.prefill_pairlut, tm, stream);
            } else {
                const auto cfg = odce8_t2_get_tune<49>(ctx, (const uint8_t *) src0->data, M, K, T, true);
                const int up = (env_pl30 >= 0) ? env_pl30 : cfg.prefill_pairlut;
                const int tm = (env_tile >= 0) ? env_tile : cfg.prefill_tile;
                odce8_t2_launch_cuda_imma_tiled<49>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb, up, tm, stream);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (odce8_has_amd_wmma_dev(ctx) && odce8_use_wmma_i8()) {
            static const int env_legacy = []() { const char * e = std::getenv("ODCE8_T2_LEGACY_WMMA"); return (e && e[0] == '1') ? 1 : 0; }();
            static const int env_pl25 = []() { const char * e = std::getenv("ODCE8_T2_QTIP25_PAIRLUT"); return e ? ((e[0] == '0') ? 0 : 1) : -1; }();
            static const int env_pl30 = []() { const char * e = std::getenv("ODCE8_T2_QTIP30_PAIRLUT"); return e ? ((e[0] == '0') ? 0 : 1) : -1; }();
            static const int env_tile = []() { const char * e = std::getenv("ODCE8_T2_TILE"); return e ? std::atoi(e) : -1; }();
            ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * K);
            ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_grp);
            dim3 qgrid(nsb, T, 1);
            k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) src1->data, x_q.get(), x_sc.get(), n_grp, T);
            if (!env_legacy) {
                if (src0->type == GGML_TYPE_ODCE8_E8P12) {
                    const auto cfg = odce8_t2_get_tune<47>(ctx, (const uint8_t *) src0->data, M, K, T, true);
                    const int tm = (env_tile >= 0) ? env_tile : cfg.prefill_tile;
                    odce8_t2_launch_wmma_tiled<47>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), odce8_get_e8p12_tab(ctx), (float *) dst->data, M, K, T, nsb, cfg.prefill_pairlut, tm, stream);
                } else if (src0->type == GGML_TYPE_ODCE8_QTIP25) {
                    const auto cfg = odce8_t2_get_tune<48>(ctx, (const uint8_t *) src0->data, M, K, T, true);
                    const int up = (env_pl25 >= 0) ? env_pl25 : cfg.prefill_pairlut;
                    const int tm = (env_tile >= 0) ? env_tile : cfg.prefill_tile;
                    odce8_t2_launch_wmma_tiled<48>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb, up, tm, stream);
                } else if (src0->type == GGML_TYPE_ODCE8_S4K) {
                    const auto cfg = odce8_t2_get_tune<50>(ctx, (const uint8_t *) src0->data, M, K, T, true);
                    const int tm = (env_tile >= 0) ? env_tile : cfg.prefill_tile;
                    odce8_t2_launch_wmma_tiled<50>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb, cfg.prefill_pairlut, tm, stream);
                } else {
                    const auto cfg = odce8_t2_get_tune<49>(ctx, (const uint8_t *) src0->data, M, K, T, true);
                    const int up = (env_pl30 >= 0) ? env_pl30 : cfg.prefill_pairlut;
                    const int tm = (env_tile >= 0) ? env_tile : cfg.prefill_tile;
                    odce8_t2_launch_wmma_tiled<49>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb, up, tm, stream);
                }
                CUDA_CHECK(cudaGetLastError());
                return true;
            }
            dim3 grid((M + 63) / 64, (T + 31) / 32, 1);
            if (src0->type == GGML_TYPE_ODCE8_E8P12) {
                k_odce8_t2_mul_mat_wmma_i8<47><<<grid, 128, 0, stream>>>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), odce8_get_e8p12_tab(ctx), (float *) dst->data, M, K, T, nsb);
            } else if (src0->type == GGML_TYPE_ODCE8_QTIP25) {
                k_odce8_t2_mul_mat_wmma_i8<48><<<grid, 128, 0, stream>>>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb);
            } else if (src0->type == GGML_TYPE_ODCE8_S4K) {
                k_odce8_t2_mul_mat_wmma_i8<50><<<grid, 128, 0, stream>>>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb);
            } else {
                k_odce8_t2_mul_mat_wmma_i8<49><<<grid, 128, 0, stream>>>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (T > 8 && odce8_t2_use_q8()) {
            ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * K);
            ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_grp);
            dim3 qgrid(nsb, T, 1);
            k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) src1->data, x_q.get(), x_sc.get(), n_grp, T);
            dim3 grid((M + 7) / 8, (T + 15) / 16, 1);
            if (src0->type == GGML_TYPE_ODCE8_E8P12) {
                k_odce8_t2_mul_mat_dp4a_tiled<47><<<grid, 256, 0, stream>>>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), odce8_get_e8p12_tab(ctx), (float *) dst->data, M, K, T, nsb);
            } else if (src0->type == GGML_TYPE_ODCE8_QTIP25) {
                k_odce8_t2_mul_mat_dp4a_tiled<48><<<grid, 256, 0, stream>>>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb);
            } else if (src0->type == GGML_TYPE_ODCE8_S4K) {
                k_odce8_t2_mul_mat_dp4a_tiled<50><<<grid, 256, 0, stream>>>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb);
            } else {
                k_odce8_t2_mul_mat_dp4a_tiled<49><<<grid, 256, 0, stream>>>((const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, nsb);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        return false;
    }
    if (!odce8_has_amd_wmma_dev(ctx)) {
        return false;
    }
    if (src0->type != GGML_TYPE_ODCE8_3B && src0->type != GGML_TYPE_ODCE8_2B) {
        return false;
    }
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int T = (int) src1->ne[1];
    if ((K % QK_ODCE8) != 0 || M <= 0 || T <= 0) {
        return false;
    }
    const int n_blk = K / QK_ODCE8;
    cudaStream_t stream = ctx.stream();
    if (odce8_use_wmma_i8()) {
        ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * K);
        ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_blk);
        dim3 qgrid(n_blk, T, 1);
        k_odce8_quant_x_i8<<<qgrid, 128, 0, stream>>>(
            (const float *) src1->data, x_q.get(), x_sc.get(), n_blk, T);
        dim3 grid((M + 63) / 64, (T + 31) / 32, 1);
        if (src0->type == GGML_TYPE_ODCE8_2B) {
            const uint64_t * lut2b = odce8_get_2b_lut(ctx);
            k_odce8_mul_mat_wmma_i8<true><<<grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, x_q.get(), x_sc.get(), lut2b, (float *) dst->data, M, K, T, n_blk);
        } else {
            const Odce8I8CacheEntry * ce = odce8_get_or_build_i8_cache(ctx, src0, false);
            if (ce) {
                k_odce8_mul_mat_wmma_i8_cached<<<grid, 128, 0, stream>>>(
                    ce->qs, ce->ds, x_q.get(), x_sc.get(), (float *) dst->data, M, K, T, n_blk);
            } else {
                k_odce8_mul_mat_wmma_i8<false><<<grid, 128, 0, stream>>>(
                    (const uint8_t *) src0->data, x_q.get(), x_sc.get(), nullptr, (float *) dst->data, M, K, T, n_blk);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    dim3 grid((M + 63) / 64, (T + 31) / 32, 1);
    dim3 block(128, 1, 1);
    if (src0->type == GGML_TYPE_ODCE8_2B) {
        const uint64_t * lut2b = odce8_get_2b_lut(ctx);
        k_odce8_mul_mat_wmma<true><<<grid, block, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, lut2b, (float *) dst->data, M, K, T, n_blk);
    } else {
        k_odce8_mul_mat_wmma<false><<<grid, block, 0, stream>>>(
            (const uint8_t *) src0->data, (const float *) src1->data, nullptr, (float *) dst->data, M, K, T, n_blk);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Tiled Grouped Gate OR Up: Grid ((I + 3) / 4, n_total, 2), Block (128, 1, 1)
// blockIdx.z == 0 -> gate, blockIdx.z == 1 -> up
// Decodes each E8 weight block ONCE and reuses across up to TM=8 tokens!
static __global__ void __launch_bounds__(128) k_odce8_moe_gate_up_grouped(
        const uint8_t * __restrict__ g3,
        const uint8_t * __restrict__ u3,
        const uint8_t * __restrict__ g2,
        const uint8_t * __restrict__ u2,
        const float   * __restrict__ x_rot,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ b_tok,
        const int32_t * __restrict__ b_slot,
        const uint64_t * __restrict__ lut2b,
        float * __restrict__ gu_rot,
        int n_hot, int /*n_total*/, int H, int I, int n_blk, int64_t KT) {
    const int e = blockIdx.y;
    const int beg = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (beg >= end) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= I) return;

    const bool is_up = (blockIdx.z == 1);
    const bool is_2b = (e >= n_hot && g2 != nullptr);
    const int slot_e = is_2b ? (e - n_hot) : e;
    const size_t blk_sz = is_2b ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const size_t row_off = ((size_t) slot_e * I + row) * n_blk * blk_sz;
    const uint8_t * wp = (is_up ? (is_2b ? u2 : u3) : (is_2b ? g2 : g3)) + row_off;
    const size_t out_base = is_up ? (size_t) KT : 0;

    constexpr int TM = 8;
    for (int p0 = beg; p0 < end; p0 += TM) {
        const int cnt = min(TM, end - p0);
        int32_t t_idx[TM];
        int32_t s_idx[TM];
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < cnt) {
                t_idx[m] = b_tok[p0 + m];
                s_idx[m] = b_slot[p0 + m];
            } else {
                t_idx[m] = 0;
                s_idx[m] = 0;
            }
            acc[m] = 0.0f;
        }

        for (int b = 0; b < n_blk; ++b) {
            const uint8_t * bp = wp + (size_t) b * blk_sz;
            const float d = is_2b ? (0.5f * __half2float(*(const ggml_half *) bp))
                                  : __half2float(*(const ggml_half *) bp);
            const uint8_t * qs = bp + 2;
            const int x_base4 = b * 128 + lane * 4;
            float b_acc[TM];
            #pragma unroll
            for (int m = 0; m < TM; ++m) b_acc[m] = 0.0f;

            float p0w[8], p1w[8];
            if (is_2b) {
                const uint16_t * qs16 = (const uint16_t *) qs + 2 * lane;
                odce8_unpack_2b_lut(qs16[0], lut2b, p0w);
                odce8_unpack_2b_lut(qs16[1], lut2b, p1w);
            } else {
                uint32_t bits0, bits1;
                odce8_load_3b_pair(qs, lane, bits0, bits1);
                odce8_decode_3bits_dev(bits0, p0w);
                odce8_decode_3bits_dev(bits1, p1w);
            }

            for (int m = 0; m < cnt; ++m) {
                const float4 * xp4 = (const float4 *) (x_rot + (size_t) t_idx[m] * H) + x_base4;
                const float4 x0 = xp4[0];
                const float4 x1 = xp4[1];
                const float4 x2 = xp4[2];
                const float4 x3 = xp4[3];
                b_acc[m] += p0w[0] * x0.x + p0w[1] * x0.y + p0w[2] * x0.z + p0w[3] * x0.w
                          + p0w[4] * x1.x + p0w[5] * x1.y + p0w[6] * x1.z + p0w[7] * x1.w
                          + p1w[0] * x2.x + p1w[1] * x2.y + p1w[2] * x2.z + p1w[3] * x2.w
                          + p1w[4] * x3.x + p1w[5] * x3.y + p1w[6] * x3.z + p1w[7] * x3.w;
            }
            for (int m = 0; m < cnt; ++m) acc[m] += b_acc[m] * d;
        }

        for (int m = 0; m < cnt; ++m) {
            float v = odce8_warp_sum(acc[m]);
            if (lane == 0) {
                gu_rot[(out_base + (size_t) s_idx[m]) * I + row] = v;
            }
        }
    }
}

// Tiled Grouped Down+WeightedAccum: Grid ((H + 3) / 4, n_total), Block (128, 1, 1)
static __global__ void __launch_bounds__(128) k_odce8_moe_down_grouped(
        const uint8_t * __restrict__ d3,
        const uint8_t * __restrict__ d2,
        const float   * __restrict__ act_rot,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ b_tok,
        const int32_t * __restrict__ b_slot,
        const float   * __restrict__ b_wt,
        const uint64_t * __restrict__ lut2b,
        float * __restrict__ out,
        int n_hot, int /*n_total*/, int H, int I, int n_blk) {
    const int e = blockIdx.y;
    const int beg = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (beg >= end) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const bool is_2b = (e >= n_hot && d2 != nullptr);
    const int slot_e = is_2b ? (e - n_hot) : e;
    const size_t blk_sz = is_2b ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
    const uint8_t * dp = (is_2b ? d2 : d3) + ((size_t) slot_e * H + row) * n_blk * blk_sz;

    constexpr int TM = 8;
    for (int p0 = beg; p0 < end; p0 += TM) {
        const int cnt = min(TM, end - p0);
        int32_t t_idx[TM];
        int32_t s_idx[TM];
        float w_idx[TM];
        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < cnt) {
                t_idx[m] = b_tok[p0 + m];
                s_idx[m] = b_slot[p0 + m];
                w_idx[m] = b_wt[p0 + m];
            } else {
                t_idx[m] = 0;
                s_idx[m] = 0;
                w_idx[m] = 0.0f;
            }
            acc[m] = 0.0f;
        }

        for (int b = 0; b < n_blk; ++b) {
            const uint8_t * bp = dp + (size_t) b * blk_sz;
            const float dd = is_2b ? (0.5f * __half2float(*(const ggml_half *) bp))
                                   : __half2float(*(const ggml_half *) bp);
            const uint8_t * qs = bp + 2;
            const int x_base4 = b * 128 + lane * 4;
            float b_acc[TM];
            #pragma unroll
            for (int m = 0; m < TM; ++m) b_acc[m] = 0.0f;

            float p0w[8], p1w[8];
            if (is_2b) {
                const uint16_t * qs16 = (const uint16_t *) qs + 2 * lane;
                odce8_unpack_2b_lut(qs16[0], lut2b, p0w);
                odce8_unpack_2b_lut(qs16[1], lut2b, p1w);
            } else {
                uint32_t bits0, bits1;
                odce8_load_3b_pair(qs, lane, bits0, bits1);
                odce8_decode_3bits_dev(bits0, p0w);
                odce8_decode_3bits_dev(bits1, p1w);
            }

            for (int m = 0; m < cnt; ++m) {
                const float4 * xp4 = (const float4 *) (act_rot + (size_t) s_idx[m] * I) + x_base4;
                const float4 x0 = xp4[0];
                const float4 x1 = xp4[1];
                const float4 x2 = xp4[2];
                const float4 x3 = xp4[3];
                b_acc[m] += p0w[0] * x0.x + p0w[1] * x0.y + p0w[2] * x0.z + p0w[3] * x0.w
                          + p0w[4] * x1.x + p0w[5] * x1.y + p0w[6] * x1.z + p0w[7] * x1.w
                          + p1w[0] * x2.x + p1w[1] * x2.y + p1w[2] * x2.z + p1w[3] * x2.w
                          + p1w[4] * x3.x + p1w[5] * x3.y + p1w[6] * x3.z + p1w[7] * x3.w;
            }
            for (int m = 0; m < cnt; ++m) acc[m] += b_acc[m] * dd;
        }

        for (int m = 0; m < cnt; ++m) {
            float v = odce8_warp_sum(acc[m]);
            if (lane == 0) {
                atomicAdd(&out[(size_t) t_idx[m] * H + row], v * w_idx[m]);
            }
        }
    }
}

static __device__ __forceinline__ float odce8_any_row_dot_dev(
        int ggml_t, const uint8_t * row_ptr, int K, const float * x,
        const uint32_t * s_e8p12, int lane) {
    float acc = 0.0f;
    if (ggml_t == 47 || ggml_t == 48 || ggml_t == 49 || ggml_t == 50) {
        const int nsb = K / QK_ODCE8_SB;
        const int sb_bytes = (ggml_t == 47) ? 70 : (ggml_t == 48 ? 86 : (ggml_t == 50 ? 134 : 102));
        const float sc_mul = (ggml_t == 50) ? 0.5f : 1.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t * blk = row_ptr + (size_t) sb * sb_bytes;
            const float d = __half2float(*reinterpret_cast<const half *>(blk));
            const float eff = d * ((float) blk[2 + (lane >> 3)] / 255.0f) * sc_mul;
            uint32_t w0 = 0, w1 = 0;
            if (ggml_t == 47)      odce8_e8p12_decode_lane_i8(blk + 6, lane, s_e8p12, w0, w1);
            else if (ggml_t == 48) odce8_qtip_decode_lane_i8<5>(blk + 6, lane, c_odce8_qtip_lut, w0, w1);
            else if (ggml_t == 50) odce8_s4k_decode_lane_i8(blk + 6, lane, w0, w1);
            else                   odce8_qtip_decode_lane_i8<6>(blk + 6, lane, c_odce8_qtip_lut, w0, w1);
            const float4 xa = *reinterpret_cast<const float4 *>(x + sb * 256 + lane * 8);
            const float4 xb = *reinterpret_cast<const float4 *>(x + sb * 256 + lane * 8 + 4);
            float s = 0.0f;
            s = fmaf((float) (int8_t) (w0),       xa.x, s);
            s = fmaf((float) (int8_t) (w0 >> 8),  xa.y, s);
            s = fmaf((float) (int8_t) (w0 >> 16), xa.z, s);
            s = fmaf((float) (int8_t) (w0 >> 24), xa.w, s);
            s = fmaf((float) (int8_t) (w1),       xb.x, s);
            s = fmaf((float) (int8_t) (w1 >> 8),  xb.y, s);
            s = fmaf((float) (int8_t) (w1 >> 16), xb.z, s);
            s = fmaf((float) (int8_t) (w1 >> 24), xb.w, s);
            acc = fmaf(eff, s, acc);
        }
    } else if (ggml_t == 44) {
        const int n_blk = K / QK_ODCE8;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t * blk = row_ptr + (size_t) b * 194;
            const float d = __half2float(*reinterpret_cast<const half *>(blk));
            for (int sub = lane; sub < 64; sub += 32) {
                float p[8];
                odce8_decode_3bytes_dev(blk[2 + sub * 3], blk[2 + sub * 3 + 1], blk[2 + sub * 3 + 2], p);
                const float * xb = x + b * QK_ODCE8 + sub * 8;
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(p[j], xb[j], s);
                acc = fmaf(d, s, acc);
            }
        }
    } else { // 45
        const int n_blk = K / QK_ODCE8;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t * blk = row_ptr + (size_t) b * 130;
            const float d = __half2float(*reinterpret_cast<const half *>(blk));
            for (int sub = lane; sub < 64; sub += 32) {
                float p[8];
                odce8_decode_2bytes_dev(blk[2 + sub * 2], blk[2 + sub * 2 + 1], p);
                const float * xb = x + b * QK_ODCE8 + sub * 8;
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(p[j], xb[j], s);
                acc = fmaf(d, s, acc);
            }
        }
    }
    return odce8_warp_sum(acc);
}

static __global__ void __launch_bounds__(128) k_odce8_t2_moe_gate_up(
        const uint8_t * __restrict__ g3, const uint8_t * __restrict__ u3,
        const uint8_t * __restrict__ g2, const uint8_t * __restrict__ u2,
        int tg3, int tu3, int tg2, int tu2,
        size_t rb_g3, size_t rb_u3, size_t rb_g2, size_t rb_u2,
        const float * __restrict__ x_rot, const int32_t * __restrict__ ids,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ gu_out,
        int n_hot, int H, int I, int K, int T, int id_stride, int id_offset) {
    __shared__ __align__(16) uint32_t s_tab[512];
    if (e8p12_tab) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= I) return;
    const int z  = blockIdx.y;
    const int is_up = (z >= K);
    const int k  = is_up ? (z - K) : z;
    const int t  = blockIdx.z;
    const int32_t e = ids[(size_t) t * id_stride + id_offset + k];
    const size_t kt = (size_t) K * T;
    const size_t out_idx = (is_up ? kt * I : 0) + (size_t) (t * K + k) * I + row;
    if (e < 0) { if (lane == 0) gu_out[out_idx] = 0.0f; return; }
    const bool is_cold = (e >= n_hot && g2 != nullptr);
    const int slot_e = is_cold ? (e - n_hot) : e;
    const uint8_t * w_ptr = is_cold
        ? ((is_up ? u2 : g2) + ((size_t) slot_e * I + row) * (is_up ? rb_u2 : rb_g2))
        : ((is_up ? u3 : g3) + ((size_t) slot_e * I + row) * (is_up ? rb_u3 : rb_g3));
    const int wt = is_cold ? (is_up ? tu2 : tg2) : (is_up ? tu3 : tg3);
    const float v = odce8_any_row_dot_dev(wt, w_ptr, H, x_rot + (size_t) t * H, s_tab, lane);
    if (lane == 0) gu_out[out_idx] = v;
}

static __global__ void __launch_bounds__(128) k_odce8_t2_moe_down_accum(
        const uint8_t * __restrict__ d3, const uint8_t * __restrict__ d2,
        int td3, int td2, size_t rb_d3, size_t rb_d2,
        const float * __restrict__ act_rot, const int32_t * __restrict__ ids, const float * __restrict__ wts,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ out,
        int n_hot, int H, int I, int K, int id_stride, int id_offset, int wt_stride, int wt_offset) {
    __shared__ __align__(16) uint32_t s_tab[512];
    if (e8p12_tab) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (row >= H) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int32_t e = ids[(size_t) t * id_stride + id_offset + k];
        if (e < 0) continue;
        const float wk = wts[(size_t) t * wt_stride + wt_offset + k];
        const bool is_cold = (e >= n_hot && d2 != nullptr);
        const int slot_e = is_cold ? (e - n_hot) : e;
        const uint8_t * w_ptr = is_cold
            ? (d2 + ((size_t) slot_e * H + row) * rb_d2)
            : (d3 + ((size_t) slot_e * H + row) * rb_d3);
        const int wt = is_cold ? td2 : td3;
        const float v = odce8_any_row_dot_dev(wt, w_ptr, I, act_rot + (size_t) (t * K + k) * I, s_tab, lane);
        acc = fmaf(wk, v, acc);
    }
    if (lane == 0) out[(size_t) t * H + row] = acc;
}

// Zero-spill template-specialized Tier 2 RB=1 Pre-Quantized Q8 dp4a MoE Decode (T <= 8)
template <int T_HOT, int T_COLD>
static __global__ void __launch_bounds__(128) k_odce8_t2_moe_gate_up_q8_t(
        const uint8_t * __restrict__ g3, const uint8_t * __restrict__ u3,
        const uint8_t * __restrict__ g2, const uint8_t * __restrict__ u2,
        const int8_t  * __restrict__ x_q, const float * __restrict__ x_sc,
        const int32_t * __restrict__ ids,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ gu_out,
        int n_hot, int H, int I, int K, int T, int id_stride, int id_offset) {
    constexpr bool NEED_E12 = (T_HOT == 47 || T_COLD == 47);
    constexpr bool NEED_Q30 = (T_HOT == 49 || T_COLD == 49);
    const int z = blockIdx.y;
    const int is_up = (z >= K);
    const int k = is_up ? (z - K) : z;
    const int t = blockIdx.z;
    const int32_t e = ids[(size_t) t * id_stride + id_offset + k];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const size_t kt = (size_t) K * T;
    const size_t out_idx = (is_up ? kt * I : 0) + (size_t) (t * K + k) * I + row;
    if (e < 0) {
        if (lane == 0 && row < I) gu_out[out_idx] = 0.0f;
        return;
    }
    const bool is_cold = (T_COLD != 0) && (e >= n_hot) && (g2 != nullptr);
    __shared__ __align__(16) uint32_t s_tab[NEED_E12 ? 512 : 1];
    __shared__ __align__(16) int8_t   s_qlut[NEED_Q30 ? 256 : 16];
    if constexpr (NEED_E12) {
        const bool load_e12 = (T_COLD == 0) || (is_cold ? (T_COLD == 47) : (T_HOT == 47));
        if (load_e12) {
            for (int i = threadIdx.x; i < 512; i += blockDim.x) s_tab[i] = e8p12_tab[i];
            __syncthreads();
        }
    }
    if constexpr (NEED_Q30) {
        const bool load_q30 = (T_COLD == 0) || (is_cold ? (T_COLD == 49) : (T_HOT == 49));
        if (load_q30) {
            odce8_fill_qtip_lut(s_qlut, threadIdx.x, blockDim.x);
        }
    }
    if (row >= I) return;
    const int nsb = H / QK_ODCE8_SB;
    const int n_grp = nsb * 4;
    const int8_t * xqt = x_q + (size_t) t * H;
    const float  * xst = x_sc + (size_t) t * n_grp;
    const int8_t * qlut_ptr = NEED_Q30 ? s_qlut : nullptr;
    float v;
    if constexpr (T_COLD == 0) {
        const size_t rb = (size_t) nsb * odce8_t2_sb_bytes<T_HOT>();
        const uint8_t * wp = (is_up ? u3 : g3) + ((size_t) e * I + row) * rb;
        v = odce8_t2_row_dot_q8_preq<T_HOT>(wp, nsb, xqt, xst, s_tab, lane, qlut_ptr);
    } else {
        if (is_cold) {
            const size_t rb = (size_t) nsb * odce8_t2_sb_bytes<T_COLD>();
            const uint8_t * wp = (is_up ? u2 : g2) + ((size_t) (e - n_hot) * I + row) * rb;
            v = odce8_t2_row_dot_q8_preq<T_COLD>(wp, nsb, xqt, xst, s_tab, lane, qlut_ptr);
        } else {
            const size_t rb = (size_t) nsb * odce8_t2_sb_bytes<T_HOT>();
            const uint8_t * wp = (is_up ? u3 : g3) + ((size_t) e * I + row) * rb;
            v = odce8_t2_row_dot_q8_preq<T_HOT>(wp, nsb, xqt, xst, s_tab, lane, qlut_ptr);
        }
    }
    if (lane == 0) gu_out[out_idx] = v;
}

template <int T_HOT, int T_COLD>
static __global__ void __launch_bounds__(128) k_odce8_t2_moe_down_q8_t(
        const uint8_t * __restrict__ d3, const uint8_t * __restrict__ d2,
        const int8_t  * __restrict__ x_q, const float * __restrict__ x_sc,
        const int32_t * __restrict__ ids, const float * __restrict__ wts,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ out,
        int n_hot, int H, int I, int K, int id_stride, int id_offset, int wt_stride, int wt_offset) {
    constexpr bool NEED_E12 = (T_HOT == 47 || T_COLD == 47);
    constexpr bool NEED_Q30 = (T_HOT == 49 || T_COLD == 49);
    __shared__ __align__(16) uint32_t s_tab[NEED_E12 ? 512 : 1];
    __shared__ __align__(16) int8_t   s_qlut[NEED_Q30 ? 256 : 16];
    if constexpr (NEED_E12) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    }
    if constexpr (NEED_Q30) {
        odce8_fill_qtip_lut(s_qlut, threadIdx.x, blockDim.x);
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (row >= H) return;
    const int nsb = I / QK_ODCE8_SB;
    const int n_grp = nsb * 4;
    const int8_t * qlut_ptr = NEED_Q30 ? s_qlut : nullptr;
    float tot = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int32_t e = ids[(size_t) t * id_stride + id_offset + k];
        if (e < 0) continue;
        const float wk = wts[(size_t) t * wt_stride + wt_offset + k];
        const size_t tk = (size_t) (t * K + k);
        const int8_t * xqk = x_q + tk * I;
        const float  * xsk = x_sc + tk * n_grp;
        float v;
        if constexpr (T_COLD == 0) {
            const size_t rb = (size_t) nsb * odce8_t2_sb_bytes<T_HOT>();
            const uint8_t * wp = d3 + ((size_t) e * H + row) * rb;
            v = odce8_t2_row_dot_q8_preq<T_HOT>(wp, nsb, xqk, xsk, s_tab, lane, qlut_ptr);
        } else {
            const bool is_cold = (e >= n_hot) && (d2 != nullptr);
            if (is_cold) {
                const size_t rb = (size_t) nsb * odce8_t2_sb_bytes<T_COLD>();
                const uint8_t * wp = d2 + ((size_t) (e - n_hot) * H + row) * rb;
                v = odce8_t2_row_dot_q8_preq<T_COLD>(wp, nsb, xqk, xsk, s_tab, lane, qlut_ptr);
            } else {
                const size_t rb = (size_t) nsb * odce8_t2_sb_bytes<T_HOT>();
                const uint8_t * wp = d3 + ((size_t) e * H + row) * rb;
                v = odce8_t2_row_dot_q8_preq<T_HOT>(wp, nsb, xqk, xsk, s_tab, lane, qlut_ptr);
            }
        }
        tot = fmaf(wk, v, tot);
    }
    if (lane == 0) out[(size_t) t * H + row] = tot;
}

// Tier 2 RB=1 Pre-Quantized Q8 dp4a MoE Decode (T <= 8) + RDNA4 WMMA_I8 & portable grouped prefill (T > 8)
static __global__ void __launch_bounds__(128) k_odce8_t2_moe_gate_up_decode_q8(
        const uint8_t * __restrict__ g3, const uint8_t * __restrict__ u3,
        const uint8_t * __restrict__ g2, const uint8_t * __restrict__ u2,
        int tg3, int tu3, int tg2, int tu2,
        size_t rb_g3, size_t rb_u3, size_t rb_g2, size_t rb_u2,
        const float   * __restrict__ x_rot,
        const int8_t  * __restrict__ x_q, const float * __restrict__ x_sc,
        const int32_t * __restrict__ ids,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ gu_out,
        int n_hot, int H, int I, int K, int T, int id_stride, int id_offset) {
    const int z = blockIdx.y;
    const int is_up = (z >= K);
    const int k = is_up ? (z - K) : z;
    const int t = blockIdx.z;
    const int32_t e = ids[(size_t) t * id_stride + id_offset + k];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const size_t kt = (size_t) K * T;
    const size_t out_idx = (is_up ? kt * I : 0) + (size_t) (t * K + k) * I + row;
    if (e < 0) {
        if (lane == 0 && row < I) gu_out[out_idx] = 0.0f;
        return;
    }
    const bool is_cold = (e >= n_hot && g2 != nullptr);
    const int wt = is_cold ? (is_up ? tu2 : tg2) : (is_up ? tu3 : tg3);
    __shared__ __align__(16) uint32_t s_tab[512];
    if (wt == 47 && e8p12_tab != nullptr) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    }
    if (row >= I) return;
    const int slot_e = is_cold ? (e - n_hot) : e;
    const size_t rb = is_cold ? (is_up ? rb_u2 : rb_g2) : (is_up ? rb_u3 : rb_g3);
    const uint8_t * base = is_cold ? (is_up ? u2 : g2) : (is_up ? u3 : g3);
    const uint8_t * wp = base + ((size_t) slot_e * I + row) * rb;
    const int nsb = H / QK_ODCE8_SB;
    const int n_grp = nsb * 4;
    const int8_t * xqt = x_q + (size_t) t * H;
    const float  * xst = x_sc + (size_t) t * n_grp;
    float v;
    switch (wt) {
        case 47: v = odce8_t2_row_dot_q8_preq<47>(wp, nsb, xqt, xst, s_tab, lane); break;
        case 48: v = odce8_t2_row_dot_q8_preq<48>(wp, nsb, xqt, xst, nullptr, lane); break;
        case 49: v = odce8_t2_row_dot_q8_preq<49>(wp, nsb, xqt, xst, nullptr, lane); break;
        case 50: v = odce8_t2_row_dot_q8_preq<50>(wp, nsb, xqt, xst, nullptr, lane); break;
        default: v = odce8_any_row_dot_dev(wt, wp, H, x_rot + (size_t) t * H, s_tab, lane); break;
    }
    if (lane == 0) gu_out[out_idx] = v;
}

static __global__ void __launch_bounds__(128) k_odce8_t2_moe_down_accum_decode_q8(
        const uint8_t * __restrict__ d3, const uint8_t * __restrict__ d2,
        int td3, int td2, size_t rb_d3, size_t rb_d2,
        const float   * __restrict__ act_rot,
        const int8_t  * __restrict__ x_q, const float * __restrict__ x_sc,
        const int32_t * __restrict__ ids, const float * __restrict__ wts,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ out,
        int n_hot, int H, int I, int K, int id_stride, int id_offset, int wt_stride, int wt_offset) {
    __shared__ __align__(16) uint32_t s_tab[512];
    if ((td3 == 47 || (d2 != nullptr && td2 == 47)) && e8p12_tab != nullptr) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (row >= H) return;
    const int nsb = I / QK_ODCE8_SB;
    const int n_grp = nsb * 4;
    float tot = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int32_t e = ids[(size_t) t * id_stride + id_offset + k];
        if (e < 0) continue;
        const float wk = wts[(size_t) t * wt_stride + wt_offset + k];
        const bool is_cold = (e >= n_hot && d2 != nullptr);
        const int slot_e = is_cold ? (e - n_hot) : e;
        const int wt = is_cold ? td2 : td3;
        const size_t rb = is_cold ? rb_d2 : rb_d3;
        const uint8_t * base = is_cold ? d2 : d3;
        const uint8_t * wp = base + ((size_t) slot_e * H + row) * rb;
        const size_t tk = (size_t) (t * K + k);
        const int8_t * xqk = x_q + tk * I;
        const float  * xsk = x_sc + tk * n_grp;
        float v;
        switch (wt) {
            case 47: v = odce8_t2_row_dot_q8_preq<47>(wp, nsb, xqk, xsk, s_tab, lane); break;
            case 48: v = odce8_t2_row_dot_q8_preq<48>(wp, nsb, xqk, xsk, nullptr, lane); break;
            case 49: v = odce8_t2_row_dot_q8_preq<49>(wp, nsb, xqk, xsk, nullptr, lane); break;
            case 50: v = odce8_t2_row_dot_q8_preq<50>(wp, nsb, xqk, xsk, nullptr, lane); break;
            default: v = odce8_any_row_dot_dev(wt, wp, I, act_rot + tk * I, s_tab, lane); break;
        }
        tot = fmaf(wk, v, tot);
    }
    if (lane == 0) out[(size_t) t * H + row] = tot;
}

// Grouped MoE AMD RDNA3/RDNA4 INT8 WMMA Prefill for Tier 2 (47/48/49/50, NT=2, direct-to-VGPR)
template <int WT_FIXED>
static __global__ void __launch_bounds__(128) k_odce8_t2_moe_gate_up_wmma_i8(
        const uint8_t * __restrict__ g3, const uint8_t * __restrict__ u3,
        const uint8_t * __restrict__ g2, const uint8_t * __restrict__ u2,
        int tg3, int tu3, int tg2, int tu2,
        size_t rb_g3, size_t rb_u3, size_t rb_g2, size_t rb_u2,
        const int8_t  * __restrict__ x_q, const float * __restrict__ x_sc,
        const int32_t * __restrict__ exp_offsets, const int32_t * __restrict__ b_tok, const int32_t * __restrict__ b_slot,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ gu_rot,
        int n_hot, int H, int I, int nsb, int64_t KT) {
#if defined(AMD_WMMA_AVAILABLE)
    const int e   = blockIdx.y;
    const int beg = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (beg >= end) return;
    constexpr int TAB_U32 = (WT_FIXED == 0 || WT_FIXED == 47) ? 512 : ((WT_FIXED == 48 || WT_FIXED == 49) ? 64 : 1);
    __shared__ __align__(16) uint32_t s_tab[TAB_U32];
    const bool is_up   = (blockIdx.z == 1);
    const bool is_cold = (WT_FIXED == 0) && (e >= n_hot && g2 != nullptr);
    const int wt = (WT_FIXED != 0) ? WT_FIXED : (is_cold ? (is_up ? tu2 : tg2) : (is_up ? tu3 : tg3));
    if constexpr (WT_FIXED == 47) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    } else if constexpr (WT_FIXED == 48 || WT_FIXED == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), threadIdx.x, blockDim.x);
    } else if constexpr (WT_FIXED == 0) {
        if (wt == 47 && e8p12_tab) {
            for (int i = threadIdx.x; i < 512; i += blockDim.x) s_tab[i] = e8p12_tab[i];
            __syncthreads();
        } else if (wt == 48 || wt == 49) {
            odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), threadIdx.x, blockDim.x);
        }
    }
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < I) ? my_row : (I - 1);
    const int slot_e   = is_cold ? (e - n_hot) : e;
    const size_t rb    = is_cold ? (is_up ? rb_u2 : rb_g2) : (is_up ? rb_u3 : rb_g3);
    const uint8_t * wp = (is_cold ? (is_up ? u2 : g2) : (is_up ? u3 : g3)) + ((size_t) slot_e * I + row_safe) * rb;
    const int sb_bytes = (WT_FIXED != 0) ? odce8_t2_sb_bytes<WT_FIXED>() : ((wt == 47) ? 70 : (wt == 48 ? 86 : (wt == 50 ? 134 : 102)));
    const float sc_mul = (WT_FIXED != 0) ? odce8_t2_scale_mul<WT_FIXED>() : ((wt == 50) ? 0.5f : 1.0f);
    const int n_grp    = nsb * 4;
    const size_t out_base = is_up ? (size_t) KT * I : 0;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const bool has_t1 = (p0 + 16 < end);
        const int i0 = p0 + l16, i1 = p0 + 16 + l16;
        const int t0 = (i0 < end) ? b_tok[i0] : -1, s0 = (i0 < end) ? b_slot[i0] : -1;
        const int t1 = (i1 < end) ? b_tok[i1] : -1, s1 = (i1 < end) ? b_slot[i1] : -1;
        odce8_floatx8_t c0 = odce8_zero_float8();
        odce8_floatx8_t c1 = odce8_zero_float8();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t * blk = wp + (size_t) sb * sb_bytes;
            const float d_row = (my_row < I) ? __half2float(*reinterpret_cast<const half *>(blk)) : 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float eff_row = d_row * ((float) blk[2 + g] * (1.0f / 255.0f)) * sc_mul;
                const float xs0 = (t0 >= 0) ? x_sc[(size_t) t0 * n_grp + sb * 4 + g] : 0.0f;
                const float xs1 = (t1 >= 0) ? x_sc[(size_t) t1 * n_grp + sb * 4 + g] : 0.0f;
                odce8_i32x8_t blk_c0 = odce8_zero_i32x8();
                odce8_i32x8_t blk_c1 = odce8_zero_i32x8();
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    uint32_t w0 = 0, w1 = 0;
                    const int sl = g * 8 + step * 2 + half_id;
                    if constexpr (WT_FIXED == 47)      odce8_e8p12_decode_lane_i8(blk + 6, sl, s_tab, w0, w1);
                    else if constexpr (WT_FIXED == 48) odce8_qtip_decode_lane_i8<5>(blk + 6, sl, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                    else if constexpr (WT_FIXED == 49) odce8_qtip_decode_lane_i8<6>(blk + 6, sl, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                    else if constexpr (WT_FIXED == 50) odce8_s4k_decode_lane_i8(blk + 6, sl, w0, w1);
                    else {
                        if (wt == 47)      odce8_e8p12_decode_lane_i8(blk + 6, sl, s_tab, w0, w1);
                        else if (wt == 48) odce8_qtip_decode_lane_i8<5>(blk + 6, sl, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                        else if (wt == 49) odce8_qtip_decode_lane_i8<6>(blk + 6, sl, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                        else if (wt == 50) odce8_s4k_decode_lane_i8(blk + 6, sl, w0, w1);
                    }
                    const odce8_afrag_i8_t a_frag = odce8_wmma_make_a_i8(w0, w1, half_id);
                    const int x_k16 = sb * 256 + g * 64 + step * 16;
                    blk_c0 = odce8_wmma_i8_mma(a_frag, (t0 >= 0) ? (x_q + (size_t) t0 * H + x_k16) : nullptr, t0 >= 0, blk_c0, half_id);
                    if (has_t1) {
                        blk_c1 = odce8_wmma_i8_mma(a_frag, (t1 >= 0) ? (x_q + (size_t) t1 * H + x_k16) : nullptr, t1 >= 0, blk_c1, half_id);
                    }
                }
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float er = odce8_shfl(eff_row, odce8_wmma_row_off(l, half_id));
                    c0[l] += (float) blk_c0[l] * (er * xs0);
                    if (has_t1) c1[l] += (float) blk_c1[l] * (er * xs1);
                }
            }
        }
        if (s0 >= 0) {
            float * out0 = gu_rot + out_base + (size_t) s0 * I + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < I) out0[r_off] = c0[l];
            }
        }
        if (s1 >= 0) {
            float * out1 = gu_rot + out_base + (size_t) s1 * I + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < I) out1[r_off] = c1[l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(g3, u3, g2, u2, tg3, tu3, tg2, tu2, rb_g3, rb_u3, rb_g2, rb_u2, x_q, x_sc, exp_offsets, b_tok, b_slot, e8p12_tab, gu_rot, n_hot, H, I, nsb, KT);
    NO_DEVICE_CODE;
#endif
}

template <int WT_FIXED>
static __global__ void __launch_bounds__(128) k_odce8_t2_moe_down_wmma_i8(
        const uint8_t * __restrict__ d3, const uint8_t * __restrict__ d2,
        int td3, int td2, size_t rb_d3, size_t rb_d2,
        const int8_t  * __restrict__ x_q, const float * __restrict__ x_sc,
        const int32_t * __restrict__ exp_offsets, const int32_t * __restrict__ b_tok,
        const int32_t * __restrict__ b_slot, const float * __restrict__ b_wt,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ out,
        int n_hot, int H, int I, int nsb) {
#if defined(AMD_WMMA_AVAILABLE)
    const int e   = blockIdx.y;
    const int beg = exp_offsets[e];
    const int end = exp_offsets[e + 1];
    if (beg >= end) return;
    constexpr int TAB_U32 = (WT_FIXED == 0 || WT_FIXED == 47) ? 512 : ((WT_FIXED == 48 || WT_FIXED == 49) ? 64 : 1);
    __shared__ __align__(16) uint32_t s_tab[TAB_U32];
    const bool is_cold = (WT_FIXED == 0) && (e >= n_hot && d2 != nullptr);
    const int wt = (WT_FIXED != 0) ? WT_FIXED : (is_cold ? td2 : td3);
    if constexpr (WT_FIXED == 47) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, threadIdx.x, blockDim.x);
    } else if constexpr (WT_FIXED == 48 || WT_FIXED == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), threadIdx.x, blockDim.x);
    } else if constexpr (WT_FIXED == 0) {
        if (wt == 47 && e8p12_tab) {
            for (int i = threadIdx.x; i < 512; i += blockDim.x) s_tab[i] = e8p12_tab[i];
            __syncthreads();
        } else if (wt == 48 || wt == 49) {
            odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), threadIdx.x, blockDim.x);
        }
    }
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int l16      = lane & 15;
    const int half_id  = lane >> 4;
    const int row_base = blockIdx.x * 64 + warp_id * 16;
    const int my_row   = row_base + l16;
    const int row_safe = (my_row < H) ? my_row : (H - 1);
    const int slot_e   = is_cold ? (e - n_hot) : e;
    const size_t rb    = is_cold ? rb_d2 : rb_d3;
    const uint8_t * wp = (is_cold ? d2 : d3) + ((size_t) slot_e * H + row_safe) * rb;
    const int sb_bytes = (WT_FIXED != 0) ? odce8_t2_sb_bytes<WT_FIXED>() : ((wt == 47) ? 70 : (wt == 48 ? 86 : (wt == 50 ? 134 : 102)));
    const float sc_mul = (WT_FIXED != 0) ? odce8_t2_scale_mul<WT_FIXED>() : ((wt == 50) ? 0.5f : 1.0f);
    const int n_grp    = nsb * 4;

    for (int p0 = beg; p0 < end; p0 += 32) {
        const bool has_t1 = (p0 + 16 < end);
        const int i0 = p0 + l16, i1 = p0 + 16 + l16;
        const int s0 = (i0 < end) ? b_slot[i0] : -1, t0 = (i0 < end) ? b_tok[i0] : -1;
        const int s1 = (i1 < end) ? b_slot[i1] : -1, t1 = (i1 < end) ? b_tok[i1] : -1;
        const float w0_e = (i0 < end) ? b_wt[i0] : 0.0f;
        const float w1_e = (i1 < end) ? b_wt[i1] : 0.0f;
        odce8_floatx8_t c0 = odce8_zero_float8();
        odce8_floatx8_t c1 = odce8_zero_float8();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t * blk = wp + (size_t) sb * sb_bytes;
            const float d_row = (my_row < H) ? __half2float(*reinterpret_cast<const half *>(blk)) : 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float eff_row = d_row * ((float) blk[2 + g] * (1.0f / 255.0f)) * sc_mul;
                const float xs0 = (s0 >= 0) ? x_sc[(size_t) s0 * n_grp + sb * 4 + g] : 0.0f;
                const float xs1 = (s1 >= 0) ? x_sc[(size_t) s1 * n_grp + sb * 4 + g] : 0.0f;
                odce8_i32x8_t blk_c0 = odce8_zero_i32x8();
                odce8_i32x8_t blk_c1 = odce8_zero_i32x8();
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    uint32_t w0 = 0, w1 = 0;
                    const int sl = g * 8 + step * 2 + half_id;
                    if constexpr (WT_FIXED == 47)      odce8_e8p12_decode_lane_i8(blk + 6, sl, s_tab, w0, w1);
                    else if constexpr (WT_FIXED == 48) odce8_qtip_decode_lane_i8<5>(blk + 6, sl, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                    else if constexpr (WT_FIXED == 49) odce8_qtip_decode_lane_i8<6>(blk + 6, sl, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                    else if constexpr (WT_FIXED == 50) odce8_s4k_decode_lane_i8(blk + 6, sl, w0, w1);
                    else {
                        if (wt == 47)      odce8_e8p12_decode_lane_i8(blk + 6, sl, s_tab, w0, w1);
                        else if (wt == 48) odce8_qtip_decode_lane_i8<5>(blk + 6, sl, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                        else if (wt == 49) odce8_qtip_decode_lane_i8<6>(blk + 6, sl, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                        else if (wt == 50) odce8_s4k_decode_lane_i8(blk + 6, sl, w0, w1);
                    }
                    const odce8_afrag_i8_t a_frag = odce8_wmma_make_a_i8(w0, w1, half_id);
                    const int x_k16 = sb * 256 + g * 64 + step * 16;
                    blk_c0 = odce8_wmma_i8_mma(a_frag, (s0 >= 0) ? (x_q + (size_t) s0 * I + x_k16) : nullptr, s0 >= 0, blk_c0, half_id);
                    if (has_t1) {
                        blk_c1 = odce8_wmma_i8_mma(a_frag, (s1 >= 0) ? (x_q + (size_t) s1 * I + x_k16) : nullptr, s1 >= 0, blk_c1, half_id);
                    }
                }
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const float er = odce8_shfl(eff_row, odce8_wmma_row_off(l, half_id));
                    c0[l] += (float) blk_c0[l] * (er * xs0);
                    if (has_t1) c1[l] += (float) blk_c1[l] * (er * xs1);
                }
            }
        }
        if (t0 >= 0) {
            float * out0 = out + (size_t) t0 * H + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < H) atomicAdd(&out0[r_off], c0[l] * w0_e);
            }
        }
        if (t1 >= 0) {
            float * out1 = out + (size_t) t1 * H + row_base;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int r_off = odce8_wmma_row_off(l, half_id);
                if (row_base + r_off < H) atomicAdd(&out1[r_off], c1[l] * w1_e);
            }
        }
    }
#else
    GGML_UNUSED_VARS(d3, d2, td3, td2, rb_d3, rb_d2, x_q, x_sc, exp_offsets, b_tok, b_slot, b_wt, e8p12_tab, out, n_hot, H, I, nsb);
    NO_DEVICE_CODE;
#endif
}

// LDS-Tiled NT=16 Q8 dp4a Grouped-Expert Prefill for Tier 2 (RDNA2 / NVIDIA / non-WMMA GPUs)
// Stages 16 tokens in 6.25 KiB LDS and decodes each weight superblock ONCE per 16 tokens!
static __global__ void __launch_bounds__(256) k_odce8_t2_moe_gate_up_grouped(
        const uint8_t * __restrict__ g3, const uint8_t * __restrict__ u3,
        const uint8_t * __restrict__ g2, const uint8_t * __restrict__ u2,
        int tg3, int tu3, int tg2, int tu2,
        size_t rb_g3, size_t rb_u3, size_t rb_g2, size_t rb_u2,
        const int8_t  * __restrict__ x_q, const float * __restrict__ x_sc,
        const int32_t * __restrict__ exp_offsets, const int32_t * __restrict__ b_tok, const int32_t * __restrict__ b_slot,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ gu_rot,
        int n_hot, int H, int I, int nsb, int64_t KT) {
    const int e = blockIdx.y;
    const int beg = exp_offsets[e], end = exp_offsets[e + 1];
    if (beg >= end) return;
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ uint32_t s_xq[16][64];
    __shared__ float    s_xs[16][4];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_up = (blockIdx.z == 1);
    const bool is_cold = (e >= n_hot && g2 != nullptr);
    const int wt = is_cold ? (is_up ? tu2 : tg2) : (is_up ? tu3 : tg3);
    if (wt == 47 && e8p12_tab) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, tid, 256);
    } else if (wt == 48 || wt == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), tid, 256);
    }
    const int row = blockIdx.x * 8 + warp;
    const int slot_e = is_cold ? (e - n_hot) : e;
    const size_t rb = is_cold ? (is_up ? rb_u2 : rb_g2) : (is_up ? rb_u3 : rb_g3);
    const uint8_t * wp = (is_cold ? (is_up ? u2 : g2) : (is_up ? u3 : g3)) + ((size_t) slot_e * I + min(row, I - 1)) * rb;
    const int sb_bytes = (wt == 47) ? 70 : (wt == 48 ? 86 : (wt == 50 ? 134 : 102));
    const float sc_mul = (wt == 50) ? 0.5f : 1.0f;
    const int n_grp = nsb * 4, g = lane >> 3;
    const size_t out_base = is_up ? (size_t) KT * I : 0;

    for (int p0 = beg; p0 < end; p0 += 16) {
        const int cnt = min(16, end - p0);
        int t_idx[16], s_idx[16]; float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            t_idx[m] = (m < cnt) ? b_tok[p0 + m] : 0;
            s_idx[m] = (m < cnt) ? b_slot[p0 + m] : 0;
            acc[m] = 0.0f;
        }
        for (int sb = 0; sb < nsb; ++sb) {
            for (int m = warp; m < cnt; m += 8) {
                const int2 qv = *reinterpret_cast<const int2 *>(x_q + (size_t) t_idx[m] * H + sb * 256 + lane * 8);
                s_xq[m][lane * 2 + 0] = (uint32_t) qv.x;
                s_xq[m][lane * 2 + 1] = (uint32_t) qv.y;
                if ((lane & 7) == 0) s_xs[m][g] = x_sc[(size_t) t_idx[m] * n_grp + sb * 4 + g];
            }
            __syncthreads();
            if (row < I) {
                const uint8_t * blk = wp + (size_t) sb * sb_bytes;
                const float eff = __half2float(*reinterpret_cast<const half *>(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f)) * sc_mul;
                uint32_t w0 = 0, w1 = 0;
                if (wt == 47)      odce8_e8p12_decode_lane_i8(blk + 6, lane, s_tab, w0, w1);
                else if (wt == 48) odce8_qtip_decode_lane_i8<5>(blk + 6, lane, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                else if (wt == 49) odce8_qtip_decode_lane_i8<6>(blk + 6, lane, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                else if (wt == 50) odce8_s4k_decode_lane_i8(blk + 6, lane, w0, w1);
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (m >= cnt) break;
                    int isum = odce8_dp4a((int) w0, (int) s_xq[m][lane * 2 + 0], 0);
                    isum = odce8_dp4a((int) w1, (int) s_xq[m][lane * 2 + 1], isum);
                    acc[m] = fmaf(eff * s_xs[m][g], (float) isum, acc[m]);
                }
            }
            __syncthreads();
        }
        if (row < I) {
            for (int m = 0; m < cnt; ++m) {
                float v = odce8_warp_sum(acc[m]);
                if (lane == 0) gu_rot[out_base + (size_t) s_idx[m] * I + row] = v;
            }
        }
    }
}

static __global__ void __launch_bounds__(256) k_odce8_t2_moe_down_grouped(
        const uint8_t * __restrict__ d3, const uint8_t * __restrict__ d2,
        int td3, int td2, size_t rb_d3, size_t rb_d2,
        const int8_t  * __restrict__ x_q, const float * __restrict__ x_sc,
        const int32_t * __restrict__ exp_offsets, const int32_t * __restrict__ b_tok,
        const int32_t * __restrict__ b_slot, const float * __restrict__ b_wt,
        const uint32_t * __restrict__ e8p12_tab,
        float * __restrict__ out,
        int n_hot, int H, int I, int nsb) {
    const int e = blockIdx.y;
    const int beg = exp_offsets[e], end = exp_offsets[e + 1];
    if (beg >= end) return;
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ uint32_t s_xq[16][64];
    __shared__ float    s_xs[16][4];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_cold = (e >= n_hot && d2 != nullptr);
    const int wt = is_cold ? td2 : td3;
    if (wt == 47 && e8p12_tab) {
        odce8_fill_e8p12_tab(s_tab, e8p12_tab, tid, 256);
    } else if (wt == 48 || wt == 49) {
        odce8_fill_qtip_lut(reinterpret_cast<int8_t *>(s_tab), tid, 256);
    }
    const int row = blockIdx.x * 8 + warp;
    const int slot_e = is_cold ? (e - n_hot) : e;
    const size_t rb = is_cold ? rb_d2 : rb_d3;
    const uint8_t * wp = (is_cold ? d2 : d3) + ((size_t) slot_e * H + min(row, H - 1)) * rb;
    const int sb_bytes = (wt == 47) ? 70 : (wt == 48 ? 86 : (wt == 50 ? 134 : 102));
    const float sc_mul = (wt == 50) ? 0.5f : 1.0f;
    const int n_grp = nsb * 4, g = lane >> 3;

    for (int p0 = beg; p0 < end; p0 += 16) {
        const int cnt = min(16, end - p0);
        int t_idx[16], s_idx[16]; float w_idx[16], acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            t_idx[m] = (m < cnt) ? b_tok[p0 + m] : 0;
            s_idx[m] = (m < cnt) ? b_slot[p0 + m] : 0;
            w_idx[m] = (m < cnt) ? b_wt[p0 + m] : 0.0f;
            acc[m] = 0.0f;
        }
        for (int sb = 0; sb < nsb; ++sb) {
            for (int m = warp; m < cnt; m += 8) {
                const int2 qv = *reinterpret_cast<const int2 *>(x_q + (size_t) s_idx[m] * I + sb * 256 + lane * 8);
                s_xq[m][lane * 2 + 0] = (uint32_t) qv.x;
                s_xq[m][lane * 2 + 1] = (uint32_t) qv.y;
                if ((lane & 7) == 0) s_xs[m][g] = x_sc[(size_t) s_idx[m] * n_grp + sb * 4 + g];
            }
            __syncthreads();
            if (row < H) {
                const uint8_t * blk = wp + (size_t) sb * sb_bytes;
                const float eff = __half2float(*reinterpret_cast<const half *>(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f)) * sc_mul;
                uint32_t w0 = 0, w1 = 0;
                if (wt == 47)      odce8_e8p12_decode_lane_i8(blk + 6, lane, s_tab, w0, w1);
                else if (wt == 48) odce8_qtip_decode_lane_i8<5>(blk + 6, lane, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                else if (wt == 49) odce8_qtip_decode_lane_i8<6>(blk + 6, lane, reinterpret_cast<const int8_t *>(s_tab), w0, w1);
                else if (wt == 50) odce8_s4k_decode_lane_i8(blk + 6, lane, w0, w1);
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (m >= cnt) break;
                    int isum = odce8_dp4a((int) w0, (int) s_xq[m][lane * 2 + 0], 0);
                    isum = odce8_dp4a((int) w1, (int) s_xq[m][lane * 2 + 1], isum);
                    acc[m] = fmaf(eff * s_xs[m][g], (float) isum, acc[m]);
                }
            }
            __syncthreads();
        }
        if (row < H) {
            for (int m = 0; m < cnt; ++m) {
                float v = odce8_warp_sum(acc[m]);
                if (lane == 0) atomicAdd(&out[(size_t) t_idx[m] * H + row], v * w_idx[m]);
            }
        }
    }
}

void ggml_cuda_op_odce8_moe_gate_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    odce8_log_device_once(ctx);
    const ggml_tensor * g3    = dst->src[0];
    const ggml_tensor * u3    = dst->src[1];
    const ggml_tensor * x_rot = dst->src[2];
    const ggml_tensor * ids   = dst->src[3];
    const ggml_tensor * g2    = dst->src[4];
    const ggml_tensor * u2    = dst->src[5];
    if ((g3->type == GGML_TYPE_ODCE8_QTIP25 || u3->type == GGML_TYPE_ODCE8_QTIP25 ||
        (g2 && g2->type == GGML_TYPE_ODCE8_QTIP25) || (u2 && u2->type == GGML_TYPE_ODCE8_QTIP25)) &&
        !odce8_stream_is_capturing(ctx.stream())) {
        odce8_ensure_qtip_pair_luts(ctx.device, ctx.stream());
    }

    const bool any_t2 = odce8_is_tier2_type(g3->type) || odce8_is_tier2_type(u3->type) ||
                        (g2 && odce8_is_tier2_type(g2->type)) || (u2 && odce8_is_tier2_type(u2->type));
    const bool all_t2 = odce8_is_tier2_type(g3->type) && odce8_is_tier2_type(u3->type) &&
                        (!g2 || odce8_is_tier2_type(g2->type)) && (!u2 || odce8_is_tier2_type(u2->type));
    if (any_t2 && !all_t2) {
        GGML_ABORT("ODCE8 MoE gate_up cannot mix legacy (44/45) and Tier 2 (47/48/49) expert weight types");
    }
    if (all_t2) {
        const bool packed = (ids->type == GGML_TYPE_F32);
        const int H = (int) g3->ne[0], I = (int) g3->ne[1], n_hot = (int) g3->ne[2];
        const int n_cold = g2 ? (int) g2->ne[2] : 0;
        const int n_total = n_hot + n_cold;
        const int K = packed ? (int) (ids->ne[0] / 2) : (int) ids->ne[0];
        const int T = (int) ids->ne[1];
        const int id_stride = packed ? (2 * K) : K, id_offset = packed ? K : 0;
        const bool need_e12 = (g3->type == GGML_TYPE_ODCE8_E8P12 || u3->type == GGML_TYPE_ODCE8_E8P12 ||
                               (g2 && g2->type == GGML_TYPE_ODCE8_E8P12) || (u2 && u2->type == GGML_TYPE_ODCE8_E8P12));
        const uint32_t * e12 = need_e12 ? odce8_get_e8p12_tab(ctx) : nullptr;
        cudaStream_t stream = ctx.stream();
        if (T <= 8) {
            if (odce8_t2_use_q8()) {
                const int nsb = H / QK_ODCE8_SB;
                const int n_grp = nsb * 4;
                ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * H);
                ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_grp);
                dim3 qgrid(nsb, T, 1);
                k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) x_rot->data, x_q.get(), x_sc.get(), n_grp, T);
                dim3 grid((I + 3) / 4, 2 * K, T);
                const int tg3 = (int) g3->type, tu3 = (int) u3->type;
                const int tg2 = g2 ? (int) g2->type : 0, tu2 = u2 ? (int) u2->type : 0;
                const uint8_t * pg3 = (const uint8_t *) g3->data, * pu3 = (const uint8_t *) u3->data;
                const uint8_t * pg2 = g2 ? (const uint8_t *) g2->data : nullptr;
                const uint8_t * pu2 = u2 ? (const uint8_t *) u2->data : nullptr;
                bool dispatched = false;
                if (tg3 == tu3 && !g2) {
                    dispatched = true;
                    if (tg3 == 47)      k_odce8_t2_moe_gate_up_q8_t<47, 0><<<grid, 128, 0, stream>>>(pg3, pu3, nullptr, nullptr, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset);
                    else if (tg3 == 48) k_odce8_t2_moe_gate_up_q8_t<48, 0><<<grid, 128, 0, stream>>>(pg3, pu3, nullptr, nullptr, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset);
                    else if (tg3 == 49) k_odce8_t2_moe_gate_up_q8_t<49, 0><<<grid, 128, 0, stream>>>(pg3, pu3, nullptr, nullptr, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset);
                    else if (tg3 == 50) k_odce8_t2_moe_gate_up_q8_t<50, 0><<<grid, 128, 0, stream>>>(pg3, pu3, nullptr, nullptr, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset);
                    else dispatched = false;
                } else if (tg3 == tu3 && g2 && u2 && tg2 == tu2) {
                    const int pair = tg3 * 100 + tg2;
                    dispatched = true;
                    switch (pair) {
                        case 4947: k_odce8_t2_moe_gate_up_q8_t<49, 47><<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset); break;
                        case 4847: k_odce8_t2_moe_gate_up_q8_t<48, 47><<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset); break;
                        case 4948: k_odce8_t2_moe_gate_up_q8_t<49, 48><<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset); break;
                        case 4749: k_odce8_t2_moe_gate_up_q8_t<47, 49><<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset); break;
                        case 4748: k_odce8_t2_moe_gate_up_q8_t<47, 48><<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset); break;
                        case 4849: k_odce8_t2_moe_gate_up_q8_t<48, 49><<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset); break;
                        case 5047: k_odce8_t2_moe_gate_up_q8_t<50, 47><<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset); break;
                        case 4750: k_odce8_t2_moe_gate_up_q8_t<47, 50><<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data, n_hot, H, I, K, T, id_stride, id_offset); break;
                        default: dispatched = false; break;
                    }
                }
                if (!dispatched) {
                    k_odce8_t2_moe_gate_up_decode_q8<<<grid, 128, 0, stream>>>(
                        pg3, pu3, pg2, pu2, tg3, tu3, tg2, tu2,
                        ggml_row_size(g3->type, H), ggml_row_size(u3->type, H),
                        g2 ? ggml_row_size(g2->type, H) : 0, u2 ? ggml_row_size(u2->type, H) : 0,
                        (const float *) x_rot->data, x_q.get(), x_sc.get(), (const int32_t *) ids->data, e12, (float *) dst->data,
                        n_hot, H, I, K, T, id_stride, id_offset);
                }
            } else {
                dim3 grid((I + 3) / 4, 2 * K, T);
                k_odce8_t2_moe_gate_up<<<grid, 128, 0, stream>>>(
                    (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                    g2 ? (const uint8_t *) g2->data : nullptr, u2 ? (const uint8_t *) u2->data : nullptr,
                    (int) g3->type, (int) u3->type, g2 ? (int) g2->type : 0, u2 ? (int) u2->type : 0,
                    ggml_row_size(g3->type, H), ggml_row_size(u3->type, H),
                    g2 ? ggml_row_size(g2->type, H) : 0, u2 ? ggml_row_size(u2->type, H) : 0,
                    (const float *) x_rot->data, (const int32_t *) ids->data, e12, (float *) dst->data,
                    n_hot, H, I, K, T, id_stride, id_offset);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        // T > 8 grouped prefill (RDNA4 INT8 WMMA or portable Q8 dp4a)
        const int64_t KT = (int64_t) K * T;
        const int nsb = H / QK_ODCE8_SB;
        const int n_grp = nsb * 4;
        ggml_cuda_pool_alloc<int32_t> exp_offsets(ctx.pool(), (size_t) (n_total + 1));
        ggml_cuda_pool_alloc<int32_t> b_tok(ctx.pool(), (size_t) KT);
        ggml_cuda_pool_alloc<int32_t> b_slot(ctx.pool(), (size_t) KT);
        GGML_ASSERT(n_total <= 256);
        k_odce8_bucket_experts<<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data, nullptr, exp_offsets.get(), nullptr, b_tok.get(), b_slot.get(), nullptr,
            n_total, K, T, id_stride, id_offset, 0, 0);
        ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * H);
        ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_grp);
        dim3 qgrid(nsb, T, 1);
        k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) x_rot->data, x_q.get(), x_sc.get(), n_grp, T);
        if (odce8_has_amd_wmma_dev(ctx) && odce8_use_wmma_i8()) {
            dim3 grid((I + 63) / 64, n_total, 2);
            const uint8_t * pg3 = (const uint8_t *) g3->data, * pu3 = (const uint8_t *) u3->data;
            const uint8_t * pg2 = g2 ? (const uint8_t *) g2->data : nullptr;
            const uint8_t * pu2 = u2 ? (const uint8_t *) u2->data : nullptr;
            const int tg3 = (int) g3->type, tu3 = (int) u3->type;
            const int tg2 = g2 ? (int) g2->type : 0, tu2 = u2 ? (int) u2->type : 0;
            const size_t rbg3 = ggml_row_size(g3->type, H), rbu3 = ggml_row_size(u3->type, H);
            const size_t rbg2 = g2 ? ggml_row_size(g2->type, H) : 0, rbu2 = u2 ? ggml_row_size(u2->type, H) : 0;
            if (!g2 && tg3 == tu3 && tg3 == 47)      k_odce8_t2_moe_gate_up_wmma_i8<47><<<grid, 128, 0, stream>>>(pg3, pu3, nullptr, nullptr, tg3, tu3, 0, 0, rbg3, rbu3, 0, 0, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), e12, (float *) dst->data, n_hot, H, I, nsb, KT);
            else if (!g2 && tg3 == tu3 && tg3 == 48) k_odce8_t2_moe_gate_up_wmma_i8<48><<<grid, 128, 0, stream>>>(pg3, pu3, nullptr, nullptr, tg3, tu3, 0, 0, rbg3, rbu3, 0, 0, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), e12, (float *) dst->data, n_hot, H, I, nsb, KT);
            else if (!g2 && tg3 == tu3 && tg3 == 49) k_odce8_t2_moe_gate_up_wmma_i8<49><<<grid, 128, 0, stream>>>(pg3, pu3, nullptr, nullptr, tg3, tu3, 0, 0, rbg3, rbu3, 0, 0, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), e12, (float *) dst->data, n_hot, H, I, nsb, KT);
            else if (!g2 && tg3 == tu3 && tg3 == 50) k_odce8_t2_moe_gate_up_wmma_i8<50><<<grid, 128, 0, stream>>>(pg3, pu3, nullptr, nullptr, tg3, tu3, 0, 0, rbg3, rbu3, 0, 0, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), e12, (float *) dst->data, n_hot, H, I, nsb, KT);
            else                                     k_odce8_t2_moe_gate_up_wmma_i8<0> <<<grid, 128, 0, stream>>>(pg3, pu3, pg2, pu2, tg3, tu3, tg2, tu2, rbg3, rbu3, rbg2, rbu2, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), e12, (float *) dst->data, n_hot, H, I, nsb, KT);
        } else {
            dim3 grid((I + 7) / 8, n_total, 2);
            k_odce8_t2_moe_gate_up_grouped<<<grid, 256, 0, stream>>>(
                (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                g2 ? (const uint8_t *) g2->data : nullptr, u2 ? (const uint8_t *) u2->data : nullptr,
                (int) g3->type, (int) u3->type, g2 ? (int) g2->type : 0, u2 ? (int) u2->type : 0,
                ggml_row_size(g3->type, H), ggml_row_size(u3->type, H),
                g2 ? ggml_row_size(g2->type, H) : 0, u2 ? ggml_row_size(u2->type, H) : 0,
                x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(),
                e12, (float *) dst->data, n_hot, H, I, nsb, KT);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool packed = (ids->type == GGML_TYPE_F32);
    const int H = (int) g3->ne[0];
    const int I = (int) g3->ne[1];
    const int n_hot = (int) g3->ne[2];
    const int n_cold = g2 ? (int) g2->ne[2] : 0;
    const int n_total = n_hot + n_cold;
    const int K = packed ? (int) (ids->ne[0] / 2) : (int) ids->ne[0];
    const int T = (int) ids->ne[1];
    const int id_stride = packed ? (2 * K) : K;
    const int id_offset = packed ? K : 0;
    const int n_blk = H / QK_ODCE8;
    const uint64_t * lut2b = g2 ? odce8_get_2b_lut(ctx) : nullptr;
    cudaStream_t stream = ctx.stream();

    const Odce8I8CacheEntry * g_ce = odce8_get_or_build_i8_cache(ctx, g3, true);
    const Odce8I8CacheEntry * u_ce = odce8_get_or_build_i8_cache(ctx, u3, true);
    const int n_cached = (g_ce && u_ce) ? std::min(g_ce->n_cached, u_ce->n_cached) : 0;

    if (T <= 8) {
        dim3 grid((I + 3) / 4, 2 * K, T);
        dim3 block(128, 1, 1);
        if (n_cached > 0) {
            if (g2 != nullptr) {
                k_odce8_moe_gate_up_decode<true, true><<<grid, block, 0, stream>>>(
                    (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                    (const uint8_t *) g2->data, (const uint8_t *) u2->data,
                    g_ce->qs, g_ce->ds, u_ce->qs, u_ce->ds, n_cached,
                    (const float *) x_rot->data, (const int32_t *) ids->data, lut2b, (float *) dst->data,
                    n_hot, n_total, H, I, n_blk, K, T, id_stride, id_offset);
            } else {
                k_odce8_moe_gate_up_decode<false, true><<<grid, block, 0, stream>>>(
                    (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                    nullptr, nullptr,
                    g_ce->qs, g_ce->ds, u_ce->qs, u_ce->ds, n_cached,
                    (const float *) x_rot->data, (const int32_t *) ids->data, nullptr, (float *) dst->data,
                    n_hot, n_total, H, I, n_blk, K, T, id_stride, id_offset);
            }
        } else {
            if (g2 != nullptr) {
                k_odce8_moe_gate_up_decode<true, false><<<grid, block, 0, stream>>>(
                    (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                    (const uint8_t *) g2->data, (const uint8_t *) u2->data,
                    nullptr, nullptr, nullptr, nullptr, 0,
                    (const float *) x_rot->data, (const int32_t *) ids->data, lut2b, (float *) dst->data,
                    n_hot, n_total, H, I, n_blk, K, T, id_stride, id_offset);
            } else {
                k_odce8_moe_gate_up_decode<false, false><<<grid, block, 0, stream>>>(
                    (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                    nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, 0,
                    (const float *) x_rot->data, (const int32_t *) ids->data, nullptr, (float *) dst->data,
                    n_hot, n_total, H, I, n_blk, K, T, id_stride, id_offset);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Regime 2: 100% GPU-side zero-sync 2-launch grouped-expert tiled kernel!
    const int64_t KT = (int64_t) K * T;
    ggml_cuda_pool_alloc<int32_t> exp_offsets(ctx.pool(), (size_t) (n_total + 1));
    ggml_cuda_pool_alloc<int32_t> b_tok(ctx.pool(), (size_t) KT);
    ggml_cuda_pool_alloc<int32_t> b_slot(ctx.pool(), (size_t) KT);

    GGML_ASSERT(n_total <= 256);
    k_odce8_bucket_experts<<<1, 256, 0, stream>>>(
        (const int32_t *) ids->data, nullptr,
        exp_offsets.get(), nullptr, b_tok.get(), b_slot.get(), nullptr,
        n_total, K, T, id_stride, id_offset, 0, 0);

    if (odce8_has_amd_wmma_dev(ctx)) {
        dim3 grid((I + 63) / 64, n_total, 2);
        dim3 block(128, 1, 1);
        if (odce8_use_wmma_i8()) {
            ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * H);
            ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_blk);
            dim3 qgrid(n_blk, T, 1);
            k_odce8_quant_x_i8<<<qgrid, 128, 0, stream>>>(
                (const float *) x_rot->data, x_q.get(), x_sc.get(), n_blk, T);
            if (n_cached > 0) {
                k_odce8_moe_gate_up_wmma_i8<true><<<grid, block, 0, stream>>>(
                    (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                    g2 ? (const uint8_t *) g2->data : nullptr, u2 ? (const uint8_t *) u2->data : nullptr,
                    g_ce->qs, g_ce->ds, u_ce->qs, u_ce->ds, n_cached,
                    x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), lut2b,
                    (float *) dst->data, n_hot, n_total, H, I, n_blk, KT);
            } else {
                k_odce8_moe_gate_up_wmma_i8<false><<<grid, block, 0, stream>>>(
                    (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                    g2 ? (const uint8_t *) g2->data : nullptr, u2 ? (const uint8_t *) u2->data : nullptr,
                    nullptr, nullptr, nullptr, nullptr, 0,
                    x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), lut2b,
                    (float *) dst->data, n_hot, n_total, H, I, n_blk, KT);
            }
        } else {
            k_odce8_moe_gate_up_wmma<<<grid, block, 0, stream>>>(
                (const uint8_t *) g3->data, (const uint8_t *) u3->data,
                g2 ? (const uint8_t *) g2->data : nullptr, u2 ? (const uint8_t *) u2->data : nullptr,
                (const float *) x_rot->data, exp_offsets.get(), b_tok.get(), b_slot.get(), lut2b,
                (float *) dst->data, n_hot, n_total, H, I, n_blk, KT);
        }
    } else {
        dim3 grid((I + 3) / 4, n_total, 2);
        dim3 block(128, 1, 1);
        k_odce8_moe_gate_up_grouped<<<grid, block, 0, stream>>>(
            (const uint8_t *) g3->data, (const uint8_t *) u3->data,
            g2 ? (const uint8_t *) g2->data : nullptr, u2 ? (const uint8_t *) u2->data : nullptr,
            (const float *) x_rot->data, exp_offsets.get(), b_tok.get(), b_slot.get(), lut2b,
            (float *) dst->data, n_hot, n_total, H, I, n_blk, KT);
    }
    CUDA_CHECK(cudaGetLastError());
}



// =========================================================================
// Kernel 6: Fused Top-K MoE Down + Weighted Accum (Regime 1 decode: T <= 8)
// Grid: ((H + 3) / 4, 1, T), Block: (128, 1, 1) -> 4 warps = 4 rows/blk
// =========================================================================

template <bool HAS_2B, bool HAS_CACHE>
static __global__ void __launch_bounds__(128) k_odce8_moe_down_accum_decode(
        const uint8_t   * __restrict__ d3,
        const uint8_t   * __restrict__ d2,
        const int8_t    * __restrict__ d_cqs,
        const ggml_half * __restrict__ d_cds,
        int n_cached,
        const float     * __restrict__ act_rot,
        const int32_t   * __restrict__ ids,
        const float     * __restrict__ weights,
        const uint64_t  * __restrict__ lut2b,
        float           * __restrict__ out,
        int n_hot, int n_total, int H, int I, int n_blk, int K,
        int id_stride, int id_offset, int wt_stride, int wt_offset) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int t       = blockIdx.z;
    if (row >= H) return;

    // Read act_rot directly via float4 from L1/L2 cache (zero LDS, zero barrier!)
    const float4 * at4 = (const float4 *) (act_rot + (size_t) t * K * I);
    const int I4 = I >> 2;
    float total_acc = 0.0f;

    for (int k = 0; k < K; ++k) {
        const int32_t e = ids[(size_t) t * id_stride + id_offset + k];
        if (e < 0 || e >= n_total) continue;
        const float wk = weights[(size_t) t * wt_stride + wt_offset + k];
        const float4 * ak4 = at4 + k * I4;
        float e_acc = 0.0f;
        if constexpr (HAS_CACHE) {
            if (e < n_cached) {
                const int8_t    * wrow = d_cqs + ((size_t) e * H + row) * I;
                const ggml_half * drow = d_cds + ((size_t) e * H + row) * n_blk;
                for (int b = 0; b < n_blk; ++b) {
                    const float dd = 0.5f * __half2float(drow[b]);
                    const int x_base4 = b * 128 + lane * 4;
                    e_acc += odce8_dot16_i8(
                        wrow + b * 512 + lane * 16,
                        ak4[x_base4 + 0], ak4[x_base4 + 1], ak4[x_base4 + 2], ak4[x_base4 + 3]) * dd;
                }
                total_acc += e_acc * wk;
                continue;
            }
        }
        const bool is_2b = HAS_2B && (e >= n_hot);
        const int slot = HAS_2B ? (is_2b ? (e - n_hot) : e) : e;
        const size_t blk_sz = is_2b ? sizeof(block_odce8_2b) : sizeof(block_odce8_3b);
        const uint8_t * dp = (is_2b ? d2 : d3) + ((size_t) slot * H + row) * n_blk * blk_sz;

        for (int b = 0; b < n_blk; ++b) {
            const uint8_t * bp = dp + (size_t) b * blk_sz;
            const float dd = is_2b ? (0.5f * __half2float(*(const ggml_half *) bp))
                                   : __half2float(*(const ggml_half *) bp);
            const uint8_t * qs = bp + 2;
            const int x_base4 = b * 128 + lane * 4;
            const float4 x0 = ak4[x_base4 + 0];
            const float4 x1 = ak4[x_base4 + 1];
            const float4 x2 = ak4[x_base4 + 2];
            const float4 x3 = ak4[x_base4 + 3];
            float b_acc;
            if constexpr (HAS_2B) {
                if (is_2b) {
                    const uint16_t * qs16 = (const uint16_t *) qs + 2 * lane;
                    b_acc = odce8_dot8_2b_lut(qs16[0], lut2b, x0, x1)
                          + odce8_dot8_2b_lut(qs16[1], lut2b, x2, x3);
                } else {
                    uint32_t bits0, bits1;
                    odce8_load_3b_pair(qs, lane, bits0, bits1);
                    b_acc = odce8_dot8_3b_fast(bits0, x0, x1)
                          + odce8_dot8_3b_fast(bits1, x2, x3);
                }
            } else {
                uint32_t bits0, bits1;
                odce8_load_3b_pair(qs, lane, bits0, bits1);
                b_acc = odce8_dot8_3b_fast(bits0, x0, x1)
                      + odce8_dot8_3b_fast(bits1, x2, x3);
            }
            e_acc += b_acc * dd;
        }
        total_acc += e_acc * wk;
    }

    total_acc = odce8_warp_sum(total_acc);
    if (lane == 0) {
        out[(size_t) t * H + row] = total_acc;
    }
}

void ggml_cuda_op_odce8_moe_down_accum(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    odce8_log_device_once(ctx);
    const ggml_tensor * d3      = dst->src[0];
    const ggml_tensor * act_rot = dst->src[1];
    const ggml_tensor * ids     = dst->src[2];
    const ggml_tensor * weights = dst->src[3];
    const ggml_tensor * d2      = dst->src[4];
    if ((d3->type == GGML_TYPE_ODCE8_QTIP25 || (d2 && d2->type == GGML_TYPE_ODCE8_QTIP25)) &&
        !odce8_stream_is_capturing(ctx.stream())) {
        odce8_ensure_qtip_pair_luts(ctx.device, ctx.stream());
    }

    const bool any_t2 = odce8_is_tier2_type(d3->type) || (d2 && odce8_is_tier2_type(d2->type));
    const bool all_t2 = odce8_is_tier2_type(d3->type) && (!d2 || odce8_is_tier2_type(d2->type));
    if (any_t2 && !all_t2) {
        GGML_ABORT("ODCE8 MoE down_accum cannot mix legacy (44/45) and Tier 2 (47/48/49) expert weight types");
    }
    if (all_t2) {
        const bool packed = (ids->type == GGML_TYPE_F32);
        const int I = (int) d3->ne[0], H = (int) d3->ne[1], n_hot = (int) d3->ne[2];
        const int n_cold = d2 ? (int) d2->ne[2] : 0;
        const int n_total = n_hot + n_cold;
        const int K = packed ? (int) (ids->ne[0] / 2) : (int) ids->ne[0];
        const int T = (int) ids->ne[1];
        const int id_stride = packed ? (2 * K) : K, id_offset = packed ? K : 0;
        const int wt_stride = packed ? (2 * K) : K, wt_offset = 0;
        const bool need_e12 = (d3->type == GGML_TYPE_ODCE8_E8P12 || (d2 && d2->type == GGML_TYPE_ODCE8_E8P12));
        const uint32_t * e12 = need_e12 ? odce8_get_e8p12_tab(ctx) : nullptr;
        cudaStream_t stream = ctx.stream();
        if (T <= 8) {
            if (odce8_t2_use_q8()) {
                const int64_t KT = (int64_t) K * T;
                const int nsb = I / QK_ODCE8_SB;
                const int n_grp = nsb * 4;
                ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) KT * I);
                ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) KT * n_grp);
                dim3 qgrid(nsb, (int) KT, 1);
                k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) act_rot->data, x_q.get(), x_sc.get(), n_grp, (int) KT);
                dim3 grid((H + 3) / 4, T, 1);
                const int td3 = (int) d3->type, td2 = d2 ? (int) d2->type : 0;
                const uint8_t * pd3 = (const uint8_t *) d3->data;
                const uint8_t * pd2 = d2 ? (const uint8_t *) d2->data : nullptr;
                bool dispatched = false;
                if (!d2) {
                    dispatched = true;
                    if (td3 == 47)      k_odce8_t2_moe_down_q8_t<47, 0><<<grid, 128, 0, stream>>>(pd3, nullptr, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset);
                    else if (td3 == 48) k_odce8_t2_moe_down_q8_t<48, 0><<<grid, 128, 0, stream>>>(pd3, nullptr, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset);
                    else if (td3 == 49) k_odce8_t2_moe_down_q8_t<49, 0><<<grid, 128, 0, stream>>>(pd3, nullptr, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset);
                    else if (td3 == 50) k_odce8_t2_moe_down_q8_t<50, 0><<<grid, 128, 0, stream>>>(pd3, nullptr, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset);
                    else dispatched = false;
                } else {
                    const int pair = td3 * 100 + td2;
                    dispatched = true;
                    switch (pair) {
                        case 4947: k_odce8_t2_moe_down_q8_t<49, 47><<<grid, 128, 0, stream>>>(pd3, pd2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset); break;
                        case 4847: k_odce8_t2_moe_down_q8_t<48, 47><<<grid, 128, 0, stream>>>(pd3, pd2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset); break;
                        case 4948: k_odce8_t2_moe_down_q8_t<49, 48><<<grid, 128, 0, stream>>>(pd3, pd2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset); break;
                        case 4749: k_odce8_t2_moe_down_q8_t<47, 49><<<grid, 128, 0, stream>>>(pd3, pd2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset); break;
                        case 4748: k_odce8_t2_moe_down_q8_t<47, 48><<<grid, 128, 0, stream>>>(pd3, pd2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset); break;
                        case 4849: k_odce8_t2_moe_down_q8_t<48, 49><<<grid, 128, 0, stream>>>(pd3, pd2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset); break;
                        case 5047: k_odce8_t2_moe_down_q8_t<50, 47><<<grid, 128, 0, stream>>>(pd3, pd2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset); break;
                        case 4750: k_odce8_t2_moe_down_q8_t<47, 50><<<grid, 128, 0, stream>>>(pd3, pd2, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data, e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset); break;
                        default: dispatched = false; break;
                    }
                }
                if (!dispatched) {
                    k_odce8_t2_moe_down_accum_decode_q8<<<grid, 128, 0, stream>>>(
                        pd3, pd2, td3, td2,
                        ggml_row_size(d3->type, I), d2 ? ggml_row_size(d2->type, I) : 0,
                        (const float *) act_rot->data, x_q.get(), x_sc.get(), (const int32_t *) ids->data, (const float *) weights->data,
                        e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset);
                }
            } else {
                dim3 grid((H + 3) / 4, T, 1);
                k_odce8_t2_moe_down_accum<<<grid, 128, 0, stream>>>(
                    (const uint8_t *) d3->data, d2 ? (const uint8_t *) d2->data : nullptr,
                    (int) d3->type, d2 ? (int) d2->type : 0,
                    ggml_row_size(d3->type, I), d2 ? ggml_row_size(d2->type, I) : 0,
                    (const float *) act_rot->data, (const int32_t *) ids->data, (const float *) weights->data,
                    e12, (float *) dst->data, n_hot, H, I, K, id_stride, id_offset, wt_stride, wt_offset);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        // T > 8 grouped prefill (RDNA4 INT8 WMMA or portable Q8 dp4a)
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, (size_t) T * H * sizeof(float), stream));
        const int64_t KT = (int64_t) K * T;
        const int nsb = I / QK_ODCE8_SB;
        const int n_grp = nsb * 4;
        ggml_cuda_pool_alloc<int32_t> exp_offsets(ctx.pool(), (size_t) (n_total + 1));
        ggml_cuda_pool_alloc<int32_t> b_tok(ctx.pool(), (size_t) KT);
        ggml_cuda_pool_alloc<int32_t> b_slot(ctx.pool(), (size_t) KT);
        ggml_cuda_pool_alloc<float>   b_wt(ctx.pool(), (size_t) KT);
        GGML_ASSERT(n_total <= 256);
        k_odce8_bucket_experts<<<1, 256, 0, stream>>>(
            (const int32_t *) ids->data, (const float *) weights->data,
            exp_offsets.get(), nullptr, b_tok.get(), b_slot.get(), b_wt.get(),
            n_total, K, T, id_stride, id_offset, wt_stride, wt_offset);
        ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) KT * I);
        ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) KT * n_grp);
        dim3 qgrid(nsb, (int) KT, 1);
        k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) act_rot->data, x_q.get(), x_sc.get(), n_grp, (int) KT);
        if (odce8_has_amd_wmma_dev(ctx) && odce8_use_wmma_i8()) {
            dim3 grid((H + 63) / 64, n_total, 1);
            const uint8_t * pd3 = (const uint8_t *) d3->data;
            const uint8_t * pd2 = d2 ? (const uint8_t *) d2->data : nullptr;
            const int td3 = (int) d3->type, td2 = d2 ? (int) d2->type : 0;
            const size_t rbd3 = ggml_row_size(d3->type, I), rbd2 = d2 ? ggml_row_size(d2->type, I) : 0;
            if (!d2 && td3 == 47)      k_odce8_t2_moe_down_wmma_i8<47><<<grid, 128, 0, stream>>>(pd3, nullptr, td3, 0, rbd3, 0, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(), e12, (float *) dst->data, n_hot, H, I, nsb);
            else if (!d2 && td3 == 48) k_odce8_t2_moe_down_wmma_i8<48><<<grid, 128, 0, stream>>>(pd3, nullptr, td3, 0, rbd3, 0, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(), e12, (float *) dst->data, n_hot, H, I, nsb);
            else if (!d2 && td3 == 49) k_odce8_t2_moe_down_wmma_i8<49><<<grid, 128, 0, stream>>>(pd3, nullptr, td3, 0, rbd3, 0, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(), e12, (float *) dst->data, n_hot, H, I, nsb);
            else if (!d2 && td3 == 50) k_odce8_t2_moe_down_wmma_i8<50><<<grid, 128, 0, stream>>>(pd3, nullptr, td3, 0, rbd3, 0, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(), e12, (float *) dst->data, n_hot, H, I, nsb);
            else                       k_odce8_t2_moe_down_wmma_i8<0> <<<grid, 128, 0, stream>>>(pd3, pd2, td3, td2, rbd3, rbd2, x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(), e12, (float *) dst->data, n_hot, H, I, nsb);
        } else {
            dim3 grid((H + 7) / 8, n_total, 1);
            k_odce8_t2_moe_down_grouped<<<grid, 256, 0, stream>>>(
                (const uint8_t *) d3->data, d2 ? (const uint8_t *) d2->data : nullptr,
                (int) d3->type, d2 ? (int) d2->type : 0,
                ggml_row_size(d3->type, I), d2 ? ggml_row_size(d2->type, I) : 0,
                x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(),
                e12, (float *) dst->data, n_hot, H, I, nsb);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool packed = (ids->type == GGML_TYPE_F32);
    const int I = (int) d3->ne[0];
    const int H = (int) d3->ne[1];
    const int n_hot = (int) d3->ne[2];
    const int n_cold = d2 ? (int) d2->ne[2] : 0;
    const int n_total = n_hot + n_cold;
    const int K = packed ? (int) (ids->ne[0] / 2) : (int) ids->ne[0];
    const int T = (int) ids->ne[1];
    const int id_stride = packed ? (2 * K) : K;
    const int id_offset = packed ? K : 0;
    const int wt_stride = packed ? (2 * K) : K;
    const int wt_offset = 0;
    const int n_blk = I / QK_ODCE8;
    const uint64_t * lut2b = d2 ? odce8_get_2b_lut(ctx) : nullptr;
    const Odce8I8CacheEntry * d_ce = odce8_get_or_build_i8_cache(ctx, d3, true);
    const int n_cached = d_ce ? d_ce->n_cached : 0;
    cudaStream_t stream = ctx.stream();

    if (T <= 8 && K * I <= 12288) {
        dim3 grid((H + 3) / 4, 1, T);
        dim3 block(128, 1, 1);
        if (n_cached > 0) {
            if (d2 != nullptr) {
                k_odce8_moe_down_accum_decode<true, true><<<grid, block, 0, stream>>>(
                    (const uint8_t *) d3->data, (const uint8_t *) d2->data,
                    d_ce->qs, d_ce->ds, n_cached,
                    (const float *) act_rot->data, (const int32_t *) ids->data, (const float *) weights->data,
                    lut2b, (float *) dst->data, n_hot, n_total, H, I, n_blk, K,
                    id_stride, id_offset, wt_stride, wt_offset);
            } else {
                k_odce8_moe_down_accum_decode<false, true><<<grid, block, 0, stream>>>(
                    (const uint8_t *) d3->data, nullptr,
                    d_ce->qs, d_ce->ds, n_cached,
                    (const float *) act_rot->data, (const int32_t *) ids->data, (const float *) weights->data,
                    nullptr, (float *) dst->data, n_hot, n_total, H, I, n_blk, K,
                    id_stride, id_offset, wt_stride, wt_offset);
            }
        } else {
            if (d2 != nullptr) {
                k_odce8_moe_down_accum_decode<true, false><<<grid, block, 0, stream>>>(
                    (const uint8_t *) d3->data, (const uint8_t *) d2->data,
                    nullptr, nullptr, 0,
                    (const float *) act_rot->data, (const int32_t *) ids->data, (const float *) weights->data,
                    lut2b, (float *) dst->data, n_hot, n_total, H, I, n_blk, K,
                    id_stride, id_offset, wt_stride, wt_offset);
            } else {
                k_odce8_moe_down_accum_decode<false, false><<<grid, block, 0, stream>>>(
                    (const uint8_t *) d3->data, nullptr,
                    nullptr, nullptr, 0,
                    (const float *) act_rot->data, (const int32_t *) ids->data, (const float *) weights->data,
                    nullptr, (float *) dst->data, n_hot, n_total, H, I, n_blk, K,
                    id_stride, id_offset, wt_stride, wt_offset);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Regime 2: 100% GPU-side zero-sync 2-launch grouped-expert tiled kernel!
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, (size_t) T * H * sizeof(float), stream));
    const int64_t KT = (int64_t) K * T;
    ggml_cuda_pool_alloc<int32_t> exp_offsets(ctx.pool(), (size_t) (n_total + 1));
    ggml_cuda_pool_alloc<int32_t> b_tok(ctx.pool(), (size_t) KT);
    ggml_cuda_pool_alloc<int32_t> b_slot(ctx.pool(), (size_t) KT);
    ggml_cuda_pool_alloc<float>   b_wt(ctx.pool(), (size_t) KT);

    GGML_ASSERT(n_total <= 256);
    k_odce8_bucket_experts<<<1, 256, 0, stream>>>(
        (const int32_t *) ids->data, (const float *) weights->data,
        exp_offsets.get(), nullptr, b_tok.get(), b_slot.get(), b_wt.get(),
        n_total, K, T, id_stride, id_offset, wt_stride, wt_offset);

    if (odce8_has_amd_wmma_dev(ctx)) {
        dim3 grid((H + 63) / 64, n_total, 1);
        dim3 block(128, 1, 1);
        if (odce8_use_wmma_i8()) {
            ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) KT * I);
            ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) KT * n_blk);
            dim3 qgrid(n_blk, (int) KT, 1);
            k_odce8_quant_x_i8<<<qgrid, 128, 0, stream>>>(
                (const float *) act_rot->data, x_q.get(), x_sc.get(), n_blk, (int) KT);
            if (n_cached > 0) {
                k_odce8_moe_down_wmma_i8<true><<<grid, block, 0, stream>>>(
                    (const uint8_t *) d3->data, d2 ? (const uint8_t *) d2->data : nullptr,
                    d_ce->qs, d_ce->ds, n_cached,
                    x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(),
                    lut2b, (float *) dst->data, n_hot, n_total, H, I, n_blk);
            } else {
                k_odce8_moe_down_wmma_i8<false><<<grid, block, 0, stream>>>(
                    (const uint8_t *) d3->data, d2 ? (const uint8_t *) d2->data : nullptr,
                    nullptr, nullptr, 0,
                    x_q.get(), x_sc.get(), exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(),
                    lut2b, (float *) dst->data, n_hot, n_total, H, I, n_blk);
            }
        } else {
            k_odce8_moe_down_wmma<<<grid, block, 0, stream>>>(
                (const uint8_t *) d3->data, d2 ? (const uint8_t *) d2->data : nullptr,
                (const float *) act_rot->data, exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(),
                lut2b, (float *) dst->data, n_hot, n_total, H, I, n_blk);
        }
    } else {
        dim3 grid((H + 3) / 4, n_total, 1);
        dim3 block(128, 1, 1);
        k_odce8_moe_down_grouped<<<grid, block, 0, stream>>>(
            (const uint8_t *) d3->data, d2 ? (const uint8_t *) d2->data : nullptr,
            (const float *) act_rot->data, exp_offsets.get(), b_tok.get(), b_slot.get(), b_wt.get(),
            lut2b, (float *) dst->data, n_hot, n_total, H, I, n_blk);
    }
    CUDA_CHECK(cudaGetLastError());
}

// =========================================================================
// S-004: 3-Slice Tiered Q4_G64 lm_head (hot Q8_0 | cold Q4_G64 | tail Q8_0)
// S-005: Q4_G64 MTP Draft Head (reuses cold Q4_G64 slice when active)
// Note: block_q8_0 is 34 bytes (only 2-byte aligned!) — always load via uint16_t pairs.
// =========================================================================

static __device__ __forceinline__ uint32_t odce8_ld_u32_align2(const uint8_t * p) {
    const uint16_t lo = *reinterpret_cast<const uint16_t *>(p);
    const uint16_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

static __global__ void __launch_bounds__(128) k_odce8_q8_0_to_q4g64(
        const uint8_t * __restrict__ src_q8,
        int row_start, int n_rows, int nsb,
        uint32_t * __restrict__ q4_out,
        half     * __restrict__ sc_out) {
    const size_t sb_idx = (size_t) blockIdx.x * 4u + (size_t) (threadIdx.x >> 5);
    const size_t total_sb = (size_t) n_rows * (size_t) nsb;
    if (sb_idx >= total_sb) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;           // 0..3 (64-element group)
    const int sub = lane & 7;          // 0..7 (8 weights per lane)
    const int b32 = (g * 2) + (sub >> 2); // 0..7 (32-element block_q8_0 within 256-elem sb)
    const int off_in_b = (sub & 3) * 8;
    const size_t src_blk_idx = ((size_t) row_start * (size_t) nsb + sb_idx) * 8u + (size_t) b32;
    const uint8_t * blk = src_q8 + src_blk_idx * 34u;
    const uint16_t dh = *reinterpret_cast<const uint16_t *>(blk);
    const float d_q8 = __half2float(__ushort_as_half(dh));

    float vf[8];
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = d_q8 * (float) (int8_t) blk[2 + off_in_b + j];
        vf[j] = v;
        const float av = fabsf(v);
        if (av > am) am = av;
    }
    am = fmaxf(am, odce8_shfl_xor(am, 1));
    am = fmaxf(am, odce8_shfl_xor(am, 2));
    am = fmaxf(am, odce8_shfl_xor(am, 4));
    const float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
    uint32_t pack = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int qa = max(-7, min(7, __float2int_rn(vf[j] * inv)));
        const int qb = max(-7, min(7, __float2int_rn(vf[4 + j] * inv)));
        pack |= ((uint32_t) (qa + 8) | ((uint32_t) (qb + 8) << 4)) << (8 * j);
    }
    q4_out[sb_idx * 32u + (size_t) lane] = pack;
    if (sub == 0) {
        sc_out[sb_idx * 4u + (size_t) g] = __float2half(am * (1.0f / 7.0f));
    }
}

template <int WPR, int NT>
static __global__ void __launch_bounds__(128) k_odce8_q4g64_dp4a_rb4(
        const uint32_t * __restrict__ q4,
        const half     * __restrict__ sc,
        int rows, int K,
        const int8_t   * __restrict__ x_q,
        const float    * __restrict__ x_sc,
        float          * __restrict__ out,
        int out_stride, int row_offset) {
    constexpr int RB = 4, RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp / WPR;
    const int part = warp % WPR;
    const int row0 = (blockIdx.x * RPB + row_in_blk) * RB;
    const int nsb = K >> 8;
    const int n_grp = K >> 6;
    const int g = lane >> 3;
    const int idx0 = lane * 8;

    float acc[RB][NT];
    #pragma unroll
    for (int r = 0; r < RB; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;

    if (row0 < rows) {
        #pragma unroll 2
        for (int sb = part; sb < nsb; sb += WPR) {
            uint32_t pk[RB];
            float eff[RB];
            #pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                eff[r] = __half2float(sc[(size_t) rr * n_grp + (size_t) (sb * 4 + g)]);
                pk[r] = q4[(size_t) rr * (K >> 3) + (size_t) (sb * 32 + lane)];
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int2 xq = *reinterpret_cast<const int2 *>(x_q + (size_t) t * K + sb * 256 + idx0);
                const float xs = x_sc[(size_t) t * n_grp + sb * 4 + g];
                #pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const uint32_t w0 = ((pk[r] & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    const uint32_t w1 = (((pk[r] >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                    int isum = odce8_dp4a((int) w0, xq.x, 0);
                    isum = odce8_dp4a((int) w1, xq.y, isum);
                    acc[r][t] = fmaf(eff[r] * xs, (float) isum, acc[r][t]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RB; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = odce8_warp_sum(acc[r][t]);

    if constexpr (WPR == 1) {
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < RB; ++r) {
                if (row0 + r < rows) {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) out[(size_t) t * out_stride + row_offset + row0 + r] = acc[r][t];
                }
            }
        }
    } else {
        __shared__ float ps[4][RB][NT];
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < RB; ++r)
                #pragma unroll
                for (int t = 0; t < NT; ++t) ps[warp][r][t] = acc[r][t];
        }
        __syncthreads();
        if (lane == 0 && part == 0 && row0 < rows) {
            #pragma unroll
            for (int r = 0; r < RB; ++r) {
                if (row0 + r < rows) {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        float v = ps[warp][r][t];
                        #pragma unroll
                        for (int p = 1; p < WPR; ++p) v += ps[warp + p][r][t];
                        out[(size_t) t * out_stride + row_offset + row0 + r] = v;
                    }
                }
            }
        }
    }
}

template <int WPR, int NT>
static __global__ void __launch_bounds__(128) k_odce8_q8_0_dp4a_rb4(
        const uint8_t * __restrict__ src_q8,
        int row_start, int rows, int K,
        const int8_t  * __restrict__ x_q,
        const float   * __restrict__ x_sc,
        float         * __restrict__ out,
        int out_stride, int row_offset) {
    constexpr int RB = 4, RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_blk = warp / WPR;
    const int part = warp % WPR;
    const int row0 = (blockIdx.x * RPB + row_in_blk) * RB;
    const int nsb = K >> 8;
    const int n_blk32 = K >> 5;
    const int n_grp = K >> 6;
    const int g = lane >> 3;
    const int b32_off = (g * 2) + ((lane & 7) >> 2);
    const int off_in_b = (lane & 3) * 8;
    const int idx0 = lane * 8;
    const size_t row_bytes = (size_t) n_blk32 * 34u;

    float acc[RB][NT];
    #pragma unroll
    for (int r = 0; r < RB; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;

    if (row0 < rows) {
        #pragma unroll 2
        for (int sb = part; sb < nsb; sb += WPR) {
            uint32_t w0[RB], w1[RB];
            float d[RB];
            #pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                const uint8_t * blk = src_q8 + (size_t) (row_start + rr) * row_bytes + (size_t) (sb * 8 + b32_off) * 34u;
                const uint16_t dh = *reinterpret_cast<const uint16_t *>(blk);
                d[r] = __half2float(__ushort_as_half(dh));
                w0[r] = odce8_ld_u32_align2(blk + 2 + off_in_b);
                w1[r] = odce8_ld_u32_align2(blk + 2 + off_in_b + 4);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int2 xq = *reinterpret_cast<const int2 *>(x_q + (size_t) t * K + sb * 256 + idx0);
                const float xs = x_sc[(size_t) t * n_grp + sb * 4 + g];
                #pragma unroll
                for (int r = 0; r < RB; ++r) {
                    int isum = odce8_dp4a((int) w0[r], xq.x, 0);
                    isum = odce8_dp4a((int) w1[r], xq.y, isum);
                    acc[r][t] = fmaf(d[r] * xs, (float) isum, acc[r][t]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RB; ++r)
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = odce8_warp_sum(acc[r][t]);

    if constexpr (WPR == 1) {
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < RB; ++r) {
                if (row0 + r < rows) {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) out[(size_t) t * out_stride + row_offset + row0 + r] = acc[r][t];
                }
            }
        }
    } else {
        __shared__ float ps[4][RB][NT];
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < RB; ++r)
                #pragma unroll
                for (int t = 0; t < NT; ++t) ps[warp][r][t] = acc[r][t];
        }
        __syncthreads();
        if (lane == 0 && part == 0 && row0 < rows) {
            #pragma unroll
            for (int r = 0; r < RB; ++r) {
                if (row0 + r < rows) {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        float v = ps[warp][r][t];
                        #pragma unroll
                        for (int p = 1; p < WPR; ++p) v += ps[warp + p][r][t];
                        out[(size_t) t * out_stride + row_offset + row0 + r] = v;
                    }
                }
            }
        }
    }
}

template <int NT>
static inline void odce8_launch_q4g64_nt(
        const uint32_t * q4, const half * sc, int rows, int K,
        const int8_t * x_q, const float * x_sc,
        float * out, int out_stride, int row_offset, cudaStream_t s) {
    if ((K >> 8) >= 4) {
        k_odce8_q4g64_dp4a_rb4<2, NT><<<(rows + 7) / 8, 128, 0, s>>>(q4, sc, rows, K, x_q, x_sc, out, out_stride, row_offset);
    } else {
        k_odce8_q4g64_dp4a_rb4<1, NT><<<(rows + 15) / 16, 128, 0, s>>>(q4, sc, rows, K, x_q, x_sc, out, out_stride, row_offset);
    }
}

static inline void odce8_launch_q4g64_rb4(
        const uint32_t * q4, const half * sc, int rows, int K,
        const int8_t * x_q, const float * x_sc,
        float * out, int out_stride, int row_offset, int T, cudaStream_t s) {
    if (rows <= 0 || T <= 0) return;
    const int n_grp = K >> 6;
    for (int t0 = 0; t0 < T; ) {
        const int nt = std::min(4, T - t0);
        const int8_t * xqt = x_q + (size_t) t0 * K;
        const float  * xst = x_sc + (size_t) t0 * n_grp;
        float        * ot  = out + (size_t) t0 * out_stride;
        switch (nt) {
            case 1: odce8_launch_q4g64_nt<1>(q4, sc, rows, K, xqt, xst, ot, out_stride, row_offset, s); break;
            case 2: odce8_launch_q4g64_nt<2>(q4, sc, rows, K, xqt, xst, ot, out_stride, row_offset, s); break;
            case 3: odce8_launch_q4g64_nt<3>(q4, sc, rows, K, xqt, xst, ot, out_stride, row_offset, s); break;
            default: odce8_launch_q4g64_nt<4>(q4, sc, rows, K, xqt, xst, ot, out_stride, row_offset, s); break;
        }
        t0 += nt;
    }
}

template <int NT>
static inline void odce8_launch_q8_0_nt(
        const uint8_t * src_q8, int row_start, int rows, int K,
        const int8_t * x_q, const float * x_sc,
        float * out, int out_stride, int row_offset, cudaStream_t s) {
    if ((K >> 8) >= 4) {
        k_odce8_q8_0_dp4a_rb4<2, NT><<<(rows + 7) / 8, 128, 0, s>>>(src_q8, row_start, rows, K, x_q, x_sc, out, out_stride, row_offset);
    } else {
        k_odce8_q8_0_dp4a_rb4<1, NT><<<(rows + 15) / 16, 128, 0, s>>>(src_q8, row_start, rows, K, x_q, x_sc, out, out_stride, row_offset);
    }
}

static inline void odce8_launch_q8_0_rb4(
        const uint8_t * src_q8, int row_start, int rows, int K,
        const int8_t * x_q, const float * x_sc,
        float * out, int out_stride, int row_offset, int T, cudaStream_t s) {
    if (rows <= 0 || T <= 0) return;
    const int n_grp = K >> 6;
    for (int t0 = 0; t0 < T; ) {
        const int nt = std::min(4, T - t0);
        const int8_t * xqt = x_q + (size_t) t0 * K;
        const float  * xst = x_sc + (size_t) t0 * n_grp;
        float        * ot  = out + (size_t) t0 * out_stride;
        switch (nt) {
            case 1: odce8_launch_q8_0_nt<1>(src_q8, row_start, rows, K, xqt, xst, ot, out_stride, row_offset, s); break;
            case 2: odce8_launch_q8_0_nt<2>(src_q8, row_start, rows, K, xqt, xst, ot, out_stride, row_offset, s); break;
            case 3: odce8_launch_q8_0_nt<3>(src_q8, row_start, rows, K, xqt, xst, ot, out_stride, row_offset, s); break;
            default: odce8_launch_q8_0_nt<4>(src_q8, row_start, rows, K, xqt, xst, ot, out_stride, row_offset, s); break;
        }
        t0 += nt;
    }
}

static inline int odce8_tiered_head_hot_rows() {
    static const int val = []() {
        const char * e = std::getenv("ODCE8_TIERED_HEAD");
        if (!e || e[0] == '\0') return 32768;
        int v = std::atoi(e);
        if (v <= 0) return 0;
        return (v == 1) ? 32768 : v;
    }();
    return val;
}

static inline bool odce8_mtp_head_q4_enabled() {
    static const bool val = []() {
        const char * e = std::getenv("ODCE8_MTP_HEAD_Q4");
        return (!e || e[0] != '0');
    }();
    return val;
}

static __global__ void k_odce8_fill_neg_inf(float * __restrict__ dst, int M, int eff, int T) {
    const int rem = M - eff;
    const size_t total = (size_t) T * (size_t) rem;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int t = (int) (idx / (size_t) rem);
        const int r = eff + (int) (idx % (size_t) rem);
        dst[(size_t) t * (size_t) M + (size_t) r] = -INFINITY;
    }
}

static inline int odce8_mtp_vocab_limit() {
    static const int val = []() {
        const char * e = std::getenv("ODCE8_MTP_VOCAB");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return val;
}

bool ggml_cuda_op_odce8_tiered_lm_head(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!src0 || !src1 || !dst || src0->type != GGML_TYPE_Q8_0) return false;
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int T = (int) src1->ne[1];
    if (M < 65536 || (K & 255) != 0 || T <= 0 || T > 8) return false;

    const bool is_mtp = (std::strcmp(src0->name, "mtp_output.weight") == 0);
    const bool is_out = (std::strcmp(src0->name, "output.weight") == 0);
    if (!is_mtp && !is_out) return false;

    const int dev = ctx.device;
    const int nsb = K >> 8;
    const int n_grp = K >> 6;
    cudaStream_t stream = ctx.stream();

    if (is_out) {
        const int hot_req = odce8_tiered_head_hot_rows();
        if (hot_req <= 0) return false;
        const int tail = (M >= 1024) ? 512 : 0;
        const int hot  = std::max(0, std::min(hot_req, M - tail));
        const int cold = M - hot - tail;
        if (cold <= 0) return false;

        Odce8TieredHeadEntry entry;
        {
            std::lock_guard<std::mutex> lock(g_odce8_cache_mtx);
            auto it = g_odce8_tiered_head_cache[dev].find(src0->data);
            if (it != g_odce8_tiered_head_cache[dev].end()) {
                if (it->second.failed || it->second.M != M || it->second.K != K) return false;
                entry = it->second;
            } else {
                if (odce8_stream_is_capturing(stream)) return false;
                const size_t q4_b = (size_t) cold * (size_t) (K >> 3) * sizeof(uint32_t);
                const size_t sc_b = (size_t) cold * (size_t) n_grp * sizeof(half);
                uint32_t * cq = nullptr;
                half     * cs = nullptr;
                if (cudaMalloc(&cq, q4_b) != cudaSuccess || cudaMalloc(&cs, sc_b) != cudaSuccess) {
                    if (cq) (void) cudaFree(cq);
                    if (cs) (void) cudaFree(cs);
                    (void) cudaGetLastError();
                    Odce8TieredHeadEntry fail;
                    fail.failed = true;
                    fail.src_bytes = ggml_nbytes(src0);
                    g_odce8_tiered_head_cache[dev][src0->data] = fail;
                    return false;
                }
                const size_t total_sb = (size_t) cold * (size_t) nsb;
                k_odce8_q8_0_to_q4g64<<<(unsigned) ((total_sb + 3u) / 4u), 128, 0, stream>>>(
                    (const uint8_t *) src0->data, hot, cold, nsb, cq, cs);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(stream));
                entry.cold_q4 = cq;
                entry.cold_sc = cs;
                entry.hot = hot;
                entry.cold = cold;
                entry.tail = tail;
                entry.K = K;
                entry.M = M;
                entry.src_bytes = ggml_nbytes(src0);
                g_odce8_tiered_head_cache[dev][src0->data] = entry;
            }
        }

        ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * K);
        ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_grp);
        dim3 qgrid(nsb, T, 1);
        k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) src1->data, x_q.get(), x_sc.get(), n_grp, T);
        odce8_launch_q8_0_rb4((const uint8_t *) src0->data, 0, entry.hot, K, x_q.get(), x_sc.get(), (float *) dst->data, M, 0, T, stream);
        odce8_launch_q4g64_rb4(entry.cold_q4, entry.cold_sc, entry.cold, K, x_q.get(), x_sc.get(), (float *) dst->data, M, entry.hot, T, stream);
        odce8_launch_q8_0_rb4((const uint8_t *) src0->data, entry.hot + entry.cold, entry.tail, K, x_q.get(), x_sc.get(), (float *) dst->data, M, entry.hot + entry.cold, T, stream);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // S-005: Q4_G64 MTP draft head
    if (!odce8_mtp_head_q4_enabled()) return false;
    const int vlim = odce8_mtp_vocab_limit();
    const int eff = (vlim > 0) ? std::min(vlim, M) : M;

    Odce8MtpHeadQ4Entry entry;
    {
        std::lock_guard<std::mutex> lock(g_odce8_cache_mtx);
        auto it = g_odce8_mtp_head_cache[dev].find(src0->data);
        if (it != g_odce8_mtp_head_cache[dev].end()) {
            if (it->second.failed || it->second.M != M || it->second.K != K || it->second.eff != eff) return false;
            entry = it->second;
        } else {
            if (odce8_stream_is_capturing(stream)) return false;
            auto tit = g_odce8_tiered_head_cache[dev].find(src0->data);
            const bool can_reuse = (tit != g_odce8_tiered_head_cache[dev].end() &&
                                    !tit->second.failed && tit->second.M == M && tit->second.K == K &&
                                    eff == M);
            auto alloc_q4 = [&](int rows, uint32_t *& q4, half *& sc, int row_start) -> bool {
                if (rows <= 0) return true;
                const size_t q4_b = (size_t) rows * (size_t) (K >> 3) * sizeof(uint32_t);
                const size_t sc_b = (size_t) rows * (size_t) n_grp * sizeof(half);
                if (cudaMalloc(&q4, q4_b) != cudaSuccess || cudaMalloc(&sc, sc_b) != cudaSuccess) {
                    if (q4) { (void) cudaFree(q4); q4 = nullptr; }
                    if (sc) { (void) cudaFree(sc); sc = nullptr; }
                    (void) cudaGetLastError();
                    return false;
                }
                const size_t total_sb = (size_t) rows * (size_t) nsb;
                k_odce8_q8_0_to_q4g64<<<(unsigned) ((total_sb + 3u) / 4u), 128, 0, stream>>>(
                    (const uint8_t *) src0->data, row_start, rows, nsb, q4, sc);
                return true;
            };
            bool ok = false;
            if (can_reuse) {
                entry.hot = tit->second.hot;
                entry.cold = tit->second.cold;
                entry.tail = tit->second.tail;
                entry.cold_q4 = tit->second.cold_q4;
                entry.cold_sc = tit->second.cold_sc;
                entry.owns_cold = false;
                ok = alloc_q4(entry.hot, entry.hot_q4, entry.hot_sc, 0) &&
                     alloc_q4(entry.tail, entry.tail_q4, entry.tail_sc, entry.hot + entry.cold);
            } else {
                entry.hot = 0;
                entry.cold = eff;
                entry.tail = 0;
                entry.owns_cold = true;
                ok = alloc_q4(eff, entry.cold_q4, entry.cold_sc, 0);
            }
            if (!ok) {
                if (entry.hot_q4) (void) cudaFree(entry.hot_q4);
                if (entry.hot_sc) (void) cudaFree(entry.hot_sc);
                if (entry.owns_cold && entry.cold_q4) (void) cudaFree(entry.cold_q4);
                if (entry.owns_cold && entry.cold_sc) (void) cudaFree(entry.cold_sc);
                if (entry.tail_q4) (void) cudaFree(entry.tail_q4);
                if (entry.tail_sc) (void) cudaFree(entry.tail_sc);
                Odce8MtpHeadQ4Entry fail;
                fail.failed = true;
                fail.src_bytes = ggml_nbytes(src0);
                g_odce8_mtp_head_cache[dev][src0->data] = fail;
                return false;
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            entry.eff = eff;
            entry.K = K;
            entry.M = M;
            entry.src_bytes = ggml_nbytes(src0);
            g_odce8_mtp_head_cache[dev][src0->data] = entry;
        }
    }

    ggml_cuda_pool_alloc<int8_t> x_q(ctx.pool(), (size_t) T * K);
    ggml_cuda_pool_alloc<float>  x_sc(ctx.pool(), (size_t) T * n_grp);
    dim3 qgrid(nsb, T, 1);
    k_odce8_quant_x_i8_g64<<<qgrid, 128, 0, stream>>>((const float *) src1->data, x_q.get(), x_sc.get(), n_grp, T);
    if (entry.hot > 0)  odce8_launch_q4g64_rb4(entry.hot_q4, entry.hot_sc, entry.hot, K, x_q.get(), x_sc.get(), (float *) dst->data, M, 0, T, stream);
    if (entry.cold > 0) odce8_launch_q4g64_rb4(entry.cold_q4, entry.cold_sc, entry.cold, K, x_q.get(), x_sc.get(), (float *) dst->data, M, entry.hot, T, stream);
    if (entry.tail > 0) odce8_launch_q4g64_rb4(entry.tail_q4, entry.tail_sc, entry.tail, K, x_q.get(), x_sc.get(), (float *) dst->data, M, entry.hot + entry.cold, T, stream);
    if (eff < M) {
        const size_t fill_n = (size_t) T * (size_t) (M - eff);
        k_odce8_fill_neg_inf<<<(unsigned) ((fill_n + 255u) / 256u), 256, 0, stream>>>((float *) dst->data, M, eff, T);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
