#pragma once

#include "common.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"

void ggml_cuda_dequantize_odce8_3b_f16(const void * vx, half * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_2b_f16(const void * vx, half * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_e8p12_f16(const void * vx, half * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_qtip25_f16(const void * vx, half * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_qtip30_f16(const void * vx, half * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_s4k_f16(const void * vx, half * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_3b_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_2b_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_e8p12_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_qtip25_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_qtip30_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_s4k_bf16(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_3b_f32(const void * vx, float * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_2b_f32(const void * vx, float * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_e8p12_f32(const void * vx, float * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_qtip25_f32(const void * vx, float * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_qtip30_f32(const void * vx, float * y, int64_t k, cudaStream_t stream);
void ggml_cuda_dequantize_odce8_s4k_f32(const void * vx, float * y, int64_t k, cudaStream_t stream);
void ggml_cuda_odce8_invalidate_range(int device, const void * base, size_t size);

void ggml_cuda_op_odce8_mul_mat_vec(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_op_odce8_mul_mat_wmma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_odce8_f16_gemv_tiny(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_odce8_q8_0_gemv_thin_m(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_odce8_q8_0_gemv_thin_k(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_op_odce8_tiered_lm_head(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_odce8_f32_gemv_m1_batched(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_odce8_f32_gemv_small_m(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_op_odce8_f32_gemm_wmma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

bool ggml_cuda_op_odce8_f16_gemm_wmma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_odce8_rht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_odce8_rht_swiglu_rht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_odce8_moe_gate_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_odce8_moe_down_accum(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_odce8_moe_router(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_odce8_rht_inv_add_hsvd(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
