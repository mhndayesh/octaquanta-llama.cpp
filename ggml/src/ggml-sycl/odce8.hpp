#pragma once

#include "common.hpp"

bool ggml_sycl_is_odce8_type(ggml_type type);
bool ggml_sycl_odce8_supports_op(const ggml_tensor * op);

void ggml_sycl_op_odce8_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                const ggml_tensor * src1, ggml_tensor * dst);
void ggml_sycl_op_odce8_mul_mat_id(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_odce8_rht(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_odce8_rht_swiglu_rht(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_odce8_moe_gate_up(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_odce8_moe_down_accum(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_odce8_moe_router(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_odce8_rht_inv_add_hsvd(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
