#ifndef OMINIX_AIV_H
#define OMINIX_AIV_H
/* ============================================================================
 * ominix_aiv.h — Pure-C99 ABI for the unified OminiX Ascend C (dav-c220-vec)
 *                AIV kernel suite (28 shared operators).
 *
 * Shared across OminiX-Ascend (C++ multimodal & Rust LLM engines),
 * OminiX-DS4F-Ascend, OminiX-Mistral5-Ascend, and OminiX-GLM53-Ascend.
 *
 * Zero compile-time link dependency on libascendcl.so: the C runtime resolves
 * `aclrtBinaryLoadFromData`, `aclrtBinaryUnLoad`, `aclrtBinaryGetFunction`,
 * and `aclrtLaunchKernelWithHostArgs` via dlsym/dlopen at runtime, OR uses a
 * caller-supplied `ominix_aiv_acl_vtable_t`.
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t ominix_acl_err_t;
typedef void*   ominix_acl_stream_t;
typedef void*   ominix_acl_bin_t;
typedef void*   ominix_acl_func_t;

typedef struct ominix_aiv_handle ominix_aiv_handle_t;

/* Optional caller-supplied AscendCL launch function table (matches CANN 9.3 ABI). */
typedef struct ominix_aiv_acl_vtable {
    ominix_acl_err_t (*set_device)(int32_t dev_id);
    ominix_acl_err_t (*binary_load_from_data)(const void* data, size_t len, const void* opts, ominix_acl_bin_t* bin);
    ominix_acl_err_t (*binary_unload)(ominix_acl_bin_t bin);
    ominix_acl_err_t (*binary_get_function)(ominix_acl_bin_t bin, const char* name, ominix_acl_func_t* func);
    ominix_acl_err_t (*launch_kernel_with_host_args)(
        ominix_acl_func_t func, uint32_t block_dim, ominix_acl_stream_t stream,
        void* cfg, void* host_args, size_t args_size, void* place_holder, size_t ph_num);
} ominix_aiv_acl_vtable_t;

/* ---------------------------------------------------------------------------
 * Flag constants matching the Ascend C kernels
 * --------------------------------------------------------------------------- */

/* ominix_rmsnorm_quant_i8_bf16 */
#define OMINIX_NORM_BF16_ADD_RESIDUAL       ((int64_t)(1LL << 0))
#define OMINIX_NORM_BF16_EMIT_BF16          ((int64_t)(1LL << 1))
#define OMINIX_NORM_BF16_EMIT_I8            ((int64_t)(1LL << 2))
#define OMINIX_NORM_BF16_ROUND_BEFORE_QUANT ((int64_t)(1LL << 3))

/* ominix_rmsnorm_quant_i8_f16 */
#define OMINIX_NORM_F16_ADD_RESIDUAL        ((int64_t)(1LL << 0))
#define OMINIX_NORM_F16_DO_NORM             ((int64_t)(1LL << 1))
#define OMINIX_NORM_F16_EMIT_F16            ((int64_t)(1LL << 2))
#define OMINIX_NORM_F16_EMIT_I8             ((int64_t)(1LL << 3))
#define OMINIX_NORM_F16_ROUND_BEFORE_QUANT  ((int64_t)(1LL << 4))

/* ominix_rmsnorm_adaln_quant_i8_{bf16,f16} */
#define OMINIX_ADALN_DO_GATE_RES            ((int64_t)(1LL << 0))
#define OMINIX_ADALN_EMIT_FLOAT16           ((int64_t)(1LL << 1))
#define OMINIX_ADALN_EMIT_I8                ((int64_t)(1LL << 2))
#define OMINIX_ADALN_NO_ADALN               ((int64_t)(1LL << 3))

/* ominix_swiglu_quant_i8_{bf16,f16} */
#define OMINIX_SWIGLU_EMIT_I8               ((int64_t)(1LL << 0))
#define OMINIX_SWIGLU_EMIT_FLOAT16          ((int64_t)(1LL << 1))
#define OMINIX_SWIGLU_ROUND_BEFORE_QUANT    ((int64_t)(1LL << 2))

/* ominix_bias_gelu_f16 */
#define OMINIX_GELU_ADD_BIAS                ((int64_t)(1LL << 0))
#define OMINIX_GELU_TANH                    ((int64_t)(1LL << 1))
#define OMINIX_GELU_ERF                     ((int64_t)(1LL << 2))

/* ominix_ulysses_unpack_out_i8_q8 */
#define OMINIX_ULYSSES_EMIT_I8              ((int64_t)(1LL << 0))
#define OMINIX_ULYSSES_EMIT_F16             ((int64_t)(1LL << 1))

/* ---------------------------------------------------------------------------
 * Lifecycle & ELF inspection
 * --------------------------------------------------------------------------- */

/* Returns pointer to embedded dav-c220-vec ELF bytes and sets *out_len. */
const uint8_t* ominix_aiv_get_elf_bytes(size_t* out_len);

/* Load the unified ELF onto `dev_id` (< 0 uses current device). Pass NULL vtable for auto dlopen/dlsym. */
ominix_acl_err_t ominix_aiv_load(int32_t dev_id, const ominix_aiv_acl_vtable_t* vtable, ominix_aiv_handle_t** out_handle);

/* Thread-safe process-wide singleton per device (0..15). A negative ID
 * queries aclrtGetDevice in the current process. With a private vtable
 * and no exported aclrtGetDevice, supply an explicit device ID.
 * Returns NULL on failure. A subsequent call can retry. */
ominix_aiv_handle_t* ominix_aiv_get_device_handle(int32_t dev_id, const ominix_aiv_acl_vtable_t* vtable);

/* Unload a handle created by ominix_aiv_load() (do NOT call on ominix_aiv_get_device_handle()). */
void ominix_aiv_unload(ominix_aiv_handle_t* handle);

/* Lookup any exported kernel symbol by name. */
ominix_acl_func_t ominix_aiv_get_function(const ominix_aiv_handle_t* handle, const char* symbol_name);

/* ---------------------------------------------------------------------------
 * Category A: Normalization & Dynamic INT8 Quantization (10 kernels)
 * --------------------------------------------------------------------------- */

ominix_acl_err_t ominix_aiv_rmsnorm_quant_i8_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_in_bf16, void* res_bf16, void* gamma_bf16,
    void* y_bf16_out, void* y_i8_out, void* y_sc_out,
    int32_t T, int32_t D, float eps, int64_t flags);

ominix_acl_err_t ominix_aiv_rmsnorm_quant_i8_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* res_f16, void* gamma_f32,
    void* out_f16, void* out_i8, void* out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags);

ominix_acl_err_t ominix_aiv_dynamic_quant_bf16_i8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* y_i8_out, void* y_sc_f32_out,
    int32_t T, int32_t D);

ominix_acl_err_t ominix_aiv_dynamic_quant_f16_i8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* y_i8_out, void* y_sc_f32_out,
    int32_t T, int32_t D);

ominix_acl_err_t ominix_aiv_layernorm_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* w_bf16, void* b_bf16, void* out_bf16,
    int32_t T, int32_t D, float eps);

ominix_acl_err_t ominix_aiv_gated_rmsnorm_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* gate_bf16, void* weight_bf16, void* out_bf16,
    int32_t T, int32_t H, int32_t gate_stride, int32_t gate_col_off, float eps);

ominix_acl_err_t ominix_aiv_rmsnorm_adaln_quant_i8_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* delta_bf16, void* norm_w_bf16,
    void* shift_bf16, void* scale_bf16, void* gate_bf16,
    void* adaln_idx_i32, void* out_bf16, void* out_i8, void* out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags);

ominix_acl_err_t ominix_aiv_rmsnorm_adaln_quant_i8_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* delta_f16, void* norm_w_f16,
    void* shift_f16, void* scale_f16, void* gate_f16,
    void* adaln_idx_i32, void* out_f16, void* out_i8, void* out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags);

ominix_acl_err_t ominix_aiv_gate_res_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* delta_bf16, void* gate_bf16, void* adaln_idx_i32,
    int32_t T, int32_t D);

ominix_acl_err_t ominix_aiv_gate_res_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* delta_f16, void* gate_f16, void* adaln_idx_i32,
    int32_t T, int32_t D);

/* ---------------------------------------------------------------------------
 * Category B: Fused Activations & Flow-Matching (7 kernels)
 * --------------------------------------------------------------------------- */

ominix_acl_err_t ominix_aiv_swiglu_quant_i8_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* gate_up_bf16, void* y_bf16_out, void* y_i8_out, void* y_sc_f32_out,
    int32_t T, int32_t N, float limit, int64_t flags);

ominix_acl_err_t ominix_aiv_swiglu_quant_i8_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* gate_up_f16, void* y_f16_out, void* y_i8_out, void* y_sc_f32_out,
    int32_t T, int32_t N, int64_t flags);

ominix_acl_err_t ominix_aiv_clamped_relu2_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* out_bf16, int64_t N, float scale);

ominix_acl_err_t ominix_aiv_clamped_relu2_weighted_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* topk_w_f32, void* out_bf16,
    int64_t tok_idx, int32_t K_top, int32_t H_loc, float scale);

ominix_acl_err_t ominix_aiv_bias_gelu_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* bias_f16, int32_t rows, int32_t cols, int64_t flags);

ominix_acl_err_t ominix_aiv_euler_step_f32(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f32, void* v_f32, int64_t N, float coeff_v);

ominix_acl_err_t ominix_aiv_euler_step_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* lat_f32, void* pred_f16, void* lat_f16_out, int64_t N, float dt);

/* ---------------------------------------------------------------------------
 * Category C: Sampling, MoE Routing & Attention Helpers (5 kernels)
 * --------------------------------------------------------------------------- */

ominix_acl_err_t ominix_aiv_cast_f32_argmax_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* logits_bf16, void* logits_f32_out, void* top1_val_out, void* top1_idx_i64_out,
    int32_t T, int32_t V);

ominix_acl_err_t ominix_aiv_gather_rows_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* src_bf16, void* idx_i32, void* dst_bf16,
    int32_t off, int32_t M, int32_t D);

ominix_acl_err_t ominix_aiv_scatter_weighted_add_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* src_bf16, void* idx_i32, void* w_f32, void* dst_bf16,
    int32_t off, int32_t M, int32_t D);

ominix_acl_err_t ominix_aiv_reduce_topk_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* src_bf16, void* slots_i32, void* topk_w_f32, void* out_bf16,
    int32_t T, int32_t K_top, int32_t D);

ominix_acl_err_t ominix_aiv_scale_causal_mask_f32(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* in_bf16, void* pos_i32, void* out_f32,
    int32_t T, int32_t Hq, int32_t N, int32_t p0, float scale);

/* ---------------------------------------------------------------------------
 * Category D: OCP MXFP4 & Linear-Attention/SSM (3 kernels)
 * --------------------------------------------------------------------------- */

ominix_acl_err_t ominix_aiv_causal_conv1d_silu_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* state_in_bf16, void* x_bf16, void* weight_bf16,
    void* out_bf16, void* state_out_bf16,
    int32_t T, int32_t C, int32_t x_stride);

ominix_acl_err_t ominix_aiv_mxfp4_dequant_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* w_u8, void* scale_u8, void* out_bf16,
    int64_t N, int64_t K);

ominix_acl_err_t ominix_aiv_mxfp4_gemv_fused_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* w_u8, void* scale_u8, void* alpha_f32, void* out_bf16,
    int32_t T, int32_t N, int32_t K, int64_t mode, float param);

/* ---------------------------------------------------------------------------
 * Category E: Ulysses Sequence-Parallel INT8 Pack / Unpack (3 kernels)
 * --------------------------------------------------------------------------- */

ominix_acl_err_t ominix_aiv_ulysses_unpack_qkv_i8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* rx_i8, void* q_bnsd_f16, void* k_bnsd_f16, void* v_bnsd_f16,
    int32_t W, int32_t SL, int32_t S_cur, int32_t kv_off, int32_t S_kv_tot, int32_t HL);

ominix_acl_err_t ominix_aiv_ulysses_pack_out_i8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* o_bnsd_f16, void* o_tx_i8,
    int32_t W, int32_t SL, int32_t S_cur, int32_t HL);

ominix_acl_err_t ominix_aiv_ulysses_unpack_out_i8_q8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* o_rx_i8, void* out_f16, void* out_i8, void* out_sc_f32,
    int32_t W, int32_t SL, int32_t HL, int64_t flags);

#ifdef __cplusplus
}
#endif

#endif /* OMINIX_AIV_H */
