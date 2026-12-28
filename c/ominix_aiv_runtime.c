/* ============================================================================
 * ominix_aiv_runtime.c — Lightweight pure-C99 host runtime for the unified
 *                        OminiX Ascend C (dav-c220-vec) AIV kernel ELF.
 * ============================================================================ */

#define _GNU_SOURCE
#include "ominix_aiv.h"
#include "ominix_aiv_elf.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t  type;
    uint32_t value[4];
} ominix_bin_opt_t;

typedef struct {
    ominix_bin_opt_t* options;
    size_t            num_opt;
} ominix_bin_opts_t;

#define OMINIX_BIN_OPT_MAGIC           2
#define OMINIX_MAGIC_ELF_VECTOR_CORE   0x41415246u
#define OMINIX_MAX_DEVICES             16
#define OMINIX_MAX_BLOCKS              48u

struct ominix_aiv_handle {
    int32_t                 dev_id;
    ominix_aiv_acl_vtable_t vt;
    ominix_acl_bin_t        bin;

    /* Category A */
    ominix_acl_func_t fn_rmsnorm_q8_bf16;
    ominix_acl_func_t fn_rmsnorm_q8_f16;
    ominix_acl_func_t fn_dynquant_bf16;
    ominix_acl_func_t fn_dynquant_f16;
    ominix_acl_func_t fn_layernorm_bf16;
    ominix_acl_func_t fn_gated_rmsnorm_bf16;
    ominix_acl_func_t fn_adaln_q8_bf16;
    ominix_acl_func_t fn_adaln_q8_f16;
    ominix_acl_func_t fn_gate_res_bf16;
    ominix_acl_func_t fn_gate_res_f16;
    /* Category B */
    ominix_acl_func_t fn_swiglu_q8_bf16;
    ominix_acl_func_t fn_swiglu_q8_f16;
    ominix_acl_func_t fn_clamped_relu2_bf16;
    ominix_acl_func_t fn_clamped_relu2_w_bf16;
    ominix_acl_func_t fn_bias_gelu_f16;
    ominix_acl_func_t fn_euler_f32;
    ominix_acl_func_t fn_euler_f16;
    /* Category C */
    ominix_acl_func_t fn_cast_f32_argmax_bf16;
    ominix_acl_func_t fn_gather_rows_bf16;
    ominix_acl_func_t fn_scatter_w_add_bf16;
    ominix_acl_func_t fn_reduce_topk_bf16;
    ominix_acl_func_t fn_scale_causal_mask_f32;
    /* Category D */
    ominix_acl_func_t fn_causal_conv1d_silu_bf16;
    ominix_acl_func_t fn_mxfp4_dequant_bf16;
    ominix_acl_func_t fn_mxfp4_gemv_fused_bf16;
    /* Category E */
    ominix_acl_func_t fn_ul_unpack_qkv_i8;
    ominix_acl_func_t fn_ul_pack_out_i8;
    ominix_acl_func_t fn_ul_unpack_out_i8_q8;
};

static inline uint64_t f32_to_u64_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return (uint64_t)u;
}

static inline uint32_t choose_blocks(int64_t work, uint32_t max_b) {
    if (work <= 1) return 1u;
    if (work > (int64_t)max_b) return max_b;
    return (uint32_t)work;
}

static int resolve_default_vtable(ominix_aiv_acl_vtable_t* vt) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static void* dl_handle = NULL;

    pthread_mutex_lock(&mu);
    if (!dl_handle) {
        /* Try RTLD_DEFAULT first (if caller already linked or dlopened libascendcl.so) */
        if (!dlsym(RTLD_DEFAULT, "aclrtBinaryLoadFromData")) {
            dl_handle = dlopen("libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
            if (!dl_handle) {
                dl_handle = dlopen("/usr/local/Ascend/cann-9.3.0/aarch64-linux/lib64/libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
            }
            if (!dl_handle) {
                dl_handle = dlopen("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
            }
        }
    }
    void* scope = dl_handle ? dl_handle : RTLD_DEFAULT;
    vt->set_device                   = (ominix_acl_err_t (*)(int32_t))dlsym(scope, "aclrtSetDevice");
    vt->binary_load_from_data        = (ominix_acl_err_t (*)(const void*, size_t, const void*, ominix_acl_bin_t*))dlsym(scope, "aclrtBinaryLoadFromData");
    vt->binary_unload                = (ominix_acl_err_t (*)(ominix_acl_bin_t))dlsym(scope, "aclrtBinaryUnLoad");
    vt->binary_get_function          = (ominix_acl_err_t (*)(ominix_acl_bin_t, const char*, ominix_acl_func_t*))dlsym(scope, "aclrtBinaryGetFunction");
    vt->launch_kernel_with_host_args = (ominix_acl_err_t (*)(ominix_acl_func_t, uint32_t, ominix_acl_stream_t, void*, void*, size_t, void*, size_t))dlsym(scope, "aclrtLaunchKernelWithHostArgs");
    pthread_mutex_unlock(&mu);

    return (vt->binary_load_from_data && vt->binary_get_function && vt->launch_kernel_with_host_args) ? 0 : -1;
}

const uint8_t* ominix_aiv_get_elf_bytes(size_t* out_len) {
    if (out_len) *out_len = OMINIX_AIV_ELF_LEN;
    return OMINIX_AIV_ELF_DATA;
}

ominix_acl_func_t ominix_aiv_get_function(const ominix_aiv_handle_t* handle, const char* symbol_name) {
    if (!handle || !handle->bin || !symbol_name || !handle->vt.binary_get_function) return NULL;
    ominix_acl_func_t fn = NULL;
    if (handle->vt.binary_get_function(handle->bin, symbol_name, &fn) != 0) return NULL;
    return fn;
}

static int load_sym(ominix_aiv_handle_t* h, const char* name, ominix_acl_func_t* dst) {
    ominix_acl_err_t err = h->vt.binary_get_function(h->bin, name, dst);
    if (err != 0 || !*dst) {
        fprintf(stderr, "[ominix-aiv] missing symbol %s (err=%d)\n", name, (int)err);
        return -1;
    }
    return 0;
}

ominix_acl_err_t ominix_aiv_load(int32_t dev_id, const ominix_aiv_acl_vtable_t* vtable, ominix_aiv_handle_t** out_handle) {
    if (!out_handle) return -1;
    *out_handle = NULL;

    ominix_aiv_handle_t* h = (ominix_aiv_handle_t*)calloc(1, sizeof(*h));
    if (!h) return -1;
    h->dev_id = dev_id;

    if (vtable) {
        h->vt = *vtable;
    } else if (resolve_default_vtable(&h->vt) != 0) {
        fprintf(stderr, "[ominix-aiv] CANN 9.3 AIV binary launch symbols not found in libascendcl.so\n");
        free(h);
        return -1;
    }

    if (!h->vt.binary_load_from_data || !h->vt.binary_get_function || !h->vt.launch_kernel_with_host_args) {
        free(h);
        return -1;
    }
    if (dev_id >= 0 && h->vt.set_device) {
        ominix_acl_err_t rc = h->vt.set_device(dev_id);
        if (rc != 0) {
            free(h);
            return rc;
        }
    }

    ominix_bin_opt_t opt;
    memset(&opt, 0, sizeof(opt));
    opt.type = OMINIX_BIN_OPT_MAGIC;
    opt.value[0] = OMINIX_MAGIC_ELF_VECTOR_CORE;
    ominix_bin_opts_t opts = { &opt, 1 };

    ominix_acl_err_t err = h->vt.binary_load_from_data(OMINIX_AIV_ELF_DATA, OMINIX_AIV_ELF_LEN, &opts, &h->bin);
    if (err != 0 || !h->bin) {
        fprintf(stderr, "[ominix-aiv] aclrtBinaryLoadFromData failed: %d\n", (int)err);
        free(h);
        return err ? err : -1;
    }

    int fail = 0;
    fail |= load_sym(h, "ominix_rmsnorm_quant_i8_bf16",        &h->fn_rmsnorm_q8_bf16);
    fail |= load_sym(h, "ominix_rmsnorm_quant_i8_f16",         &h->fn_rmsnorm_q8_f16);
    fail |= load_sym(h, "ominix_dynamic_quant_bf16_i8",        &h->fn_dynquant_bf16);
    fail |= load_sym(h, "ominix_dynamic_quant_f16_i8",         &h->fn_dynquant_f16);
    fail |= load_sym(h, "ominix_layernorm_bf16",               &h->fn_layernorm_bf16);
    fail |= load_sym(h, "ominix_gated_rmsnorm_bf16",           &h->fn_gated_rmsnorm_bf16);
    fail |= load_sym(h, "ominix_rmsnorm_adaln_quant_i8_bf16",  &h->fn_adaln_q8_bf16);
    fail |= load_sym(h, "ominix_rmsnorm_adaln_quant_i8_f16",   &h->fn_adaln_q8_f16);
    fail |= load_sym(h, "ominix_gate_res_bf16",                &h->fn_gate_res_bf16);
    fail |= load_sym(h, "ominix_gate_res_f16",                 &h->fn_gate_res_f16);
    fail |= load_sym(h, "ominix_swiglu_quant_i8_bf16",         &h->fn_swiglu_q8_bf16);
    fail |= load_sym(h, "ominix_swiglu_quant_i8_f16",          &h->fn_swiglu_q8_f16);
    fail |= load_sym(h, "ominix_clamped_relu2_bf16",           &h->fn_clamped_relu2_bf16);
    fail |= load_sym(h, "ominix_clamped_relu2_weighted_bf16",  &h->fn_clamped_relu2_w_bf16);
    fail |= load_sym(h, "ominix_bias_gelu_f16",                &h->fn_bias_gelu_f16);
    fail |= load_sym(h, "ominix_euler_step_f32",               &h->fn_euler_f32);
    fail |= load_sym(h, "ominix_euler_step_f16",               &h->fn_euler_f16);
    fail |= load_sym(h, "ominix_cast_f32_argmax_bf16",         &h->fn_cast_f32_argmax_bf16);
    fail |= load_sym(h, "ominix_gather_rows_bf16",             &h->fn_gather_rows_bf16);
    fail |= load_sym(h, "ominix_scatter_weighted_add_bf16",    &h->fn_scatter_w_add_bf16);
    fail |= load_sym(h, "ominix_reduce_topk_bf16",             &h->fn_reduce_topk_bf16);
    fail |= load_sym(h, "ominix_scale_causal_mask_f32",        &h->fn_scale_causal_mask_f32);
    fail |= load_sym(h, "ominix_causal_conv1d_silu_bf16",      &h->fn_causal_conv1d_silu_bf16);
    fail |= load_sym(h, "ominix_mxfp4_dequant_bf16",           &h->fn_mxfp4_dequant_bf16);
    fail |= load_sym(h, "ominix_mxfp4_gemv_fused_bf16",        &h->fn_mxfp4_gemv_fused_bf16);
    fail |= load_sym(h, "ominix_ulysses_unpack_qkv_i8",        &h->fn_ul_unpack_qkv_i8);
    fail |= load_sym(h, "ominix_ulysses_pack_out_i8",          &h->fn_ul_pack_out_i8);
    fail |= load_sym(h, "ominix_ulysses_unpack_out_i8_q8",     &h->fn_ul_unpack_out_i8_q8);

    if (fail) {
        ominix_aiv_unload(h);
        return -1;
    }
    *out_handle = h;
    return 0;
}

void ominix_aiv_unload(ominix_aiv_handle_t* handle) {
    if (!handle) return;
    if (handle->bin && handle->vt.binary_unload) {
        handle->vt.binary_unload(handle->bin);
    }
    free(handle);
}

ominix_aiv_handle_t* ominix_aiv_get_device_handle(int32_t dev_id, const ominix_aiv_acl_vtable_t* vtable) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
    static ominix_aiv_handle_t* handles[OMINIX_MAX_DEVICES];
    static int loading[OMINIX_MAX_DEVICES];

    int32_t idx = dev_id;
    if (idx < 0) {
        /* The current context can belong to any device. Do not cache it
         * in slot zero. The default resolver opens CANN with RTLD_GLOBAL. */
        typedef ominix_acl_err_t (*get_device_fn)(int32_t*);
        get_device_fn current = (get_device_fn)dlsym(RTLD_DEFAULT, "aclrtGetDevice");
        if (!current && !vtable) {
            ominix_aiv_acl_vtable_t vt;
            if (resolve_default_vtable(&vt) != 0) return NULL;
            current = (get_device_fn)dlsym(RTLD_DEFAULT, "aclrtGetDevice");
        }
        if (!current || current(&idx) != 0) return NULL;
    }
    if (idx < 0 || idx >= OMINIX_MAX_DEVICES) return NULL;

    /* One loader per device. Keep the lock out of CANN so ranks on other
     * devices can load in parallel. Only cache complete symbol tables. */
    pthread_mutex_lock(&mu);
    while (loading[idx]) pthread_cond_wait(&changed, &mu);
    ominix_aiv_handle_t* ret = handles[idx];
    if (!ret) {
        loading[idx] = 1;
        pthread_mutex_unlock(&mu);
        ominix_aiv_handle_t* h = NULL;
        ominix_acl_err_t rc = ominix_aiv_load(dev_id, vtable, &h);
        pthread_mutex_lock(&mu);
        if (rc == 0) handles[idx] = ret = h;
        loading[idx] = 0;
        pthread_cond_broadcast(&changed);
    }
    pthread_mutex_unlock(&mu);
    return ret;
}

#define LAUNCH(H, FN, BLKS, STREAM, ARGS) \
    ((!(H) || !(FN)) ? -1 : (H)->vt.launch_kernel_with_host_args((FN), (BLKS), (STREAM), NULL, &(ARGS), sizeof(ARGS), NULL, 0))

/* --- Category A --- */

ominix_acl_err_t ominix_aiv_rmsnorm_quant_i8_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_in_bf16, void* res_bf16, void* gamma_bf16,
    void* y_bf16_out, void* y_i8_out, void* y_sc_out,
    int32_t T, int32_t D, float eps, int64_t flags)
{
    if (T <= 0) return 0;
    struct {
        void *x, *res, *g, *ybf, *yi8, *ysc;
        int64_t T64, D64;
        uint64_t eps_bits;
        int64_t flags;
    } a = { x_in_bf16, res_bf16, gamma_bf16, y_bf16_out, y_i8_out, y_sc_out, T, D, f32_to_u64_bits(eps), flags };
    return LAUNCH(h, h->fn_rmsnorm_q8_bf16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_rmsnorm_quant_i8_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* res_f16, void* gamma_f32,
    void* out_f16, void* out_i8, void* out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags)
{
    if (T <= 0) return 0;
    struct {
        void *x, *res, *g, *of16, *oi8, *osc;
        int64_t T64, D64;
        uint64_t eps_bits;
        int64_t flags;
    } a = { x_f16, res_f16, gamma_f32, out_f16, out_i8, out_sc_f32, T, D, f32_to_u64_bits(eps), flags };
    return LAUNCH(h, h->fn_rmsnorm_q8_f16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_dynamic_quant_bf16_i8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* y_i8_out, void* y_sc_f32_out,
    int32_t T, int32_t D)
{
    if (T <= 0) return 0;
    struct { void *x, *yi8, *ysc; int64_t T64, D64; } a = { x_bf16, y_i8_out, y_sc_f32_out, T, D };
    return LAUNCH(h, h->fn_dynquant_bf16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_dynamic_quant_f16_i8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* y_i8_out, void* y_sc_f32_out,
    int32_t T, int32_t D)
{
    if (T <= 0) return 0;
    struct { void *x, *yi8, *ysc; int64_t T64, D64; } a = { x_f16, y_i8_out, y_sc_f32_out, T, D };
    return LAUNCH(h, h->fn_dynquant_f16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_layernorm_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* w_bf16, void* b_bf16, void* out_bf16,
    int32_t T, int32_t D, float eps)
{
    if (T <= 0) return 0;
    struct { void *x, *w, *b, *o; int64_t T64, D64; uint64_t eps_bits; } a = { x_bf16, w_bf16, b_bf16, out_bf16, T, D, f32_to_u64_bits(eps) };
    return LAUNCH(h, h->fn_layernorm_bf16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_gated_rmsnorm_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* gate_bf16, void* weight_bf16, void* out_bf16,
    int32_t T, int32_t H, int32_t gate_stride, int32_t gate_col_off, float eps)
{
    if (T <= 0 || H <= 0) return 0;
    struct {
        void *x, *g, *w, *o;
        int64_t T64, H64, gs, gc;
        uint64_t eps_bits;
    } a = { x_bf16, gate_bf16, weight_bf16, out_bf16, T, H, gate_stride, gate_col_off, f32_to_u64_bits(eps) };
    return LAUNCH(h, h->fn_gated_rmsnorm_bf16, choose_blocks((int64_t)T * H, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_rmsnorm_adaln_quant_i8_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* delta_bf16, void* norm_w_bf16,
    void* shift_bf16, void* scale_bf16, void* gate_bf16,
    void* adaln_idx_i32, void* out_bf16, void* out_i8, void* out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags)
{
    if (T <= 0) return 0;
    struct {
        void *x, *d, *nw, *sh, *sc, *g, *idx, *obf, *oi8, *osc;
        int64_t T64, D64;
        uint64_t eps_bits;
        int64_t flags;
    } a = { x_bf16, delta_bf16, norm_w_bf16, shift_bf16, scale_bf16, gate_bf16,
            adaln_idx_i32, out_bf16, out_i8, out_sc_f32, T, D, f32_to_u64_bits(eps), flags };
    return LAUNCH(h, h->fn_adaln_q8_bf16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_rmsnorm_adaln_quant_i8_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* delta_f16, void* norm_w_f16,
    void* shift_f16, void* scale_f16, void* gate_f16,
    void* adaln_idx_i32, void* out_f16, void* out_i8, void* out_sc_f32,
    int32_t T, int32_t D, float eps, int64_t flags)
{
    if (T <= 0) return 0;
    struct {
        void *x, *d, *nw, *sh, *sc, *g, *idx, *of16, *oi8, *osc;
        int64_t T64, D64;
        uint64_t eps_bits;
        int64_t flags;
    } a = { x_f16, delta_f16, norm_w_f16, shift_f16, scale_f16, gate_f16,
            adaln_idx_i32, out_f16, out_i8, out_sc_f32, T, D, f32_to_u64_bits(eps), flags };
    return LAUNCH(h, h->fn_adaln_q8_f16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_gate_res_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* delta_bf16, void* gate_bf16, void* adaln_idx_i32,
    int32_t T, int32_t D)
{
    if (T <= 0) return 0;
    struct { void *x, *d, *g, *idx; int64_t T64, D64; } a = { x_bf16, delta_bf16, gate_bf16, adaln_idx_i32, T, D };
    return LAUNCH(h, h->fn_gate_res_bf16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_gate_res_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* delta_f16, void* gate_f16, void* adaln_idx_i32,
    int32_t T, int32_t D)
{
    if (T <= 0) return 0;
    struct { void *x, *d, *g, *idx; int64_t T64, D64; } a = { x_f16, delta_f16, gate_f16, adaln_idx_i32, T, D };
    return LAUNCH(h, h->fn_gate_res_f16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

/* --- Category B --- */

ominix_acl_err_t ominix_aiv_swiglu_quant_i8_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* gate_up_bf16, void* y_bf16_out, void* y_i8_out, void* y_sc_f32_out,
    int32_t T, int32_t N, float limit, int64_t flags)
{
    if (T <= 0) return 0;
    struct {
        void *gu, *ybf, *yi8, *ysc;
        int64_t T64, N64;
        uint64_t limit_bits;
        int64_t flags;
    } a = { gate_up_bf16, y_bf16_out, y_i8_out, y_sc_f32_out, T, N, f32_to_u64_bits(limit), flags };
    return LAUNCH(h, h->fn_swiglu_q8_bf16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_swiglu_quant_i8_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* gate_up_f16, void* y_f16_out, void* y_i8_out, void* y_sc_f32_out,
    int32_t T, int32_t N, int64_t flags)
{
    if (T <= 0) return 0;
    struct {
        void *gu, *yf16, *yi8, *ysc;
        int64_t T64, N64, flags;
    } a = { gate_up_f16, y_f16_out, y_i8_out, y_sc_f32_out, T, N, flags };
    return LAUNCH(h, h->fn_swiglu_q8_f16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_clamped_relu2_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* out_bf16, int64_t N, float scale)
{
    if (N <= 0) return 0;
    struct { void *x, *o; int64_t N64; uint64_t scale_bits; } a = { x_bf16, out_bf16, N, f32_to_u64_bits(scale) };
    return LAUNCH(h, h->fn_clamped_relu2_bf16, choose_blocks((N + 4095) / 4096, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_clamped_relu2_weighted_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* topk_w_f32, void* out_bf16,
    int64_t tok_idx, int32_t K_top, int32_t H_loc, float scale)
{
    if (K_top <= 0 || H_loc <= 0) return 0;
    struct {
        void *x, *w, *o;
        int64_t tok_idx, K64, H64;
        uint64_t scale_bits;
    } a = { x_bf16, topk_w_f32, out_bf16, tok_idx, K_top, H_loc, f32_to_u64_bits(scale) };
    return LAUNCH(h, h->fn_clamped_relu2_w_bf16, choose_blocks(K_top, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_bias_gelu_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f16, void* bias_f16, int32_t rows, int32_t cols, int64_t flags)
{
    if (rows <= 0 || cols <= 0) return 0;
    struct { void *x, *b; int64_t r64, c64, flags; } a = { x_f16, bias_f16, rows, cols, flags };
    return LAUNCH(h, h->fn_bias_gelu_f16, choose_blocks(rows, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_euler_step_f32(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_f32, void* v_f32, int64_t N, float coeff_v)
{
    if (N <= 0) return 0;
    struct { void *x, *v; int64_t N64; uint64_t cv_bits; } a = { x_f32, v_f32, N, f32_to_u64_bits(coeff_v) };
    return LAUNCH(h, h->fn_euler_f32, choose_blocks((N - 1) / 8192 + 1, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_euler_step_f16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* lat_f32, void* pred_f16, void* lat_f16_out, int64_t N, float dt)
{
    if (N <= 0) return 0;
    struct { void *lf, *pf, *lo; int64_t N64; uint64_t dt_bits; } a = { lat_f32, pred_f16, lat_f16_out, N, f32_to_u64_bits(dt) };
    return LAUNCH(h, h->fn_euler_f16, choose_blocks((N - 1) / 8192 + 1, OMINIX_MAX_BLOCKS), stream, a);
}

/* --- Category C --- */

ominix_acl_err_t ominix_aiv_cast_f32_argmax_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* logits_bf16, void* logits_f32_out, void* top1_val_out, void* top1_idx_i64_out,
    int32_t T, int32_t V)
{
    if (T <= 0 || V <= 0) return 0;
    struct { void *in, *f32, *val, *idx; int64_t T64, V64; } a = { logits_bf16, logits_f32_out, top1_val_out, top1_idx_i64_out, T, V };
    return LAUNCH(h, h->fn_cast_f32_argmax_bf16, choose_blocks(T, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_gather_rows_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* src_bf16, void* idx_i32, void* dst_bf16,
    int32_t off, int32_t M, int32_t D)
{
    if (M <= 0 || D <= 0) return 0;
    struct { void *s, *i, *d; int64_t off64, M64, D64; } a = { src_bf16, idx_i32, dst_bf16, off, M, D };
    return LAUNCH(h, h->fn_gather_rows_bf16, choose_blocks(M, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_scatter_weighted_add_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* src_bf16, void* idx_i32, void* w_f32, void* dst_bf16,
    int32_t off, int32_t M, int32_t D)
{
    if (M <= 0 || D <= 0) return 0;
    struct { void *s, *i, *w, *d; int64_t off64, M64, D64; } a = { src_bf16, idx_i32, w_f32, dst_bf16, off, M, D };
    return LAUNCH(h, h->fn_scatter_w_add_bf16, choose_blocks(M, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_reduce_topk_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* src_bf16, void* slots_i32, void* topk_w_f32, void* out_bf16,
    int32_t T, int32_t K_top, int32_t D)
{
    if (T <= 0 || K_top <= 0 || D <= 0) return 0;
    struct { void *s, *sl, *w, *o; int64_t T64, K64, D64; } a = { src_bf16, slots_i32, topk_w_f32, out_bf16, T, K_top, D };
    int64_t chunk = T <= 8 ? 256 : 1536;
    int64_t jobs = T * ((D + chunk - 1) / chunk);
    return LAUNCH(h, h->fn_reduce_topk_bf16, choose_blocks(jobs, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_scale_causal_mask_f32(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* in_bf16, void* pos_i32, void* out_f32,
    int32_t T, int32_t Hq, int32_t N, int32_t p0, float scale)
{
    if (T <= 0 || Hq <= 0 || N <= 0) return 0;
    struct { void *in, *pos, *o; int64_t T64, Hq64, N64, p0_64; uint64_t sc_bits; } a = {
        in_bf16, pos_i32, out_f32, T, Hq, N, p0, f32_to_u64_bits(scale)
    };
    return LAUNCH(h, h->fn_scale_causal_mask_f32, choose_blocks((int64_t)T * Hq, OMINIX_MAX_BLOCKS), stream, a);
}

/* --- Category D --- */

ominix_acl_err_t ominix_aiv_causal_conv1d_silu_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* state_in_bf16, void* x_bf16, void* weight_bf16,
    void* out_bf16, void* state_out_bf16,
    int32_t T, int32_t C, int32_t x_stride)
{
    if (T <= 0 || C <= 0) return 0;
    struct { void *si, *x, *w, *o, *so; int64_t T64, C64, XS64; } a = {
        state_in_bf16, x_bf16, weight_bf16, out_bf16, state_out_bf16, T, C, x_stride
    };
    return LAUNCH(h, h->fn_causal_conv1d_silu_bf16, choose_blocks((C + 127) / 128, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_mxfp4_dequant_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* w_u8, void* scale_u8, void* out_bf16,
    int64_t N, int64_t K)
{
    if (N <= 0 || K <= 0) return 0;
    struct { void *w, *s, *o; int64_t N64, K64; } a = { w_u8, scale_u8, out_bf16, N, K };
    int64_t groups = (N * K) / 32;
    return LAUNCH(h, h->fn_mxfp4_dequant_bf16, choose_blocks((groups + 191) / 192, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_mxfp4_gemv_fused_bf16(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* x_bf16, void* w_u8, void* scale_u8, void* alpha_f32, void* out_bf16,
    int32_t T, int32_t N, int32_t K, int64_t mode, float param)
{
    if (T <= 0 || N <= 0 || K <= 0) return 0;
    struct { void *x, *w, *s, *al, *o; int64_t T64, N64, K64, mode; uint64_t p_bits; } a = {
        x_bf16, w_u8, scale_u8, alpha_f32, out_bf16, T, N, K, mode, f32_to_u64_bits(param)
    };
    return LAUNCH(h, h->fn_mxfp4_gemv_fused_bf16, choose_blocks(N, OMINIX_MAX_BLOCKS), stream, a);
}

/* --- Category E --- */

ominix_acl_err_t ominix_aiv_ulysses_unpack_qkv_i8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* rx_i8, void* q_bnsd_f16, void* k_bnsd_f16, void* v_bnsd_f16,
    int32_t W, int32_t SL, int32_t S_cur, int32_t kv_off, int32_t S_kv_tot, int32_t HL)
{
    if (S_cur <= 0) return 0;
    int32_t tile = (HL <= 8 && SL % 16 == 0 && S_cur >= 768) ? 16 : 8;
    struct { void *rx, *q, *k, *v; int64_t W64, SL64, SC64, KVO64, SKV64, HL64; } a = {
        rx_i8, q_bnsd_f16, k_bnsd_f16, v_bnsd_f16, W, SL, S_cur, kv_off, S_kv_tot, HL
    };
    return LAUNCH(h, h->fn_ul_unpack_qkv_i8, choose_blocks((S_cur + tile - 1) / tile, OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_ulysses_pack_out_i8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* o_bnsd_f16, void* o_tx_i8,
    int32_t W, int32_t SL, int32_t S_cur, int32_t HL)
{
    if (SL <= 0 || W <= 0) return 0;
    int32_t tile = (HL <= 8) ? 8 : 4;
    struct { void *in, *tx; int64_t W64, SL64, SC64, HL64; } a = { o_bnsd_f16, o_tx_i8, W, SL, S_cur, HL };
    return LAUNCH(h, h->fn_ul_pack_out_i8, choose_blocks((int64_t)W * (SL / tile), OMINIX_MAX_BLOCKS), stream, a);
}

ominix_acl_err_t ominix_aiv_ulysses_unpack_out_i8_q8(
    const ominix_aiv_handle_t* h, ominix_acl_stream_t stream,
    void* o_rx_i8, void* out_f16, void* out_i8, void* out_sc_f32,
    int32_t W, int32_t SL, int32_t HL, int64_t flags)
{
    if (SL <= 0) return 0;
    struct { void *rx, *f16, *i8, *sc; int64_t W64, SL64, HL64, flags; } a = {
        o_rx_i8, out_f16, out_i8, out_sc_f32, W, SL, HL, flags
    };
    return LAUNCH(h, h->fn_ul_unpack_out_i8_q8, choose_blocks(SL, OMINIX_MAX_BLOCKS), stream, a);
}
