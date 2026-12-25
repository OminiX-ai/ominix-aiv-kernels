#pragma once
// =============================================================================
// ominix_aiv_common.h — Shared Ascend C (dav-c220-vec / Ascend 910B) inline
//                       device math, rounding, dynamic INT8 quant, and OCP
//                       MXFP4 LUT/broadcast helpers.
//
// Shared across OminiX-DS4F-Ascend, OminiX-Mistral5-Ascend, and OminiX-Ascend.
// =============================================================================

#include "kernel_operator.h"

namespace ominix_aiv {

using namespace AscendC;

__aicore__ inline float bits_to_f32(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } c;
    c.u = u;
    return c.f;
}

// Exact IEEE-754 float32 -> bfloat16 round-to-nearest-even
__aicore__ inline uint16_t f32_to_bf16_rne(float v) {
    union {
        float f;
        uint32_t u;
    } c;
    c.f = v;
    uint32_t u = c.u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__aicore__ inline float bf16_u16_to_f32(uint16_t b) {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

__aicore__ inline float bf16_round_f32(float v) {
    return bf16_u16_to_f32(f32_to_bf16_rne(v));
}

// OCP MX E8M0 exponent scale -> float32 (0x00 = 2^-127 IEEE subnormal 0x00400000)
__aicore__ inline float e8m0_to_f32(uint8_t s) {
    if (s == 0u) {
        return bits_to_f32(0x00400000u);
    }
    return bits_to_f32(static_cast<uint32_t>(s) << 23);
}

// Single-scalar hardware vector math helpers (avoids libm calls on AIV cores)
__aicore__ inline float vec_sqrt_scalar(LocalTensor<float>& tmp, float x) {
    tmp.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Sqrt(tmp, tmp, 8);
    PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

__aicore__ inline float vec_rsqrt_scalar(LocalTensor<float>& tmp, float x) {
    return 1.0f / vec_sqrt_scalar(tmp, x);
}

__aicore__ inline float vec_exp_scalar(LocalTensor<float>& tmp, float x) {
    tmp.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Exp(tmp, tmp, 8);
    PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

__aicore__ inline float vec_ln_scalar(LocalTensor<float>& tmp, float x) {
    tmp.SetValue(0, x);
    PipeBarrier<PIPE_ALL>();
    Ln(tmp, tmp, 8);
    PipeBarrier<PIPE_ALL>();
    return tmp.GetValue(0);
}

__aicore__ inline float vec_sigmoid_scalar(LocalTensor<float>& tmp, float x) {
    float e = vec_exp_scalar(tmp, -x);
    return 1.0f / (1.0f + e);
}

// Exact symmetric per-row dynamic INT8 quantization in UB (matches aclnnDynamicQuant):
//   Input:  u_xf [D] F32 (clobbered via ReinterpretCast<int32_t>)
//   Output: u_i8 [D] INT8, returns scale = max(amax / 127.0f, min_scale)
__aicore__ inline float dynamic_quant_ub(
    LocalTensor<float>& u_xf,
    LocalTensor<float>& u_tmp,
    LocalTensor<half>& u_f16,
    LocalTensor<int8_t>& u_i8,
    LocalTensor<float>& u_work,
    LocalTensor<float>& u_sc,
    int32_t D,
    float min_scale = 0.0f)
{
    Abs(u_tmp, u_xf, D);
    PipeBarrier<PIPE_V>();
    ReduceMax(u_sc, u_tmp, u_work, D, false);
    PipeBarrier<PIPE_ALL>();
    float amax = u_sc.GetValue(0);
    float sc = amax / 127.0f;
    if (min_scale > 0.0f && sc < min_scale) {
        sc = min_scale;
    }
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    Muls(u_tmp, u_xf, inv_sc, D);
    PipeBarrier<PIPE_V>();
    Maxs(u_tmp, u_tmp, -127.0f, D);
    PipeBarrier<PIPE_V>();
    Mins(u_tmp, u_tmp, 127.0f, D);
    PipeBarrier<PIPE_V>();

    // Round F32 -> I32 (RINT) -> F32 -> F16 -> I8 to eliminate F16 truncation bias
    LocalTensor<int32_t> u_i32 = u_xf.ReinterpretCast<int32_t>();
    Cast(u_i32, u_tmp, RoundMode::CAST_RINT, D);
    PipeBarrier<PIPE_V>();
    Cast(u_tmp, u_i32, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Cast(u_f16, u_tmp, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Cast(u_i8, u_f16, RoundMode::CAST_RINT, D);
    PipeBarrier<PIPE_ALL>();

    return sc;
}

// Initialize 256-entry LUTs for hardware vgather OCP MXFP4 (E2M1 pair -> 2xFP16, E8M0 -> FP32)
__aicore__ inline void init_mxfp4_luts_fast(
    LocalTensor<uint32_t>& lut_pair_u32,
    LocalTensor<float>& lut_e8m0_f32)
{
    static constexpr uint16_t E2M1_F16[16] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
        0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u
    };
    for (int32_t b = 0; b < 256; ++b) {
        uint32_t lo = static_cast<uint32_t>(E2M1_F16[b & 0x0F]);
        uint32_t hi = static_cast<uint32_t>(E2M1_F16[(b >> 4) & 0x0F]);
        lut_pair_u32.SetValue(b, lo | (hi << 16));
        lut_e8m0_f32.SetValue(b, e8m0_to_f32(static_cast<uint8_t>(b)));
    }
}

// Broadcast n_grp_pad (multiple of 8) E8M0 float scales -> n_grp_pad * 32 floats via 4 hardware vbrcb calls
__aicore__ inline void brcb_expand_32x(
    LocalTensor<float>& s_exp,
    const LocalTensor<float>& s_f32,
    int32_t n_grp_pad)
{
    const uint8_t rep = static_cast<uint8_t>(n_grp_pad >> 3);
    BrcbRepeatParams bp(4u, 32u);
    Brcb(s_exp[0],  s_f32, rep, bp);
    Brcb(s_exp[8],  s_f32, rep, bp);
    Brcb(s_exp[16], s_f32, rep, bp);
    Brcb(s_exp[24], s_f32, rep, bp);
}

} // namespace ominix_aiv
