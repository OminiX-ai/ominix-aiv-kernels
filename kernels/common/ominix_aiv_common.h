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

// The scale writers use DataCopyPad for partial 32-byte transfers. Assign
// contiguous rows evenly even for batches smaller than a scale block.
// Each row, including its scale and any in-place residual, has one owner.
struct RowRange {
    int32_t first;
    int32_t count;
};

__aicore__ inline RowRange split_rows(int32_t rows) {
    const int32_t id = static_cast<int32_t>(GetBlockIdx());
    const int32_t blocks = static_cast<int32_t>(GetBlockNum());
    if (rows <= blocks) return {id, id < rows ? 1 : 0};
    const int32_t whole = rows / blocks;
    const int32_t extra = rows - whole * blocks;
    return {id * whole + (id < extra ? id : extra), whole + (id < extra ? 1 : 0)};
}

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

// Only a power-of-two width can use a separate vector multiply and add
// without rounding the product first. Keep the original scalar expression
// for widths like 5376, where even a 1-ulp change can alter INT8 output.
__aicore__ inline float inverse_rms(LocalTensor<float>& sum, int32_t d, float inv_d, float eps) {
    if ((d & (d - 1)) != 0) {
        PipeBarrier<PIPE_ALL>();
        return vec_rsqrt_scalar(sum, sum.GetValue(0) * inv_d + eps);
    }
    PipeBarrier<PIPE_V>();
    Muls(sum, sum, inv_d, 8);
    PipeBarrier<PIPE_V>();
    Adds(sum, sum, eps, 8);
    PipeBarrier<PIPE_V>();
    Sqrt(sum, sum, 8);
    PipeBarrier<PIPE_ALL>();
    return 1.0f / sum.GetValue(0);
}

// Round to an integer in FP32 before narrowing. Converting to half first
// would move some values onto a different side of a half-integer tie.
__aicore__ inline void quantize_scaled(
    LocalTensor<float>& scaled, LocalTensor<half>& narrow, LocalTensor<int8_t>& out, int32_t n)
{
    PipeBarrier<PIPE_V>();
    Maxs(scaled, scaled, -127.0f, n);
    PipeBarrier<PIPE_V>();
    Mins(scaled, scaled, 127.0f, n);
    PipeBarrier<PIPE_V>();
    Cast(scaled, scaled, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(narrow, scaled, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Cast(out, narrow, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_ALL>();
}

// A 16-aligned BF16/FP16 row can end with 16 bytes of INT8 data.
// DataCopy transfers whole 32-byte blocks, so use an exact-length DMA
// for that case. Do not write into the next core's row.
__aicore__ inline void store_i8_row(
    const GlobalTensor<int8_t>& dst, const LocalTensor<int8_t>& src, int32_t width)
{
    if ((width & 31) == 0) {
        DataCopy(dst, src, width);
    } else {
        DataCopyExtParams cp{1, static_cast<uint32_t>(width), 0, 0, 0};
        DataCopyPad(dst, src, cp);
    }
}

// Exact symmetric per-row dynamic INT8 quantization in UB (matches aclnnDynamicQuant):
//   Input:  u_xf [D] F32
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
    quantize_scaled(u_tmp, u_f16, u_i8, D);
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
    // Form the exponent bits in parallel. E8M0 zero encodes 2^-127.
    LocalTensor<int32_t> exps = lut_e8m0_f32.ReinterpretCast<int32_t>();
    CreateVecIndex(exps, int32_t(0), 256);
    PipeBarrier<PIPE_V>();
    ShiftLeft(exps, exps, int32_t(23), 256);

    // Low and high halfwords are disjoint. Reuse the first row of 16
    // low nibbles for every high nibble, preserving signed zero exactly.
    LocalTensor<int32_t> pairs = lut_pair_u32.ReinterpretCast<int32_t>();
    for (int32_t lo = 0; lo < 16; ++lo) pairs.SetValue(lo, E2M1_F16[lo]);
    PipeBarrier<PIPE_ALL>();
    exps.SetValue(0, 0x00400000);
    for (int32_t hi = 1; hi < 16; ++hi) {
        int32_t bits = static_cast<int32_t>(static_cast<uint32_t>(E2M1_F16[hi]) << 16);
        Adds(pairs[hi * 16], pairs, bits, 16);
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
