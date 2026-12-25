// =============================================================================
// norm_quant.inl — Normalization & Dynamic INT8 Quantization AIV Kernels (10)
//   1.  ominix_rmsnorm_quant_i8_bf16
//   2.  ominix_rmsnorm_quant_i8_f16
//   3.  ominix_dynamic_quant_bf16_i8
//   4.  ominix_dynamic_quant_f16_i8
//   5.  ominix_layernorm_bf16
//   6.  ominix_gated_rmsnorm_bf16
//   7.  ominix_rmsnorm_adaln_quant_i8_bf16
//   8.  ominix_rmsnorm_adaln_quant_i8_f16
//   9.  ominix_gate_res_bf16
//  10.  ominix_gate_res_f16
// =============================================================================

// -----------------------------------------------------------------------------
// 1. ominix_rmsnorm_quant_i8_bf16
// General arbitrary-D (D <= 6144, 16-aligned) BF16 RMSNorm + optional residual
// add + optional dual emit (y_bf16_out and/or y_i8_out + y_sc_out).
// flags:
//   bit 0 (1): ADD_RESIDUAL       — res_bf16[r] += x_in_bf16[r] (in-place on res_bf16)
//   bit 1 (2): EMIT_BF16          — write normalized BF16 to y_bf16_out
//   bit 2 (4): EMIT_I8            — write dynamic INT8 to y_i8_out + y_sc_out
//   bit 3 (8): ROUND_BEFORE_QUANT — round norm output to BF16 before INT8 quant
//                                   (bit-exact with aclnnRmsNorm -> aclnnDynamicQuant)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_rmsnorm_quant_i8_bf16(
    GM_ADDR x_in_bf16,
    GM_ADDR res_bf16,
    GM_ADDR gamma_bf16,
    GM_ADDR y_bf16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_out,
    int64_t T64,
    int64_t D64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 6144 || (D & 15) != 0) return;

    const float eps   = bits_to_f32(static_cast<uint32_t>(eps_bits));
    const float inv_d = 1.0f / static_cast<float>(D);

    const bool has_res   = (flags & 1LL) != 0;
    const bool emit_bf16 = (flags & 2LL) != 0;
    const bool emit_i8   = (flags & 4LL) != 0;
    const bool rnd_quant = (flags & 8LL) != 0;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_gamma_bf16, buf_gamma_f32;
    TBuf<TPosition::VECCALC> buf_x_bf16, buf_x_f32, buf_tmp;
    TBuf<TPosition::VECCALC> buf_f16, buf_i8, buf_work, buf_sc;

    // For D=6144: 12+24+12+24+24+12+6+2 = 116 KB < 192 KB UB!
    pipe.InitBuffer(buf_gamma_bf16, D * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_gamma_f32,  D * sizeof(float));
    pipe.InitBuffer(buf_x_bf16,     D * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_x_f32,      D * sizeof(float));
    pipe.InitBuffer(buf_tmp,        D * sizeof(float));
    pipe.InitBuffer(buf_f16,        D * sizeof(half));
    pipe.InitBuffer(buf_i8,         D * sizeof(int8_t));
    pipe.InitBuffer(buf_work,       2048);
    pipe.InitBuffer(buf_sc,         32);

    LocalTensor<bfloat16_t> u_gbf  = buf_gamma_bf16.Get<bfloat16_t>();
    LocalTensor<float>      u_gf   = buf_gamma_f32.Get<float>();
    LocalTensor<bfloat16_t> u_xbf  = buf_x_bf16.Get<bfloat16_t>();
    LocalTensor<float>      u_xf   = buf_x_f32.Get<float>();
    LocalTensor<float>      u_tmp  = buf_tmp.Get<float>();
    LocalTensor<half>       u_f16  = buf_f16.Get<half>();
    LocalTensor<int8_t>     u_i8   = buf_i8.Get<int8_t>();
    LocalTensor<float>      u_work = buf_work.Get<float>();
    LocalTensor<float>      u_sc   = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_res, g_gamma, g_ybf;
    GlobalTensor<int8_t>     g_yi8;
    GlobalTensor<float>      g_ysc;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_in_bf16), static_cast<uint64_t>(T) * D);
    g_gamma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma_bf16), D);
    if (has_res)   g_res.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(res_bf16), static_cast<uint64_t>(T) * D);
    if (emit_bf16) g_ybf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_bf16_out), static_cast<uint64_t>(T) * D);
    if (emit_i8) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), static_cast<uint64_t>(T) * D);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_out), T);
    }

    DataCopy(u_gbf, g_gamma, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_gf, u_gbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        const uint64_t ro = static_cast<uint64_t>(r) * D;
        DataCopy(u_xbf, g_x[ro], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        if (has_res) {
            DataCopy(u_xbf, g_res[ro], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_tmp, u_xbf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_tmp, D);
            PipeBarrier<PIPE_V>();
            Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_res[ro], u_xbf, D);
            PipeBarrier<PIPE_ALL>();
            if (rnd_quant) {
                Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
            }
        }

        // RMSNorm in FP32
        Mul(u_tmp, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_tmp, u_work, D);
        PipeBarrier<PIPE_ALL>();
        float denom = vec_sqrt_scalar(u_sc, u_sc.GetValue(0) * inv_d + eps);
        float inv_rms = 1.0f / denom;

        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_gf, D);
        PipeBarrier<PIPE_V>();

        if (emit_bf16 || rnd_quant) {
            Cast(u_xbf, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            if (emit_bf16) {
                DataCopy(g_ybf[ro], u_xbf, D);
                PipeBarrier<PIPE_ALL>();
            }
            if (emit_i8 && rnd_quant) {
                Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
            }
        }

        if (emit_i8) {
            float sc = dynamic_quant_ub(u_xf, u_tmp, u_f16, u_i8, u_work, u_sc, D, 0.0f);
            u_sc.SetValue(0, sc);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yi8[ro], u_i8, D);
            DataCopyPad(g_ysc[r], u_sc, sc_out);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// -----------------------------------------------------------------------------
// 2. ominix_rmsnorm_quant_i8_f16
// General arbitrary-D (D <= 6144, 16-aligned) F16 optional Residual Add +
// optional RMSNorm (F32 gamma) + optional F16 / Dynamic INT8 output.
// Unifies qwen_fused_add_rmsnorm_quant_i8_f16 & qimg21_fused_rmsnorm_quant_i8_f16!
// flags:
//   bit 0 (1):  ADD_RESIDUAL       — res_f16[r] += x_f16[r] (in-place on res_f16)
//   bit 1 (2):  DO_NORM            — apply RMSNorm(gamma_f32); if 0, quantize x(+res) directly
//   bit 2 (4):  EMIT_F16           — write F16 output to out_f16
//   bit 3 (8):  EMIT_I8            — write INT8 + F32 scale to out_i8 / out_sc_f32
//   bit 4 (16): ROUND_BEFORE_QUANT — round F16 intermediate before INT8 quant
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_rmsnorm_quant_i8_f16(
    GM_ADDR x_f16,
    GM_ADDR res_f16,
    GM_ADDR gamma_f32,
    GM_ADDR out_f16,
    GM_ADDR out_i8,
    GM_ADDR out_sc_f32,
    int64_t T64,
    int64_t D64,
    uint64_t eps_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 6144 || (D & 15) != 0) return;

    const float eps   = bits_to_f32(static_cast<uint32_t>(eps_bits));
    const float inv_d = 1.0f / static_cast<float>(D);

    const bool do_res    = (flags & 1LL)  != 0;
    const bool do_norm   = (flags & 2LL)  != 0;
    const bool emit_f16  = (flags & 4LL)  != 0;
    const bool emit_i8   = (flags & 8LL)  != 0;
    const bool rnd_quant = (flags & 16LL) != 0;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0    = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk;
    if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x16, b_xf, b_rf, b_gam, b_i8, b_work, b_sc, b_scbuf;
    // D=6144: 12+24+24+24+6+4+0.5 = ~95 KB < 192 KB UB!
    pipe.InitBuffer(b_x16,   D * sizeof(half));
    pipe.InitBuffer(b_xf,    D * sizeof(float));
    pipe.InitBuffer(b_rf,    D * sizeof(float));
    pipe.InitBuffer(b_gam,   D * sizeof(float));
    pipe.InitBuffer(b_i8,    D * sizeof(int8_t));
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<half>   u_x16   = b_x16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>();
    LocalTensor<float>  u_rf    = b_rf.Get<float>();
    LocalTensor<float>  u_gam   = b_gam.Get<float>();
    LocalTensor<int8_t> u_i8    = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work  = b_work.Get<float>();
    LocalTensor<float>  u_sc    = b_sc.Get<float>();
    LocalTensor<float>  u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_x, g_res, g_out16;
    GlobalTensor<float>  g_gam, g_outsc;
    GlobalTensor<int8_t> g_outi8;

    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    if (do_res)   g_res.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res_f16), static_cast<int64_t>(T) * D);
    if (do_norm)  g_gam.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_f32), D);
    if (emit_f16) g_out16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(T) * D);
    if (emit_i8) {
        g_outi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(T) * D);
        g_outsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), T);
    }

    if (do_norm) {
        DataCopy(u_gam, g_gam[0], D);
        PipeBarrier<PIPE_ALL>();
    }

    int32_t sc_cnt  = 0;
    int32_t sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t row_off = static_cast<int64_t>(t) * D;

        DataCopy(u_x16, g_x[row_off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x16, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        if (do_res) {
            DataCopy(u_x16, g_res[row_off], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_rf, u_x16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_rf, D);
            PipeBarrier<PIPE_V>();
            Cast(u_x16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_res[row_off], u_x16, D);
            PipeBarrier<PIPE_ALL>();
            if (rnd_quant) {
                Cast(u_xf, u_x16, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
            }
        }

        if (do_norm) {
            Mul(u_rf, u_xf, u_xf, D);
            PipeBarrier<PIPE_V>();
            ReduceSum(u_sc, u_rf, u_work, D);
            PipeBarrier<PIPE_ALL>();
            float inv_r = vec_rsqrt_scalar(u_sc, u_sc.GetValue(0) * inv_d + eps);
            Muls(u_xf, u_xf, inv_r, D);
            PipeBarrier<PIPE_V>();
            Mul(u_xf, u_xf, u_gam, D);
            PipeBarrier<PIPE_V>();
        }

        if (emit_f16 || rnd_quant) {
            Cast(u_x16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            if (emit_f16) {
                DataCopy(g_out16[row_off], u_x16, D);
                PipeBarrier<PIPE_ALL>();
            }
            if (emit_i8 && rnd_quant) {
                Cast(u_xf, u_x16, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
            }
        }

        if (emit_i8) {
            float sc = dynamic_quant_ub(u_xf, u_rf, u_x16, u_i8, u_work, u_sc, D, 0.0f);
            DataCopy(g_outi8[row_off], u_i8, D);
            PipeBarrier<PIPE_ALL>();
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_outsc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK;
                sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp_sc{1, static_cast<uint32_t>(sc_cnt * 4), 0, 0, 0};
        DataCopyPad(g_outsc[sc_base], u_scbuf, cp_sc);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 3. ominix_dynamic_quant_bf16_i8 — General per-row BF16 -> (INT8, F32 scale)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_dynamic_quant_bf16_i8(
    GM_ADDR x_bf16,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_f32_out,
    int64_t T64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 8192 || (D & 15) != 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_x16, buf_xf, buf_tmp, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_x16,  D * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_xf,   D * sizeof(float));
    pipe.InitBuffer(buf_tmp,  D * sizeof(float));
    pipe.InitBuffer(buf_i8,   D * sizeof(int8_t));
    pipe.InitBuffer(buf_work, 2048);
    pipe.InitBuffer(buf_sc,   32);

    LocalTensor<bfloat16_t> u_xbf  = buf_x16.Get<bfloat16_t>();
    LocalTensor<half>       u_f16  = buf_x16.Get<half>();
    LocalTensor<float>      u_xf   = buf_xf.Get<float>();
    LocalTensor<float>      u_tmp  = buf_tmp.Get<float>();
    LocalTensor<int8_t>     u_i8   = buf_i8.Get<int8_t>();
    LocalTensor<float>      u_work = buf_work.Get<float>();
    LocalTensor<float>      u_sc   = buf_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_x;
    GlobalTensor<int8_t>     g_yi8;
    GlobalTensor<float>      g_ysc;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<int64_t>(T) * D);
    g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), static_cast<int64_t>(T) * D);
    g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), T);

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        const int64_t off = static_cast<int64_t>(r) * D;
        DataCopy(u_xbf, g_x[off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_xbf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        float sc = dynamic_quant_ub(u_xf, u_tmp, u_f16, u_i8, u_work, u_sc, D, 0.0f);
        u_sc.SetValue(0, sc);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_yi8[off], u_i8, D);
        DataCopyPad(g_ysc[r], u_sc, sc_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 4. ominix_dynamic_quant_f16_i8 — General per-row F16 -> (INT8, F32 scale)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_dynamic_quant_f16_i8(
    GM_ADDR x_f16,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_f32_out,
    int64_t T64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 8192 || (D & 15) != 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_x16, buf_xf, buf_tmp, buf_i8, buf_work, buf_sc;
    pipe.InitBuffer(buf_x16,  D * sizeof(half));
    pipe.InitBuffer(buf_xf,   D * sizeof(float));
    pipe.InitBuffer(buf_tmp,  D * sizeof(float));
    pipe.InitBuffer(buf_i8,   D * sizeof(int8_t));
    pipe.InitBuffer(buf_work, 2048);
    pipe.InitBuffer(buf_sc,   32);

    LocalTensor<half>   u_x16  = buf_x16.Get<half>();
    LocalTensor<float>  u_xf   = buf_xf.Get<float>();
    LocalTensor<float>  u_tmp  = buf_tmp.Get<float>();
    LocalTensor<int8_t> u_i8   = buf_i8.Get<int8_t>();
    LocalTensor<float>  u_work = buf_work.Get<float>();
    LocalTensor<float>  u_sc   = buf_sc.Get<float>();

    GlobalTensor<half>   g_x;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float>  g_ysc;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), static_cast<int64_t>(T) * D);
    g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), T);

    DataCopyExtParams sc_out{1, 4, 0, 0, 0};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        const int64_t off = static_cast<int64_t>(r) * D;
        DataCopy(u_x16, g_x[off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x16, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        float sc = dynamic_quant_ub(u_xf, u_tmp, u_x16, u_i8, u_work, u_sc, D, 0.0f);
        u_sc.SetValue(0, sc);
        PipeBarrier<PIPE_ALL>();

        DataCopy(g_yi8[off], u_i8, D);
        DataCopyPad(g_ysc[r], u_sc, sc_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 5. ominix_layernorm_bf16 — Exact FP32 LayerNorm for BF16 [T, D] (D <= 8192)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_layernorm_bf16(
    GM_ADDR x_bf16,
    GM_ADDR w_bf16,
    GM_ADDR b_bf16,
    GM_ADDR out_bf16,
    int64_t T64,
    int64_t D64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 8192) return;
    const float eps = bits_to_f32(static_cast<uint32_t>(eps_bits));

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t D_pad = (D + 15) & ~15;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_w, b_b, b_tmp, b_bf, b_work, b_sc;
    pipe.InitBuffer(b_x,    D_pad * sizeof(float));
    pipe.InitBuffer(b_w,    D_pad * sizeof(float));
    pipe.InitBuffer(b_b,    D_pad * sizeof(float));
    pipe.InitBuffer(b_tmp,  D_pad * sizeof(float));
    pipe.InitBuffer(b_bf,   D_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(b_work, 2048);
    pipe.InitBuffer(b_sc,   64);

    LocalTensor<float>      x    = b_x.Get<float>();
    LocalTensor<float>      w    = b_w.Get<float>();
    LocalTensor<float>      b    = b_b.Get<float>();
    LocalTensor<float>      tmp  = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> bf   = b_bf.Get<bfloat16_t>();
    LocalTensor<float>      work = b_work.Get<float>();
    LocalTensor<float>      sc   = b_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_w, g_b, g_out;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * D);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_bf16), D);
    g_b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_bf16), D);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * D);

    DataCopyExtParams cp{1, static_cast<uint32_t>(D * 2), 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    DataCopyPad(bf, g_w, cp, pad_bf);
    PipeBarrier<PIPE_ALL>();
    Cast(w, bf, RoundMode::CAST_NONE, D);
    DataCopyPad(bf, g_b, cp, pad_bf);
    PipeBarrier<PIPE_ALL>();
    Cast(b, bf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_ALL>();

    for (int32_t t = blk_idx; t < T; t += blk_dim) {
        DataCopyPad(bf, g_x[static_cast<uint64_t>(t) * D], cp, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(x, bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        ReduceSum(sc, x, work, D);
        PipeBarrier<PIPE_ALL>();
        float mean = sc.GetValue(0) / static_cast<float>(D);

        Adds(x, x, -mean, D);
        PipeBarrier<PIPE_V>();
        Mul(tmp, x, x, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(sc, tmp, work, D);
        PipeBarrier<PIPE_ALL>();
        float rstd = 1.0f / vec_sqrt_scalar(sc, sc.GetValue(0) / static_cast<float>(D) + eps);

        Muls(x, x, rstd, D);
        PipeBarrier<PIPE_V>();
        Mul(x, x, w, D);
        PipeBarrier<PIPE_V>();
        Add(x, x, b, D);
        PipeBarrier<PIPE_V>();
        Cast(bf, x, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[static_cast<uint64_t>(t) * D], bf, cp);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 6. ominix_gated_rmsnorm_bf16 — Per-head (head_dim=64) RMSNorm(x * silu(gate)) * w
//    Matches Mistral-5 / GDN / linear-attention gated output normalization.
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_gated_rmsnorm_bf16(
    GM_ADDR x_bf16,      // [T, H, 64] BF16
    GM_ADDR gate_bf16,   // [T, H, 64] OR [T, gate_stride] BF16
    GM_ADDR weight_bf16, // [H * 64] BF16
    GM_ADDR out_bf16,    // [T, H, 64] BF16
    int64_t T64,
    int64_t H64,
    int64_t gate_stride64,
    int64_t gate_col_off64,
    uint64_t eps_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t H = static_cast<int32_t>(H64);
    if (T <= 0 || H <= 0) return;

    const int32_t gate_stride  = static_cast<int32_t>(gate_stride64);
    const int32_t gate_col_off = static_cast<int32_t>(gate_col_off64);
    const float eps = bits_to_f32(static_cast<uint32_t>(eps_bits));

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t total = T * H;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_g, b_w, b_tmp, b_bf, b_work, b_sc;
    pipe.InitBuffer(b_x,    64 * sizeof(float));
    pipe.InitBuffer(b_g,    64 * sizeof(float));
    pipe.InitBuffer(b_w,    64 * sizeof(float));
    pipe.InitBuffer(b_tmp,  64 * sizeof(float));
    pipe.InitBuffer(b_bf,   64 * sizeof(bfloat16_t));
    pipe.InitBuffer(b_work, 256);
    pipe.InitBuffer(b_sc,   64);

    LocalTensor<float>      x    = b_x.Get<float>();
    LocalTensor<float>      g    = b_g.Get<float>();
    LocalTensor<float>      w    = b_w.Get<float>();
    LocalTensor<float>      tmp  = b_tmp.Get<float>();
    LocalTensor<bfloat16_t> bf   = b_bf.Get<bfloat16_t>();
    LocalTensor<float>      work = b_work.Get<float>();
    LocalTensor<float>      sc   = b_sc.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_gate, g_w, g_out;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * H * 64);
    g_gate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_bf16),
                           static_cast<uint64_t>(T) * (gate_stride > 0 ? gate_stride : H * 64));
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight_bf16), static_cast<uint64_t>(H) * 64);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * H * 64);

    DataCopyExtParams cp64{1, 128, 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    for (int32_t idx = blk_idx; idx < total; idx += blk_dim) {
        int32_t t = idx / H;
        int32_t h = idx % H;
        uint64_t base  = static_cast<uint64_t>(idx) * 64;
        uint64_t gbase = (gate_stride > 0)
            ? (static_cast<uint64_t>(t) * gate_stride + gate_col_off + static_cast<uint64_t>(h) * 64)
            : base;

        DataCopyPad(bf, g_x[base], cp64, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(x, bf, RoundMode::CAST_NONE, 64);

        DataCopyPad(bf, g_gate[gbase], cp64, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(g, bf, RoundMode::CAST_NONE, 64);

        DataCopyPad(bf, g_w[static_cast<uint64_t>(h) * 64], cp64, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(w, bf, RoundMode::CAST_NONE, 64);
        PipeBarrier<PIPE_V>();

        Muls(tmp, g, -1.0f, 64);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, 64);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, 64);
        PipeBarrier<PIPE_V>();
        Div(tmp, g, tmp, 64);
        PipeBarrier<PIPE_V>();
        Mul(x, x, tmp, 64);
        PipeBarrier<PIPE_V>();

        Mul(tmp, x, x, 64);
        PipeBarrier<PIPE_V>();
        ReduceSum(sc, tmp, work, 64);
        PipeBarrier<PIPE_ALL>();
        float rstd = 1.0f / vec_sqrt_scalar(sc, sc.GetValue(0) * (1.0f / 64.0f) + eps);

        Muls(x, x, rstd, 64);
        PipeBarrier<PIPE_V>();
        Mul(x, x, w, 64);
        PipeBarrier<PIPE_V>();
        Cast(bf, x, RoundMode::CAST_RINT, 64);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[base], bf, cp64);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 7. ominix_rmsnorm_adaln_quant_i8_bf16 — DiT Fused GateRes + RMSNorm + AdaLN + Q8 (BF16)
// flags: bit0=DO_GATE_RES, bit1=EMIT_BF16, bit2=EMIT_I8, bit3=NO_ADALN
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_rmsnorm_adaln_quant_i8_bf16(
    GM_ADDR x_bf16, GM_ADDR delta_bf16, GM_ADDR norm_w_bf16,
    GM_ADDR shift_bf16, GM_ADDR scale_bf16, GM_ADDR gate_bf16,
    GM_ADDR adaln_idx_i32, GM_ADDR out_bf16, GM_ADDR out_i8, GM_ADDR out_sc_f32,
    int64_t T64, int64_t D64, uint64_t eps_bits, int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 6144 || (D & 15) != 0) return;

    const float eps   = bits_to_f32(static_cast<uint32_t>(eps_bits));
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool do_res   = (flags & 1LL) != 0;
    const bool emit_bf  = (flags & 2LL) != 0;
    const bool emit_i8  = (flags & 4LL) != 0;
    const bool no_adaln = (flags & 8LL) != 0;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0 = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk; if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_d16, b_xf, b_df, b_nw, b_t0, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_h16, D * 2); pipe.InitBuffer(b_d16, D * 2);
    pipe.InitBuffer(b_xf, D * 4);  pipe.InitBuffer(b_df, D * 4);
    pipe.InitBuffer(b_nw, D * 4);  pipe.InitBuffer(b_t0, D * 4);
    pipe.InitBuffer(b_i8, D);      pipe.InitBuffer(b_work, 4096);
    pipe.InitBuffer(b_sc, 64);     pipe.InitBuffer(b_scbuf, SC_BLK * 4);

    LocalTensor<bfloat16_t> u_hbf = b_h16.Get<bfloat16_t>(), u_dbf = b_d16.Get<bfloat16_t>();
    LocalTensor<half>       u_h16 = b_h16.Get<half>();
    LocalTensor<float>      u_xf = b_xf.Get<float>(), u_df = b_df.Get<float>(), u_nw = b_nw.Get<float>(), u_t0 = b_t0.Get<float>();
    LocalTensor<int8_t>     u_i8 = b_i8.Get<int8_t>();
    LocalTensor<float>      u_work = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_del, g_nw, g_sh, g_sc, g_gt, g_outbf;
    GlobalTensor<int8_t> g_outi8; GlobalTensor<float> g_outsc;
    const __gm__ int32_t *idx_ptr = reinterpret_cast<const __gm__ int32_t *>(adaln_idx_i32);

    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<int64_t>(T) * D);
    if (do_res) g_del.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(delta_bf16), static_cast<int64_t>(T) * D);
    g_nw.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_bf16), D);
    if (!no_adaln) {
        g_sh.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shift_bf16), static_cast<int64_t>(16) * D);
        g_sc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scale_bf16), static_cast<int64_t>(16) * D);
    }
    if (do_res && !no_adaln) g_gt.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_bf16), static_cast<int64_t>(16) * D);
    if (emit_bf) g_outbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<int64_t>(T) * D);
    if (emit_i8) {
        g_outi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(T) * D);
        g_outsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), T);
    }

    DataCopy(u_hbf, g_nw, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_nw, u_hbf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t row_off = static_cast<int64_t>(t) * D;
        const int64_t mod_off = static_cast<int64_t>(no_adaln ? 0 : idx_ptr[t]) * D;

        DataCopy(u_hbf, g_x[row_off], D);
        if (do_res) DataCopy(u_dbf, g_del[row_off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_hbf, RoundMode::CAST_NONE, D);
        if (do_res) {
            Cast(u_df, u_dbf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_ALL>();
            if (!no_adaln) {
                DataCopy(u_dbf, g_gt[mod_off], D);
                PipeBarrier<PIPE_ALL>();
                Cast(u_t0, u_dbf, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                Mul(u_df, u_df, u_t0, D);
                PipeBarrier<PIPE_V>();
            }
            Add(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Cast(u_hbf, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_x[row_off], u_hbf, D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_xf, u_hbf, RoundMode::CAST_NONE, D);
        }

        PipeBarrier<PIPE_V>();
        Mul(u_t0, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_t0, u_work, D);
        PipeBarrier<PIPE_ALL>();
        const float inv_rms = vec_rsqrt_scalar(u_sc, u_sc.GetValue(0) * inv_d + eps);
        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_nw, D);

        if (!no_adaln) {
            DataCopy(u_hbf, g_sc[mod_off], D);
            DataCopy(u_dbf, g_sh[mod_off], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_df, u_hbf, RoundMode::CAST_NONE, D);
            Cast(u_t0, u_dbf, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Adds(u_df, u_df, 1.0f, D);
            PipeBarrier<PIPE_V>();
            Mul(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_t0, D);
            PipeBarrier<PIPE_V>();
        }

        if (emit_bf) {
            Cast(u_hbf, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_outbf[row_off], u_hbf, D);
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            float sc = dynamic_quant_ub(u_xf, u_t0, u_h16, u_i8, u_work, u_sc, D, 1.0e-8f);
            DataCopy(g_outi8[row_off], u_i8, D);
            PipeBarrier<PIPE_ALL>();
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_outsc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK; sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp_sc{1, static_cast<uint32_t>(sc_cnt * 4), 0, 0, 0};
        DataCopyPad(g_outsc[sc_base], u_scbuf, cp_sc);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 8. ominix_rmsnorm_adaln_quant_i8_f16 — DiT Fused GateRes + RMSNorm + AdaLN + Q8 (F16)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_rmsnorm_adaln_quant_i8_f16(
    GM_ADDR x_f16, GM_ADDR delta_f16, GM_ADDR norm_w_f16,
    GM_ADDR shift_f16, GM_ADDR scale_f16, GM_ADDR gate_f16,
    GM_ADDR adaln_idx_i32, GM_ADDR out_f16, GM_ADDR out_i8, GM_ADDR out_sc_f32,
    int64_t T64, int64_t D64, uint64_t eps_bits, int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 6144 || (D & 15) != 0) return;

    const float eps   = bits_to_f32(static_cast<uint32_t>(eps_bits));
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool do_res   = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const bool emit_i8  = (flags & 4LL) != 0;
    const bool no_adaln = (flags & 8LL) != 0;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0 = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk; if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    constexpr int32_t SC_BLK = 64;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_h16, b_d16, b_xf, b_df, b_nw, b_t0, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_h16, D * 2); pipe.InitBuffer(b_d16, D * 2);
    pipe.InitBuffer(b_xf, D * 4);  pipe.InitBuffer(b_df, D * 4);
    pipe.InitBuffer(b_nw, D * 4);  pipe.InitBuffer(b_t0, D * 4);
    pipe.InitBuffer(b_i8, D);      pipe.InitBuffer(b_work, 4096);
    pipe.InitBuffer(b_sc, 64);     pipe.InitBuffer(b_scbuf, SC_BLK * 4);

    LocalTensor<half>   u_h16 = b_h16.Get<half>(), u_d16 = b_d16.Get<half>();
    LocalTensor<float>  u_xf = b_xf.Get<float>(), u_df = b_df.Get<float>(), u_nw = b_nw.Get<float>(), u_t0 = b_t0.Get<float>();
    LocalTensor<int8_t> u_i8 = b_i8.Get<int8_t>();
    LocalTensor<float>  u_work = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_x, g_del, g_nw, g_sh, g_sc, g_gt, g_out16;
    GlobalTensor<int8_t> g_outi8; GlobalTensor<float> g_outsc;
    const __gm__ int32_t *idx_ptr = reinterpret_cast<const __gm__ int32_t *>(adaln_idx_i32);

    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    if (do_res) g_del.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta_f16), static_cast<int64_t>(T) * D);
    g_nw.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(norm_w_f16), D);
    if (!no_adaln) {
        g_sh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shift_f16), static_cast<int64_t>(16) * D);
        g_sc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scale_f16), static_cast<int64_t>(16) * D);
    }
    if (do_res && !no_adaln) g_gt.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_f16), static_cast<int64_t>(16) * D);
    if (emit_f16) g_out16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(T) * D);
    if (emit_i8) {
        g_outi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(T) * D);
        g_outsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), T);
    }

    DataCopy(u_h16, g_nw, D);
    PipeBarrier<PIPE_ALL>();
    Cast(u_nw, u_h16, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t row_off = static_cast<int64_t>(t) * D;
        const int64_t mod_off = static_cast<int64_t>(no_adaln ? 0 : idx_ptr[t]) * D;

        DataCopy(u_h16, g_x[row_off], D);
        if (do_res) DataCopy(u_d16, g_del[row_off], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
        if (do_res) {
            Cast(u_df, u_d16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_ALL>();
            if (!no_adaln) {
                DataCopy(u_d16, g_gt[mod_off], D);
                PipeBarrier<PIPE_ALL>();
                Cast(u_t0, u_d16, RoundMode::CAST_NONE, D);
                PipeBarrier<PIPE_V>();
                Mul(u_df, u_df, u_t0, D);
                PipeBarrier<PIPE_V>();
            }
            Add(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_x[row_off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
        }

        PipeBarrier<PIPE_V>();
        Mul(u_t0, u_xf, u_xf, D);
        PipeBarrier<PIPE_V>();
        ReduceSum(u_sc, u_t0, u_work, D);
        PipeBarrier<PIPE_ALL>();
        const float inv_rms = vec_rsqrt_scalar(u_sc, u_sc.GetValue(0) * inv_d + eps);
        Muls(u_xf, u_xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        Mul(u_xf, u_xf, u_nw, D);

        if (!no_adaln) {
            DataCopy(u_h16, g_sc[mod_off], D);
            DataCopy(u_d16, g_sh[mod_off], D);
            PipeBarrier<PIPE_ALL>();
            Cast(u_df, u_h16, RoundMode::CAST_NONE, D);
            Cast(u_t0, u_d16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Adds(u_df, u_df, 1.0f, D);
            PipeBarrier<PIPE_V>();
            Mul(u_xf, u_xf, u_df, D);
            PipeBarrier<PIPE_V>();
            Add(u_xf, u_xf, u_t0, D);
            PipeBarrier<PIPE_V>();
        }

        if (emit_f16) {
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_out16[row_off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            float sc = dynamic_quant_ub(u_xf, u_t0, u_h16, u_i8, u_work, u_sc, D, 1.0e-8f);
            DataCopy(g_outi8[row_off], u_i8, D);
            PipeBarrier<PIPE_ALL>();
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_outsc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK; sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp_sc{1, static_cast<uint32_t>(sc_cnt * 4), 0, 0, 0};
        DataCopyPad(g_outsc[sc_base], u_scbuf, cp_sc);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 9. ominix_gate_res_bf16: x[t] += gate[idx[t]] * delta[t] (BF16)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_gate_res_bf16(
    GM_ADDR x_bf16, GM_ADDR delta_bf16, GM_ADDR gate_bf16, GM_ADDR adaln_idx_i32,
    int64_t T64, int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64), D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 6144 || (D & 15) != 0) return;
    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_d, b_g, b_xf, b_df, b_gf;
    pipe.InitBuffer(b_x, D * 2); pipe.InitBuffer(b_d, D * 2); pipe.InitBuffer(b_g, D * 2);
    pipe.InitBuffer(b_xf, D * 4); pipe.InitBuffer(b_df, D * 4); pipe.InitBuffer(b_gf, D * 4);
    LocalTensor<bfloat16_t> u_x = b_x.Get<bfloat16_t>(), u_d = b_d.Get<bfloat16_t>(), u_g = b_g.Get<bfloat16_t>();
    LocalTensor<float> u_xf = b_xf.Get<float>(), u_df = b_df.Get<float>(), u_gf = b_gf.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_d, g_g;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<int64_t>(T) * D);
    g_d.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(delta_bf16), static_cast<int64_t>(T) * D);
    g_g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_bf16), static_cast<int64_t>(16) * D);
    const __gm__ int32_t *idx_ptr = reinterpret_cast<const __gm__ int32_t *>(adaln_idx_i32);

    for (int32_t t = bid; t < T; t += bnum) {
        const int64_t ro = static_cast<int64_t>(t) * D;
        const int64_t mo = static_cast<int64_t>(idx_ptr[t]) * D;
        DataCopy(u_x, g_x[ro], D); DataCopy(u_d, g_d[ro], D); DataCopy(u_g, g_g[mo], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x, RoundMode::CAST_NONE, D);
        Cast(u_df, u_d, RoundMode::CAST_NONE, D);
        Cast(u_gf, u_g, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_df, u_df, u_gf, D);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_df, D);
        PipeBarrier<PIPE_V>();
        Cast(u_x, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_x[ro], u_x, D);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 10. ominix_gate_res_f16: x[t] += gate[idx[t]] * delta[t] (F16)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_gate_res_f16(
    GM_ADDR x_f16, GM_ADDR delta_f16, GM_ADDR gate_f16, GM_ADDR adaln_idx_i32,
    int64_t T64, int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64), D = static_cast<int32_t>(D64);
    if (T <= 0 || D <= 0 || D > 6144 || (D & 15) != 0) return;
    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_x, b_d, b_g, b_xf, b_df, b_gf;
    pipe.InitBuffer(b_x, D * 2); pipe.InitBuffer(b_d, D * 2); pipe.InitBuffer(b_g, D * 2);
    pipe.InitBuffer(b_xf, D * 4); pipe.InitBuffer(b_df, D * 4); pipe.InitBuffer(b_gf, D * 4);
    LocalTensor<half>  u_x = b_x.Get<half>(), u_d = b_d.Get<half>(), u_g = b_g.Get<half>();
    LocalTensor<float> u_xf = b_xf.Get<float>(), u_df = b_df.Get<float>(), u_gf = b_gf.Get<float>();

    GlobalTensor<half> g_x, g_d, g_g;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(T) * D);
    g_d.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delta_f16), static_cast<int64_t>(T) * D);
    g_g.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_f16), static_cast<int64_t>(16) * D);
    const __gm__ int32_t *idx_ptr = reinterpret_cast<const __gm__ int32_t *>(adaln_idx_i32);

    for (int32_t t = bid; t < T; t += bnum) {
        const int64_t ro = static_cast<int64_t>(t) * D;
        const int64_t mo = static_cast<int64_t>(idx_ptr[t]) * D;
        DataCopy(u_x, g_x[ro], D); DataCopy(u_d, g_d[ro], D); DataCopy(u_g, g_g[mo], D);
        PipeBarrier<PIPE_ALL>();
        Cast(u_xf, u_x, RoundMode::CAST_NONE, D);
        Cast(u_df, u_d, RoundMode::CAST_NONE, D);
        Cast(u_gf, u_g, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(u_df, u_df, u_gf, D);
        PipeBarrier<PIPE_V>();
        Add(u_xf, u_xf, u_df, D);
        PipeBarrier<PIPE_V>();
        Cast(u_x, u_xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_x[ro], u_x, D);
        PipeBarrier<PIPE_ALL>();
    }
}
