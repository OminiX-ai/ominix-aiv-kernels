// =============================================================================
// activations.inl — Fused Activations, Dynamic INT8 Quant & Flow-Matching (7)
//  11. ominix_swiglu_quant_i8_bf16         (unifies DS4F ClippedSwiGLU + H3 BF16 SwiGLU)
//  12. ominix_swiglu_quant_i8_f16          (unifies Qwen + Qwen-Image-2.1 + H3 F16 SwiGLU)
//  13. ominix_clamped_relu2_bf16           (Mistral-5 overflow-free relu(s*tanh(x/s))^2)
//  14. ominix_clamped_relu2_weighted_bf16  (Mistral-5 MoE top-k weighted ClampedReLU2)
//  15. ominix_bias_gelu_f16                (Qwen3-ASR/Encoders Bias + GELU tanh/erf)
//  16. ominix_euler_step_f32               (MiniMax-H3 / Flow-matching x += dt * v)
//  17. ominix_euler_step_f16               (Qwen-Image-2.1 lat_f32 += dt * pred_f16 -> lat_f16)
// =============================================================================

// -----------------------------------------------------------------------------
// 11. ominix_swiglu_quant_i8_bf16
// Supports N <= 16384 (32-aligned; automatically 2-half UB split when N > 7168).
// limit_bits: float32; if limit > 0, applies exact DS4F ClippedSwiGLU:
//   gate_c = min(gate, limit), up_c = clamp(up, -limit, limit)
// flags:
//   bit 0 (1): EMIT_I8            — write (y_i8_out, y_sc_f32_out)
//   bit 1 (2): EMIT_BF16          — write y_bf16_out
//   bit 2 (4): ROUND_BEFORE_QUANT — match aclnnClippedSwiglu BF16 rounding before quant
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_swiglu_quant_i8_bf16(
    GM_ADDR gate_up_bf16,
    GM_ADDR y_bf16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_f32_out,
    int64_t T64,
    int64_t N64,
    uint64_t limit_bits,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(N64);
    if (T <= 0 || N <= 0 || N > 16384 || (N & 31) != 0) return;

    const float limit    = bits_to_f32(static_cast<uint32_t>(limit_bits));
    const bool do_clip   = (limit > 0.0f);
    const bool emit_i8   = (flags & 1LL) != 0;
    const bool emit_bf   = (flags & 2LL) != 0;
    const bool rnd_quant = (flags & 4LL) != 0;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0 = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk; if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    const int32_t H0 = (N <= 7168) ? N : (N / 2);
    const int32_t H1 = N - H0;
    constexpr int32_t SC_BLK = 64;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_g16, b_u16, b_out0, b_out1, b_tmp, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_g16,  H0 * 2);
    pipe.InitBuffer(b_u16,  H0 * 2);
    pipe.InitBuffer(b_out0, H0 * 4);
    pipe.InitBuffer(b_out1, (H1 > 0 ? H1 : 64) * 4);
    pipe.InitBuffer(b_tmp,  H0 * 4);
    pipe.InitBuffer(b_i8,   H0);
    pipe.InitBuffer(b_work, 4096);
    pipe.InitBuffer(b_sc,   64);
    pipe.InitBuffer(b_scbuf, SC_BLK * 4);

    LocalTensor<bfloat16_t> u_gbf  = b_g16.Get<bfloat16_t>(), u_ubf = b_u16.Get<bfloat16_t>();
    LocalTensor<half>       u_g16  = b_g16.Get<half>(),       u_u16 = b_u16.Get<half>();
    LocalTensor<float>      u_out0 = b_out0.Get<float>(), u_out1 = b_out1.Get<float>(), u_tmp = b_tmp.Get<float>();
    LocalTensor<int32_t>    u_i32  = b_tmp.Get<int32_t>();
    LocalTensor<int8_t>     u_i8   = b_i8.Get<int8_t>();
    LocalTensor<float>      u_work = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<bfloat16_t> g_in, g_ybf;
    GlobalTensor<int8_t>     g_yi8;
    GlobalTensor<float>      g_ysc;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_up_bf16), static_cast<int64_t>(T) * N * 2);
    if (emit_bf) g_ybf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_bf16_out), static_cast<int64_t>(T) * N);
    if (emit_i8) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), static_cast<int64_t>(T) * N);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), T);
    }

    auto compute_half = [&](int64_t g_off, int64_t u_off, int32_t len, LocalTensor<float> &u_dst) __aicore__ -> float {
        DataCopy(u_gbf, g_in[g_off], len);
        DataCopy(u_ubf, g_in[u_off], len);
        PipeBarrier<PIPE_ALL>();
        Cast(u_dst, u_gbf, RoundMode::CAST_NONE, len); // gate
        Cast(u_tmp, u_ubf, RoundMode::CAST_NONE, len); // up
        PipeBarrier<PIPE_V>();

        if (do_clip) {
            Mins(u_dst, u_dst, limit, len);
            Mins(u_tmp, u_tmp, limit, len);
            PipeBarrier<PIPE_V>();
            Maxs(u_tmp, u_tmp, -limit, len);
            // Save clipped gate in u_gbf (BF16) or compute directly:
            // To avoid extra UB buffer, store clipped up in u_ubf? Wait: up was BF16,
            // clamp(bf16, -limit, limit) is exact in BF16 if limit is exact (10.0), or keep u_dst!
            // Better: compute gate / (1 + exp(-max(gate, -80))) using u_dst & u_gbf:
            Cast(u_ubf, u_tmp, RoundMode::CAST_RINT, len); // save clipped up in u_ubf
            PipeBarrier<PIPE_V>();
            Maxs(u_tmp, u_dst, -80.0f, len);
            PipeBarrier<PIPE_V>();
            Muls(u_tmp, u_tmp, -1.0f, len);
            PipeBarrier<PIPE_V>();
            Exp(u_tmp, u_tmp, len);
            PipeBarrier<PIPE_V>();
            Adds(u_tmp, u_tmp, 1.0f, len);
            PipeBarrier<PIPE_V>();
            Div(u_dst, u_dst, u_tmp, len); // silu(gate_c)
            PipeBarrier<PIPE_V>();
            Cast(u_tmp, u_ubf, RoundMode::CAST_NONE, len); // reload clipped up
            PipeBarrier<PIPE_V>();
            Mul(u_dst, u_dst, u_tmp, len);
            PipeBarrier<PIPE_V>();
        } else {
            // Standard SwiGLU: gate / (1 + exp(-clamp(gate, -80, 80))) * up
            Muls(u_dst, u_dst, -1.0f, len);
            PipeBarrier<PIPE_V>();
            Mins(u_dst, u_dst, 80.0f, len);
            Maxs(u_dst, u_dst, -80.0f, len);
            PipeBarrier<PIPE_V>();
            Exp(u_dst, u_dst, len);
            PipeBarrier<PIPE_V>();
            Adds(u_dst, u_dst, 1.0f, len);
            PipeBarrier<PIPE_V>();
            Div(u_tmp, u_tmp, u_dst, len);
            PipeBarrier<PIPE_V>();
            Cast(u_dst, u_gbf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Mul(u_dst, u_dst, u_tmp, len);
            PipeBarrier<PIPE_V>();
        }

        if (rnd_quant) {
            Cast(u_gbf, u_dst, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_V>();
            Cast(u_dst, u_gbf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        if (!emit_i8) return 0.0f;
        Abs(u_tmp, u_dst, len);
        PipeBarrier<PIPE_V>();
        ReduceMax(u_sc, u_tmp, u_work, len, false);
        PipeBarrier<PIPE_ALL>();
        return u_sc.GetValue(0);
    };

    auto quant_half = [&](LocalTensor<float> &u_src, int32_t len, float inv_sc, int64_t dst_off) __aicore__ {
        Muls(u_src, u_src, inv_sc, len);
        PipeBarrier<PIPE_V>();
        Maxs(u_src, u_src, -127.0f, len);
        Mins(u_src, u_src, 127.0f, len);
        PipeBarrier<PIPE_V>();
        Cast(u_i32, u_src, RoundMode::CAST_RINT, len);
        PipeBarrier<PIPE_V>();
        Cast(u_src, u_i32, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Cast(u_g16, u_src, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Cast(u_i8, u_g16, RoundMode::CAST_RINT, len);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_yi8[dst_off], u_i8, len);
        PipeBarrier<PIPE_ALL>();
    };

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t bi = static_cast<int64_t>(t) * N * 2;
        const int64_t bo = static_cast<int64_t>(t) * N;
        float m0 = compute_half(bi, bi + N, H0, u_out0);
        float m1 = (H1 > 0) ? compute_half(bi + H0, bi + N + H0, H1, u_out1) : 0.0f;
        if (emit_bf) {
            Cast(u_gbf, u_out0, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_ybf[bo], u_gbf, H0);
            if (H1 > 0) {
                Cast(u_ubf, u_out1, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_ybf[bo + H0], u_ubf, H1);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            float amax = (m0 > m1) ? m0 : m1;
            float sc = amax / 127.0f;
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            quant_half(u_out0, H0, inv_sc, bo);
            if (H1 > 0) quant_half(u_out1, H1, inv_sc, bo + H0);
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_ysc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK; sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp_sc{1, static_cast<uint32_t>(sc_cnt * 4), 0, 0, 0};
        DataCopyPad(g_ysc[sc_base], u_scbuf, cp_sc);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 12. ominix_swiglu_quant_i8_f16
// Supports N <= 16384 (32-aligned; automatically 2-half UB split when N > 7168).
// Unifies Qwen3-ASR/TTS, Qwen-Image-2.1 (N=12288), and MiniMax-H3 (N=14336)!
// flags: bit0=EMIT_I8, bit1=EMIT_F16, bit2=ROUND_BEFORE_QUANT
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_swiglu_quant_i8_f16(
    GM_ADDR gate_up_f16,
    GM_ADDR y_f16_out,
    GM_ADDR y_i8_out,
    GM_ADDR y_sc_f32_out,
    int64_t T64,
    int64_t N64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(N64);
    if (T <= 0 || N <= 0 || N > 16384 || (N & 31) != 0) return;

    const bool emit_i8   = (flags & 1LL) != 0;
    const bool emit_f16  = (flags & 2LL) != 0;
    const bool rnd_quant = (flags & 4LL) != 0;

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    const int32_t chunk = ((T + bnum - 1) / bnum + 7) & ~7;
    const int32_t t0 = bid * chunk;
    if (t0 >= T) return;
    int32_t t1 = t0 + chunk; if (t1 > T) t1 = T;
    const int32_t my_n = t1 - t0;

    const int32_t H0 = (N <= 7168) ? N : (N / 2);
    const int32_t H1 = N - H0;
    constexpr int32_t SC_BLK = 64;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_g16, b_u16, b_out0, b_out1, b_tmp, b_i8, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_g16,  H0 * 2);
    pipe.InitBuffer(b_u16,  H0 * 2);
    pipe.InitBuffer(b_out0, H0 * 4);
    pipe.InitBuffer(b_out1, (H1 > 0 ? H1 : 64) * 4);
    pipe.InitBuffer(b_tmp,  H0 * 4);
    pipe.InitBuffer(b_i8,   H0);
    pipe.InitBuffer(b_work, 4096);
    pipe.InitBuffer(b_sc,   64);
    pipe.InitBuffer(b_scbuf, SC_BLK * 4);

    LocalTensor<half>    u_g16  = b_g16.Get<half>(), u_u16 = b_u16.Get<half>();
    LocalTensor<float>   u_out0 = b_out0.Get<float>(), u_out1 = b_out1.Get<float>(), u_tmp = b_tmp.Get<float>();
    LocalTensor<int32_t> u_i32  = b_tmp.Get<int32_t>();
    LocalTensor<int8_t>  u_i8   = b_i8.Get<int8_t>();
    LocalTensor<float>   u_work = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_in, g_yf16;
    GlobalTensor<int8_t> g_yi8;
    GlobalTensor<float>  g_ysc;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_up_f16), static_cast<int64_t>(T) * N * 2);
    if (emit_f16) g_yf16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_f16_out), static_cast<int64_t>(T) * N);
    if (emit_i8) {
        g_yi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y_i8_out), static_cast<int64_t>(T) * N);
        g_ysc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_sc_f32_out), T);
    }

    auto compute_half = [&](int64_t g_off, int64_t u_off, int32_t len, LocalTensor<float> &u_dst) __aicore__ -> float {
        DataCopy(u_g16, g_in[g_off], len);
        DataCopy(u_u16, g_in[u_off], len);
        PipeBarrier<PIPE_ALL>();
        Cast(u_dst, u_g16, RoundMode::CAST_NONE, len);
        Cast(u_tmp, u_u16, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Muls(u_dst, u_dst, -1.0f, len);
        PipeBarrier<PIPE_V>();
        Mins(u_dst, u_dst, 80.0f, len);
        Maxs(u_dst, u_dst, -80.0f, len);
        PipeBarrier<PIPE_V>();
        Exp(u_dst, u_dst, len);
        PipeBarrier<PIPE_V>();
        Adds(u_dst, u_dst, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Div(u_tmp, u_tmp, u_dst, len);
        PipeBarrier<PIPE_V>();
        Cast(u_dst, u_g16, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Mul(u_dst, u_dst, u_tmp, len);
        PipeBarrier<PIPE_V>();
        if (rnd_quant) {
            Cast(u_g16, u_dst, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_V>();
            Cast(u_dst, u_g16, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        if (!emit_i8) return 0.0f;
        Abs(u_tmp, u_dst, len);
        PipeBarrier<PIPE_V>();
        ReduceMax(u_sc, u_tmp, u_work, len, false);
        PipeBarrier<PIPE_ALL>();
        return u_sc.GetValue(0);
    };

    auto quant_half = [&](LocalTensor<float> &u_src, int32_t len, float inv_sc, int64_t dst_off) __aicore__ {
        Muls(u_src, u_src, inv_sc, len);
        PipeBarrier<PIPE_V>();
        Maxs(u_src, u_src, -127.0f, len);
        Mins(u_src, u_src, 127.0f, len);
        PipeBarrier<PIPE_V>();
        Cast(u_i32, u_src, RoundMode::CAST_RINT, len);
        PipeBarrier<PIPE_V>();
        Cast(u_src, u_i32, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Cast(u_g16, u_src, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Cast(u_i8, u_g16, RoundMode::CAST_RINT, len);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_yi8[dst_off], u_i8, len);
        PipeBarrier<PIPE_ALL>();
    };

    int32_t sc_cnt = 0, sc_base = t0;
    for (int32_t i = 0; i < my_n; ++i) {
        const int32_t t = t0 + i;
        const int64_t bi = static_cast<int64_t>(t) * N * 2;
        const int64_t bo = static_cast<int64_t>(t) * N;
        float m0 = compute_half(bi, bi + N, H0, u_out0);
        float m1 = (H1 > 0) ? compute_half(bi + H0, bi + N + H0, H1, u_out1) : 0.0f;
        if (emit_f16) {
            Cast(u_g16, u_out0, RoundMode::CAST_RINT, H0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_yf16[bo], u_g16, H0);
            if (H1 > 0) {
                Cast(u_u16, u_out1, RoundMode::CAST_RINT, H1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_yf16[bo + H0], u_u16, H1);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            float amax = (m0 > m1) ? m0 : m1;
            float sc = amax / 127.0f;
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            quant_half(u_out0, H0, inv_sc, bo);
            if (H1 > 0) quant_half(u_out1, H1, inv_sc, bo + H0);
            u_scbuf.SetValue(sc_cnt++, sc);
            if (sc_cnt == SC_BLK) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_ysc[sc_base], u_scbuf, SC_BLK);
                PipeBarrier<PIPE_ALL>();
                sc_base += SC_BLK; sc_cnt = 0;
            }
        }
    }
    if (emit_i8 && sc_cnt > 0) {
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp_sc{1, static_cast<uint32_t>(sc_cnt * 4), 0, 0, 0};
        DataCopyPad(g_ysc[sc_base], u_scbuf, cp_sc);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 13. ominix_clamped_relu2_bf16: overflow-free relu(scale * tanh(x / scale))^2
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_clamped_relu2_bf16(
    GM_ADDR x_bf16,
    GM_ADDR out_bf16,
    int64_t N64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t N = N64;
    if (N <= 0) return;
    const float s = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const float inv_s_neg2 = -2.0f / s;
    const float max_x = 20.0f * s;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t CHUNK = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_bf, b_x, b_e, b_num, b_den;
    pipe.InitBuffer(b_bf,  CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_x,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_e,   CHUNK * sizeof(float));
    pipe.InitBuffer(b_num, CHUNK * sizeof(float));
    pipe.InitBuffer(b_den, CHUNK * sizeof(float));

    LocalTensor<bfloat16_t> bf  = b_bf.Get<bfloat16_t>();
    LocalTensor<float>      x   = b_x.Get<float>();
    LocalTensor<float>      e   = b_e.Get<float>();
    LocalTensor<float>      num = b_num.Get<float>();
    LocalTensor<float>      den = b_den.Get<float>();

    GlobalTensor<bfloat16_t> g_in, g_out;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(N));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(N));
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    int64_t total_chunks = (N + CHUNK - 1) / CHUNK;
    for (int64_t c = blk_idx; c < total_chunks; c += blk_dim) {
        int64_t off  = c * CHUNK;
        int32_t len  = static_cast<int32_t>((N - off < CHUNK) ? (N - off) : CHUNK);
        int32_t vlen = ((len + 63) / 64) * 64;
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};

        DataCopyPad(bf, g_in[off], cp, pad_bf);
        PipeBarrier<PIPE_ALL>();
        Cast(x, bf, RoundMode::CAST_NONE, vlen);
        PipeBarrier<PIPE_V>();

        Maxs(x, x, 0.0f, vlen);
        PipeBarrier<PIPE_V>();
        Mins(x, x, max_x, vlen);
        PipeBarrier<PIPE_V>();
        Muls(e, x, inv_s_neg2, vlen);
        PipeBarrier<PIPE_V>();
        Exp(e, e, vlen);
        PipeBarrier<PIPE_V>();

        Muls(num, e, -1.0f, vlen);
        Adds(den, e, 1.0f, vlen);
        PipeBarrier<PIPE_V>();
        Adds(num, num, 1.0f, vlen);
        PipeBarrier<PIPE_V>();
        Div(x, num, den, vlen);
        PipeBarrier<PIPE_V>();
        Muls(x, x, s, vlen);
        PipeBarrier<PIPE_V>();
        Mul(x, x, x, vlen);
        PipeBarrier<PIPE_V>();

        Cast(bf, x, RoundMode::CAST_RINT, vlen);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[off], bf, cp);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 14. ominix_clamped_relu2_weighted_bf16: clamped_relu2(x[k]) * topk_w[tok_idx, k]
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_clamped_relu2_weighted_bf16(
    GM_ADDR x_bf16,      // [K_top, H_loc] BF16
    GM_ADDR topk_w_f32,  // [T, K_top] F32
    GM_ADDR out_bf16,    // [K_top, H_loc] BF16
    int64_t tok_idx,
    int64_t K_top64,
    int64_t H_loc64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t K_top = static_cast<int32_t>(K_top64);
    const int32_t H_loc = static_cast<int32_t>(H_loc64);
    if (K_top <= 0 || K_top > 16 || H_loc <= 0) return;

    const float scale = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const float inv_neg2 = -2.0f / scale;
    const float max_x = 20.0f * scale;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t CHUNK = 2048;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_bf, b_x, b_e, b_d, b_w;
    pipe.InitBuffer(b_bf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_x,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_e,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_d,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_w,  64);

    LocalTensor<bfloat16_t> bf   = b_bf.Get<bfloat16_t>();
    LocalTensor<float>      xf   = b_x.Get<float>();
    LocalTensor<float>      ef   = b_e.Get<float>();
    LocalTensor<float>      df   = b_d.Get<float>();
    LocalTensor<float>      w_ub = b_w.Get<float>();

    GlobalTensor<bfloat16_t> g_x, g_out;
    GlobalTensor<float>      g_w;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(K_top) * H_loc);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(K_top) * H_loc);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_f32), static_cast<uint64_t>(tok_idx + 1) * K_top);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};
    DataCopyExtParams cp_w{1, static_cast<uint32_t>(K_top * 4), 0, 0, 0};
    DataCopyPad(w_ub, g_w[static_cast<uint64_t>(tok_idx) * K_top], cp_w, pad_f);
    PipeBarrier<PIPE_ALL>();

    float ws[16];
    for (int32_t k = 0; k < K_top; ++k) ws[k] = w_ub.GetValue(k);

    for (int32_t k = blk_idx; k < K_top; k += blk_dim) {
        const float wk = ws[k];
        for (int32_t c0 = 0; c0 < H_loc; c0 += CHUNK) {
            const int32_t len = (H_loc - c0 < CHUNK) ? (H_loc - c0) : CHUNK;
            const int32_t pad_len = (len + 15) & ~15;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPad(bf, g_x[static_cast<uint64_t>(k) * H_loc + c0], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(xf, bf, RoundMode::CAST_NONE, pad_len);
            PipeBarrier<PIPE_V>();
            Maxs(xf, xf, 0.0f, pad_len);
            PipeBarrier<PIPE_V>();
            Mins(xf, xf, max_x, pad_len);
            PipeBarrier<PIPE_V>();
            Muls(ef, xf, inv_neg2, pad_len);
            PipeBarrier<PIPE_V>();
            Exp(ef, ef, pad_len);
            PipeBarrier<PIPE_V>();
            Adds(df, ef, 1.0f, pad_len);
            Muls(ef, ef, -1.0f, pad_len);
            PipeBarrier<PIPE_V>();
            Adds(ef, ef, 1.0f, pad_len);
            PipeBarrier<PIPE_V>();
            Div(xf, ef, df, pad_len);
            PipeBarrier<PIPE_V>();
            Muls(xf, xf, scale, pad_len);
            PipeBarrier<PIPE_V>();
            Mul(xf, xf, xf, pad_len);
            PipeBarrier<PIPE_V>();
            Cast(bf, xf, RoundMode::CAST_RINT, pad_len);
            PipeBarrier<PIPE_V>();
            Cast(xf, bf, RoundMode::CAST_NONE, pad_len);
            PipeBarrier<PIPE_V>();
            Muls(xf, xf, wk, pad_len);
            PipeBarrier<PIPE_V>();
            Cast(bf, xf, RoundMode::CAST_RINT, pad_len);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_out[static_cast<uint64_t>(k) * H_loc + c0], bf, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// -----------------------------------------------------------------------------
// 15. ominix_bias_gelu_f16: In-place [rows, cols] F16 optional Bias + GELU (tanh/erf)
// flags: bit0=ADD_BIAS, bit1=GELU_TANH, bit2=GELU_ERF
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_bias_gelu_f16(
    GM_ADDR x_f16,
    GM_ADDR bias_f16,
    int64_t rows64,
    int64_t cols64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t rows = static_cast<int32_t>(rows64);
    const int32_t cols = static_cast<int32_t>(cols64);
    if (rows <= 0 || cols <= 0) return;

    const bool add_bias  = (flags & 1LL) != 0;
    const bool gelu_tanh = (flags & 2LL) != 0;
    const bool gelu_erf  = (flags & 4LL) != 0;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    constexpr int32_t CHUNK = 2048;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_x16, buf_b16, buf_xf, buf_bf, buf_t1, buf_t2, buf_t3;
    pipe.InitBuffer(buf_x16, CHUNK * sizeof(half));
    pipe.InitBuffer(buf_b16, CHUNK * sizeof(half));
    pipe.InitBuffer(buf_xf,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_bf,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_t1,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_t2,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_t3,  CHUNK * sizeof(float));

    LocalTensor<half>  u_x16 = buf_x16.Get<half>();
    LocalTensor<half>  u_b16 = buf_b16.Get<half>();
    LocalTensor<float> u_xf  = buf_xf.Get<float>();
    LocalTensor<float> u_bf  = buf_bf.Get<float>();
    LocalTensor<float> u_t1  = buf_t1.Get<float>();
    LocalTensor<float> u_t2  = buf_t2.Get<float>();
    LocalTensor<float> u_t3  = buf_t3.Get<float>();

    GlobalTensor<half> g_x, g_b;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_f16), static_cast<int64_t>(rows) * cols);
    if (add_bias) g_b.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bias_f16), cols);

    for (int32_t r = blk_idx; r < rows; r += blk_dim) {
        const int64_t row_off = static_cast<int64_t>(r) * cols;
        for (int32_t c = 0; c < cols; c += CHUNK) {
            int32_t n = cols - c;
            if (n > CHUNK) n = CHUNK;

            DataCopy(u_x16, g_x[row_off + c], n);
            if (add_bias) DataCopy(u_b16, g_b[c], n);
            PipeBarrier<PIPE_ALL>();

            Cast(u_xf, u_x16, RoundMode::CAST_NONE, n);
            if (add_bias) {
                Cast(u_bf, u_b16, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                Add(u_xf, u_xf, u_bf, n);
            }
            PipeBarrier<PIPE_V>();

            if (gelu_tanh) {
                Mul(u_t1, u_xf, u_xf, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t1, u_t1, u_xf, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, 0.044715f, n);
                PipeBarrier<PIPE_V>();
                Add(u_t1, u_t1, u_xf, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, 1.5957691216f, n);
                PipeBarrier<PIPE_V>();
                Maxs(u_t1, u_t1, -80.0f, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, -1.0f, n);
                PipeBarrier<PIPE_V>();
                Exp(u_t1, u_t1, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t1, u_t1, 1.0f, n);
                PipeBarrier<PIPE_V>();
                Div(u_xf, u_xf, u_t1, n);
                PipeBarrier<PIPE_V>();
            } else if (gelu_erf) {
                Abs(u_t1, u_xf, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, 0.7071067811865475f, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t2, u_t1, 0.3275911f, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t2, u_t2, 1.0f, n);
                PipeBarrier<PIPE_V>();
                Duplicate(u_bf, 1.0f, n);
                PipeBarrier<PIPE_V>();
                Div(u_t2, u_bf, u_t2, n);
                PipeBarrier<PIPE_V>();

                Muls(u_t3, u_t2, 1.061405429f, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t3, u_t3, -1.453152027f, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t2, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t3, u_t3, 1.421413741f, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t2, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t3, u_t3, -0.284496736f, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t2, n);
                PipeBarrier<PIPE_V>();
                Adds(u_t3, u_t3, 0.254829592f, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t2, n);
                PipeBarrier<PIPE_V>();

                Mul(u_t1, u_t1, u_t1, n);
                PipeBarrier<PIPE_V>();
                Mins(u_t1, u_t1, 80.0f, n);
                PipeBarrier<PIPE_V>();
                Muls(u_t1, u_t1, -1.0f, n);
                PipeBarrier<PIPE_V>();
                Exp(u_t1, u_t1, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t3, u_t3, u_t1, n);
                PipeBarrier<PIPE_V>();

                Sub(u_t1, u_bf, u_t3, n);
                Abs(u_t2, u_xf, n);
                PipeBarrier<PIPE_V>();
                Mul(u_t1, u_t2, u_t1, n);
                PipeBarrier<PIPE_V>();
                Add(u_xf, u_xf, u_t1, n);
                PipeBarrier<PIPE_V>();
                Muls(u_xf, u_xf, 0.5f, n);
                PipeBarrier<PIPE_V>();
            }

            Cast(u_x16, u_xf, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_x[row_off + c], u_x16, n);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// -----------------------------------------------------------------------------
// 16. ominix_euler_step_f32: x_f32 += coeff_v * v_f32
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_euler_step_f32(
    GM_ADDR x_f32,
    GM_ADDR v_f32,
    int64_t N64,
    uint64_t coeff_v_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t N = static_cast<int32_t>(N64);
    if (N <= 0) return;
    const float cv = bits_to_f32(static_cast<uint32_t>(coeff_v_bits));

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    constexpr int32_t TILE = 4096;
    TPipe pipe;
    TBuf<TPosition::VECCALC> bx, bv;
    pipe.InitBuffer(bx, TILE * sizeof(float));
    pipe.InitBuffer(bv, TILE * sizeof(float));
    LocalTensor<float> ux = bx.Get<float>(), uv = bv.Get<float>();

    GlobalTensor<float> gx, gv;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_f32), N);
    gv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_f32), N);

    const int32_t nt = (N + TILE - 1) / TILE;
    for (int32_t ti = bid; ti < nt; ti += bnum) {
        const int32_t off  = ti * TILE;
        int32_t len = N - off; if (len > TILE) len = TILE;
        const int32_t alen = (len + 7) & ~7;
        DataCopy(ux, gx[off], alen);
        DataCopy(uv, gv[off], alen);
        PipeBarrier<PIPE_ALL>();
        Axpy(ux, uv, cv, alen);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gx[off], ux, alen);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 17. ominix_euler_step_f16: lat_f32 += dt * f32(pred_f16); lat_f16_out = f16(lat_f32)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_euler_step_f16(
    GM_ADDR lat_f32,
    GM_ADDR pred_f16,
    GM_ADDR lat_f16_out,
    int64_t N64,
    uint64_t dt_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t N = static_cast<int32_t>(N64);
    if (N <= 0) return;
    const float dt = bits_to_f32(static_cast<uint32_t>(dt_bits));

    const int32_t bid = static_cast<int32_t>(GetBlockIdx()), bnum = static_cast<int32_t>(GetBlockNum());
    constexpr int32_t TILE = 4096;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_lf, b_pf, b_h16;
    pipe.InitBuffer(b_lf,  TILE * sizeof(float));
    pipe.InitBuffer(b_pf,  TILE * sizeof(float));
    pipe.InitBuffer(b_h16, TILE * sizeof(half));

    LocalTensor<float> u_lf  = b_lf.Get<float>();
    LocalTensor<float> u_pf  = b_pf.Get<float>();
    LocalTensor<half>  u_h16 = b_h16.Get<half>();

    GlobalTensor<float> g_lf;
    GlobalTensor<half>  g_p16, g_l16;
    g_lf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lat_f32), N);
    g_p16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(pred_f16), N);
    g_l16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(lat_f16_out), N);

    const int32_t n_tiles = (N + TILE - 1) / TILE;
    for (int32_t ti = bid; ti < n_tiles; ti += bnum) {
        const int32_t off  = ti * TILE;
        int32_t len = N - off; if (len > TILE) len = TILE;
        const int32_t alen = (len + 15) & ~15;
        DataCopy(u_lf,  g_lf[off],  alen);
        DataCopy(u_h16, g_p16[off], alen);
        PipeBarrier<PIPE_ALL>();
        Cast(u_pf, u_h16, RoundMode::CAST_NONE, alen);
        PipeBarrier<PIPE_V>();
        Axpy(u_lf, u_pf, dt, alen);
        PipeBarrier<PIPE_V>();
        Cast(u_h16, u_lf, RoundMode::CAST_RINT, alen);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g_lf[off],  u_lf,  alen);
        DataCopy(g_l16[off], u_h16, alen);
        PipeBarrier<PIPE_ALL>();
    }
}
