// =============================================================================
// mxfp4_ssm.inl — OCP MXFP4 Quantization & Linear-Attention/SSM Kernels (3)
//  23. ominix_causal_conv1d_silu_bf16
//  24. ominix_mxfp4_dequant_bf16
//  25. ominix_mxfp4_gemv_fused_bf16
// =============================================================================

// -----------------------------------------------------------------------------
// 23. ominix_causal_conv1d_silu_bf16
// Zero-copy strided causal depthwise Conv1D (k=4) + SiLU + state update
//   state_in_bf16:  [3, C] BF16
//   x_bf16:         [T, X_STRIDE] BF16 (reads channels [0..C))
//   weight_bf16:    [C, 4] BF16
//   out_bf16:       [T, C] BF16
//   state_out_bf16: [3, C] BF16
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_causal_conv1d_silu_bf16(
    GM_ADDR state_in_bf16,
    GM_ADDR x_bf16,
    GM_ADDR weight_bf16,
    GM_ADDR out_bf16,
    GM_ADDR state_out_bf16,
    int64_t T64,
    int64_t C64,
    int64_t X_STRIDE64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T        = static_cast<int32_t>(T64);
    const int32_t C        = static_cast<int32_t>(C64);
    const int32_t X_STRIDE = static_cast<int32_t>(X_STRIDE64);
    if (T <= 0 || C <= 0 || X_STRIDE < C) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();

    // Work on independent channel ranges. Each tile needs just three
    // preceding inputs, not any preceding output. Keep the history in BF16
    // so even T=1/2 and aliased state_in/state_out preserve the original bits.
    constexpr int32_t CHUNK = 128;
    constexpr int32_t TILE = 32;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_wraw, b_wf, b_w, b_idx, b_in, b_x, b_y, b_tmp, b_out;
    pipe.InitBuffer(b_wraw, 4 * CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_wf,   4 * CHUNK * sizeof(float));
    pipe.InitBuffer(b_w,    4 * CHUNK * sizeof(float));
    pipe.InitBuffer(b_idx,  CHUNK * sizeof(int32_t));
    pipe.InitBuffer(b_in,   (TILE + 3) * CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_x,    (TILE + 3) * CHUNK * sizeof(float));
    pipe.InitBuffer(b_y,    TILE * CHUNK * sizeof(float));
    pipe.InitBuffer(b_tmp,  TILE * CHUNK * sizeof(float));
    pipe.InitBuffer(b_out,  TILE * CHUNK * sizeof(bfloat16_t));

    LocalTensor<bfloat16_t> wraw = b_wraw.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> in = b_in.Get<bfloat16_t>(), out = b_out.Get<bfloat16_t>();
    LocalTensor<float> wf = b_wf.Get<float>(), w = b_w.Get<float>();
    LocalTensor<float> x = b_x.Get<float>(), y = b_y.Get<float>(), tmp = b_tmp.Get<float>();
    LocalTensor<int32_t> idx = b_idx.Get<int32_t>();
    LocalTensor<uint32_t> offsets = idx.ReinterpretCast<uint32_t>();
    CreateVecIndex(idx, int32_t(0), CHUNK);
    PipeBarrier<PIPE_V>();
    ShiftLeft(idx, idx, int32_t(4), CHUNK);
    PipeBarrier<PIPE_V>();

    GlobalTensor<bfloat16_t> g_sin, g_sout, g_x, g_out, g_w;
    g_sin.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state_in_bf16), static_cast<uint64_t>(3) * C);
    g_sout.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state_out_bf16), static_cast<uint64_t>(3) * C);
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * X_STRIDE);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * C);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight_bf16), static_cast<uint64_t>(C) * 4);
    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, static_cast<bfloat16_t>(0)};
    const int32_t n_chunks = (C + CHUNK - 1) / CHUNK;
    for (int32_t ch = blk_idx; ch < n_chunks; ch += blk_dim) {
        const int32_t c0 = ch * CHUNK;
        const int32_t len = (C - c0 < CHUNK) ? (C - c0) : CHUNK;
        // GM gaps are bytes. UB gaps are 32-byte blocks after DMA padding.
        const uint32_t ub_gap = (CHUNK - ((len + 15) & ~15)) / 16;
        const uint32_t row_bytes = len * 2;
        const uint32_t state_gap = (C - len) * 2;
        const uint32_t x_gap = (X_STRIDE - len) * 2;
        DataCopyExtParams cp_w{1, row_bytes * 4, 0, 0, 0};
        DataCopyExtParams cp_s{3, row_bytes, state_gap, ub_gap, 0};
        DataCopyPad(wraw, g_w[static_cast<uint64_t>(c0) * 4], cp_w, pad);
        DataCopyPad(in, g_sin[c0], cp_s, pad);
        for (int32_t t = 0; t < T; t += TILE) {
            const int32_t rows = T - t < TILE ? T - t : TILE;
            const int32_t n = rows * CHUNK;
            const int32_t start = t == 0 ? 0 : t - 3;
            const int32_t halo = t == 0 ? 0 : 3;
            DataCopyExtParams cp_x{static_cast<uint16_t>(rows + halo), row_bytes, x_gap, ub_gap, 0};
            DataCopyPad(in[(3 - halo) * CHUNK], g_x[static_cast<uint64_t>(start) * X_STRIDE + c0], cp_x, pad);
            PipeBarrier<PIPE_ALL>();
            if (t == 0) {
                Cast(wf, wraw, RoundMode::CAST_NONE, len * 4);
                PipeBarrier<PIPE_V>();
                for (int k = 0; k < 4; ++k) {
                    Gather(w[k * CHUNK], wf, offsets, static_cast<uint32_t>(k * 4), static_cast<uint32_t>(len));
                }
            }
            Cast(x, in, RoundMode::CAST_NONE, n + 3 * CHUNK);
            PipeBarrier<PIPE_V>();

            // Broadcast the same 64 channel weights across all timesteps.
            // Accumulate the four products in the original FP32 order.
            BinaryRepeatParams rep{1, 1, 1, CHUNK / 8, CHUNK / 8, 0};
            for (int k = 0; k < 4; ++k) {
                LocalTensor<float> dst = k == 0 ? y : tmp;
                for (int i = 0; i < CHUNK; i += 64) {
                    Mul(dst[i], x[k * CHUNK + i], w[k * CHUNK + i], 64, static_cast<uint8_t>(rows), rep);
                }
                PipeBarrier<PIPE_V>();
                if (k > 0) {
                    Add(y, y, tmp, n);
                    PipeBarrier<PIPE_V>();
                }
            }
            Muls(tmp, y, -1.0f, n);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, n);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, 1.0f, n);
            PipeBarrier<PIPE_V>();
            Div(tmp, y, tmp, n);
            PipeBarrier<PIPE_V>();
            Cast(out, tmp, RoundMode::CAST_RINT, n);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp_y{static_cast<uint16_t>(rows), row_bytes, ub_gap, state_gap, 0};
            DataCopyPad(g_out[static_cast<uint64_t>(t) * C + c0], out, cp_y);
            if (t + rows == T) {
                DataCopyExtParams cp_next{3, row_bytes, ub_gap, state_gap, 0};
                DataCopyPad(g_sout[c0], in[n], cp_next);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// -----------------------------------------------------------------------------
// 24. ominix_mxfp4_dequant_bf16
// Software-pipelined OCP MXFP4 (E2M1 + E8M0) -> BF16 dequantization (630 GB/s on 910B)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_mxfp4_dequant_bf16(
    GM_ADDR w_u8,
    GM_ADDR scale_u8,
    GM_ADDR out_bf16,
    int64_t N64,
    int64_t K64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int64_t total_elems = N64 * K64;
    if (total_elems <= 0 || (K64 % 32) != 0) return;

    const int64_t total_groups = total_elems / 32;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int64_t grp_per_blk = (total_groups + blk_dim - 1) / blk_dim;
    const int64_t g_begin = static_cast<int64_t>(blk_idx) * grp_per_blk;
    int64_t g_end = g_begin + grp_per_blk;
    if (g_end > total_groups) g_end = total_groups;
    if (g_begin >= g_end) return;

    constexpr int32_t G_TILE = 192;
    constexpr int32_t E_TILE = G_TILE * 32;
    constexpr int32_t B_TILE = E_TILE / 2;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TQue<QuePosition::VECOUT, 2> q_out;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;

    pipe.InitBuffer(q_w, 2, B_TILE);
    pipe.InitBuffer(q_s, 2, G_TILE);
    pipe.InitBuffer(q_out, 2, E_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(b_lut_p, 256 * sizeof(uint32_t));
    pipe.InitBuffer(b_lut_e, 256 * sizeof(float));
    pipe.InitBuffer(b_th,    B_TILE * sizeof(half));
    pipe.InitBuffer(b_oi32,  B_TILE * sizeof(int32_t));
    pipe.InitBuffer(b_unp,   B_TILE * sizeof(uint32_t));
    pipe.InitBuffer(b_wf,    E_TILE * sizeof(float));
    pipe.InitBuffer(b_sh,    G_TILE * sizeof(half));
    pipe.InitBuffer(b_soi32, G_TILE * sizeof(int32_t));
    pipe.InitBuffer(b_sf,    G_TILE * sizeof(float));
    pipe.InitBuffer(b_sexp,  E_TILE * sizeof(float));

    LocalTensor<uint32_t> lut_pair_u32 = b_lut_p.Get<uint32_t>();
    LocalTensor<float>    lut_e8m0_f32 = b_lut_e.Get<float>();
    LocalTensor<half>     tmp_h        = b_th.Get<half>();
    LocalTensor<int32_t>  offs_i32     = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t> offs_u32     = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t> unpacked_u32 = b_unp.Get<uint32_t>();
    LocalTensor<half>     unpacked_h   = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float>    w_f32        = b_wf.Get<float>();
    LocalTensor<half>     s_h          = b_sh.Get<half>();
    LocalTensor<int32_t>  s_offs_i32   = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t> s_offs_u32   = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float>    s_f32        = b_sf.Get<float>();
    LocalTensor<float>    s_exp        = b_sexp.Get<float>();

    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<uint8_t>    g_w, g_s;
    GlobalTensor<bfloat16_t> g_out;
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(w_u8), static_cast<uint64_t>(total_elems / 2));
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scale_u8), static_cast<uint64_t>(total_groups));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(total_elems));

    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};

#define OMINIX_DEQ_ISSUE_LOAD(G0_VAL) do { \
        const int64_t _g0 = (G0_VAL); \
        const int32_t _ng = static_cast<int32_t>((g_end - _g0 < G_TILE) ? (g_end - _g0) : G_TILE); \
        LocalTensor<uint8_t> _wu8 = q_w.AllocTensor<uint8_t>(); \
        LocalTensor<uint8_t> _su8 = q_s.AllocTensor<uint8_t>(); \
        if (_ng == G_TILE) { \
            DataCopy(_wu8, g_w[static_cast<uint64_t>(_g0) * 16], B_TILE); \
            DataCopy(_su8, g_s[static_cast<uint64_t>(_g0)], G_TILE); \
        } else { \
            DataCopyExtParams _cpw{1, static_cast<uint32_t>(_ng * 16), 0, 0, 0}; \
            DataCopyExtParams _cps{1, static_cast<uint32_t>(_ng), 0, 0, 0}; \
            DataCopyPad(_wu8, g_w[static_cast<uint64_t>(_g0) * 16], _cpw, pad_u8); \
            DataCopyPad(_su8, g_s[static_cast<uint64_t>(_g0)], _cps, pad_u8); \
        } \
        q_w.EnQue(_wu8); \
        q_s.EnQue(_su8); \
    } while (0)

    OMINIX_DEQ_ISSUE_LOAD(g_begin);

    for (int64_t g0 = g_begin; g0 < g_end; g0 += G_TILE) {
        const int64_t g_next = g0 + G_TILE;
        if (g_next < g_end) OMINIX_DEQ_ISSUE_LOAD(g_next);

        const int32_t n_grp     = static_cast<int32_t>((g_end - g0 < G_TILE) ? (g_end - g0) : G_TILE);
        const int32_t n_elems   = n_grp * 32;
        const int32_t n_bytes   = n_grp * 16;
        const int32_t n_grp_pad = (n_grp + 31) & ~31;

        LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
        LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();
        LocalTensor<bfloat16_t> out_bf = q_out.AllocTensor<bfloat16_t>();

        Cast(tmp_h, in_w, RoundMode::CAST_NONE, n_bytes);
        PipeBarrier<PIPE_V>();
        Muls(tmp_h, tmp_h, static_cast<half>(4.0f), n_bytes);
        PipeBarrier<PIPE_V>();
        Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, n_bytes);
        PipeBarrier<PIPE_V>();
        Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(n_bytes));
        PipeBarrier<PIPE_V>();
        Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, n_elems);

        Cast(s_h, in_s, RoundMode::CAST_NONE, n_grp_pad);
        PipeBarrier<PIPE_V>();
        Muls(s_h, s_h, static_cast<half>(4.0f), n_grp_pad);
        PipeBarrier<PIPE_V>();
        Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, n_grp_pad);
        PipeBarrier<PIPE_V>();
        Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(n_grp_pad));
        PipeBarrier<PIPE_V>();
        brcb_expand_32x(s_exp, s_f32, n_grp_pad);
        PipeBarrier<PIPE_V>();

        Mul(w_f32, w_f32, s_exp, n_elems);
        PipeBarrier<PIPE_V>();
        Cast(out_bf, w_f32, RoundMode::CAST_RINT, n_elems);

        q_w.FreeTensor(in_w);
        q_s.FreeTensor(in_s);
        q_out.EnQue(out_bf);

        LocalTensor<bfloat16_t> out_ready = q_out.DeQue<bfloat16_t>();
        if (n_grp == G_TILE) {
            DataCopy(g_out[static_cast<uint64_t>(g0) * 32], out_ready, E_TILE);
        } else {
            DataCopyExtParams cp_o{1, static_cast<uint32_t>(n_elems * 2), 0, 0, 0};
            DataCopyPad(g_out[static_cast<uint64_t>(g0) * 32], out_ready, cp_o);
        }
        q_out.FreeTensor(out_ready);
    }
#undef OMINIX_DEQ_ISSUE_LOAD
}

// -----------------------------------------------------------------------------
// 25. ominix_mxfp4_gemv_fused_bf16
// SIMD-Vectorized Software-Pipelined MXFP4 GEMV [T, K] x [N, K]^T -> [T, N] (T <= 8)
// mode: 0=plain BF16, 1=fused clamped_relu2(param), 2=fused out += alpha[t]*y
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_mxfp4_gemv_fused_bf16(
    GM_ADDR x_bf16,
    GM_ADDR w_u8,
    GM_ADDR scale_u8,
    GM_ADDR alpha_f32,
    GM_ADDR out_bf16,
    int64_t T64,
    int64_t N64,
    int64_t K64,
    int64_t mode,
    uint64_t param_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t K = static_cast<int32_t>(K64);
    if (T <= 0 || T > 8 || N <= 0 || K <= 0 || (K % 32) != 0) return;

    const float param = bits_to_f32(static_cast<uint32_t>(param_bits));
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    const int32_t rows_per_blk = (N + blk_dim - 1) / blk_dim;
    const int32_t r_begin = blk_idx * rows_per_blk;
    int32_t r_end = r_begin + rows_per_blk;
    if (r_end > N) r_end = N;
    if (r_begin >= r_end) return;

    const int32_t K_bytes  = K / 2;
    const int32_t K_groups = K / 32;

    constexpr int32_t MAX_K_TILE = 1536;
    constexpr int32_t MAX_ELEMS  = 4096;
    constexpr int32_t MAX_BYTES  = MAX_ELEMS / 2;
    constexpr int32_t MAX_GROUPS = MAX_ELEMS / 32;
    constexpr int32_t R_STRIP    = 64;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q_w, q_s;
    TBuf<TPosition::VECCALC> b_lut_p, b_lut_e, b_cidx;
    TBuf<TPosition::VECCALC> b_x, b_xbf, b_acc_pad, b_res_pad;
    TBuf<TPosition::VECCALC> b_th, b_oi32, b_unp, b_wf, b_sh, b_soi32, b_sf, b_sexp;
    TBuf<TPosition::VECCALC> b_dot, b_work, b_ep0, b_ep1, b_ep2, b_epbf, b_alpha;

    pipe.InitBuffer(q_w, 2, MAX_BYTES);
    pipe.InitBuffer(q_s, 2, MAX_GROUPS);
    pipe.InitBuffer(b_lut_p,   256 * sizeof(uint32_t));
    pipe.InitBuffer(b_lut_e,   256 * sizeof(float));
    pipe.InitBuffer(b_cidx,    R_STRIP * sizeof(uint32_t));
    pipe.InitBuffer(b_x,       8 * MAX_K_TILE * sizeof(float));
    pipe.InitBuffer(b_xbf,     MAX_K_TILE * sizeof(bfloat16_t));
    pipe.InitBuffer(b_acc_pad, 8 * R_STRIP * 8 * sizeof(float));
    pipe.InitBuffer(b_res_pad, 8 * sizeof(float));
    pipe.InitBuffer(b_th,      MAX_BYTES * sizeof(half));
    pipe.InitBuffer(b_oi32,    MAX_BYTES * sizeof(int32_t));
    pipe.InitBuffer(b_unp,     MAX_BYTES * sizeof(uint32_t));
    pipe.InitBuffer(b_wf,      MAX_ELEMS * sizeof(float));
    pipe.InitBuffer(b_sh,      MAX_GROUPS * sizeof(half));
    pipe.InitBuffer(b_soi32,   MAX_GROUPS * sizeof(int32_t));
    pipe.InitBuffer(b_sf,      MAX_GROUPS * sizeof(float));
    pipe.InitBuffer(b_sexp,    MAX_ELEMS * sizeof(float));
    pipe.InitBuffer(b_dot,     MAX_K_TILE * sizeof(float));
    pipe.InitBuffer(b_work,    1024);
    pipe.InitBuffer(b_ep0,     R_STRIP * sizeof(float));
    pipe.InitBuffer(b_ep1,     R_STRIP * sizeof(float));
    pipe.InitBuffer(b_ep2,     R_STRIP * sizeof(float));
    pipe.InitBuffer(b_epbf,    R_STRIP * sizeof(bfloat16_t));
    pipe.InitBuffer(b_alpha,   32);

    LocalTensor<uint32_t>   lut_pair_u32    = b_lut_p.Get<uint32_t>();
    LocalTensor<float>      lut_e8m0_f32    = b_lut_e.Get<float>();
    LocalTensor<uint32_t>   compact_idx_u32 = b_cidx.Get<uint32_t>();
    LocalTensor<float>      X               = b_x.Get<float>();
    LocalTensor<bfloat16_t> x_bf            = b_xbf.Get<bfloat16_t>();
    LocalTensor<float>      acc_pad         = b_acc_pad.Get<float>();
    LocalTensor<float>      res_pad         = b_res_pad.Get<float>();
    LocalTensor<half>       tmp_h           = b_th.Get<half>();
    LocalTensor<int32_t>    offs_i32        = b_oi32.Get<int32_t>();
    LocalTensor<uint32_t>   offs_u32        = offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<uint32_t>   unpacked_u32    = b_unp.Get<uint32_t>();
    LocalTensor<half>       unpacked_h      = unpacked_u32.ReinterpretCast<half>();
    LocalTensor<float>      w_f32           = b_wf.Get<float>();
    LocalTensor<half>       s_h             = b_sh.Get<half>();
    LocalTensor<int32_t>    s_offs_i32      = b_soi32.Get<int32_t>();
    LocalTensor<uint32_t>   s_offs_u32      = s_offs_i32.ReinterpretCast<uint32_t>();
    LocalTensor<float>      s_f32           = b_sf.Get<float>();
    LocalTensor<float>      s_exp           = b_sexp.Get<float>();
    LocalTensor<float>      dot_tmp         = b_dot.Get<float>();
    LocalTensor<float>      work            = b_work.Get<float>();
    LocalTensor<float>      ep0 = b_ep0.Get<float>(), ep1 = b_ep1.Get<float>(), ep2 = b_ep2.Get<float>();
    LocalTensor<bfloat16_t> epbf            = b_epbf.Get<bfloat16_t>();
    LocalTensor<float>      alpha_ub        = b_alpha.Get<float>();

    init_mxfp4_luts_fast(lut_pair_u32, lut_e8m0_f32);
    LocalTensor<int32_t> compact = compact_idx_u32.ReinterpretCast<int32_t>();
    CreateVecIndex(compact, int32_t(0), R_STRIP);
    PipeBarrier<PIPE_V>();
    ShiftLeft(compact, compact, int32_t(5), R_STRIP);
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<bfloat16_t> g_x, g_out;
    GlobalTensor<uint8_t>    g_w, g_s;
    GlobalTensor<float>      g_alpha;
    g_x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_bf16), static_cast<uint64_t>(T) * K);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(w_u8), static_cast<uint64_t>(N) * K_bytes);
    g_s.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scale_u8), static_cast<uint64_t>(N) * K_groups);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * N);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<uint8_t> pad_u8{false, 0, 0, 0};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};

    float alphas[8];
    if (mode == 2) {
        g_alpha.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alpha_f32), T);
        DataCopyExtParams cp_a{1, static_cast<uint32_t>(T * 4), 0, 0, 0};
        DataCopyPad(alpha_ub, g_alpha, cp_a, pad_f);
        PipeBarrier<PIPE_ALL>();
        for (int32_t t = 0; t < T; ++t) alphas[t] = alpha_ub.GetValue(t);
    } else {
        PipeBarrier<PIPE_ALL>();
    }

    const bool single_k_pass = (K <= MAX_K_TILE);
    const int32_t step_k = single_k_pass ? K : 1024;

    if (single_k_pass) {
        DataCopyExtParams cp_x{1, static_cast<uint32_t>(K * 2), 0, 0, 0};
        for (int32_t t = 0; t < T; ++t) {
            DataCopyPad(x_bf, g_x[static_cast<uint64_t>(t) * K], cp_x, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(X[t * MAX_K_TILE], x_bf, RoundMode::CAST_NONE, K);
            PipeBarrier<PIPE_ALL>();
        }
    }

    for (int32_t r_strip = r_begin; r_strip < r_end; r_strip += R_STRIP) {
        const int32_t strip_rows = (r_end - r_strip < R_STRIP) ? (r_end - r_strip) : R_STRIP;
        Duplicate(acc_pad, 0.0f, T * R_STRIP * 8);
        PipeBarrier<PIPE_V>();

        for (int32_t k0 = 0; k0 < K; k0 += step_k) {
            const int32_t klen   = (K - k0 < step_k) ? (K - k0) : step_k;
            const int32_t klen_b = klen / 2;
            const int32_t klen_g = klen / 32;

            if (!single_k_pass) {
                DataCopyExtParams cp_x{1, static_cast<uint32_t>(klen * 2), 0, 0, 0};
                for (int32_t t = 0; t < T; ++t) {
                    DataCopyPad(x_bf, g_x[static_cast<uint64_t>(t) * K + k0], cp_x, pad_bf);
                    PipeBarrier<PIPE_ALL>();
                    Cast(X[t * MAX_K_TILE], x_bf, RoundMode::CAST_NONE, klen);
                    PipeBarrier<PIPE_ALL>();
                }
            }

            const bool can_batch = single_k_pass || ((klen_g % 32) == 0 && (klen_b % 32) == 0);
            int32_t max_rb = can_batch ? (MAX_ELEMS / klen) : 1;
            if (max_rb < 1) max_rb = 1;
            if (max_rb > 4) max_rb = 4;

#define OMINIX_GEMV_ISSUE_LOAD(RL_IDX) do { \
                const int32_t _rl = (RL_IDX); \
                const int32_t _rbc = (strip_rows - _rl < max_rb) ? (strip_rows - _rl) : max_rb; \
                const int32_t _rabs = r_strip + _rl; \
                const int32_t _tb = _rbc * klen_b; \
                const int32_t _tg = _rbc * klen_g; \
                LocalTensor<uint8_t> _wu8 = q_w.AllocTensor<uint8_t>(); \
                LocalTensor<uint8_t> _su8 = q_s.AllocTensor<uint8_t>(); \
                if (single_k_pass) { \
                    if ((_tb % 32) == 0 && ((static_cast<uint64_t>(_rabs) * K_bytes) % 32) == 0) { \
                        DataCopy(_wu8, g_w[static_cast<uint64_t>(_rabs) * K_bytes], _tb); \
                    } else { \
                        DataCopyExtParams _cpw{1, static_cast<uint32_t>(_tb), 0, 0, 0}; \
                        DataCopyPad(_wu8, g_w[static_cast<uint64_t>(_rabs) * K_bytes], _cpw, pad_u8); \
                    } \
                    if ((_tg % 32) == 0 && ((static_cast<uint64_t>(_rabs) * K_groups) % 32) == 0) { \
                        DataCopy(_su8, g_s[static_cast<uint64_t>(_rabs) * K_groups], _tg); \
                    } else { \
                        DataCopyExtParams _cps{1, static_cast<uint32_t>(_tg), 0, 0, 0}; \
                        DataCopyPad(_su8, g_s[static_cast<uint64_t>(_rabs) * K_groups], _cps, pad_u8); \
                    } \
                } else { \
                    DataCopyExtParams _cpw{static_cast<uint16_t>(_rbc), static_cast<uint32_t>(klen_b), static_cast<uint32_t>(K_bytes - klen_b), 0u, 0u}; \
                    DataCopyExtParams _cps{static_cast<uint16_t>(_rbc), static_cast<uint32_t>(klen_g), static_cast<uint32_t>(K_groups - klen_g), 0u, 0u}; \
                    DataCopyPad(_wu8, g_w[static_cast<uint64_t>(_rabs) * K_bytes + k0 / 2], _cpw, pad_u8); \
                    DataCopyPad(_su8, g_s[static_cast<uint64_t>(_rabs) * K_groups + k0 / 32], _cps, pad_u8); \
                } \
                q_w.EnQue(_wu8); \
                q_s.EnQue(_su8); \
            } while (0)

            OMINIX_GEMV_ISSUE_LOAD(0);

            for (int32_t rl = 0; rl < strip_rows; rl += max_rb) {
                const int32_t rl_next = rl + max_rb;
                if (rl_next < strip_rows) OMINIX_GEMV_ISSUE_LOAD(rl_next);

                const int32_t rb_cnt       = (strip_rows - rl < max_rb) ? (strip_rows - rl) : max_rb;
                const int32_t tot_elems    = rb_cnt * klen;
                const int32_t tot_bytes    = rb_cnt * klen_b;
                const int32_t tot_grps     = rb_cnt * klen_g;
                const int32_t tot_grps_pad = (tot_grps + 31) & ~31;

                LocalTensor<uint8_t> in_w = q_w.DeQue<uint8_t>();
                LocalTensor<uint8_t> in_s = q_s.DeQue<uint8_t>();

                Cast(tmp_h, in_w, RoundMode::CAST_NONE, tot_bytes);
                PipeBarrier<PIPE_V>();
                Muls(tmp_h, tmp_h, static_cast<half>(4.0f), tot_bytes);
                PipeBarrier<PIPE_V>();
                Cast(offs_i32, tmp_h, RoundMode::CAST_RINT, tot_bytes);
                PipeBarrier<PIPE_V>();
                Gather(unpacked_u32, lut_pair_u32, offs_u32, 0u, static_cast<uint32_t>(tot_bytes));
                PipeBarrier<PIPE_V>();
                Cast(w_f32, unpacked_h, RoundMode::CAST_NONE, tot_elems);

                Cast(s_h, in_s, RoundMode::CAST_NONE, tot_grps_pad);
                PipeBarrier<PIPE_V>();
                Muls(s_h, s_h, static_cast<half>(4.0f), tot_grps_pad);
                PipeBarrier<PIPE_V>();
                Cast(s_offs_i32, s_h, RoundMode::CAST_RINT, tot_grps_pad);
                PipeBarrier<PIPE_V>();
                Gather(s_f32, lut_e8m0_f32, s_offs_u32, 0u, static_cast<uint32_t>(tot_grps_pad));
                PipeBarrier<PIPE_V>();
                brcb_expand_32x(s_exp, s_f32, tot_grps_pad);
                PipeBarrier<PIPE_V>();
                Mul(w_f32, w_f32, s_exp, tot_elems);
                PipeBarrier<PIPE_V>();

                q_w.FreeTensor(in_w);
                q_s.FreeTensor(in_s);

                for (int32_t rb = 0; rb < rb_cnt; ++rb) {
                    const int32_t row_off = rb * klen;
                    for (int32_t t = 0; t < T; ++t) {
                        Mul(dot_tmp, w_f32[row_off], X[t * MAX_K_TILE], klen);
                        PipeBarrier<PIPE_V>();
                        const int32_t acc_off = (t * R_STRIP + rl + rb) * 8;
                        if (k0 == 0) {
                            ReduceSum(acc_pad[acc_off], dot_tmp, work, klen);
                        } else {
                            ReduceSum(res_pad, dot_tmp, work, klen);
                            PipeBarrier<PIPE_V>();
                            Add(acc_pad[acc_off], acc_pad[acc_off], res_pad, 8);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
#undef OMINIX_GEMV_ISSUE_LOAD
        }

        const int32_t sr_pad = (strip_rows + 15) & ~15;
        DataCopyExtParams cp_out{1, static_cast<uint32_t>(strip_rows * 2), 0, 0, 0};
        for (int32_t t = 0; t < T; ++t) {
            Gather(ep0, acc_pad[t * R_STRIP * 8], compact_idx_u32, 0u, static_cast<uint32_t>(R_STRIP));
            PipeBarrier<PIPE_V>();
            if (mode == 0) {
                Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
            } else if (mode == 1) {
                Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
                PipeBarrier<PIPE_V>();
                Cast(ep0, epbf, RoundMode::CAST_NONE, sr_pad);
                PipeBarrier<PIPE_V>();
                Maxs(ep0, ep0, 0.0f, sr_pad);
                PipeBarrier<PIPE_V>();
                Mins(ep0, ep0, 20.0f * param, sr_pad);
                PipeBarrier<PIPE_V>();
                Muls(ep1, ep0, -2.0f / param, sr_pad);
                PipeBarrier<PIPE_V>();
                Exp(ep1, ep1, sr_pad);
                PipeBarrier<PIPE_V>();
                Adds(ep2, ep1, 1.0f, sr_pad);
                Muls(ep1, ep1, -1.0f, sr_pad);
                PipeBarrier<PIPE_V>();
                Adds(ep1, ep1, 1.0f, sr_pad);
                PipeBarrier<PIPE_V>();
                Div(ep0, ep1, ep2, sr_pad);
                PipeBarrier<PIPE_V>();
                Muls(ep0, ep0, param, sr_pad);
                PipeBarrier<PIPE_V>();
                Mul(ep0, ep0, ep0, sr_pad);
                PipeBarrier<PIPE_V>();
                Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
            } else {
                Cast(epbf, ep0, RoundMode::CAST_RINT, sr_pad);
                PipeBarrier<PIPE_V>();
                Cast(ep0, epbf, RoundMode::CAST_NONE, sr_pad);
                PipeBarrier<PIPE_V>();
                Muls(ep0, ep0, alphas[t], sr_pad);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(epbf, g_out[static_cast<uint64_t>(t) * N + r_strip], cp_out, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(ep1, epbf, RoundMode::CAST_NONE, sr_pad);
                PipeBarrier<PIPE_V>();
                Add(ep1, ep1, ep0, sr_pad);
                PipeBarrier<PIPE_V>();
                Cast(epbf, ep1, RoundMode::CAST_RINT, sr_pad);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_out[static_cast<uint64_t>(t) * N + r_strip], epbf, cp_out);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
