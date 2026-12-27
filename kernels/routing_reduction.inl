// =============================================================================
// routing_reduction.inl — Sampling, MoE Routing & Attention Helper Kernels (5)
//  18. ominix_cast_f32_argmax_bf16
//  19. ominix_gather_rows_bf16
//  20. ominix_scatter_weighted_add_bf16
//  21. ominix_reduce_topk_bf16
//  22. ominix_scale_causal_mask_f32
// =============================================================================

// -----------------------------------------------------------------------------
// 18. ominix_cast_f32_argmax_bf16
// Single-pass LM-head epilogue:
//   - Optional BF16 -> F32 cast (skipped if logits_f32_out == nullptr!)
//   - Exact top-1 value (F32) and index (I64) per row
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_cast_f32_argmax_bf16(
    GM_ADDR logits_bf16,
    GM_ADDR logits_f32_out, // nullable: if nullptr, skips writing F32 logits
    GM_ADDR top1_val_out,
    GM_ADDR top1_idx_i64_out,
    int64_t T64,
    int64_t V64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T = static_cast<int32_t>(T64);
    const int32_t V = static_cast<int32_t>(V64);
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    if (T <= 0 || V <= 0) return;

    const bool write_f32 = (logits_f32_out != nullptr);
    constexpr int32_t CHUNK = 16384;

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_bf, buf_f32, buf_work, buf_red, buf_val, buf_idx;
    pipe.InitBuffer(buf_bf,   CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(buf_f32,  CHUNK * sizeof(float));
    pipe.InitBuffer(buf_work, 8192);
    pipe.InitBuffer(buf_red,  32);
    pipe.InitBuffer(buf_val,  32);
    pipe.InitBuffer(buf_idx,  32);

    LocalTensor<bfloat16_t> u_bf      = buf_bf.Get<bfloat16_t>();
    LocalTensor<float>      u_f32     = buf_f32.Get<float>();
    LocalTensor<float>      u_work    = buf_work.Get<float>();
    LocalTensor<float>      u_red     = buf_red.Get<float>();
    LocalTensor<uint32_t>   u_red_u32 = buf_red.Get<uint32_t>();
    LocalTensor<float>      u_val     = buf_val.Get<float>();
    LocalTensor<int64_t>    u_idx     = buf_idx.Get<int64_t>();

    GlobalTensor<bfloat16_t> g_in;
    GlobalTensor<float>      g_f32, g_val;
    GlobalTensor<int64_t>    g_idx;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_bf16), static_cast<uint64_t>(T) * V);
    if (write_f32) {
        g_f32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_f32_out), static_cast<uint64_t>(T) * V);
    }
    g_val.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(top1_val_out), T);
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(top1_idx_i64_out), T);

    DataCopyExtParams val_out{1, 4, 0, 0, 0};
    DataCopyExtParams idx_out{1, 8, 0, 0, 0};
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    for (int32_t r = blk_idx; r < T; r += blk_dim) {
        // A completely masked row is -inf, and finite BF16 logits can
        // also be below -1e38. Never introduce a spurious larger maximum.
        float best_val = -__builtin_inff();
        int64_t best_idx = 0;
        const uint64_t row_base = static_cast<uint64_t>(r) * V;

        for (int32_t off = 0; off < V; off += CHUNK) {
            int32_t n = V - off;
            if (n > CHUNK) n = CHUNK;
            if ((n & 15) == 0 && ((row_base + off) & 15) == 0) {
                DataCopy(u_bf, g_in[row_base + off], n);
            } else {
                DataCopyExtParams cp_in{1, static_cast<uint32_t>(n * 2), 0, 0, 0};
                DataCopyPad(u_bf, g_in[row_base + off], cp_in, pad_bf);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(u_f32, u_bf, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_ALL>();
            if (write_f32) {
                if ((n & 7) == 0 && ((row_base + off) & 7) == 0) {
                    DataCopy(g_f32[row_base + off], u_f32, n);
                } else {
                    DataCopyExtParams cp_f{1, static_cast<uint32_t>(n * 4), 0, 0, 0};
                    DataCopyPad(g_f32[row_base + off], u_f32, cp_f);
                }
            }
            ReduceMax(u_red, u_f32, u_work, n, true);
            PipeBarrier<PIPE_ALL>();
            float cv = u_red.GetValue(0);
            int64_t ci = static_cast<int64_t>(u_red_u32.GetValue(1)) + static_cast<int64_t>(off);
            if (cv > best_val) {
                best_val = cv;
                best_idx = ci;
            }
        }
        u_val.SetValue(0, best_val);
        u_idx.SetValue(0, best_idx);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_val[r], u_val, val_out);
        DataCopyPad(g_idx[r], u_idx, idx_out);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 19. ominix_gather_rows_bf16: dst[i, :] = src[idx[off + i], :]
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_gather_rows_bf16(
    GM_ADDR src_bf16,
    GM_ADDR idx_i32,
    GM_ADDR dst_bf16,
    int64_t off64,
    int64_t M64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t off = static_cast<int32_t>(off64);
    const int32_t M   = static_cast<int32_t>(M64);
    const int32_t D   = static_cast<int32_t>(D64);
    if (M <= 0 || D <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t CHUNK = 2048;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_row, b_idx;
    pipe.InitBuffer(b_row, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_idx, 32);

    LocalTensor<bfloat16_t> row    = b_row.Get<bfloat16_t>();
    LocalTensor<int32_t>    idx_ub = b_idx.Get<int32_t>();

    GlobalTensor<bfloat16_t> g_src, g_dst;
    GlobalTensor<int32_t>    g_idx;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_bf16));
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst_bf16), static_cast<uint64_t>(M) * D);
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_i32), static_cast<uint64_t>(off + M));

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
    DataCopyExtParams cp_i{1, 4, 0, 0, 0};

    for (int32_t i = blk_idx; i < M; i += blk_dim) {
        DataCopyPad(idx_ub, g_idx[static_cast<uint64_t>(off + i)], cp_i, pad_i);
        PipeBarrier<PIPE_ALL>();
        const int32_t ti = idx_ub.GetValue(0);
        for (int32_t c0 = 0; c0 < D; c0 += CHUNK) {
            const int32_t len = (D - c0 < CHUNK) ? (D - c0) : CHUNK;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPad(row, g_src[static_cast<uint64_t>(ti) * D + c0], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_dst[static_cast<uint64_t>(i) * D + c0], row, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// -----------------------------------------------------------------------------
// 20. ominix_scatter_weighted_add_bf16: dst[idx[off+i], :] += w[off+i] * src[i, :]
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_scatter_weighted_add_bf16(
    GM_ADDR src_bf16,
    GM_ADDR idx_i32,
    GM_ADDR w_f32,
    GM_ADDR dst_bf16,
    int64_t off64,
    int64_t M64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t off = static_cast<int32_t>(off64);
    const int32_t M   = static_cast<int32_t>(M64);
    const int32_t D   = static_cast<int32_t>(D64);
    if (M <= 0 || D <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t CHUNK = 2048;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_sbf, b_dbf, b_sf, b_df, b_idx, b_w;
    pipe.InitBuffer(b_sbf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_dbf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_sf,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_df,  CHUNK * sizeof(float));
    pipe.InitBuffer(b_idx, 32);
    pipe.InitBuffer(b_w,   32);

    LocalTensor<bfloat16_t> sbf    = b_sbf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> dbf    = b_dbf.Get<bfloat16_t>();
    LocalTensor<float>      sf     = b_sf.Get<float>();
    LocalTensor<float>      df     = b_df.Get<float>();
    LocalTensor<int32_t>    idx_ub = b_idx.Get<int32_t>();
    LocalTensor<float>      w_ub   = b_w.Get<float>();

    GlobalTensor<bfloat16_t> g_src, g_dst;
    GlobalTensor<int32_t>    g_idx;
    GlobalTensor<float>      g_w;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_bf16), static_cast<uint64_t>(M) * D);
    g_dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst_bf16));
    g_idx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx_i32), static_cast<uint64_t>(off + M));
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_f32), static_cast<uint64_t>(off + M));

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};
    DataCopyExtParams cp_4{1, 4, 0, 0, 0};

    for (int32_t i = blk_idx; i < M; i += blk_dim) {
        DataCopyPad(idx_ub, g_idx[static_cast<uint64_t>(off + i)], cp_4, pad_i);
        DataCopyPad(w_ub, g_w[static_cast<uint64_t>(off + i)], cp_4, pad_f);
        PipeBarrier<PIPE_ALL>();
        const int32_t ti = idx_ub.GetValue(0);
        const float wi   = w_ub.GetValue(0);

        for (int32_t c0 = 0; c0 < D; c0 += CHUNK) {
            const int32_t len     = (D - c0 < CHUNK) ? (D - c0) : CHUNK;
            const int32_t pad_len = (len + 15) & ~15;
            DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPad(sbf, g_src[static_cast<uint64_t>(i) * D + c0], cp, pad_bf);
            DataCopyPad(dbf, g_dst[static_cast<uint64_t>(ti) * D + c0], cp, pad_bf);
            PipeBarrier<PIPE_ALL>();
            Cast(sf, sbf, RoundMode::CAST_NONE, pad_len);
            Cast(df, dbf, RoundMode::CAST_NONE, pad_len);
            PipeBarrier<PIPE_V>();
            Muls(sf, sf, wi, pad_len);
            PipeBarrier<PIPE_V>();
            Add(df, df, sf, pad_len);
            PipeBarrier<PIPE_V>();
            Cast(dbf, df, RoundMode::CAST_RINT, pad_len);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(g_dst[static_cast<uint64_t>(ti) * D + c0], dbf, cp);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// -----------------------------------------------------------------------------
// 21. ominix_reduce_topk_bf16: out[ti, :] = sum_{k: slot>=0} w[ti,k] * src[slot,:]
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_reduce_topk_bf16(
    GM_ADDR src_bf16,
    GM_ADDR slots_i32,
    GM_ADDR topk_w_f32,
    GM_ADDR out_bf16,
    int64_t T64,
    int64_t K_top64,
    int64_t D64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T     = static_cast<int32_t>(T64);
    const int32_t K_top = static_cast<int32_t>(K_top64);
    const int32_t D     = static_cast<int32_t>(D64);
    if (T <= 0 || K_top <= 0 || K_top > 16 || D <= 0) return;

    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    // Split the channel dimension when there are too few tokens to
    // occupy the device. The reduction order within a channel is unchanged.
    const int32_t CHUNK = T <= 8 ? 256 : 1536;
    const int32_t chunks = (D + CHUNK - 1) / CHUNK;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_sbf, b_sf, b_acc, b_obf, b_sl, b_w;
    pipe.InitBuffer(b_sbf, K_top * CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_sf,  K_top * CHUNK * sizeof(float));
    pipe.InitBuffer(b_acc, CHUNK * sizeof(float));
    pipe.InitBuffer(b_obf, CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_sl,  64);
    pipe.InitBuffer(b_w,   64);

    LocalTensor<bfloat16_t> sbf   = b_sbf.Get<bfloat16_t>();
    LocalTensor<float>      sf    = b_sf.Get<float>();
    LocalTensor<float>      acc   = b_acc.Get<float>();
    LocalTensor<bfloat16_t> obf   = b_obf.Get<bfloat16_t>();
    LocalTensor<int32_t>    sl_ub = b_sl.Get<int32_t>();
    LocalTensor<float>      w_ub  = b_w.Get<float>();

    GlobalTensor<bfloat16_t> g_src, g_out;
    GlobalTensor<int32_t>    g_sl;
    GlobalTensor<float>      g_w;
    g_src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_bf16));
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16), static_cast<uint64_t>(T) * D);
    g_sl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_i32), static_cast<uint64_t>(T) * K_top);
    g_w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_f32), static_cast<uint64_t>(T) * K_top);

    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};
    DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, -1};
    DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};
    DataCopyExtParams cp_kt{1, static_cast<uint32_t>(K_top * 4), 0, 0, 0};

    for (int32_t job = blk_idx; job < T * chunks; job += blk_dim) {
        const int32_t ti = job / chunks;
        const int32_t c0 = (job - ti * chunks) * CHUNK;
        const int32_t len = D - c0 < CHUNK ? D - c0 : CHUNK;
        const int32_t pad_len = (len + 15) & ~15;
        DataCopyPad(sl_ub, g_sl[static_cast<uint64_t>(ti) * K_top], cp_kt, pad_i);
        DataCopyPad(w_ub, g_w[static_cast<uint64_t>(ti) * K_top], cp_kt, pad_f);
        Duplicate(acc, 0.0f, pad_len);
        PipeBarrier<PIPE_ALL>();

        // Issue all valid loads before waiting, then widen once. At K=16
        // and 1536 channels the live tiles fit within 156 KiB of UB.
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
        float weights[16];
        int32_t active = 0;
        for (int32_t k = 0; k < K_top; ++k) {
            const int32_t slot = sl_ub.GetValue(k);
            if (slot < 0) continue;
            DataCopyPad(sbf[active * pad_len], g_src[static_cast<uint64_t>(slot) * D + c0], cp, pad_bf);
            weights[active++] = w_ub.GetValue(k);
        }
        if (active > 0) {
            PipeBarrier<PIPE_ALL>();
            Cast(sf, sbf, RoundMode::CAST_NONE, active * pad_len);
            PipeBarrier<PIPE_V>();
            for (int32_t k = 0; k < active; ++k) {
                Muls(sf[k * pad_len], sf[k * pad_len], weights[k], pad_len);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t k = 0; k < active; ++k) {
                Add(acc, acc, sf[k * pad_len], pad_len);
                PipeBarrier<PIPE_V>();
            }
        }
        Cast(obf, acc, RoundMode::CAST_RINT, pad_len);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(g_out[static_cast<uint64_t>(ti) * D + c0], obf, cp);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 22. ominix_scale_causal_mask_f32: Fused BF16->F32 + scale + causal mask (-inf)
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_scale_causal_mask_f32(
    GM_ADDR in_bf16,
    GM_ADDR pos_i32, // nullable: if non-null, overrides p0_64
    GM_ADDR out_f32,
    int64_t T64,
    int64_t Hq64,
    int64_t N64,
    int64_t p0_64,
    uint64_t scale_bits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t T  = static_cast<int32_t>(T64);
    const int32_t Hq = static_cast<int32_t>(Hq64);
    const int32_t N  = static_cast<int32_t>(N64);
    if (T <= 0 || Hq <= 0 || N <= 0) return;

    const float scale   = bits_to_f32(static_cast<uint32_t>(scale_bits));
    const float neg_inf = bits_to_f32(0xFF800000u);
    const int32_t total_rows = T * Hq;
    const int32_t blk_idx = GetBlockIdx();
    const int32_t blk_dim = GetBlockNum();
    constexpr int32_t CHUNK = 8192;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_pos, b_bf, b_f;
    pipe.InitBuffer(b_pos, 32);
    pipe.InitBuffer(b_bf,  CHUNK * sizeof(bfloat16_t));
    pipe.InitBuffer(b_f,   CHUNK * sizeof(float));
    LocalTensor<int32_t>    pos_ub = b_pos.Get<int32_t>();
    LocalTensor<bfloat16_t> bf     = b_bf.Get<bfloat16_t>();
    LocalTensor<float>      xf     = b_f.Get<float>();

    int32_t p0 = static_cast<int32_t>(p0_64);
    if (pos_i32 != nullptr) {
        GlobalTensor<int32_t> g_pos;
        g_pos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pos_i32), 1);
        DataCopyPadExtParams<int32_t> pad_i{false, 0, 0, 0};
        DataCopyExtParams cp_p{1, 4, 0, 0, 0};
        DataCopyPad(pos_ub, g_pos, cp_p, pad_i);
        PipeBarrier<PIPE_ALL>();
        p0 = pos_ub.GetValue(0);
    }

    GlobalTensor<bfloat16_t> g_in;
    GlobalTensor<float>      g_out;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(in_bf16), static_cast<uint64_t>(total_rows) * N);
    g_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_f32), static_cast<uint64_t>(total_rows) * N);
    DataCopyPadExtParams<bfloat16_t> pad_bf{false, 0, 0, static_cast<bfloat16_t>(0)};

    for (int32_t row = blk_idx; row < total_rows; row += blk_dim) {
        const int32_t ti  = row / Hq;
        const int32_t lim = (p0 + ti + 1 < N) ? (p0 + ti + 1) : N;
        for (int32_t j0 = 0; j0 < N; j0 += CHUNK) {
            const int32_t len     = (N - j0 < CHUNK) ? (N - j0) : CHUNK;
            // Fill the masked suffix in one vector operation. Only the
            // causal prefix is fetched and scaled, including an unaligned
            // final element. Fully masked tiles never read the input.
            const int32_t valid = lim <= j0 ? 0 : (lim - j0 < len ? lim - j0 : len);
            if (valid < len) Duplicate(xf, neg_inf, len);
            if (valid > 0) {
                DataCopyExtParams cp_in{1, static_cast<uint32_t>(valid * 2), 0, 0, 0};
                DataCopyPad(bf, g_in[static_cast<uint64_t>(row) * N + j0], cp_in, pad_bf);
                PipeBarrier<PIPE_ALL>();
                Cast(xf, bf, RoundMode::CAST_NONE, valid);
                PipeBarrier<PIPE_V>();
                Muls(xf, xf, scale, valid);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp_out{1, static_cast<uint32_t>(len * 4), 0, 0, 0};
            DataCopyPad(g_out[static_cast<uint64_t>(row) * N + j0], xf, cp_out);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
