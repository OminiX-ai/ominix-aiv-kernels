// =============================================================================
// ulysses_sp.inl — Ulysses Sequence-Parallel INT8 Communication Pack/Unpack (3)
//   Unifies Qwen-Image-2.1 (H=32, W=2/4/8, HL=4/8/16) & MiniMax-H3 (H=56, W=8, HL=7)!
//  26. ominix_ulysses_unpack_qkv_i8
//  27. ominix_ulysses_pack_out_i8
//  28. ominix_ulysses_unpack_out_i8_q8
// =============================================================================

// -----------------------------------------------------------------------------
// 26. ominix_ulysses_unpack_qkv_i8
// Unpacks INT8 Ulysses AllToAll rx buffer -> BNSD FP16 Q[HL, S_cur, 128] &
// K/V[HL, S_kv_tot, 128] written at offset `kv_off` (pass kv_off=0, S_kv_tot=S_cur
// for full-sequence self-attention like MiniMax-H3!).
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_ulysses_unpack_qkv_i8(
    GM_ADDR rx_i8,
    GM_ADDR q_bnsd_f16,
    GM_ADDR k_bnsd_f16,
    GM_ADDR v_bnsd_f16,
    int64_t W64,
    int64_t SL64,
    int64_t S_cur64,
    int64_t kv_off64,
    int64_t S_kv_tot64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W        = static_cast<int32_t>(W64);
    const int32_t SL       = static_cast<int32_t>(SL64);
    const int32_t S_cur    = static_cast<int32_t>(S_cur64);
    const int32_t kv_off   = static_cast<int32_t>(kv_off64);
    const int32_t S_kv_tot = static_cast<int32_t>(S_kv_tot64);
    const int32_t HL       = static_cast<int32_t>(HL64);
    constexpr int32_t HD   = 128;
    // A tile must not cross a peer boundary. At most 128 heads per tile.
    const int32_t TILE = (HL <= 8 && SL % 16 == 0 && S_cur >= 768) ? 16 : 8;
    if (W <= 0 || SL <= 0 || (SL & 7) != 0 || S_cur <= 0 || HL <= 0 || HL > 16) return;

    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int64_t plane_d   = static_cast<int64_t>(SL) * blk_dim;
    const int64_t plane_s   = static_cast<int64_t>(SL) * sc_stride;
    const int64_t data_bytes_per_peer  = 3 * plane_d;
    const int64_t scale_halfs_per_peer = 3 * plane_s;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const int32_t n_tiles = (S_cur + TILE - 1) / TILE;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_i8, b_h16, b_exp, b_sc16, b_out;
    pipe.InitBuffer(b_out,  TILE * blk_dim * sizeof(half));
    LocalTensor<half> u_out = b_out.Get<half>();
    pipe.InitBuffer(b_i8,   TILE * blk_dim * sizeof(int8_t));
    pipe.InitBuffer(b_h16,  TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_exp,  TILE * sc_stride * 16 * sizeof(half));
    pipe.InitBuffer(b_sc16, TILE * sc_stride * sizeof(half));
    LocalTensor<int8_t> u_i8   = b_i8.Get<int8_t>();
    LocalTensor<half>   u_h16  = b_h16.Get<half>();
    LocalTensor<half>   u_exp  = b_exp.Get<half>();
    LocalTensor<half>   u_sc16 = b_sc16.Get<half>();

    GlobalTensor<half> g_qo, g_ko, g_vo;
    g_qo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_bnsd_f16), static_cast<int64_t>(HL) * S_cur * HD);
    g_ko.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k_bnsd_f16), static_cast<int64_t>(HL) * S_kv_tot * HD);
    g_vo.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v_bnsd_f16), static_cast<int64_t>(HL) * S_kv_tot * HD);
    GlobalTensor<int8_t> g_rx_d;
    GlobalTensor<half>   g_rx_s;

    for (int32_t tile = bid; tile < n_tiles; tile += bnum) {
        const int32_t s0    = tile * TILE;
        const int32_t valid = (s0 + TILE <= S_cur) ? TILE : (S_cur - s0);
        const int32_t p     = s0 / SL;
        const int32_t ls0   = s0 - p * SL;
        const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
        g_rx_d.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(rx_i8) + peer_base, data_bytes_per_peer);
        g_rx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(reinterpret_cast<__gm__ int8_t*>(rx_i8) + peer_base + data_bytes_per_peer), scale_halfs_per_peer);

        auto unpack_plane = [&](int32_t qkvi, GlobalTensor<half> &g_dst, int32_t dst_stride, int32_t dst_off) __aicore__ {
            DataCopy(u_i8,   g_rx_d[static_cast<int64_t>(qkvi) * plane_d + static_cast<int64_t>(ls0) * blk_dim], TILE * blk_dim);
            DataCopy(u_sc16, g_rx_s[static_cast<int64_t>(qkvi) * plane_s + static_cast<int64_t>(ls0) * sc_stride], TILE * sc_stride);
            PipeBarrier<PIPE_ALL>();
            // The INT8 operand is exactly representable in half. Its product
            // with a half scale fits the old FP32 intermediate exactly, so
            // rounding the product directly to half gives the same result.
            Brcb(u_exp, u_sc16, static_cast<uint8_t>(TILE * sc_stride / 8), BrcbRepeatParams(1, 8));
            Cast(u_h16, u_i8, RoundMode::CAST_NONE, valid * blk_dim);
            PipeBarrier<PIPE_V>();
            // Transpose during multiplication. Consecutive repeats read the
            // same head in successive tokens and write a contiguous BNSD row.
            BinaryRepeatParams rp{1, 1, 0, 8, static_cast<uint8_t>(HL * 8), static_cast<uint8_t>(sc_stride)};
            for (int32_t h = 0; h < HL; ++h) {
                Mul(u_out[h * TILE * HD], u_h16[h * HD], u_exp[h * 16],
                    HD, static_cast<uint8_t>(valid), rp);
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(g_dst[(static_cast<int64_t>(h) * dst_stride + dst_off + s0) * HD],
                         u_out[h * TILE * HD], valid * HD);
            }
            PipeBarrier<PIPE_ALL>();
        };

        unpack_plane(0, g_qo, S_cur,    0);
        unpack_plane(1, g_ko, S_kv_tot, kv_off);
        unpack_plane(2, g_vo, S_kv_tot, kv_off);
    }
}

// -----------------------------------------------------------------------------
// 27. ominix_ulysses_pack_out_i8
// Packs BNSD attention output [HL, S_cur, 128] FP16 -> INT8 + FP16 scales [W, SL, HL, 128]
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_ulysses_pack_out_i8(
    GM_ADDR o_bnsd_f16,
    GM_ADDR o_tx_i8,
    int64_t W64,
    int64_t SL64,
    int64_t S_cur64,
    int64_t HL64)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W     = static_cast<int32_t>(W64);
    const int32_t SL    = static_cast<int32_t>(SL64);
    const int32_t S_cur = static_cast<int32_t>(S_cur64);
    const int32_t HL    = static_cast<int32_t>(HL64);
    constexpr int32_t HD = 128;
    const int32_t TILE   = (HL <= 8) ? 8 : 4;
    if (W <= 0 || SL <= 0 || (SL & 7) != 0 || HL <= 0 || HL > 16) return;

    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int64_t data_bytes_per_peer  = static_cast<int64_t>(SL) * blk_dim;
    const int64_t scale_halfs_per_peer = static_cast<int64_t>(SL) * sc_stride;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const int32_t n_tiles_per_peer = SL / TILE;
    const int32_t total_jobs = W * n_tiles_per_peer;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_tr16, b_f32, b_abs, b_red, b_i8, b_sc16;
    pipe.InitBuffer(b_tr16, TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_f32,  TILE * blk_dim * sizeof(float));
    pipe.InitBuffer(b_abs,  TILE * blk_dim * sizeof(float));
    const int32_t count = TILE * HL;
    const int32_t padded = TILE * sc_stride;
    pipe.InitBuffer(b_red, (3 * padded + 8) * sizeof(float));
    TBuf<TPosition::VECCALC> b_idx, b_bcast;
    pipe.InitBuffer(b_idx, padded * sizeof(int32_t));
    pipe.InitBuffer(b_bcast, padded * 8 * sizeof(float));
    pipe.InitBuffer(b_i8,   TILE * blk_dim * sizeof(int8_t));
    pipe.InitBuffer(b_sc16, TILE * sc_stride * sizeof(half));

    LocalTensor<half>   u_tr16 = b_tr16.Get<half>();
    LocalTensor<float>  u_f32  = b_f32.Get<float>(), u_abs  = b_abs.Get<float>(), u_red = b_red.Get<float>();
    LocalTensor<int8_t> u_i8   = b_i8.Get<int8_t>();
    LocalTensor<half>   u_sc16 = b_sc16.Get<half>();

    LocalTensor<float> denom = u_red[padded + 8], tmp = u_red[2 * padded + 8];
    LocalTensor<float> bcast = b_bcast.Get<float>();
    LocalTensor<int32_t> idx = b_idx.Get<int32_t>();
    LocalTensor<uint32_t> offsets = idx.ReinterpretCast<uint32_t>();
    // Map compact per-head maxima to the padded wire format. Padding
    // addresses one extra entry set to the minimum allowed scale.
    u_red.SetValue(padded, 1.0e-7f);
    Duplicate(idx, int32_t(padded), padded);
    PipeBarrier<PIPE_V>();
    for (int i = 0; i < TILE; ++i) {
        CreateVecIndex(idx[i * sc_stride], i * HL, HL);
    }
    PipeBarrier<PIPE_V>();
    ShiftLeft(idx, idx, int32_t(2), padded);
    PipeBarrier<PIPE_V>();

    GlobalTensor<half>   g_in, g_tx_s;
    GlobalTensor<int8_t> g_tx_d;
    g_in.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(o_bnsd_f16), static_cast<int64_t>(HL) * S_cur * HD);

    for (int32_t job = bid; job < total_jobs; job += bnum) {
        const int32_t p     = job / n_tiles_per_peer;
        const int32_t ti    = job - p * n_tiles_per_peer;
        const int32_t ls0   = ti * TILE;
        const int32_t gs0   = p * SL + ls0;
        const int32_t valid = (gs0 >= S_cur) ? 0 : ((gs0 + TILE <= S_cur) ? TILE : (S_cur - gs0));

        const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
        g_tx_d.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(o_tx_i8) + peer_base, data_bytes_per_peer);
        g_tx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(reinterpret_cast<__gm__ int8_t*>(o_tx_i8) + peer_base + data_bytes_per_peer), scale_halfs_per_peer);

        if (valid == 0) {
            Duplicate(u_tr16, static_cast<half>(0.0f), TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_tr16, RoundMode::CAST_RINT, TILE * blk_dim);
            Duplicate(u_sc16, static_cast<half>(1.0e-7f), TILE * sc_stride);
            PipeBarrier<PIPE_ALL>();
        } else {
            if (valid < TILE) {
                Duplicate(u_tr16, static_cast<half>(0.0f), TILE * blk_dim);
                PipeBarrier<PIPE_ALL>();
            }
            // Transpose as part of the GM -> UB DMA.
            DataCopyParams cp{static_cast<uint16_t>(valid), HD / 16, 0,
                              static_cast<uint16_t>((HL - 1) * (HD / 16))};
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(u_tr16[h * HD], g_in[(static_cast<int64_t>(h) * S_cur + gs0) * HD], cp);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(u_f32, u_tr16, RoundMode::CAST_NONE, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Abs(u_abs, u_f32, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            // Each head consists of two 64-element FP32 repeats. Reduce
            // them together, then round the scale to the on-wire FP16 value
            // before computing the reciprocal, as in the scalar path.
            Max(u_abs, u_abs, u_abs[64], 64, count, BinaryRepeatParams{1, 1, 1, 16, 16, 16});
            Duplicate(denom, 127.0f, count);
            PipeBarrier<PIPE_V>();
            WholeReduceMax<float>(u_red, u_abs, 64, count, 1, 1, 16, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Div(u_red, u_red, denom, count);
            PipeBarrier<PIPE_V>();
            Maxs(u_red, u_red, 1.0e-7f, count);
            Duplicate(denom, 1.0f, count);
            PipeBarrier<PIPE_V>();
            Cast(u_sc16, u_red, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            Cast(u_red, u_sc16, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            if (HL < sc_stride) Gather(tmp, u_red, offsets, 0u, static_cast<uint32_t>(padded));
            Div(denom, denom, u_red, count);
            PipeBarrier<PIPE_V>();
            if (HL < sc_stride) Cast(u_sc16, tmp, RoundMode::CAST_RINT, padded);
            Brcb(bcast, denom, static_cast<uint8_t>((count + 7) / 8), BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams rp{1, 1, 0, 16, 16, 1};
            Mul(u_f32, u_f32, bcast, 64, count, rp);
            Mul(u_f32[64], u_f32[64], bcast, 64, count, rp);
            PipeBarrier<PIPE_V>();
            Mins(u_f32, u_f32, 127.0f, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Maxs(u_f32, u_f32, -127.0f, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_tr16, u_f32, RoundMode::CAST_RINT, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_i8, u_tr16, RoundMode::CAST_RINT, TILE * blk_dim);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(g_tx_d[static_cast<int64_t>(ls0) * blk_dim], u_i8, TILE * blk_dim);
        DataCopy(g_tx_s[static_cast<int64_t>(ls0) * sc_stride], u_sc16, TILE * sc_stride);
        PipeBarrier<PIPE_ALL>();
    }
}

// -----------------------------------------------------------------------------
// 28. ominix_ulysses_unpack_out_i8_q8
// Unpacks INT8 Ulysses AllToAll output -> FP16 and/or row-quantized INT8 [SL, W*HL*128]
// Supports any D = W * HL * 128 <= 7168, HL <= 16 (covers both Qimg21 D=4096 & H3 D=7168!)
// flags: bit0=EMIT_I8, bit1=EMIT_F16
// -----------------------------------------------------------------------------
extern "C" __global__ __aicore__ void ominix_ulysses_unpack_out_i8_q8(
    GM_ADDR o_rx_i8,
    GM_ADDR out_f16,
    GM_ADDR out_i8,
    GM_ADDR out_sc_f32,
    int64_t W64,
    int64_t SL64,
    int64_t HL64,
    int64_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t W  = static_cast<int32_t>(W64);
    const int32_t SL = static_cast<int32_t>(SL64);
    const int32_t HL = static_cast<int32_t>(HL64);
    constexpr int32_t HD   = 128;
    // Each peer's scale row takes one 32-byte block in UB after DataCopyPad.
    constexpr int32_t UB_STRIDE = 16;
    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int32_t D = W * HL * HD;
    if (W <= 0 || SL <= 0 || (SL & 7) != 0 || D <= 0 || D > 7168 || HL <= 0 || HL > 16) return;

    const bool emit_i8  = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const int64_t data_bytes_per_peer  = static_cast<int64_t>(SL) * blk_dim;
    const int64_t scale_halfs_per_peer = static_cast<int64_t>(SL) * sc_stride;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const RowRange rows = split_rows(SL);
    if (rows.count == 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in_i8, b_h16, b_xf, b_abs, b_oi8, b_sc16, b_scf, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_in_i8, D * sizeof(int8_t));
    pipe.InitBuffer(b_h16,   D * sizeof(half));
    pipe.InitBuffer(b_xf,    D * sizeof(float));
    pipe.InitBuffer(b_abs,   D * sizeof(float));
    pipe.InitBuffer(b_oi8,   D * sizeof(int8_t));
    const int32_t heads = W * HL;
    const int32_t padded = (heads + 7) & ~7;
    TBuf<TPosition::VECCALC> b_index, b_compact;
    pipe.InitBuffer(b_index, padded * sizeof(uint32_t));
    pipe.InitBuffer(b_compact, padded * sizeof(float));
    pipe.InitBuffer(b_sc16,  W * UB_STRIDE * sizeof(half));
    pipe.InitBuffer(b_scf,   W * UB_STRIDE * sizeof(float));
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    constexpr int32_t SC_BLK = 64;
    pipe.InitBuffer(b_scbuf, SC_BLK * sizeof(float));

    LocalTensor<int8_t> u_in_i8 = b_in_i8.Get<int8_t>();
    LocalTensor<half>   u_h16   = b_h16.Get<half>();
    LocalTensor<float>  u_xf    = b_xf.Get<float>(), u_abs = b_abs.Get<float>();
    LocalTensor<int8_t> u_oi8   = b_oi8.Get<int8_t>();
    LocalTensor<half>   u_sc16  = b_sc16.Get<half>();
    LocalTensor<float>  u_scf   = b_scf.Get<float>();
    LocalTensor<float>  u_work  = b_work.Get<float>(), u_sc = b_sc.Get<float>(), u_scbuf = b_scbuf.Get<float>();

    GlobalTensor<half>   g_of16, g_rx_s;
    GlobalTensor<int8_t> g_oi8, g_rx_d;
    GlobalTensor<float>  g_osc;
    if (emit_f16) g_of16.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out_f16), static_cast<int64_t>(SL) * D);
    if (emit_i8) {
        g_oi8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8), static_cast<int64_t>(SL) * D);
        g_osc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_sc_f32), SL);
    }

    LocalTensor<float> compact = b_compact.Get<float>();
    LocalTensor<uint32_t> offsets = b_index.Get<uint32_t>();
    for (int32_t p = 0; p < W; ++p) {
        for (int32_t h = 0; h < HL; ++h) offsets.SetValue(p * HL + h, (p * UB_STRIDE + h) * 4);
    }
    PipeBarrier<PIPE_ALL>();

    // One strided transfer for all peers. Use byte strides since a peer
    // chunk can exceed the 16-bit DataCopy stride limit on long videos.
    auto base = reinterpret_cast<__gm__ int8_t*>(o_rx_i8);
    g_rx_d.SetGlobalBuffer(base, W * chunk_bytes);
    g_rx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(base + data_bytes_per_peer),
                           (W * chunk_bytes - data_bytes_per_peer) / 2);
    DataCopyExtParams cd{static_cast<uint16_t>(W), static_cast<uint32_t>(blk_dim),
                         static_cast<uint32_t>(chunk_bytes - blk_dim), 0, 0};
    DataCopyExtParams cs{static_cast<uint16_t>(W), static_cast<uint32_t>(sc_stride * 2),
                         static_cast<uint32_t>(chunk_bytes - sc_stride * 2), 0, 0};
    DataCopyPadExtParams<half> ps{false, 0, 0, static_cast<half>(0)};
    DataCopyPadExtParams<int8_t> pd{false, 0, 0, 0};
    int32_t sc_count = 0;
    for (int32_t i = 0; i < rows.count; ++i) {
        const int32_t s = rows.first + i;
        const int64_t off = static_cast<int64_t>(s) * D;
        DataCopyPad(u_in_i8, g_rx_d[static_cast<int64_t>(s) * blk_dim], cd, pd);
        DataCopyPad(u_sc16, g_rx_s[static_cast<int64_t>(s) * sc_stride], cs, ps);
        PipeBarrier<PIPE_ALL>();
        Cast(u_scf, u_sc16, RoundMode::CAST_NONE, W * UB_STRIDE);
        Cast(u_h16, u_in_i8, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
        Gather(compact, u_scf, offsets, 0u, static_cast<uint32_t>(heads));
        PipeBarrier<PIPE_V>();
        Brcb(u_abs, compact, static_cast<uint8_t>(padded / 8), BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams rp{1, 1, 0, 16, 16, 1};
        Mul(u_xf, u_xf, u_abs, 64, heads, rp);
        Mul(u_xf[64], u_xf[64], u_abs, 64, heads, rp);
        PipeBarrier<PIPE_V>();
        if (emit_f16) {
            Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g_of16[off], u_h16, D);
            PipeBarrier<PIPE_ALL>();
        }
        if (emit_i8) {
            float sc = dynamic_quant_ub(u_xf, u_abs, u_h16, u_oi8, u_work, u_sc, D, 1.0e-8f);
            DataCopy(g_oi8[off], u_oi8, D);
            u_scbuf.SetValue(sc_count++, sc);
            PipeBarrier<PIPE_ALL>();
            if (sc_count == SC_BLK || i + 1 == rows.count) {
                DataCopyExtParams cp{1, static_cast<uint32_t>(sc_count * 4), 0, 0, 0};
                DataCopyPad(g_osc[s + 1 - sc_count], u_scbuf, cp);
                PipeBarrier<PIPE_ALL>();
                sc_count = 0;
            }
        }
    }
}
