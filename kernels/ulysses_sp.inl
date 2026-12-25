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
    const int32_t TILE     = (HL <= 8) ? 8 : 4;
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
    TBuf<TPosition::VECCALC> b_i8, b_h16, b_f32, b_o16, b_sc16, b_scf;
    pipe.InitBuffer(b_i8,   TILE * blk_dim * sizeof(int8_t));
    pipe.InitBuffer(b_h16,  TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_f32,  TILE * blk_dim * sizeof(float));
    pipe.InitBuffer(b_o16,  TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_sc16, TILE * sc_stride * sizeof(half));
    pipe.InitBuffer(b_scf,  TILE * sc_stride * sizeof(float));

    LocalTensor<int8_t> u_i8   = b_i8.Get<int8_t>();
    LocalTensor<half>   u_h16  = b_h16.Get<half>(), u_o16 = b_o16.Get<half>();
    LocalTensor<float>  u_f32  = b_f32.Get<float>();
    LocalTensor<half>   u_sc16 = b_sc16.Get<half>();
    LocalTensor<float>  u_scf  = b_scf.Get<float>();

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
            Cast(u_scf, u_sc16, RoundMode::CAST_NONE, TILE * sc_stride);
            Cast(u_h16, u_i8,   RoundMode::CAST_NONE, valid * blk_dim);
            PipeBarrier<PIPE_V>();
            Cast(u_f32, u_h16,  RoundMode::CAST_NONE, valid * blk_dim);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < valid; ++i) {
                for (int32_t h = 0; h < HL; ++h) {
                    Muls(u_f32[(i * HL + h) * HD], u_f32[(i * HL + h) * HD], u_scf.GetValue(i * sc_stride + h), HD);
                }
            }
            PipeBarrier<PIPE_V>();
            Cast(u_h16, u_f32, RoundMode::CAST_RINT, valid * blk_dim);
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < HL; ++h) {
                for (int32_t i = 0; i < valid; ++i) {
                    DataCopy(u_o16[(h * valid + i) * HD], u_h16[(i * HL + h) * HD], HD);
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(g_dst[(static_cast<int64_t>(h) * dst_stride + dst_off + s0) * HD], u_o16[h * valid * HD], valid * HD);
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
    TBuf<TPosition::VECCALC> b_in16, b_tr16, b_f32, b_abs, b_red, b_i8, b_sc16;
    pipe.InitBuffer(b_in16, TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_tr16, TILE * blk_dim * sizeof(half));
    pipe.InitBuffer(b_f32,  TILE * blk_dim * sizeof(float));
    pipe.InitBuffer(b_abs,  TILE * blk_dim * sizeof(float));
    pipe.InitBuffer(b_red,  TILE * HL * 4 * sizeof(float));
    pipe.InitBuffer(b_i8,   TILE * blk_dim * sizeof(int8_t));
    pipe.InitBuffer(b_sc16, TILE * sc_stride * sizeof(half));

    LocalTensor<half>   u_in16 = b_in16.Get<half>(), u_tr16 = b_tr16.Get<half>();
    LocalTensor<float>  u_f32  = b_f32.Get<float>(), u_abs  = b_abs.Get<float>(), u_red = b_red.Get<float>();
    LocalTensor<int8_t> u_i8   = b_i8.Get<int8_t>();
    LocalTensor<half>   u_sc16 = b_sc16.Get<half>();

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
                Duplicate(u_in16, static_cast<half>(0.0f), TILE * blk_dim);
                PipeBarrier<PIPE_ALL>();
            }
            for (int32_t h = 0; h < HL; ++h) {
                DataCopy(u_in16[h * TILE * HD], g_in[(static_cast<int64_t>(h) * S_cur + gs0) * HD], valid * HD);
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < TILE; ++i) {
                for (int32_t h = 0; h < HL; ++h) {
                    DataCopy(u_tr16[(i * HL + h) * HD], u_in16[(h * TILE + i) * HD], HD);
                }
            }
            PipeBarrier<PIPE_ALL>();
            Cast(u_f32, u_tr16, RoundMode::CAST_NONE, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            Abs(u_abs, u_f32, TILE * blk_dim);
            PipeBarrier<PIPE_V>();
            WholeReduceMax<float>(u_red, u_abs, 64, TILE * HL * 2, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < TILE; ++i) {
                for (int32_t h = 0; h < HL; ++h) {
                    int32_t idx = i * HL + h;
                    float m0 = u_red.GetValue(4 * idx);
                    float m1 = u_red.GetValue(4 * idx + 2);
                    float sc = (m0 > m1 ? m0 : m1) / 127.0f;
                    if (sc < 1.0e-7f) sc = 1.0e-7f;
                    half sc_h = static_cast<half>(sc);
                    u_sc16.SetValue(i * sc_stride + h, sc_h);
                    Muls(u_f32[idx * HD], u_f32[idx * HD], 1.0f / static_cast<float>(sc_h), HD);
                }
                for (int32_t h = HL; h < sc_stride; ++h) u_sc16.SetValue(i * sc_stride + h, static_cast<half>(1.0e-7f));
            }
            PipeBarrier<PIPE_V>();
            Mins(u_f32, u_f32, 127.0f, TILE * blk_dim);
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
    constexpr int32_t TILE = 8;
    const int32_t blk_dim   = HL * HD;
    const int32_t sc_stride = (HL + 7) & ~7;
    const int32_t D = W * HL * HD;
    if (W <= 0 || SL <= 0 || (SL & 7) != 0 || D <= 0 || D > 7168 || HL <= 0 || HL > 16) return;

    const bool emit_i8  = (flags & 1LL) != 0;
    const bool emit_f16 = (flags & 2LL) != 0;
    const int64_t data_bytes_per_peer  = static_cast<int64_t>(SL) * blk_dim;
    const int64_t scale_halfs_per_peer = static_cast<int64_t>(SL) * sc_stride;
    const int64_t chunk_bytes = data_bytes_per_peer + scale_halfs_per_peer * 2;
    const int32_t n_tiles = SL / TILE;

    const int32_t bid  = static_cast<int32_t>(GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(GetBlockNum());

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in_i8, b_h16, b_xf, b_abs, b_oi8, b_sc16, b_scf, b_work, b_sc, b_scbuf;
    pipe.InitBuffer(b_in_i8, D * sizeof(int8_t));
    pipe.InitBuffer(b_h16,   D * sizeof(half));
    pipe.InitBuffer(b_xf,    D * sizeof(float));
    pipe.InitBuffer(b_abs,   D * sizeof(float));
    pipe.InitBuffer(b_oi8,   D * sizeof(int8_t));
    pipe.InitBuffer(b_sc16,  W * TILE * sc_stride * sizeof(half));
    pipe.InitBuffer(b_scf,   W * TILE * sc_stride * sizeof(float));
    pipe.InitBuffer(b_work,  4096);
    pipe.InitBuffer(b_sc,    64);
    pipe.InitBuffer(b_scbuf, TILE * sizeof(float));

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

    for (int32_t tile = bid; tile < n_tiles; tile += bnum) {
        const int32_t s0 = tile * TILE;
        for (int32_t p = 0; p < W; ++p) {
            const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
            g_rx_s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(reinterpret_cast<__gm__ int8_t*>(o_rx_i8) + peer_base + data_bytes_per_peer), scale_halfs_per_peer);
            DataCopy(u_sc16[p * TILE * sc_stride], g_rx_s[static_cast<int64_t>(s0) * sc_stride], TILE * sc_stride);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(u_scf, u_sc16, RoundMode::CAST_NONE, W * TILE * sc_stride);
        PipeBarrier<PIPE_ALL>();

        for (int32_t ti = 0; ti < TILE; ++ti) {
            const int32_t s = s0 + ti;
            for (int32_t p = 0; p < W; ++p) {
                const int64_t peer_base = static_cast<int64_t>(p) * chunk_bytes;
                g_rx_d.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(o_rx_i8) + peer_base, data_bytes_per_peer);
                DataCopy(u_in_i8[p * blk_dim], g_rx_d[static_cast<int64_t>(s) * blk_dim], blk_dim);
            }
            PipeBarrier<PIPE_ALL>();
            Cast(u_h16, u_in_i8, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Cast(u_xf, u_h16, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_ALL>();
            for (int32_t p = 0; p < W; ++p) {
                const int32_t sb = (p * TILE + ti) * sc_stride;
                for (int32_t h = 0; h < HL; ++h) {
                    Muls(u_xf[(p * HL + h) * HD], u_xf[(p * HL + h) * HD], u_scf.GetValue(sb + h), HD);
                }
            }
            PipeBarrier<PIPE_V>();
            if (emit_f16) {
                Cast(u_h16, u_xf, RoundMode::CAST_RINT, D);
                PipeBarrier<PIPE_ALL>();
                DataCopy(g_of16[static_cast<int64_t>(s) * D], u_h16, D);
                PipeBarrier<PIPE_ALL>();
            }
            if (emit_i8) {
                float sc = dynamic_quant_ub(u_xf, u_abs, u_h16, u_oi8, u_work, u_sc, D, 1.0e-8f);
                DataCopy(g_oi8[static_cast<int64_t>(s) * D], u_oi8, D);
                u_scbuf.SetValue(ti, sc);
                PipeBarrier<PIPE_ALL>();
            }
        }
        if (emit_i8) {
            DataCopy(g_osc[s0], u_scbuf, TILE);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
