// ============================================================================
// test_aiv_c.cpp — Full 28-kernel Ascend 910B hardware parity & microbenchmark
//                  verification for the C/C++ binding of ominix-aiv-kernels.
//
// Zero compile-time link dependency on libascendcl.so (uses dlopen via
// ominix_aiv + minimal runtime ACL helpers for malloc/memcpy/sync).
// ============================================================================

#include "ominix_aiv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

// Minimal runtime ACL symbols for test buffer management
namespace {
using aclError = int32_t;
using aclrtStream = void*;
struct AclTestApi {
    aclError (*aclInit)(const char*);
    aclError (*aclFinalize)();
    aclError (*aclrtSetDevice)(int32_t);
    aclError (*aclrtCreateStream)(aclrtStream*);
    aclError (*aclrtDestroyStream)(aclrtStream);
    aclError (*aclrtSynchronizeStream)(aclrtStream);
    aclError (*aclrtMalloc)(void**, size_t, int32_t);
    aclError (*aclrtFree)(void*);
    aclError (*aclrtMemcpy)(void*, size_t, const void*, size_t, int32_t);
    aclError (*aclrtMemset)(void*, size_t, int32_t, size_t);
} g_acl{};

bool load_acl() {
    void* lib = dlopen("libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
    if (!lib) lib = dlopen("/usr/local/Ascend/cann-9.3.0/aarch64-linux/lib64/libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
    if (!lib) lib = dlopen("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "dlopen(libascendcl.so) failed: %s\n", dlerror()); return false; }
    auto sym = [&](const char* n) { return dlsym(lib, n); };
    g_acl.aclInit                = (decltype(g_acl.aclInit))sym("aclInit");
    g_acl.aclFinalize            = (decltype(g_acl.aclFinalize))sym("aclFinalize");
    g_acl.aclrtSetDevice         = (decltype(g_acl.aclrtSetDevice))sym("aclrtSetDevice");
    g_acl.aclrtCreateStream      = (decltype(g_acl.aclrtCreateStream))sym("aclrtCreateStream");
    g_acl.aclrtDestroyStream     = (decltype(g_acl.aclrtDestroyStream))sym("aclrtDestroyStream");
    g_acl.aclrtSynchronizeStream = (decltype(g_acl.aclrtSynchronizeStream))sym("aclrtSynchronizeStream");
    g_acl.aclrtMalloc            = (decltype(g_acl.aclrtMalloc))sym("aclrtMalloc");
    g_acl.aclrtFree              = (decltype(g_acl.aclrtFree))sym("aclrtFree");
    g_acl.aclrtMemcpy            = (decltype(g_acl.aclrtMemcpy))sym("aclrtMemcpy");
    g_acl.aclrtMemset            = (decltype(g_acl.aclrtMemset))sym("aclrtMemset");
    return g_acl.aclInit && g_acl.aclrtMalloc && g_acl.aclrtMemcpy && g_acl.aclrtSynchronizeStream;
}

constexpr int32_t ACL_MEM_HUGE_FIRST = 0;
constexpr int32_t ACL_H2D = 1;
constexpr int32_t ACL_D2H = 2;

void* dmalloc(size_t n) {
    void* p = nullptr;
    if (g_acl.aclrtMalloc(&p, std::max<size_t>(n, 64), ACL_MEM_HUGE_FIRST) != 0) {
        fprintf(stderr, "aclrtMalloc(%zu) failed\n", n);
        std::exit(1);
    }
    return p;
}
void h2d(void* dst, const void* src, size_t n) { g_acl.aclrtMemcpy(dst, n, src, n, ACL_H2D); }
void d2h(void* dst, const void* src, size_t n) { g_acl.aclrtMemcpy(dst, n, src, n, ACL_D2H); }

uint16_t f32_to_bf16(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded = (static_cast<uint32_t>(exp) << 10) + ((mant + 0x0FFFu + lsb) >> 13);
    return static_cast<uint16_t>(sign | rounded);
}
float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    int32_t  exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) { float f; std::memcpy(&f, &sign, 4); return f; }
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31) return sign ? -INFINITY : INFINITY;
    uint32_t u = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (mant << 13);
    float f; std::memcpy(&f, &u, 4);
    return f;
}

std::vector<float> lcg(size_t n, uint64_t seed, float scale) {
    std::vector<float> v(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        double u = static_cast<double>(s >> 33) / static_cast<double>(1ULL << 31) * 2.0 - 1.0;
        v[i] = static_cast<float>(u * scale);
    }
    return v;
}

int g_pass = 0, g_fail = 0;
void check(const char* name, double max_abs, double tol, double us) {
    bool ok = std::isfinite(max_abs) && max_abs <= tol;
    printf("  [%s] %-36s max_abs=%-10.6f tol=%-8.5f  lat=%7.1f us\n",
           ok ? "PASS" : "FAIL", name, max_abs, tol, us);
    if (ok) ++g_pass; else ++g_fail;
}

template <class Fn>
double bench_us(aclrtStream st, Fn&& fn, int iters = 10) {
    fn();
    g_acl.aclrtSynchronizeStream(st);
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    g_acl.aclrtSynchronizeStream(st);
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
}

} // namespace

int main(int argc, char** argv) {
    int dev_id = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (!load_acl()) return 1;
    g_acl.aclInit(nullptr);
    g_acl.aclrtSetDevice(dev_id);
    aclrtStream stream = nullptr;
    g_acl.aclrtCreateStream(&stream);

    size_t elf_len = 0;
    const uint8_t* elf = ominix_aiv_get_elf_bytes(&elf_len);
    printf("=== ominix-aiv-kernels C/C++ 910B Hardware Parity Suite (dev=%d, ELF=%zu B) ===\n", dev_id, elf_len);
    (void)elf;

    ominix_aiv_handle_t* h = ominix_aiv_get_device_handle(dev_id, nullptr);
    if (!h) { fprintf(stderr, "Failed to load ominix-aiv-kernels!\n"); return 1; }

    // 1. ominix_rmsnorm_quant_i8_bf16 (D=5120, T=4, DS4F exact config)
    {
        int T = 4, D = 5120;
        auto xf = lcg(T * D, 11, 2.0f), gf = lcg(D, 12, 1.0f);
        std::vector<uint16_t> xb(T * D), gb(D), yb(T * D);
        for (int i = 0; i < T * D; ++i) xb[i] = f32_to_bf16(xf[i]);
        for (int i = 0; i < D; ++i) gb[i] = f32_to_bf16(gf[i]);
        void *dx = dmalloc(T*D*2), *dg = dmalloc(D*2), *dyb = dmalloc(T*D*2), *dyi = dmalloc(T*D), *dysc = dmalloc(T*4);
        h2d(dx, xb.data(), T*D*2); h2d(dg, gb.data(), D*2);
        double us = bench_us(stream, [&]() {
            ominix_aiv_rmsnorm_quant_i8_bf16(h, stream, dx, nullptr, dg, dyb, dyi, dysc, T, D, 1e-6f,
                OMINIX_NORM_BF16_EMIT_BF16 | OMINIX_NORM_BF16_EMIT_I8 | OMINIX_NORM_BF16_ROUND_BEFORE_QUANT);
        });
        std::vector<int8_t> yi(T*D); std::vector<float> ysc(T);
        d2h(yb.data(), dyb, T*D*2); d2h(yi.data(), dyi, T*D); d2h(ysc.data(), dysc, T*4);
        double ma = 0.0;
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) { double v = bf16_to_f32(xb[t*D+d]); ss += v*v; }
            double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            double amax = 0.0; std::vector<float> ref(D);
            for (int d = 0; d < D; ++d) {
                float r = bf16_to_f32(f32_to_bf16(static_cast<float>(bf16_to_f32(xb[t*D+d]) * inv * bf16_to_f32(gb[d]))));
                ref[d] = r; amax = std::max(amax, (double)std::fabs(r));
                ma = std::max(ma, std::fabs((double)bf16_to_f32(yb[t*D+d]) - r));
            }
            double sc_ref = amax / 127.0;
            ma = std::max(ma, std::fabs((double)ysc[t] - sc_ref));
            for (int d = 0; d < D; ++d) {
                double deq = yi[t*D+d] * (double)ysc[t];
                ma = std::max(ma, std::fabs(deq - ref[d]) / std::max(1.0, amax));
            }
        }
        check("1. ominix_rmsnorm_quant_i8_bf16", ma, 0.03, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(dg); g_acl.aclrtFree(dyb); g_acl.aclrtFree(dyi); g_acl.aclrtFree(dysc);
    }

    // 2. ominix_rmsnorm_quant_i8_f16 (D=3072, T=8, Qwen-Image-2.1 / Qwen3)
    {
        int T = 8, D = 3072;
        auto xf = lcg(T * D, 21, 1.5f), rf = lcg(T * D, 22, 1.0f), gf = lcg(D, 23, 1.0f);
        std::vector<uint16_t> xh(T * D), rh(T * D), yh(T * D);
        for (int i = 0; i < T * D; ++i) { xh[i] = f32_to_f16(xf[i]); rh[i] = f32_to_f16(rf[i]); }
        void *dx = dmalloc(T*D*2), *dr = dmalloc(T*D*2), *dg = dmalloc(D*4), *dy = dmalloc(T*D*2), *di = dmalloc(T*D), *dsc = dmalloc(T*4);
        h2d(dx, xh.data(), T*D*2); h2d(dr, rh.data(), T*D*2); h2d(dg, gf.data(), D*4);
        ominix_aiv_rmsnorm_quant_i8_f16(h, stream, dx, dr, dg, dy, di, dsc, T, D, 1e-6f,
            OMINIX_NORM_F16_ADD_RESIDUAL | OMINIX_NORM_F16_DO_NORM | OMINIX_NORM_F16_EMIT_F16 | OMINIX_NORM_F16_EMIT_I8 | OMINIX_NORM_F16_ROUND_BEFORE_QUANT);
        g_acl.aclrtSynchronizeStream(stream);
        std::vector<int8_t> yi(T*D); std::vector<float> ysc(T);
        d2h(yh.data(), dy, T*D*2); d2h(yi.data(), di, T*D); d2h(ysc.data(), dsc, T*4);
        double ma = 0.0;
        for (int t = 0; t < T; ++t) {
            double ss = 0.0; std::vector<double> s(D);
            for (int d = 0; d < D; ++d) {
                s[d] = f16_to_f32(f32_to_f16(f16_to_f32(xh[t*D+d]) + f16_to_f32(rh[t*D+d])));
                ss += s[d]*s[d];
            }
            double inv = 1.0 / std::sqrt(ss / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                double ref = f16_to_f32(f32_to_f16(static_cast<float>(s[d] * inv * gf[d])));
                ma = std::max(ma, std::fabs((double)f16_to_f32(yh[t*D+d]) - ref));
            }
        }
        double us = bench_us(stream, [&]() {
            ominix_aiv_rmsnorm_quant_i8_f16(h, stream, dx, nullptr, dg, dy, di, dsc, T, D, 1e-6f,
                OMINIX_NORM_F16_DO_NORM | OMINIX_NORM_F16_EMIT_F16 | OMINIX_NORM_F16_EMIT_I8);
        });
        check("2. ominix_rmsnorm_quant_i8_f16", ma, 0.02, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(dr); g_acl.aclrtFree(dg); g_acl.aclrtFree(dy); g_acl.aclrtFree(di); g_acl.aclrtFree(dsc);
    }

    // 3 & 4. dynamic_quant_{bf16,f16}_i8
    for (int is_f16 = 0; is_f16 < 2; ++is_f16) {
        int T = 8, D = 4096;
        auto xf = lcg(T*D, 30 + is_f16, 3.0f);
        std::vector<uint16_t> x16(T*D);
        for (int i = 0; i < T*D; ++i) x16[i] = is_f16 ? f32_to_f16(xf[i]) : f32_to_bf16(xf[i]);
        void *dx = dmalloc(T*D*2), *di = dmalloc(T*D), *dsc = dmalloc(T*4);
        h2d(dx, x16.data(), T*D*2);
        double us = bench_us(stream, [&]() {
            if (is_f16) ominix_aiv_dynamic_quant_f16_i8(h, stream, dx, di, dsc, T, D);
            else        ominix_aiv_dynamic_quant_bf16_i8(h, stream, dx, di, dsc, T, D);
        });
        std::vector<int8_t> yi(T*D); std::vector<float> ysc(T);
        d2h(yi.data(), di, T*D); d2h(ysc.data(), dsc, T*4);
        double ma = 0.0;
        for (int t = 0; t < T; ++t) {
            double amax = 0.0;
            for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs((double)(is_f16 ? f16_to_f32(x16[t*D+d]) : bf16_to_f32(x16[t*D+d]))));
            ma = std::max(ma, std::fabs((double)ysc[t] - amax / 127.0));
        }
        check(is_f16 ? "4. ominix_dynamic_quant_f16_i8" : "3. ominix_dynamic_quant_bf16_i8", ma, 1e-4, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(di); g_acl.aclrtFree(dsc);
    }

    // 5. ominix_layernorm_bf16
    {
        int T = 4, D = 5632;
        auto xf = lcg(T*D, 51, 2.0f), wf = lcg(D, 52, 1.0f), bf = lcg(D, 53, 0.5f);
        std::vector<uint16_t> xb(T*D), wb(D), bb(D), ob(T*D);
        for (int i = 0; i < T*D; ++i) xb[i] = f32_to_bf16(xf[i]);
        for (int i = 0; i < D; ++i) { wb[i] = f32_to_bf16(wf[i]); bb[i] = f32_to_bf16(bf[i]); }
        void *dx = dmalloc(T*D*2), *dw = dmalloc(D*2), *db = dmalloc(D*2), *do_ = dmalloc(T*D*2);
        h2d(dx, xb.data(), T*D*2); h2d(dw, wb.data(), D*2); h2d(db, bb.data(), D*2);
        double us = bench_us(stream, [&]() { ominix_aiv_layernorm_bf16(h, stream, dx, dw, db, do_, T, D, 1e-6f); });
        d2h(ob.data(), do_, T*D*2);
        double ma = 0.0;
        for (int t = 0; t < T; ++t) {
            double mean = 0.0;
            for (int d = 0; d < D; ++d) mean += bf16_to_f32(xb[t*D+d]);
            mean /= D;
            double var = 0.0;
            for (int d = 0; d < D; ++d) { double v = bf16_to_f32(xb[t*D+d]) - mean; var += v*v; }
            double inv = 1.0 / std::sqrt(var / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                double ref = bf16_to_f32(f32_to_bf16(static_cast<float>((bf16_to_f32(xb[t*D+d]) - mean) * inv * bf16_to_f32(wb[d]) + bf16_to_f32(bb[d]))));
                ma = std::max(ma, std::fabs((double)bf16_to_f32(ob[t*D+d]) - ref));
            }
        }
        check("5. ominix_layernorm_bf16", ma, 0.02, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(dw); g_acl.aclrtFree(db); g_acl.aclrtFree(do_);
    }

    // 6. ominix_gated_rmsnorm_bf16
    {
        int T = 4, H = 32, HD = 64;
        auto xf = lcg(T*H*HD, 61, 1.5f), gf = lcg(T*H*HD, 62, 1.5f), wf = lcg(H*HD, 63, 1.0f);
        std::vector<uint16_t> xb(T*H*HD), gb(T*H*HD), wb(H*HD), ob(T*H*HD);
        for (size_t i = 0; i < xb.size(); ++i) { xb[i] = f32_to_bf16(xf[i]); gb[i] = f32_to_bf16(gf[i]); }
        for (size_t i = 0; i < wb.size(); ++i) wb[i] = f32_to_bf16(wf[i]);
        void *dx = dmalloc(xb.size()*2), *dg = dmalloc(gb.size()*2), *dw = dmalloc(wb.size()*2), *do_ = dmalloc(ob.size()*2);
        h2d(dx, xb.data(), xb.size()*2); h2d(dg, gb.data(), gb.size()*2); h2d(dw, wb.data(), wb.size()*2);
        double us = bench_us(stream, [&]() { ominix_aiv_gated_rmsnorm_bf16(h, stream, dx, dg, dw, do_, T, H, 0, 0, 1e-6f); });
        d2h(ob.data(), do_, ob.size()*2);
        double ma = 0.0;
        for (int idx = 0; idx < T*H; ++idx) {
            int hh = idx % H;
            double ss = 0.0; std::vector<double> y(HD);
            for (int d = 0; d < HD; ++d) {
                double xv = bf16_to_f32(xb[idx*HD+d]), gv = bf16_to_f32(gb[idx*HD+d]);
                y[d] = xv * (gv / (1.0 + std::exp(-gv))); ss += y[d]*y[d];
            }
            double inv = 1.0 / std::sqrt(ss / HD + 1e-6);
            for (int d = 0; d < HD; ++d) {
                double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(y[d] * inv * bf16_to_f32(wb[hh*HD+d]))));
                ma = std::max(ma, std::fabs((double)bf16_to_f32(ob[idx*HD+d]) - ref));
            }
        }
        check("6. ominix_gated_rmsnorm_bf16", ma, 0.03, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(dg); g_acl.aclrtFree(dw); g_acl.aclrtFree(do_);
    }

    // 7,8,9,10. AdaLN + GateRes (BF16 & F16)
    for (int is_f16 = 0; is_f16 < 2; ++is_f16) {
        int T = 8, D = 5376, M = 4;
        auto xf = lcg(T*D, 70+is_f16, 1.0f), df = lcg(T*D, 72+is_f16, 0.5f);
        auto nf = lcg(D, 74, 1.0f), shf = lcg(M*D, 75, 0.2f), scf = lcg(M*D, 76, 0.2f), gtf = lcg(M*D, 77, 0.5f);
        std::vector<uint16_t> x(T*D), dl(T*D), nw(D), sh(M*D), sc(M*D), gt(M*D), out(T*D);
        auto cvt = [&](float v) { return is_f16 ? f32_to_f16(v) : f32_to_bf16(v); };
        auto dec = [&](uint16_t u) { return is_f16 ? f16_to_f32(u) : bf16_to_f32(u); };
        for (int i = 0; i < T*D; ++i) { x[i] = cvt(xf[i]); dl[i] = cvt(df[i]); }
        for (int i = 0; i < D; ++i) nw[i] = cvt(nf[i]);
        for (int i = 0; i < M*D; ++i) { sh[i] = cvt(shf[i]); sc[i] = cvt(scf[i]); gt[i] = cvt(gtf[i]); }
        std::vector<int32_t> idx(T); for (int t = 0; t < T; ++t) idx[t] = t % M;
        void *dx=dmalloc(T*D*2), *dd=dmalloc(T*D*2), *dn=dmalloc(D*2), *dsh=dmalloc(M*D*2), *dsc=dmalloc(M*D*2),
             *dgt=dmalloc(M*D*2), *didx=dmalloc(T*4), *dout=dmalloc(T*D*2), *di8=dmalloc(T*D), *dosc=dmalloc(T*4);
        h2d(dx, x.data(), T*D*2); h2d(dd, dl.data(), T*D*2); h2d(dn, nw.data(), D*2);
        h2d(dsh, sh.data(), M*D*2); h2d(dsc, sc.data(), M*D*2); h2d(dgt, gt.data(), M*D*2); h2d(didx, idx.data(), T*4);

        double us_ad = bench_us(stream, [&]() {
            if (is_f16) ominix_aiv_rmsnorm_adaln_quant_i8_f16(h, stream, dx, dd, dn, dsh, dsc, dgt, didx, dout, di8, dosc, T, D, 1e-5f, OMINIX_ADALN_EMIT_FLOAT16 | OMINIX_ADALN_EMIT_I8);
            else        ominix_aiv_rmsnorm_adaln_quant_i8_bf16(h, stream, dx, dd, dn, dsh, dsc, dgt, didx, dout, di8, dosc, T, D, 1e-5f, OMINIX_ADALN_EMIT_FLOAT16 | OMINIX_ADALN_EMIT_I8);
        });
        d2h(out.data(), dout, T*D*2);
        double ma = 0.0;
        for (int t = 0; t < T; ++t) {
            double ss = 0.0; for (int d = 0; d < D; ++d) { double v = dec(x[t*D+d]); ss += v*v; }
            double inv = 1.0 / std::sqrt(ss / D + 1e-5);
            int m = idx[t];
            for (int d = 0; d < D; ++d) {
                double ref = dec(cvt(static_cast<float>(dec(x[t*D+d]) * inv * dec(nw[d]) * (1.0 + dec(sc[m*D+d])) + dec(sh[m*D+d]))));
                ma = std::max(ma, std::fabs((double)dec(out[t*D+d]) - ref));
            }
        }
        check(is_f16 ? "8. ominix_rmsnorm_adaln_q8_f16" : "7. ominix_rmsnorm_adaln_q8_bf16", ma, 0.03, us_ad);

        // gate_res
        h2d(dx, x.data(), T*D*2);
        if (is_f16) ominix_aiv_gate_res_f16(h, stream, dx, dd, dgt, didx, T, D);
        else        ominix_aiv_gate_res_bf16(h, stream, dx, dd, dgt, didx, T, D);
        g_acl.aclrtSynchronizeStream(stream);
        d2h(out.data(), dx, T*D*2);
        double ma_gr = 0.0;
        for (int t = 0; t < T; ++t) {
            int m = idx[t];
            for (int d = 0; d < D; ++d) {
                double ref = dec(cvt(static_cast<float>(dec(x[t*D+d]) + dec(dl[t*D+d]) * dec(gt[m*D+d]))));
                ma_gr = std::max(ma_gr, std::fabs((double)dec(out[t*D+d]) - ref));
            }
        }
        double us_gr = bench_us(stream, [&]() {
            if (is_f16) ominix_aiv_gate_res_f16(h, stream, dx, dd, dgt, didx, T, D);
            else        ominix_aiv_gate_res_bf16(h, stream, dx, dd, dgt, didx, T, D);
        });
        check(is_f16 ? "10. ominix_gate_res_f16" : "9. ominix_gate_res_bf16", ma_gr, 0.02, us_gr);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(dd); g_acl.aclrtFree(dn); g_acl.aclrtFree(dsh); g_acl.aclrtFree(dsc);
        g_acl.aclrtFree(dgt); g_acl.aclrtFree(didx); g_acl.aclrtFree(dout); g_acl.aclrtFree(di8); g_acl.aclrtFree(dosc);
    }

    // 11. ominix_swiglu_quant_i8_bf16 (both clipped N=2304 limit=10 & unclipped N=14336!)
    {
        int T = 4, N = 2304;
        auto xf = lcg(T*2*N, 111, 15.0f);
        std::vector<uint16_t> xb(T*2*N), yb(T*N);
        for (size_t i = 0; i < xb.size(); ++i) xb[i] = f32_to_bf16(xf[i]);
        void *dx = dmalloc(xb.size()*2), *dyb = dmalloc(T*N*2), *dyi = dmalloc(T*N), *dsc = dmalloc(T*4);
        h2d(dx, xb.data(), xb.size()*2);
        double us = bench_us(stream, [&]() {
            ominix_aiv_swiglu_quant_i8_bf16(h, stream, dx, dyb, dyi, dsc, T, N, 10.0f,
                OMINIX_SWIGLU_EMIT_I8 | OMINIX_SWIGLU_EMIT_FLOAT16 | OMINIX_SWIGLU_ROUND_BEFORE_QUANT);
        });
        d2h(yb.data(), dyb, T*N*2);
        double ma = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double g = std::min<double>(bf16_to_f32(xb[t*2*N + n]), 10.0);
                double u = std::max(-10.0, std::min(10.0, (double)bf16_to_f32(xb[t*2*N + N + n])));
                double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(g / (1.0 + std::exp(-std::max(g, -80.0))) * u)));
                ma = std::max(ma, std::fabs((double)bf16_to_f32(yb[t*N+n]) - ref));
            }
        }
        check("11. ominix_swiglu_quant_i8_bf16", ma, 0.5, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(dyb); g_acl.aclrtFree(dyi); g_acl.aclrtFree(dsc);
    }

    // 12. ominix_swiglu_quant_i8_f16 (N=14336 two-half split, MiniMax-H3!)
    {
        int T = 4, N = 14336;
        auto xf = lcg(T*2*N, 121, 2.5f);
        std::vector<uint16_t> xh(T*2*N), yh(T*N);
        for (size_t i = 0; i < xh.size(); ++i) xh[i] = f32_to_f16(xf[i]);
        void *dx = dmalloc(xh.size()*2), *dy = dmalloc(T*N*2), *di = dmalloc(T*N), *dsc = dmalloc(T*4);
        h2d(dx, xh.data(), xh.size()*2);
        double us = bench_us(stream, [&]() {
            ominix_aiv_swiglu_quant_i8_f16(h, stream, dx, dy, di, dsc, T, N, OMINIX_SWIGLU_EMIT_I8 | OMINIX_SWIGLU_EMIT_FLOAT16);
        });
        d2h(yh.data(), dy, T*N*2);
        double ma = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double g = f16_to_f32(xh[t*2*N + n]), u = f16_to_f32(xh[t*2*N + N + n]);
                double ref = f16_to_f32(f32_to_f16(static_cast<float>(g / (1.0 + std::exp(-g)) * u)));
                ma = std::max(ma, std::fabs((double)f16_to_f32(yh[t*N+n]) - ref));
            }
        }
        check("12. ominix_swiglu_quant_i8_f16", ma, 0.02, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(dy); g_acl.aclrtFree(di); g_acl.aclrtFree(dsc);
    }

    // 13 & 14. clamped_relu2 & weighted
    {
        int N = 4096;
        auto xf = lcg(N, 131, 25.0f);
        std::vector<uint16_t> xb(N), ob(N);
        for (int i = 0; i < N; ++i) xb[i] = f32_to_bf16(xf[i]);
        void *dx = dmalloc(N*2), *do_ = dmalloc(N*2);
        h2d(dx, xb.data(), N*2);
        double us = bench_us(stream, [&]() { ominix_aiv_clamped_relu2_bf16(h, stream, dx, do_, N, 16.0f); });
        d2h(ob.data(), do_, N*2);
        double ma = 0.0;
        for (int i = 0; i < N; ++i) {
            double b = bf16_to_f32(xb[i]);
            double c = 16.0 * std::tanh(std::max(-20.0, std::min(20.0, b / 16.0)));
            double r = std::max(0.0, c);
            double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(r * r)));
            ma = std::max(ma, std::fabs((double)bf16_to_f32(ob[i]) - ref));
        }
        check("13. ominix_clamped_relu2_bf16", ma, 1.5, us);

        int Ktop = 10, Hloc = 896;
        auto xwf = lcg(Ktop*Hloc, 141, 10.0f), wf = lcg(Ktop, 142, 0.5f);
        std::vector<uint16_t> xwb(Ktop*Hloc), owb(Ktop*Hloc);
        for (size_t i = 0; i < xwb.size(); ++i) xwb[i] = f32_to_bf16(xwf[i]);
        void *dxw = dmalloc(xwb.size()*2), *dw = dmalloc(Ktop*4), *dow = dmalloc(xwb.size()*2);
        h2d(dxw, xwb.data(), xwb.size()*2); h2d(dw, wf.data(), Ktop*4);
        double us2 = bench_us(stream, [&]() { ominix_aiv_clamped_relu2_weighted_bf16(h, stream, dxw, dw, dow, 0, Ktop, Hloc, 16.0f); });
        d2h(owb.data(), dow, owb.size()*2);
        double ma2 = 0.0;
        for (int k = 0; k < Ktop; ++k) for (int j = 0; j < Hloc; ++j) {
            double b = bf16_to_f32(xwb[k*Hloc+j]);
            double r = std::max(0.0, 16.0 * std::tanh(std::max(-20.0, std::min(20.0, b / 16.0))));
            float act = bf16_to_f32(f32_to_bf16(static_cast<float>(r * r)));
            double ref = bf16_to_f32(f32_to_bf16(act * wf[k]));
            ma2 = std::max(ma2, std::fabs((double)bf16_to_f32(owb[k*Hloc+j]) - ref));
        }
        check("14. ominix_clamped_relu2_weighted", ma2, 0.5, us2);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(do_); g_acl.aclrtFree(dxw); g_acl.aclrtFree(dw); g_acl.aclrtFree(dow);
    }

    // 15. ominix_bias_gelu_f16
    {
        int R = 8, C = 1024;
        auto xf = lcg(R*C, 151, 2.0f), bf = lcg(C, 152, 0.5f);
        std::vector<uint16_t> xh(R*C), bh(C), oh(R*C);
        for (int i = 0; i < R*C; ++i) xh[i] = f32_to_f16(xf[i]);
        for (int i = 0; i < C; ++i) bh[i] = f32_to_f16(bf[i]);
        void *dx = dmalloc(R*C*2), *db = dmalloc(C*2);
        h2d(dx, xh.data(), R*C*2); h2d(db, bh.data(), C*2);
        ominix_aiv_bias_gelu_f16(h, stream, dx, db, R, C, OMINIX_GELU_ADD_BIAS | OMINIX_GELU_ERF);
        g_acl.aclrtSynchronizeStream(stream);
        d2h(oh.data(), dx, R*C*2);
        double ma = 0.0;
        for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) {
            double v = f16_to_f32(xh[r*C+c]) + f16_to_f32(bh[c]);
            double ref = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
            ma = std::max(ma, std::fabs((double)f16_to_f32(oh[r*C+c]) - ref));
        }
        double us = bench_us(stream, [&]() { ominix_aiv_bias_gelu_f16(h, stream, dx, db, R, C, OMINIX_GELU_ADD_BIAS | OMINIX_GELU_ERF); });
        check("15. ominix_bias_gelu_f16", ma, 0.01, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(db);
    }

    // 16 & 17. euler_step_f32 & euler_step_f16
    {
        int N = 65536;
        auto xf = lcg(N, 161, 2.0f), vf = lcg(N, 162, 1.0f);
        void *dx = dmalloc(N*4), *dv = dmalloc(N*4);
        h2d(dx, xf.data(), N*4); h2d(dv, vf.data(), N*4);
        ominix_aiv_euler_step_f32(h, stream, dx, dv, N, -0.125f);
        g_acl.aclrtSynchronizeStream(stream);
        std::vector<float> of(N); d2h(of.data(), dx, N*4);
        double ma = 0.0; for (int i = 0; i < N; ++i) ma = std::max(ma, std::fabs((double)of[i] - (xf[i] - 0.125 * vf[i])));
        double us = bench_us(stream, [&]() { ominix_aiv_euler_step_f32(h, stream, dx, dv, N, -0.125f); });
        check("16. ominix_euler_step_f32", ma, 1e-5, us);

        std::vector<uint16_t> ph(N), lh(N); for (int i = 0; i < N; ++i) ph[i] = f32_to_f16(vf[i]);
        void *dp = dmalloc(N*2), *dl = dmalloc(N*2);
        h2d(dx, xf.data(), N*4); h2d(dp, ph.data(), N*2);
        ominix_aiv_euler_step_f16(h, stream, dx, dp, dl, N, -0.125f);
        g_acl.aclrtSynchronizeStream(stream);
        d2h(lh.data(), dl, N*2);
        double ma2 = 0.0;
        for (int i = 0; i < N; ++i) {
            double ref = f16_to_f32(f32_to_f16(xf[i] - 0.125f * f16_to_f32(ph[i])));
            ma2 = std::max(ma2, std::fabs((double)f16_to_f32(lh[i]) - ref));
        }
        double us2 = bench_us(stream, [&]() { ominix_aiv_euler_step_f16(h, stream, dx, dp, dl, N, -0.125f); });
        check("17. ominix_euler_step_f16", ma2, 0.005, us2);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(dv); g_acl.aclrtFree(dp); g_acl.aclrtFree(dl);
    }

    // 18. ominix_cast_f32_argmax_bf16
    {
        int T = 4, V = 32320;
        auto lf = lcg(T*V, 181, 10.0f);
        std::vector<uint16_t> lb(T*V);
        for (int i = 0; i < T*V; ++i) lb[i] = f32_to_bf16(lf[i]);
        lb[0*V + 12345] = f32_to_bf16(42.5f);
        lb[1*V + 32319] = f32_to_bf16(55.0f);
        lb[2*V + 7]     = f32_to_bf16(33.25f);
        lb[3*V + 20000] = f32_to_bf16(60.0f);
        void *dl = dmalloc(T*V*2), *df = dmalloc(T*V*4), *dv = dmalloc(T*4), *di = dmalloc(T*8);
        h2d(dl, lb.data(), T*V*2);
        double us = bench_us(stream, [&]() { ominix_aiv_cast_f32_argmax_bf16(h, stream, dl, df, dv, di, T, V); });
        std::vector<float> tv(T); std::vector<int64_t> ti(T);
        d2h(tv.data(), dv, T*4); d2h(ti.data(), di, T*8);
        int64_t exp_i[4] = {12345, 32319, 7, 20000};
        float   exp_v[4] = {42.5f, 55.0f, 33.25f, 60.0f};
        double ma = 0.0;
        for (int t = 0; t < T; ++t) {
            ma = std::max(ma, std::fabs((double)tv[t] - exp_v[t]));
            if (ti[t] != exp_i[t]) ma = 999.0;
        }
        check("18. ominix_cast_f32_argmax_bf16", ma, 1e-6, us);
        g_acl.aclrtFree(dl); g_acl.aclrtFree(df); g_acl.aclrtFree(dv); g_acl.aclrtFree(di);
    }

    // 19,20,21. gather_rows, scatter_weighted_add, reduce_topk
    {
        int T = 8, M = 6, D = 1536, Ktop = 4;
        auto sf = lcg(T*D, 191, 2.0f);
        std::vector<uint16_t> sb(T*D), db(M*D);
        for (int i = 0; i < T*D; ++i) sb[i] = f32_to_bf16(sf[i]);
        std::vector<int32_t> idx = {5, 1, 7, 0, 3, 2};
        std::vector<float> w = {0.2f, 0.3f, 0.5f, 0.1f, 0.4f, 0.6f};
        void *ds = dmalloc(T*D*2), *di = dmalloc(M*4), *dw = dmalloc(M*4), *dd = dmalloc(M*D*2), *dacc = dmalloc(T*D*2);
        h2d(ds, sb.data(), T*D*2); h2d(di, idx.data(), M*4); h2d(dw, w.data(), M*4);
        double us_g = bench_us(stream, [&]() { ominix_aiv_gather_rows_bf16(h, stream, ds, di, dd, 0, M, D); });
        d2h(db.data(), dd, M*D*2);
        double ma_g = 0.0;
        for (int i = 0; i < M; ++i) for (int d = 0; d < D; ++d)
            ma_g = std::max(ma_g, std::fabs((double)bf16_to_f32(db[i*D+d]) - bf16_to_f32(sb[idx[i]*D+d])));
        check("19. ominix_gather_rows_bf16", ma_g, 0.0, us_g);

        g_acl.aclrtMemset(dacc, T*D*2, 0, T*D*2);
        ominix_aiv_scatter_weighted_add_bf16(h, stream, dd, di, dw, dacc, 0, M, D);
        g_acl.aclrtSynchronizeStream(stream);
        std::vector<uint16_t> accb(T*D); d2h(accb.data(), dacc, T*D*2);
        double ma_s = 0.0;
        for (int i = 0; i < M; ++i) for (int d = 0; d < D; ++d) {
            double ref = bf16_to_f32(f32_to_bf16(w[i] * bf16_to_f32(db[i*D+d])));
            ma_s = std::max(ma_s, std::fabs((double)bf16_to_f32(accb[idx[i]*D+d]) - ref));
        }
        double us_s = bench_us(stream, [&]() { ominix_aiv_scatter_weighted_add_bf16(h, stream, dd, di, dw, dacc, 0, M, D); });
        check("20. ominix_scatter_weighted_add", ma_s, 0.02, us_s);

        std::vector<int32_t> slots(T*Ktop, -1); std::vector<float> tw(T*Ktop, 0.25f);
        for (int t = 0; t < T; ++t) for (int k = 0; k < Ktop; ++k) slots[t*Ktop+k] = (t + k) % M;
        void *dsl = dmalloc(T*Ktop*4), *dtw = dmalloc(T*Ktop*4);
        h2d(dsl, slots.data(), T*Ktop*4); h2d(dtw, tw.data(), T*Ktop*4);
        double us_r = bench_us(stream, [&]() { ominix_aiv_reduce_topk_bf16(h, stream, dd, dsl, dtw, dacc, T, Ktop, D); });
        d2h(accb.data(), dacc, T*D*2);
        double ma_r = 0.0;
        for (int t = 0; t < T; ++t) for (int d = 0; d < D; ++d) {
            double s = 0.0; for (int k = 0; k < Ktop; ++k) s += 0.25 * bf16_to_f32(db[slots[t*Ktop+k]*D+d]);
            ma_r = std::max(ma_r, std::fabs((double)bf16_to_f32(accb[t*D+d]) - bf16_to_f32(f32_to_bf16((float)s))));
        }
        check("21. ominix_reduce_topk_bf16", ma_r, 0.02, us_r);
        g_acl.aclrtFree(ds); g_acl.aclrtFree(di); g_acl.aclrtFree(dw); g_acl.aclrtFree(dd); g_acl.aclrtFree(dacc); g_acl.aclrtFree(dsl); g_acl.aclrtFree(dtw);
    }

    // 22. ominix_scale_causal_mask_f32
    {
        int T = 4, Hq = 8, N = 64, p0 = 10;
        auto xf = lcg(T*Hq*N, 221, 2.0f);
        std::vector<uint16_t> xb(T*Hq*N); for (size_t i = 0; i < xb.size(); ++i) xb[i] = f32_to_bf16(xf[i]);
        void *dx = dmalloc(xb.size()*2), *do_ = dmalloc(xb.size()*4);
        h2d(dx, xb.data(), xb.size()*2);
        double us = bench_us(stream, [&]() { ominix_aiv_scale_causal_mask_f32(h, stream, dx, nullptr, do_, T, Hq, N, p0, 0.125f); });
        std::vector<float> of(T*Hq*N); d2h(of.data(), do_, of.size()*4);
        double ma = 0.0;
        for (int t = 0; t < T; ++t) for (int hq = 0; hq < Hq; ++hq) for (int j = 0; j < N; ++j) {
            float got = of[(t*Hq+hq)*N + j];
            if (j > p0 + t) { if (!std::isinf(got) || got > 0) ma = 999.0; }
            else ma = std::max(ma, std::fabs((double)got - bf16_to_f32(xb[(t*Hq+hq)*N + j]) * 0.125));
        }
        check("22. ominix_scale_causal_mask_f32", ma, 1e-5, us);
        g_acl.aclrtFree(dx); g_acl.aclrtFree(do_);
    }

    // 23. ominix_causal_conv1d_silu_bf16
    {
        int T = 4, C = 512;
        auto sf = lcg(3*C, 231, 0.5f), xf = lcg(T*C, 232, 0.5f), wf = lcg(C*4, 233, 0.5f);
        std::vector<uint16_t> sb(3*C), xb(T*C), wb(C*4), ob(T*C), sob(3*C);
        for (size_t i = 0; i < sb.size(); ++i) sb[i] = f32_to_bf16(sf[i]);
        for (size_t i = 0; i < xb.size(); ++i) xb[i] = f32_to_bf16(xf[i]);
        for (size_t i = 0; i < wb.size(); ++i) wb[i] = f32_to_bf16(wf[i]);
        void *ds = dmalloc(sb.size()*2), *dx = dmalloc(xb.size()*2), *dw = dmalloc(wb.size()*2), *do_ = dmalloc(ob.size()*2), *dso = dmalloc(sob.size()*2);
        h2d(ds, sb.data(), sb.size()*2); h2d(dx, xb.data(), xb.size()*2); h2d(dw, wb.data(), wb.size()*2);
        double us = bench_us(stream, [&]() { ominix_aiv_causal_conv1d_silu_bf16(h, stream, ds, dx, dw, do_, dso, T, C, C); });
        d2h(ob.data(), do_, ob.size()*2);
        double ma = 0.0;
        for (int c = 0; c < C; ++c) {
            double s0 = bf16_to_f32(sb[c]), s1 = bf16_to_f32(sb[C+c]), s2 = bf16_to_f32(sb[2*C+c]);
            double w0 = bf16_to_f32(wb[c*4+0]), w1 = bf16_to_f32(wb[c*4+1]), w2 = bf16_to_f32(wb[c*4+2]), w3 = bf16_to_f32(wb[c*4+3]);
            for (int t = 0; t < T; ++t) {
                double xt = bf16_to_f32(xb[t*C+c]);
                double y = w0*s0 + w1*s1 + w2*s2 + w3*xt;
                double ref = bf16_to_f32(f32_to_bf16((float)(y / (1.0 + std::exp(-y)))));
                ma = std::max(ma, std::fabs((double)bf16_to_f32(ob[t*C+c]) - ref));
                s0 = s1; s1 = s2; s2 = xt;
            }
        }
        check("23. ominix_causal_conv1d_silu_bf16", ma, 0.02, us);
        g_acl.aclrtFree(ds); g_acl.aclrtFree(dx); g_acl.aclrtFree(dw); g_acl.aclrtFree(do_); g_acl.aclrtFree(dso);
    }

    // 24 & 25. ominix_mxfp4_dequant_bf16 & ominix_mxfp4_gemv_fused_bf16
    {
        static const double E2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};
        int N = 512, K = 1536, T = 2;
        std::vector<uint8_t> wu(N * K / 2), su(N * K / 32);
        for (size_t i = 0; i < wu.size(); ++i) wu[i] = static_cast<uint8_t>((i * 73 + 17) & 0xFF);
        for (size_t i = 0; i < su.size(); ++i) su[i] = static_cast<uint8_t>(124 + (i % 6));
        void *dw = dmalloc(wu.size()), *ds = dmalloc(su.size()), *do_ = dmalloc(N*K*2);
        h2d(dw, wu.data(), wu.size()); h2d(ds, su.data(), su.size());
        double us_d = bench_us(stream, [&]() { ominix_aiv_mxfp4_dequant_bf16(h, stream, dw, ds, do_, N, K); });
        std::vector<uint16_t> ob(N*K); d2h(ob.data(), do_, N*K*2);
        std::vector<double> wref(N*K);
        double ma_d = 0.0;
        for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) {
            uint8_t byte = wu[n*(K/2) + k/2];
            uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
            uint32_t eb = static_cast<uint32_t>(su[n*(K/32) + k/32]) << 23;
            float sc; std::memcpy(&sc, &eb, 4);
            double ref = bf16_to_f32(f32_to_bf16(static_cast<float>(E2M1[nib] * sc)));
            wref[n*K+k] = E2M1[nib] * sc;
            ma_d = std::max(ma_d, std::fabs((double)bf16_to_f32(ob[n*K+k]) - ref));
        }
        check("24. ominix_mxfp4_dequant_bf16", ma_d, 0.0, us_d);

        auto xf = lcg(T*K, 251, 0.5f);
        std::vector<uint16_t> xb(T*K), gob(T*N);
        for (int i = 0; i < T*K; ++i) xb[i] = f32_to_bf16(xf[i]);
        void *dx = dmalloc(T*K*2), *dg = dmalloc(T*N*2);
        h2d(dx, xb.data(), T*K*2);
        double us_g = bench_us(stream, [&]() { ominix_aiv_mxfp4_gemv_fused_bf16(h, stream, dx, dw, ds, nullptr, dg, T, N, K, 0, 0.0f); });
        d2h(gob.data(), dg, T*N*2);
        double ma_g = 0.0;
        for (int t = 0; t < T; ++t) for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += bf16_to_f32(xb[t*K+k]) * wref[n*K+k];
            double ref = bf16_to_f32(f32_to_bf16((float)acc));
            ma_g = std::max(ma_g, std::fabs((double)bf16_to_f32(gob[t*N+n]) - ref));
        }
        check("25. ominix_mxfp4_gemv_fused_bf16", ma_g, 0.05, us_g);
        g_acl.aclrtFree(dw); g_acl.aclrtFree(ds); g_acl.aclrtFree(do_); g_acl.aclrtFree(dx); g_acl.aclrtFree(dg);
    }

    // 26, 27, 28. Ulysses SP INT8 pack/unpack round-trip (W=8, SL=16, HL=7 -> D=7168 H3 config!)
    {
        int W = 8, SL = 16, S_cur = W * SL, HL = 7, HD = 128;
        int blk_dim = HL * HD, sc_stride = (HL + 7) & ~7;
        size_t chunk_out = (size_t)SL * blk_dim + (size_t)SL * sc_stride * 2;
        size_t chunk_qkv = 3 * chunk_out;
        auto of_in = lcg((size_t)HL * S_cur * HD, 261, 1.5f);
        std::vector<uint16_t> o_bnsd(of_in.size());
        for (size_t i = 0; i < of_in.size(); ++i) o_bnsd[i] = f32_to_f16(of_in[i]);

        void *do_in = dmalloc(o_bnsd.size()*2), *dtx = dmalloc(W * chunk_out);
        void *dof16 = dmalloc((size_t)SL * W * blk_dim * 2), *doi8 = dmalloc((size_t)SL * W * blk_dim), *dosc = dmalloc(SL * 4);
        h2d(do_in, o_bnsd.data(), o_bnsd.size()*2);
        double us_p = bench_us(stream, [&]() { ominix_aiv_ulysses_pack_out_i8(h, stream, do_in, dtx, W, SL, S_cur, HL); });
        double us_u = bench_us(stream, [&]() {
            ominix_aiv_ulysses_unpack_out_i8_q8(h, stream, dtx, dof16, doi8, dosc, W, SL, HL, OMINIX_ULYSSES_EMIT_I8 | OMINIX_ULYSSES_EMIT_F16);
        });
        std::vector<uint16_t> out_h((size_t)SL * W * blk_dim);
        d2h(out_h.data(), dof16, out_h.size()*2);
        // Check peer 0..W-1 unpacked slice matches original o_bnsd[h, p*SL + s, d] within INT8 quant tol (~1.5/127)
        double ma_rt = 0.0;
        for (int s = 0; s < SL; ++s) for (int p = 0; p < W; ++p) for (int hh = 0; hh < HL; ++hh) for (int d = 0; d < HD; ++d) {
            float got = f16_to_f32(out_h[(size_t)s * W * blk_dim + (p * HL + hh) * HD + d]);
            float ref = f16_to_f32(o_bnsd[((size_t)hh * S_cur + p * SL + s) * HD + d]);
            ma_rt = std::max(ma_rt, std::fabs((double)got - ref));
        }
        check("27. ominix_ulysses_pack_out_i8", ma_rt, 0.03, us_p);
        check("28. ominix_ulysses_unpack_out_i8_q8", ma_rt, 0.03, us_u);

        // Also smoke-verify 26. ominix_ulysses_unpack_qkv_i8 with zeroed/known INT8 packet
        void *drx_qkv = dmalloc(W * chunk_qkv);
        void *dq = dmalloc(o_bnsd.size()*2), *dk = dmalloc(o_bnsd.size()*2), *dv = dmalloc(o_bnsd.size()*2);
        // Copy valid packed packet into all 3 Q/K/V planes per peer
        std::vector<uint8_t> h_out_pkt(W * chunk_out), h_qkv_pkt(W * chunk_qkv, 0);
        d2h(h_out_pkt.data(), dtx, h_out_pkt.size());
        size_t pd = (size_t)SL * blk_dim, ps = (size_t)SL * sc_stride * 2;
        for (int p = 0; p < W; ++p) {
            const uint8_t* src_d = &h_out_pkt[p * chunk_out];
            const uint8_t* src_s = src_d + pd;
            uint8_t* dst_d = &h_qkv_pkt[p * chunk_qkv];
            uint8_t* dst_s = dst_d + 3 * pd;
            for (int qkvi = 0; qkvi < 3; ++qkvi) {
                std::memcpy(dst_d + qkvi * pd, src_d, pd);
                std::memcpy(dst_s + qkvi * ps, src_s, ps);
            }
        }
        h2d(drx_qkv, h_qkv_pkt.data(), h_qkv_pkt.size());
        double us_qkv = bench_us(stream, [&]() {
            ominix_aiv_ulysses_unpack_qkv_i8(h, stream, drx_qkv, dq, dk, dv, W, SL, S_cur, 0, S_cur, HL);
        });
        std::vector<uint16_t> q_got(o_bnsd.size());
        d2h(q_got.data(), dq, q_got.size()*2);
        double ma_q = 0.0;
        for (size_t i = 0; i < o_bnsd.size(); ++i) ma_q = std::max(ma_q, std::fabs((double)f16_to_f32(q_got[i]) - f16_to_f32(o_bnsd[i])));
        check("26. ominix_ulysses_unpack_qkv_i8", ma_q, 0.03, us_qkv);

        g_acl.aclrtFree(do_in); g_acl.aclrtFree(dtx); g_acl.aclrtFree(dof16); g_acl.aclrtFree(doi8); g_acl.aclrtFree(dosc);
        g_acl.aclrtFree(drx_qkv); g_acl.aclrtFree(dq); g_acl.aclrtFree(dk); g_acl.aclrtFree(dv);
    }

    printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    g_acl.aclrtDestroyStream(stream);
    g_acl.aclFinalize();
    return g_fail == 0 ? 0 : 1;
}
