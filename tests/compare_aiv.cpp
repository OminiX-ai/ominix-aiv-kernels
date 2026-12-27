// Paired A/B on one Ascend device. Link neither runtime into this process:
// each dlopen handle owns a separate ELF and a separate set of launchers.
#include "ominix_aiv.h"
#include <acl/acl.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using Call = std::function<int()>;
aclrtStream stream;
int trials;
int errors;
std::string group;

void check(int status, const char* expr) {
    if (status != 0) {
        std::fprintf(stderr, "%s failed (%d)\n", expr, status);
        std::exit(2);
    }
}
#define CHECK(expr) check((expr), #expr)

struct Library {
    void* lib;
    ominix_aiv_handle_t* handle = nullptr;
    template<class F> F symbol(const char* name) const {
        auto f = reinterpret_cast<F>(dlsym(lib, name));
        if (!f) {
            std::fprintf(stderr, "%s\n", dlerror());
            std::exit(2);
        }
        return f;
    }
    Library(const char* path, int dev) : lib(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        if (!lib) {
            std::fprintf(stderr, "%s\n", dlerror());
            std::exit(2);
        }
        CHECK(symbol<decltype(&ominix_aiv_load)>("ominix_aiv_load")(dev, nullptr, &handle));
    }
    ~Library() {
        symbol<decltype(&ominix_aiv_unload)>("ominix_aiv_unload")(handle);
        dlclose(lib);
    }
};
#define OP(lib, name) (lib).symbol<decltype(&ominix_aiv_##name)>("ominix_aiv_" #name)

// Include guards at both ends of each output, including the per-row scales.
// Output-only bytes get different poison in each implementation. In/out
// tensors are restored to the same original input before each timed batch.
struct Buffer {
    static constexpr size_t guard = 64;
    const char* name;
    size_t size;
    uint8_t* ptr;
    void* allocation;
    Bytes initial;
    Buffer(const char* label, size_t bytes) : name(label), size(bytes) {
        CHECK(aclrtMalloc(&allocation, size + 2 * guard, ACL_MEM_MALLOC_NORMAL_ONLY));
        ptr = static_cast<uint8_t*>(allocation) + guard;
        CHECK(aclrtMemset(allocation, size + 2 * guard, 0xbd, size + 2 * guard));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { CHECK(aclrtFree(allocation)); }
    void set(Bytes data) {
        if (data.size() != size) std::abort();
        initial = std::move(data);
        reset(0);
    }
    void reset(int side) const {
        if (initial.empty()) {
            CHECK(aclrtMemset(ptr, size, side ? 0xaa : 0x55, size));
        } else {
            CHECK(aclrtMemcpy(ptr, size, initial.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
        }
    }
    Bytes read() const {
        Bytes out(size + 2 * guard);
        CHECK(aclrtMemcpy(out.data(), out.size(), allocation, out.size(), ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t i = 0; i < guard; ++i) {
            if (out[i] != 0xbd || out[guard + size + i] != 0xbd) {
                std::fprintf(stderr, "overrun in %s at guard byte %zu\n", name, i);
                std::exit(1);
            }
        }
        return Bytes(out.begin() + guard, out.end() - guard);
    }
};

uint16_t encode(float x, bool bf) {
    if (bf) {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    }
    __fp16 h = x;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

void fill(Buffer& b, bool bf, uint32_t seed, float amplitude = 1.0f) {
    Bytes v(b.size);
    for (size_t i = 0; i < v.size(); i += 2) {
        seed = seed * 1664525u + 1013904223u;
        const uint16_t u = encode((int(seed >> 16) - 32768) * (amplitude / 32768), bf);
        std::memcpy(&v[i], &u, 2);
    }
    b.set(std::move(v));
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size()-1)/2] + v[v.size()/2]) / 2;
}

struct Bench {
    Library* libs[2];
    // bind() resolves all symbols outside the timing loop.
    template<class Bind>
    void run(const char* name, int rows, int width, int flags,
             std::vector<Buffer*> outputs, Bind bind, int iterations = 120) {
        const Call call[2] = {bind(*libs[0]), bind(*libs[1])};
        std::vector<Bytes> expected;
        size_t compared = 0, changed = 0;
        for (int side = 0; side < 2; ++side) {
            for (auto b : outputs) b->reset(side);
            CHECK(call[side]());
            CHECK(aclrtSynchronizeStream(stream));
            for (size_t i = 0; i < outputs.size(); ++i) {
                auto b = outputs[i];
                auto data = b->read();
                if (side == 0) {
                    expected.push_back(std::move(data));
                    continue;
                }
                compared += data.size();
                if (data != expected[i]) {
                    size_t first = 0;
                    while (data[first] == expected[i][first]) ++first;
                    std::fprintf(stderr, "%s(%d,%d,%d) %s[%zu]: %02x vs %02x\n",
                                 name, rows, width, flags, b->name, first, expected[i][first], data[first]);
                    for (size_t j = first; j < data.size(); ++j) changed += data[j] != expected[i][j];
                }
            }
        }
        auto batch = [&](int side, int count) {
            for (auto b : outputs) if (!b->initial.empty()) b->reset(side);
            CHECK(aclrtSynchronizeStream(stream));
            using Clock = std::chrono::steady_clock;
            const auto begin = Clock::now();
            for (int i = 0; i < count; ++i) CHECK(call[side]());
            CHECK(aclrtSynchronizeStream(stream));
            return std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / count;
        };
        std::vector<double> times[2];
        // A distinct reference input or flag is an oracle, not a timing baseline.
        if (iterations) for (int side = 0; side < 2; ++side) batch(side, 5);
        for (int i = 0; iterations && i < trials; ++i) {
            for (int j = 0; j < 2; ++j) {
                int side = (i + j) % 2;
                times[side].push_back(batch(side, iterations));
            }
        }
        // A second pass with the opposite poison catches unwritten bytes
        // and reads the guards again after repeated calls (including aliasing).
        if (!changed) {
            for (int side = 0; side < 2; ++side) {
                for (auto b : outputs) b->reset(1-side);
                CHECK(call[side]());
                CHECK(aclrtSynchronizeStream(stream));
                for (size_t i = 0; i < outputs.size(); ++i) {
                    auto data = outputs[i]->read();
                    if (data != expected[i]) {
                        std::fprintf(stderr, "%s(%d,%d,%d) unstable %s on side %d\n",
                                     name, rows, width, flags, outputs[i]->name, side);
                        for (size_t j = 0; j < data.size(); ++j) changed += data[j] != expected[i][j];
                    }
                }
            }
        }
        if (changed) ++errors;
        if (!iterations) {
            std::printf("%s,%d,%d,%d,%zu,%zu,0,0,,,\n", name, rows, width, flags, compared, changed);
            return;
        }
        const double a = median(times[0]), b = median(times[1]);
        std::printf("%s,%d,%d,%d,%zu,%zu,%d,%d,%.4f,%.4f,%.4f\n",
                    name, rows, width, flags, compared, changed, trials, iterations, a, b, a / b);
        std::fflush(stdout);
    }

    void swiglu(const char* name, bool bf, int t, int n, int flags, float limit = 0) {
        const size_t count = size_t(t) * n;
        Buffer in("gate_up", 4*count), y("y", 2*count), q("q", count), sc("scale", 4*t);
        fill(in, bf, 1, limit > 0 ? 16.0f : 2.5f);
        std::vector<Buffer*> outputs;
        if (flags & 1) outputs = {&q, &sc};
        if (flags & 2) outputs.push_back(&y);
        run(name, t, n, flags, outputs, [&](Library& l) -> Call {
            if (bf) return std::bind(OP(l, swiglu_quant_i8_bf16), l.handle, stream,
                                     in.ptr, y.ptr, q.ptr, sc.ptr, t, n, limit, flags);
            return std::bind(OP(l, swiglu_quant_i8_f16), l.handle, stream,
                             in.ptr, y.ptr, q.ptr, sc.ptr, t, n, flags);
        }, count > 1000000 ? 12 : 120);
    }

    void rms(const char* name, bool bf, int t, int d, int flags) {
        const size_t count = size_t(t) * d;
        Buffer x("x", 2*count), r("residual", 2*count), w("gamma", (bf ? 2 : 4)*d);
        Buffer y("y", 2*count), q("q", count), sc("scale", 4*t);
        fill(x, bf, 3);
        fill(r, bf, 4);
        if (bf) fill(w, true, 5);
        else {
            Bytes gamma(4*d);
            for (int i = 0; i < d; ++i) {
                float v = (i%67 + 1) / 64.0f;
                std::memcpy(&gamma[4*i], &v, 4);
            }
            w.set(std::move(gamma));
        }
        std::vector<Buffer*> outputs;
        if (flags & (bf ? 4 : 8)) outputs = {&q, &sc};
        if (flags & (bf ? 2 : 4)) outputs.push_back(&y);
        if (flags & 1) outputs.push_back(&r);
        run(name, t, d, flags, outputs, [&](Library& l) {
            auto f = bf ? OP(l, rmsnorm_quant_i8_bf16) : OP(l, rmsnorm_quant_i8_f16);
            return std::bind(f, l.handle, stream, x.ptr, r.ptr, w.ptr, y.ptr, q.ptr, sc.ptr,
                             t, d, 1e-5f, flags);
        }, count > 1000000 ? 12 : 100);
    }

    void adaln(bool bf, int t, int d, int flags, int run_length = 1) {
        const size_t count = size_t(t) * d;
        Buffer x("x", 2*count), delta("delta", 2*count), w("gamma", 2*d), idx("idx", 4*t);
        Buffer sh("shift", 32*d), scale("scale", 32*d), gate("gate", 32*d);
        Buffer y("y", 2*count), q("q", count), sc("scale", 4*t);
        fill(x, bf, 6);
        fill(delta, bf, 7);
        fill(w, bf, 8);
        fill(sh, bf, 9);
        fill(scale, bf, 10);
        fill(gate, bf, 11);
        Bytes id(4*t);
        for (int i = 0; i < t; ++i) id[i*4] = (i / run_length) % 3;
        idx.set(std::move(id));
        std::vector<Buffer*> outputs;
        if (flags & 4) outputs = {&q, &sc};
        if (flags & 2) outputs.push_back(&y);
        if (flags & 1) outputs.push_back(&x);
        const char* name = bf ? "h3_adaln_bf16" : "adaln_f16";
        if (run_length > 1) name = bf ? "h3_adaln_repeat" : "adaln_repeat_f16";
        // For narrow rows with modulation disabled, the original kernel
        // reads the normalized tensor before the gamma multiply finishes.
        // Force the reference through the synchronized path with identity
        // modulation. The candidate uses the unmodulated production flags.
        const bool identity = (flags & 8) && !(flags & 1) && d == 128;
        if (identity) {
            sh.set(Bytes(sh.size, 0));
            scale.set(Bytes(scale.size, 0));
            name = bf ? "bf16_identity_check" : "f16_identity_check";
        }
        run(name, t, d, flags, outputs, [&](Library& l) {
            const auto mode = identity && &l == libs[0] ? flags & ~8 : flags;
            auto f = bf ? OP(l, rmsnorm_adaln_quant_i8_bf16) : OP(l, rmsnorm_adaln_quant_i8_f16);
            return std::bind(f, l.handle, stream, x.ptr, delta.ptr, w.ptr, sh.ptr, scale.ptr,
                             gate.ptr, idx.ptr, y.ptr, q.ptr, sc.ptr, t, d, 1e-5f, mode);
        }, identity ? 0 : (count > 1000000 ? 12 : 90));
    }

    void conv(int t, int c, int stride, bool inplace) {
        Buffer state("state", 6*c), x("x", 2*t*stride), w("weight", 8*c);
        Buffer y("y", 2*t*c), next("next", 6*c);
        fill(x, true, 12);
        fill(state, true, 13);
        fill(w, true, 14);
        auto& dst = inplace ? state : next;
        run("mistral_conv", t, c, inplace, {&y, &dst}, [&](Library& l) {
            return std::bind(OP(l, causal_conv1d_silu_bf16), l.handle, stream,
                             state.ptr, x.ptr, w.ptr, y.ptr, dst.ptr, t, c, stride);
        }, t > 64 ? 5 : 100);
    }

    void mxfp(int t, int n, int k, int mode) {
        const size_t count = size_t(n) * k;
        Buffer w("packed", count/2), sc("exponents", count/32), x("x", 2*t*k);
        Buffer y("y", mode < 0 ? 2*count : 2*t*n), alpha("alpha", 4*t);
        Bytes weights(w.size), scales(sc.size), a(alpha.size);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = (i * 17 + i/256) & 255;
        for (size_t i = 0; i < scales.size(); ++i)
            scales[i] = mode < 0 ? i % 256 : 120 + i % 8;
        for (int i = 0; i < t; ++i) {
            const float factor = float(i+1) / 32;
            std::memcpy(&a[4*i], &factor, 4);
        }
        w.set(std::move(weights));
        sc.set(std::move(scales));
        alpha.set(std::move(a));
        fill(x, true, 16);
        if (mode == 2) fill(y, true, 17);
        std::string name = mode < 0 ? "mistral_dequant" : "mistral_gemv_t" + std::to_string(t);
        run(name.c_str(), n, k, mode, {&y}, [&](Library& l) -> Call {
            if (mode < 0) return std::bind(OP(l, mxfp4_dequant_bf16), l.handle, stream,
                                           w.ptr, sc.ptr, y.ptr, n, k);
            return std::bind(OP(l, mxfp4_gemv_fused_bf16), l.handle, stream,
                             x.ptr, w.ptr, sc.ptr, alpha.ptr, y.ptr, t, n, k, mode, 16.0f);
        }, count > 1000000 ? 8 : 50);
    }

    // Each peer supplies contiguous data planes followed by padded FP16 scales.
    // Test a partly used final tile and K/V with an untouched prefix and suffix.
    void ulysses(int peers, int sl, int heads, int trim, int flags, bool extremes = false) {
        const int count = sl * peers - trim;
        const int prefix = trim ? 19 : 0, kv = count + prefix + (trim ? 3 : 0);
        const int dim = 128 * heads, stride = (heads + 7) & ~7;
        const int chunk = sl * (dim + 2 * stride);
        const size_t wire = size_t(peers) * chunk;
        const std::string label = (extremes ? "range" : (heads == 7 ? "h3" : "image")) + std::string("_sp") + std::to_string(peers);
        const int loops = sl < 128 ? 40 : (sl < 1024 ? 10 : 4);
        auto init_wire = [&](Buffer& b, int planes) {
            Bytes bytes(b.size);
            for (int p = 0; p < peers; ++p) {
                auto dst = bytes.data() + size_t(p) * planes * chunk;
                int data = sl * dim * planes;
                for (int i = 0; i < data; ++i) dst[i] = (i * 23u + i/257 + p*13) % 255 - 127;
                for (int i = 0; i < sl * stride * planes; ++i) {
                    uint16_t s = encode((1 + (i*17 + p) % 151) / 4096.0f, false);
                    // Positive FP16 scales, including subnormals, up to 512.
                    if (extremes) s = 1 + (i * 271 + p * 9391) % 0x6000;
                    std::memcpy(dst + data + i*2, &s, 2);
                }
            }
            b.set(std::move(bytes));
        };
        {
            Buffer rx("rx", 3*wire), q("q", 2*count*dim), k("k", 2*kv*dim), v("v", 2*kv*dim);
            init_wire(rx, 3);
            if (trim) {
                k.set(Bytes(k.size, 0x4e));
                v.set(Bytes(v.size, 0x2b));
            }
            run((label+"_qkv").c_str(), sl, peers*dim, trim, {&q, &k, &v}, [&](Library& l) {
                return std::bind(OP(l, ulysses_unpack_qkv_i8), l.handle, stream,
                                 rx.ptr, q.ptr, k.ptr, v.ptr, peers, sl, count, prefix, kv, heads);
            }, loops);
        }
        {
            Buffer x("o", 2*count*dim), tx("tx", wire);
            fill(x, false, 34);
            std::fill_n(x.initial.begin(), 2*dim, 0); // exercise the minimum scale
            if (extremes) {
                // Exhaust all positive finite half maxima in the large case.
                // The other lanes include both signs and smaller exponents.
                uint32_t seed = 1213;
                for (int i = 0; i < count * heads; ++i) {
                    const uint16_t peak = i % 0x7c00;
                    for (int k = 0; k < 128; ++k) {
                        seed = seed * 1664525u + 1013904223u;
                        uint16_t raw = k ? (seed % (peak + 1)) : peak;
                        if (seed >> 31) raw |= 0x8000;
                        std::memcpy(x.initial.data() + (i*128 + k)*2, &raw, 2);
                    }
                }
            }
            x.reset(0);
            run((label+"_pack").c_str(), sl, peers*dim, trim, {&tx}, [&](Library& l) {
                return std::bind(OP(l, ulysses_pack_out_i8), l.handle, stream,
                                 x.ptr, tx.ptr, peers, sl, count, heads);
            }, loops);
        }
        {
            Buffer rx("rx", wire), y("y", 2*sl*peers*dim), q("q", sl*peers*dim), sc("scale", 4*sl);
            init_wire(rx, 1);
            std::vector<Buffer*> outputs;
            if (flags & 1) outputs = {&q, &sc};
            if (flags & 2) outputs.push_back(&y);
            run((label+"_out").c_str(), sl, peers*dim, flags, outputs, [&](Library& l) {
                return std::bind(OP(l, ulysses_unpack_out_i8_q8), l.handle, stream,
                                 rx.ptr, y.ptr, q.ptr, sc.ptr, peers, sl, heads, flags);
            }, loops);
        }
    }

    // Unlike the performance cases, these widths are checked independently:
    // the original whole-block DMA can leave a 16-byte fragment unwritten.
    void tail_checks(bool bf) {
        auto& l = *libs[1];
        constexpr int t = 9;
        for (int d : {16, 80, 2032, 6128, 7200, 16352}) {
            Buffer x("ones", (d > 7168 ? 4 : 2)*t*d), y("y", 2*t*d);
            Buffer q("int8", t*d), sc("scale", 4*t), gamma("gamma", 4*d);
            auto ones = [bf](Buffer& b) {
                const uint16_t one = encode(1.0f, bf);
                Bytes data(b.size);
                for (size_t i = 0; i < b.size; i += 2) std::memcpy(&data[i], &one, 2);
                b.set(std::move(data));
            };
            ones(x);
            if (bf) ones(gamma);
            else {
                Bytes data(gamma.size);
                const float one = 1;
                for (int i = 0; i < d; ++i) std::memcpy(&data[4*i], &one, 4);
                gamma.set(std::move(data));
            }
            auto verify = [&](const char* name, float expected) {
                CHECK(aclrtSynchronizeStream(stream));
                const auto bytes = q.read(), scales = sc.read();
                bool ok = std::all_of(bytes.begin(), bytes.end(), [](uint8_t u) { return u == 127; });
                for (int i = 0; i < t; ++i) {
                    float scale;
                    std::memcpy(&scale, &scales[i*4], 4);
                    ok &= std::abs(scale * 127.0f - expected) < 0.0001f;
                }
                if (!ok) {
                    std::fprintf(stderr, "%s %s width=%d failed, %zu wrong INT8 elements\n",
                                 name, bf ? "bf16" : "f16", d,
                                 bytes.size() - std::count(bytes.begin(), bytes.end(), 127));
                    ++errors;
                }
                q.reset(0);
                sc.reset(1);
            };
            if (d > 7168) {
                if (bf) CHECK(OP(l, swiglu_quant_i8_bf16)(l.handle, stream, x.ptr, y.ptr, q.ptr, sc.ptr, t, d, 0, 1));
                else CHECK(OP(l, swiglu_quant_i8_f16)(l.handle, stream, x.ptr, y.ptr, q.ptr, sc.ptr, t, d, 1));
                verify("swiglu", 1.f / (1.f + std::exp(-1.f)));
            } else {
                auto dyn = bf ? OP(l, dynamic_quant_bf16_i8) : OP(l, dynamic_quant_f16_i8);
                CHECK(dyn(l.handle, stream, x.ptr, q.ptr, sc.ptr, t, d));
                verify("dyn", 1.f);
                auto rmsnorm = bf ? OP(l, rmsnorm_quant_i8_bf16) : OP(l, rmsnorm_quant_i8_f16);
                CHECK(rmsnorm(l.handle, stream, x.ptr, nullptr, gamma.ptr, y.ptr, q.ptr, sc.ptr, t, d, 1e-5f, bf ? 4 : 10));
                verify("rms", 1.f);
                auto ada = bf ? OP(l, rmsnorm_adaln_quant_i8_bf16) : OP(l, rmsnorm_adaln_quant_i8_f16);
                ones(gamma);
                CHECK(ada(l.handle, stream, x.ptr, nullptr, gamma.ptr, nullptr, nullptr, nullptr,
                          nullptr, y.ptr, q.ptr, sc.ptr, t, d, 1e-5f, 12));
                verify("adaln", 1.f);
            }
        }
    }

    void negative_argmax() {
        // All masked and very negative BF16 rows have no finite sentinel.
        auto& l = *libs[1];
        constexpr int t = 3, v = 16387;
        Buffer x("logits", 2*t*v), val("max", 4*t), idx("index", 8*t);
        Bytes raw(x.size);
        const uint16_t masked = 0xff80, low = 0xff7f;
        for (int i = 0; i < t*v; ++i) std::memcpy(&raw[2*i], &masked, 2);
        std::memcpy(&raw[2*(v+11)], &low, 2);
        std::memcpy(&raw[2*(3*v-1)], &low, 2);
        x.set(std::move(raw));
        CHECK(OP(l, cast_f32_argmax_bf16)(l.handle, stream, x.ptr, nullptr, val.ptr, idx.ptr, t, v));
        CHECK(aclrtSynchronizeStream(stream));
        const auto values = val.read(), indices = idx.read();
        const int64_t positions[t] = {0, 11, v - 1};
        for (int i = 0; i < t; ++i) {
            uint32_t bits;
            int64_t id;
            std::memcpy(&bits, &values[4*i], 4);
            std::memcpy(&id, &indices[8*i], 8);
            if (bits != (uint32_t(i ? low : masked) << 16) || id != positions[i]) {
                std::fprintf(stderr, "negative argmax row %d: %08x at %lld\n", i, bits, (long long)id);
                ++errors;
            }
        }
    }

    void argmax(int t, int v, bool emit) {
        Buffer x("logits", 2*t*v), y("fp32", 4*t*v), val("max", 4*t), idx("index", 8*t);
        fill(x, true, 588);
        // Equal maxima across tile boundaries must keep the first index.
        for (int i = 0; i < t; ++i) {
            const uint16_t peak = encode(5.f, true);
            const int pos = i % 2 ? v-1 : std::min(4095, v/3);
            std::memcpy(&x.initial[(i*v+pos)*2], &peak, 2);
            std::memcpy(&x.initial[(i*v+v-1)*2], &peak, 2);
        }
        x.reset(0);
        std::vector<Buffer*> outputs{&val, &idx};
        if (emit) outputs.push_back(&y);
        run("ds_argmax", t, v, emit, outputs, [&](Library& l) {
            return std::bind(OP(l, cast_f32_argmax_bf16), l.handle, stream,
                             x.ptr, emit ? y.ptr : nullptr, val.ptr, idx.ptr, t, v);
        }, t * v > 1000000 ? 10 : 50);
    }

    void mask(int t, int h, int n, int p, bool dynamic) {
        Buffer x("scores", 2*t*h*n), y("masked", 4*t*h*n), pos("position", 4);
        fill(x, true, 921);
        Bytes value(4);
        std::memcpy(value.data(), &p, 4);
        pos.set(std::move(value));
        run(dynamic ? "mistral_mask_pos" : "mistral_mask", t, n, p, {&y}, [&](Library& l) {
            return std::bind(OP(l, scale_causal_mask_f32), l.handle, stream, x.ptr,
                             dynamic ? pos.ptr : nullptr, y.ptr, t, h, n, dynamic ? 0 : p, 0.125f);
        }, t * h * n > 1000000 ? 8 : 60);
    }

    void reduce(int t, int k, int d) {
        Buffer src("experts", 2*t*k*d), slots("slots", 4*t*k), weights("weights", 4*t*k);
        Buffer out("reduced", 2*t*d);
        fill(src, true, 1023);
        Bytes indices(4*t*k), ws(4*t*k);
        for (int i = 0; i < t*k; ++i) {
            const int slot = (i%19 == 3) ? -1 : (i*11)%(t*k);
            const float weight = (i%5+1)*0.07f;
            std::memcpy(&indices[4*i], &slot, 4);
            std::memcpy(&ws[4*i], &weight, 4);
        }
        slots.set(std::move(indices));
        weights.set(std::move(ws));
        run("mistral_reduce", t, d, k, {&out}, [&](Library& l) {
            return std::bind(OP(l, reduce_topk_bf16), l.handle, stream,
                             src.ptr, slots.ptr, weights.ptr, out.ptr, t, k, d);
        }, t > 64 ? 10 : 60);
    }

    void dynamic_quant(bool bf, int t, int d) {
        Buffer x("x", 2*t*d), y("q", t*d), sc("scale", 4*t);
        Bytes raw(x.size);
        // Whole zero rows, ties on both sides of zero, and the full input
        // range of finite 16-bit values excluding the encoded NaNs.
        for (int r = 0; r < t; ++r) {
            for (int j = 0; j < d; ++j) {
                uint16_t u = 0;
                if (r == 1) u = encode(j == 0 ? 127.f : (j%255-127)+.5f, bf);
                if (r >= 2) {
                    u = (r-2)*d+j;
                    if ((u & 0x7fff) >= (bf ? 0x7f80 : 0x7c00)) u = 0;
                }
                std::memcpy(&raw[2*(r*d+j)], &u, 2);
            }
        }
        x.set(std::move(raw));
        run(bf ? "quant_bf16" : "quant_f16", t, d, 0, {&y, &sc}, [&](Library& l) {
            auto f = bf ? OP(l, dynamic_quant_bf16_i8) : OP(l, dynamic_quant_f16_i8);
            return std::bind(f, l.handle, stream, x.ptr, y.ptr, sc.ptr, t, d);
        });
    }

    // The original narrow BF16 path sometimes cast the up vector before
    // its clamp completed. Supply a host-clipped up vector to the reference
    // and the original, unclipped input to the candidate. Limit 10 is exact
    // in BF16. Compare all three outputs across scale-buffer flushes.
    void clipped_oracle() {
        constexpr int t = 3125, n = 128;
        Buffer raw("gate_up", 4*t*n), clipped("reference", 4*t*n);
        Buffer y("y", 2*t*n), q("q", t*n), sc("scale", 4*t);
        fill(raw, true, 1, 16.0f);
        Bytes input = raw.initial;
        for (int r = 0; r < t; ++r) {
            for (int j = 0; j < n; ++j) {
                auto p = &input[2*((r*2+1)*n+j)];
                uint16_t v;
                std::memcpy(&v, p, 2);
                if ((v & 0x7fff) > encode(10.0f, true)) {
                    v = (v & 0x8000) | encode(10.0f, true);
                    std::memcpy(p, &v, 2);
                }
            }
        }
        clipped.set(std::move(input));
        run("bf16_host_clip_check", t, n, 7, {&y, &q, &sc}, [&](Library& l) {
            return std::bind(OP(l, swiglu_quant_i8_bf16), l.handle, stream,
                             &l == libs[0] ? clipped.ptr : raw.ptr, y.ptr, q.ptr, sc.ptr, t, n, 10.f, 7);
        }, 0);

        // Independent closed form. BF16 rounds 10*sigmoid(10)*(+/-10)
        // to +/-100. Exercise both signs in every row and check all scales.
        for (size_t i = 0; i < raw.size/2; ++i) {
            uint16_t v = encode((i/n)%2 && i%2 ? -16.f : 16.f, true);
            std::memcpy(&raw.initial[2*i], &v, 2);
        }
        raw.reset(0);
        auto& l = *libs[1];
        CHECK(OP(l, swiglu_quant_i8_bf16)(l.handle, stream, raw.ptr, y.ptr, q.ptr, sc.ptr, t, n, 10.f, 7));
        CHECK(aclrtSynchronizeStream(stream));
        auto qs = q.read(), ys = y.read(), scales = sc.read();
        for (int r = 0; r < t; ++r) {
            float scale;
            std::memcpy(&scale, &scales[4*r], 4);
            bool ok = scale == 100.f / 127.f;
            for (int j = 0; j < n; ++j) {
                uint16_t v;
                std::memcpy(&v, &ys[2*(r*n+j)], 2);
                ok &= v == encode(j%2 ? -100.f : 100.f, true);
                ok &= static_cast<int8_t>(qs[r*n+j]) == (j%2 ? -127 : 127);
            }
            if (!ok) {
                std::fprintf(stderr, "clipped BF16 constant check failed on row %d, scale=%g\n", r, scale);
                ++errors;
                break;
            }
        }
    }

    void run_groups() {
        if (group == "negative" || group == "all") negative_argmax();
        if (group == "edges" || group == "all") {
            ulysses(8, 1024, 4, 5, 3, true);
            ulysses(8, 128, 7, 1, 3, true);
            ulysses(4, 72, 8, 75, 1, true);
            ulysses(2, 24, 16, 47, 3, true);
            ulysses(2, 3080, 3, 31, 3, true);
            ulysses(1, 8, 1, 0, 3, true);
        }
        if (group == "clip" || group == "all") clipped_oracle();
        if (group == "route" || group == "all") {
            for (int t : {1, 6, 32, 64}) argmax(t, 32320, true);
            argmax(1, 129280, false);
            argmax(13, 16160, false);
            argmax(3, 16387, true);
            mask(1, 8, 2048, 28, true);
            mask(6, 8, 4096, 2040, true);
            mask(63, 8, 701, 332, false);
            mask(256, 8, 2048, 0, false);
            mask(128, 8, 4096, 3968, false);
            for (int t : {1, 4, 64, 256}) reduce(t, 10, 1536);
            reduce(7, 16, 5632);
            reduce(3, 5, 2053);
        }
        if (group == "identity" || group == "all") {
            for (bool bf : {false, true}) {
                adaln(bf, 83, 128, 12);
                adaln(bf, 113, 128, 10);
            }
        }
        if (group == "extra" || group == "all") {
            dynamic_quant(false, 35, 2048);
            dynamic_quant(true, 35, 2048);
            rms("ds_norm", true, 1, 5120, 14);
            rms("ds_norm", true, 6, 5120, 14);
            rms("ds_norm", true, 192, 5120, 14);
            rms("glm_norm", true, 4, 6144, 2);
            rms("glm_norm", true, 128, 6144, 14);
            rms("long_norm", false, 3125, 128, 31);
            swiglu("long_swi", false, 3125, 128, 7);
            swiglu("long_bf16_swi", true, 3125, 128, 7);
            swiglu("ds_clipped", true, 3125, 2304, 5, 10);
            swiglu("bf16_nonintegral_clip", true, 63, 2304, 7, 3.14159f);
            swiglu("glm_shared", true, 8, 256, 5);
            swiglu("glm_bf16", true, 6, 2048, 2);
            swiglu("glm_dense", true, 6, 3072, 5);
            adaln(true, 3105, 128, 7);
            adaln(false, 3105, 128, 7);
            for (bool bf : {false, true}) {
                adaln(bf, 97, 6144, 7, 5);
                adaln(bf, 107, 2048, 15);
                adaln(bf, 517, 5376, 5, 128);
                adaln(bf, 97, 6144, 2, 48);
                rms(bf ? "bf16_residual" : "fp16_residual", bf, 67, 6144, bf ? 15 : 31);
            }
        }
        if (group == "tails" || group == "all") {
            tail_checks(false);
            tail_checks(true);
        }
        if (group == "sp" || group == "all") {
            ulysses(8, 32, 4, 13, 3);
            ulysses(4, 64, 8, 5, 1);
            ulysses(2, 64, 16, 3, 2);
            ulysses(8, 512, 4, 0, 1);
            ulysses(8, 520, 4, 5, 1);
            ulysses(8, 512, 7, 3, 3);
            ulysses(8, 2048, 7, 0, 1);
        }
        if (group == "rows" || group == "all") {
            for (int t : {1, 6, 32, 48, 49, 128, 192, 384, 512})
                swiglu("ds_clipped", true, t, 2304, 5, 10);
            for (int t : {1, 4, 16, 64}) {
                swiglu("glm_dense", true, t, 1536, 5);
                swiglu("glm_expert", false, t, 2048, 2);
            }
            for (int t : {1, 8, 14, 63, 256}) {
                rms("asr_tts_norm", false, t, 2048, 27);
                swiglu("asr_tts_swi", false, t, 6144, 5);
            }
            rms("tts_cp_norm", false, 8, 1024, 31);
            swiglu("tts_cp_swi", false, 8, 3072, 7);
            rms("ds_norm", true, 6, 4096, 15);
            rms("glm_norm", true, 32, 6144, 13);
        }
        if (group == "wide" || group == "all") {
            for (int t : {8, 512, 520}) {
                swiglu("image_swi", false, t, 12288, 1);
                rms("image_norm", false, t, 4096, 10);
            }
            for (int t : {8, 512, 2048}) {
                swiglu("h3_swi", true, t, 14336, 1);
                adaln(true, t, 5376, 4);
                adaln(true, t, 5376, 5);
            }
            adaln(false, 7, 5376, 7);
            adaln(false, 512, 2048, 4);
            swiglu("wide_both", true, 17, 16384, 7);
        }
        if (group == "conv" || group == "all") {
            for (int t : {1, 4, 13, 128, 512}) conv(t, 3520, 3860, false);
            conv(3, 257, 271, false);
            conv(2, 95, 99, true);
            conv(33, 257, 271, true);
            conv(65, 7040, 7720, true);
            conv(1, 3520, 3860, true);
            conv(13, 3520, 3860, true);
        }
        if (group == "mx" || group == "all") {
            mxfp(1, 31, 288, -1);
            mxfp(1, 768, 5632, -1);
            mxfp(1, 127, 1024, 0);
            mxfp(4, 192, 512, 1);
            mxfp(1, 768, 5632, 1);
            mxfp(1, 5632, 768, 2);
        }
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::fprintf(stderr, "usage: %s DEVICE BASE.so NEW.so [TRIALS] [GROUP]\n", argv[0]);
        return 2;
    }
    const int dev = std::atoi(argv[1]);
    trials = argc >= 5 ? std::atoi(argv[4]) : 11;
    group = argc >= 6 ? argv[5] : "all";
    const std::vector<std::string> groups{
        "all", "identity", "clip", "negative", "edges", "route", "extra", "tails", "sp", "rows", "wide", "conv", "mx"};
    if (trials < 1 || std::find(groups.begin(), groups.end(), group) == groups.end()) {
        std::fprintf(stderr, "positive trial count and a valid group required\n");
        return 2;
    }
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(dev));
    CHECK(aclrtCreateStream(&stream));
    {
        Library base(argv[2], dev), candidate(argv[3], dev);
        std::puts("case,rows,width,flags,bytes,mismatches,trials,batch,base_us,candidate_us,speedup");
        Bench bench{{&base, &candidate}};
        bench.run_groups();
    }
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclFinalize());
    return errors ? 1 : 0;
}
