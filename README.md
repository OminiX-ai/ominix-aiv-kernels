# ominix-aiv-kernels

Lightweight, standalone **Huawei Ascend 910B (`dav-c220-vec`) Ascend C AIV operator suite** producing a **single unified ELF (`130000 bytes`) + pure-C99 library (`libominix_aiv.a`) + zero-bloat Rust crate (`ominix-aiv-kernels`) + CANN-Bench specifications (`cann-bench-ops/`)**.

Designed as the shared Ascend AIV kernel foundation across:
- **OminiX-Ascend** — unified Ascend repository (C++ multimodal engines `Qwen-Image-2.1`, `MiniMax-H3`, `Qwen3-ASR`, `Qwen3-TTS` + pure-Rust LLM engines `DeepSeek-V4.1-Flash`, `GLM-5.3`, `Mistral-5 Flash`)
- Any standalone C, C++, or Rust CANN 9.3+ engine (`AclGraph`-capturable, zero Python)

---

## Architecture

```
ominix-aiv-kernels/
├── kernels/                     # Modular Ascend C (dav-c220-vec) device sources
│   ├── common/ominix_aiv_common.h
│   ├── ominix_aiv_all.cpp       # Unified translation unit
│   ├── norm_quant.inl           # 10 Norm + Dynamic INT8 Quant + AdaLN kernels
│   ├── activations.inl          #  7 SwiGLU/ClippedSwiGLU/ClampedReLU2/GELU/Euler kernels
│   ├── routing_reduction.inl    #  5 CastF32+ArgMax + MoE Gather/Scatter/Reduce + Mask kernels
│   ├── mxfp4_ssm.inl            #  3 OCP MXFP4 Dequant/GEMV + CausalConv1D+SiLU kernels
│   └── ulysses_sp.inl           #  3 Ulysses Sequence-Parallel INT8 AllToAll Pack/Unpack kernels
├── scripts/build_elf.sh         # ccec + ld.lld -> prebuilt/dav-c220-vec/*.elf + include/ominix_aiv_elf.h
├── prebuilt/dav-c220-vec/
│   └── ominix_aiv_kernels.elf   # Precompiled 28-kernel ELF (zero ccec needed by consumers!)
├── include/
│   ├── ominix_aiv.h             # Pure-C99 ABI (dlopen/dlsym or caller vtable, zero link dep on libascendcl)
│   └── ominix_aiv_elf.h         # Embedded C/C++ ELF byte array
├── c/ominix_aiv_runtime.c       # Per-device cached loader + 28 typed launchers
├── CMakeLists.txt               # Target: OminiX::aiv_kernels (libominix_aiv.a)
├── rust/                        # Crate `ominix-aiv-kernels` (lib `ominix_aiv`), only depends on `libc`
│   ├── Cargo.toml
│   ├── build.rs                 # Embeds prebuilt ELF (or rebuilds when OMINIX_AIV_BUILD_FROM_SOURCE=1)
│   ├── src/{lib.rs,ffi.rs}      # RAII `AivKernels` handle + 28 typed launchers
│   └── examples/aiv_hw_smoke.rs
├── tests/test_aiv_c.cpp         # Real Ascend 910B 28-kernel parity & microbenchmark suite
└── cann-bench-ops/              # CANN-Bench-compatible specs (desc.md, proto.yaml, cases.yaml, golden.py)
```

---

## Paired B1 and B2 measurements

The [comparison report](benchmarks/910b/README.md) includes both CSV files, edge cases and guard checks. With CANN 9.3, the current ELF passed all 28 reference tests and 155 paired or independently checked cases on each chip. Reproduce on one device using a separate checkout of the baseline at `1b762bf`.

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh
scripts/compare_aiv.sh ../baseline 0 17 all > paired.csv
```

## Original 910B1 hardware parity and latency (28 kernels)

Measured on real Huawei Ascend 910B1 (`CANN 9.3.0`, `./build/ominix_aiv_test_c 0` — **28/28 PASS**, `0` CANN errors):

| # | Kernel Symbol | Shared Consumers | Verified `max_abs` vs FP64 | 910B1 Latency |
| :-: | --- | --- | :---: | :---: |
| 1 | `ominix_rmsnorm_quant_i8_bf16` | DS4F, GLM-5.3, Mistral-5, H3 | `0.003937` (INT8 1 ULP) | **`9.7 µs`** |
| 2 | `ominix_rmsnorm_quant_i8_f16` | Qwen3-ASR/TTS, Qwen-Image-2.1 | `0.000054` | **`17.3 µs`** |
| 3 | `ominix_dynamic_quant_bf16_i8` | DS4F, GLM-5.3, Mistral-5 | `0.000000` | **`6.0 µs`** |
| 4 | `ominix_dynamic_quant_f16_i8` | Qwen3-ASR/TTS, Qwen-Image-2.1 | `0.000000` | **`4.8 µs`** |
| 5 | `ominix_layernorm_bf16` | Mistral-5, ViT/Encoders | `0.000000` | **`4.0 µs`** |
| 6 | `ominix_gated_rmsnorm_bf16` | Mistral-5, GDN/Linear-Attn | `0.000977` | **`7.8 µs`** |
| 7 | `ominix_rmsnorm_adaln_quant_i8_bf16` | MiniMax-H3, BF16 DiTs | `0.000000` | **`27.1 µs`** |
| 8 | `ominix_rmsnorm_adaln_quant_i8_f16` | MiniMax-H3, F16 DiTs | `0.000488` | **`24.4 µs`** |
| 9 | `ominix_gate_res_bf16` | MiniMax-H3, BF16 DiTs | `0.000000` | **`5.4 µs`** |
| 10 | `ominix_gate_res_f16` | MiniMax-H3, F16 DiTs | `0.000023` | **`4.7 µs`** |
| 11 | `ominix_swiglu_quant_i8_bf16` | DS4F, GLM-5.3, MiniMax-H3 | `0.000000` | **`9.6 µs`** |
| 12 | `ominix_swiglu_quant_i8_f16` | Qwen3, Qwen-Image-2.1, H3 (`N=14336`) | `0.000244` | **`27.9 µs`** |
| 13 | `ominix_clamped_relu2_bf16` | Mistral-5 | `0.000000` | **`4.2 µs`** |
| 14 | `ominix_clamped_relu2_weighted_bf16` | Mistral-5 MoE | `0.000031` | **`4.7 µs`** |
| 15 | `ominix_bias_gelu_f16` | Qwen3-ASR, Encoders | `0.000974` | **`4.0 µs`** |
| 16 | `ominix_euler_step_f32` | MiniMax-H3, Flow-Matching | `0.000000` | **`5.0 µs`** |
| 17 | `ominix_euler_step_f16` | Qwen-Image-2.1, Flow-Matching | `0.000052` | **`6.3 µs`** |
| 18 | `ominix_cast_f32_argmax_bf16` | DS4F, GLM-5.3, Mistral-5 (`V=32320`) | `0.000000` | **`9.4 µs`** |
| 19 | `ominix_gather_rows_bf16` | Mistral-5, MoE LLMs | `0.000000` | **`4.4 µs`** |
| 20 | `ominix_scatter_weighted_add_bf16` | Mistral-5, MoE LLMs | `0.000000` | **`3.9 µs`** |
| 21 | `ominix_reduce_topk_bf16` | Mistral-5, MoE LLMs | `0.000000` | **`5.1 µs`** |
| 22 | `ominix_scale_causal_mask_f32` | Mistral-5, Attention LLMs | `0.000000` | **`4.6 µs`** |
| 23 | `ominix_causal_conv1d_silu_bf16` | Mistral-5, GDN/Mamba2/SSM | `0.000000` | **`17.1 µs`** |
| 24 | `ominix_mxfp4_dequant_bf16` | Mistral-5, OCP MXFP4 models | `0.000000` | **`10.2 µs`** |
| 25 | `ominix_mxfp4_gemv_fused_bf16` | Mistral-5, OCP MXFP4 models | `0.000000` | **`17.7 µs`** |
| 26 | `ominix_ulysses_unpack_qkv_i8` | Qwen-Image-2.1, MiniMax-H3 | `0.006348` (INT8 quant) | **`19.3 µs`** |
| 27 | `ominix_ulysses_pack_out_i8` | Qwen-Image-2.1, MiniMax-H3 | `0.006348` (INT8 quant) | **`7.0 µs`** |
| 28 | `ominix_ulysses_unpack_out_i8_q8` | Qwen-Image-2.1, MiniMax-H3 | `0.006348` (INT8 quant) | **`26.7 µs`** |

---

## Quick Start

### C / C++ (CMake)
```cmake
add_subdirectory(path/to/ominix-aiv-kernels ominix_aiv_build)
target_link_libraries(my_engine PRIVATE OminiX::aiv_kernels)
```
```c
#include "ominix_aiv.h"

ominix_aiv_handle_t* aiv = ominix_aiv_get_device_handle(0, NULL);
ominix_aiv_swiglu_quant_i8_f16(aiv, stream, gate_up, NULL, y_i8, y_sc, T, N, OMINIX_SWIGLU_EMIT_I8);
```

### Rust (Cargo)
```toml
[dependencies]
ominix-aiv-kernels = { path = "../ominix-aiv-kernels/rust" }
# or: ominix-aiv-kernels = { git = "https://github.com/OminiX-ai/ominix-aiv-kernels.git" }
```
```rust
let aiv = ominix_aiv::AivKernels::load()?;
unsafe {
    aiv.launch_rmsnorm_quant_i8_bf16(
        stream, x, std::ptr::null_mut(), gamma, y_bf16, y_i8, y_sc,
        t, d, 1e-6,
        ominix_aiv::NORM_BF16_EMIT_BF16 | ominix_aiv::NORM_BF16_EMIT_I8 | ominix_aiv::NORM_BF16_ROUND_BEFORE_QUANT,
    )?;
}
```

### Rebuild Unified ELF from Source (Ascend 910B with CANN 9.3+)
```bash
bash scripts/build_elf.sh
cmake -B build -DOMINIX_AIV_BUILD_TESTS=ON && cmake --build build -j && ./build/ominix_aiv_test_c 0
cd rust && cargo run --release --example aiv_hw_smoke
```

## License
Dual-licensed under MIT OR Apache-2.0.
