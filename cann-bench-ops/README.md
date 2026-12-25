# OminiX AIV Kernels — CANN-Bench Compatible Operator Specifications

Standalone `cann-bench`-formatted specifications (`desc.md`, `proto.yaml`, `cases.yaml`, `golden.py`) covering the canonical shared Ascend C (`dav-c220-vec`) AIV operator families in `ominix-aiv-kernels`.

| Level | Directory | Unified Kernel Symbol(s) | Consumers |
| :---: | --- | --- | --- |
| **L2** | `level2/clamped_relu2` | `ominix_clamped_relu2_bf16` | Mistral-5 Flash |
| **L2** | `level2/dynamic_quant_i8` | `ominix_dynamic_quant_{bf16,f16}_i8` | DS4F, GLM-5.3, Qwen3-ASR/TTS, Qwen-Image-2.1, H3 |
| **L3** | `level3/rmsnorm_quant_i8` | `ominix_rmsnorm_quant_i8_{bf16,f16}` | DS4F, GLM-5.3, Qwen3-ASR/TTS, Qwen-Image-2.1, H3 |
| **L3** | `level3/swiglu_quant_i8` | `ominix_swiglu_quant_i8_{bf16,f16}` | DS4F, GLM-5.3, Qwen3-ASR/TTS, Qwen-Image-2.1, H3 |
| **L3** | `level3/cast_f32_argmax` | `ominix_cast_f32_argmax_bf16` | DS4F, GLM-5.3, Mistral-5 |
| **L4** | `level4/mxfp4_dequant_bf16` | `ominix_mxfp4_dequant_bf16` | Mistral-5 Flash (and any OCP MXFP4 model) |
| **L4** | `level4/mxfp4_gemv_fused` | `ominix_mxfp4_gemv_fused_bf16` | Mistral-5 Flash (and any OCP MXFP4 model) |
| **L4** | `level4/causal_conv1d_silu` | `ominix_causal_conv1d_silu_bf16` | Mistral-5 Flash, GDN/Mamba2/Linear-Attn LLMs |
| **L4** | `level4/ulysses_sp_i8_pack_unpack` | `ominix_ulysses_{unpack_qkv_i8,pack_out_i8,unpack_out_i8_q8}` | Qwen-Image-2.1, MiniMax-H3 |

## Verify All Golden References (CPU)
```bash
for f in cann-bench-ops/*/*/golden.py; do python3 "$f"; done
```
