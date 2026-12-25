# Fused SwiGLU / ClippedSwiGLU + Dynamic INT8 Quant (`ominix_swiglu_quant_i8_{bf16,f16}`)

Supports N up to 16384 via automatic 2-half UB split, optional DS4F clipping (`limit > 0`), and dual float/INT8 output.
