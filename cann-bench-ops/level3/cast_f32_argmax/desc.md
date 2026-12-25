# Single-Pass LM-Head BF16->F32 Cast + ArgMax (`ominix_cast_f32_argmax_bf16`)

Halves LM-head epilogue HBM bandwidth; supports skipping F32 store when `logits_f32_out == nullptr`.
