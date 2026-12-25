# Per-Row Symmetric Dynamic INT8 Quant (`ominix_dynamic_quant_{bf16,f16}_i8`)

Computes `scale[t] = max(|x[t]|) / 127`, `q[t, d] = round(clamp(x[t, d] / scale[t], -127, 127))`.
