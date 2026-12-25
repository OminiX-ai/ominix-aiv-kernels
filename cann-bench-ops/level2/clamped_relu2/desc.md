# Clamped ReLU² (`ominix_clamped_relu2_bf16`)

Overflow-free `y = relu(scale * tanh(x / scale))^2` in FP32 with BF16 I/O.
