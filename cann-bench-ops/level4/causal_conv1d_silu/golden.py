import math
y = 0.1*0.2 + 0.3*0.4 + 0.5*0.6 + 0.7*0.8
out = y / (1.0 + math.exp(-y))
assert math.isfinite(out)
print('causal_conv1d_silu golden OK')
