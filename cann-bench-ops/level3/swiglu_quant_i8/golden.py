import math
g, u, lim = 12.0, -15.0, 10.0
gc = min(g, lim); uc = max(-lim, min(lim, u))
y = gc / (1.0 + math.exp(-gc)) * uc
assert abs(y - (-99.99546)) < 1e-3
print('swiglu_quant_i8 golden OK')
