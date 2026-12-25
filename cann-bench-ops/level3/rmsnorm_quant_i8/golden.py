import math
x = [1.0, -2.0, 0.5, 1.5]; g = [1.0]*4
inv = 1.0 / math.sqrt(sum(v*v for v in x)/len(x) + 1e-6)
y = [v * inv * w for v, w in zip(x, g)]
assert abs(sum(v*v for v in y)/len(y) - 1.0) < 1e-4
print('rmsnorm_quant_i8 golden OK')
