import math
for v in [-20.0, -0.5, 0.0, 1.5, 16.0, 200.0]:
    r = max(0.0, 16.0 * math.tanh(max(-20.0, min(20.0, v / 16.0))))
    assert math.isfinite(r * r)
print('clamped_relu2 golden OK')
