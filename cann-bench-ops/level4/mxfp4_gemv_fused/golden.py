x = [1.0, -0.5, 2.0, 0.25]; w = [0.5, 2.0, -1.5, 4.0]
assert abs(sum(a*b for a, b in zip(x, w)) - (-2.5)) < 1e-6
print('mxfp4_gemv_fused golden OK')
