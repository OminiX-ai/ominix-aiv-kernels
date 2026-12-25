vals = [-1.0, 2.5, 42.5, 3.0]
idx = max(range(len(vals)), key=lambda i: vals[i])
assert idx == 2 and vals[idx] == 42.5
print('cast_f32_argmax golden OK')
