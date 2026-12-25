x = [0.5, -1.0, 1.25]
sc = max(abs(v) for v in x) / 127.0
q = [round(v / sc) for v in x]
err = max(abs(qi * sc - vi) for qi, vi in zip(q, x))
assert err < 0.02
print('ulysses_sp_i8 golden OK')
