import math
row = [-3.0, -1.25, 0.0, 0.75, 2.5]
sc = max(abs(v) for v in row) / 127.0
q = [max(-127, min(127, round(v / sc))) for v in row]
assert q[0] == -127
print('dynamic_quant_i8 golden OK')
