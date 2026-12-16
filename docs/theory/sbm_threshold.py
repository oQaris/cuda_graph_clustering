# Порог восстановления посаженного разбиения спуском из случайного старта: p_in = 1/2 + e, p_out = 1/2 - e,
# e = c / sqrt(n). Печатает долю стартов, давших f <= f(посаженного), и среднее совпадение с посаженным.
import sys, itertools
import numpy as np
from sbm_probe import sbm, descent_labels, f_of

def agreement(lab, block, k):
    best = 0
    for perm in itertools.permutations(range(k)):
        best = max(best, np.mean(np.array(perm)[lab] == block))
    return best

k = int(sys.argv[1])
ns = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [600, 1200, 2400]
cs = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1.0, 2.0, 3.0, 5.0]
for n in ns:
    for c in cs:
        e = c / np.sqrt(n)
        adj, block = sbm(n, k, 0.5 + e, 0.5 - e, 11)
        fp = f_of(adj, block)
        rng = np.random.default_rng(4)
        res = [descent_labels(adj, k, rng) for _ in range(12)]
        ok = np.mean([f_of(adj, l) <= fp for l in res])
        agr = np.mean([agreement(l, block, k) for l in res])
        print(f"k={k} n={n} c={c}: f<=f_plant {ok:.2f}, совпадение {agr:.3f}", flush=True)
