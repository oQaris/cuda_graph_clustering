# Стохастическая блочная модель: k равных блоков, p_in внутри, p_out между. Спуск из случайных стартов:
# доля стартов, пришедших к посаженному разбиению, и какие «макросостояния» получаются.
import sys
import numpy as np
from random_gain import descent

def sbm(n, k, pin, pout, seed):
    rng = np.random.default_rng(seed)
    block = np.repeat(np.arange(k), n // k)
    P = np.where(block[:, None] == block[None, :], pin, pout)
    U = np.triu(rng.random((n, n)) < P, 1)
    return (U | U.T).astype(np.int32), block

def descent_labels(adj, k, rng):
    n = len(adj); rows = np.arange(n)
    lab = rng.integers(0, k, n)
    z = np.zeros((n, k), np.int32); z[rows, lab] = 1
    g = adj @ z; sizes = z.sum(0)
    while True:
        gf = g[rows, lab]; sf = sizes[lab]
        d = (sizes[None, :] - sf[:, None] + 1) - 2 * (g - gf[:, None]); d[rows, lab] = 1 << 30
        v, c = divmod(int(d.argmin()), k)
        if d[v, c] >= 0: return lab
        a = lab[v]; g[:, a] -= adj[v]; g[:, c] += adj[v]; sizes[a] -= 1; sizes[c] += 1; lab[v] = c

def f_of(adj, lab):
    same = lab[:, None] == lab[None, :]
    D = (adj == 1) != same; np.fill_diagonal(D, False); return int(D.sum() // 2)

def macro(lab, block, k):
    # для каждого блока — кластер большинства и его доля
    out = []
    for b in range(k):
        cnt = np.bincount(lab[block == b], minlength=k)
        out.append((int(cnt.argmax()), cnt.max() / cnt.sum()))
    return out

if __name__ == "__main__":
    n, k = int(sys.argv[1]), int(sys.argv[2])
    for pin, pout in [(0.7, 0.1), (0.7, 0.25), (0.75, 0.3), (0.8, 0.3), (0.8, 0.4), (0.9, 0.3), (0.9, 0.45)]:
        adj, block = sbm(n, k, pin, pout, 5)
        fopt = f_of(adj, block)
        rng = np.random.default_rng(3)
        ok = merged = other = 0; worst = 0
        for _ in range(40):
            lab = descent_labels(adj, k, rng)
            f = f_of(adj, lab); worst = max(worst, f / fopt)
            m = macro(lab, block, k)
            targets = [t for t, _ in m]
            if f <= fopt: ok += 1
            elif len(set(targets)) < k: merged += 1
            else: other += 1
        print(f"p_in={pin} p_out={pout} (сумма {pin+pout:.2f}): к посаженному {ok}/40, слияния {merged}/40, прочее {other}/40, худшее f/f_plant {worst:.3f}")
