# Порог восстановления посаженного разбиения: наискорейший спуск против спуска в случайном порядке
# (проходы по случайной перестановке вершин, каждая вершина делает лучший улучшающий перенос). Модель как в
# sbm_gpu_scan.py: p = 1/2 ± c/sqrt(n), c = rel·k/2. Печатает долю стартов с нормированным совпадением q >= 1/2.
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment


def planted(n, k, c, seed):
    rng = np.random.default_rng(seed)
    block = (np.arange(n) * k) // n
    eps = c / np.sqrt(n)
    p = np.where(block[:, None] == block[None, :], 0.5 + eps, 0.5 - eps)
    upper = np.triu(rng.random((n, n)) < p, 1)
    return (upper | upper.T).astype(np.int32), block


def q_of(lab, block, k):
    conf = np.zeros((k, k), np.int64)
    np.add.at(conf, (block, lab), 1)
    r, col = linear_sum_assignment(-conf)
    a = conf[r, col].sum() / len(lab)
    return (k * a - 1) / (k - 1)


def descend(adj, k, rng, order):
    n = len(adj)
    rows = np.arange(n)
    lab = rng.integers(0, k, n)
    z = np.zeros((n, k), np.int32)
    z[rows, lab] = 1
    g = adj @ z
    sizes = z.sum(0)

    def move(v, c):
        a = lab[v]
        g[:, a] -= adj[v]
        g[:, c] += adj[v]
        sizes[a] -= 1
        sizes[c] += 1
        lab[v] = c

    if order == "steepest":
        while True:
            d = (sizes[None, :] - sizes[lab][:, None] + 1) - 2 * (g - g[rows, lab][:, None])
            d[rows, lab] = 1 << 30
            v, c = divmod(int(d.argmin()), k)
            if d[v, c] >= 0:
                return lab
            move(v, c)
    while True:  # случайный порядок: проходы по случайной перестановке
        moved = False
        for v in rng.permutation(n):
            a = lab[v]
            d = (sizes - sizes[a] + 1) - 2 * (g[v] - g[v, a])
            d[a] = 1 << 30
            c = int(d.argmin())
            if d[c] < 0:
                move(v, c)
                moved = True
        if not moved:
            return lab


if __name__ == "__main__":
    k = int(sys.argv[1])
    n = int(sys.argv[2])
    runs = int(sys.argv[3])
    for rel in [float(x) for x in sys.argv[4].split(",")]:
        adj, block = planted(n, k, rel * k / 2, 100 + n + k)
        out = []
        for order in ("steepest", "random"):
            rng = np.random.default_rng(7)
            qs = np.array([q_of(descend(adj, k, rng, order), block, k) for _ in range(runs)])
            out.append(f"{order}: {np.mean(qs >= 0.5):.2f} (медиана q {np.median(qs):.3f})")
        print(f"k={k} n={n} rel={rel:.2f}: " + "; ".join(out), flush=True)
