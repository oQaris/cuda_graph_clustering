# Гибрид: r синхронных раундов лучшего ответа из случайного старта (все вершины одновременно переходят в лучший
# кластер относительно текущей разметки, при ничьей остаются), затем наискорейший спуск. Сравнение с чистым спуском
# (r = 0) в режиме p = 1/2 ± c/sqrt(n), c = rel·k/2. Печатает долю стартов с нормированным совпадением q >= 1/2.
import sys

import numpy as np

from order_compare import planted, q_of


def hybrid(adj, k, rng, rounds):
    n = len(adj)
    rows = np.arange(n)
    lab = rng.integers(0, k, n)
    for _ in range(rounds):
        z = np.zeros((n, k), np.int32)
        z[rows, lab] = 1
        g = adj @ z
        sizes = z.sum(0)
        cost = sizes[None, :] - z - 2 * g  # c_j(v) без deg v: |C_j \ v| - 2 s_j(v)
        best = cost.argmin(1)
        keep = cost[rows, best] >= cost[rows, lab]
        lab = np.where(keep, lab, best)
    z = np.zeros((n, k), np.int32)
    z[rows, lab] = 1
    g = adj @ z
    sizes = z.sum(0)
    while True:
        d = (sizes[None, :] - sizes[lab][:, None] + 1) - 2 * (g - g[rows, lab][:, None])
        d[rows, lab] = 1 << 30
        v, c = divmod(int(d.argmin()), k)
        if d[v, c] >= 0:
            return lab
        a = lab[v]
        g[:, a] -= adj[v]
        g[:, c] += adj[v]
        sizes[a] -= 1
        sizes[c] += 1
        lab[v] = c


if __name__ == "__main__":
    k, n, runs = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rounds_list = [int(x) for x in sys.argv[5].split(",")]
    for rel in [float(x) for x in sys.argv[4].split(",")]:
        adj, block = planted(n, k, rel * k / 2, 100 + n + k)
        out = []
        for r in rounds_list:
            rng = np.random.default_rng(7)
            qs = np.array([q_of(hybrid(adj, k, rng, r), block, k) for _ in range(runs)])
            out.append(f"r={r}: {np.mean(qs >= 0.5):.2f}")
        print(f"k={k} n={n} rel={rel:.2f}: " + "; ".join(out), flush=True)
