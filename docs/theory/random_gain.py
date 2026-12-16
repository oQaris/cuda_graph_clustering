# Выигрыш над средним случайным разбиением на G(n, p) в единицах n^{3/2}: локальные оптимумы наискорейшего спуска
# из случайных стартов, спектральная верхняя оценка выигрыша оптимума и рекорд PBILS (cc_gpu, по лимиту времени).
#
#   python random_gain.py N P K STARTS SECONDS CC_GPU TMP_EDGES  >> random_gain.jsonl
#
# Выигрыш разбиения: Fbar - f, где Fbar = C(n,2)/k + m(1 - 2/k) — среднее f по равномерно случайным разметкам.
import json
import subprocess
import sys
import time

import numpy as np
from scipy.sparse.linalg import eigsh


def make_graph(n, p, seed):
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((n, n)) < p, 1)
    return (upper | upper.T).astype(np.int32)


# Наискорейший спуск из равномерно случайной разметки; возвращает f и число ходов.
def descent(adj, k, rng):
    n = len(adj)
    rows = np.arange(n)
    lab = rng.integers(0, k, n)
    z = np.zeros((n, k), np.int32)
    z[rows, lab] = 1
    g = adj @ z  # g[v][c] — соседи v в кластере c
    sizes = z.sum(0)
    moves = 0
    while True:
        g_from = g[rows, lab]
        size_from = sizes[lab]
        delta = (sizes[None, :] - size_from[:, None] + 1) - 2 * (g - g_from[:, None])
        delta[rows, lab] = 1 << 30
        v, c = divmod(int(delta.argmin()), k)
        if delta[v, c] >= 0:
            break
        a = lab[v]
        g[:, a] -= adj[v]
        g[:, c] += adj[v]
        sizes[a] -= 1
        sizes[c] += 1
        lab[v] = c
        moves += 1
    m = adj.sum() // 2
    intra = g[rows, lab].sum() // 2
    return int(m + (sizes * (sizes - 1) // 2).sum() - 2 * intra), moves


def pbils(adj, k, seconds, exe, tmp):
    u, v = np.nonzero(np.triu(adj, 1))
    with open(tmp, "w") as fh:
        fh.write("\n".join(f"{a} {b}" for a, b in zip(u, v)))
    subprocess.run([exe, "--edges", tmp, "--k", str(k), "--time-limit", str(seconds), "--iters", "100000",
                    "--early-stop", "100000", "--out", tmp + ".json"], capture_output=True, text=True, check=True)
    return json.load(open(tmp + ".json", encoding="utf-8"))


def main():
    n, p, k = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    starts, seconds, exe, tmp = int(sys.argv[4]), float(sys.argv[5]), sys.argv[6], sys.argv[7]
    adj = make_graph(n, p, 12345 + n)
    m = int(adj.sum() // 2)
    fbar = n * (n - 1) / (2 * k) + m * (1 - 2 / k)
    scale = n ** 1.5
    # F̄ - OPT <= (k-1)/(2k) * n * |λ_min(J)|, J = 1 - 2A с нулевой диагональю
    j = (1 - 2 * adj).astype(np.float64)
    np.fill_diagonal(j, 0)
    lam_min = eigsh(j, k=1, which="SA", return_eigenvectors=False)[0]
    rng = np.random.default_rng(7)
    t = time.time()
    local = [descent(adj, k, rng) for _ in range(starts)]
    gains = np.array([fbar - f for f, _ in local]) / scale
    row = dict(n=n, p=p, k=k, m=m, spectral_bound=(k - 1) / (2 * k) * n * abs(lam_min) / scale,
               lo_gain_mean=gains.mean(), lo_gain_min=gains.min(), lo_gain_max=gains.max(),
               lo_moves_per_n=np.mean([mv for _, mv in local]) / n, lo_seconds=time.time() - t)
    if seconds > 0:
        res = pbils(adj, k, seconds, exe, tmp)
        row["pbils_gain"] = (fbar - res["objective function value"]) / scale
        row["pbils_seconds"] = res["computation time seconds"]
    print(json.dumps(row, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
