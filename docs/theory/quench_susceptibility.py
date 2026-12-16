# Восприимчивость закалки к однородному полю в модели Шеррингтона — Киркпатрика с весами ±1 (k = 2, без посаженной
# структуры): H = -(1/sqrt n) sum_{i<j} xi_ij s_i s_j - h sum_i s_i, наискорейший спуск по одиночным переворотам из
# случайного старта. Мера — chi = E[m_final - m_0] / h; эвристика порога: J0* = 1/chi, то есть c*(2) = 1/(2 chi).
import sys

import numpy as np


def quench(xi_scaled, h, rng):
    n = len(xi_scaled)
    s = rng.choice(np.array([-1.0, 1.0]), n)
    m0 = s.mean()
    g = xi_scaled @ s + h  # локальные поля
    while True:
        stab = s * g
        i = int(stab.argmin())
        if stab[i] >= 0:
            return m0, s.mean()
        s[i] = -s[i]
        g += 2 * s[i] * xi_scaled[i]


n = int(sys.argv[1])
runs = int(sys.argv[2])
hs = [float(x) for x in sys.argv[3].split(",")]
rng = np.random.default_rng(11)
for graph in range(int(sys.argv[4])):
    upper = np.triu(rng.choice(np.array([-1.0, 1.0]), (n, n)), 1)
    xi = (upper + upper.T) / np.sqrt(n)
    for h in hs:
        dm = []
        for _ in range(runs):
            m0, m1 = quench(xi, h, rng)
            dm.append(m1 - m0)
        dm = np.array(dm)
        print(f"n={n} graph={graph} h={h}: mean dm={dm.mean():.4f} +- {dm.std() / np.sqrt(runs):.4f}, "
              f"chi={dm.mean() / h:.3f} +- {dm.std() / np.sqrt(runs) / h:.3f}", flush=True)
