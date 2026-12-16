# Проверка полным перебором: для всех графов на n вершинах и всех (слабых) локальных оптимумов
#   (1) f(L) <= Fbar = C(n,2)/k + m(1-2/k);
#   (2) f(L) - OPT <= (1-1/k)(2m + n/2);
#   (3) OPT = 0  =>  f(L) = 0.
import itertools, sys
import numpy as np
n, k = int(sys.argv[1]), int(sys.argv[2])
pairs = list(itertools.combinations(range(n), 2)); P = len(pairs)
labs = np.array(list(itertools.product(range(k), repeat=n)), dtype=np.int64); L = len(labs)
S = np.zeros(L, dtype=np.int64)
for b, (u, v) in enumerate(pairs):
    S |= (labs[:, u] == labs[:, v]).astype(np.int64) << b
def index(l):
    j = np.zeros(len(l), dtype=np.int64)
    for w in range(n): j = j * k + l[:, w]
    return j
nbr = np.stack([index(np.where(np.arange(n)[None, :] == v, c, labs)) for v in range(n) for c in range(k)], 1)
t16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)
pc = lambda x: t16[x & 0xFFFF] + t16[(x >> 16) & 0xFFFF]
bad = [0, 0, 0]; worst_slack = 1e9; checked = 0
for start in range(0, 1 << P, 4096):
    G = np.arange(start, min(1 << P, start + 4096), dtype=np.int64)
    m = pc(G).astype(float)
    F = pc(G[:, None] ^ S[None, :]); opt = F.min(1)
    lo = (F[:, :, None] <= F[:, nbr]).all(2)
    Fl = np.where(lo, F, -1).max(1)
    Fbar = P / k + m * (1 - 2 / k)
    bad[0] += int((Fl > Fbar + 1e-9).sum())
    bad[1] += int((Fl - opt > (1 - 1 / k) * (2 * m + n / 2) + 1e-9).sum())
    bad[2] += int(((opt == 0) & (Fl > 0)).sum())
    worst_slack = min(worst_slack, float((Fbar - Fl).min()))
    checked += len(G)
print(f"n={n} k={k}: graphs={checked}, violations (1)(2)(3) = {bad}, min slack Fbar-f(L) = {worst_slack:.3f}")
