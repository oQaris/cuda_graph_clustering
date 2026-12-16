# Спуск из случайных стартов на графах-ловушках утверждения 3: доля стартов, пришедших к посаженному разбиению.
import numpy as np
from random_gain import descent
def two_cliques(h, d):
    n = 2 * h; A = np.zeros((n, n), np.int32)
    A[:h, :h] = 1; A[h:, h:] = 1
    for i in range(h):
        for j in range(d):
            A[i, h + (i + j) % h] = A[h + (i + j) % h, i] = 1
    np.fill_diagonal(A, 0); return A
def merged(s, k):
    n = 2 * s + k - 1; A = np.zeros((n, n), np.int32)
    A[:s, :s] = 1; A[s:2*s, s:2*s] = 1; np.fill_diagonal(A, 0); return A
rng = np.random.default_rng(1)
for name, A, k, opt_bound in [("2 клики+d=1, h=100, k=2", two_cliques(100, 1), 2, 100),
                              ("2 клики+d=11, h=100, k=2", two_cliques(100, 11), 2, 1100),
                              ("2 клики+d=11, h=100, k=3", two_cliques(100, 11), 3, 1100),
                              ("слитые клики s=100, k=3", merged(100, 3), 3, 1),
                              ("слитые клики s=100, k=5", merged(100, 5), 5, 1)]:
    fs = [descent(A, k, rng)[0] for _ in range(200)]
    fs = np.array(fs)
    print(f"{name}: f<=OPT-оценки {np.mean(fs <= opt_bound):.2f}, медиана f {np.median(fs):.0f}, макс f {fs.max()}, оценка OPT {opt_bound}")
