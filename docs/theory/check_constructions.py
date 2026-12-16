import itertools
import numpy as np
def f(A, lab):
    same = lab[:, None] == lab[None, :]
    D = (A == 1) != same
    np.fill_diagonal(D, False)
    return int(D.sum() // 2)
def tmove_strict(A, lab, k, t):
    """Все изменения меток не более чем t вершин дают строго большее f?"""
    n = len(A); f0 = f(A, lab); worst = None
    for s in range(1, t + 1):
        for S in itertools.combinations(range(n), s):
            for new in itertools.product(range(k), repeat=s):
                if any(new[i] == lab[S[i]] for i in range(s)):
                    continue
                l2 = lab.copy(); l2[list(S)] = new
                d = f(A, l2) - f0
                worst = d if worst is None else min(worst, d)
    return worst
# (а) две клики по h вершин + d-регулярный двудольный граф между ними; все в одном кластере
for h, d, k, t in [(6, 1, 2, 1), (6, 2, 3, 3), (7, 2, 3, 3), (6, 3, 3, 4)]:
    n = 2 * h; A = np.zeros((n, n), int)
    A[:h, :h] = 1; A[h:, h:] = 1
    for i in range(h):
        for j in range(d):
            A[i, h + (i + j) % h] = A[h + (i + j) % h, i] = 1
    np.fill_diagonal(A, 0)
    one = np.zeros(n, int); split = np.array([0] * h + [1] * h)
    print(f"cliques h={h} d={d} k={k}: f(one)={f(A, one)} f(split)={f(A, split)} ratio>={f(A, one)/f(A, split):.2f}"
          f" n/(2d)-1={n/(2*d)-1:.2f}; min dF over <= {t}-moves = {tmove_strict(A, one, k, t)}")
# (б) слабый оптимум при k >= 3: две клики по s слиты, k - 1 изолированная вершина — каждая в своём кластере
for s, k in [(4, 3), (6, 3), (4, 4)]:
    n = 2 * s + k - 1; A = np.zeros((n, n), int)
    A[:s, :s] = 1; A[s:2*s, s:2*s] = 1; np.fill_diagonal(A, 0)
    lab = np.array([0] * (2 * s) + list(range(1, k)))
    opt = np.array([0] * s + [1] * s + [2, 2] + list(range(3, k)))
    print(f"weak trap s={s} k={k}: f(L)={f(A, lab)} f(opt)={f(A, opt)} min dF 1-move={tmove_strict(A, lab, k, 1)}"
          f" min dF 2-move={tmove_strict(A, lab, k, 2)}")
