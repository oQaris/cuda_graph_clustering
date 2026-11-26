# ЛП-релаксация ЦЛП из рукописи с усилением. x_uv = 1, если u и v в разных кластерах. Ограничения ЦЛП: треугольники
# x_uw ≤ x_uv + x_vw и для любых k + 1 вершин Σ x ≤ C(k + 1, 2) − 1 (две из них в одном кластере). Это частный случай
# неравенства Σ_{пары в S} (1 − x) ≥ B_k(|S|) при |S| = k + 1; усиление добавляет его для S = V, и тогда ЛП не слабее
# тривиальной оценки B_k(n) − m. Ограничения добавляются лениво, как в docs/theory/lower_bounds.relax.
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'theory'))
from lower_bounds import build, separate  # noqa: E402


def min_pairs(s, k):
    if s <= k:
        return 0
    q, r = divmod(s, k)
    return (k - r) * q * (q - 1) // 2 + r * (q + 1) * q // 2


def relax(a, k, strong, rounds=300, cap=4000, time_limit=300):
    # Возвращает (значение, статус, строк, секунд); несошедшаяся ЛП тоже оценка: в ней меньше ограничений.
    n = len(a)
    iu = np.triu_indices(n, 1)
    pid = np.zeros((n, n), dtype=np.int64)
    pid[iu] = np.arange(len(iu[0]))
    pid = pid + pid.T
    edge = a[iu] == 1
    c = np.where(edge, 1.0, -1.0)
    const = int((~edge).sum())
    pairs = len(c)
    extra = (sp.csr_matrix(np.ones((1, pairs))), np.array([pairs - min_pairs(n, k)], float)) if strong else None
    rows, seen = [], set()
    t0 = time.time()
    status, x, value = 'ok', None, None
    for _ in range(rounds):
        if rows or extra:
            mats, rhs = [], []
            if rows:
                amat, b = build(rows, pid, k)
                mats.append(amat)
                rhs.append(b)
            if extra:
                mats.append(extra[0])
                rhs.append(extra[1])
            res = linprog(c, A_ub=sp.vstack(mats).tocsr(), b_ub=np.concatenate(rhs), bounds=(0, 1), method='highs')
            if res.status != 0 or res.x is None:  # неоптимальная точка ЛП не оценка: остаётся прежнее значение
                status = 'solver'
                break
            x = res.x
            value = const + float(c @ x)
        else:
            x = (~edge).astype(float)
        xm = np.zeros((n, n))
        xm[iu] = x
        xm = xm + xm.T
        new = [r for r in separate(xm, k, 1e-7, cap) if r not in seen]
        if not new:
            break
        seen.update(new)
        rows += new
        if time.time() - t0 > time_limit:
            status = 'time'
            break
    else:
        status = 'rounds'
    # Без решённой ЛП (граф уже кластерный или решатель отказал на первом шаге) остаётся тривиальная оценка 0.
    return (value if value is not None else 0.0), status, len(rows) + (1 if strong else 0), time.time() - t0
