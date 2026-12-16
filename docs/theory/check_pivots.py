# Проверка на малых графах полным перебором: (1) оценка (2k−1) алгоритма N≤k Ильева–Моршинина; (2) восстановленная
# лемма процедуры Pr: для любых опорных v_i ∈ R_i (R_i строится прямым проходом по оптимуму M*) разбиение-кандидат
# N≤k на этом наборе не хуже ρ* + Σ d(v_i)(|R_i| − 1), d — степень в графе различий D* = G Δ M*; (3) среднее
# отношение для случайных опорных (v_i равновероятно из ещё не покрытых вершин) и (4) спуск из лучшего кандидата.
import itertools
import sys

import numpy as np


def cost(adj, lab):
    same = lab[:, None] == lab[None, :]
    bad = np.where(same, 1 - adj, adj)
    np.fill_diagonal(bad, 0)
    return int(bad.sum()) // 2


def brute(adj, k):
    n = len(adj)
    best, arg = None, None
    iu = np.triu_indices(n, 1)
    a = adj[iu]
    labs = np.array(list(itertools.product(range(k), repeat=n - 1)), dtype=np.int8)
    labs = np.hstack([np.zeros((len(labs), 1), np.int8), labs])  # вершина 0 в кластере 0: симметрия
    for s in range(0, len(labs), 1 << 15):
        block = labs[s:s + (1 << 15)]
        same = block[:, iu[0]] == block[:, iu[1]]
        f = np.where(same, 1 - a, a).sum(axis=1)
        i = int(np.argmin(f))
        if best is None or f[i] < best:
            best, arg = int(f[i]), block[i].copy()
    return best, arg


def candidate(adj, pivots):
    n = len(adj)
    lab = np.full(n, len(pivots))
    for j, v in enumerate(pivots):
        free = lab == len(pivots)
        members = free & ((adj[v] == 1) | (np.arange(n) == v))
        lab[members] = j
    return lab


def tuples(adj, k):
    n = len(adj)
    yield ()
    def rec(prefix, covered):
        if len(prefix) == k - 1:
            return
        for v in range(n):
            if not covered[v]:
                nxt = prefix + (v,)
                yield nxt
                yield from rec(nxt, covered | (adj[v] == 1) | (np.arange(n) == v))
    yield from rec((), np.zeros(n, bool))


def check_lemma(adj, k, opt_lab, rho):
    # Перебор всех последовательностей опорных из доказательства; возвращает максимум ρ(M') − оценка.
    n = len(adj)
    dstar = np.where(opt_lab[:, None] == opt_lab[None, :], 1 - adj, adj)
    np.fill_diagonal(dstar, 0)
    d = dstar.sum(axis=1)
    worst = -np.inf
    def rec(pivots, rem, slack):
        nonlocal worst
        if len(pivots) == k - 1 or not rem.any():
            val = cost(adj, candidate(adj, pivots))
            worst = max(worst, val - rho - slack)
            return
        for v in np.flatnonzero(rem):
            vi = rem & ((opt_lab == opt_lab[v]) | (adj[v] == 1))
            rec(pivots + (v,), rem & ~vi, slack + d[v] * (rem.sum() - 1))
    rec((), np.ones(n, bool), 0)
    return worst


def random_pivot_mean(adj, k):
    # Точное среднее f по случайным опорным: v_i равновероятно из непокрытых, ровно min(k−1, возможно) опорных.
    n = len(adj)
    def rec(pivots, covered, prob):
        if len(pivots) == k - 1 or covered.all():
            return prob * cost(adj, candidate(adj, pivots))
        free = np.flatnonzero(~covered)
        return sum(rec(pivots + (v,), covered | (adj[v] == 1) | (np.arange(n) == v), prob / len(free))
                   for v in free)
    return rec((), np.zeros(n, bool), 1.0)


def check_random_steps(adj, k, opt_lab, rho):
    # Промежуточные неравенства теоремы о случайных опорных на каждой последовательности v_i ∈ R'_i:
    # (в) |Rem_i| ≤ d(v_i); (б) пары одного оптимального кластера в остатке R'_k без ребра — не больше ρ*;
    # (а) без потери попаданий пары разных оптимальных кластеров в R'_k — не больше Σ d(v_i)|R'_i|.
    # Возвращает число нарушений.
    n = len(adj)
    dstar = np.where(opt_lab[:, None] == opt_lab[None, :], 1 - adj, adj)
    np.fill_diagonal(dstar, 0)
    d = dstar.sum(axis=1)
    bad = 0
    def rec(pivots, rem, rems, hit, wasted, slack):
        nonlocal bad
        if len(pivots) == k - 1 or not rem.any():
            same = opt_lab[:, None] == opt_lab[None, :]
            inside = rem[:, None] & rem[None, :] & ~np.eye(n, dtype=bool)
            bad += int(((inside & same & (adj == 0)).sum() // 2) > rho)
            cross = int((inside & ~same).sum() // 2)
            if not wasted:
                bad += int(cross > slack)
            return
        for v in np.flatnonzero(rem):
            closed = (adj[v] == 1) | (np.arange(n) == v)
            remnant = rem & (opt_lab == opt_lab[v]) & ~closed
            bad += int(remnant.sum() > d[v])
            w = wasted or bool(rems[v])
            rec(pivots + (v,), rem & ~closed, rems | remnant, hit | {opt_lab[v]}, w,
                slack + d[v] * rem.sum())
    rec((), np.ones(n, bool), np.zeros(n, bool), set(), False, 0)
    return bad


def descend(adj, k, lab):
    lab = lab.copy()
    n = len(adj)
    while True:
        sizes = np.bincount(lab, minlength=k)
        g = np.stack([adj[:, lab == j].sum(axis=1) for j in range(k)], axis=1)
        # цена вершины в кластере j: несоседи в j плюс соседи вне j
        c = (sizes[None, :] - g) + (adj.sum(axis=1)[:, None] - g)
        c[np.arange(n), lab] -= 1  # сама вершина не в счёт
        best = c.argmin(axis=1)
        gain = c[np.arange(n), lab] - c[np.arange(n), best]
        v = int(np.argmax(gain))
        if gain[v] <= 0:
            return lab
        lab[v] = best[v]


def instance(rng, n, k, kind):
    if kind == 'gnp':
        a = (rng.random((n, n)) < rng.uniform(0.2, 0.8)).astype(np.int8)
    else:  # почти кластерный: посаженное разбиение и мало шума
        blocks = rng.integers(0, k, n)
        a = (blocks[:, None] == blocks[None, :]).astype(np.int8)
        flip = rng.random((n, n)) < rng.uniform(0.03, 0.2)
        a = np.where(flip, 1 - a, a).astype(np.int8)
    a = np.triu(a, 1)
    return a + a.T


if __name__ == '__main__':
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    for k, n, trials in [(3, 9, 150), (3, 11, 40), (4, 9, 60)]:
        stats = {'nk': 0.0, 'rand': 0.0, 'desc': 0.0, 'lemma': -np.inf, 'steps': 0}
        for t in range(trials):
            adj = instance(rng, n, k, 'gnp' if t % 2 else 'near')
            rho, opt_lab = brute(adj, k)
            if rho == 0:
                continue
            vals = [(cost(adj, candidate(adj, p)), p) for p in tuples(adj, k)]
            fnk, pbest = min(vals)
            assert fnk <= (2 * k - 1) * rho, (fnk, rho)
            stats['nk'] = max(stats['nk'], fnk / rho)
            stats['rand'] = max(stats['rand'], random_pivot_mean(adj, k) / rho)
            stats['desc'] = max(stats['desc'], cost(adj, descend(adj, k, candidate(adj, pbest))) / rho)
            stats['lemma'] = max(stats['lemma'], check_lemma(adj, k, opt_lab, rho))
            stats['steps'] += check_random_steps(adj, k, opt_lab, rho)
        print(f'k={k} n={n}: худшее N≤k/OPT {stats["nk"]:.3f} (оценка {2 * k - 1}), худшее среднее случайных '
              f'опорных/OPT {stats["rand"]:.3f} (оценка {(k * k + k + 6) / 2:.0f}), спуск из N≤k/OPT '
              f'{stats["desc"]:.3f}, лемма Pr: max(ρ(M\') − оценка) = {stats["lemma"]:.0f} (≤ 0 — соблюдена), '
              f'нарушений промежуточных неравенств для случайных опорных: {stats["steps"]}', flush=True)
