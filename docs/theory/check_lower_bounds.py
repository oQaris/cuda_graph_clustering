# Перебором на случайных графах до 8 вершин проверяет, что нижние оценки OPT задачи GC≤k не превышают оптимум:
# тривиальная, по независимому множеству и подмножеству U, упаковки P3 и звёзд, дробная по P3, LP с k и без.
# Запуск: python check_lower_bounds.py [число графов].
import itertools
import math
import random
import sys

import numpy as np
from scipy.optimize import linprog


def B(s, k):
    # Минимум суммы C(s_i, 2) при s вершинах в не более чем k кластерах.
    if k <= 0:
        return 0 if s == 0 else math.inf
    q, r = divmod(s, k)
    return (k - r) * q * (q - 1) // 2 + r * (q + 1) * q // 2


def opt(n, adj, k):
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    e = np.array([adj[i][j] for i, j in pairs], dtype=np.int32)
    I = np.array([p[0] for p in pairs]); J = np.array([p[1] for p in pairs])
    best = math.inf
    labs = np.array(list(itertools.product(range(k), repeat=n)), dtype=np.int8)
    same = labs[:, I] == labs[:, J]
    cost = np.where(same, 1 - e, e).sum(axis=1)
    return int(cost.min())


def induced_p3(n, adj):
    res = []
    for b in range(n):
        for a in range(n):
            for c in range(a + 1, n):
                if a != b and c != b and adj[a][b] and adj[b][c] and not adj[a][c]:
                    res.append(frozenset([frozenset([a, b]), frozenset([b, c]), frozenset([a, c])]))
    return res


def p3_packing(chains, tries=30):
    best = 0
    for _ in range(tries):
        order = chains[:]
        random.shuffle(order)
        used, cnt = set(), 0
        for q in order:
            if not (q & used):
                used |= q
                cnt += 1
        best = max(best, cnt)
    return best


def frac_bounds(chains):
    if not chains:
        return 0, 0
    f = {}
    for q in chains:
        for e in q:
            f[e] = f.get(e, 0) + 1
    delta = max(f.values())
    glob = math.ceil(len(chains) / delta - 1e-9)
    loc = math.ceil(sum(1 / max(f[e] for e in q) for q in chains) - 1e-9)
    return glob, loc


def stars(n, adj, tries=30):
    # Жадная упаковка порождённых звёзд, у любых двух не больше одной общей вершины.
    best = 0
    for _ in range(tries):
        centers = list(range(n))
        random.shuffle(centers)
        used, total = set(), 0
        for v in centers:
            nb = [u for u in range(n) if adj[v][u]]
            random.shuffle(nb)
            leaves = []
            for u in nb:
                if all(not adj[u][w] for w in leaves):
                    cand = leaves + [u]
                    ps = {frozenset(p) for p in itertools.combinations([v] + cand, 2)}
                    if not (ps & used):
                        leaves = cand
            if len(leaves) >= 2:
                used |= {frozenset(p) for p in itertools.combinations([v] + leaves, 2)}
                total += len(leaves) - 1
        best = max(best, total)
    return best


def star_k(n, adj, k):
    # Лучшая одиночная звезда с учётом k: min_t [r − t + C(t,2) + B_{k−1}(r − t)].
    best = 0
    for v in range(n):
        nb = [u for u in range(n) if adj[v][u]]
        for size in range(len(nb), 1, -1):
            for leaves in itertools.combinations(nb, size):
                if all(not adj[a][b] for a, b in itertools.combinations(leaves, 2)):
                    r = size
                    val = min(r - t + t * (t - 1) // 2 + B(r - t, k - 1) for t in range(r + 1))
                    best = max(best, val)
                    break
            else:
                continue
            break
    return best


def subset_bounds(n, adj, k):
    alpha, best_u = 0, 0
    for mask in range(1, 1 << n):
        vs = [i for i in range(n) if mask >> i & 1]
        e = sum(adj[a][b] for a, b in itertools.combinations(vs, 2))
        if e == 0:
            alpha = max(alpha, len(vs))
        best_u = max(best_u, B(len(vs), k) - e)
    return B(alpha, k), best_u


def lp(n, adj, k, with_k=True):
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    idx = {p: t for t, p in enumerate(pairs)}
    x = lambda a, b: idx[(min(a, b), max(a, b))]
    c = np.array([1.0 if adj[i][j] else -1.0 for i, j in pairs])
    const = sum(0 if adj[i][j] else 1 for i, j in pairs)
    rows, rhs = [], []
    for a, b, d in itertools.permutations(range(n), 3):
        if a < d:
            row = np.zeros(len(pairs)); row[x(a, d)] += 1; row[x(a, b)] -= 1; row[x(b, d)] -= 1
            rows.append(row); rhs.append(0)
    if with_k and k + 1 <= n:
        for sub in itertools.combinations(range(n), k + 1):
            row = np.zeros(len(pairs))
            for a, b in itertools.combinations(sub, 2):
                row[x(a, b)] += 1
            rows.append(row); rhs.append(k * (k + 1) / 2 - 1)
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=(0, 1), method='highs')
    return res.fun + const


def main():
    random.seed(1)
    names = ['b1', 'b2', 'b1U', 'p3', 't_D', 'loc', 'star', 'star_k', 'LP', 'LPk']
    wins = {s: 0 for s in names}
    ratio = {s: 0.0 for s in names}
    eq = {s: 0 for s in names}
    viol = []
    cnt = 0
    for it in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300):
        n = random.randint(4, 8)
        p = random.choice([0.2, 0.35, 0.5, 0.65, 0.8])
        k = random.choice([2, 3, 4])
        adj = [[0] * n for _ in range(n)]
        for i, j in itertools.combinations(range(n), 2):
            if random.random() < p:
                adj[i][j] = adj[j][i] = 1
        m = sum(adj[i][j] for i, j in itertools.combinations(range(n), 2))
        o = opt(n, adj, k)
        chains = induced_p3(n, adj)
        b2, b1u = subset_bounds(n, adj, k)
        g, loc = frac_bounds(chains)
        vals = {
            'b1': max(0, B(n, k) - m), 'b2': b2, 'b1U': b1u, 'p3': p3_packing(chains), 't_D': g, 'loc': loc,
            'star': stars(n, adj), 'star_k': star_k(n, adj, k),
            'LP': math.ceil(lp(n, adj, k, False) - 1e-7), 'LPk': math.ceil(lp(n, adj, k, True) - 1e-7),
        }
        for s, v in vals.items():
            if v > o:
                viol.append((s, n, k, v, o, adj))
        top = max(vals.values())
        for s, v in vals.items():
            ratio[s] += v / o if o else 1.0
            eq[s] += v == o
        for s, v in vals.items():
            if v == top:
                wins[s] += 1
        cnt += 1
    print('graphs', cnt, 'violations', len(viol))
    for v in viol[:5]:
        print(v)
    print('best-bound share:', {s: round(w / cnt, 2) for s, w in wins.items()})
    print('bound == OPT count:', eq)
    print('mean bound/OPT:', {s: round(w / cnt, 2) for s, w in ratio.items()})

    # Ромб (K4 без ребра u1u2): звёзды v:{u1,u2} и w:{u1,u2} делят пару листьев, хотя общих рёбер у них нет.
    n = 4
    adj = [[0] * n for _ in range(n)]
    for a, b in [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1)]:
        adj[a][b] = adj[b][a] = 1
    print('diamond OPT(k=3) =', opt(n, adj, 3), '; sum over two edge-disjoint stars = 2')
    # K_{4,4}, k = 2: b1 против b2; паросочетание из 4 рёбер, k = 2.
    for name, edges, nn in [('K44', [(a, b) for a in range(4) for b in range(4, 8)], 8),
                            ('matching4', [(0, 1), (2, 3), (4, 5), (6, 7)], 8)]:
        adj = [[0] * nn for _ in range(nn)]
        for a, b in edges:
            adj[a][b] = adj[b][a] = 1
        m = len(edges)
        b2, b1u = subset_bounds(nn, adj, 2)
        print(name, 'k=2 OPT', opt(nn, adj, 2), 'b1', max(0, B(nn, 2) - m), 'b2', b2, 'b1U', b1u)
    # Звезда K_{1,5}: LP без k против оценки r − 1.
    nn = 6
    adj = [[0] * nn for _ in range(nn)]
    for u in range(1, nn):
        adj[0][u] = adj[u][0] = 1
    print('K15 OPT(k=6)', opt(nn, adj, 6), 'LP(no k)', round(lp(nn, adj, 6, False), 3), 'star r-1 =', nn - 2)


if __name__ == '__main__':
    main()
