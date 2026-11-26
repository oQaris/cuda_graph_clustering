# Проверка bin/approx и bin/local_search на малых графах перебором. Эталоны по определениям: N≤k (все упорядоченные
# наборы попарно несмежных опорных длины 0..k−1 и K_n), N¹ₖ (процедура P(G, i) из ДАИО 2011), CSW, A1, A2 и A3
# (алгоритмы 3–5 и п. 3 из ПДМ 2019, № 45; спуск LS с тем же правилом ничьих: меньшая вершина, затем меньший кластер),
# OPT — полный перебор. Сверяет f обоих режимов подсчёта (битами и списками), загрузку списка рёбер, вложения
# f(N≤k) ≤ f(N¹ₖ), f(CSW) ≤ f(N¹₂), f(A1), f(A2) ≤ f(N¹₃), f(A3) ≤ f(A2) и гарантии 2k − 1, (3 − 6/n)^(k−1), 2, 6 и
# 6 − 12/n. Запуск: python docs/compare/check_approx.py [графов]
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EXT = '.exe' if os.name == 'nt' else ''
EXE = os.path.join(ROOT, 'bin', 'approx' + EXT)
LOCAL = os.path.join(ROOT, 'bin', 'local_search' + EXT)


def cost(adj, lab):
    same = lab[:, None] == lab[None, :]
    bad = np.where(same, 1 - adj, adj)
    np.fill_diagonal(bad, 0)
    return int(bad.sum()) // 2


def labels_from(adj, pivots):
    n = len(adj)
    rest = len(pivots)
    lab = np.full(n, rest)
    for j, v in enumerate(pivots):
        free = lab == rest
        lab[free & ((adj[v] == 1) | (np.arange(n) == v))] = j
    return lab


def nle_reference(adj, k):
    # Шаг 0: K_n; шаг 1: все упорядоченные наборы попарно несмежных вершин длины 1..k−1.
    n = len(adj)
    best = cost(adj, np.zeros(n, int))
    for t in range(1, k):
        for tup in itertools.permutations(range(n), t):
            if any(adj[a, b] for a, b in itertools.combinations(tup, 2)):
                continue
            best = min(best, cost(adj, labels_from(adj, tup)))
    return best


def iin_reference(adj, verts, i):
    # P(G, i) на G[verts]: возвращает разбиение verts (список кластеров) ближайшего найденного M-графа.
    verts = list(verts)
    sub = adj[np.ix_(verts, verts)]
    if len(verts) <= 2:  # шаг 1: M = G
        if len(verts) == 2 and sub[0, 1] == 0:
            return [[verts[0]], [verts[1]]]
        return [verts] if verts else []

    def local_cost(parts):
        lab = np.zeros(len(verts), int)
        pos = {v: q for q, v in enumerate(verts)}
        for c, part in enumerate(parts):
            for v in part:
                lab[pos[v]] = c
        return cost(sub, lab)

    best, arg = None, None
    for u in verts:
        v1 = [u] + [w for w in verts if w != u and adj[u, w]]
        rest = [w for w in verts if w not in v1]
        if i == 2:  # алгоритм N¹₂: u и соседи / несмежные с u
            parts = [v1, rest] if rest else [v1]
        elif not rest:  # шаг 3.1: V1 = V — полный граф
            parts = [v1]
        else:  # шаг 3.2
            parts = [v1] + iin_reference(adj, rest, i - 1)
        c = local_cost(parts)
        if best is None or c < best:
            best, arg = c, parts
    return arg


def iin_cost(adj, k):
    n = len(adj)
    parts = iin_reference(adj, range(n), k)
    assert len(parts) <= k
    lab = np.zeros(n, int)
    for c, part in enumerate(parts):
        lab[part] = c
    return cost(adj, lab)


def ls_reference(adj, lab, k):
    # LS_k: перенос одной вершины с наибольшим уменьшением ρ; при равенстве меньшая вершина, затем меньший кластер.
    lab = np.array(lab, int)
    while True:
        sizes = np.bincount(lab, minlength=k)
        best = (0, None, None)
        for v in range(len(adj)):
            a = lab[v]
            cnt = np.bincount(lab[adj[v] == 1], minlength=k)
            for b in range(k):
                gain = sizes[a] - sizes[b] - 1 + 2 * (cnt[b] - cnt[a])
                if b != a and gain > best[0]:
                    best = (gain, v, b)
        if best[1] is None:
            return lab
        lab[best[1]] = best[2]


def csw_reference(adj):
    # Алгоритм 3 (CSW): для каждой v старт M(N[v], V без N[v]), процедура LS, лучший результат.
    n = len(adj)
    best, arg = None, None
    for v in range(n):
        lab = np.where((adj[v] == 1) | (np.arange(n) == v), 0, 1)
        lab = ls_reference(adj, lab, 2)
        c = cost(adj, lab)
        if best is None or c < best:
            best, arg = c, lab
    return best, arg


def a1_reference(adj):
    # Алгоритм 4 (A1): V1 = N[w]; если V1 = V — K_n, иначе CSW на подграфе, порождённом V без V1.
    n = len(adj)
    if n <= 2:
        return 0
    best = None
    for w in range(n):
        v1 = (adj[w] == 1) | (np.arange(n) == w)
        if v1.all():
            c = cost(adj, np.zeros(n, int))
        else:
            rest = np.flatnonzero(~v1)
            _, sub = csw_reference(adj[np.ix_(rest, rest)])
            lab = np.zeros(n, int)
            lab[rest] = 1 + sub
            c = cost(adj, lab)
        best = c if best is None else min(best, c)
    return best


def a2_reference(adj):
    # Алгоритм 5 (A2): пары (u, v), u ≠ v; V1 = {u} ∪ (N(u) без v), V2 = {v} ∪ N_{G1}(v), V3 — остаток; и K_n.
    # При равном ρ берётся первый кандидат (K_n, затем пары по возрастанию), как в bin/approx.
    n = len(adj)
    best_lab = np.zeros(n, int)
    best = cost(adj, best_lab)
    for u, v in itertools.permutations(range(n), 2):
        lab = np.full(n, 2)
        lab[(adj[u] == 1) | (np.arange(n) == u)] = 0
        lab[v] = 1
        lab[(adj[v] == 1) & (lab == 2)] = 1
        c = cost(adj, lab)
        if c < best:
            best, best_lab = c, lab
    return best, best_lab


def brute_opt(adj, k):
    n = len(adj)
    iu = np.triu_indices(n, 1)
    a = adj[iu]
    labs = np.array(list(itertools.product(range(k), repeat=n - 1)), dtype=np.int8)
    labs = np.hstack([np.zeros((len(labs), 1), np.int8), labs])
    same = labs[:, iu[0]] == labs[:, iu[1]]
    return int(np.where(same, 1 - a, a).sum(axis=1).min())


def run(path, flag, k, algorithm, mode, extra=()):
    return run_cmd([EXE, '--algorithm', algorithm, '--k', str(k), flag, path, '--mode', mode, '--threads', '2', *extra])


def run_cmd(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout)


def check_local(gi, n, adj, mpath, epath, tmp, opt, iin):
    # CSW (k = 2), A1, A2 и A3 (k = 3) против эталонов; iin — f алгоритма N¹ₖ при этих k.
    if 2 in opt:
        ref = csw_reference(adj)[0]
        for flag, path in (('--graph', mpath), ('--edges', epath)):
            r = run_cmd([LOCAL, '--algorithm', 'csw', flag, path, '--threads', '3'])
            assert r['f'] == ref and r['status'] == 'ok', (gi, 'csw', flag, r, ref)
        assert ref <= iin[2], (gi, 'csw > N¹₂', ref, iin)
        assert ref <= 2 * opt[2], (gi, 'csw guarantee', ref, opt)
        yield 'csw', 2, ref
    if 3 in opt:
        a1 = a1_reference(adj)
        a2, a2_lab = a2_reference(adj)
        a3 = cost(adj, ls_reference(adj, a2_lab, 3))
        lab_path = os.path.join(tmp, f'g{gi}.a2.labels')
        for flag, path in (('--graph', mpath), ('--edges', epath)):
            r = run_cmd([LOCAL, '--algorithm', 'a1', flag, path, '--threads', '3'])
            assert r['f'] == a1 and r['status'] == 'ok', (gi, 'a1', flag, r, a1)
            for mode in ('bitset', 'lists'):
                r = run(path, flag, 3, 'a2', mode, ('--labels-out', lab_path))
                assert r['f'] == a2 and r['status'] == 'ok', (gi, 'a2', flag, mode, r, a2)
                with open(lab_path) as fh:
                    assert [int(x) for x in fh.read().split()] == list(a2_lab), (gi, 'a2 labels', flag, mode)
                r = run_cmd([LOCAL, '--algorithm', 'ls', '--k', '3', '--init', lab_path, flag, path])
                assert r['f'] == a3, (gi, 'a3', flag, mode, r, a3)
        assert a1 <= iin[3] and a2 <= iin[3] and a3 <= a2, (gi, a1, a2, a3, iin)
        assert a1 <= 6 * opt[3], (gi, 'a1 guarantee', a1, opt)
        if n >= 3:
            assert a2 <= (6 - 12 / n) * opt[3] + 1e-9, (gi, 'a2 guarantee', a2, opt)
        yield 'a1', 3, a1
        yield 'a2', 3, a2
        yield 'a3', 3, a3


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    graphs = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    rng = random.Random(7)
    tmp = tempfile.mkdtemp()
    checked = 0
    worst = {}
    for gi in range(graphs):
        n = rng.randint(1, 9)
        p = rng.choice([0.15, 0.3, 0.5, 0.7, 0.9])
        adj = np.zeros((n, n), int)
        for a, b in itertools.combinations(range(n), 2):
            adj[a, b] = adj[b, a] = rng.random() < p
        mpath = os.path.join(tmp, f'g{gi}.txt')
        with open(mpath, 'w') as fh:
            fh.write(f'{n}\n' + ''.join(''.join(map(str, row)) + '\n' for row in adj))
        # список рёбер со случайными номерами и петлями у всех вершин: ранги должны сохранить порядок и вершины
        ids = sorted(rng.sample(range(10 ** 6), n))
        epath = os.path.join(tmp, f'g{gi}.edges')
        with open(epath, 'w') as fh:
            fh.write('# test\n')
            lines = [f'{ids[v]} {ids[v]}' for v in range(n)]
            lines += [f'{ids[a]},{ids[b]}' for a, b in itertools.combinations(range(n), 2) if adj[a, b]]
            lines += [f'{ids[b]}\t{ids[a]}' for a, b in itertools.combinations(range(n), 2) if adj[a, b]]
            rng.shuffle(lines)
            fh.write('\n'.join(lines) + '\n')
        opts, iin_f = {}, {}
        for k in range(2, 6):
            if k > max(n, 2):
                continue
            opt = brute_opt(adj, k) if n >= 2 else 0
            ref = {'nle': nle_reference(adj, k), 'iin': iin_cost(adj, k)}
            got = {}
            for alg in ('nle', 'iin'):
                for flag, path in (('--graph', mpath), ('--edges', epath)):
                    for mode in ('bitset', 'lists'):
                        r = run(path, flag, k, alg, mode)
                        if r['f'] != ref[alg] or r['n'] != n or r['clusters'] > k:
                            raise AssertionError(f'graph {gi} n={n} k={k} {alg} {flag} {mode}: {r} vs ref {ref}')
                        got[alg] = r['f']
            assert got['nle'] <= got['iin'], (gi, k, got)
            opts[k], iin_f[k] = opt, got['iin']
            assert opt <= got['nle'], (gi, k, opt, got)
            if opt > 0:
                assert got['nle'] <= (2 * k - 1) * opt, (gi, k, opt, got)
                if n >= 3:
                    assert got['iin'] <= (3 - 6 / n) ** (k - 1) * opt + 1e-9, (gi, k, opt, got)
                for alg in got:
                    worst[(alg, k)] = max(worst.get((alg, k), 0), got[alg] / opt)
            checked += 1
        local_opt = {k: opts[k] for k in (2, 3) if k in opts and n >= k}
        for alg, k, f in check_local(gi, n, adj, mpath, epath, tmp, local_opt, iin_f):
            if opts[k] > 0:
                worst[(alg, k)] = max(worst.get((alg, k), 0), f / opts[k])
    print(f'проверено пар (граф, k): {checked}, расхождений нет')
    for (alg, k), r in sorted(worst.items()):
        print(f'  {alg} k={k}: наибольшее f/OPT = {r:.3f}')


if __name__ == '__main__':
    main()
