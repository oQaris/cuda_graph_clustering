# Проверка bin/bounds: (1) на малых графах каждая оценка не больше OPT задачи CE≤k (полный перебор), оценки без k —
# не больше OPT без ограничения на k; (2) на средних графах детерминированные оценки совпадают с Python-реализацией
# docs/theory/packing_bounds.py (тривиальная, Ут.2, снятие вершин, ⌈t/Δ⌉, взвешенная), упаковки сравниваются по
# величине (порядок обхода соседей в Python задаёт множество, поэтому значения могут немного отличаться).
# Запуск: python docs/compare/check_bounds.py
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'docs', 'theory'))
from packing_bounds import mis_bound, p3_packing, peel_bound, star_packing, wedge_bounds  # noqa: E402
from lower_bounds import trivial  # noqa: E402

EXE = os.path.join(ROOT, 'bin', 'bounds.exe' if os.name == 'nt' else 'bounds')


def brute_opt(adj, k):
    n = len(adj)
    if n <= 1:
        return 0
    iu = np.triu_indices(n, 1)
    a = adj[iu]
    labs = np.array(list(itertools.product(range(k), repeat=n - 1)), dtype=np.int8)
    labs = np.hstack([np.zeros((len(labs), 1), np.int8), labs])
    same = labs[:, iu[0]] == labs[:, iu[1]]
    return int(np.where(same, 1 - a, a).sum(axis=1).min())


def write(adj, path):
    with open(path, 'w') as fh:
        fh.write(f'{len(adj)}\n' + ''.join(''.join(map(str, row)) + '\n' for row in adj))


def bounds(path, ks, free='on'):
    out = subprocess.run([EXE, '--graph', path, '--k', ','.join(map(str, ks)), '--free', free],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout)


def small(graphs, rng, tmp):
    checked = 0
    for gi in range(graphs):
        n = rng.randint(2, 9)
        p = rng.choice([0.2, 0.4, 0.6, 0.8])
        adj = np.zeros((n, n), int)
        for a, b in itertools.combinations(range(n), 2):
            adj[a, b] = adj[b, a] = rng.random() < p
        path = os.path.join(tmp, f's{gi}.txt')
        write(adj, path)
        ks = [k for k in range(2, 6) if k <= n] or [2]
        r = bounds(path, ks)
        auto = bounds(path, ks, 'auto')  # без --free on: звёзды с учётом k считаются всегда
        assert auto['k'] == r['k'] and auto['star_k'] == r['star_k'], (gi, r, auto)
        free = [r.get(x, 0) for x in ('p3', 'star', 't_over_delta', 'weighted')]
        if n <= 7:  # OPT без ограничения на k: перебор всех разбиений n^(n−1)
            opt_free = brute_opt(adj, n)
            assert max(free) <= opt_free, (gi, r, opt_free)
        for k in ks:
            opt = brute_opt(adj, k)
            kk = r['k'][str(k)]
            vals = [kk['trivial'], kk['mis'], kk['peel'], r['star_k'][str(k)]] + free
            assert max(vals) <= opt, (gi, k, r, opt)
            checked += 1
    return checked


def medium(rng, tmp):
    rows = []
    for gi, (n, p) in enumerate([(60, 0.1), (120, 0.3), (200, 0.5), (300, 0.05), (400, 0.2)]):
        adj = np.zeros((n, n), np.int8)
        for a, b in itertools.combinations(range(n), 2):
            adj[a, b] = adj[b, a] = rng.random() < p
        path = os.path.join(tmp, f'm{gi}.txt')
        write(adj, path)
        r = bounds(path, [2, 3, 5])
        csr = sp.csr_matrix(adj)
        m = int(adj.sum()) // 2
        for k in (2, 3, 5):
            kk = r['k'][str(k)]
            assert kk['trivial'] == max(0, trivial(n, m, k)), (n, p, k, kk)
            assert kk['mis'] == mis_bound(csr, k), (n, p, k, kk, mis_bound(csr, k))
            assert kk['peel'] == peel_bound(csr, k), (n, p, k, kk, peel_bound(csr, k))
        t_over, loc = wedge_bounds(csr, adj)
        assert r['t_over_delta'] == t_over and r['weighted'] == loc, (r, t_over, loc)
        p3_py, _ = p3_packing(csr)
        star_py, star_k_py, _ = star_packing(csr, 3)
        rows.append(f'n={n} p={p}: P3 {r["p3"]} (Python {p3_py}), звёзды {r["star"]} (Python {star_py}), '
                    f'звёзды k=3 {r["star_k"]["3"]} (Python {star_k_py})')
    return rows


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rng = random.Random(11)
    tmp = tempfile.mkdtemp()
    print(f'малые графы: проверено пар (граф, k) {small(400, rng, tmp)}, все оценки ≤ OPT')
    print('средние графы: тривиальная, Ут.2, снятие вершин, ⌈t/Δ⌉ и взвешенная совпали с Python')
    for row in medium(rng, tmp):
        print('  ' + row)


if __name__ == '__main__':
    main()
