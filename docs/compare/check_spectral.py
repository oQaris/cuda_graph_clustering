# Проверка docs/compare/spectral_bounds.py: (1) на малых графах (n ≤ 9, k = 2…4) оценка Доната и Хоффмана со сдвигами
# u = 0, u = d̄ − d и случайным u с Σu = 0 и оценка через матрицу знаков не больше OPT задачи CE≤k (полный перебор),
# а оценка с u = 0 не меньше B_k(n) − m; (2) жадный выбор размеров частей даёт минимум по всем размерам; (3) Ланцош и
# обращение со сдвигом дают те же значения, что и плотное разложение; (4) в docs/data/compare/spectral_bounds.jsonl
# число нулевых значений Ритца лапласиана равно числу компонент связности, а оценка с u = 0 не меньше B_k(n) − m;
# (5) с флагом --dense-gnp на G(n, p) с n > 4000 значения Ланцоша из этого файла совпадают с плотным разложением,
# с флагом --dense-planted — то же на зашумлённых кластерных графах. Флаги (5) тяжёлые: запускать на сервере.
#   python docs/compare/check_spectral.py [--dense-gnp] [--dense-planted]
import itertools
import os
import sys

import numpy as np
import scipy.sparse as sp

from check_bounds import brute_opt
from instances import RESULTS, instances
from run import load
from spectral_bounds import KINDS, dh_bound, dh_sizes, lower_values, sign_bound


def b_k(n, k):
    q, r = divmod(n, k)
    return r * (q + 1) * q // 2 + (k - r) * q * (q - 1) // 2


def small(graphs, rng):
    checked = tight = 0
    for _ in range(graphs):
        n = int(rng.integers(5, 10))
        a = np.triu(rng.random((n, n)) < rng.choice([0.2, 0.4, 0.6, 0.8]), 1).astype(np.float64)
        a += a.T
        m = int(a.sum()) // 2
        lam = {kind: lower_values(a, kind, 1 if kind == 'sign' else 4, 'dense')['lam'] for kind in KINDS}
        u = rng.normal(size=n) * 2
        lam_u = np.linalg.eigvalsh(np.diag(a.sum(axis=1) + u - u.mean()) - a)
        for k in (2, 3, 4):
            opt = brute_opt(a.astype(int), k)
            vals = [dh_bound(lam['lap'][:k], n, m, k), dh_bound(lam['shift'][:k], n, m, k),
                    dh_bound(lam_u[:k], n, m, k), sign_bound(lam['sign'][0], n, m, k)]
            assert max(vals) <= opt, (a, k, vals, opt)
            assert vals[0] >= b_k(n, k) - m, (a, k, vals)
            checked += 1
            tight += max(vals) == opt
    return checked, tight


def sizes_exhaustive(rng, trials):
    for _ in range(trials):
        n, k = int(rng.integers(1, 13)), int(rng.integers(2, 6))
        lams = sorted(rng.normal(size=k) * rng.choice([0.5, 3, 10]))
        best = min(sum(s * (s - 1) / 2 + s * x for s, x in zip(comp, lams))
                   for comp in itertools.product(range(n + 1), repeat=k) if sum(comp) == n)
        greedy = sum(s * (s - 1) / 2 + s * x for s, x in zip(dh_sizes(lams, n), lams))
        assert abs(best - greedy) < 1e-9, (n, lams, best, greedy)


def iterative(rng):
    # G(1500; 0,1) плотной матрицей — Ланцош; две компоненты по кольцу с хордами разреженной матрицей — обращение со
    # сдвигом для L (значения λ_2, λ_3 близки к нулю, как на графах дорог) и Ланцош для d̄I − A и J.
    rows = []
    n = 1500
    a = np.triu(rng.random((n, n)) < 0.1, 1).astype(np.float64)
    a += a.T
    blocks = []
    for size in (1400, 1100):
        ring = [(i, (i + 1) % size) for i in range(size)]
        chords = [tuple(rng.integers(0, size, 2)) for _ in range(size // 20)]
        e = np.array([(u, v) for u, v in ring + chords if u != v])
        blocks.append(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(size, size)))
    s = sp.block_diag(blocks)
    s = ((s + s.T) > 0).astype(np.float64).tocsr()
    for name, graph, lap_method in (('G(1500; 0,1)', a, 'lanczos'), ('два кольца с хордами', s, 'shift-invert')):
        for kind in KINDS:
            count = 1 if kind == 'sign' else 5
            fast = lower_values(graph, kind, count, lap_method if kind == 'lap' else 'lanczos')
            exact = lower_values(graph, kind, count, 'dense')
            diff = np.abs(np.array(fast['lam']) - exact['lam']).max()
            assert diff < 1e-6, (name, kind, fast, exact)
            rows.append(f'{name}, {kind}: наибольшее расхождение {diff:.1e}, наименьшие {np.round(exact["lam"], 6)}')
    return rows


def dense_gnp(prefix='gnp'):
    # Графы семейства prefix с n > DENSE_MAX_N, где значения искал Ланцош: нижние границы из spectral_bounds.jsonl
    # не больше собственных значений плотного разложения, и значения Ритца с ними совпадают. Матрица порядка 10 000
    # разлагается за минуты, поэтому проверка запускается флагом --dense-gnp или --dense-planted.
    from scipy.linalg import eigh
    from spectral_bounds import DENSE_MAX_N, adjacency, dense_matrix
    out = []
    for r in load(os.path.join(RESULTS, 'spectral_bounds.jsonl')):
        if not r['family'].startswith(prefix) or r['n'] <= DENSE_MAX_N:
            continue
        inst = next(i for i in instances() if i['name'] == r['instance'])
        a = adjacency(inst)
        for kind in KINDS:
            rec = r[kind]
            assert rec['status'] == 'ok' and rec['method'] == 'lanczos', (r['instance'], kind, rec['method'])
            count = len(rec['lam'])
            exact = eigh(dense_matrix(a, kind), eigvals_only=True, subset_by_index=[0, count - 1])
            if kind == 'lap':
                exact[:r['components']] = 0.0
            over = (np.array(rec['lam']) - exact).max()
            ritz = np.abs(np.array(rec['ritz']) - exact).max()
            assert over <= 1e-8, (r['instance'], kind, rec['lam'], exact)
            assert ritz <= 1e-6, (r['instance'], kind, rec['ritz'], exact)
            out.append(f'{r["instance"]}, {kind}: нижняя граница минус точное значение не больше {over:.1e}, '
                       f'расхождение значений Ритца {ritz:.1e}')
    return out


def data():
    rows = load(os.path.join(RESULTS, 'spectral_bounds.jsonl'))
    for r in rows:
        lap = r['lap']
        if lap['status'] == 'ok' and lap['method'] != 'components':
            zeros = sum(x < 1e-8 for x in lap['ritz'])
            assert zeros == r['components'], (r['instance'], lap['ritz'], r['components'])
        for k, b in r['k'].items():
            if b['dh_lap'] is not None:
                assert b['dh_lap'] >= b_k(r['n'], int(k)) - r['m'], (r['instance'], k, b)
    return len(rows)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rng = np.random.default_rng(5)
    checked, tight = small(400, rng)
    print(f'малые графы: проверено пар (граф, k) {checked}, все оценки ≤ OPT, в {tight} равны OPT')
    sizes_exhaustive(rng, 2000)
    print('жадный выбор размеров совпал с перебором всех размеров в 2000 случаях')
    for row in iterative(rng):
        print('  ' + row)
    print(f'spectral_bounds.jsonl: проверено графов {data()}')
    for flag, prefix in (('--dense-gnp', 'gnp'), ('--dense-planted', 'planted')):
        if flag in sys.argv:
            for row in dense_gnp(prefix):
                print('  ' + row)


if __name__ == '__main__':
    main()
