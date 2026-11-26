# Сравнивает нижние оценки OPT задачи GC≤k из рукописи (2026-11-19) с известными из lower_bounds.py: тривиальной,
# Доната–Хоффмана, спектральной и LP. Новые: по подмножеству U (снятие вершин), по независимому множеству, дробная
# и жадная упаковки порождённых P3, упаковка звёзд без учёта k и с ним.
# Режимы: real (best_known.csv и real_graphs.json), pace (точные графы PACE 2021 без ограничения на k), pacek (они же
# при заданных k).
import csv
import heapq
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from lower_bounds import (GRAPHS, ROOT, donath_hoffman, fbar, gnp_matrix, laplacian_bottom, load_adj, relax,
                          spectral_dense, trivial)

LP_MAX_N = 250            # separate() держит массивы n³: дальше не хватает памяти
SPECTRAL_MAX_N = 3000     # плотная матрица J и eigh
DH_MAX_N = 4000           # плотный eigvalsh лапласиана
DENSE_MAX_N = 8000        # до этого размера A и A² держим плотными
WEDGE_BUDGET = 3e9        # предел Σ C(deg, 2) для дробной оценки
GREEDY_BUDGET = 3e7       # предел шагов жадных упаковок в чистом Python
LP_SECONDS = 300
PACE_DIR = os.path.join(ROOT, 'data', 'real', 'pace2021_exact')


def B(s, k):
    # Минимум Σ C(s_i, 2) по не более чем k кластерам; при k = None ограничения нет.
    if k is None or k >= s:
        return 0
    q, r = divmod(s, k)
    return (k - r) * q * (q - 1) // 2 + r * (q + 1) * q // 2


def peel_bound(adj, k):
    # max_U B_k(|U|) − e(U): снимаем вершину наибольшей степени в U, пока не кончатся вершины, берём лучшее.
    n, m = adj.shape[0], adj.nnz // 2
    deg = np.asarray(adj.sum(axis=1)).ravel().astype(np.int64)
    alive = np.ones(n, bool)
    heap = [(-int(d), v) for v, d in enumerate(deg)]
    heapq.heapify(heap)
    value = best = B(n, k) - m
    s = n
    ind, ptr = adj.indices, adj.indptr
    while heap:
        d, v = heapq.heappop(heap)
        if not alive[v] or -d != deg[v]:
            continue
        value += deg[v] - (B(s, k) - B(s - 1, k))
        s -= 1
        alive[v] = False
        for u in ind[ptr[v]:ptr[v + 1]]:
            if alive[u]:
                deg[u] -= 1
                heapq.heappush(heap, (-int(deg[u]), u))
        best = max(best, value)
    return best


def mis_bound(adj, k):
    # Ут.2: B_k(|S|) для жадного независимого множества (вершины по возрастанию степени).
    n = adj.shape[0]
    deg = np.diff(adj.indptr)
    blocked = np.zeros(n, bool)
    size = 0
    for v in np.argsort(deg, kind='stable'):
        if not blocked[v]:
            size += 1
            blocked[v] = True
            blocked[adj.indices[adj.indptr[v]:adj.indptr[v + 1]]] = True
    return B(size, k)


def wedge_bounds(adj, dense):
    # Ут.4 и её усиление. f(пара) считает порождённые P3 с этой парой; возвращает ⌈t/Δ⌉ и ⌈Σ 1/max f⌉ по парам цепи.
    n = adj.shape[0]
    deg = np.diff(adj.indptr).astype(np.int64)
    if np.sum(deg * (deg - 1) // 2) > WEDGE_BUDGET:
        return None
    if dense is not None:
        a = dense.astype(np.float32)
        common = (a @ a).astype(np.int64)
    else:
        common = (adj.astype(np.int64) @ adj.astype(np.int64)).tocsr()
    t, loc, delta = 0, 0.0, 0
    for b in range(n):
        nb = adj.indices[adj.indptr[b]:adj.indptr[b + 1]]
        d = len(nb)
        if d < 2:
            continue
        if dense is not None:
            sub = dense[np.ix_(nb, nb)].astype(bool)
            cnn = common[np.ix_(nb, nb)]
            cb = common[b, nb]
        else:
            sub = adj[nb][:, nb].toarray().astype(bool)
            cnn = common[nb][:, nb].toarray()
            cb = common[b][:, nb].toarray().ravel()
        fe = deg[b] + deg[nb] - 2 - 2 * cb  # цепи, где ребро b–a: третья вершина смежна ровно с одним концом
        mask = np.triu(~sub, 1)
        if not mask.any():
            continue
        mx = np.maximum(np.maximum(fe[:, None], fe[None, :]), cnn)[mask]
        t += int(mask.sum())
        loc += float(np.sum(1.0 / mx))
        delta = max(delta, int(mx.max()))
    if t == 0:
        return 0, 0
    return math.ceil(t / delta - 1e-9), math.ceil(loc - 1e-9)


class PairPacking:
    # Множества вершин с попарными пересечениями ≤ 1; member[v] хранит номера множеств с вершиной v.
    def __init__(self, n):
        self.member = [set() for _ in range(n)]
        self.count = 0

    def fits(self, blocked, u):
        return not (self.member[u] & blocked)

    def add(self, verts):
        for v in verts:
            self.member[v].add(self.count)
        self.count += 1


def p3_packing(adj):
    # Ут.3: жадно по центрам в порядке возрастания степени.
    n = adj.shape[0]
    deg = np.diff(adj.indptr)
    pack, steps, total = PairPacking(n), 0, 0
    nbr = [set(adj.indices[adj.indptr[v]:adj.indptr[v + 1]].tolist()) for v in range(n)]
    for b in np.argsort(deg, kind='stable'):
        nb = sorted(nbr[b], key=lambda u: deg[u])
        for i, a in enumerate(nb):
            for c in nb[i + 1:]:
                steps += 1
                if c in nbr[a]:
                    continue
                blocked = pack.member[b]
                if pack.fits(blocked, a) and pack.fits(blocked, c) and not (pack.member[a] & pack.member[c]):
                    pack.add((b, a, c))
                    total += 1
            if steps > GREEDY_BUDGET:
                return total, False
    return total, True


def star_value(r, k):
    # Ут.5 с учётом k: t листьев в кластере центра, остальные r − t делят не более k − 1 кластеров.
    def rest(s):
        if k is None:
            return 0
        if k == 1:
            return 0 if s == 0 else math.inf
        return B(s, k - 1)
    return min(r - t + t * (t - 1) // 2 + rest(r - t) for t in range(r + 1))


def star_packing(adj, k):
    # Ут.6: жадно от центров наибольшей степени; лист берём, если он несмежен с листьями и не делит пару.
    n = adj.shape[0]
    deg = np.diff(adj.indptr)
    nbr = [set(adj.indices[adj.indptr[v]:adj.indptr[v + 1]].tolist()) for v in range(n)]
    pack, steps, free_sum, k_sum = PairPacking(n), 0, 0, 0
    for v in np.argsort(-deg, kind='stable'):
        blocked = set(pack.member[v])
        leaves, near = [], set()
        for u in sorted(nbr[v], key=lambda w: deg[w]):
            steps += 1
            if u in near or not pack.fits(blocked, u):
                continue
            leaves.append(u)
            near |= nbr[u]
            blocked |= pack.member[u]
        if len(leaves) >= 2:
            pack.add([v] + leaves)
            free_sum += len(leaves) - 1
            k_sum += star_value(len(leaves), k)
        if steps > GREEDY_BUDGET:
            return free_sum, k_sum, False
    return free_sum, k_sum, True


def all_bounds(adj, k, dense=None, skip_free=False, lp_seconds=LP_SECONDS):
    # k = None означает cluster editing. skip_free: оценки без k не превзойдут тривиальную, все они ≤ OPT_CE ≤ m.
    n, m = adj.shape[0], adj.nnz // 2
    kk = n if k is None else k
    res = {'trivial': max(0, trivial(n, m, kk)) if k is not None else 0}
    t0 = time.time()
    if n <= DH_MAX_N and kk <= n:
        lams = laplacian_bottom(adj, kk)
        res['DH'] = donath_hoffman(lams, n, m, kk)
    if n <= SPECTRAL_MAX_N:
        a = dense if dense is not None else adj.toarray()
        res['spectral'] = spectral_dense(a.astype(float), kk, 0)
    if n <= LP_MAX_N:
        a = (dense if dense is not None else adj.toarray()).astype(np.int8)
        val, st, _, _, _ = relax(a, kk, time_limit=lp_seconds)
        res['LP'], res['LP_ok'] = val, st == 'ok'  # несошедшаяся LP тоже оценка: в ней меньше ограничений
    if k is not None:
        res['peel'] = peel_bound(adj, k)
        res['mis'] = mis_bound(adj, k)
    if not skip_free:
        wb = wedge_bounds(adj, dense if n <= DENSE_MAX_N else None)
        if wb is not None:
            res['t/D'], res['loc'] = wb
        res['p3'], done = p3_packing(adj)
        res['p3_done'] = done
        res['star'], res['star_k'], res['star_done'] = star_packing(adj, k)
    res['sec'] = round(time.time() - t0, 1)
    return res


EXISTING = ('trivial', 'DH', 'spectral', 'LP')
NEW = ('peel', 'mis', 't/D', 'loc', 'p3', 'star', 'star_k')


def best_of(res, names):
    vals = [(float(res[s]), s) for s in names if res.get(s) is not None]
    return max(vals) if vals else (-math.inf, '—')


def gnp_csr(n, seed):
    a = gnp_matrix(n, 0.33, seed)
    return sp.csr_matrix(a.astype(np.int8)), a


def mode_real():
    rows = []
    with open(os.path.join(ROOT, 'docs', 'data', 'best_known.csv'), encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            rows.append((r['graph'], int(r['k']), int(r['f_best'])))
    with open(os.path.join(ROOT, 'docs', 'data', 'real_graphs.json'), encoding='cp1251') as fh:
        for key, v in json.load(fh).items():
            if key.endswith('/gpu'):
                rows.append((key.split('/')[0], v['k'], v['f']))
    seen = set()
    cols = ' | '.join(EXISTING + NEW)
    print(f'граф | n | m | k | f | F̄ | {cols} | лучшая известная | лучшая новая | доля выигрыша ≥ (изв. → нов.) | с')
    for name, k, f in rows:
        if (name, k) in seen:
            continue
        seen.add((name, k))
        if name.startswith('gnp'):
            n0, seed = name[3:].split('_')
            adj, dense = gnp_csr(int(n0), int(seed))
        else:
            if not os.path.exists(os.path.join(GRAPHS, name + '.adj.npz')):
                continue
            adj, dense = load_adj(name).astype(np.int8).tocsr(), None
        n, m = adj.shape[0], adj.nnz // 2
        if n > 20000:
            continue
        res = all_bounds(adj, k, dense, skip_free=trivial(n, m, k) >= m)
        fb = fbar(n, m, k)
        be, bn = best_of(res, EXISTING), best_of(res, NEW)
        share = lambda lb: f'{(fb - f) / (fb - lb):.4f}' if lb < fb and lb > -math.inf else '—'
        vals = ' | '.join(cell(res, s) for s in EXISTING + NEW)
        print(f'{name} | {n} | {m} | {k} | {f} | {fb:.0f} | {vals} | {be[1]} | {bn[1]} | '
              f'{share(be[0])} → {share(max(be[0], bn[0]))} | {res["sec"]}', flush=True)


def fmt(v):
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.1f}'
    return str(v)


def cell(res, name):
    # «*»: LP не сошлась за лимит; «†»: жадная упаковка остановилась по бюджету шагов.
    mark = ''
    if name == 'LP' and res.get('LP_ok') is False:
        mark = '*'
    if (name == 'p3' and res.get('p3_done') is False) or (name.startswith('star') and res.get('star_done') is False):
        mark = '†'
    return fmt(res.get(name)) + mark


def read_gr(path):
    rows, cols, n = [], [], 0
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if not parts or parts[0] == 'c':
                continue
            if parts[0] == 'p':
                n = int(parts[2])
                continue
            u, v = int(parts[0]) - 1, int(parts[1]) - 1
            rows += [u, v]
            cols += [v, u]
    adj = sp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    adj.data[:] = 1
    return adj


PACE_NAMES = ('DH', 'spectral', 'LP', 't/D', 'loc', 'p3', 'star')


def pace_row(args):
    file, r, lp_seconds = args
    adj = read_gr(os.path.join(PACE_DIR, file))
    res = all_bounds(adj, None, adj.toarray() if adj.shape[0] <= DENSE_MAX_N else None, lp_seconds=lp_seconds)
    opt = int(r['opt'])
    be, bn = best_of(res, ('DH', 'spectral', 'LP')), best_of(res, ('t/D', 'loc', 'p3', 'star'))
    ratio = lambda lb: f'{lb / opt:.3f}' if opt and lb > -math.inf else '—'
    vals = ' | '.join(cell(res, s) for s in PACE_NAMES)
    return (f'{file} | {r["n"]} | {r["m"]} | {opt} | {r["clusters"]} | {vals} | {ratio(be[0])} ({be[1]}) | '
            f'{ratio(bn[0])} ({bn[1]}) | {res["sec"]}')


def mode_pace(opt_csv, workers, lp_seconds):
    # Для cluster editing тривиальная и оценки с k вырождаются, сравниваем оценки без k с точным оптимумом.
    from concurrent.futures import ProcessPoolExecutor
    with open(opt_csv, encoding='utf-8') as fh:
        opts = {r['file']: r for r in csv.DictReader(fh) if r['status'] == 'ok'}
    print('граф | n | m | OPT | кластеров | ' + ' | '.join(PACE_NAMES) +
          ' | лучшая известная/OPT | лучшая новая/OPT | с')
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(pace_row, [(f, opts[f], lp_seconds) for f in sorted(opts)]):
            print(line, flush=True)


def pace_upper(file, k, seconds):
    # Верхняя граница PBILS на GPU: граф подаём матрицей, чтобы не потерять изолированные вершины.
    import subprocess
    from lower_bounds import GPU, TMP
    adj = read_gr(os.path.join(PACE_DIR, file))
    path = os.path.join(TMP, file + '.txt')
    if not os.path.exists(path):
        os.makedirs(TMP, exist_ok=True)
        a = adj.toarray()
        with open(path, 'w') as fh:
            fh.write(f'{a.shape[0]}\n' + '\n'.join(''.join(map(str, row)) for row in a) + '\n')
    out = subprocess.run([GPU, '--graph', path, '--k', str(k), '--time-limit', str(seconds), '--iters', '100000000',
                          '--early-stop', '100000000'], capture_output=True, text=True).stdout
    return min(int(line.split('f=')[1].split()[0]) for line in out.splitlines() if line.startswith('run '))


def pacek_row(args):
    file, k, f, lp_seconds = args
    adj = read_gr(os.path.join(PACE_DIR, file))
    n, m = adj.shape[0], adj.nnz // 2
    res = all_bounds(adj, k, adj.toarray(), lp_seconds=lp_seconds)
    fb = fbar(n, m, k)
    be, bn = best_of(res, EXISTING), best_of(res, NEW)
    share = lambda lb: f'{(fb - f) / (fb - lb):.4f}' if -math.inf < lb < fb else '—'
    vals = ' | '.join(cell(res, s) for s in EXISTING + NEW)
    return (f'{file} | {n} | {m} | {k} | {f} | {fb:.0f} | {vals} | {be[1]} | {bn[1]} | '
            f'{share(be[0])} → {share(max(be[0], bn[0]))} | {res["sec"]}')


def mode_pacek(ks, workers, lp_seconds, ub_seconds):
    # Точные графы PACE при малом k: оценки с k и без против известных; f даёт PBILS за ub_seconds.
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(f for f in os.listdir(PACE_DIR) if f.endswith('.gr'))
    jobs = [(f, k, pace_upper(f, k, ub_seconds), lp_seconds) for f in files for k in ks]
    print(f'граф | n | m | k | f | F̄ | {" | ".join(EXISTING + NEW)} | лучшая известная | лучшая новая | '
          f'доля выигрыша ≥ (изв. → нов.) | с')
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(pacek_row, jobs):
            print(line, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'real':
        mode_real()
    elif sys.argv[1] == 'pace':
        mode_pace(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    elif sys.argv[1] == 'pacek':
        mode_pacek([int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
