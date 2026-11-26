# Нижние оценки OPT задачи GC≤k против рекордов PBILS: тривиальная (ровные размеры), Донат–Хоффман по спектру
# лапласиана, спектральная по J = 1 − 2A для плотных графов, LP-релаксация с ленивыми треугольниками и точный MIP
# (HiGHS из scipy) на малых графах. Режимы: table (CSV и JSON рекордов), dh, dense, lp.
import csv
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigvalsh
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse.linalg import eigsh

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GPU = os.path.join(ROOT, 'bin', 'cc_gpu')
GRAPHS = os.path.join(ROOT, 'data', 'real', 'graphs')
TMP = os.environ.get('LB_TMP', os.path.join(ROOT, 'data', 'lb_tmp'))
PARISI = 0.7632  # энергия основного состояния SK на спин, ветвь T = 0


def fbar(n, m, k):
    # Среднее f случайной разметки: C(n,2)/k + m(1 − 2/k).
    return n * (n - 1) / 2 / k + m * (1 - 2 / k)


def trivial(n, m, k):
    # f = Σ C(n_j,2) − m + 2·cut ≥ min Σ C(n_j,2) − m; минимум суммы — при максимально ровных целых размерах.
    q, r = divmod(n, k)
    return r * (q + 1) * q // 2 + (k - r) * q * (q - 1) // 2 - m


def donath_hoffman(lams, n, m, k):
    # 2·cut ≥ Σ m_i λ_i(L) при размерах m_1 ≥ … ≥ m_k и λ по возрастанию; минимум Σ [C(m_i,2) + m_i λ_i] по целым
    # размерам — жадно по предельной цене m_i + λ_i (сумма выпуклых функций).
    sizes = np.zeros(k)
    lams = np.sort(np.asarray(lams[:k], dtype=float))
    for _ in range(n):
        i = int(np.argmin(sizes + lams))
        sizes[i] += 1
    return float(np.sum(sizes * (sizes - 1) / 2 + sizes * lams)) - m


def laplacian_bottom(adj, k):
    n = adj.shape[0]
    deg = np.asarray(adj.sum(axis=1)).ravel()
    lap = sp.diags(deg) - adj
    if n <= 4000:
        return eigvalsh(lap.toarray(), subset_by_index=[0, k - 1])
    vals = eigsh(lap.tocsc().astype(float), k=k, sigma=-1e-2, which='LM', return_eigenvectors=False)
    return np.sort(vals)


def load_adj(name):
    adj = sp.load_npz(os.path.join(GRAPHS, name + '.adj.npz')).astype(float)
    adj = ((adj + adj.T) > 0).astype(float)
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj.tocsr()


def gnp_matrix(n, p, seed):
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, f'gnp{n}_{p}_{seed}.txt')
    if not os.path.exists(path):
        subprocess.run([GPU, '--n', str(n), '--density', str(p), '--graph-seed', str(seed), '--save-graph', path,
                        '--k', '2', '--iters', '1'], check=True, capture_output=True)
    with open(path) as fh:
        size = int(fh.readline())
        rows = [np.frombuffer(fh.readline().strip().encode(), dtype=np.uint8) - 48 for _ in range(size)]
    return np.array(rows, dtype=np.int8)


def spectral_dense(a, k, steps=0):
    # f = F̄ + (k−1)/(2k)·⟨J, Y⟩, Y — матрица Грама симплексных векторов (Y ⪰ 0, diag Y = 1). Для любого u:
    # ⟨J, Y⟩ ≥ Σu + n·λ_min(J − Diag u); steps шагов субградиента по u подтягивают к SDP с ограничением на диагональ.
    n = len(a)
    jm = 1.0 - 2.0 * a
    np.fill_diagonal(jm, 0.0)
    u = np.zeros(n)
    best = -np.inf
    for t in range(steps + 1):
        lam, vec = np.linalg.eigh(jm - np.diag(u)) if n <= 1500 else (None, None)
        if lam is None:
            val, v = eigsh(jm - np.diag(u), k=1, which='SA')
            lam0, phi = val[0], v[:, 0]
        else:
            lam0, phi = lam[0], vec[:, 0]
        best = max(best, u.sum() + n * lam0)
        if t < steps:
            u += 2.0 / np.sqrt(t + 1) * (1 - n * phi ** 2)
    m = int(a.sum()) // 2
    return fbar(n, m, k) + (k - 1) / (2 * k) * best


# ---------- LP и MIP: x_uv = 1, если u и v в разных кластерах ----------

def separate(xm, k, tol, cap):
    n = len(xm)
    rows = []
    # треугольник: x_uw ≤ x_uv + x_vw
    viol = xm[:, :, None] - xm[:, None, :] - xm.T[None, :, :]
    idx = np.arange(n)
    viol[idx, idx, :] = -1
    viol[idx, :, idx] = -1
    viol[:, idx, idx] = -1
    u, w, v = np.nonzero(np.triu(np.ones((n, n), bool), 1)[:, :, None] & (viol > tol))
    order = np.argsort(-viol[u, w, v])[:cap]
    rows += [('tri', u[i], w[i], v[i]) for i in order]
    if k == 2:
        s = xm[:, :, None] + xm[:, None, :] + xm.T[None, :, :] - 2
        u, v, w = np.nonzero(s > tol)
        keep = (u < v) & (v < w)
        u, v, w = u[keep], v[keep], w[keep]
        order = np.argsort(-s[u, v, w])[:cap]
        rows += [('cut', u[i], v[i], w[i]) for i in order]
    elif k < n:
        # (k+1)-клики: Σ x по парам ≤ C(k+1,2) − 1; жадный поиск от каждой вершины
        found = set()
        for seed in range(n):
            q = [seed]
            score = xm[seed].copy()
            score[seed] = -np.inf
            while len(q) < k + 1:
                w = int(np.argmax(score))
                q.append(w)
                score += xm[w]
                score[q] = -np.inf
            tot = sum(xm[a, b] for a, b in itertools.combinations(q, 2))
            key = tuple(sorted(q))
            if tot > (k + 1) * k / 2 - 1 + tol and key not in found:
                found.add(key)
                rows.append(('clq',) + key)
    return rows


def build(rows, pid, k):
    data, ri, ci, rhs = [], [], [], []
    for r, row in enumerate(rows):
        kind = row[0]
        if kind == 'tri':
            _, u, w, v = row
            cols, coef, b = [pid[u, w], pid[u, v], pid[v, w]], [1, -1, -1], 0
        elif kind == 'cut':
            _, u, v, w = row
            cols, coef, b = [pid[u, v], pid[v, w], pid[u, w]], [1, 1, 1], 2
        else:
            q = row[1:]
            cols = [pid[a, b] for a, b in itertools.combinations(q, 2)]
            coef, b = [1] * len(cols), len(q) * (len(q) - 1) / 2 - 1
        ri += [r] * len(cols)
        ci += cols
        data += coef
        rhs.append(b)
    return sp.csr_matrix((data, (ri, ci)), shape=(len(rows), pid.max() + 1)), np.array(rhs, float)


def relax(a, k, mip=False, rounds=300, cap=4000, time_limit=600, verbose=False):
    # Ленивый цикл: решаем, ищем нарушенные треугольники и неравенства «≤ k», добавляем, повторяем. Без mip —
    # LP-релаксация (корневая оценка MIP до отсечений солвера), с mip — точный оптимум или двойственная граница.
    n = len(a)
    iu = np.triu_indices(n, 1)
    pid = np.zeros((n, n), dtype=np.int64)
    pid[iu] = np.arange(len(iu[0]))
    pid = pid + pid.T
    edge = a[iu] == 1
    c = np.where(edge, 1.0, -1.0)
    const = int((~edge).sum())
    rows, seen = [], set()
    t0 = time.time()
    status, bound = 'ok', None
    for rnd in range(rounds):
        if rows:
            amat, b = build(rows, pid, k)
            if mip:
                left = max(1.0, time_limit - (time.time() - t0))
                res = milp(c, constraints=LinearConstraint(amat, -np.inf, b), integrality=np.ones(len(c)),
                           bounds=Bounds(0, 1), options={'time_limit': left, 'disp': False})
                bound = const + getattr(res, 'mip_dual_bound', np.nan)
                if res.x is None or res.status != 0:
                    status = 'time'
                    break
            else:
                res = linprog(c, A_ub=amat, b_ub=b, bounds=(0, 1), method='highs')
            x = res.x
        else:
            x = (~edge).astype(float)
        xm = np.zeros((n, n))
        xm[iu] = x
        xm = xm + xm.T
        new = [r for r in separate(xm, k, 0.5 if mip else 1e-7, cap) if r not in seen]
        if verbose:
            print(f'  round {rnd}: rows {len(rows)}, value {const + c @ x:.3f}, new {len(new)}', flush=True)
        if not new:
            break
        seen.update(new)
        rows += new
        if time.time() - t0 > time_limit:
            status = 'time'
            break
    value = const + float(c @ x)
    return value, status, bound, len(rows), time.time() - t0


def pbils_f(args, k, seconds=5.0):
    out = subprocess.run([GPU] + args + ['--k', str(k), '--time-limit', str(seconds), '--iters', '100000000',
                                         '--early-stop', '100000000', '--runs', '3'],
                         capture_output=True, text=True).stdout
    return min(int(line.split('f=')[1].split()[0]) for line in out.splitlines() if line.startswith('run '))


# ---------- режимы ----------

def mode_table():
    print('инстанс | n | m | k | f_best | F̄ | тривиальная | f/LB | доля выигрыша ≥')
    with open(os.path.join(ROOT, 'docs', 'data', 'best_known.csv'), encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            n, m, k, f = int(row['n']), int(row['m']), int(row['k']), int(row['f_best'])
            report(row['graph'], n, m, k, f)
    with open(os.path.join(ROOT, 'docs', 'data', 'real_graphs.json'), encoding='cp1251') as fh:
        res = json.load(fh)
    for key, v in res.items():
        if key.endswith('/gpu'):
            report(key.rsplit('/', 1)[0], v['n'], v['m'], v['k'], v['f'])


def report(name, n, m, k, f, lb=None):
    fb = fbar(n, m, k)
    lb = trivial(n, m, k) if lb is None else lb
    share = (fb - f) / (fb - lb) if fb > lb else float('nan')
    print(f'{name} | {n} | {m} | {k} | {f} | {fb:.0f} | {lb:.0f} | {f / lb:.5f} | {share:.3f}', flush=True)


def mode_dh(names):
    with open(os.path.join(ROOT, 'docs', 'data', 'best_known.csv'), encoding='utf-8') as fh:
        best = {(r['graph'], int(r['k'])): int(r['f_best']) for r in csv.DictReader(fh)}
    with open(os.path.join(ROOT, 'docs', 'data', 'real_graphs.json'), encoding='cp1251') as fh:
        for key, v in json.load(fh).items():
            g, kk, b = key.split('/')
            if b == 'gpu':
                best.setdefault((g, int(kk[2:])), v['f'])
    print('граф | n | m | k | f_best | тривиальная | Д–Х | λ_2..λ_k | доля выигрыша ≥ (тривиальная → Д–Х)')
    for name in names:
        adj = load_adj(name)
        n, m = adj.shape[0], int(adj.nnz // 2)
        for (g, k), f in sorted(best.items()):
            if g != name:
                continue
            lams = laplacian_bottom(adj, k)
            tr, dhv = trivial(n, m, k), donath_hoffman(lams, n, m, k)
            fb = fbar(n, m, k)
            print(f'{name} | {n} | {m} | {k} | {f} | {tr} | {dhv:.1f} | {np.round(lams[1:], 4).tolist()} | '
                  f'{(fb - f) / (fb - tr):.4f} → {(fb - f) / (fb - dhv):.4f}', flush=True)


def mode_dense(steps):
    print('инстанс | n | m | k | f_best | F̄ | спектральная LB | f/LB | доля выигрыша ≥ | выигрыш / Паризи (k=2)')
    with open(os.path.join(ROOT, 'docs', 'data', 'best_known.csv'), encoding='utf-8') as fh:
        rows = [r for r in csv.DictReader(fh) if r['graph'].startswith('gnp')]
    cache = {}
    for r in rows:
        n, k, f = int(r['n']), int(r['k']), int(r['f_best'])
        seed = int(r['graph'].split('_')[1])
        if (n, seed) not in cache:
            cache[(n, seed)] = gnp_matrix(n, 0.33, seed)
        a = cache[(n, seed)]
        m = int(a.sum()) // 2
        lb = spectral_dense(a.astype(float), k, steps)
        fb = fbar(n, m, k)
        p = m / (n * (n - 1) / 2)
        parisi = ''
        if k == 2:
            gain = 0.25 * (2 * PARISI * 2 * np.sqrt(p * (1 - p)) * n ** 1.5 + (1 - 2 * p) * n)
            parisi = f'{(fb - f) / gain:.4f}'
        print(f'{r["graph"]} | {n} | {m} | {k} | {f} | {fb:.0f} | {lb:.0f} | {f / lb:.4f} | '
              f'{(fb - f) / (fb - lb):.4f} | {parisi}', flush=True)


def mode_lp(specs, time_limit):
    # spec: имя графа или gnp:n:p:seed, затем k и флаг mip
    print('граф | n | m | k | f PBILS | F̄ | тривиальная | LP (строк) | MIP | доля выигрыша ≥ (тривиальная → LP)')
    for spec in specs:
        name, k, do_mip = spec.split(',')
        k, do_mip = int(k), do_mip == 'mip'
        if name.startswith('gnp:'):
            _, n, p, seed = name.split(':')
            a = gnp_matrix(int(n), float(p), int(seed)).astype(np.int8)
            args = ['--n', n, '--density', p, '--graph-seed', seed]
        else:
            a = load_adj(name).toarray().astype(np.int8)
            args = ['--edges', os.path.join(GRAPHS, name + '.edges')]
        n, m = len(a), int(a.sum()) // 2
        f = pbils_f(args, k)
        lpv, st, _, nrows, sec = relax(a, k, time_limit=time_limit)
        mip_txt = '—'
        if do_mip:
            opt, mst, bound, mrows, msec = relax(a, k, mip=True, time_limit=time_limit)
            mip_txt = (f'OPT = {opt:.0f} ({msec:.0f} с)' if mst == 'ok'
                       else f'не решён за {msec:.0f} с, граница {bound:.1f}')
        fb, tr = fbar(n, m, k), trivial(n, m, k)
        print(f'{name} | {n} | {m} | {k} | {f} | {fb:.0f} | {tr} | {lpv:.1f} ({nrows}, {st}, {sec:.0f} с) | '
              f'{mip_txt} | {(fb - f) / (fb - tr):.3f} → {(fb - f) / (fb - lpv):.3f}', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'table':
        mode_table()
    elif mode == 'dh':
        mode_dh(sys.argv[2:])
    elif mode == 'dense':
        mode_dense(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    elif mode == 'lp':
        mode_lp(sys.argv[3:], float(sys.argv[2]))
