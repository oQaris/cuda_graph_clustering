# Спектральные нижние оценки задачи CE≤k: оценка Доната и Хоффмана со сдвигами u = 0 (лапласиан L) и u = d̄ − d
# (матрица d̄I − A) и оценка через матрицу знаков J = 11ᵀ − I − 2A. Пишет строку JSON на граф в
# docs/data/compare/spectral_bounds.jsonl и пропускает посчитанные графы, как run.py.
#   python docs/compare/spectral_bounds.py [--only …] [--family gnp|real] [--jobs 4] [--threads 2]
# Собственные значения каждой матрицы ищет дочерний процесс с лимитом времени и памяти:
#   python docs/compare/spectral_bounds.py worker <граф> <матрица> <число значений> <метод>
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from instances import RESULTS, instances
from run import append, dense_adjacency, load, read_edges, sizes

DENSE_MAX_N = 4000  # больше — Ланцош, для лапласиана разреженного графа — обращение со сдвигом
SIGMA = -1e-2       # сдвиг для лапласиана: L − σI положительно определена, ближайшие к σ значения — наименьшие
LIMIT = 300         # с на одну матрицу
MEM_CAP = 8 * 2 ** 30
TOL = 1e-6          # допуск при округлении вверх на ошибку плавающей точки
KINDS = ('lap', 'shift', 'sign')  # L, d̄I − A, J
LOW_PRIORITY = {'creationflags': subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == 'nt' else {}


# ---------- оценки ----------

def dh_sizes(lams, n):
    # Размеры частей, на которых достигается min Σ [C(s_i, 2) + s_i λ_i] при Σ s_i = n. Функция сепарабельна и
    # выпукла, поэтому каждая следующая вершина идёт в часть с наименьшей предельной ценой s_i + λ_i.
    sizes = [0] * len(lams)
    for _ in range(n):
        i = min(range(len(lams)), key=lambda j: sizes[j] + lams[j])
        sizes[i] += 1
    return sizes


def dh_bound(lams, n, m, k):
    # Оценка Доната и Хоффмана: lams — нижние границы λ_1 ≤ … ≤ λ_k матрицы L + Diag(u) при Σu = 0.
    lams = sorted(lams)[:k]
    sizes = dh_sizes(lams, n)
    pairs = sum(s * (s - 1) // 2 for s in sizes)
    return pairs - m + math.ceil(sum(s * x for s, x in zip(sizes, lams)) - TOL)


def sign_bound(lam, n, m, k):
    # F̄ + (k − 1)/(2k)·n·λ_min(J), где F̄ = (C(n, 2) + (k − 2)m)/k; целая часть F̄ считается точно.
    q, r = divmod(n * (n - 1) // 2 + (k - 2) * m, k)
    return q + math.ceil(r / k + (k - 1) * n * lam / (2 * k) - TOL)


# ---------- собственные значения ----------

def adjacency(inst):
    # Плотная матрица для G(n, p), CSR для графов реальных систем (рёбра — как в run.py).
    if inst['flag'] == '--graph':
        return dense_adjacency(inst).astype(np.float64)
    import scipy.sparse as sp
    n, edges = read_edges(inst['path'])
    e = np.array(edges, dtype=np.int64).reshape(-1, 2)
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return ((a + a.T) > 0).astype(np.float64).tocsr()


def matvec(a, kind):
    deg = np.asarray(a.sum(axis=1)).ravel()
    if kind == 'lap':
        return lambda x: deg * x - a @ x
    if kind == 'shift':
        dbar = deg.mean()
        return lambda x: dbar * x - a @ x
    return lambda x: x.sum() - x - 2.0 * (a @ x)


def dense_matrix(a, kind):
    a = a.toarray() if hasattr(a, 'toarray') else a
    if kind == 'lap':
        return np.diag(a.sum(axis=1)) - a
    if kind == 'shift':
        return np.diag(np.full(len(a), a.sum() / len(a))) - a
    j = 1.0 - 2.0 * a
    np.fill_diagonal(j, 0.0)
    return j


def eigen(a, kind, count, method):
    # count наименьших значений Ритца θ и нормы невязок ‖Mx − θx‖ при ‖x‖ = 1: на расстоянии не больше невязки от θ
    # лежит собственное значение M, поэтому θ − ‖Mx − θx‖ — его нижняя граница.
    from scipy.linalg import eigh
    from scipy.sparse.linalg import LinearOperator, eigsh
    n = a.shape[0]
    mv = matvec(a, kind)
    if method == 'dense':
        vals, vecs = eigh(dense_matrix(a, kind), subset_by_index=[0, count - 1])
    elif method == 'shift-invert':
        import scipy.sparse as sp
        lap = (sp.diags(np.asarray(a.sum(axis=1)).ravel()) - a).tocsc()
        vals, vecs = eigsh(lap, k=count, sigma=SIGMA, which='LM', tol=1e-12)
    else:
        op = LinearOperator((n, n), matvec=mv, dtype=np.float64)
        vals, vecs = eigsh(op, k=count, which='SA', tol=1e-10, ncv=max(4 * count, 40), maxiter=20000)
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    vecs = vecs / np.linalg.norm(vecs, axis=0)
    res = np.array([np.linalg.norm(mv(vecs[:, i]) - vals[i] * vecs[:, i]) for i in range(count)])
    return vals, res


def components(a):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    return int(connected_components(csr_matrix(a > 0), directed=False)[0])


def lower_values(a, kind, count, method):
    # Нижние границы count наименьших собственных значений матрицы. Кратность нуля у L равна числу компонент
    # связности c: при c ≥ count значения не ищутся, иначе первые c равны нулю, остальные не меньше нуля.
    out = {'method': method}
    if kind == 'lap':
        out['components'] = c = components(a)
        if c >= count:
            return dict(out, method='components', lam=[0.0] * count)
    vals, res = eigen(a, kind, count, method)
    lam = vals - res
    if kind == 'lap':
        lam = np.maximum(lam, 0.0)
        lam[:c] = 0.0
    return dict(out, lam=lam.tolist(), ritz=vals.tolist(), res=res.tolist())


def worker(name, kind, count, method):
    from scipy.sparse.linalg import ArpackNoConvergence
    inst = next(i for i in instances() if i['name'] == name)
    t0 = time.time()
    a = adjacency(inst)
    out = {'n': a.shape[0], 'm': int(round(a.sum())) // 2, 'load_seconds': time.time() - t0}
    t0 = time.time()
    try:
        out.update(lower_values(a, kind, count, method), status='ok')
    except ArpackNoConvergence:
        out.update(method=method, status='noconv')
    out['seconds'] = time.time() - t0
    print(json.dumps(out))


# ---------- прогон ----------

def run_child(cmd, threads, limit):
    # Дочерний процесс с пониженным приоритетом; снимается по лимиту времени и, если есть psutil, памяти.
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, **LOW_PRIORITY)
    try:
        import psutil
        watch = psutil.Process(proc.pid)
    except ImportError:
        watch = None
    peak = 0
    while proc.poll() is None:
        try:
            peak = max(peak, watch.memory_info().rss) if watch else 0
        except Exception:  # noqa: BLE001 — процесс уже завершился
            pass
        status = 'timeout' if time.time() - t0 > limit else 'memory' if peak > MEM_CAP else None
        if status:
            proc.kill()
            proc.communicate()
            return {'status': status, 'wall_seconds': time.time() - t0, 'peak_gb': peak / 2 ** 30}
        time.sleep(0.2)
    out, err = proc.communicate()
    if proc.returncode != 0:
        return {'status': 'error', 'error': err.strip()[-500:], 'wall_seconds': time.time() - t0}
    return dict(json.loads(out.strip().splitlines()[-1]), wall_seconds=time.time() - t0, peak_gb=peak / 2 ** 30)


def method_for(n, dense_graph, kind):
    if n <= DENSE_MAX_N:
        return 'dense'
    return 'shift-invert' if kind == 'lap' and not dense_graph else 'lanczos'


def solve(inst, n, args):
    kmax = max(inst['ks'])
    rec = {'instance': inst['name'], 'family': inst['family'], 'n': n, 'ks': list(inst['ks'])}
    for kind in KINDS:
        count = 1 if kind == 'sign' else kmax
        method = method_for(n, inst['flag'] == '--graph', kind)
        cmd = [sys.executable, os.path.abspath(__file__), 'worker', inst['name'], kind, str(count), method]
        rec[kind] = run_child(cmd, args.threads, args.limit)
    shape = {(r['n'], r['m']) for r in (rec[kind] for kind in KINDS) if 'm' in r}
    assert len(shape) <= 1 and all(nn == n for nn, _ in shape), (inst['name'], shape)
    rec['m'] = m = next(iter(shape))[1] if shape else None
    rec['components'] = rec['lap'].get('components')
    lam = {kind: rec[kind]['lam'] if rec[kind]['status'] == 'ok' else None for kind in KINDS}
    rec['k'] = {}
    for k in inst['ks']:
        dh = {kind: dh_bound(lam[kind][:k], n, m, k) if lam[kind] else None for kind in ('lap', 'shift')}
        known = [v for v in dh.values() if v is not None]
        rec['k'][str(k)] = {'dh_lap': dh['lap'], 'dh_shift': dh['shift'], 'dh': max(known) if known else None,
                            'sign': sign_bound(lam['sign'][0], n, m, k) if lam['sign'] else None}
    return rec


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--family', default='', help='префикс семейства: gnp или real')
    ap.add_argument('--jobs', type=int, default=4, help='графов одновременно')
    ap.add_argument('--threads', type=int, default=2, help='потоков BLAS на дочерний процесс')
    ap.add_argument('--limit', type=float, default=LIMIT, help='с на одну матрицу')
    args = ap.parse_args()
    path = os.path.join(RESULTS, 'spectral_bounds.jsonl')
    done = {r['instance'] for r in load(path)}
    expected = {b['instance']: (b['n'], b['m']) for b in load(os.path.join(RESULTS, 'bounds.jsonl'))}
    only = set(args.only.split(',')) if args.only else None
    size = sizes()
    todo = [i for i in instances() if i['name'] not in done and (only is None or i['name'] in only)
            and i['family'].startswith(args.family)]
    lock = threading.Lock()

    def job(inst):
        rec = solve(inst, size(inst), args)
        if rec['m'] is not None and inst['name'] in expected:
            assert (rec['n'], rec['m']) == expected[inst['name']], (inst['name'], rec['n'], rec['m'])
        with lock:
            append(path, rec)

    with ThreadPoolExecutor(args.jobs) as pool:
        for future in [pool.submit(job, inst) for inst in todo]:
            future.result()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        main()
