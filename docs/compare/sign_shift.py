# Оценка через матрицу знаков со сдвигом диагонали. Для z ∈ R^n и решения M не более чем с k кластерами матрица
# Y = (kχ − 11ᵀ)/(k − 1) неотрицательно определена и Y_vv = 1, поэтому tr(JY) ≥ g(z) = n·λ₁(J + Diag z) − Σz и
# OPT ≥ f_rand + (k − 1)/(2k)·g(z); при z = 0 это оценка через матрицу знаков (spectral_bounds.py). g не зависит от k.
# Наибольшее g(z) равно оптимуму SDP min tr(JY), diag Y = 1, Y ⪰ 0. Её решение ищется методом Бёрера–Монтейро
# (Y = VVᵀ, строки V единичные), двойственные переменные z_i = −⟨(JV)_i, V_i⟩. λ₁ для g(z) находится разложением
# плотной матрицы или методом Ланцоша (ARPACK, если он не сходится, — LOBPCG) с вычитанием невязки, как в
# spectral_bounds.py; что меньшее собственное значение не пропущено, проверяет check_sign_shift.py по инерции
# X − σI. Пишет строку JSON на граф в docs/data/compare/sign_shift.jsonl, z и V — в
# data/compare/sign_shift_z/<граф>.npy и <граф>.v.npy; посчитанные графы пропускает (--retry — пересчитать графы без
# статуса ok, --redo — заданные графы, --warm — начать БМ с сохранённого V).
#   python docs/compare/sign_shift.py [--only …] [--family …] [--cores 1-9] [--threads 1] [--limit 7200] [--warm]
# Один граф считает дочерний процесс:
#   python docs/compare/sign_shift.py worker <граф> [--bm-limit 2400] [--warm]
import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from instances import RESULTS, ROOT, instances
from run import append, load, sizes
from spectral_bounds import DENSE_MAX_N, adjacency, sign_bound

Z_DIR = os.path.join(ROOT, 'data', 'compare', 'sign_shift_z')
RANK_START = 8      # начальный ранг V в методе Бёрера–Монтейро; для плотной матрицы смежности — RANK_START_DENSE:
RANK_START_DENSE = 32  # время произведения AV там определяется чтением A и почти не зависит от ранга
RANK_DENSE_N = 5000  # плотный граф больше — сразу RANK_MAX: у G(10⁴; 0,1) решение ранга 32 полного ранга
RANK_MAX = 64       # ранг V не выше RANK_MAX и ⌈√(2n)⌉ + 1
RANK_TOL = 1e-3     # сингулярные значения V меньше RANK_TOL·σ₁ считаются нулевыми
RANK_PAD = 0.1      # масштаб случайных столбцов, добавляемых при росте ранга
BM_LIMIT = 2400     # с на метод Бёрера–Монтейро
LIMIT = 7200        # с на граф
LBFGS_MEMORY = 10   # пар (s, y) в L-BFGS
STALL_ITERS = 100   # остановка L-BFGS, когда за STALL_ITERS итераций значение убыло не больше чем на
STALL_ABS = 1e-6    # max(STALL_ABS, STALL_REL·|f|)
STALL_REL = 1e-12
GTOL = 1e-9         # остановка, когда max_i ‖(JV)_i − μ_i V_i‖ ≤ GTOL·max(1, max_i |μ_i|)
EIG_COUNT = 8       # наименьших значений Ритца; у оптимального z нижний край спектра кратный
EIG_COUNT_MAX = 64  # Ланцош берёт больше значений, пока наибольшее не отойдёт от наименьшего на CLUSTER
CLUSTER = 1e-3
# попытки ARPACK: допуск, размер подпространства, с на попытку
ARPACK_TRIES = ((1e-10, 64, 120), (1e-8, 160, 300), (1e-6, 160, 300), (1e-4, 160, 600))
BLOCK_RES = 1e-4    # невязка векторов Ритца на span(V), которые отделяются от остального спектра
BLOCK_LOSS = 1e-8   # блок расширяется векторами Ритца дополнения, пока потеря min(a, d) − λ больше BLOCK_LOSS,
BLOCK_STEPS = 3     # но не больше BLOCK_STEPS раз
LOBPCG_EXTRA = 8    # LOBPCG, если ARPACK не сошёлся: случайных столбцов к V в начальном блоке, допуск и итераций
LOBPCG_TOL = 1e-9
LOBPCG_MAXITER = 500
LOBPCG_RES = 1e-6   # LOBPCG перезапускается из найденных векторов, пока невязка пары, на которой достигается
LOBPCG_RESTARTS = 2  # граница, больше LOBPCG_RES, но не больше LOBPCG_RESTARTS раз


# ---------- метод Бёрера–Монтейро ----------

def times_j(a, x):
    # Jx = 1(1ᵀx) − x − 2Ax для вектора или матрицы x
    return x.sum(axis=0) - x - 2.0 * (a @ x)


def objective(a, w):
    # f = tr(VᵀJV) при V = W/‖W_i‖, градиент по W, max_i ‖(JV)_i − μ_i V_i‖ и μ_i = ⟨(JV)_i, V_i⟩; без лишних
    # временных массивов: на больших графах время итерации определяется проходами по памяти
    norm = np.sqrt(np.einsum('ij,ij->i', w, w))
    v = w / norm[:, None]
    res = a @ v
    res *= -2.0
    res -= v
    res += v.sum(axis=0)  # res = JV
    mu = np.einsum('ij,ij->i', res, v)
    res -= v * mu[:, None]  # половина риманова градиента
    gmax = float(np.sqrt(np.einsum('ij,ij->i', res, res).max()))
    res *= (2.0 / norm)[:, None]
    return float(mu.sum()), res, v, gmax, float(np.abs(mu).max())


def lbfgs(a, w, deadline, best):
    # L-BFGS по W, V = W/‖W_i‖, поиск шага с условием Армихо. Если за STALL_ITERS итераций значение убыло не больше
    # чем на δ = max(STALL_ABS, STALL_REL·|f|) или шаг не находится (предел точности), L-BFGS перезапускается из лучшего
    # V с нормированными строками; остановка — когда между перезапусками значение убыло не больше чем на δ. Лучшее
    # V — в best; возвращает причину остановки.
    from scipy.linalg.blas import saxpy as axpy

    def evaluate(w):
        out = objective(a, w)
        best['evals'] += 1
        if out[0] < best['f']:
            best.update(f=out[0], v=out[2], grad=out[3])
        return out

    best.update(f=math.inf, v=w)
    while True:
        before = best['f']
        w = best['v']
        f, g, _, gmax, mu_max = evaluate(w)
        pairs, history = [], []
        while True:
            if gmax <= GTOL * max(1.0, mu_max):
                return 'converged'
            if time.time() > deadline:
                return 'budget'
            history.append(f)
            if len(history) > STALL_ITERS and history[-STALL_ITERS - 1] - f <= max(STALL_ABS, STALL_REL * abs(f)):
                break  # перезапуск из лучшего V с нормированными строками
            # направление: двухцикловая рекурсия L-BFGS; пары (s, y) и q хранятся в float32, чтобы вдвое сократить
            # проходы по памяти, а значение и градиент считаются в float64
            q = g.ravel().astype(np.float32)
            coef = []
            for s, y, rho, _ in reversed(pairs):
                c = rho * float(np.dot(s, q))
                axpy(y, q, a=-c)  # q −= c·y на месте
                coef.append(c)
            if pairs:
                q *= pairs[-1][3]
            else:
                q *= 0.1 / float(np.linalg.norm(g, axis=1).max())
            for (s, y, rho, _), c in zip(pairs, reversed(coef)):
                axpy(s, q, a=c - rho * float(np.dot(y, q)))
            p = -q.reshape(g.shape).astype(np.float64)
            slope = np.vdot(g, p)
            if slope >= 0:
                pairs, p = [], -g * (0.1 / float(np.linalg.norm(g, axis=1).max()))
                slope = np.vdot(g, p)
            step = 1.0
            for _ in range(40):
                f_new, g_new, _, gmax_new, mu_new = evaluate(w + step * p)
                if f_new <= f + 1e-4 * step * slope:
                    break
                # минимум квадратичной интерполяции, но не меньше 0,1 и не больше 0,5 шага
                step *= min(0.5, max(0.1, -slope * step / (2.0 * (f_new - f - slope * step))))
            else:
                break  # шаг не найден: перезапуск из лучшего V
            s, y = step * p, g_new - g
            sy, yy = np.vdot(s, y), np.vdot(y, y)
            if sy > 1e-12 * math.sqrt(np.vdot(s, s) * yy):
                pair = (s.ravel().astype(np.float32), y.ravel().astype(np.float32), 1.0 / sy, sy / yy)
                pairs = (pairs + [pair])[-LBFGS_MEMORY:]
            w = w + s
            f, g, gmax, mu_max = f_new, g_new, gmax_new, mu_new
        if math.isfinite(before) and before - best['f'] <= max(STALL_ABS, STALL_REL * abs(before)):
            return 'stalled'
        best['restarts'] += 1


def burer_monteiro(a, budget, seed=0, init=None):
    # min tr(VᵀJV) по V с единичными строками, начиная со случайного V или с init. Ранг V растёт от начального
    # вдвое, пока у найденного V число сингулярных значений больше RANK_TOL·σ₁ равно рангу, но не выше RANK_MAX и
    # ⌈√(2n)⌉ + 1: точка локального минимума неполного ранга — решение SDP. Новые столбцы — случайные, затем строки
    # нормируются.
    n = a.shape[0]
    rng = np.random.default_rng(seed)
    cap = int(min(n, math.ceil(math.sqrt(2 * n)) + 1, RANK_MAX))
    start = RANK_START if hasattr(a, 'tocsr') else RANK_START_DENSE if n <= RANK_DENSE_N else RANK_MAX
    w = rng.standard_normal((n, min(start, cap))) if init is None else init.astype(np.float64)
    r = w.shape[1]
    t0 = time.time()
    best = {'evals': 0, 'restarts': 0, 'ranks': []}
    prev = None  # лучшее V меньшего ранга: остаётся, если на большем ранге не найдено лучшее
    while True:
        status = lbfgs(a, w / np.linalg.norm(w, axis=1, keepdims=True), t0 + budget, best)
        sv = np.linalg.svd(best['v'], compute_uv=False)
        eff = int((sv > RANK_TOL * sv[0]).sum())
        best['ranks'].append([r, eff, status, best['f'], round(time.time() - t0, 1)])
        if prev is not None and prev['f'] < best['f']:
            best.update(prev)
        if status == 'budget' or eff < r or r >= cap:
            break
        prev = {key: best[key] for key in ('f', 'v', 'grad')}
        grow = min(2 * r, cap) - r
        w = np.hstack([best['v'], RANK_PAD * rng.standard_normal((n, grow))])
        r += grow
    best.update(status=status, rank=r, rank_eff=eff, seconds=time.time() - t0)
    return best


# ---------- строгое значение g(z) ----------

def arpack(op, n, count, seed, first=0):
    # count наименьших пар Ритца ARPACK из случайного начального вектора; попытки — ARPACK_TRIES[first:]. Более
    # грубый допуск не ослабляет строгость: невязка пары Ритца вычитается из значения. None, если ни одна попытка не
    # удалась.
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh
    v0 = np.random.default_rng(seed).standard_normal(n)
    failed = []
    for i, (tol, ncv, seconds) in enumerate(ARPACK_TRIES[first:], first):
        ncv = min(max(ncv, 2 * count + 20), n)
        deadline = time.time() + seconds

        def timed(x):
            if time.time() > deadline:
                raise TimeoutError
            return op(x)

        try:
            vals, vecs = eigsh(LinearOperator((n, n), matvec=timed, dtype=np.float64), k=count, which='SA', tol=tol,
                               ncv=ncv, maxiter=10 ** 6, v0=v0)
            return vals, vecs, {'try': i, 'tol': tol, 'ncv': ncv, 'failed': failed}
        except (ArpackNoConvergence, TimeoutError):
            failed.append([tol, ncv])
    return None, None, {'failed': failed}


def ritz_block(mv, basis, keep_all=False):
    # Векторы Ритца X на подпространстве столбцов basis с невязкой не больше BLOCK_RES (keep_all — все):
    # ортонормированные столбцы Q, значения Ритца θ и e = ‖XQ − QΘ‖₂ = ‖Q⊥ᵀXQ‖₂
    from scipy.linalg import eigh
    u, sv, _ = np.linalg.svd(basis, full_matrices=False)
    q = u[:, sv > 1e-8 * sv[0]]
    xq = mv(q)
    theta, y = eigh((q.T @ xq + xq.T @ q) / 2.0)
    q, xq = q @ y, xq @ y
    keep = np.ones(len(theta), bool) if keep_all else np.linalg.norm(xq - q * theta, axis=0) <= BLOCK_RES
    q, xq, theta = q[:, keep], xq[:, keep], theta[keep]
    e = float(np.linalg.norm(xq - q * theta, 2)) if keep.any() else 0.0
    return q, theta, e


def bottom(op, n, count, seed, first):
    # Наименьшие пары Ритца op: число пар растёт, пока наибольшее из найденных значений не отойдёт от наименьшего
    # на CLUSTER, но не выше EIG_COUNT_MAX. Последний удачный запуск: при большем числе пар ARPACK может не сойтись.
    found, failed = None, []
    while True:
        vals, vecs, run = arpack(op, n, count, seed, first)
        failed += run.pop('failed')
        if vals is None:
            break
        first = run['try']
        found = vals, vecs, dict(run, count=count)
        if vals.max() - vals.min() > CLUSTER or count >= EIG_COUNT_MAX:
            break
        count = min(3 * count, EIG_COUNT_MAX)
    if found is None:
        return None, None, {'count': count, 'failed': failed}
    vals, vecs, run = found
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    vecs = vecs / np.linalg.norm(vecs, axis=0)
    return vals, vecs, dict(run, failed=failed)


def lobpcg_bottom(mv, z, n, basis, seed):
    # Наименьшие пары Ритца X = J + Diag z методом LOBPCG с предобусловливателем Diag(|z| + 2)⁻¹; начальный блок —
    # ортонормированные столбцы basis и LOBPCG_EXTRA случайных. Нужен, когда ARPACK не сходится: у вершин большой
    # степени z_i доходит до 10⁵, спектр X широк, и Ланцош у плотного нижнего края спектра не сходится.
    import warnings
    from scipy.sparse.linalg import LinearOperator, lobpcg
    pre = 1.0 / (np.abs(z) + 2.0)
    x0 = np.random.default_rng(seed).standard_normal((n, LOBPCG_EXTRA))
    if basis is not None:
        x0 = np.hstack([np.linalg.qr(basis)[0], x0])
    op = LinearOperator((n, n), matvec=mv, matmat=mv, dtype=np.float64)
    # matvec получает и столбец (n, 1): без ravel pre * x дал бы матрицу n × n
    prec = LinearOperator((n, n), matvec=lambda x: pre * np.ravel(x), matmat=lambda x: pre[:, None] * x,
                          dtype=np.float64)
    best, iters = None, []
    for _ in range(LOBPCG_RESTARTS + 1):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # недостигнутый допуск: невязка всё равно вычитается
            vals, vecs, hist = lobpcg(op, x0, M=prec, largest=False, tol=LOBPCG_TOL, maxiter=LOBPCG_MAXITER,
                                      retResidualNormsHistory=True)
        order = np.argsort(vals)
        vals, vecs = vals[order], vecs[:, order] / np.linalg.norm(vecs[:, order], axis=0)
        iters.append(len(hist))
        lam, info = ritz_bound(mv, vals, vecs)
        if best is None or lam > best[0]:
            best = lam, vals, vecs
        if info['res_min'] <= LOBPCG_RES:
            break
        x0 = vecs  # LOBPCG иногда останавливается раньше допуска: продолжение из найденного блока
    return best[1], best[2], {'solver': 'lobpcg', 'count': len(best[1]), 'iters': iters}


def ritz_bound(op, vals, vecs):
    # min_i (θ_i − ‖op x_i − θ_i x_i‖): на расстоянии не больше невязки от θ лежит собственное значение op
    res = np.array([np.linalg.norm(op(vecs[:, i]) - vals[i] * vecs[:, i]) for i in range(len(vals))])
    i = int(np.argmin(vals - res))
    return float(vals[i] - res[i]), {'ritz': vals.tolist(), 'res': res.tolist(), 'res_min': float(res[i])}


def lowest(a, z, method, seed=1, basis=None, start=None, block=None):
    # Нижняя граница λ₁(X), X = J + Diag z. Для пары Ритца (θ, x), ‖x‖ = 1, на расстоянии не больше невязки
    # ‖Xx − θx‖ от θ лежит собственное значение, поэтому берётся min_i (θ_i − ‖Xx_i − θ_i x_i‖) по наименьшим парам.
    # Если дан basis (столбцы V из БМ), то кратный нижний край спектра отделяется: Q — векторы Ритца на span(V) с
    # малой невязкой, a = λ₁(QᵀXQ), e = ‖Q⊥ᵀXQ‖₂, d — нижняя граница λ₁ на Q⊥ (Ланцош для P⊥XP⊥). Для
    # x = Qp + Q⊥q xᵀXx ≥ a‖p‖² − 2e‖p‖‖q‖ + d‖q‖², поэтому λ₁(X) ≥ (a + d)/2 − √(((d − a)/2)² + e²). Потеря
    # min(a, d) − λ₁ около e при d ≈ a и около e²/(d − a) при d − a ≫ e, поэтому, пока она больше BLOCK_LOSS, к Q
    # добавляются найденные векторы Ритца дополнения (каждая граница строгая, берётся наибольшая). Возвращает
    # границу, сведения и блок (Q, θ, e), который повторный запуск передаёт в block.
    from scipy.linalg import eigh
    n = a.shape[0]
    start = start or {}  # число пар и попытка ARPACK, с которых начать (повторный запуск)
    count, first = min(start.get('count', EIG_COUNT), n), start.get('try', 0)

    def mv(x):
        return times_j(a, x) + (z * x if x.ndim == 1 else z[:, None] * x)

    if method == 'dense':
        x = a.toarray() if hasattr(a, 'toarray') else a
        x = 1.0 - 2.0 * x
        np.fill_diagonal(x, z)
        vals, vecs = eigh(x, subset_by_index=[0, count - 1])
        del x
        lam, info = ritz_bound(mv, vals, vecs / np.linalg.norm(vecs, axis=0))
        return lam, dict(info, method=method, status='ok', count=count), None
    grow = block is None and basis is not None
    if block is None:
        block = ritz_block(mv, basis) if basis is not None else (np.zeros((n, 0)), np.zeros(0), 0.0)
    best, steps = None, []
    for _ in range(BLOCK_STEPS + 1 if start.get('solver') != 'lobpcg' else 0):
        q, theta, e = block

        def op(x, q=q):
            if not q.shape[1]:
                return mv(x)
            y = mv(x - q @ (q.T @ x))
            return y - q @ (q.T @ y)

        vals, vecs, run = bottom(op, n, count, seed, first)
        if vals is None:
            steps.append(dict(run, block=int(q.shape[1]), status='noconv'))
            break
        count, first = run['count'], run['try']
        lam, info = ritz_bound(op, vals, vecs)
        info.update(run, block=int(q.shape[1]), e=e)
        if q.shape[1]:
            d, a0 = lam, float(theta[0])
            lam = (a0 + d) / 2.0 - math.sqrt(((d - a0) / 2.0) ** 2 + e ** 2)
            info.update(a=a0, d=d, loss=min(a0, d) - lam)
        info['lam'] = lam
        steps.append({key: info[key] for key in ('block', 'count', 'try', 'e', 'a', 'd', 'loss', 'lam') if key in info})
        prev = best
        if best is None or lam > best[0]:
            best = lam, info, block
        if not grow or not q.shape[1] or info['loss'] <= BLOCK_LOSS:
            break
        if prev is not None and info['loss'] > prev[1]['loss'] / 2:
            break  # расширение почти не уменьшило потерю: выше d кратное значение, нужна меньшая e
        # векторы дополнения ортогональны Q, кроме нулевых пар op на span(Q): их отбрасывает SVD в ritz_block
        block = ritz_block(mv, np.hstack([q, vecs]), keep_all=True)
    if best is None:
        # ARPACK не сошёлся ни в одной попытке (или повторный запуск после LOBPCG): LOBPCG на всём X, начальный
        # блок — V; граница та же, min_i (θ_i − ‖Xx_i − θ_i x_i‖)
        vals, vecs, run = lobpcg_bottom(mv, z, n, basis, seed)
        lam, info = ritz_bound(mv, vals, vecs)
        info.update(run, lam=lam)
        steps.append({key: info[key] for key in ('solver', 'count', 'iters', 'lam')})
        return lam, dict(info, method='lobpcg', status='ok', steps=steps), None
    lam, info, block = best
    return lam, dict(info, method=method, status='ok', steps=steps), block


def g_value(a, z, method, seed=1, basis=None, start=None, block=None):
    # g(z) = n·λ₁(J + Diag z) − Σz по нижней границе λ₁
    t0 = time.time()
    lam, info, block = lowest(a, z, method, seed, basis, start, block)
    info['seconds'] = time.time() - t0
    if lam is None:
        return None, info, None
    sumz = math.fsum(z.tolist())
    return a.shape[0] * lam - sumz, dict(info, lam=lam, sumz=sumz), block


def worker(name, bm_limit, warm):
    # warm: начать БМ с V, сохранённого прошлым запуском, если оно есть
    inst = next(i for i in instances() if i['name'] == name)
    a = adjacency(inst)
    n = a.shape[0]
    m = int(round(a.sum())) // 2
    v_path = os.path.join(Z_DIR, name + '.v.npy')
    init = np.load(v_path) if warm and os.path.exists(v_path) else None
    t0 = time.time()
    method = 'dense' if n <= DENSE_MAX_N else 'lanczos'
    bm = burer_monteiro(a, bm_limit, init=init)
    v = bm['v']
    os.makedirs(Z_DIR, exist_ok=True)
    np.save(v_path, v)
    jv = times_j(a, v)
    mu = np.einsum('ij,ij->i', jv, v)
    primal = math.fsum(mu.tolist())
    # z = −μ − 1: g не меняется от сдвига z на константу, а λ₁ ≈ −1 отделено от нуля, где ARPACK сходится плохо
    z = -mu - 1.0
    g, info, block = g_value(a, z, method, seed=1, basis=v)
    out = {'n': n, 'm': m, 'warm': init is not None, 'rank': bm['rank'], 'rank_eff': bm['rank_eff'],
           'ranks': bm['ranks'], 'primal': primal, 'bm_status': bm['status'], 'bm_evals': bm['evals'],
           'bm_restarts': bm['restarts'], 'bm_grad': bm['grad'], 'bm_seconds': bm['seconds'],
           'eig_seconds': info['seconds'], 'eig': info}
    if method == 'lanczos' and g is not None:
        # второй запуск ARPACK на том же блоке (или LOBPCG) из другого начального вектора с теми же числом пар и
        # допуском: проверка, что λ₁ не пропущено
        g2, info2, _ = g_value(a, z, method, seed=2, basis=v, start=info, block=block)
        out.update(g_check=g2, eig_check=info2, eig_seconds=info['seconds'] + info2['seconds'])
        if g2 is None or g2 < g:  # берётся меньшее из двух значений
            g, info = g2, info2
    g0, info0, _ = g_value(a, np.zeros(n), method, seed=3)
    out.update(g0=g0, lam0=info0.get('lam'), eig0_seconds=info0['seconds'], eig0=info0)
    if g is None or g0 is None:
        out.update(status='noconv', seconds=time.time() - t0)
        print(json.dumps(out))
        return
    used = 'bm'
    if g < g0:
        g, z, info, used = g0, np.zeros(n), info0, 'zero'
    np.save(os.path.join(Z_DIR, name + '.npy'), z)
    out.update(status='ok', z=used, g=g, lam=info['lam'], sumz=info['sumz'], res=info['res_min'],
               method=info['method'], seconds=time.time() - t0,
               k={str(k): {'shift': sign_bound(g / n, n, m, k), 'sign': sign_bound(g0 / n, n, m, k)}
                  for k in inst['ks']})
    print(json.dumps(out))


# ---------- прогон ----------

def run_child(cmd, cores, threads, limit):
    # Дочерний процесс на ядрах cores (taskset, nice 10), снимается по лимиту времени.
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    if os.name != 'nt':
        cmd = ['nice', '-n', '10', 'taskset', '-c', cores] + cmd
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        out, err = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return {'status': 'timeout', 'wall_seconds': time.time() - t0}
    if proc.returncode != 0:
        return {'status': 'error', 'error': err.strip()[-800:], 'wall_seconds': time.time() - t0}
    return dict(json.loads(out.strip().splitlines()[-1]), wall_seconds=time.time() - t0)


def parse_cores(text):
    out = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--family', default='', help='префикс семейства: gnp, real или planted')
    ap.add_argument('--cores', default='1-9', help='ядра; на каждый граф — --threads из них')
    ap.add_argument('--threads', type=int, default=1, help='ядер и потоков BLAS на граф')
    ap.add_argument('--limit', type=float, default=LIMIT, help='с на граф')
    ap.add_argument('--bm-limit', type=float, default=BM_LIMIT, help='с на метод Бёрера–Монтейро')
    ap.add_argument('--retry', action='store_true', help='пересчитать графы без статуса ok')
    ap.add_argument('--redo', default='', help='пересчитать эти графы, даже если они посчитаны')
    ap.add_argument('--warm', action='store_true', help='начать БМ с V прошлого запуска')
    args = ap.parse_args()
    path = os.path.join(RESULTS, 'sign_shift.jsonl')
    redo = set(args.redo.split(',')) if args.redo else set()
    done = {r['instance'] for r in load(path) if r.get('status') == 'ok' or not args.retry} - redo
    only = set(args.only.split(',')) if args.only else None
    size = sizes()
    todo = [i for i in instances() if i['name'] not in done and (only is None or i['name'] in only)
            and i['family'].startswith(args.family)]
    todo.sort(key=size, reverse=True)  # большие графы — первыми
    cores = parse_cores(args.cores)
    slots = queue.Queue()
    for i in range(0, len(cores) - args.threads + 1, args.threads):
        slots.put(','.join(map(str, cores[i:i + args.threads])))
    lock = threading.Lock()

    def job(inst):
        slot = slots.get()
        try:
            cmd = [sys.executable, os.path.abspath(__file__), 'worker', inst['name'], '--bm-limit',
                   str(args.bm_limit)] + (['--warm'] if args.warm else [])
            rec = run_child(cmd, slot, args.threads, args.limit)
        finally:
            slots.put(slot)
        rec = dict({'instance': inst['name'], 'family': inst['family'], 'cores': slot}, **rec)
        with lock:
            append(path, rec)

    with ThreadPoolExecutor(slots.qsize()) as pool:
        for future in [pool.submit(job, inst) for inst in todo]:
            future.result()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        wa = argparse.ArgumentParser()
        wa.add_argument('mode')
        wa.add_argument('name')
        wa.add_argument('--bm-limit', type=float, default=BM_LIMIT)
        wa.add_argument('--warm', action='store_true')
        wargs = wa.parse_args()
        worker(wargs.name, wargs.bm_limit, wargs.warm)
    else:
        main()
