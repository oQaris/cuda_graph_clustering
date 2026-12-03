# Проверка строк sign_shift.jsonl без итерационных методов: X − σ_c·I ≻ 0 для X = J + Diag z, где σ_c меньше
# записанного lam и даёт то же значение оценки при всех k. Тогда λ₁(X) > σ_c и записанные оценки верны.
#   python docs/compare/check_sign_shift.py <граф> <режим>[,<режим>…] [h]
# режимы: eig — все собственные значения плотной X (eigvalsh); chol — разложение Холецкого плотной X − σI;
# ldl — разложение S = Diag(z − 1 − σ) − 2A (SuperLU без выбора ведущего вне диагонали), X − σI = S + 11ᵀ:
# X − σI ≻ 0 ⇔ у S нет отрицательных ведущих или ровно один и 1 + 1ᵀS⁻¹1 < 0 (инерция Хайнсворта);
# schur — то же через дополнение Шура по h вершинам наибольшей степени: In(S) = In(S_LL) + In(C),
# C = S_HH − S_HL S_LL⁻¹ S_LH, инерция плотной C — по разложению Банча–Кауфмана (LAPACK sytrf).
# σ_c — середина между σ* (наименьшее λ, при котором ⌈f_rand + (k − 1)/(2k)(nλ − Σz)⌉ даёт записанное значение при
# всех k) и записанным lam. Строка результата печатается в stdout (docs/data/compare/sign_shift_cert.jsonl).
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from instances import instances  # noqa: E402


def read_graph(inst):
    # своё чтение (не через spectral_bounds): матрица 0/1 или список рёбер; вершина — ранг номера, петли отбрасываются
    if inst['flag'] == '--graph':
        with open(inst['path'], 'rb') as fh:
            n = int(fh.readline())
            data = np.frombuffer(fh.read(), dtype=np.uint8)
        data = data[(data == 48) | (data == 49)].astype(np.int8) - 48
        assert data.size == n * n
        a = data.reshape(n, n)
        assert (a == a.T).all() and not a.diagonal().any()
        iu = np.nonzero(np.triu(a, 1))
        return n, np.stack(iu, 1)
    us, vs = [], []
    with open(inst['path']) as fh:
        for line in fh:
            if line[:1] in ('#', '%'):
                continue
            p = line.replace(',', ' ').split()
            if len(p) >= 2 and p[0].isdigit() and p[1].isdigit():
                us.append(int(p[0]))
                vs.append(int(p[1]))
    us, vs = np.array(us, np.int64), np.array(vs, np.int64)
    ids, inv = np.unique(np.concatenate([us, vs]), return_inverse=True)
    u, v = inv[:len(us)], inv[len(us):]
    keep = u != v
    lo, hi = np.minimum(u[keep], v[keep]), np.maximum(u[keep], v[keep])
    pairs = np.unique(lo * len(ids) + hi)
    return len(ids), np.stack([pairs // len(ids), pairs % len(ids)], 1)


def sigmas(row, inst):
    n, m, sumz, lam = row['n'], row['m'], Fraction(row['sumz']), row['lam']
    worst = None
    for k in inst['ks']:
        b = row['k'][str(k)]['shift']
        fr = Fraction(n * (n - 1) // 2 + (k - 2) * m, k)
        s = ((b - 1 - fr) * Fraction(2 * k, k - 1) + sumz) / n  # при λ > s значение больше b − 1
        worst = s if worst is None or s > worst else worst
    worst = float(worst)
    return worst, (worst + lam) / 2.0


def lu_symmetric(s):
    # SuperLU без выбора ведущего вне диагонали: при симметричной перестановке это LDLᵀ, знаки D — инерция S
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    n = s.shape[0]
    lu = splu(s.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options={'SymmetricMode': True})
    pr = sp.csc_matrix((np.ones(n), (lu.perm_r, np.arange(n))), shape=(n, n))
    pc = sp.csc_matrix((np.ones(n), (np.arange(n), lu.perm_c)), shape=(n, n))
    d = lu.U.diagonal()
    ldt = sp.diags(d) @ lu.L.T
    rng = np.random.default_rng(5)
    back = max(float(np.linalg.norm(lu.L @ (ldt @ x) - pr @ (s @ (pc @ x))) / np.linalg.norm(x))
               for x in rng.standard_normal((3, n)))
    info = {'sym_perm': bool(abs(pr - pc.T).sum() == 0), 'backward': back, 'neg': int((d < 0).sum()),
            'zero': int((d == 0).sum()), 'min_abs_pivot': float(np.abs(d).min()), 'nnz_lu': int(lu.L.nnz + lu.U.nnz)}
    return lu, info


def check_ldl(n, e, z, sig):
    import scipy.sparse as sp
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    a = (a + a.T).tocsc()
    s = (sp.diags(z - 1.0 - sig) - 2.0 * a).tocsc()
    lu, info = lu_symmetric(s)
    one = np.ones(n)
    sol = lu.solve(one)
    q = float(one @ sol)
    ok = info['sym_perm'] and info['zero'] == 0 and (info['neg'] == 0 or (info['neg'] == 1 and 1.0 + q < 0))
    info.update(one_s_inv_one=q, solve_resid=float(np.linalg.norm(s @ sol - one) / math.sqrt(n)), pd_certified=bool(ok))
    return info


def check_schur(n, e, z, sig, h):
    import scipy.sparse as sp
    from scipy.linalg import lapack
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    a = (a + a.T).tocsr()
    deg = np.asarray(a.sum(axis=1)).ravel()
    order = np.argsort(deg, kind='stable')
    hub, low = np.sort(order[-h:]), np.sort(order[:-h])
    s = (sp.diags(z - 1.0 - sig) - 2.0 * a).tocsr()
    s_ll, b, c = s[low][:, low], s[low][:, hub].tocsc(), s[hub][:, hub].toarray()
    lu, info = lu_symmetric(s_ll)
    for j in range(0, h, 256):
        c[:, j:j + 256] -= b.T @ lu.solve(b[:, j:j + 256].toarray())
    c = (c + c.T) / 2.0
    fac, ipiv, err = lapack.dsytrf(c, lower=1)
    assert err == 0, err
    w, i = [], 0
    while i < h:  # собственные значения блочно-диагональной D: её инерция равна инерции C
        if ipiv[i] > 0:
            w.append(fac[i, i])
            i += 1
        else:
            w.extend(np.linalg.eigvalsh(np.array([[fac[i, i], fac[i + 1, i]], [fac[i + 1, i], fac[i + 1, i + 1]]])))
            i += 2
    w = np.array(w)
    one_l, one_h = np.ones(len(low)), np.ones(h)
    y = lu.solve(one_l)
    wv, err = lapack.dsytrs(fac, ipiv, one_h - b.T @ y, lower=1)
    assert err == 0, err
    x_l = y - lu.solve(b @ wv)
    q = float(one_l @ x_l + one_h @ wv)
    x = np.zeros(n)
    x[low], x[hub] = x_l, wv
    neg = info['neg'] + int((w < 0).sum())
    ok = info['sym_perm'] and info['zero'] == 0 and (neg == 0 or (neg == 1 and 1.0 + q < 0))
    info.update(h=h, neg_c=int((w < 0).sum()), c_min_abs=float(np.abs(w).min()), neg_s=neg, one_s_inv_one=q,
                solve_resid=float(np.linalg.norm(s @ x - 1.0) / math.sqrt(n)), pd_certified=bool(ok))
    return info


def main():
    name, modes = sys.argv[1], sys.argv[2].split(',')
    h = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with open(os.path.join(ROOT, 'docs', 'data', 'compare', 'sign_shift.jsonl'), encoding='utf-8') as fh:
        row = next(r for r in map(json.loads, fh) if r['instance'] == name)
    inst = next(i for i in instances() if i['name'] == name)
    t0 = time.time()
    n, e = read_graph(inst)
    z = np.load(os.path.join(ROOT, 'data', 'compare', 'sign_shift_z', name + '.npy'))
    assert n == row['n'] and len(e) == row['m'] and z.shape == (n,) and math.fsum(z.tolist()) == row['sumz']
    s_star, s_c = sigmas(row, inst)
    out = {'instance': name, 'n': n, 'm': int(len(e)), 'lam': row['lam'], 'sigma_star': s_star, 'sigma_c': s_c,
           'gap_c': row['lam'] - s_c}
    for mode in modes:
        t = time.time()
        if mode in ('eig', 'chol'):
            x = np.ones((n, n))
            x[e[:, 0], e[:, 1]] = -1.0
            x[e[:, 1], e[:, 0]] = -1.0
            if mode == 'eig':
                x[np.diag_indices(n)] = z
                w = np.linalg.eigvalsh(x)
                out['eig'] = {'lam1': float(w[0]), 'lam_minus_lam1': row['lam'] - float(w[0])}
            else:
                from scipy.linalg import LinAlgError, cholesky
                x[np.diag_indices(n)] = z - s_c
                try:
                    cholesky(x, lower=True, overwrite_a=True, check_finite=False)
                    out['chol'] = {'pd_certified': True}
                except LinAlgError as err:
                    out['chol'] = {'pd_certified': False, 'error': str(err)[:80]}
            del x
        elif mode == 'ldl':
            out['ldl'] = check_ldl(n, e, z, s_c)
        elif mode == 'schur':
            out['schur'] = check_schur(n, e, z, s_c, h)
        out[mode + '_s'] = round(time.time() - t, 1)
    out['seconds'] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
