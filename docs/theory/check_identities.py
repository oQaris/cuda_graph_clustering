# Численная проверка тождеств из proofs.tex: формула (2) (запись через симплекс), тождество (4) для f(l) - f(beta),
# sum_{v in M} D_v = tr(E^T J L) и оценка tr(E^T S L) <= -2mu(n/k - 2mu) - mu. Перебор случайных примеров.
import numpy as np

rng = np.random.default_rng(0)


def f_of(adj, lab):
    same = lab[:, None] == lab[None, :]
    d = (adj == 1) != same
    np.fill_diagonal(d, False)
    return int(d.sum() // 2)


def onehot(lab, k):
    z = np.zeros((len(lab), k))
    z[np.arange(len(lab)), lab] = 1
    return z


bad = 0
for trial in range(400):
    k = int(rng.integers(2, 6))
    n = k * int(rng.integers(3, 15))
    eps = float(rng.uniform(0.01, 0.5))
    beta = np.repeat(np.arange(k), n // k)
    s = np.where(beta[:, None] == beta[None, :], 1.0, -1.0)
    np.fill_diagonal(s, 0)
    p = 0.5 + eps * s
    np.fill_diagonal(p, 0)
    upper = np.triu(rng.random((n, n)) < p, 1)
    adj = (upper | upper.T).astype(int)
    w = adj - p
    j = 1 - 2 * adj.astype(float)
    np.fill_diagonal(j, 0)
    # (2): f = Fbar + (k-1)/(2k) tr(X^T J X)
    lab = rng.integers(0, k, n)
    x = np.sqrt(k / (k - 1)) * (np.eye(k) - 1 / k)
    xm = x[lab]
    m = adj.sum() // 2
    fbar = n * (n - 1) / (2 * k) + m * (1 - 2 / k)
    bad += abs(f_of(adj, lab) - (fbar + (k - 1) / (2 * k) * np.trace(xm.T @ j @ xm))) > 1e-6
    # разметка вблизи beta с тождественным сопоставлением (переставляем мало вершин)
    mu_target = int(rng.integers(0, max(1, n // (2 * k))))
    lab = beta.copy()
    idx = rng.choice(n, mu_target, replace=False)
    for v in idx:
        lab[v] = (beta[v] + 1 + rng.integers(0, k - 1)) % k
    mset = lab != beta
    mu = int(mset.sum())
    lm, bm = onehot(lab, k), onehot(beta, k)
    e = lm - bm
    same_l = lab[:, None] == lab[None, :]
    same_b = beta[:, None] == beta[None, :]
    nch = int(np.triu(same_l != same_b, 1).sum())
    lhs = f_of(adj, lab) - f_of(adj, beta)
    rhs = 2 * eps * nch - 2 * np.trace(e.T @ w @ bm) - np.trace(e.T @ w @ e)
    bad += abs(lhs - rhs) > 1e-6
    # D_v = c_{l(v)}(v) - c_{beta(v)}(v) через прямой подсчёт переноса
    total = 0.0
    for v in np.where(mset)[0]:
        lab2 = lab.copy()
        lab2[v] = beta[v]
        total += f_of(adj, lab) - f_of(adj, lab2)
    bad += abs(total - np.trace(e.T @ j @ lm)) > 1e-6
    bad += np.trace(e.T @ s @ lm) > -2 * mu * (n / k - 2 * mu) - mu + 1e-9
    bad += nch < 2 * mu * (n / k - mu) - 1e-9 or nch > mu * (n - 1)
print("нарушений:", bad)
