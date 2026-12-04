# Спектральное деление пополам как ориентир для PBILS при k = 2: вектор Фидлера наибольшей компоненты, разрез по
# медиане, остальные компоненты целиком добавляются в меньшую половину. Сравнивается с f из docs/data/real_graphs.json.
#   python docs/real_graphs/spectral.py граф [граф ...]
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GRAPHS = os.path.join(ROOT, 'data', 'real', 'graphs')
RESULTS = os.path.join(ROOT, 'docs', 'data', 'real_graphs.json')


def bisect(a):
    n = a.shape[0]
    _, component = sp.csgraph.connected_components(a, directed=False)
    sizes = np.bincount(component)
    big = np.flatnonzero(component == sizes.argmax())
    b = a[big][:, big]
    laplacian = (sp.diags(np.asarray(b.sum(1)).ravel()) - b).tocsc()
    # Сдвиг-обращение около нуля: два наименьших собственных значения, второе — вектор Фидлера. Стартовый вектор с
    # сидом: при близких собственных значениях от него зависит разрез. LU матрицы L − σI — с симметричным
    # упорядочением MMD_AT_PLUS_A: упорядочение COLAMD, которое eigsh берёт по умолчанию, на графах от 10⁵ вершин
    # давало такое заполнение, что разложение не кончалось за часы; значения на прежних графах те же.
    sigma = -1e-3
    lu = sla.splu((laplacian - sigma * sp.identity(len(big), format='csc')).tocsc(), permc_spec='MMD_AT_PLUS_A')
    opinv = sla.LinearOperator(laplacian.shape, matvec=lu.solve, dtype=np.float64)
    start = np.random.default_rng(0).random(len(big))
    values, vectors = sla.eigsh(laplacian, k=2, sigma=sigma, which='LM', v0=start, OPinv=opinv)
    order = big[np.argsort(vectors[:, np.argsort(values)[1]])]
    labels = np.full(n, -1)
    half = min(n // 2, len(big))
    labels[order[:half]] = 0
    labels[order[half:]] = 1
    for c in np.argsort(-sizes):
        rest = np.flatnonzero((component == c) & (labels < 0))
        if len(rest):
            labels[rest] = int((labels == 0).sum() > (labels == 1).sum())
    return labels


def objective(a, labels):
    s = np.bincount(labels, minlength=2)
    upper = sp.triu(a, 1).tocoo()
    cut = int(np.sum(labels[upper.row] != labels[upper.col]))
    m = a.nnz // 2
    return int(s[0] * (s[0] - 1) // 2 + s[1] * (s[1] - 1) // 2 - m + 2 * cut), cut / m


if __name__ == '__main__':
    results = json.load(open(RESULTS))
    for name in sys.argv[1:]:
        a = sp.load_npz(os.path.join(GRAPHS, name + '.adj.npz')).astype(np.float64).tocsr()
        f, cut = objective(a, bisect(a))
        r = results.get(f'{name}/k=2/gpu', {})
        diff = f'{r["f"] - f:+d}' if 'f' in r else 'нет'
        print(f'{name:20s} спектральное f = {f}, разрез {cut:.2%}; PBILS f = {r.get("f")}, разрез '
              f'{r.get("cut_share")}; f PBILS - f спектрального {diff}', flush=True)
