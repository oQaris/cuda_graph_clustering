# Спектральное деление пополам (docs/real_graphs/spectral.py) на реальных графах сравнения: допустимое решение CE≤2,
# ориентир для PBILS на почти планарных графах. Пишет docs/data/compare/spectral.jsonl.
#   python docs/compare/spectral_k2.py [граф,…]
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from instances import RESULTS, ROOT, instances
from run import append, load, read_edges

sys.path.insert(0, os.path.join(ROOT, 'docs', 'real_graphs'))
from spectral import bisect, objective  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    only = set(sys.argv[1].split(',')) if len(sys.argv) > 1 else None
    path = os.path.join(RESULTS, 'spectral.jsonl')
    done = {r['instance'] for r in load(path)}
    for inst in instances():
        if inst['family'] != 'real' or inst['name'] in done or (only and inst['name'] not in only):
            continue
        n, edges = read_edges(inst['path'])
        e = np.array(edges, dtype=np.int64).reshape(-1, 2)
        a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        a = ((a + a.T) > 0).astype(np.float64).tocsr()
        t0 = time.time()
        labels = bisect(a)
        seconds = time.time() - t0
        f, cut = objective(a, labels)
        append(path, {'instance': inst['name'], 'k': 2, 'f': f, 'cut_share': cut, 'seconds': seconds})


if __name__ == '__main__':
    main()
