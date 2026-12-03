# Зашумлённые кластерные графы: n вершин делятся на c кластеров почти равного размера, внутри кластеров все
# пары смежны, между кластерами смежных пар нет, затем каждая пара вершин независимо меняется с вероятностью q.
# Значение посаженного разбиения равно числу изменённых пар и ограничивает оптимум сверху.
import os
import sys

import numpy as np

PLANTED_SEED = 1


def planted_labels(n, c):
    return np.repeat(np.arange(c), [n // c + (i < n % c) for i in range(c)])


def planted_graph(n, c, q, seed=PLANTED_SEED):
    rng = np.random.default_rng([seed, n, c, int(round(q * 1000))])
    labels = planted_labels(n, c)
    same = labels[:, None] == labels[None, :]
    flip = np.triu(rng.random((n, n)) < q, 1)
    flip = flip | flip.T
    adj = (same ^ flip).astype(np.int8)
    np.fill_diagonal(adj, 0)
    return adj, labels, int(np.triu(flip, 1).sum())


def write_matrix(path, adj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='\n') as fh:
        fh.write(f'{len(adj)}\n')
        digits = (adj + 48).astype(np.uint8)
        for row in digits:
            fh.write(row.tobytes().decode() + '\n')
    os.replace(tmp, path)


def generate(path, n, c, q, seed=PLANTED_SEED):
    adj, labels, flips = planted_graph(n, c, q, seed)
    write_matrix(path, adj)
    with open(path[:-4] + '.labels', 'w', newline='\n') as fh:
        fh.write('\n'.join(map(str, labels)) + '\n')
    return flips


if __name__ == '__main__':
    n, c, q, path = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    print(generate(path, n, c, q))
