# Считает точные оптимумы cluster editing на графах точной дорожки PACE 2021 внешним Java-решателем (Bille,
# Brandenstein, Herrendorf, 2-е место), проверяет его правки и считает кластеры по компонентам.
# Запуск: python pace_exact.py JAVA JAR DIR TIMEOUT WORKERS OUT.csv
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def read_gr(path):
    # Формат PACE: «p cep n m», рёбра «u v» с единицы, строки «c» с комментариями.
    edges = set()
    n = 0
    with open(path) as fh:
        for line in fh:
            if line.startswith('c') or not line.strip():
                continue
            parts = line.split()
            if parts[0] == 'p':
                n = int(parts[2])
                continue
            u, v = int(parts[0]) - 1, int(parts[1]) - 1
            edges.add((min(u, v), max(u, v)))
    return n, edges


def check(n, edges, edits):
    # Правки превращают граф в набор клик: каждая компонента связности должна быть полным подграфом.
    final = set(edges)
    for e in edits:
        final ^= {e}
    adj = [set() for _ in range(n)]
    for u, v in final:
        adj[u].add(v)
        adj[v].add(u)
    seen, clusters = [False] * n, 0
    for s in range(n):
        if seen[s]:
            continue
        comp, stack = [], [s]
        seen[s] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in adj[u]:
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
        if any(len(adj[u]) != len(comp) - 1 for u in comp):
            return None
        clusters += 1
    return clusters


def solve(java, jar, path, timeout):
    n, edges = read_gr(path)
    t0 = time.time()
    try:
        with open(path) as fh:
            out = subprocess.run([java, '-Xss64m', '-jar', jar], stdin=fh, capture_output=True, text=True,
                                 timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return os.path.basename(path), n, len(edges), '', '', 'time', round(time.time() - t0, 1)
    edits = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2:
            u, v = int(parts[0]) - 1, int(parts[1]) - 1
            edits.append((min(u, v), max(u, v)))
    clusters = check(n, edges, edits)
    status = 'ok' if clusters is not None else 'invalid'
    return os.path.basename(path), n, len(edges), len(edits), clusters, status, round(time.time() - t0, 1)


def main():
    java, jar, folder, timeout, workers, out = sys.argv[1:7]
    files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.gr'))
    with ThreadPoolExecutor(int(workers)) as pool:
        rows = list(pool.map(lambda p: solve(java, jar, p, float(timeout)), files))
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['file', 'n', 'm', 'opt', 'clusters', 'status', 'seconds'])
        wr.writerows(rows)
    solved = sum(r[5] == 'ok' for r in rows)
    print(f'решено {solved} из {len(rows)}')


if __name__ == '__main__':
    main()
