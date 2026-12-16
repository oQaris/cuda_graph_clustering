# Порог восстановления посаженного разбиения наискорейшим спуском из случайного старта, на GPU.
#
# Граф: k равных блоков (вершина v в блоке v*k//n), ребро внутри блока с вероятностью 1/2 + c/sqrt(n), между блоками
# 1/2 - c/sqrt(n). Для каждого n одна матрица равномерных U на все k и c, так что графы при разных c вложены друг в
# друга. c задаётся долей rel от k/2 (гипотеза порога c* = k/2). Каждый старт — отдельный процесс cc_gpu с одним
# спуском из случайной разметки (--pop 1 --iters 1 --original --gww 0, свой --seed) и сохранением меток; процессы
# идут параллельно на одной карте. Мера успеха — совпадение с посаженным разбиением с точностью до перенумерации
# кластеров. Сравнение f с f(посаженного) не годится: при слабом сигнале посаженное разбиение не оптимально.
#
#   python sbm_gpu_scan.py CC_GPU OUT.csv TMP_DIR --ns 2000,5000 --ks 2,3,4,5 --rel 0.8,0.9,1.0,1.1 --runs 24
import argparse
import csv
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

RUN_LINE = re.compile(r"^run\s+\d+\s+f=(\d+)\s+clusters=(\d+)\s+iters=\d+\s+([\d.]+)s", re.M)


def planted_graph(u, k, c):
    n = len(u)
    block = (np.arange(n) * k) // n
    eps = np.float32(c / np.sqrt(n))
    same = block[:, None] == block[None, :]
    adj = np.triu(u < np.where(same, np.float32(0.5) + eps, np.float32(0.5) - eps), 1)
    adj |= adj.T
    return adj, block


def planted_objective(adj, block, k):
    m = int(adj.sum()) // 2
    sizes = np.bincount(block, minlength=k).astype(np.int64)
    intra = sum(int(adj[np.ix_(block == b, block == b)].sum()) // 2 for b in range(k))
    return m + int((sizes * (sizes - 1) // 2).sum()) - 2 * intra


# Формат --graph: первая строка n, затем n строк из '0'/'1'.
def save_matrix(adj, path):
    n = len(adj)
    rows = np.empty((n, n + 1), np.uint8)
    rows[:, :n] = adj.view(np.uint8) + ord("0")
    rows[:, n] = ord("\n")
    with open(path, "wb") as fh:
        fh.write(f"{n}\n".encode())
        rows.tofile(fh)


# Эталон: каждая вершина ставится в лучший для неё кластер при истинных метках остальных (один ход «от истины»).
def genie_labels(adj, block, k):
    sizes = np.bincount(block, minlength=k)
    cost = np.empty((len(block), k), np.int64)
    for j in range(k):
        cost[:, j] = sizes[j] - (block == j) - 2 * adj[:, block == j].sum(axis=1, dtype=np.int64)
    return cost.argmin(axis=1)


# Доля вершин в «своём» кластере при лучшем сопоставлении кластеров блокам.
def agreement(labels, block, k):
    confusion = np.zeros((k, k), np.int64)
    np.add.at(confusion, (block, labels), 1)
    rows, cols = linear_sum_assignment(-confusion)
    return confusion[rows, cols].sum() / len(labels)


# Под WDDM при восьми контекстах сразу процесс изредка падает; такой старт повторяется.
def one_start(exe, graph_path, k, seed, labels_path, attempts=3):
    for attempt in range(attempts):
        res = subprocess.run([exe, "--graph", graph_path, "--k", str(k), "--pop", "1", "--iters", "1", "--original",
                              "--gww", "0", "--runs", "1", "--seed", str(seed), "--labels-out", labels_path],
                             capture_output=True, text=True)
        match = RUN_LINE.search(res.stdout)
        if res.returncode == 0 and match:
            break
        print(f"retry seed={seed}: code {res.returncode}, {res.stdout[-300:]!r} {res.stderr[-300:]!r}", flush=True)
    else:
        raise RuntimeError(f"seed {seed} failed {attempts} times")
    labels = np.loadtxt(labels_path, dtype=np.int64)
    return int(match.group(1)), int(match.group(2)), float(match.group(3)), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exe")
    ap.add_argument("out")
    ap.add_argument("tmp")
    ap.add_argument("--ns", default="2000,5000,10000,20000")
    ap.add_argument("--ks", default="2,3,4,5")
    ap.add_argument("--rel", default="0.7,0.8,0.9,0.95,1.0,1.05,1.1,1.25")
    ap.add_argument("--runs", type=int, default=24)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)
    graph_path = os.path.join(args.tmp, "sbm.txt")
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh, ThreadPoolExecutor(args.jobs) as pool:
        out = csv.writer(fh)
        if new_file:
            out.writerow(["n", "k", "rel", "c", "seed", "agreement", "genie", "f", "f_planted", "gap_n32", "clusters",
                          "seconds"])
        for n in [int(x) for x in args.ns.split(",")]:
            u = np.random.default_rng(args.seed + n).random((n, n), dtype=np.float32)  # нужен верхний треугольник
            for k in [int(x) for x in args.ks.split(",")]:
                for rel in [float(x) for x in args.rel.split(",")]:
                    c = rel * k / 2
                    t = time.time()
                    adj, block = planted_graph(u, k, c)
                    fp = planted_objective(adj, block, k)
                    genie = agreement(genie_labels(adj, block, k), block, k)
                    save_matrix(adj, graph_path)
                    del adj
                    seeds = range(1, args.runs + 1)
                    jobs = [pool.submit(one_start, args.exe, graph_path, k, s, os.path.join(args.tmp, f"lab{s}.txt"))
                            for s in seeds]
                    agrees = []
                    for s, job in zip(seeds, jobs):
                        f, clusters, seconds, labels = job.result()
                        a = agreement(labels, block, k)
                        agrees.append(a)
                        out.writerow([n, k, rel, round(c, 4), s, round(a, 5), round(genie, 5), f, fp,
                                      round((f - fp) / n ** 1.5, 6), clusters, seconds])
                    fh.flush()
                    agrees = np.array(agrees)
                    print(f"n={n} k={k} rel={rel:.2f} c={c:.3f}: median agreement {np.median(agrees):.3f}"
                          f" [{agrees.min():.3f}; {agrees.max():.3f}], genie {genie:.3f}  ({time.time() - t:.0f} s)",
                          flush=True)
            del u


if __name__ == "__main__":
    main()
