# A/B-замер гипотезы из docs/hypotheses.md: вариант против базы попарно по сидам, GPU. Два режима.
#   python docs/ab_test.py ИМЯ quick|full [--score] [--base="флаги базы"] [--force] -- флаги варианта...
# Равное время (по умолчанию): обе стороны идут с --time-limit, сравнивается f, d = (f варианта − f базы) / f базы в
# процентах. Обе стороны начинаются с BASELINE — алгоритма, против которого шли проверки журнала, так что данные
# воспроизводятся при любых значениях по умолчанию.
# --score: обе стороны идут с ранним остановом по умолчанию, и пара оценивается score качество×время
#   S = ln((Δ + ε) / (Δ_b + ε)) + w·ln(t / t_b), меньше — лучше, b — база;
#   Δ = (f − f*) / (f_rand − f*) — доля пути от лучшего известного f* (docs/data/best_known.csv) до случайной
#   кластеризации, f_rand = (C − m)/k + m(1 − 1/k), C = n(n − 1)/2; t — время решения. BASELINE здесь не добавляется:
#   база по умолчанию — --original, вариант без флагов — значения по умолчанию.
# На каждом графе сторона — один процесс bin/cc_gpu на сидах 1..S+1; прогон 0 отбрасывается, в него входит создание
# контекста CUDA. f перепроверяется самим решателем. Итог — среднее по парам (инстанс, граф, сид), победы:поражения
# и знаковый ранговый критерий Уилкоксона по всем парам. Данные — docs/data/ab/ИМЯ_СТАДИЯ[_score].csv; при повторном
# запуске без --force считается только статистика.
import csv
import math
import os
import re
import statistics
import subprocess
import sys

from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
GPU = os.path.join(ROOT, 'bin', 'cc_gpu')
EDGES = os.path.join(ROOT, 'data', 'real', 'graphs', '{}.edges')
OUT = os.path.join(ROOT, 'docs', 'data', 'ab')
BEST = os.path.join(ROOT, 'docs', 'data', 'best_known.csv')
DENSITY = '0.33'
BASELINE = ['--original', '--gww', '0.1']
SCORE_BASE = ['--original']
W, EPS = 0.5, 1e-4  # курс времени на качество и порог качества, решение 2026-10-20
WARMUP = 1
FIELDS = ['instance', 'graph', 'n', 'm', 'k', 'seed', 'variant', 'f', 'iters', 'seconds']
RUN = re.compile(r'^run (\d+)\s+f=(\d+)\s+clusters=\d+\s+iters=(\d+)\s+([\d.]+)s', re.M)
SIZE = re.compile(r'^instance\s+n=(\d+)\s+edges=(\d+)', re.M)
ITER = re.compile(r'^  iter\s+(\d+)\s+record (\d+)\s+stall (\d+)\s+([\d.]+)s', re.M)


def gnp(n):
    return [(f'gnp{n}_{g}', ['--n', str(n), '--density', DENSITY, '--graph-seed', str(g)]) for g in (7, 8)]


def real(name):
    return [(name, ['--edges', EDGES.format(name)])]


# (инстанс, графы, k, лимит времени в секундах, сидов на граф). Лимит — чтобы база успевала 50–400 итераций.
STAGES = {
    'quick': [('gnp3000 k3', gnp(3000)[:1], 3, 2.0, 4), ('gnp3000 k6', gnp(3000)[:1], 6, 3.0, 4),
              ('amazon_photo k8', real('amazon_photo'), 8, 5.0, 4)],
    'full': [('gnp3000 k2', gnp(3000), 2, 2.0, 4), ('gnp3000 k3', gnp(3000), 3, 2.0, 4),
             ('gnp3000 k5', gnp(3000), 5, 3.0, 4), ('gnp2000 k8', gnp(2000), 8, 3.0, 4),
             ('gnp6000 k3', gnp(6000), 3, 6.0, 4), ('cora k7', real('cora'), 7, 2.0, 8),
             ('citeseer k6', real('citeseer'), 6, 2.0, 8), ('amazon_photo k8', real('amazon_photo'), 8, 5.0, 8),
             ('lastfm_asia k18', real('lastfm_asia'), 18, 8.0, 8), ('pubmed k3', real('pubmed'), 3, 10.0, 8)],
}


def solve(instance, k, seeds, flags, limit=None, stop=None):
    # С limit — равное время без раннего останова, без него — ранний останов по умолчанию. stop заменяет флаги
    # останова; если в нём есть --verbose, к прогону добавляется траектория [(итерация, рекорд, застой, время)].
    if stop is None:
        stop = ['--time-limit', str(limit), '--early-stop', '100000000'] if limit else []
    cmd = [GPU] + instance + ['--k', str(k), '--seed', '1', '--runs', str(seeds + WARMUP), '--iters',
                              '100000000'] + stop + flags
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    runs = RUN.findall(out)
    if len(runs) != seeds + WARMUP or 'verified' not in out:
        raise RuntimeError(' '.join(cmd) + '\n' + out[-1000:])
    n, m = map(int, SIZE.search(out).groups())
    result = [(int(r) + 1, int(f), int(it), float(s)) for r, f, it, s in runs if int(r) >= WARMUP]
    if '--verbose' in stop:
        # Строки iter прогона печатаются перед его строкой run.
        chunks = re.split(r'^run \d+.*$', out, flags=re.M)[WARMUP:]
        result = [run + ([(int(i), int(rec), int(st), float(t)) for i, rec, st, t in ITER.findall(chunk)],)
                  for run, chunk in zip(result, chunks)]
    return n, m, result


def measure(path, stage, sides, score):
    # sides: [(метка, флаги)]; все стороны идут на графе друг за другом.
    with open(path, 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for name, graphs, k, limit, seeds in STAGES[stage]:
            for graph, instance in graphs:
                for label, flags in sides:
                    n, m, runs = solve(instance, k, seeds, flags, None if score else limit)
                    for seed, f, it, s in runs:
                        writer.writerow(dict(instance=name, graph=graph, n=n, m=m, k=k, seed=seed, variant=label, f=f,
                                             iters=it, seconds=s))
                out.flush()
                print(f'  {name} {graph} done', flush=True)


def report(path):
    rows = list(csv.DictReader(open(path)))
    runs = {(r['instance'], r['graph'], r['seed'], r['variant']): r for r in rows}
    pairs = {}  # инстанс -> [(d, итераций базы, итераций варианта)]
    for (name, graph, seed, label), r in runs.items():
        if label == 'base':
            v = runs[(name, graph, seed, 'variant')]
            d = (int(v['f']) - int(r['f'])) / int(r['f']) * 100
            pairs.setdefault(name, []).append((d, int(r['iters']), int(v['iters'])))
    print(f'{"инстанс":18s} {"среднее d, %":>13s} {"W:L":>6s} {"итераций база/вариант":>22s}')
    for name, ds in pairs.items():
        wins = sum(d < 0 for d, _, _ in ds)
        losses = sum(d > 0 for d, _, _ in ds)
        its = f'{statistics.median(b for _, b, _ in ds):.0f}/{statistics.median(v for _, _, v in ds):.0f}'
        print(f'{name:18s} {statistics.mean(d for d, _, _ in ds):13.4f} {f"{wins}:{losses}":>6s} {its:>22s}')
    ds = [d for values in pairs.values() for d, _, _ in values]
    wins, losses = sum(d < 0 for d in ds), sum(d > 0 for d in ds)
    p = wilcoxon(ds).pvalue if any(ds) else 1.0
    print(f'итого: пар {len(ds)}, среднее d {statistics.mean(ds):.4f} %, медиана {statistics.median(ds):.4f} %, '
          f'W:L {wins}:{losses}, Уилкоксон p = {p:.2g}')


def best_known(rows):
    # f* из docs/data/best_known.csv; если замер его побил, берётся рекорд замера, чтобы Δ не стала отрицательной.
    known = {(r['instance'], r['graph']): int(r['f_best']) for r in csv.DictReader(open(BEST))}
    best = dict(known)
    for r in rows:
        key = (r['instance'], r['graph'])
        best[key] = min(best.get(key, int(r['f'])), int(r['f']))
    for key in best:
        if best[key] < known.get(key, best[key] + 1):
            print(f'  новый рекорд {key[0]} {key[1]}: f = {best[key]}, внесите его в {os.path.relpath(BEST, ROOT)}')
    return best


def deltas(rows, known=()):
    # (вариант, инстанс, граф, сид) -> (Δ, время, итераций); f* ищется и по known — прогонам других замеров.
    best = best_known(list(rows) + list(known))
    runs = {}
    for r in rows:
        n, m, k = int(r['n']), int(r['m']), int(r['k'])
        f_rand = (n * (n - 1) // 2 - m) / k + m * (1 - 1 / k)
        f_best = best[(r['instance'], r['graph'])]
        delta = (int(r['f']) - f_best) / (f_rand - f_best)
        runs[(r['variant'], r['instance'], r['graph'], r['seed'])] = (delta, float(r['seconds']), int(r['iters']))
    return runs


def score_pairs(runs, variant, base, eps=EPS):
    # (инстанс, граф, сид) -> (вклад качества, вклад времени); S пары — их сумма.
    pairs = {}
    for (v, name, graph, seed), (delta, t, _) in runs.items():
        if v == variant and (base, name, graph, seed) in runs:
            delta_b, t_b, _ = runs[(base, name, graph, seed)]
            pairs[(name, graph, seed)] = (math.log((delta + eps) / (delta_b + eps)), W * math.log(t / t_b))
    return pairs


def report_score(path):
    pairs = score_pairs(deltas(list(csv.DictReader(open(path)))), 'variant', 'base')
    print(f'w = {W}, ε = {EPS:g}; S < 0 — вариант лучше базы')
    print(f'{"инстанс":18s} {"S":>6s} {"качество":>9s} {"время":>6s} {"W:L":>6s}')
    for name in dict.fromkeys(key[0] for key in pairs):
        mine = [v for key, v in pairs.items() if key[0] == name]
        s = [q + t for q, t in mine]
        print(f'{name:18s} {statistics.mean(s):+6.2f} {statistics.mean(q for q, _ in mine):+9.2f} '
              f'{statistics.mean(t for _, t in mine):+6.2f} {f"{sum(x < 0 for x in s)}:{sum(x > 0 for x in s)}":>6s}')
    s = [q + t for q, t in pairs.values()]
    p = wilcoxon(s).pvalue if any(s) else 1.0
    print(f'итого: пар {len(s)}, среднее S {statistics.mean(s):+.3f}, W:L {sum(x < 0 for x in s)}:'
          f'{sum(x > 0 for x in s)}, Уилкоксон p = {p:.2g}')


if __name__ == '__main__':
    args = sys.argv[1:]
    split = args.index('--') if '--' in args else len(args)
    options, variant = args[:split], args[split + 1:]
    name, stage = options[0], options[1]
    score = '--score' in options
    base = next((o.split('=', 1)[1].split() for o in options if o.startswith('--base=')), SCORE_BASE if score else [])
    prefix = [] if score else BASELINE
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f'{name}_{stage}{"_score" if score else ""}.csv')
    if '--force' in options or not os.path.exists(path):
        measure(path, stage, [('base', prefix + base), ('variant', prefix + variant)], score)
    report_score(path) if score else report(path)
