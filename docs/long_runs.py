# Длинные прогоны: сходится ли алгоритм до улучшений (docs/hypotheses.md) или PBILS оригинала со временем к лучшему
# решению, чем новый. Готовые прогоны пропускаются.
#   python docs/long_runs.py
# Прогон — отдельный процесс bin/cc_gpu с --time-limit и --verbose, рекорд печатается после каждой итерации. Ранний
# останов траекторию не меняет, только обрывает её, поэтому из одного длинного прогона берётся и рекорд к любому
# меньшему бюджету, и итог при «нет рекорда E итераций подряд» для любого E — каким он был бы, если бы алгоритм
# останавливался сам. Создание контекста CUDA (~0,2 с) входит в таймер, одинаково у всех вариантов.
#   docs/data/long_curves.csv  рекорд и время на итерациях, где рекорд улучшился, и на последней
#   docs/data/long_stop.csv    итог раннего останова для каждого E; stopped = 0 — до лимита времени не остановился бы
import csv
import os
import re
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
GPU = os.path.join(ROOT, 'bin', 'cc_gpu')
EDGES = os.path.join(ROOT, 'data', 'real', 'graphs', '{}.edges')
CURVES = os.path.join(ROOT, 'docs', 'data', 'long_curves.csv')
STOPS = os.path.join(ROOT, 'docs', 'data', 'long_stop.csv')

# new — набор правил, ставший умолчанием: явно, чтобы данные воспроизводились при любых умолчаниях
NEW = ['--gww', '0.1', '--tournament', '2', '--ls-depth', '20', '--shuffle-ties', '--ls-batch', '--ls-batch-min', '0.5']
VARIANTS = {'original': ['--original'], 'journal': ['--original', '--gww', '0.1'], 'new': NEW}
GNP = ['--density', '0.33', '--graph-seed', '7']
# (инстанс, флаги графа, k, лимит, с): лимит в 15–30 раз больше, чем у подробной проверки docs/ab_test.py
INSTANCES = [('gnp3000 k3', ['--n', '3000'] + GNP, 3, 30), ('gnp3000 k5', ['--n', '3000'] + GNP, 5, 30),
             ('gnp2000 k8', ['--n', '2000'] + GNP, 8, 30), ('cora k7', ['--edges', EDGES.format('cora')], 7, 30),
             ('citeseer k6', ['--edges', EDGES.format('citeseer')], 6, 30),
             ('amazon_photo k8', ['--edges', EDGES.format('amazon_photo')], 8, 60)]
SEEDS = [1, 2, 3]
STALLS = [6, 30, 100, 300]  # E раннего останова; 6 — по умолчанию
ITER = re.compile(r'^  iter\s+(\d+)\s+record (\d+)\s+stall \d+\s+([\d.]+)s', re.M)


def done():
    if not os.path.exists(STOPS):
        return set()
    return {(r['instance'], r['variant'], r['seed']) for r in csv.DictReader(open(STOPS))}


def append(path, rows):
    fresh = not os.path.exists(path)
    with open(path, 'a', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        if fresh:
            writer.writeheader()
        writer.writerows(rows)


def stop_at(curve, stall_limit):
    # Как Progress::Next: счётчик застоя растёт на итерации без рекорда и обнуляется на рекорде.
    best, stall = None, 0
    for it, record, t in curve:
        stall = 0 if best is None or record < best else stall + 1
        best = record if best is None else min(best, record)
        if stall >= stall_limit:
            return best, it, t, 1
    return best, curve[-1][0], curve[-1][2], 0


for name, graph, k, limit in INSTANCES:
    for seed in SEEDS:
        for variant, flags in VARIANTS.items():
            if (name, variant, str(seed)) in done():
                continue
            cmd = [GPU] + graph + ['--k', str(k), '--seed', str(seed), '--iters', '100000000', '--early-stop',
                                   '100000000', '--time-limit', str(limit), '--verbose'] + flags
            out = subprocess.run(cmd, capture_output=True, text=True).stdout
            curve = [(int(i), int(r), float(t)) for i, r, t in ITER.findall(out)]
            if not curve or 'verified' not in out:
                raise RuntimeError(' '.join(cmd) + '\n' + out[-1000:])
            base = dict(instance=name, variant=variant, seed=seed)
            rows, best = [], None
            for i, (it, record, t) in enumerate(curve):
                if best is None or record < best or i + 1 == len(curve):
                    rows.append(dict(base, iter=it, record=record, t=t))
                best = record if best is None else min(best, record)
            append(CURVES, rows)
            stops = []
            for stall_limit in STALLS:
                f, it, t, stopped = stop_at(curve, stall_limit)
                stops.append(dict(base, stall=stall_limit, f=f, iter=it, t=t, stopped=stopped))
            append(STOPS, stops)
            print(name, seed, variant, len(curve), 'iterations', flush=True)
