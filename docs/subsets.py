# Все подмножества четырёх принятых гипотез (docs/hypotheses.md) на подробном наборе docs/ab_test.py.
#   python docs/subsets.py
# Подмножество, уже снятое раньше одной из проверок журнала, берётся из её файла (у всех прогонов одни инстансы и
# сиды, а база и повторы сочетания совпадают между файлами в 72 и 80 парах из 80). Остальные решаются заново, только
# вариант, и дописываются в docs/data/ab/subsets.csv; готовые пропускаются. Итог — d каждого подмножества против
# базы и против полного сочетания, попарно по (инстанс, граф, сид), с критерием Уилкоксона.
import csv
import itertools
import os
import statistics
import sys

from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))
from ab_test import BASELINE, OUT, STAGES, solve  # noqa: E402

PARTS = {'t2': ['--tournament', '2'], 'depth': ['--ls-depth', '20'], 'ties': ['--shuffle-ties'],
         'batch': ['--ls-batch', '--ls-batch-min', '0.5']}
# (подмножество, файл журнала, сторона) — уже снятые подмножества
KNOWN = [((), 'combo_full', 'base'), (('t2',), 't2_full', 'variant'), (('depth',), 'h5_depth_20_full', 'variant'),
         (('ties',), 'h6_shuffle_ties_full', 'variant'), (('batch',), 'h7_batch_min_0.5_full', 'variant'),
         (('t2', 'depth', 'ties', 'batch'), 'combo_full', 'variant'),
         (('t2', 'depth', 'ties'), 'loo_no_batch_full', 'variant'),
         (('t2', 'depth', 'batch'), 'loo_no_shuffle_full', 'variant')]
DATA = os.path.join(OUT, 'subsets.csv')
FIELDS = ['subset', 'instance', 'graph', 'seed', 'f', 'iters', 'seconds']


def label(subset):
    return '+'.join(subset) if subset else 'база'


def load():
    runs = {}  # подмножество -> {(инстанс, граф, сид): (f, итераций)}
    for subset, name, side in KNOWN:
        for r in csv.DictReader(open(os.path.join(OUT, name + '.csv'))):
            if r['variant'] == side:
                runs.setdefault(subset, {})[(r['instance'], r['graph'], r['seed'])] = (int(r['f']), int(r['iters']))
    if os.path.exists(DATA):
        for r in csv.DictReader(open(DATA)):
            subset = tuple(r['subset'].split('+')) if r['subset'] else ()
            runs.setdefault(subset, {})[(r['instance'], r['graph'], r['seed'])] = (int(r['f']), int(r['iters']))
    return runs


def measure(subset):
    flags = [flag for part in subset for flag in PARTS[part]]
    fresh = not os.path.exists(DATA)
    with open(DATA, 'a', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        if fresh:
            writer.writeheader()
        for name, graphs, k, limit, seeds in STAGES['full']:
            for graph, instance in graphs:
                _, _, runs = solve(instance, k, seeds, BASELINE + flags, limit)
                for seed, f, it, s in runs:
                    writer.writerow(dict(subset='+'.join(subset), instance=name, graph=graph, seed=seed, f=f, iters=it,
                                         seconds=s))
            out.flush()
    print('measured', label(subset), flush=True)


def compare(runs, subset, reference):
    pairs = [(runs[subset][key][0] - f) / f * 100 for key, (f, _) in runs[reference].items()]
    wins, losses = sum(d < 0 for d in pairs), sum(d > 0 for d in pairs)
    p = wilcoxon(pairs).pvalue if any(pairs) else 1.0
    return statistics.mean(pairs), wins, losses, p


def main():
    subsets = [tuple(c) for size in range(len(PARTS) + 1) for c in itertools.combinations(PARTS, size)]
    runs = load()
    for subset in subsets:
        if len(runs.get(subset, {})) < len(runs[()]):
            measure(subset)
            runs = load()
    full = tuple(PARTS)
    header = ['d к базе, %', 'W:L', 'p', 'd к полному, %', 'W:L', 'p']
    widths = [12, 6, 8, 15, 6, 8]
    print(f'{"подмножество":22s} ' + ' '.join(f'{h:>{w}s}' for h, w in zip(header, widths)))
    for subset in sorted(subsets, key=lambda s: compare(runs, s, ())[0]):
        d0, w0, l0, p0 = compare(runs, subset, ())
        d1, w1, l1, p1 = compare(runs, subset, full)
        print(f'{label(subset):22s} {d0:12.4f} {f"{w0}:{l0}":>6s} {p0:8.2g} {d1:15.4f} {f"{w1}:{l1}":>6s} {p1:8.2g}')


if __name__ == '__main__':
    main()
