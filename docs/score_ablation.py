# Вклад правил алгоритма в score качество×время при раннем останове (docs/hypotheses.md, «Score качество×время»).
#   python docs/score_ablation.py                      замер недостающего и отчёт
#   python docs/score_ablation.py --report             только отчёт
#   python docs/score_ablation.py --early-stop=E[,E…]  то же при останове после E итераций без рекорда
# Каждое правило добавляется к PBILS оригинала (--original) и сравнивается с ним. S, инстансы и сиды — как в
# docs/ab_test.py --score, полная стадия.
# Без --early-stop — останов по умолчанию (E = 6). С ним каждый вариант идёт один раз при наибольшем E с лимитом
# времени LIMIT и --verbose, а итог при меньших E берётся из траектории: ранний останов её не меняет, только обрывает
# (как в docs/long_runs.py).
#   docs/data/score_full.csv       E = 6 по умолчанию
#   docs/data/score_full_eE.csv    --early-stop=E
import csv
import os
import statistics
import sys

from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))
from ab_test import EPS, STAGES, deltas, score_pairs, solve  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
FIELDS = ['instance', 'graph', 'n', 'm', 'k', 'variant', 'seed', 'f', 'iters', 'seconds']
EPS_COARSE = 1e-3  # если выводы при нём те же, неточность f* на них не влияет
LIMIT = 120  # с, потолок прогона при --early-stop; если обе стороны пары упёрлись в него, это равное время
ORIGINAL = ['--original']
RULES = {'gww': ['--gww', '0.1'], 'ties': ['--shuffle-ties'], 'batch': ['--ls-batch']}
VARIANTS = {'original': ORIGINAL, **{'+' + rule: ORIGINAL + flags for rule, flags in RULES.items()}}


def path(stall):
    return os.path.join(DATA, f'score_full_e{stall}.csv' if stall else 'score_full.csv')


def stop_at(curve, stall):
    # Итог прогона при останове после stall итераций без рекорда: (f, итераций, время); без такой итерации — последняя.
    it, record, _, t = next((point for point in curve if point[2] >= stall), curve[-1])
    return record, it, t


def append(out_path, rows):
    fresh = not os.path.exists(out_path)
    with open(out_path, 'a', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        if fresh:
            writer.writeheader()
        writer.writerows(rows)


def measure(stalls):
    # stalls пуст — останов по умолчанию. Иначе прогон при наибольшем E; его файл пишется последним и служит меткой
    # готовности.
    top = max(stalls, default=None)
    stop = ['--early-stop', str(top), '--time-limit', str(LIMIT), '--verbose'] if stalls else None
    done = set()
    if os.path.exists(path(top)):
        done = {(r['graph'], r['instance'], r['variant']) for r in csv.DictReader(open(path(top)))}
    for name, graphs, k, _, seeds in STAGES['full']:
        for graph, instance in graphs:
            for variant, flags in VARIANTS.items():
                if (graph, name, variant) in done:
                    continue
                n, m, runs = solve(instance, k, seeds, flags, stop=stop)
                base = dict(instance=name, graph=graph, n=n, m=m, k=k, variant=variant)
                if not stalls:
                    append(path(None), [dict(base, seed=seed, f=f, iters=it, seconds=s) for seed, f, it, s in runs])
                    continue
                # Время прогона решатель снимает после копирования с устройства, на 1–2 мс позже последней итерации.
                for seed, f, it, s, curve in runs:
                    f_top, it_top, t_top = stop_at(curve, top)
                    if (f_top, it_top) != (f, it) or abs(t_top - s) > 0.01:
                        raise RuntimeError(f'{name} {graph} {variant} сид {seed}: траектория расходится с итогом')
                for stall in stalls:
                    append(path(stall), [dict(base, seed=seed, **dict(zip(('f', 'iters', 'seconds'),
                                                                          stop_at(curve, stall))))
                                         for seed, *_, curve in runs])
            print(f'  {name} {graph} done', flush=True)


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvalues[i] * (len(pvalues) - rank)))
        adjusted[i] = running
    return adjusted


def report(stall, eps, top=None):
    # f* — общий для всех E: при меньшем E прогон — начало той же траектории, так что рекорды файла top не хуже.
    rows = list(csv.DictReader(open(path(stall))))
    runs = deltas(rows, csv.DictReader(open(path(top))) if top else ())
    names = [name for name, *_ in STAGES['full'] if any(r['instance'] == name for r in rows)]
    print(f'\nE = {stall or 6}, ε = {eps:g}; S < 0 — первый вариант лучше второго; по инстансам — среднее S')
    if stall:
        capped = [r['instance'] for r in rows if float(r['seconds']) >= LIMIT]
        print(f'упёрлись в лимит {LIMIT} с: {len(capped)} прогонов из {len(rows)}' +
              ''.join(f'; {name} {capped.count(name)}' for name in names if name in capped))
    print(f'{"сравнение":24s} {"S":>6s} {"кач.":>6s} {"время":>6s} {"W:L":>7s} {"p":>8s} {"p Holm":>8s}  ' +
          ' '.join(f'{name.split()[0][:7]:>7s}' for name in names))
    lines = []
    for rule in RULES:
        pairs = score_pairs(runs, '+' + rule, 'original', eps)
        s = {key: q + t for key, (q, t) in pairs.items()}
        per = [statistics.mean([v for key, v in s.items() if key[0] == name] or [float('nan')]) for name in names]
        lines.append((f'original +{rule}', s, statistics.mean(q for q, _ in pairs.values()),
                      statistics.mean(t for _, t in pairs.values()), per, wilcoxon(list(s.values())).pvalue))
    for (label, s, q, t, per, p), p_holm in zip(lines, holm([line[-1] for line in lines])):
        wins = f'{sum(v < 0 for v in s.values())}:{sum(v > 0 for v in s.values())}'
        mean = statistics.mean(s.values())
        print(f'{label:24s} {mean:+6.2f} {q:+6.2f} {t:+6.2f} {wins:>7s} {p:8.1e} {p_holm:8.1e}  ' +
              ' '.join(f'{x:+7.2f}' for x in per))


if __name__ == '__main__':
    option = next((o.split('=', 1)[1] for o in sys.argv[1:] if o.startswith('--early-stop=')), '')
    stalls = sorted({int(e) for e in option.split(',') if e})
    if '--report' not in sys.argv:
        measure(stalls)
    for stall in stalls or [None]:
        for eps in (EPS, EPS_COARSE):
            report(stall, eps, max(stalls, default=None))
