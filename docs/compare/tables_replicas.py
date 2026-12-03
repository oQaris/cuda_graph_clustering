# Таблица tables/replicas.tex и числа tables/numbers_replicas.tex (макросы \Rep…) для повторных графов
# (instances.replica_instances): в четырёх режимах, выбранных до запуска, ещё по len(REPLICA_SEEDS) графов с другими
# seed. Строки — из tables.collect по docs/data/compare/replicas, значения на графе основной выборки (seed 1) — из
# docs/data/compare/summary.csv (его пишет tables.py).
#   python docs/compare/tables_replicas.py
import csv
import os
import statistics
import sys

os.environ['COMPARE_SET'] = 'replicas'
import instances  # noqa: E402
import tables  # noqa: E402
from tables import pdec, up  # noqa: E402

# алгоритм, с которым сравнивается PBILS: CSW при k = 2, A3 при k = 3, N¹ₖ при k = 5 на G(n, p); на зашумлённых
# графах с c = 5 N¹₅ не уложился в лимит на графе основной выборки и на повторных графах не запускался
COMPARED = {2: 'csw', 3: 'a3', 5: 'iin'}
ALGO_TEX = {'csw': 'CSW', 'a3': 'A3', 'iin': r'$\Nik$'}
DIGIT_WORDS = {2: 'Two', 3: 'Three', 5: 'Five'}


def dec(x, digits=3):
    return f'{x:.{digits}f}'.replace('.', '{,}')


def pct(x, ceil=False, floor=False):
    # концы диапазонов разностей в процентах округляются наружу, как в tables.py
    if x == 0:
        return '0'
    digits = 3 if abs(x) < 0.1 else 2
    x = up(x, digits) if ceil else -up(-x, digits) if floor else x
    return f'{x:.{digits}f}'.replace('.', '{,}').replace('-', '$-$')


def regimes():
    out = []
    for n, p, k in instances.REPLICA_GNP:
        out.append({'label': f'$G({n};{pdec(p)})$', 'main': (instances.gnp_name(n, p), k), 'family': f'rep_gnp_p{p}',
                    'k': k, 'word': 'RepGnp' + DIGIT_WORDS[round(10 * p)], 'planted': False})
    for n, c, q in instances.REPLICA_PLANTED:
        out.append({'label': f'$n={n}$, $c={c}$, $q={pdec(q)}$', 'main': (instances.planted_name(n, c, q), c),
                    'family': f'rep_planted_c{c}_q{q}', 'k': c, 'word': 'RepPlanted' + DIGIT_WORDS[c],
                    'planted': True})
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rows = tables.collect()
    f_pl = {x['instance']: x['f_planted'] for x in tables.load('planted')}
    with open(os.path.join(instances.ROOT, 'docs', 'data', 'compare', 'summary.csv'), encoding='utf-8') as fh:
        base = {(r['instance'], int(r['k'])): r for r in csv.DictReader(fh)}
    lines, out = [], {'RepGraphs': len(instances.REPLICA_SEEDS)}
    rep_diff = {}  # разности (f − f_PBILS)/f_PBILS в процентах по повторным графам, по алгоритму
    for reg in regimes():
        k, word = reg['k'], reg['word']
        sel = [r for r in rows.values() if r['family'] == reg['family'] and r['k'] == k]
        assert len(sel) == len(instances.REPLICA_SEEDS), (reg['family'], len(sel))
        assert all(r.get('pbils_f') is not None and r.get('spec') is not None for r in sel), reg['family']
        m = base[reg['main']]
        ratio = [r['pbils_f'] / r['lb'] for r in sel]
        main_ratio = float(m['pbils_f']) / float(m['lb'])
        lo, hi = dec(-up(-min(ratio), 3)), dec(up(max(ratio), 3))
        out.update({word + 'RatioMin': lo, word + 'RatioMax': hi, word + 'RatioMain': dec(main_ratio)})
        # наибольшая из вычисленных оценок — через матрицу знаков на всех повторных графах
        out[word + 'SignBest'] = sum(r['lb'] == r['spec'] for r in sel)
        cells = [reg['label'], str(k), dec(main_ratio), f'{lo}--{hi}']
        if reg['planted']:
            fp = [f_pl[r['instance']] for r in sel]
            out[word + 'PbilsPlanted'] = sum(r['pbils_fmin'] == r['pbils_fmax'] == x for r, x in zip(sel, fp))
            out[word + 'PbilsBelowPlanted'] = sum(r['pbils_fmin'] < x for r, x in zip(sel, fp))
            # (f − L)/L в процентах: на сколько значение PBILS может превосходить оптимум («не более», поэтому вверх)
            out[word + 'ErrMax'] = pct(max(100 * (r['pbils_f'] - r['lb']) / r['lb'] for r in sel), ceil=True)
        alg = COMPARED[k]
        done = [r for r in sel if r.get(alg + '_f') is not None]
        if done:
            diff = sorted(100 * (r[alg + '_f'] - r['pbils_f']) / r['pbils_f'] for r in done)
            if not reg['planted']:
                rep_diff.setdefault(alg, []).extend(diff)
            less, equal, more = sum(d < 0 for d in diff), sum(d == 0 for d in diff), sum(d > 0 for d in diff)
            lo, hi = pct(diff[0], floor=True), pct(diff[-1], ceil=True)
            cells += [ALGO_TEX[alg], str(len(done)), pct(statistics.median(diff)), lo if lo == hi else f'{lo}--{hi}',
                      f'{less}/{equal}/{more}']
            out.update({word + 'Done': len(done), word + 'Less': less, word + 'Equal': equal, word + 'More': more,
                        word + 'DiffMed': pct(statistics.median(diff)), word + 'DiffMin': pct(diff[0], floor=True),
                        word + 'DiffMax': pct(diff[-1], ceil=True)})
            # там, где алгоритм лучше среднего значения PBILS: на скольких графах лучший запуск PBILS не хуже его
            out[word + 'LessFminNotWorse'] = sum(r['pbils_fmin'] <= r[alg + '_f'] for r in done
                                                 if r[alg + '_f'] < r['pbils_f'])
            if reg['planted']:
                out[word + 'AlgPlanted'] = sum(r[alg + '_f'] == f_pl[r['instance']] for r in done)
        else:
            cells += ['---'] * 5
        lines.append(' & '.join(cells) + r' \\')
    # утверждения п. sec:replicas, записанные словами
    for word in ('RepGnpThree', 'RepGnpFive'):
        assert out[word + 'More'] == out[word + 'Done'] == len(instances.REPLICA_SEEDS), word
    for word in ('RepPlantedThree', 'RepPlantedFive'):
        assert out[word + 'PbilsPlanted'] == len(instances.REPLICA_SEEDS), word
    assert out['RepPlantedThreeAlgPlanted'] == out['RepPlantedThreeEqual'] == len(instances.REPLICA_SEEDS)
    assert all(out[w + 'SignBest'] == len(instances.REPLICA_SEEDS) for w in
               ('RepGnpThree', 'RepGnpFive', 'RepPlantedThree', 'RepPlantedFive'))
    # Аннотация и заключение говорят о всех случайных графах от 100 вершин, в том числе повторных: наибольшее
    # превышение CSW над PBILS по графам основной выборки и повторным (AllGnp… — G(n, p), All… — ещё и графы реальных
    # систем); диапазон превышения N¹ₖ по основной выборке (ExcessIin…) покрывает и повторные графы
    def main_diff(alg, fams, k=None):
        return [100 * (float(r[alg + '_f']) - float(r['pbils_f'])) / float(r['pbils_f']) for r in base.values()
                if r['family'].startswith(fams) and (k is None or int(r['k']) == k) and r[alg + '_f'] and r['pbils_f']
                and (r['family'] == 'real' or int(r['n']) >= 100)]
    gnp_csw = main_diff('csw', 'gnp', 2) + rep_diff.get('csw', [])
    out['AllGnpLsTwoDiffMax'] = pct(max(gnp_csw), ceil=True)
    out['AllLsTwoDiffMax'] = pct(max(gnp_csw + main_diff('csw', 'real', 2)), ceil=True)
    iin = main_diff('iin', 'gnp')
    assert min(iin) <= min(rep_diff['iin']) and max(rep_diff['iin']) <= max(iin)
    assert 'a3' not in rep_diff  # A3 на повторных G(n, p) не запускался: границы для A3 не меняются
    tables.write('replicas', '\n'.join(lines) + '\n')
    tables.write('numbers_replicas', ''.join(f'\\newcommand{{\\{name}}}{{{value}}}\n' for name, value in out.items()))
    for name, value in out.items():
        print(name, value)


if __name__ == '__main__':
    main()
