# Таблица приложения tables/planted.tex и числа текста tables/numbers_planted.tex (макросы \Planted…) для зашумлённых
# кластерных графов: строки из tables.collect, f_pl из docs/data/compare/planted.jsonl. Граф без записи (ещё не
# досчитан) не попадает в таблицу и в числа, которым нужна эта запись; количество таких графов печатается в stderr.
#   python docs/compare/tables_planted.py
import math
import os
import sys

import instances
import tables

BIG_N = 1000  # графы, на которых оптимум не ищется
FIG_N = 1000  # n на рис. planted (docs/compare/plot_planted.py): при n = 5000 A3 уложился в лимит только при q = 0,05
C_WORDS = {2: 'Two', 3: 'Three', 5: 'Five'}  # c в именах макросов
N_WORDS = {1000: 'Thousand', 5000: 'FiveThousand'}
ALGO_WORDS = (('csw', 'Csw'), ('a3', 'AThree'), ('iin', 'Iin'))


def algorithms(c):
    # приближённые алгоритмы при k = c: N¹ₖ и алгоритм с локальным поиском (CSW при k = 2, A3 при k = 3)
    return ('iin',) + ((tables.LS_ALGO[c],) if c in tables.LS_ALGO else ())


def planted_rows(rows):
    # строки зашумлённых кластерных графов с полями c, q и f_pl, по возрастанию c, q, n
    meta = {i['name']: i for i in instances.instances()}
    f_pl = {x['instance']: x['f_planted'] for x in tables.load('planted')}
    out = []
    for (name, _), r in rows.items():
        if r['family'].startswith('planted'):
            r.update(c=meta[name]['c'], q=meta[name]['q'], f_pl=f_pl.get(name))
            out.append(r)
    return sorted(out, key=lambda r: (r['c'], r['q'], r['n']))


def lb_final(r):
    # L окончательна: есть записи bounds.jsonl и spectral_bounds.jsonl (ключ spec ставится и при неудаче счёта), а на
    # малых графах ещё ЛП+ и точный перебор. Без спектральных оценок L на этих графах даёт одна упаковка цепей.
    need = ['subset' in r, 'spec' in r]
    if r['n'] <= instances.LP_MAX_N:
        need.append('lp_plus_status' in r)
    if r['n'] <= instances.EXACT_MAX_N:
        need.append('exact_seconds' in r)
    return all(need)


def missing(r):
    # чего ещё нет для строки таблицы
    out = [name for name, ok in (('f_pl', r.get('f_pl') is not None), ('PBILS', r.get('pbils_f') is not None),
                                 ('оценки', 'subset' in r), ('спектральные оценки', 'spec' in r))
           if not ok]
    if r['n'] <= instances.LP_MAX_N and 'lp_plus_status' not in r:
        out.append('ЛП+')
    if r['n'] <= instances.EXACT_MAX_N and 'exact_seconds' not in r:
        out.append('OPT')
    out += [alg for alg in algorithms(r['c']) if alg + '_status' not in r]
    return out


def check(sel):
    # L ≤ OPT ≤ f_pl и L ≤ значения PBILS в каждом запуске; оценки, которых нет в статье, не больше L
    for r in sel:
        opt, f_pl, fmin = r.get('opt'), r.get('f_pl'), r.get('pbils_fmin')
        assert opt is None or f_pl is None or opt <= f_pl, r
        assert opt is None or fmin is None or opt <= fmin, r
        if lb_final(r):
            assert all(r['lb'] <= x for x in (opt, f_pl, fmin) if x is not None), r
            above = [key for key in tables.BOUND_KEYS if r.get(key) is not None and r[key] > r['lb']]
            assert not above, f'{r["instance"]}: оценки {above} больше L = {r["lb"]}'


# ---------- формат ----------

def dec(x, digits):
    return f'{x:.{digits}f}'.replace('.', '{,}')


def down(x, digits):
    # округление вниз: для чисел, которые текст даёт как нижнюю границу («не меньше …»)
    return -tables.up(-x, digits)


def pct(x):
    # процент как верхняя граница («не больше …»): вверх, два знака до 1 %, один знак дальше
    digits = 2 if x < 1 else 1
    return dec(tables.up(x, digits), digits)


def times(x):
    # «в … раз»: целое от 10, иначе один знак (без округления; концы диапазона — times_lo и times_hi)
    return f'{x:.0f}' if x >= 10 else dec(x, 1)


def times_lo(x):
    # нижний конец диапазона «в … раз»: вниз
    return f'{math.floor(x):.0f}' if x >= 10 else dec(down(x, 1), 1)


def times_hi(x):
    # верхний конец диапазона «в … раз»: вверх
    return f'{math.ceil(x):.0f}' if x >= 10 else dec(tables.up(x, 1), 1)


def span(out, word, values, fmt_min, fmt_max):
    out[word + 'Min'] = fmt_min(min(values)) if values else '---'
    out[word + 'Max'] = fmt_max(max(values)) if values else '---'


# ---------- таблица ----------

def table(sel):
    # c, q, n, f_pl, OPT, L, L/f_pl; PBILS: f, t; CSW (c = 2) или A3 (c = 3): f, t; N¹ₖ: f, t
    lines = []
    prev = None
    for r in sel:
        first_c = prev is None or prev['c'] != r['c']
        first_q = first_c or prev['q'] != r['q']
        if prev is not None and first_q:
            lines.append('\\midrule' if first_c else '\\addlinespace')
        ls = tables.LS_ALGO.get(r['c'])
        vals = [str(r['c']) if first_c else '', tables.pdec(r['q']) if first_q else '', tables.num(r['n']),
                tables.num(r['f_pl']), tables.num(r.get('opt')), tables.num(r['lb']), dec(down(r['lb'] / r['f_pl'], 4), 4),
                tables.num(r['pbils_f']), tables.sec(r['pbils_t'])]
        ls_time = tables.run_time(r, ls) if ls else '---'
        if ls == 'a3' and r.get('a3_status') != 'ok' and r.get('a2_status') == 'timeout':
            ls_time = '$>$600'  # A3 начинается с решения A2, а A2 не уложился в лимит
        vals += [tables.num(r.get(ls + '_f')), ls_time] if ls else ['---', '---']
        vals += [tables.num(r.get('iin_f')), tables.run_time(r, 'iin')]
        lines.append(' & '.join(vals) + ' \\\\')
        prev = r
    return '\n'.join(lines) + '\n'


# ---------- числа текста ----------

def numbers(sel):
    out = {'PlantedFigN': tables.num_text(FIG_N)}
    big = [r for r in sel if r['n'] >= BIG_N and r.get('f_pl') is not None]

    # PBILS против f_pl на графах с n ≥ BIG_N
    pb = [r for r in big if r.get('pbils_f') is not None]
    out['PlantedBigPairs'] = len(pb)
    # текст: на всех этих графах PBILS в каждом запуске нашёл решение со значением f_pl
    assert all(r['pbils_fmin'] == r['pbils_fmax'] == r['f_pl'] for r in pb), \
        [(r['instance'], r['pbils_fmin'], r['f_pl']) for r in pb]
    out['PlantedPbilsTimeMax'] = tables.sec(max((r['pbils_t'] for r in pb), default=None), ceil=True)

    # Нижние оценки: L/f_pl («не меньше …», вниз) и гарантированная погрешность PBILS (f − L)/L в процентах («не
    # больше …», вверх), по c и по n
    lb = [r for r in pb if lb_final(r)]
    out['PlantedBoundPairs'] = len(lb)

    def ratio(r):
        return r['lb'] / r['f_pl']

    def err(r):
        return 100 * (r['pbils_f'] - r['lb']) / r['lb']

    for c, word in C_WORDS.items():
        part = [ratio(r) for r in lb if r['c'] == c]
        out[f'PlantedRatioMin{word}'] = dec(down(min(part), 4), 4) if part else '---'
    # текст: L = f_pl, то есть решение PBILS оптимально, ровно на всех графах с c = 2 (и ни на одном с c = 3, 5)
    proved = [r for r in lb if r['lb'] == r['f_pl']]
    assert sorted({r['c'] for r in proved}) == [2] and len(proved) == sum(r['c'] == 2 for r in lb), \
        [(r['instance'], r['lb'], r['f_pl']) for r in lb if r['c'] == 2 and r['lb'] != r['f_pl']]
    out['PlantedOptProved'] = len(proved)
    # текст: при z = 0 оценка через матрицу знаков ни на одном из этих графов не равна f_pl — нужен подбор z
    assert all(r['spec0'] < r['f_pl'] for r in proved), [r['instance'] for r in proved if r['spec0'] >= r['f_pl']]
    out['PlantedErrMax'] = pct(max(map(err, lb))) if lb else '---'
    for n, word in N_WORDS.items():
        part = [err(r) for r in lb if r['n'] == n]
        out[f'PlantedErrMax{word}'] = pct(max(part)) if part else '---'
    # какая оценка даёт L: текст называет только матрицу знаков и упаковку цепей
    assert all(r['lb'] in (r.get('spec'), r.get('p3')) for r in lb), \
        [(r['instance'], r['lb_by']) for r in lb if r['lb'] not in (r.get('spec'), r.get('p3'))]
    chains = [r for r in lb if r.get('p3') == r['lb']]
    out['PlantedSignBest'] = sum(r.get('spec') == r['lb'] for r in lb)
    # текст: у всех таких графов одно и то же q («все они с q = …»)
    assert len({r['q'] for r in chains}) <= 1, sorted({r['q'] for r in chains})
    out['PlantedChainsBestQMax'] = tables.pdec(max(r['q'] for r in chains)) if chains else '---'
    # текст: на остальных графах (они есть) L даёт упаковка цепей
    assert not lb or out['PlantedSignBest'] < len(lb), 'L везде дала матрица знаков: текст об остальных графах устарел'

    # n ≤ EXACT_MAX_N: оптимум против f_pl, PBILS против оптимума
    small = [r for r in sel if r['n'] <= instances.EXACT_MAX_N and 'exact_seconds' in r and r.get('f_pl') is not None
             and r.get('pbils_f') is not None]
    known = [r for r in small if r.get('opt') is not None]
    unknown = [r for r in small if r.get('opt') is None]
    below = [r for r in known if r['opt'] < r['f_pl']]
    out['PlantedSmallPairs'] = len(small)
    out['PlantedSmallKnown'] = len(known)
    out['PlantedSmallOptBelow'] = len(below)
    out['PlantedSmallOptBelowQMin'] = tables.pdec(min(r['q'] for r in below)) if below else '---'
    # текст и подпись табл. tab:planted: оптимум найден на всех малых графах, и PBILS нашёл его в каждом запуске
    assert all(r['pbils_fmax'] == r['opt'] for r in known), [r['instance'] for r in known if r['pbils_fmax'] != r['opt']]
    assert not unknown, f'оптимум не найден на {len(unknown)} малых графах: текст говорит, что найден на всех'
    # текст: из f = f_pl не следует, что найден оптимум (есть графы с OPT < f_pl)
    assert not known or below, 'OPT = f_pl на всех малых графах: текст устарел'

    # Приближённые алгоритмы: на графах с n ≥ BIG_N против f_pl, на малых против OPT; время и во сколько раз дольше
    # PBILS (PBILS на графическом процессоре, алгоритмы на центральном)
    for alg, word in ALGO_WORDS:
        part = [r for r in big if alg in algorithms(r['c']) and alg + '_status' in r]
        ok = [r for r in part if r[alg + '_status'] == 'ok']
        out[f'Planted{word}Pairs'] = len(part)
        out[f'Planted{word}Done'] = len(ok)
        equal = sum(r[alg + '_f'] == r['f_pl'] for r in ok)
        sm = [r for r in known if alg in algorithms(r['c']) and r.get(alg + '_status') == 'ok']
        sm_opt = sum(r[alg + '_f'] == r['opt'] for r in sm)
        if alg == 'iin':
            # текст: значения N¹ₖ больше f_pl в … раза; на малых графах N¹ₖ нашёл оптимум в … из … случаев
            assert all(r['iin_f'] > r['f_pl'] for r in ok)
            span(out, 'PlantedIinRatio', [r['iin_f'] / r['f_pl'] for r in ok], lambda x: dec(down(x, 2), 2),
                 lambda x: dec(tables.up(x, 2), 2))
            out['PlantedSmallIinPairs'] = len(sm)
            out['PlantedSmallIinOpt'] = sm_opt
            continue
        # текст: CSW и A3, где уложились в лимит, дали значение f_pl и считали дольше PBILS; на малых графах — оптимум
        # в … из … случаев
        assert equal == len(ok), (alg, equal, len(ok))
        assert all(r[alg + '_t'] > r['pbils_t'] for r in ok if r.get('pbils_t')), alg
        # текст: где решения A3 нет, A2 не уложился в лимит; CSW на зашумлённых графах с c = 2 получил все решения
        if alg == 'a3':
            assert all(r.get('a2_status') == 'timeout' for r in part if r['a3_status'] != 'ok')
        else:
            assert len(ok) == len(part), alg
        out[f'PlantedSmall{word}Pairs'] = len(sm)
        out[f'PlantedSmall{word}Opt'] = sm_opt
        if alg == 'csw':
            out['PlantedCswEqual'] = equal  # заключение
        span(out, f'Planted{word}Time', [r[alg + '_t'] for r in ok], lambda x: tables.sec(x, floor=True),
             lambda x: tables.sec(x, ceil=True))
        speed = [r[alg + '_t'] / r['pbils_t'] for r in ok if r.get('pbils_t')]
        span(out, f'Planted{word}Speed', speed, times_lo, times_hi)
    return out


def write_planted(rows, out_dir=tables.TABLES):
    # rows — результат tables.collect(); пишет planted.tex и numbers_planted.tex в out_dir и возвращает числа
    sel = planted_rows(rows)
    check(sel)
    ready = [r for r in sel if not missing(r)]
    # таблица приложения и текст рассчитаны на полный набор: все 45 графов досчитаны
    assert len(ready) == len(sel) == 45, (len(ready), len(sel))
    if len(ready) < len(sel):
        counts = {}
        for r in sel:
            for name in missing(r):
                counts[name] = counts.get(name, 0) + 1
        print(f'зашумлённые кластерные графы: в табл. planted не вошли {len(sel) - len(ready)} из {len(sel)} графов; '
              f'не досчитано: ' + ', '.join(f'{name} — {cnt}' for name, cnt in counts.items()), file=sys.stderr)
    out = numbers(sel)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'planted.tex'), 'w', encoding='utf-8') as fh:
        fh.write(table(ready))
    with open(os.path.join(out_dir, 'numbers_planted.tex'), 'w', encoding='utf-8') as fh:
        fh.write(''.join(f'\\newcommand{{\\{name}}}{{{value}}}\n' for name, value in out.items()))
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    out = write_planted(tables.collect())
    print(f'таблицы — {tables.TABLES}: planted.tex, numbers_planted.tex')
    print(out)


if __name__ == '__main__':
    main()
