# Сводит результаты docs/data/compare/*.jsonl в одну таблицу (docs/data/compare/summary.csv) и строит таблицы LaTeX
# для статьи (docs/compare/article/tables/*.tex). Ни одно число статьи не набирается вручную.
#   python docs/compare/tables.py
import csv
import json
import math
import os
import sys

from instances import EXACT_MAX_N, GNP_DENSITIES, GNP_KS, REAL_GROUPS, RESULTS, ROOT, gnp_name, instances

TABLES = os.path.join(ROOT, 'docs', 'compare', 'article', 'tables')
GNP_MAIN = (100, 200, 500, 1000, 2000, 5000, 10000)
GNP_SMALL = (20, 30, 40)
BOUND_KEYS = ('edges', 'mis', 'subset', 'p3', 't_delta', 'weighted', 'stars', 'stars_k', 'lp', 'lp_plus')
# Приближённые алгоритмы с гарантией по k (N≤k из первых замеров в статье не используется).
APPROX_BY_K = {2: ('iin', 'csw'), 3: ('iin', 'a1', 'a2', 'a3'), 4: ('iin',), 5: ('iin',)}
# Алгоритм с локальным поиском в основных таблицах: CSW при k = 2, A3 при k = 3.
LS_ALGO = {2: 'csw', 3: 'a3'}
ALGO_WORDS = {'iin': 'Iin', 'csw': 'Csw', 'a1': 'AOne', 'a2': 'ATwo', 'a3': 'AThree'}  # имена макросов LaTeX
TOURN_COMMIT = 'be3ebb3'  # коммит PBILS, которым сделаны замеры статьи и выбор размера турнира


def load(name):
    path = os.path.join(RESULTS, name + '.jsonl')
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def collect():
    rows = {}
    meta = {i['name']: i for i in instances()}

    def row(name, k):
        if (name, k) not in rows:
            rows[(name, k)] = {'instance': name, 'k': k, 'family': meta[name]['family'], 'p': meta[name].get('p'),
                               'group': meta[name].get('group'), 'n': meta[name].get('n')}
        return rows[(name, k)]

    for b in load('bounds'):
        for k in meta[b['instance']]['ks']:
            r = row(b['instance'], k)
            kk = b['k'][str(k)]
            r.update(n=b['n'], m=b['m'], edges=kk['trivial'], mis=kk['mis'], subset=kk['peel'])
            if 'star_k' in b:  # звёзды считаются всегда; цепи — если они могут оказаться лучше утв. 1
                r.update(stars=b['star'], stars_k=b['star_k'][str(k)])
            if 'p3' in b:
                r['p3'] = b['p3']
                r['p3_done'] = b['p3_done']
            if 't_over_delta' in b:
                r['t_delta'] = b['t_over_delta']
                r['weighted'] = b['weighted'] if b['weighted'] >= 0 else None
            r['free'] = b['free']
            r['dominated'] = b.get('dominated', {}).get(str(k))
    for name in ('lp', 'lp_plus'):
        for x in load(name):
            r = row(x['instance'], x['k'])
            r[name] = math.ceil(x[name] - 1e-6)
            r[name + '_status'] = x['status']
    for x in load('exact'):
        r = row(x['instance'], x['k'])
        if x['optimal']:
            r['opt'] = x['f']
        r['exact_seconds'] = x['seconds']
    for x in load('approx'):
        r = row(x['instance'], x['k'])
        tag = x['algorithm']
        r[tag + '_status'] = x['status']
        if x['status'] == 'ok':
            r[tag + '_f'] = x['f']
            r[tag + '_t'] = x['seconds']
        for key in ('n', 'm'):
            if r.get(key) is None:
                r[key] = x.get(key)
    for name in os.listdir(RESULTS) if os.path.isdir(RESULTS) else []:
        if name.startswith('pbils') and name.endswith('.jsonl'):
            for x in load(name[:-6]):
                r = row(x['instance'], x['k'])
                r.update(pbils_f=x['f_mean'], pbils_fmin=x['f_min'], pbils_fmax=x['f_max'], pbils_t=x['seconds_mean'],
                         pbils_iters=x['iters_mean'])
    for x in load('spectral'):
        r = row(x['instance'], x['k'])
        r['spectral_f'] = x['f']
    for r in rows.values():
        # CSW на GPU [BR26] — тот же алгоритм: его значение берётся, если версия на CPU не уложилась в лимит
        if r.get('csw_gpu_f') is not None and r.get('csw_f') is None:
            r['csw_f'] = r['csw_gpu_f']
        vals = [r.get(key) for key in BOUND_KEYS if r.get(key) is not None]
        if 'opt' in r:
            vals.append(r['opt'])
        r['lb'] = max(vals) if vals else None
        r['lb_by'] = ','.join(key for key in BOUND_KEYS if r.get(key) is not None and r.get(key) == r['lb'])
        algs = [a for a in APPROX_BY_K.get(r['k'], ()) if r.get(a + '_f') is not None]
        r['approx_f'] = min((r[a + '_f'] for a in algs), default=None)
        r['approx_by'] = ','.join(a for a in algs if r[a + '_f'] == r['approx_f'])
        best = [r.get(key) for key in ('opt', 'pbils_fmin', 'approx_f', 'spectral_f') if r.get(key) is not None]
        r['ub'] = min(best) if best else None
        if r['lb'] is not None and r['ub'] is not None and r['lb'] > r['ub']:
            raise AssertionError(f'нижняя оценка выше решения: {r}')
        # вложения множеств кандидатов: CSW ≤ N¹₂, A1 ≤ N¹₃, A2 ≤ N¹₃, A3 ≤ A2; CSW на GPU и CPU одинаков
        for worse, better in (('iin', 'csw'), ('iin', 'a1'), ('iin', 'a2'), ('a2', 'a3')):
            fw, fb = r.get(worse + '_f'), r.get(better + '_f')
            if fw is not None and fb is not None and fb > fw:
                raise AssertionError(f'{better} хуже {worse}: {r}')
        if r.get('csw_f') is not None and r.get('csw_gpu_f') is not None and r['csw_f'] != r['csw_gpu_f']:
            raise AssertionError(f'CSW на CPU и GPU разошлись: {r}')
        if r.get('csw_status') == 'ok' and r.get('csw_gpu_status') == 'ok':
            r['csw_cpu_gpu'] = r['csw_t'] / r['csw_gpu_t']  # во сколько раз GPU быстрее
    return rows


# ---------- формат ----------

def num(x):
    if x is None:
        return '---'
    s = f'{int(round(x)):,}'.replace(',', '\\,')
    return s


def num_text(x):
    # число в тексте: четырёхзначные числа без разбиения на группы, как «от 1000 вершин»
    return str(int(round(x))) if x is not None and abs(x) < 10000 else num(x)


def up(x, digits):
    # округление вверх до digits знаков: для чисел, которые текст даёт как верхнюю границу («не больше …»)
    scale = 10 ** digits
    return math.ceil(round(x * scale, 6)) / scale


def sec(t, ceil=False):
    if t is None:
        return '---'
    if t < 0.01:
        return '$<$0{,}01'
    digits = 2 if t < 10 else 1 if t < 100 else 0
    if ceil:
        t = up(t, digits)
    return f'{t:.{digits}f}'.replace('.', '{,}')


def ratio(a, b):
    if a is None or b is None or b == 0:
        return '---'
    return f'{a / b:.3f}'.replace('.', '{,}')


def run_time(r, tag):
    st = r.get(tag + '_status')
    return sec(r.get(tag + '_t')) if st == 'ok' else ('$>$600' if st == 'timeout' else '---')


def approx_cells(r):
    # N¹ₖ (значение и время) и алгоритм с локальным поиском: CSW при k = 2, A3 при k = 3, иначе прочерки; последний
    # столбец — время CSW на GPU [BR26].
    out = [num(r.get('iin_f')), run_time(r, 'iin')]
    ls = LS_ALGO.get(r['k'])
    out += [num(r.get(ls + '_f')), run_time(r, ls)] if ls else ['---', '---']
    out += [run_time(r, 'csw_gpu') if r['k'] == 2 else '---']
    return out


def share(a, b, c):
    # (a − b)/c — разрыв между решением и оценкой в рёбрах графа
    if a is None or b is None or not c:
        return '---'
    return f'{(a - b) / c:.3f}'.replace('.', '{,}')


def cells(values):
    out = []
    for v in values:
        if v is not None:
            out.append(v)
    return ' & '.join(out)


def write(name, body):
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, name + '.tex'), 'w', encoding='utf-8') as fh:
        fh.write(body)


def pdec(p):
    return f'{p}'.replace('.', '{,}')


# ---------- таблицы ----------

def table_exact(rows):
    lines = []
    for p in GNP_DENSITIES:
        for n in GNP_SMALL:
            for k in GNP_KS:
                r = rows.get((gnp_name(n, p), k), {})
                lines.append(cells([str(n), pdec(p), str(k), num(r.get('opt')), num(r.get('approx_f')),
                                    num(r.get('pbils_f')), num(r.get('best_comb')), num(r.get('lp')),
                                    num(r.get('lp_plus'))]) + ' \\\\')
            lines.append('\\addlinespace')
    write('exact', '\n'.join(lines[:-1]) + '\n')


def table_bounds(rows, names, label):
    lines = []
    for name, caption in names:
        for k in rows_ks(rows, name):
            r = rows[(name, k)]
            vals = [caption if k == rows_ks(rows, name)[0] else '', str(k)]
            vals += [num(r.get(key)) for key in BOUND_KEYS]
            vals += [num(r.get('pbils_fmin'))]
            lines.append(' & '.join(vals) + ' \\\\')
        lines.append('\\addlinespace')
    write(label, '\n'.join(lines[:-1]) + '\n')


def rows_ks(rows, name):
    return sorted(k for (nm, k) in rows if nm == name)


def table_algorithms(rows, items, label, with_spectral=False):
    lines = []
    for name, caption in items:
        ks = rows_ks(rows, name)
        for k in ks:
            r = rows[(name, k)]
            vals = [caption if k == ks[0] else '', str(k), num(r.get('lb'))]
            vals += approx_cells(r)
            vals += [num(r.get('pbils_f')), sec(r.get('pbils_t')), ratio(r.get('pbils_f'), r.get('lb'))]
            if with_spectral:
                vals += [share(r.get('pbils_f'), r.get('lb'), r.get('m')), num(r.get('spectral_f'))]
            lines.append(cells(vals) + ' \\\\')
        lines.append('\\addlinespace')
    write(label, '\n'.join(lines[:-1]) + '\n')


def table_k3(rows, items, label):
    # При k = 3: A1, A2, A3 (значение и время) и PBILS; items — (ключ графа, первая ячейка, вторая ячейка).
    lines = []
    for name, first, second in items:
        r = rows.get((name, 3))
        if r is None:
            continue
        if first and lines and label.endswith('gnp'):
            lines.append('\\addlinespace')  # новая плотность
        vals = [first, second]
        for alg in ('a1', 'a2', 'a3'):
            vals += [num(r.get(alg + '_f')), run_time(r, alg)]
        vals += [num(r.get('pbils_f'))]
        lines.append(cells(vals) + ' \\\\')
    write(label, '\n'.join(lines) + '\n')


BOUND_NAMES = {'edges': 'утв.~\\ref{pr:edges}', 'mis': 'утв.~\\ref{pr:mis}', 'subset': 'утв.~\\ref{pr:subset}',
               'p3': 'утв.~\\ref{pr:p3}', 't_delta': 'утв.~\\ref{pr:wedge}', 'weighted': 'утв.~\\ref{pr:weighted}',
               'stars': '$\\sum(r_i-1)$', 'stars_k': '$\\sum\\sigma_k(r_i)$', 'lp': 'ЛП', 'lp_plus': 'ЛП+'}
FAMILIES = (('gnp_p0.1', '$p=0{,}1$'), ('gnp_p0.3', '$p=0{,}3$'), ('gnp_p0.5', '$p=0{,}5$'), ('real', 'реальные'))


def table_best_counts(rows):
    # Сколько раз каждая оценка равна лучшей из вычисленных (при равенстве засчитывается всем).
    counts = {key: {fam: 0 for fam, _ in FAMILIES} for key in BOUND_KEYS}
    totals = {fam: 0 for fam, _ in FAMILIES}
    for r in rows.values():
        vals = {key: r[key] for key in BOUND_KEYS if r.get(key) is not None}
        if not vals or r['family'] not in totals:
            continue
        totals[r['family']] += 1
        best = max(vals.values())
        for key, v in vals.items():
            counts[key][r['family']] += v == best
    lines = [' & '.join([BOUND_NAMES[key]] + [str(counts[key][fam]) for fam, _ in FAMILIES]) + ' \\\\'
             for key in BOUND_KEYS]
    lines += ['\\midrule', ' & '.join(['пар $(G,k)$'] + [str(totals[fam]) for fam, _ in FAMILIES]) + ' \\\\']
    write('best_counts', '\n'.join(lines) + '\n')


# Подписи графов для табл. «Графы реальных систем»: что вершины и рёбра, ключи литературы (источник и хранилище).
GRAPH_INFO = {
    'karate': ('члены клуба карате, общение вне клуба', 'Zac77,Pei'),
    'dolphins': ('афалины, частые совместные появления', 'Lus03,Pei'),
    'polbooks': ('книги о политике США, совместные покупки', 'Kre,Pei'),
    'football': ('команды NCAA, игры сезона 2000~г.', 'GN02,Pei'),
    'sp_primary_school': ('ученики и учителя начальной школы, контакты', 'Ste11,Pei'),
    'polblogs': ('политические блоги США, ссылки; наибольшая компонента', 'AG05,Pei'),
    'cora': ('статьи по машинному обучению, цитирование', 'Sen08,Shc18'),
    'citeseer': ('научные статьи, цитирование', 'Sen08,Shc18'),
    'twitch_ru': ('русскоязычные стримеры Twitch, взаимная подписка', 'RAS21'),
    'runet_as': ('автономные системы российских организаций, связь по BGP', 'CAIDA,Luc13'),
    'lastfm_asia': ('пользователи LastFM из Азии, взаимная подписка', 'RS20'),
    'gtfs_spb': ('остановки наземного транспорта С.-Петербурга, соседние в рейсе', 'GTFSspb'),
    'osm_omsk': ('перекрёстки дорог Омска, участки дорог', 'OSM,Boe17'),
    'tolokers': ('исполнители Толоки, общее задание', 'PKDBP23,LPU23'),
    'gtfs_moscow': ('остановки наземного транспорта Москвы, соседние в рейсе', 'GTFSmsk'),
    'pubmed': ('статьи PubMed о диабете, цитирование', 'Nam12,Shc18'),
    'osm_spb': ('перекрёстки дорог С.-Петербурга', 'OSM,Boe17'),
    'osm_moscow': ('перекрёстки дорог Москвы', 'OSM,Boe17'),
    'questions': ('пользователи Яндекс Кью, ответ на вопрос', 'PKDBP23'),
    'artnet': ('пользователи Шедеврума, дружба', 'BPP25'),
    'city_roads_m': ('участки дорог города (Яндекс Карты), переезд', 'BPP25'),
    'city_roads_l': ('то же, другой город', 'BPP25'),
    'city_reviews': ('авторы отзывов (Яндекс Карты), общие организации', 'BPP25'),
    'ogbn_arxiv': ('статьи arXiv по информатике, цитирование', 'Hu20,Pei'),
    'wiki_talk_ru': ('участники русской Википедии, страницы обсуждения; 2-ядро', 'SK16,Pei'),
    'osm_moscow_service': ('перекрёстки дорог Москвы со служебными проездами', 'OSM,Boe17'),
    'ruwiki_clickstream': ('статьи русской Википедии, переходы; 3-ядро', 'WMF'),
}


def table_graphs(rows):
    lines = ['\\begin{tabular}{l p{7.2cm} rr l}', '\\toprule',
             'граф & вершины и рёбра & $n$ & $m$ & источник \\\\', '\\midrule']
    for group, (names, _) in REAL_GROUPS.items():
        for name in names:
            r = rows.get((name, 2), {})
            text, cites = GRAPH_INFO[name]
            lines.append(f'{name.replace("_", chr(92) + "_")} & {text} & {num(r.get("n"))} & {num(r.get("m"))} & '
                         f'\\cite{{{cites}}} \\\\')
        lines.append('\\addlinespace')
    lines = lines[:-1] + ['\\bottomrule', '\\end{tabular}']
    write('graphs', '\n'.join(lines) + '\n')


def fmt_ratio(x, ceil=False):
    return f'{up(x, 2) if ceil else x:.2f}'.replace('.', '{,}')


def tournament():
    # Выбор размера турнира PBILS: T = 2 (вариант) против T = 5 (база) по величине S из docs/ab_test.py на одних и тех
    # же графах и сидах. f* — из docs/data/best_known.csv на коммите замеров TOURN_COMMIT, то есть тот снимок, на
    # котором турнир выбирался (2026-11-20); рабочий файл с более поздними рекордами числа статьи не меняет.
    import contextlib
    import io
    import statistics
    import subprocess
    import tempfile
    sys.path.insert(0, os.path.join(ROOT, 'docs'))
    import ab_test
    snapshot = subprocess.run(['git', '-C', ROOT, 'show', f'{TOURN_COMMIT}:docs/data/best_known.csv'],
                              capture_output=True, text=True, check=True).stdout
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8') as fh:
        fh.write(snapshot)
    ab_test.BEST = fh.name
    path = os.path.join(ROOT, 'docs', 'data', 'ab', 'tourn_full_score.csv')
    with open(path, encoding='utf-8') as fh, contextlib.redirect_stdout(io.StringIO()):
        s = [q + t for q, t in ab_test.score_pairs(ab_test.deltas(list(csv.DictReader(fh))), 'variant', 'base').values()]
    p = ab_test.wilcoxon(s).pvalue
    return {'TournPairs': len(s), 'TournWins': sum(x < 0 for x in s),
            'TournMean': f'{statistics.mean(s):.3f}'.replace('.', '{,}').replace('-', '$-$'),
            'TournPValue': f'{p:.3f}'.replace('.', '{,}')}


def b2(n):
    # B_2(n): наименьшее число пар внутри кластеров при разбиении n вершин на два кластера
    return math.comb(n // 2, 2) + math.comb(n - n // 2, 2)


def write_numbers_experiment(rows, out, gnp, real, roads, dec3):
    # Числа раздела «Вычислительный эксперимент»: gnp — G(n, p) от 100 вершин, roads — графы дорог и транспортных сетей.
    def span(values, fmt, word):
        out[word + 'Min'] = fmt(min(values)) if values else '---'
        out[word + 'Max'] = fmt(max(values)) if values else '---'

    def one(x):
        return f'{x:.1f}'.replace('.', '{,}')

    def whole(x):
        return num(x)

    def names(sel):
        return ', '.join(r['instance'].replace('_', '\\_') for r in sorted(sel, key=lambda r: r['n']))

    # N¹ₖ против PBILS на графах реальных систем: во сколько раз значение больше
    iin = [r['iin_f'] / r['pbils_f'] for r in real if r.get('iin_f') is not None and r.get('pbils_f')]
    out['RealIinPairs'] = len(iin)
    out['RealIinWorse'] = sum(x > 1 for x in iin)
    span(iin, dec3, 'RealIinP')
    # CSW и A3 против PBILS на графах реальных систем: равные и худшие значения; (f − L)/m на графах дорог
    for k, word_k in ((2, 'Two'), (3, 'Three')):
        ls = LS_ALGO[k]
        sel = [r for r in real if r['k'] == k and r.get(ls + '_f') is not None and r.get('pbils_f')]
        out[f'RealLs{word_k}Equal'] = sum(r[ls + '_f'] == r['pbils_f'] for r in sel)
        out[f'RealLs{word_k}WorseList'] = names(r for r in sel if r[ls + '_f'] > r['pbils_f'])
        # наибольшее отставание от PBILS в единицах (f − L)/m, то есть (f − f_PBILS)/m, и граф, где оно получено
        worst = max(sel, key=lambda r: (r[ls + '_f'] - r['pbils_f']) / r['m'], default=None)
        out[f'RealLs{word_k}GapWorseMax'] = dec3((worst[ls + '_f'] - worst['pbils_f']) / worst['m']) if worst else '---'
        out[f'RealLs{word_k}GapWorseGraph'] = worst['instance'].replace('_', '\\_') if worst else '---'
        rd = [r for r in roads if r['k'] == k and r.get(ls + '_f') is not None and r.get('lb') is not None]
        for key, word in ((ls, ALGO_WORDS[ls]), ('pbils', 'Pbils' + word_k)):
            span([(r[key + '_f'] - r['lb']) / r['m'] for r in rd], dec3, 'RoadGap' + word)
    # A1, A2, A3 при k = 3 в табл. k3_gnp и k3_real
    k3 = [r for r in gnp + real if r['k'] == 3]
    a1 = [r for r in k3 if r.get('a1_f') is not None and r.get('a2_f') is not None and r.get('a3_f') is not None]
    out['AOnePairs'] = len(a1)
    out['AOneBelowATwo'] = sum(r['a1_f'] < r['a2_f'] for r in a1)
    out['AOneAboveAThree'] = sum(r['a1_f'] > r['a3_f'] for r in a1)
    a2 = [r for r in k3 if r.get('a2_f') is not None and r.get('iin_f') is not None]
    out['ATwoIinPairs'] = len(a2)
    out['ATwoBelowIin'] = sum(r['a2_f'] < r['iin_f'] for r in a2)
    span([r['a2_f'] / r['a3_f'] for r in real if r['k'] == 3 and r.get('a3_f') and r['n'] >= 2708], fmt_ratio,
         'RealATwoAThree')
    # Время: спуск LS₃ в A3, N¹₂, CSW и A3 против PBILS, CSW на GPU против PBILS на той же карте
    ls3 = [r['a3_t'] - r['a2_t'] for r in rows.values() if r.get('a3_t') is not None and r.get('a2_t') is not None]
    out['LsThreeMaxTime'] = sec(max(ls3, default=None), ceil=True)
    out['IinTwoMaxTime'] = sec(max((r['iin_t'] for r in rows.values() if r['k'] == 2 and r.get('iin_t') is not None),
                                   default=None), ceil=True)
    # графы от 1000 вершин, где запускалась наша реализация CSW (уложилась в лимит или превысила его)
    out['CswRunPairs'] = sum(r['k'] == 2 and r['n'] >= 1000 and r.get('csw_status') in ('ok', 'timeout')
                             for r in rows.values())
    span([r['csw_t'] / r['pbils_t'] for r in real if r['k'] == 2 and r.get('csw_t') and r.get('pbils_t')
          and r['n'] >= 33227], one, 'CswPbilsReal')
    span([r[LS_ALGO[r['k']] + '_t'] / r['pbils_t'] for r in gnp if r['k'] in LS_ALGO and r['n'] >= 1000
          and r.get(LS_ALGO[r['k']] + '_t') and r.get('pbils_t')], lambda x: f'{x:.0f}', 'GnpLsTime')
    gp = [r['csw_gpu_t'] / r['pbils_t'] for r in rows.values() if r.get('csw_gpu_t') and r.get('pbils_t')
          and r['n'] >= 1000]
    out['CswGpuPbilsMin'] = one(min(gp)) if gp else '---'
    out['CswGpuPbilsMax'] = f'{max(gp):.0f}' if gp else '---'
    a3t = [r for r in real if r['k'] == 3 and r.get('a3_t') is not None and r.get('pbils_t') and r['n'] >= 2708]
    out['RealAThreeTimePairs'] = len(a3t)
    out['RealAThreeFaster'] = sum(r['a3_t'] < r['pbils_t'] for r in a3t)
    # Пары внутри кластеров против рёбер при k = 2; спектральное деление против CSW и доля рёбер между его частями
    span([b2(r['n']) / r['m'] for r in real if r['k'] == 2 and r['n'] >= 2708], whole, 'RealPairEdge')
    sc = [r for r in real if r['k'] == 2 and r.get('spectral_f') is not None and r.get('csw_f') is not None]
    better = [r for r in sc if r['spectral_f'] < r['csw_f']]
    out['SpectralCswPairs'] = len(sc)
    out['SpectralCswBetter'] = len(better)
    out['SpectralCswBetterList'] = names(better)
    out['SpectralMissingList'] = names(r for r in real if r['k'] == 2 and r.get('spectral_f') is None)
    # ρ = Σ C(|Vᵢ|, 2) − m + 2·(рёбра между частями) и Σ C(|Vᵢ|, 2) ≥ B₂(n): доля рёбер между частями не больше этой
    cut = [(r['spectral_f'] - b2(r['n']) + r['m']) / (2 * r['m']) for r in roads
           if r['k'] == 2 and r.get('spectral_f') is not None]
    out['SpectralRoadCutMax'] = one(up(100 * max(cut), 1)) if cut else '---'


def write_numbers(rows):
    # Числа, которые текст статьи берёт из данных: \newcommand{\Имя}{значение}.
    out = {}
    small = [r for r in rows.values() if r['family'].startswith('gnp') and r.get('n') and r['n'] <= EXACT_MAX_N]
    known = [r for r in small if r.get('opt') is not None]
    out['ExactPairs'] = len(small)
    out['ExactKnown'] = len(known)
    out['ExactPbilsOpt'] = sum(r.get('pbils_fmin') == r['opt'] for r in known)
    out['ExactPbilsMeanOpt'] = sum(r.get('pbils_f') == r['opt'] for r in known)
    ratios = [r['approx_f'] / r['opt'] for r in known if r.get('approx_f') is not None and r['opt'] > 0]
    out['ExactApproxMin'] = fmt_ratio(min(ratios)) if ratios else '---'
    out['ExactApproxMax'] = fmt_ratio(max(ratios), ceil=True) if ratios else '---'
    out['ExactApproxOpt'] = sum(r.get('approx_f') == r['opt'] for r in known)
    for alg, word in ALGO_WORDS.items():
        rs = [r[alg + '_f'] / r['opt'] for r in known if r.get(alg + '_f') is not None and r['opt'] > 0]
        out[f'Exact{word}Max'] = fmt_ratio(max(rs)) if rs else '---'
        out[f'Exact{word}Opt'] = sum(r.get(alg + '_f') == r['opt'] for r in known)
        out[f'Exact{word}Pairs'] = sum(r.get(alg + '_f') is not None for r in known)
    out['ExactLpPlusOpt'] = sum(r.get('lp_plus') == r['opt'] for r in known)
    ex = rows.get((gnp_name(40, 0.1), 2), {})
    out.update(ExLp=num(ex.get('lp')), ExEdges=num(ex.get('edges')), ExLpPlus=num(ex.get('lp_plus')),
               ExOpt=num(ex.get('opt')))
    lp_rows = [r for r in rows.values() if r.get('lp') is not None]
    out['LpRows'] = len(lp_rows)
    out['LpBelowEdges'] = sum(r['lp'] < r['edges'] for r in lp_rows)
    out['LpPlusStrict'] = sum(r.get('lp_plus', 0) > max(r['lp'], r['edges']) for r in lp_rows)
    out['LpTimeCount'] = sum(r.get('lp_status') != 'ok' for r in lp_rows)
    out['LpPlusTimeCount'] = sum(r.get('lp_plus_status') not in (None, 'ok') for r in lp_rows)
    # то же среди случаев, где решение ни ЛП, ни ЛП+ не остановлено по лимиту времени
    lp_ok = [r for r in lp_rows if r.get('lp_status') == 'ok' and r.get('lp_plus_status') == 'ok']
    out['LpOkRows'] = len(lp_ok)
    out['LpPlusStrictOk'] = sum(r['lp_plus'] > max(r['lp'], r['edges']) for r in lp_ok)
    out['LpBelowEdgesOk'] = sum(r['lp'] < r['edges'] for r in lp_ok)
    names = {0.1: 'One', 0.3: 'Three', 0.5: 'Five'}
    gnp = [r for r in rows.values() if r['family'].startswith('gnp') and r['n'] >= 100]
    def excess(sel, key):
        # на сколько процентов значение алгоритма больше значения PBILS (среднего по запускам)
        return [100 * (r[key] - r['pbils_f']) / r['pbils_f'] for r in sel if r.get(key) and r.get('pbils_f')]

    for p, word in names.items():
        sel = [r for r in gnp if r['p'] == p]
        for prefix, key, part in (('Excess', 'approx_f', sel), ('ExcessIin', 'iin_f', sel),
                                  ('ExcessLs', 'approx_f', [r for r in sel if r['k'] in LS_ALGO])):
            exc = excess(part, key)
            out[f'{prefix}{word}Min'] = f'{min(exc) + 0:.0f}'.replace('-0', '0') if exc else '---'
            out[f'{prefix}{word}Max'] = f'{max(exc) + 0:.0f}'.replace('-0', '0') if exc else '---'
        gaps = [r['pbils_f'] / r['lb'] for r in sel if r.get('pbils_f') and r.get('lb') and r['n'] >= 200]
        out[f'Gap{word}Min'] = fmt_ratio(min(gaps)) if gaps else '---'
        out[f'Gap{word}Max'] = fmt_ratio(max(gaps)) if gaps else '---'
    # То же по всем плотностям: N¹ₖ против PBILS и f/L для PBILS (аннотация и заключение)
    exc = excess(gnp, 'iin_f')
    out['ExcessIinMin'] = f'{min(exc) + 0:.0f}'.replace('-0', '0') if exc else '---'
    out['ExcessIinMax'] = f'{max(exc) + 0:.0f}'.replace('-0', '0') if exc else '---'
    gaps = [r['pbils_f'] / r['lb'] for r in gnp if r.get('pbils_f') and r.get('lb') and r['n'] >= 200]
    out['GapGnpMin'] = fmt_ratio(min(gaps)) if gaps else '---'
    out['GapGnpMax'] = fmt_ratio(max(gaps)) if gaps else '---'
    # Наибольшее n, при котором алгоритм уложился в лимит, по плотностям: диапазон «от … до …» или одно число.
    for alg, k, word in [('iin', k, 'Iin' + w) for k, w in zip(GNP_KS, ('Two', 'Three', 'Four', 'Five'))] + \
            [('csw', 2, 'Csw'), ('a1', 3, 'AOne'), ('a2', 3, 'ATwo')]:
        done = {}
        for r in gnp:
            if r['k'] == k and r.get(alg + '_status') == 'ok':
                done[r['p']] = max(done.get(r['p'], 0), r['n'])
        lo = num_text(min(done.values())) if done else '---'
        hi = num_text(max(done.values())) if done else '---'
        out[f'MaxN{word}'] = f'${lo}$' if lo == hi else f'${lo}$--${hi}$'
    out['PbilsMaxTimeGnp'] = sec(max((r['pbils_t'] for r in gnp if r.get('pbils_t')), default=None), ceil=True)
    hundred = [r['pbils_f'] / r['lb'] for r in gnp if r['n'] == 100 and r.get('pbils_f') and r.get('lb')]
    out['GapHundredMin'] = fmt_ratio(min(hundred)) if hundred else '---'
    out['GapHundredMax'] = fmt_ratio(max(hundred)) if hundred else '---'
    real = [r for r in rows.values() if r['family'] == 'real']
    def dec3(x):
        return f'{x:.3f}'.replace('.', '{,}')

    both_real = [r for r in real if r.get('approx_f') is not None and r.get('pbils_f')]
    ratio_np = [r['approx_f'] / r['pbils_f'] for r in both_real]
    out['RealNPMin'] = dec3(min(ratio_np)) if ratio_np else '---'
    out['RealNPMax'] = dec3(max(ratio_np)) if ratio_np else '---'
    out['RealApproxWorse'] = sum(x > 1 for x in ratio_np)
    out['RealApproxBetter'] = sum(x < 1 for x in ratio_np)
    out['RealApproxPairs'] = len(ratio_np)
    roads = [r for r in real if r['instance'].startswith(('osm_', 'gtfs_', 'city_roads')) and r.get('pbils_f')]
    per_k = [r['iin_f'] / r['pbils_f'] / r['k'] for r in roads if r.get('iin_f') is not None]
    out['RoadNPkMin'] = dec3(min(per_k)) if per_k else '---'
    out['RoadNPkMax'] = dec3(max(per_k)) if per_k else '---'
    for alg in LS_ALGO.values():
        rs = [r[alg + '_f'] / r['pbils_f'] for r in roads if r.get(alg + '_f') is not None]
        out[f'Road{ALGO_WORDS[alg]}PMin'] = dec3(min(rs)) if rs else '---'
        out[f'Road{ALGO_WORDS[alg]}PMax'] = dec3(max(rs)) if rs else '---'
    for k, word in ((2, 'Two'), (3, 'Three'), (5, 'Five')):
        sel = [r for r in real if r['k'] == k]
        out[f'RealPairs{word}'] = len(sel)
        for alg in APPROX_BY_K[k]:
            out[f'RealDone{ALGO_WORDS[alg]}{word}'] = sum(r.get(alg + '_status') == 'ok' for r in sel)
    gap = [(r['pbils_f'] - r['lb']) / r['m'] for r in real if r.get('pbils_f') and r.get('lb') and r['n'] >= 2708]
    out['RealGapEdgesMin'] = fmt_ratio(min(gap)) if gap else '---'
    out['RealGapEdgesMax'] = fmt_ratio(max(gap)) if gap else '---'
    ratio_big = [r['pbils_f'] / r['lb'] for r in real if r.get('pbils_f') and r.get('lb') and r['n'] >= 2708]
    out['RealRatioMax'] = f'{up(max(ratio_big), 3):.3f}'.replace('.', '{,}') if ratio_big else '---'
    spec = [r for r in real if r['k'] == 2 and r.get('spectral_f') is not None and r.get('pbils_f')]
    better = sorted((r for r in spec if r['spectral_f'] < r['pbils_f']), key=lambda r: r['n'])
    out['SpectralPairs'] = len(spec)
    out['SpectralBetter'] = len(better)
    out['SpectralBetterList'] = ', '.join(r['instance'].replace('_', '\\_') for r in better)
    slow = [r for r in real if r.get('pbils_t') and r['pbils_t'] >= 3600]
    out['PbilsLimitList'] = ', '.join(f"{r['instance'].replace('_', chr(92) + '_')} при $k={r['k']}$" for r in slow)
    out['PbilsMaxTimeReal'] = sec(max((r['pbils_t'] for r in real if r.get('pbils_t')), default=None), ceil=True)
    # Алгоритм с локальным поиском (CSW при k = 2, A3 при k = 3) против PBILS: число графов, где он лучше, и разность
    # (f − f_PBILS)/f_PBILS в процентах; на G(n, p) — графы от 100 вершин.
    def pct(x, ceil=False, floor=False):
        # концы диапазонов разностей округляются наружу: текст даёт их и как границы («не более чем на …»)
        digits = 3 if abs(x) < 0.1 else 2
        x = up(x, digits) if ceil else -up(-x, digits) if floor else x
        return f'{x:.{digits}f}'.replace('.', '{,}').replace('-', '$-$')

    for fam, word_f in (('gnp', 'Gnp'), ('real', 'Real')):
        for k, word_k in ((2, 'Two'), (3, 'Three')):
            ls = LS_ALGO[k]
            sel = [r for r in rows.values() if r['family'].startswith(fam) and r['k'] == k and r.get(ls + '_f')
                   and r.get('pbils_f') and (fam == 'real' or r['n'] >= 100)]
            diff = sorted((100 * (r[ls + '_f'] - r['pbils_f']) / r['pbils_f'], r['n'], r['instance']) for r in sel)
            better = sorted((d for d in diff if d[0] < 0), key=lambda d: d[1])
            out[f'{word_f}Ls{word_k}Pairs'] = len(diff)
            out[f'{word_f}Ls{word_k}Better'] = len(better)
            out[f'{word_f}Ls{word_k}DiffMin'] = pct(diff[0][0], floor=True) if diff else '---'
            out[f'{word_f}Ls{word_k}DiffMax'] = pct(diff[-1][0], ceil=True) if diff else '---'
            out[f'{word_f}Ls{word_k}BetterList'] = ', '.join(d[2].replace('_', '\\_') for d in better)
    # наибольшее превышение значения PBILS по G(n, p) от 100 вершин и графам реальных систем вместе (аннотация: «не
    # более чем на …», поэтому вверх)
    for k, word_k in ((2, 'Two'), (3, 'Three')):
        ls = LS_ALGO[k]
        diff = [100 * (r[ls + '_f'] - r['pbils_f']) / r['pbils_f'] for r in gnp + real
                if r['k'] == k and r.get(ls + '_f') and r.get('pbils_f')]
        out[f'Ls{word_k}DiffMax'] = pct(max(diff), ceil=True) if diff else '---'
    # CSW на GPU [BR26] против CSW на CPU: во сколько раз быстрее на G(n, p) от 1000 вершин и медленнее на больших
    # графах реальных систем
    speed = [r['csw_cpu_gpu'] for r in gnp if r.get('csw_cpu_gpu') and r['n'] >= 1000]
    out['CswGpuFasterMin'] = f'{min(speed):.1f}'.replace('.', '{,}') if speed else '---'
    out['CswGpuFasterMax'] = f'{max(speed):.0f}' if speed else '---'
    slow = [1 / r['csw_cpu_gpu'] for r in real if r.get('csw_cpu_gpu') and r['n'] >= 33227]
    out['CswGpuSlowerMin'] = f'{min(slow):.0f}' if slow else '---'
    out['CswGpuSlowerMax'] = f'{max(slow):.0f}' if slow else '---'
    write_numbers_experiment(rows, out, gnp, real, roads, dec3)
    out.update(tournament())
    lines = [f'\\newcommand{{\\{name}}}{{{value}}}' for name, value in out.items()]
    write('numbers', '\n'.join(lines) + '\n')
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rows = collect()
    for r in rows.values():
        comb = [r.get(key) for key in BOUND_KEYS[:8] if r.get(key) is not None]
        r['best_comb'] = max(comb) if comb else None
    os.makedirs(RESULTS, exist_ok=True)
    keys = sorted({key for r in rows.values() for key in r})
    with open(os.path.join(RESULTS, 'summary.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for key in sorted(rows):
            w.writerow(rows[key])
    table_exact(rows)
    table_graphs(rows)
    for p in GNP_DENSITIES:
        items = [(gnp_name(n, p), num(n)) for n in GNP_MAIN if (gnp_name(n, p), 2) in rows]
        table_algorithms(rows, items, f'gnp_p{p}')
    for group, (names, _) in REAL_GROUPS.items():
        items = [(name, name.replace('_', '\\_')) for name in names if (name, 2) in rows]
        table_algorithms(rows, items, f'real_{group}', with_spectral=True)
    k3_gnp = [(gnp_name(n, p), pdec(p) if n == GNP_MAIN[0] else '', num(n)) for p in GNP_DENSITIES for n in GNP_MAIN]
    table_k3(rows, k3_gnp, 'k3_gnp')
    k3_real = [(name, name.replace('_', '\\_'), num(rows.get((name, 3), {}).get('n')))
               for names, _ in REAL_GROUPS.values() for name in names]
    table_k3(rows, k3_real, 'k3_real')
    bound_items = [(gnp_name(n, p), f'{num(n)}, {pdec(p)}') for p in GNP_DENSITIES for n in (100, 1000, 10000)
                   if (gnp_name(n, p), 2) in rows]
    table_bounds(rows, bound_items, 'bounds_gnp')
    real_small = [(name, name.replace('_', '\\_')) for name in REAL_GROUPS['small'][0] if (name, 2) in rows]
    table_bounds(rows, real_small, 'bounds_real')
    table_best_counts(rows)
    numbers = write_numbers(rows)
    print(f'строк в сводке: {len(rows)}; таблицы — {TABLES}')
    print(numbers)


if __name__ == '__main__':
    main()
