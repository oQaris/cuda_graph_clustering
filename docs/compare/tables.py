# Сводит результаты docs/data/compare/*.jsonl в одну таблицу (docs/data/compare/summary.csv, для английской статьи
# summary_en.csv) и строит таблицы LaTeX для статьи (docs/compare/article/tables/*.tex, с --lang en — для английской
# статьи docs/compare/article_en). Ни одно число статьи не набирается вручную.
#   python docs/compare/tables.py [--lang en]
import argparse
import csv
import json
import math
import os
import sys

from instances import (EXACT_MAX_N, GNP_DENSITIES, GNP_KS, LP_MAX_N, REAL_GROUPS, RESULTS, ROOT, SEEDS, gnp_name,
                       instances, planted_name)
from run import PBILS_LIMIT, PBILS_RUNS

GNP_MAIN = (100, 200, 500, 1000, 2000, 5000, 10000)
GNP_SMALL = (20, 30, 40)
PREV_KEYS = ('edges', 'mis', 'subset', 'p3', 't_delta', 'weighted', 'stars', 'stars_k', 'lp', 'lp_plus')
# Спектральная оценка через матрицу знаков со сдвигом диагонали (docs/compare/sign_shift.py)
BOUND_KEYS = PREV_KEYS + ('spec',)
# Оценки статьи: через подмножество вершин (она не меньше оценки через число рёбер), упаковка цепей, ЛП+, через
# матрицу знаков. Лучшая оценка L — наибольшая из них или OPT; collect проверяет, что на G(n, p) и графах реальных
# систем она равна наибольшей из всех оценок BOUND_KEYS. Оценка Доната и Хоффмана (dh, spectral_bounds.py) в статью не
# входит: collect проверяет, что она больше L только на city_roads_l и не больше чем на 1, а check_connectivity_bound —
# что там она не больше оценки (eq:conn) через связность графа (текст п. sec:spectral).
LB_KEYS = ('subset', 'p3', 'lp_plus', 'spec')
DH_ABOVE_L = {'city_roads_l'}
# Столбцы табл. tab:bounds и tab:boundsreal (приложение): четыре оценки статьи
TABLE_KEYS = LB_KEYS
BOUNDS_FIG_K = 3  # k на рис. bounds_gnp и bounds_time (docs/compare/plot_bounds.py)


def main_family(r):
    # G(n, p) и графы реальных систем; зашумлённые кластерные графы (planted_*) в эти выборки не входят
    return r['family'].startswith(('gnp', 'real'))


def bound_ratio(r, key):
    # Отношение оценки к OPT, а если он неизвестен, — к значению PBILS (среднему по запускам); отрицательная оценка
    # заменяется нулём. На G(n, p) с известным OPT среднее значение PBILS равно OPT.
    den = r['opt'] if r.get('opt') is not None else r.get('pbils_f')
    if r.get(key) is None or not den:
        return None
    return max(r[key], 0) / den
# Приближённые алгоритмы с гарантией по k (N≤k из первых замеров в статье не используется).
APPROX_BY_K = {2: ('iin', 'csw'), 3: ('iin', 'a1', 'a2', 'a3'), 4: ('iin',), 5: ('iin',)}
# Алгоритм с локальным поиском в основных таблицах: CSW при k = 2, A3 при k = 3.
LS_ALGO = {2: 'csw', 3: 'a3'}
ALGO_WORDS = {'iin': 'Iin', 'csw': 'Csw', 'a1': 'AOne', 'a2': 'ATwo', 'a3': 'AThree'}  # имена макросов LaTeX


def load(name):
    path = os.path.join(RESULTS, name + '.jsonl')
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


# Повторные запуски (docs/compare/repeat.py, stats.py). В английской статье значение и время PBILS — средние по
# REPEAT_RUNS запускам конфигурации статьи, время приближённых алгоритмов — среднее по REPEAT_APPROX повторам; русская
# статья построена по прежним замерам. COMPARE_PARTIAL=1 допускает неполные данные (проверка по ходу кампании).
REPEAT = {'ru': False, 'en': True}
REPEAT_RUNS = 30
REPEAT_APPROX = 10
REPEAT_GPU = ('csw_cuda', 'a3_cuda', 'iin_cuda')
REPEAT_CPU = {'csw': (2,), 'a2': (3,), 'a3': (3,), 'iin': (4,)}  # A3 на CPU — A2 и LS_3 из его ответа
REPEAT_ACTIVE = False
# Абляция: вариант и его имя в макросах; в табл. tab:ablation печатается только сравнение с PBILS (ABLATION_PRINTED) —
# сравнения с собственными вариантами в статью не идут, решение авторов. Ничьи по номеру вершины сравниваются только при
# n ≤ SHUFFLE_MAX_N — на больших графах случайных ничьих нет и прогоны совпадают с прогонами статьи
ABLATION = (('original', 'BR'), ('t5', 'TFive'), ('no_gww', 'NoGww'), ('index_ties', 'IndexTies'))
ABLATION_PRINTED = ('original',)
SHUFFLE_MAX_N = 32767
ABLATION_MAX_REAL_N = 50405
ROADS = ('osm_', 'gtfs_', 'city_roads')  # графы дорог и транспортных сетей — по началу имени
# Влияние вероятности возмущения δ (табл. tab:delta): значение δ и его имя в макросах; классы графов таблицы
DELTA_WORDS = {0.05: 'DFive', 0.1: 'DTen', 0.2: 'DTwenty'}
ITER_MAX = 100


def mean(xs):
    return sum(xs) / len(xs)


def apply_repeat(rows):
    import stats
    partial = os.environ.get('COMPARE_PARTIAL') == '1'
    runs, _ = stats.pbils_runs('ours')
    assert set(runs) <= set(rows), set(runs) - set(rows)
    missing = []
    for key, r in rows.items():
        rs = runs.get(key)
        if 'pbils_f' not in r or rs is None or len(rs) < REPEAT_RUNS:
            if 'pbils_f' in r:
                missing.append(key + ('pbils',))
            continue
        assert len(rs) == REPEAT_RUNS, key
        f, t = [x['f'] for x in rs], [x['seconds'] for x in rs]
        r.update(pbils_f=mean(f), pbils_fmin=min(f), pbils_fmax=max(f), pbils_t=mean(t), pbils_tmax=max(t),
                 pbils_times=t, pbils_iters=mean([x['iters'] for x in rs]), pbils_runs_f=f,
                 pbils_runs_iters=[x['iters'] for x in rs])
    timing = stats.approx_timing()
    for key, r in rows.items():
        algs = REPEAT_GPU + tuple(a for a, ks in REPEAT_CPU.items() if r['k'] in ks)
        for alg in algs:
            if r.get(alg + '_status') != 'ok':
                continue
            e = timing.get(key + (alg,))
            if e is None or len(e['t']) < REPEAT_APPROX:
                missing.append(key + (alg,))
                continue
            assert len(e['t']) == REPEAT_APPROX, (key, alg)
            r[alg + '_t'], r[alg + '_times'] = e['t_mean'], list(e['t'])
            if alg == 'a3_cuda':  # A2 на GPU — первая часть того же запуска
                assert all(x['a2_f'] == r['a2_cuda_f'] for x in e['runs']), key
                r.update(a2_cuda_t=mean([x['a2_seconds'] for x in e['runs']]),
                         ls3_cuda_t=mean([x['ls_seconds'] for x in e['runs']]))
    if missing:
        assert partial, f'нет повторных запусков: {len(missing)}, например {missing[:5]}'
        print(f'предупреждение: повторных запусков нет на {len(missing)} парах и алгоритмах', file=sys.stderr)


def collect():
    rows = {}
    meta = {i['name']: i for i in instances()}

    def row(name, k):
        if (name, k) not in rows:
            m = meta[name]
            rows[(name, k)] = {'instance': name, 'k': k, 'family': m['family'], 'p': m.get('p'), 'c': m.get('c'),
                               'q': m.get('q'), 'seed': m.get('seed'), 'group': m.get('group'), 'n': m.get('n')}
        return rows[(name, k)]

    # bounds_free.jsonl (docs/compare/bounds_free.py): те же оценки с --free on на графах, где bin/bounds пропустил
    # упаковку цепей как заведомо не лучшую; такие строки заменяют строки bounds.jsonl целиком
    forced = {b['instance']: b for b in load('bounds_free')}
    for b in load('bounds'):
        if b['instance'] in forced:
            assert b.get('free') == 'dominated', b['instance']
            b = forced[b['instance']]
        for k in meta[b['instance']]['ks']:
            r = row(b['instance'], k)
            kk = b['k'][str(k)]
            r.update(n=b['n'], m=b['m'], edges=kk['trivial'], mis=kk['mis'], subset=kk['peel'],
                     subset_t=kk['peel_seconds'])
            if 'star_k' in b:  # звёзды считаются всегда; цепи — если они могут оказаться лучше утв. 1
                r.update(stars=b['star'], stars_k=b['star_k'][str(k)])
            if 'p3' in b:
                r['p3'] = b['p3']
                r['p3_done'] = b['p3_done']
                r['p3_t'] = b['p3_seconds']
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
            r[name + '_t'] = x['seconds']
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
            if tag == 'a3_cuda':  # A2 на GPU — первая часть того же запуска
                r.update(a2_cuda_f=x['a2_f'], a2_cuda_t=x['a2_seconds'], ls3_cuda_t=x['ls_seconds'])
        for key in ('n', 'm'):
            if r.get(key) is None:
                r[key] = x.get(key)
    for name in os.listdir(RESULTS) if os.path.isdir(RESULTS) else []:
        if name.startswith('pbils') and name.endswith('.jsonl'):
            for x in load(name[:-6]):
                r = row(x['instance'], x['k'])
                # учтённые запуски — последние PBILS_RUNS (первый из четырёх отбрасывается, run.py)
                measured = x['runs'][-PBILS_RUNS:]
                r.update(pbils_f=x['f_mean'], pbils_fmin=x['f_min'], pbils_fmax=x['f_max'], pbils_t=x['seconds_mean'],
                         pbils_iters=x['iters_mean'], pbils_tmax=max(run['seconds'] for run in measured),
                         pbils_times=[run['seconds'] for run in measured])
    for x in load('spectral'):
        r = row(x['instance'], x['k'])
        r['spectral_f'] = x['f']
    for x in load('spectral_bounds'):
        # время счёта собственных значений без чтения графа: для оценки Доната и Хоффмана — две матрицы (L и d̄I − A),
        # для оценки через матрицу знаков — одна; значения ищутся один раз для всех k
        sec_dh = [x[kind].get('seconds') if x.get(kind, {}).get('status') == 'ok' else None for kind in ('lap', 'shift')]
        sec_sign = x['sign'].get('seconds') if x.get('sign', {}).get('status') == 'ok' else None
        for k, b in x['k'].items():
            row(x['instance'], int(k)).update(dh=b['dh'], dh_lap=b['dh_lap'], dh_shift=b['dh_shift'], spec0=b['sign'],
                                              dh_t=None if None in sec_dh else sum(sec_dh), spec0_t=sec_sign)
    # λ₁(J + Diag z), подтверждённое инерцией X − σI (docs/compare/check_sign_shift.py): без подтверждения оценка со
    # сдвигом диагонали в L не входит
    certified = {c['instance'] for c in load('sign_shift_cert')
                 if all(v['pd_certified'] for v in c.values() if isinstance(v, dict) and 'pd_certified' in v)
                 and any(isinstance(v, dict) and 'pd_certified' in v for v in c.values())}
    for x in load('sign_shift'):
        # оценка через матрицу знаков со сдвигом диагонали (docs/compare/sign_shift.py): z из метода Бёрера–Монтейро,
        # время — метод Бёрера–Монтейро и наименьшее собственное значение J + Diag z, без чтения графа; при z = 0 она
        # совпадает с оценкой spectral_bounds.jsonl. На графах, где подбор z продолжали с сохранённого решения, время —
        # сумма по всем запускам (warm_legs — запуски до последнего)
        legs = x.get('warm_legs', [])
        assert (x['instance'] in WARM_GRAPHS) == bool(legs) and len(legs) <= 2, \
            f'текст п. sec:exp-bounds: два или три запуска подбора z на графах WARM_GRAPHS: {x["instance"]}'
        spec_t = x['seconds'] + sum(leg['seconds'] for leg in legs)
        # текст п. sec:setup: значение подтверждено на всех графах
        assert x['instance'] in certified, f'λ₁(J + Diag z) не подтверждено: {x["instance"]}'
        for k, b in x['k'].items():
            r = row(x['instance'], int(k))
            assert b['sign'] == r['spec0'], (x['instance'], k)
            # текст п. sec:setup: оценка при z = 0 не больше подтверждённой оценки с подбором z
            assert b['sign'] <= b['shift'], (x['instance'], k)
            r.update(spec=b['shift'], spec_t=spec_t, spec_method=x['method'])
    global REPEAT_ACTIVE
    REPEAT_ACTIVE = REPEAT[LANG]
    if REPEAT_ACTIVE:
        apply_repeat(rows)
    apply_limit_rule(rows)
    for r in rows.values():
        # L — лучшая из оценок LB_KEYS или OPT; lb_prev — лучшая из оценок PREV_KEYS (без спектральных) или OPT
        for name, keys in (('lb', LB_KEYS), ('lb_prev', PREV_KEYS)):
            vals = [r[key] for key in keys if r.get(key) is not None] + ([r['opt']] if 'opt' in r else [])
            r[name] = max(vals) if vals else None
        # Оценки, которых нет в статье, не больше L: на G(n, p) и графах реальных систем это утверждает текст, на
        # других семействах расхождение печатается
        if r.get('subset') is not None and r.get('edges') is not None and r['subset'] < r['edges']:
            raise AssertionError(f'оценка через подмножество вершин меньше оценки через число рёбер: {r}')
        vals = [r[key] for key in BOUND_KEYS if r.get(key) is not None] + ([r['opt']] if 'opt' in r else [])
        lb_all = max(vals) if vals else None
        if lb_all != r['lb']:
            above = [key for key in BOUND_KEYS if r.get(key) is not None and r[key] > (r['lb'] or 0)]
            if main_family(r):
                raise AssertionError(f'L по оценкам LB_KEYS меньше наибольшей оценки ({above}): {r}')
            print(f'предупреждение: {r["instance"]}, k = {r["k"]}: оценки {above} больше L = {r["lb"]}',
                  file=sys.stderr)
        # оценка Доната и Хоффмана больше L только на графах DH_ABOVE_L и не больше чем на 1
        if r.get('dh') is not None and r['lb'] is not None and r['dh'] > r['lb']:
            assert r['instance'] in DH_ABOVE_L and r['dh'] - r['lb'] <= 1, (r['instance'], r['k'], r['dh'], r['lb'])
        r['lb_by'] = ','.join(key for key in BOUND_KEYS if r.get(key) is not None and r.get(key) == r['lb'])
        algs = [a for a in APPROX_BY_K.get(r['k'], ()) if r.get(a + '_f') is not None]
        r['approx_f'] = min((r[a + '_f'] for a in algs), default=None)
        r['approx_by'] = ','.join(a for a in algs if r[a + '_f'] == r['approx_f'])
        best = [r.get(key) for key in ('opt', 'pbils_fmin', 'approx_f', 'spectral_f', 'csw_cuda_f', 'a3_cuda_f')
                if r.get(key) is not None]
        r['ub'] = min(best) if best else None
        if r['lb'] is not None and r['ub'] is not None and r['lb'] > r['ub']:
            raise AssertionError(f'нижняя оценка выше решения: {r}')
        # вложения множеств кандидатов: CSW ≤ N¹₂, A1 ≤ N¹₃, A2 ≤ N¹₃, A3 ≤ A2; CSW на GPU и CPU одинаков
        for worse, better in (('iin', 'csw'), ('iin', 'a1'), ('iin', 'a2'), ('a2', 'a3')):
            fw, fb = r.get(worse + '_f'), r.get(better + '_f')
            if fw is not None and fb is not None and fb > fw:
                raise AssertionError(f'{better} хуже {worse}: {r}')
        # наши реализации на GPU (approx_gpu.cu) дают те же значения, что на CPU
        for gpu, cpu in (('csw_cuda', 'csw'), ('a3_cuda', 'a3'), ('a2_cuda', 'a2'), ('iin_cuda', 'iin')):
            if r.get(gpu + '_f') is not None and r.get(cpu + '_f') is not None:
                assert r[gpu + '_f'] == r[cpu + '_f'], (r['instance'], r['k'], gpu, cpu)
        # лучший при этом k приближённый алгоритм (apx, см. APX), все на GPU: CSW (k = 2), A3 (k = 3), N¹ₖ (k ≥ 4)
        tag = APX[r['k']]
        r.update(apx=tag, apx_status=r.get(tag + '_status'), apx_f=r.get(tag + '_f'), apx_t=r.get(tag + '_t'))
    return rows


# Лучший приближённый алгоритм при данном k, все в наших реализациях на GPU: CSW (k = 2), A3 (k = 3), N¹ₖ (k ≥ 4)
APX = {2: 'csw_cuda', 3: 'a3_cuda', 4: 'iin_cuda', 5: 'iin_cuda'}
APX_LS = (2, 3)  # k, при которых приближённый алгоритм — CSW или A3 (с локальным поиском)
LIMIT_ALGOS = ('iin', 'csw', 'a1', 'a2', 'csw_cuda', 'a3_cuda', 'iin_cuda')


def apply_limit_rule(rows):
    # П. sec:setup: на G(n, p) и зашумлённых кластерных графах алгоритм, превысивший лимит хотя бы на одном графе, при
    # том же семействе (p или c, q) и k не учитывается на графах с этим и большим n (run.py их и не запускает, кроме
    # уже посчитанных раньше, — они получают статус dropped). A3 следует за A2.
    first = {}
    for r in rows.values():
        if r['family'] != 'real':
            for alg in LIMIT_ALGOS:
                if r.get(alg + '_status') == 'timeout':
                    key = (r['family'], r['k'], alg)
                    first[key] = min(first.get(key, math.inf), r['n'])
    for r in rows.values():
        if r['family'] == 'real':
            continue
        for alg in LIMIT_ALGOS:
            if r['n'] >= first.get((r['family'], r['k'], alg), math.inf) and r.get(alg + '_status') == 'ok':
                for tag in (alg, 'a3') if alg == 'a2' else (alg,):
                    r[tag + '_status'] = 'dropped' if tag == alg else 'skipped'
                    r.pop(tag + '_f', None)
                    r.pop(tag + '_t', None)


def config_name(r):
    # набор параметров графа: имя графа с seed 1
    if r['family'].startswith('gnp'):
        return gnp_name(r['n'], r['p'])
    if r['family'].startswith('planted'):
        return planted_name(r['n'], r['c'], r['q'])
    return r['instance']


# Величины, которые считаются на каждом графе и усредняются по графам набора (таблицы и рисунки): отношение f/L для
# PBILS, отношения оценок к OPT или значению PBILS (bound_ratio), превышение значений алгоритмов над значением PBILS, %.
def derived(r):
    out = {}
    if r.get('pbils_f') and r.get('lb'):
        out['pbils_ratio'] = r['pbils_f'] / r['lb']
    for key in LB_KEYS:
        out['ratio_' + key] = bound_ratio(r, key)
    for alg in ('iin', 'csw', 'a1', 'a2', 'a3', 'apx'):
        if r.get(alg + '_f') is not None and r.get('pbils_f'):
            out['excess_' + alg] = 100 * (r[alg + '_f'] - r['pbils_f']) / r['pbils_f']
    return out


def aggregate(rows):
    # Строки таблиц и точки рисунков: на G(n, p) и зашумлённых кластерных графах — средние по графам набора
    # параметров (ключ — имя графа с seed 1 и k), на графах реальных систем — сами строки. Числовая величина
    # усредняется, если она есть на всех графах набора; статус алгоритма — ok, если он уложился в лимит на всех
    # графах, timeout, если хотя бы на одном превысил лимит (или его решение не учитывается по apply_limit_rule).
    groups = {}
    for r in rows.values():
        groups.setdefault((config_name(r), r['k']), []).append(r)
    agg = {}
    for key, rs in groups.items():
        rs = [dict(r, **derived(r)) for r in rs]
        if rs[0]['family'] == 'real':
            agg[key] = rs[0]
            continue
        assert len(rs) == len(SEEDS), (key, len(rs))
        a = {f: rs[0][f] for f in ('family', 'p', 'c', 'q', 'n', 'group', 'k')}
        a.update(instance=key[0], graphs=len(rs))
        fields = {f for r in rs for f, v in r.items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool) and f not in a and f != 'seed'}
        for f in fields:
            vals = [r.get(f) for r in rs]
            a[f] = sum(vals) / len(vals) if None not in vals else None
        for f in {f for r in rs for f in r if f.endswith('_status')}:
            st = [r.get(f) for r in rs]
            a[f] = ('ok' if all(s == 'ok' for s in st) else 'timeout' if any(s in ('timeout', 'dropped') for s in st)
                    else next(s for s in st if s is not None))
        agg[key] = a
    return agg


# ---------- язык ----------

# графы, на которых подбор z продолжали с сохранённого решения (sign_shift.py --warm)
WARM_GRAPHS = ('city_reviews', 'ogbn_arxiv', 'wiki_talk_ru', 'ruwiki_clickstream')
# Язык статьи: каталог в docs/compare и перевод строки в файлах таблиц (None — как принято в ОС; английская статья —
# копия проекта Overleaf, там LF)
ARTICLES = {'ru': ('article', None), 'en': ('article_en', '\n')}
LANG = 'ru'
# Имя нашего алгоритма в английской статье (макрос \ALG в tables/numbers.tex и подпись рис. bounds_gnp); PBILS — исходный
# алгоритм Моршинина
ALG_NAME = 'PBILS-GWW'
# Строки таблиц и макросов текста. Перечни list… — тройки: между элементами, между двумя, перед последним из трёх и
# более (listing); в английском тексте все перечни — «A and B», «A, B, and C».
EN_LIST = (', ', ' and ', ', and ')
TEXT = {
    'ru': {
        'dec': '{,}', 'dec_plain': ',',  # десятичная запятая: в TeX и mathtext, в подписях делений осей
        'times': ('раз', 'раза'),  # «в 5 раз», «в 2 раза», «в 1,5 раза» (times_word)
        'list': (', ', ' и ', ' и '), 'list_and': (' и ', ' и ', ' и '), 'list_comma': (', ', ', ', ', '),
        'except': ', кроме {}',
        'at_k': '{name} при $k={k}$',
        'graphs_head': 'граф & вершины и рёбра & $n$ & $m$ & источник',
        'a1_better': ': на графе из {n} вершин, где разность равна {diff}',
        'iin_by_p': ('при всех~$p$', 'в зависимости от~$p$'),  # граница N¹ₖ одна для всех p или зависит от p
        'csw_slow': '{name}, где время CSW меньше на {pct}\\,\\%',
        'road_all': 'всех {total} графах', 'road_some': '{fast} из {total} графов',
        'road_a3': ', в том числе на {where} дорог и транспортных сетей; на этих графах и значение A3 меньше значения'
                   ' PBILS',
        'over_k': 'при $k={k}$ на {names}', 'over_k_join': ', а ',
        'over_none': '; на этих парах CSW и A3 не получили решений',
        'over_note': '; из них {algs} получил решение на {names}{tail}',
        'over_all': ', и оно лучше решения PBILS', 'over_no': ', и оно хуже решения PBILS',
        'over_some': ', и оно лучше решения PBILS только на {}',
        'big_none': '{alg} не уложился{limit} ни на одном', 'big_few': '{alg} уложился{limit} только на {names}',
        'big_many': '{alg} уложился{limit} на {count} из них',
        'big_limit': (' в лимит', ''), 'big_join': ', ',  # «в лимит» — только в первой части
        'sign_z': ', а с подобранным $z$ она не меньше оценки~\\eqref{eq:edges} на всех этих графах',
        'gnp_where': '$G(100;{p})$ при $k={k}$',
        'all_p': 'все',
        'graphs': {
            'karate': 'члены клуба карате, общение вне клуба',
            'dolphins': 'афалины, частые совместные появления',
            'polbooks': 'книги о политике США, совместные покупки',
            'football': 'команды NCAA, игры сезона 2000~г.',
            'sp_primary_school': 'ученики и учителя начальной школы, контакты',
            'polblogs': 'политические блоги США, ссылки; наибольшая компонента',
            'cora': 'статьи по машинному обучению, цитирование',
            'citeseer': 'научные статьи, цитирование',
            'twitch_ru': 'русскоязычные стримеры Twitch, взаимная подписка',
            'runet_as': 'автономные системы российских организаций, связь по BGP',
            'lastfm_asia': 'пользователи LastFM из Азии, взаимная подписка',
            'gtfs_spb': 'остановки наземного транспорта С.-Петербурга, соседние в рейсе',
            'osm_omsk': 'перекрёстки дорог Омска, участки дорог',
            'tolokers': 'исполнители Толоки, общее задание',
            'gtfs_moscow': 'остановки наземного транспорта Москвы, соседние в рейсе',
            'pubmed': 'статьи PubMed о диабете, цитирование',
            'osm_spb': 'перекрёстки дорог С.-Петербурга',
            'osm_moscow': 'перекрёстки дорог Москвы',
            'questions': 'пользователи Яндекс Кью, ответ на вопрос',
            'artnet': 'пользователи Шедеврума, дружба',
            'city_roads_m': 'участки дорог города (Яндекс Карты), переезд',
            'city_roads_l': 'то же, другой город',
            'city_reviews': 'авторы отзывов (Яндекс Карты), общие организации',
            'ogbn_arxiv': 'статьи arXiv по информатике, цитирование',
            'wiki_talk_ru': 'участники русской Википедии, страницы обсуждения; 2-ядро',
            'osm_moscow_service': 'перекрёстки дорог Москвы со служебными проездами',
            'ruwiki_clickstream': 'статьи русской Википедии, переходы; 3-ядро',
        },
    },
    'en': {
        'dec': '.', 'dec_plain': '.',
        'times': ('times', 'times'),
        'list': EN_LIST, 'list_and': EN_LIST, 'list_comma': EN_LIST,
        'except': ' except {}',
        'at_k': '{name} for $p={k}$',
        'graphs_head': 'graph & vertices and edges & $n$ & $m$ & reference',
        'a1_better': ' (a {n}-vertex graph, where the difference is {diff})',
        'iin_by_p': ('for every~$q$', 'depending on~$q$'),
        'csw_slow': '{name}, where CSW is {pct}\\,\\% faster',
        'road_all': 'all {total}', 'road_some': '{fast} of {total}',
        'road_a3': ', including {where} road and transit graphs, where the cost of A3 is also lower than that of \\ALG{{}}',
        'over_k': '{names} for $p={k}$', 'over_k_join': ', and ',
        'over_none': '. On these instances, CSW and A3 produced no solutions',
        'over_note': '. Of these, {algs} produced a solution on {names}{tail}',
        'over_all': ', and its cost is lower than that of \\ALG{}',
        'over_no': ', and its cost is higher than that of \\ALG{}',
        'over_some': ', and its cost is lower than that of \\ALG{{}} only on {}',
        'big_none': '{alg}{limit} on none', 'big_few': '{alg}{limit} only on {names}',
        'big_many': '{alg}{limit} on {count} of them',
        'big_limit': (' finished within the limit', ''), 'big_join': ', and ',
        'sign_z': ', whereas with tuned $z$ it is at least that bound on all of these graphs',
        'gnp_where': '$G(100,{p})$ with $p={k}$',
        'all_p': 'all',
        'delta_class': {'road': 'road and transit', 'other': 'other real-world', 'gnp': '$G(n,q)$'},
        'count_word': ('no', 'one', 'two', 'three'), 'all_word': ('', '', 'both ', 'all '),
        'exact_miss': '; in the other {count} runs, {all}with $n={n}$, the cost exceeds the optimum by~{excess}',
        'time_ns': '; on {names}, where the mean time of \\ALG{{}} is lower, the difference in time is not significant',
        'graphs': {
            'karate': 'karate club members, interaction outside the club',
            'dolphins': 'bottlenose dolphins, frequent co-occurrence',
            'polbooks': 'books on US politics, co-purchases',
            'football': 'NCAA teams, games of the 2000 season',
            'sp_primary_school': 'primary school pupils and teachers, contacts',
            'polblogs': 'US political blogs, hyperlinks; largest component',
            'cora': 'machine learning papers, citations',
            'citeseer': 'scientific papers, citations',
            'twitch_ru': 'Russian-speaking Twitch streamers, mutual follows',
            'runet_as': 'Russian autonomous systems, BGP links; Oct. 2026',
            'lastfm_asia': 'LastFM users from Asia, mutual follows',
            'gtfs_spb': 'St.~Petersburg surface transit, consecutive stops; Sep. 2021',
            'osm_omsk': 'Omsk road intersections, road segments',
            'tolokers': 'Toloka workers, shared task',
            'gtfs_moscow': 'Moscow surface transit, consecutive stops; Oct. 2022',
            'pubmed': 'PubMed papers on diabetes, citations',
            'osm_spb': 'St.~Petersburg road intersections, road segments',
            'osm_moscow': 'Moscow road intersections, road segments',
            'questions': 'Yandex Q users, answer to a question',
            'artnet': 'Shedevrum users, friendship',
            'city_roads_m': 'city road segments (Yandex Maps), transitions',
            'city_roads_l': 'same, another city',
            'city_reviews': 'review authors (Yandex Maps), common businesses',
            'ogbn_arxiv': 'arXiv CS papers, citations',
            # wikipedia со строчной буквы — намеренно, решение авторов
            'wiki_talk_ru': 'Russian wikipedia users, talk pages; 2-core',
            'osm_moscow_service': 'Moscow road intersections, incl. service roads',
            'ruwiki_clickstream': 'Russian wikipedia articles, clicks, Sep. 2026; 3-core',
        },
    },
}


def set_lang(lang):
    global LANG
    assert lang in ARTICLES, lang
    LANG = lang


def lang_from_args():
    # ключ --lang en|ru (по умолчанию ru): язык статьи, для которой строятся таблицы и рисунки
    parser = argparse.ArgumentParser()
    parser.add_argument('--lang', choices=tuple(ARTICLES), default='ru')
    set_lang(parser.parse_args().lang)


def article_dir(sub):
    # каталог статьи на текущем языке: tables или figures
    return os.path.join(ROOT, 'docs', 'compare', ARTICLES[LANG][0], sub)


def phrase(key):
    return TEXT[LANG][key]


def decimal(s, tex=True):
    # десятичный разделитель языка вместо точки: tex — в TeX и mathtext, иначе в подписях делений осей matplotlib
    return s.replace('.', phrase('dec' if tex else 'dec_plain'))


def listing(items, style='list'):
    # перечень через разделители тройки style из TEXT
    sep, pair, last = phrase(style)
    items = list(items)
    if len(items) == 2:
        return pair.join(items)
    return sep.join(items[:-1]) + last + items[-1] if len(items) > 2 else ''.join(items)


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


def sec(t, ceil=False, floor=False):
    # ceil и floor — для концов диапазонов в тексте («не больше …», «от …»)
    if t is None:
        return '---'
    if t < 0.01:
        return '$<$' + decimal('0.01')
    digits = 2 if t < 10 else 1 if t < 100 else 0
    if ceil:
        t = up(t, digits)
    if floor:
        t = -up(-t, digits)
    return decimal(f'{t:.{digits}f}')


def times_word(hi):
    # «в … раз» или «в … раза»: слово согласуется с верхним концом диапазона, записанным в тексте (дробное, с
    # десятичным разделителем, — «раза»; \, — пробел между разрядами); в английском тексте одно слово
    one, few = phrase('times')
    if phrase('dec') in hi:
        return few
    x = int(hi.replace('\\,', ''))
    return few if x % 10 in (2, 3, 4) and x % 100 not in (12, 13, 14) else one


def ratio(a, b):
    if a is None or b is None or b == 0:
        return '---'
    return decimal(f'{a / b:.3f}')


def run_time(r, tag):
    st = r.get(tag + '_status')
    return sec(r.get(tag + '_t')) if st == 'ok' else ('$>$600' if st == 'timeout' else '---')


def approx_cells(r):
    # лучший при этом k приближённый алгоритм (APX): значение и время
    return [num(r.get('apx_f')), run_time(r, 'apx')]


def share(a, b, c):
    # (a − b)/c — разрыв между решением и оценкой в рёбрах графа
    if a is None or b is None or not c:
        return '---'
    return decimal(f'{(a - b) / c:.3f}')


def cells(values):
    out = []
    for v in values:
        if v is not None:
            out.append(v)
    return ' & '.join(out)


def write(name, body):
    out_dir = article_dir('tables')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name + '.tex'), 'w', encoding='utf-8', newline=ARTICLES[LANG][1]) as fh:
        fh.write(body)


def pdec(p):
    return decimal(f'{p}')


# ---------- таблицы ----------

def table_exact(rows):
    # Табл. tab:exact: OPT, лучший из приближённых алгоритмов, PBILS, ЛП+ и оценка через матрицу знаков. Других оценок
    # в таблице нет: на этих графах наибольшая из пяти оценок — ЛП+ или матрица знаков (проверяет write_numbers_bounds).
    # Строки — пары (n, k), столбцы — блоки по p; в английской статье оценки стоят перед значениями алгоритмов.
    keys = {'ru': ('opt', 'apx_f', 'pbils_f', 'lp_plus', 'spec'), 'en': ('opt', 'lp_plus', 'spec', 'apx_f', 'pbils_f')}[LANG]
    lines = []
    for n in GNP_SMALL:
        for k in GNP_KS:
            vals = [str(n) if k == GNP_KS[0] else '', str(k)]
            for p in GNP_DENSITIES:
                r = rows.get((gnp_name(n, p), k), {})
                vals += [num(r.get(key)) for key in keys]
            lines.append(cells(vals) + ' \\\\')
        lines.append('\\addlinespace')
    write('exact', '\n'.join(lines[:-1]) + '\n')


def table_bounds(rows, names, label):
    lines = []
    for name, caption in names:
        for k in rows_ks(rows, name):
            r = rows[(name, k)]
            vals = [caption if k == rows_ks(rows, name)[0] else '', str(k)]
            vals += [num(r.get(key)) for key in TABLE_KEYS]
            vals += [num(r.get('pbils_fmin'))]
            lines.append(' & '.join(vals) + ' \\\\')
        lines.append('\\addlinespace')
    write(label, '\n'.join(lines[:-1]) + '\n')


def rows_ks(rows, name):
    return sorted(k for (nm, k) in rows if nm == name)


def gap_pct(ratio, digits):
    # погрешность (f − L)/L в процентах по отношению f/L (на наборах параметров — среднее по графам)
    return '---' if ratio is None else decimal(f'{100 * (ratio - 1):.{digits}f}')


def table_algorithms(rows, items, label, with_spectral=False, with_ratio=True):
    # в английской статье вместо f/L и (f − L)/m — один столбец (f − L)/L в процентах; на графах от 2708 вершин он мал и
    # даётся с четырьмя знаками
    # with_ratio — столбец f/L для PBILS; на графах реальных систем от 2708 вершин он почти везде 1,000 и не нужен
    # (там решения сравниваются по (f − L)/m, столбец with_spectral)
    lines = []
    for name, caption in items:
        ks = rows_ks(rows, name)
        for k in ks:
            r = rows[(name, k)]
            vals = [caption if k == ks[0] else '', str(k), num(r.get('lb'))]
            vals += approx_cells(r)
            vals += [num(r.get('pbils_f')), sec(r.get('pbils_t'))]
            if LANG == 'en':
                vals += [gap_pct(r.get('pbils_ratio'), 2 if with_ratio else 4)]
                if with_spectral:
                    vals += [num(r.get('spectral_f'))]
                lines.append(cells(vals) + ' \\\\')
                continue
            if with_ratio:
                vals += ['---' if r.get('pbils_ratio') is None else decimal(f"{r['pbils_ratio']:.3f}")]
            if with_spectral:
                vals += [share(r.get('pbils_f'), r.get('lb'), r.get('m')), num(r.get('spectral_f'))]
            lines.append(cells(vals) + ' \\\\')
        lines.append('\\addlinespace')
    write(label, '\n'.join(lines[:-1]) + '\n')


# Ключи литературы для табл. «Графы реальных систем» (источник и хранилище); что вершины и рёбра — TEXT[…]['graphs'].
GRAPH_CITES = {
    'karate': 'Zac77,Pei',
    'dolphins': 'Lus03,Pei',
    'polbooks': 'Kre,Pei',
    'football': 'GN02,Pei',
    'sp_primary_school': 'Ste11,Pei',
    'polblogs': 'AG05,Pei',
    'cora': 'Sen08,Shc18',
    'citeseer': 'Sen08,Shc18',
    'twitch_ru': 'RAS21',
    'runet_as': 'CAIDA,Luc13',
    'lastfm_asia': 'RS20',
    'gtfs_spb': 'GTFSspb',
    'osm_omsk': 'OSM,Boe17',
    'tolokers': 'PKDBP23,LPU23',
    'gtfs_moscow': 'GTFSmsk',
    'pubmed': 'Nam12,Shc18',
    'osm_spb': 'OSM,Boe17',
    'osm_moscow': 'OSM,Boe17',
    'questions': 'PKDBP23',
    'artnet': 'BPP25',
    'city_roads_m': 'BPP25',
    'city_roads_l': 'BPP25',
    'city_reviews': 'BPP25',
    'ogbn_arxiv': 'Hu20,Pei',
    'wiki_talk_ru': 'SK16,Pei',
    'osm_moscow_service': 'OSM,Boe17',
    'ruwiki_clickstream': 'WMF',
}


# Английская статья ссылается только на публикации; откуда взяты данные и на какую дату, говорит текст п. sec:setup
GRAPH_CITES_EN = dict(
    {name: cites.removesuffix(',Pei') for name, cites in GRAPH_CITES.items()},
    polbooks='New06', runet_as='Luc13', gtfs_spb='KWD18', gtfs_moscow='KWD18', tolokers='PKDBP23', osm_omsk='Boe17',
    osm_spb='Boe17', osm_moscow='Boe17', osm_moscow_service='Boe17', wiki_talk_ru='SKS16', ruwiki_clickstream='GLY23')


def table_graphs(rows):
    columns = {'ru': 'l p{7.2cm} rr l', 'en': '@{}l >{\\raggedright\\arraybackslash}p{4.1cm} rr l@{}'}[LANG]
    lines = [f'\\begin{{tabular}}{{{columns}}}', '\\toprule', phrase('graphs_head') + ' \\\\', '\\midrule']
    for group, (names, _) in REAL_GROUPS.items():
        for name in names:
            r = rows.get((name, 2), {})
            text, cites = phrase('graphs')[name], (GRAPH_CITES_EN if LANG == 'en' else GRAPH_CITES)[name]
            lines.append(f'{name.replace("_", chr(92) + "_")} & {text} & {num(r.get("n"))} & {num(r.get("m"))} & '
                         f'\\cite{{{cites}}} \\\\')
        lines.append('\\addlinespace')
    # \botrule — нижняя линия класса журнала (английская статья)
    lines = lines[:-1] + [{'ru': '\\bottomrule', 'en': '\\botrule'}[LANG], '\\end{tabular}']
    write('graphs', '\n'.join(lines) + '\n')


def fmt_ratio(x, ceil=False):
    return decimal(f'{up(x, 2) if ceil else x:.2f}')


def dec3(x):
    return decimal(f'{x:.3f}')


def b2(n):
    # B_2(n): наименьшее число пар внутри кластеров при разбиении n вершин на два кластера
    return math.comb(n // 2, 2) + math.comb(n - n // 2, 2)


def b_k(n, k):
    # B_k(n): наименьшее число пар внутри кластеров при разбиении n вершин не более чем на k кластеров
    q, r = divmod(n, k)
    return r * math.comb(q + 1, 2) + (k - r) * math.comb(q, 2)


def check_connectivity_bound(rows):
    # Оценка (eq:conn) для связного графа: OPT ≥ min по t от 1 до k величины B_t(n) − m + 2(t − 1). Она больше оценки
    # через число рёбер не более чем на 2(k − 1) и в L не входит (п. sec:spectral). Проверки: она нигде не доказала бы
    # оптимальность, которую не доказывает L; графы DH_ABOVE_L связны, и на них она не меньше оценки Доната и Хоффмана.
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from check_sign_shift import read_graph
    for r in rows.values():
        if None not in (r.get('edges'), r.get('lb'), r.get('ub')):
            assert r['edges'] + 2 * (r['k'] - 1) < r['ub'] or r['lb'] == r['ub'], (r['instance'], r['k'])
    for inst in instances():
        if inst['name'] not in DH_ABOVE_L:
            continue
        n, e = read_graph(inst)
        adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        assert connected_components(adj, directed=False)[0] == 1, inst['name']
        for r in rows.values():
            if r['instance'] == inst['name'] and r.get('dh') is not None and r['dh'] > r['lb']:
                assert r['dh'] <= min(b_k(n, t) - len(e) + 2 * (t - 1) for t in range(1, r['k'] + 1)), r['k']


def times_lo(x):
    # нижний конец диапазона «в … раз»: вниз, целое от 10, иначе один знак
    return f'{math.floor(x):.0f}' if x >= 10 else decimal(f'{-up(-x, 1):.1f}')


def times_hi(x):
    # верхний конец диапазона «в … раз»: вверх
    return f'{math.ceil(x):.0f}' if x >= 10 else decimal(f'{up(x, 1):.1f}')


def times_span(out, word, values):
    out[word + 'Min'] = times_lo(min(values)) if values else '---'
    out[word + 'Max'] = times_hi(max(values)) if values else '---'
    out[word + 'Times'] = times_word(out[word + 'Max']) if values else phrase('times')[0]


def write_numbers_experiment(rows, out, gnp, real, roads, dec3):
    # Числа раздела «Вычислительный эксперимент» о приближённых алгоритмах: gnp — G(n, p) от 100 вершин, roads — графы
    # дорог и транспортных сетей. Приближённый алгоритм при данном k — APX: наши CSW, A3 и N¹ₖ (k ≥ 4), все на GPU.
    def span(values, digits, word):
        # диапазон в тексте округляется наружу: нижний конец вниз, верхний вверх, digits знаков после запятой
        def fmt(x):
            return decimal(f'{x:.{digits}f}')
        out[word + 'Min'] = fmt(-up(-min(values), digits)) if values else '---'
        out[word + 'Max'] = fmt(up(max(values), digits)) if values else '---'

    def one(x):
        return decimal(f'{x:.1f}')

    def whole(x):
        return num(x)

    def name(r):
        return r['instance'].replace('_', chr(92) + '_')

    words = {2: 'CSW', 3: 'A3'}
    # N¹ₖ (k ≥ 4) против PBILS на графах реальных систем: во сколько раз значение больше (текст: больше на всех графах)
    iin = [r['iin_cuda_f'] / r['pbils_f'] for r in real if r['k'] >= 4 and r.get('iin_cuda_f') is not None
           and r.get('pbils_f')]
    assert all(x > 1 for x in iin)
    span(iin, 3, 'RealIinP')
    # (f − L)/m для CSW и A3 и для PBILS на графах дорог, где получены решения CSW и A3
    for k, word_k in ((2, 'Two'), (3, 'Three')):
        ls = APX[k]
        rd = [r for r in roads if r['k'] == k and r.get(ls + '_f') is not None and r.get('lb') is not None]
        for key, word in ((ls, {2: 'Csw', 3: 'AThree'}[k]), ('pbils', 'Pbils' + word_k)):
            span([(r[key + '_f'] - r['lb']) / r['m'] for r in rd], 3, 'RoadGap' + word)
    if LANG == 'en':
        # графы дорог: во сколько раз разрыв f − L у нашего алгоритма больше, чем у CSW, A3 и спектрального деления; у
        # спектрального деления — его доля в разрыве нашего алгоритма, % («не больше …», вверх)
        def gap_times(k, key):
            return [(r['pbils_f'] - r['lb']) / (r[key] - r['lb']) for r in roads
                    if r['k'] == k and r.get(key) is not None]
        for k, key, word in ((2, 'csw_cuda_f', 'Csw'), (3, 'a3_cuda_f', 'AThree')):
            times = gap_times(k, key)
            assert min(times) > 1
            span(times, 1, 'RoadGapTimes' + word)
        out['RoadSpecGapShareMax'] = one(up(100 / min(gap_times(2, 'spectral_f')), 1))
    # спуск LS₃ в A3 на GPU на графах реальных систем от 2708 вершин
    ls3 = [r['ls3_cuda_t'] for r in real if r['n'] >= 2708 and r.get('a3_cuda_status') == 'ok']
    out['LsThreeMaxTime'] = sec(max(ls3, default=None), ceil=True)
    # на сколько процентов значения A2 процедура LS₃ уменьшила его (G(n, p) от 100 вершин, где получено A3)
    span([100 * (r['a2_cuda_f'] - r['a3_cuda_f']) / r['a2_cuda_f'] for r in gnp if r.get('a3_cuda_f') is not None],
         1, 'LsThreeGain')
    # CSW на графах реальных систем от 1000 вершин: где уложился в лимит; среднее время PBILS меньше
    # (check_experiment_claims), графы, где часть учтённых запусков PBILS длилась дольше CSW, текст называет отдельно
    out['CswRunPairs'] = sum(r['k'] == 2 and r['n'] >= 1000 and r.get('csw_cuda_status') in ('ok', 'timeout')
                             for r in real)
    out['CswDonePairs'] = sum(r['k'] == 2 and r['n'] >= 1000 and r.get('csw_cuda_status') == 'ok' for r in real)
    # графы, где CSW не медленнее PBILS: текст называет их и на сколько процентов время CSW меньше («на …», вниз)
    close = [r for r in real if r['k'] == 2 and r['n'] >= 1000 and r.get('csw_cuda_status') == 'ok'
             and r['csw_cuda_t'] <= r['pbils_t']]
    # заключение: «на графах реальных систем он почти всегда быстрее CSW» — исключений не больше одного; в английской
    # статье PBILS быстрее везде, где CSW уложился в лимит
    assert len(close) <= (0 if REPEAT_ACTIVE else 1), [r['instance'] for r in close]

    def less(r):
        x = 100 * (1 - r['csw_cuda_t'] / r['pbils_t'])
        return str(math.floor(x)) if x >= 1 else decimal(f'{math.floor(10 * x) / 10:.1f}')
    out['CswSlowRunsNote'] = phrase('except').format(listing(
        (phrase('csw_slow').format(name=name(r), pct=less(r)) for r in close), 'list_comma')) if close else ''
    times_span(out, 'CswPbilsReal', [r['csw_cuda_t'] / r['pbils_t'] for r in real if r['k'] == 2
                                     and r.get('csw_cuda_t') and r['n'] >= 33227])
    # G(n, p) от 5000 вершин: во сколько раз CSW (k = 2) и A3 (k = 3) дольше PBILS; на графах из 1000 и 2000 вершин —
    # наибольшее время CSW и A3 и PBILS при всех k
    gl = [r[APX[r['k']] + '_t'] / r['pbils_t'] for r in gnp if r['k'] in APX_LS and r['n'] >= 5000
          and r.get(APX[r['k']] + '_t') and r.get('pbils_t')]
    assert all(x > 1 for x in gl), 'текст: на G(n, p) от 5000 вершин PBILS быстрее CSW и A3'
    times_span(out, 'GnpLsTime', gl)
    mid = [r for r in gnp if 1000 <= r['n'] <= 2000]
    small_t = ([r[APX[r['k']] + '_t'] for r in mid if r['k'] in APX_LS and r.get(APX[r['k']] + '_t')]
               + [r['pbils_t'] for r in mid if r.get('pbils_t')])
    out['GnpSmallTimeMax'] = sec(max(small_t), ceil=True)
    # A3 против PBILS по времени на графах реальных систем от 2708 вершин
    a3t = [r for r in real if r['k'] == 3 and r.get('a3_cuda_t') is not None and r.get('pbils_t') and r['n'] >= 2708]
    out['RealAThreeTimePairs'] = len(a3t)
    out['RealAThreeFaster'] = sum(r['a3_cuda_t'] < r['pbils_t'] for r in a3t)
    # графы дорог при k = 3: на скольких A3 быстрее PBILS (значение A3 там меньше, check_experiment_claims)
    ra3 = [r for r in a3t if r in roads]
    fast = sum(r['a3_cuda_t'] < r['pbils_t'] for r in ra3)
    where = phrase('road_all' if fast == len(ra3) else 'road_some').format(fast=fast, total=len(ra3))
    out['RoadAThreeNote'] = phrase('road_a3').format(where=where) if fast else ''
    # пример графа дорог при k = 2: на сколько значения спектрального деления, CSW и PBILS больше L; разность лучшего
    # из запусков PBILS и спектрального деления — нижняя граница того, на сколько каждое решение PBILS хуже оптимального
    ex = next(r for r in roads if r['instance'] == 'osm_spb' and r['k'] == 2)
    out.update(ExRoadSpecGap=num_text(ex['spectral_f'] - ex['lb']), ExRoadCswGap=num_text(ex['csw_cuda_f'] - ex['lb']),
               ExRoadPbilsGap=num_text(ex['pbils_f'] - ex['lb']),
               ExRoadPbilsExcess=num_text(ex['pbils_fmin'] - ex['spectral_f']))
    assert ex['spectral_f'] < ex['csw_cuda_f'] < ex['pbils_fmin']
    assert all(round(x / ex['lb'], 3) == 1 for x in (ex['spectral_f'], ex['csw_cuda_f'], ex['pbils_f']))
    # пары, где хотя бы один учтённый запуск PBILS длился дольше лимита приближённых алгоритмов 600 с, и алгоритмы,
    # получившие там решение
    over = [r for r in real if r.get('pbils_tmax') and r['pbils_tmax'] > 600]
    out['PbilsOverCount'] = len(over)
    # перечень по k: «при k = 3 на …, а при k = 2 на …», сначала k с большим числом графов
    by_k = {}
    for r in over:
        by_k.setdefault(r['k'], []).append(name(r))
    groups = sorted(by_k.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    assert len(groups) <= 2, groups
    out['PbilsOverList'] = phrase('over_k_join').join(phrase('over_k').format(k=k, names=listing(v)) for k, v in groups)
    ls_over = [r for r in over if r['k'] in APX_LS and r.get(APX[r['k']] + '_f') is not None]
    if not ls_over:
        out['PbilsOverNote'] = phrase('over_none')
    else:
        # там, где и PBILS дольше 600 с, и CSW или A3 уложился в лимит: на каких графах его значение меньше
        better = [r for r in ls_over if r[APX[r['k']] + '_f'] < r['pbils_f']]
        algs = listing(sorted({words[r['k']] for r in ls_over}), 'list_and')
        one_k = len({r['k'] for r in ls_over}) == 1
        listed = listing([name(r) if one_k else phrase('at_k').format(name=name(r), k=r['k']) for r in ls_over])
        tail = (phrase('over_all') if len(better) == len(ls_over) else phrase('over_no') if not better else
                phrase('over_some').format(listing((name(r) for r in better), 'list_and')))
        out['PbilsOverNote'] = phrase('over_note').format(algs=algs, names=listed, tail=tail)
    # графы от 148 801 вершины: где CSW (k = 2) и A3 (k = 3) уложились в лимит
    big = [r for r in real if r['n'] >= 148801]
    done = {alg: sorted({name(r) for r in big if r.get(alg + '_status') == 'ok'}) for alg in ('csw_cuda', 'a3_cuda')}
    parts = []
    for (alg, title), limit in zip((('csw_cuda', 'CSW'), ('a3_cuda', 'A3')), phrase('big_limit')):
        key = 'big_none' if not done[alg] else 'big_few' if len(done[alg]) < 3 else 'big_many'
        parts.append(phrase(key).format(alg=title, limit=limit, names=listing(done[alg], 'list_and'),
                                        count=len(done[alg])))
    out['RealBigApproxNote'] = phrase('big_join').join(parts)
    # Пары внутри кластеров против рёбер: B_k(n)/m по всем парам (G, k) от 2708 вершин, концы наружу;
    # спектральное деление против CSW и доля рёбер между его частями
    pe = [b_k(r['n'], r['k']) / r['m'] for r in real if r['n'] >= 2708]
    out['RealPairEdgeMin'] = whole(math.floor(min(pe))) if pe else '---'
    out['RealPairEdgeMax'] = whole(math.ceil(max(pe))) if pe else '---'
    out['RealPairEdgeTimes'] = times_word(out['RealPairEdgeMax'])
    sc = [r for r in real if r['k'] == 2 and r.get('spectral_f') is not None and r.get('csw_cuda_f') is not None]
    out['SpectralCswPairs'] = len(sc)
    out['SpectralCswBetter'] = sum(r['spectral_f'] < r['csw_cuda_f'] for r in sc)
    # ρ = Σ C(|Vᵢ|, 2) − m + 2·(рёбра между частями) и Σ C(|Vᵢ|, 2) ≥ B₂(n): доля рёбер между частями не больше этой
    cut = [(r['spectral_f'] - b2(r['n']) + r['m']) / (2 * r['m']) for r in roads
           if r['k'] == 2 and r.get('spectral_f') is not None]
    out['SpectralRoadCutMax'] = one(up(100 * max(cut), 1)) if cut else '---'
    # графы дорог при k = 2: значение спектрального деления больше L не более чем на RoadSpecGapMax·m (вверх), то есть
    # почти весь разрыв f − L у PBILS приходится на решение, а не на оценку
    spec_gap = [(r['spectral_f'] - r['lb']) / r['m'] for r in roads if r['k'] == 2 and r.get('spectral_f') is not None]
    out['RoadSpecGapMax'] = dec3(up(max(spec_gap), 3)) if spec_gap else '---'
    # п. sec:setup: CSW и A3 на CPU против GPU на графах от 1000 вершин, где уложились обе реализации: A3 — все
    # семейства, CSW — случайные и зашумлённые кластерные графы; на графах реальных систем время CSW на двух процессорах
    # отличается не более чем в CswRealCpuGpuMax раза в ту или другую сторону
    everything = [r for r in rows.values() if r.get('n') and r['n'] >= 1000]

    def both(r, cpu, gpu):
        return r.get(cpu + '_status') == 'ok' and r.get(gpu + '_status') == 'ok'
    a3cg = [r['a3_t'] / r['a3_cuda_t'] for r in everything if both(r, 'a3', 'a3_cuda')]
    assert min(a3cg) > 1
    times_span(out, 'CpuGpuAThree', a3cg)
    cswcg = [r['csw_t'] / r['csw_cuda_t'] for r in everything if r['family'] != 'real' and both(r, 'csw', 'csw_cuda')]
    assert min(cswcg) > 1
    times_span(out, 'CpuGpuCsw', cswcg)
    # N¹ₖ: CPU (20 потоков) против GPU на графах от 1000 вершин, где уложились обе реализации; текст: такие пары есть
    # только у N¹₄ на G(n, p)
    sel = [r for r in everything if r['k'] >= 4 and both(r, 'iin', 'iin_cuda')]
    assert {(r['k'], r['family'][:3]) for r in sel} == {(4, 'gnp')}, {(r['k'], r['family']) for r in sel}
    iincg = [r['iin_t'] / r['iin_cuda_t'] for r in sel]
    assert min(iincg) > 1
    times_span(out, 'CpuGpuIin', iincg)
    cswreal = [r['csw_t'] / r['csw_cuda_t'] for r in everything if r['family'] == 'real' and both(r, 'csw', 'csw_cuda')]
    out['CswRealCpuGpuMax'] = times_hi(max(max(x, 1 / x) for x in cswreal))
    # текст: на части графов реальных систем CSW на CPU быстрее, чем на GPU
    out['CswRealCpuFaster'] = sum(x < 1 for x in cswreal)
    out['CswRealCpuGpuPairs'] = len(cswreal)
    assert 0 < out['CswRealCpuFaster'] < len(cswreal)
    # выводы о времени по CPU-версиям те же, что по GPU: на случайных и зашумлённых кластерных графах от 5000 вершин
    # PBILS быстрее CSW и A3, на графах реальных систем от 2708 вершин A3 быстрее PBILS на большинстве графов
    big_syn = [r for r in everything if r['family'] != 'real' and r['n'] >= 5000 and r['k'] in APX_LS]
    for tag in ('csw', 'a3', 'csw_cuda', 'a3_cuda'):
        assert all(r['pbils_t'] < r[tag + '_t'] for r in big_syn if r.get(tag + '_status') == 'ok'), tag
    for tag in ('a3', 'a3_cuda'):
        sel = [r for r in real if r['k'] == 3 and r['n'] >= 2708 and r.get(tag + '_status') == 'ok']
        assert 2 * sum(r[tag + '_t'] < r['pbils_t'] for r in sel) > len(sel), tag


def write_numbers_spectral(rows, out, gnp, real, dec3):
    # Числа п. «Нижние оценки» о спектральных оценках и случайном разбиении. Доля β = (F̄ − f)/(F̄ − L): какую часть
    # разрыва между средним значением F̄ = (C(n, 2) + (k − 2)m)/k случайного разбиения и оценкой закрывает решение
    # PBILS. Текст даёт границы диапазонов и как «не больше …», «не меньше …», поэтому они округляются наружу.
    def fbar(r):
        return (r['n'] * (r['n'] - 1) // 2 + (r['k'] - 2) * r['m']) / r['k']

    def two(x):
        return decimal(f'{x:.2f}')

    gain = [(fbar(r) - r['pbils_f']) / (fbar(r) - r['lb']) for r in gnp
            if r['n'] >= 1000 and r.get('pbils_f') and r.get('lb') is not None and fbar(r) > r['lb']]
    out['GainShareMin'] = two(-up(-min(gain), 2)) if gain else '---'
    out['GainShareMax'] = two(up(max(gain), 2)) if gain else '---'
    # Графы реальных систем от 2708 вершин: при z = 0 оценка утв. pr:sign меньше оценки через число рёбер на величину
    # от SignRealBelowEdgesMin·m до SignRealBelowEdgesMax·m; с подбором z она не меньше оценки через число рёбер на всех
    # таких парах, кроме перечисленных в RealSignBelowEdgesNote (продолжение фразы текста)
    big = [r for r in real if r['n'] >= 2708]
    below = [(r['edges'] - r['spec0']) / r['m'] for r in big]
    assert min(below) > 0, 'оценка утв. pr:sign при z = 0 не меньше оценки через число рёбер на графе от 2708 вершин'
    out['SignRealBelowEdgesMin'] = two(-up(-min(below), 2))
    out['SignRealBelowEdgesMax'] = decimal(f'{up(max(below), 1):.1f}')
    under = sorted({r['instance'] for r in big if r['spec'] < r['edges']})
    tail = phrase('except').format(listing((name.replace('_', '\\_') for name in under), 'list_and')) if under else ''
    out['RealSignBelowEdgesNote'] = phrase('sign_z') + tail
    # G(n, p) от 1000 вершин: во сколько раз среднее значение случайного разбиения больше значения PBILS («не более
    # чем в … раза», поэтому вверх)
    out['RandRatioMax'] = dec3(up(max(fbar(r) / r['pbils_f'] for r in gnp if r['n'] >= 1000), 3))
    # Цена оценки через матрицу знаков (В2): время с подбором z на графах реальных систем; на G(n, p) от 1000 вершин
    # подбор z поднимает её не более чем на GnpShiftGainMax % значения PBILS; на графах дорог и транспортных сетей L
    # больше оценки через число рёбер не более чем на RoadLbEdgesMax·m
    out['TimeSignRealMax'] = sec(max(r['spec_t'] for r in real), ceil=True)
    # проверка положительной определённости X − σI (check_sign_shift.py) во время оценки не входит: наибольшее время
    cert = load('sign_shift_cert')
    worst = max(cert, key=lambda c: c['seconds'])
    out['CertTimeMax'] = num(math.ceil(worst['seconds']))
    out['CertTimeMaxGraph'] = worst['instance'].replace('_', chr(92) + '_')
    # п. sec:setup: разложение Холецкого на графах до CertCholMaxN вершин, закон инерции (ldl, schur) — на больших
    chol = [c['n'] for c in cert if 'chol' in c]
    inertia = [c['n'] for c in cert if 'chol' not in c]
    assert chol and inertia and max(chol) < min(inertia), (max(chol), min(inertia))
    out['CertCholMaxN'] = num(max(chol))
    shift_gain = [100 * (r['spec'] - r['spec0']) / r['pbils_f'] for r in gnp if r['n'] >= 1000]
    out['GnpShiftGainMax'] = decimal(f'{up(max(shift_gain), 2):.2f}')
    roads = [r for r in real if r['instance'].startswith(ROADS)]
    out['RoadLbEdgesMax'] = decimal(f'{up(max((r["lb"] - r["edges"]) / r["m"] for r in roads), 4):.4f}')

    # Утверждения текста, которые названы перечислением графов и k: проверка, что данные их не опровергают.
    def pairs(sel):
        return sorted((r['instance'], r['k']) for r in sel)

    # L на G(n, p) от 100 вершин даёт матрица знаков, кроме пар, где наибольшая ЛП+ (write_numbers_bounds_text)
    assert all(r['spec'] == r['lb'] or r['lp_plus'] == r['lb'] for r in gnp if r['n'] >= 100)
    # ЛП+ решена до оптимума (статус ok) на всех парах, где она решалась (п. sec:setup, подписи tab:bounds и
    # tab:boundsreal)
    assert all(r.get('lp_plus_status') in (None, 'ok') for r in rows.values()), \
        pairs(r for r in rows.values() if r.get('lp_plus_status') not in (None, 'ok'))


def write_numbers_bounds_fig(rows, out):
    # Числа к рис. bounds_gnp и bounds_time (docs/compare/plot_bounds.py) по всем G(n, p). SignNinetyFiveN — наименьшее
    # n, начиная с которого оценка через матрицу знаков не меньше 0,95 OPT (значения PBILS, если OPT неизвестен) при
    # k = BOUNDS_FIG_K и всех p; SignNinetyFiveNAll — то же при всех k. Время счёта оценок — наибольшее по всем n, p и k
    # («не больше …», поэтому вверх); ЛП+ — по графам, где её решение не остановлено по лимиту времени.
    gnp = [r for r in rows.values() if r['family'].startswith('gnp')]

    def threshold(sel):
        sel = [r for r in sel if bound_ratio(r, 'spec') is not None]
        sizes = sorted({r['n'] for r in sel})
        ok = [n for n in sizes if all(bound_ratio(r, 'spec') >= 0.95 for r in sel if r['n'] >= n)]
        return num_text(ok[0]) if ok else '---'

    out['BoundsFigK'] = BOUNDS_FIG_K
    out['SignNinetyFiveN'] = threshold([r for r in gnp if r['k'] == BOUNDS_FIG_K])
    out['SignNinetyFiveNAll'] = threshold(gnp)
    for key, word in (('subset', 'Subset'), ('p3', 'PThree'), ('spec', 'Sign')):
        out[f'Time{word}Max'] = sec(max((r[key + '_t'] for r in gnp if r.get(key + '_t') is not None), default=None),
                                    ceil=True)
    # оценка через матрицу знаков без подбора z (z = 0): наибольшее время
    out['TimeSignZeroMax'] = sec(max(r['spec0_t'] for r in gnp if r.get('spec0_t') is not None), ceil=True)
    # ЛП+ на G(n, p): решена до оптимума на всех парах (полых точек на рис. bounds_time нет)
    lp = [r for r in gnp if r.get('lp_plus_status') is not None]
    assert all(r['lp_plus_status'] == 'ok' for r in lp)
    slowest = max(lp, key=lambda r: r['lp_plus_t'])
    assert slowest['n'] == 100 and slowest['k'] == 4, 'текст: наибольшее время ЛП+ — при n = 100 и p = 4'
    out['TimeLpPlusMax'] = sec(slowest['lp_plus_t'], ceil=True)
    # подпись рис. bounds_gnp: упаковка цепей вычислена на всех G(n, p) (часть — bounds_free.jsonl); там, где OPT
    # известен, среднее значение PBILS при k = BOUNDS_FIG_K равно OPT
    assert all(r.get('p3') is not None for r in gnp), [r['instance'] for r in gnp if r.get('p3') is None]
    assert all(r['pbils_f'] == r['opt'] for r in gnp if r.get('opt') is not None and r['k'] == BOUNDS_FIG_K)


def write_numbers_bounds_text(rows, agg, out):
    # Числа и проверки к пп. «Малые графы с известным оптимумом», «Нижние оценки» и «Случайные графы»: какая из пяти
    # оценок LB_KEYS наибольшая в каком режиме, как отношение f/L для PBILS зависит от n и k.
    def best5(r):
        # наибольшая из пяти оценок (без OPT) и оценки, на которых она достигается
        vals = {key: r[key] for key in LB_KEYS if r.get(key) is not None}
        top = max(vals.values())
        return top, {key for key, v in vals.items() if v == top}

    def pairs(sel):
        return sorted((r['instance'], r['k']) for r in sel)

    def two(x):
        return decimal(f'{x:.2f}')

    gnp = [r for r in rows.values() if r['family'].startswith('gnp')]
    # G(n, p) до 40 вершин (табл. tab:exact): наибольшая из пяти оценок — ЛП+ или матрица знаков; ЛП+ наибольшая на
    # всех графах из 20 вершин и при p = 0,1, матрица знаков больше ЛП+ только при n ≥ 30 и p ≥ 0,3; отношение
    # наибольшей из пяти оценок к OPT там, где он известен
    small = [r for r in gnp if r['n'] <= EXACT_MAX_N]
    assert all(best5(r)[1] & {'lp_plus', 'spec'} for r in small), pairs(small)
    assert all('lp_plus' in best5(r)[1] for r in small if r['n'] == 20 or r['p'] == 0.1)
    sign = [r for r in small if r['spec'] > r['lp_plus']]
    assert all(r['n'] >= 30 and r['p'] >= 0.3 for r in sign), pairs(sign)
    out['SignAboveLpPlusSmall'] = len(sign)
    ratio = [best5(r)[0] / r['opt'] for r in small if r.get('opt')]
    out['ExactLbRatioMin'] = two(-up(-min(ratio), 2))
    out['ExactLbRatioMax'] = two(up(max(ratio), 2))
    # G(n, p) от 200 вершин: наибольшая — только матрица знаков на всех парах; при n = 100 — на всех, кроме пар, где
    # наибольшая только ЛП+ (текст называет p и k таких пар)
    assert all(best5(r)[1] == {'spec'} for r in gnp if r['n'] >= 200)
    hundred = [r for r in gnp if r['n'] == 100]
    lp_best = [r for r in hundred if best5(r)[1] != {'spec'}]
    assert all(best5(r)[1] == {'lp_plus'} for r in lp_best), pairs(lp_best)
    out['GnpHundredPairs'] = len(hundred)
    out['GnpHundredSignBest'] = len(hundred) - len(lp_best)
    assert len(lp_best) == 1, 'текст: при n = 100 матрица знаков наибольшая на всех парах, кроме одной'
    # текст: «на одном из … графов G(100; p) при k = …» — исключение один граф, а не набор параметров
    out['GnpHundredLpBestWhere'] = (phrase('gnp_where').format(p=pdec(lp_best[0]['p']), k=lp_best[0]['k']) if lp_best
                                    else '---')
    # среднее по графам набора отношение f/L для PBILS на G(n, p) от 100 вершин убывает с ростом n и растёт с ростом k;
    # наибольшее значение при n = 10 000 — по каждому графу
    for p in GNP_DENSITIES:
        gap = {(n, k): agg[(gnp_name(n, p), k)]['pbils_ratio'] for n in GNP_MAIN for k in GNP_KS}
        for k in GNP_KS:
            assert all(gap[(a, k)] > gap[(b, k)] for a, b in zip(GNP_MAIN, GNP_MAIN[1:])), (p, k, gap)
        for n in GNP_MAIN:
            assert all(gap[(n, a)] < gap[(n, b)] for a, b in zip(GNP_KS, GNP_KS[1:])), (p, n, gap)
    if LANG == 'en':
        worst = max(r['pbils_f'] / r['lb'] for r in gnp if r['n'] == GNP_MAIN[-1])
        out['GapPctTenThousandMax'] = decimal(f'{up(100 * (worst - 1), 1):.1f}')
    out['GapTenThousandMax'] = dec3(up(max(r['pbils_f'] / r['lb'] for r in gnp if r['n'] == GNP_MAIN[-1]), 3))
    # текст: на скольких G(n, p) среднее значение PBILS при k = 5 больше, чем при k = 4 (оптимум с ростом k не растёт,
    # значит, при k = 5 PBILS находит оптимум не в каждом запуске); все такие графы — с p = 0,5
    by = {(r['instance'], r['k']): r for r in gnp}
    worse = [r for (name, k), r in by.items() if k == 5 and (name, 4) in by
             and r['pbils_f'] > by[(name, 4)]['pbils_f']]
    assert worse and all(r['p'] == 0.5 for r in worse), [r['instance'] for r in worse]
    out['GnpKFiveWorse'] = len(worse)
    # п. sec:setup: упаковка цепей не вычислялась только на графах реальных систем от 142 257 вершин, и там m/2 (её
    # верхняя граница: цепи упаковки не имеют общих рёбер) меньше оценки через число рёбер
    no_p3 = [r for r in rows.values() if r.get('p3') is None and main_family(r)]
    assert all(r['family'] == 'real' and r['n'] >= 142257 and r['m'] / 2 < r['edges'] for r in no_p3), \
        [(r['instance'], r['k']) for r in no_p3]
    assert min(r['n'] for r in rows.values() if r['family'] == 'real' and r.get('p3') is None) == 142257
    # Графы реальных систем: где решена ЛП+ (графы до LP_MAX_N вершин), она наибольшая из пяти оценок на всех парах;
    # от 242 вершин наибольшая — матрица знаков, кроме city_roads_l и osm_moscow_service (подмножество вершин или
    # Доната и Хоффмана) и wiki_talk_ru при k = 3 (подмножество вершин); L больше оценки через число рёбер не более чем
    # на RealLbEdgesMax·m («не более», поэтому вверх)
    real = [r for r in rows.values() if r['family'] == 'real']
    lpp = [r for r in real if r.get('lp_plus') is not None]
    out['RealLpPlusPairs'] = len(lpp)
    assert all('lp_plus' in best5(r)[1] for r in lpp), pairs(r for r in lpp if 'lp_plus' not in best5(r)[1])
    # округлённая вверх ЛП+ равна наименьшему значению PBILS (то есть доказывает его оптимальность) при k = 2 ровно на
    # karate, dolphins, polbooks и football, и там все запуски PBILS и CSW дали это значение; при k > 2 — только на
    # karate при k = 3, где OPT известен
    tight = [r for r in lpp if r['lp_plus'] == r['pbils_fmin']]
    assert pairs(tight) == sorted([(g, 2) for g in ('dolphins', 'football', 'karate', 'polbooks')] + [('karate', 3)]), \
        pairs(tight)
    assert all(r['pbils_f'] == r['pbils_fmin'] == r['csw_cuda_f'] for r in tight if r['k'] == 2)
    assert all(r.get('opt') == r['lp_plus'] for r in tight if r['k'] > 2)
    big = [r for r in real if r['n'] > LP_MAX_N]
    # пары, где матрица знаков не наибольшая: на всех наибольшая — оценка через подмножество вершин (текст)
    other = [r for r in big if 'spec' not in best5(r)[1]]
    assert all('subset' in best5(r)[1] for r in other), pairs(other)
    out['RealSpecBestPairs'] = len(big) - len(other)
    out['RealBigPairs'] = len(big)
    by_graph = {}
    for name, k in pairs(other):
        by_graph.setdefault(name, []).append(k)
    others = [phrase('at_k').format(name=name.replace('_', '\\_'), k=','.join(map(str, ks)))
              for name, ks in by_graph.items()]
    out['RealSpecOtherList'] = '(' + listing(others, 'list_comma') + ')'
    big = [r for r in real if r['n'] >= 2708]
    out['RealLbEdgesMax'] = dec3(up(max((r['lb'] - r['edges']) / r['m'] for r in big), 3))


def check_experiment_claims(rows):
    # Утверждения разделов «Малые графы с известным оптимумом», «Случайные графы» и «Графы реальных систем», которые
    # текст записывает словами («во всех случаях», «на всех графах дорог»): проверка, что данные их не опровергают.
    main = [r for r in rows.values() if main_family(r)]
    real = [r for r in main if r['family'] == 'real']
    roads = [r for r in real if r['instance'].startswith(ROADS)]
    # LS₃ уменьшила значение A2 во всех случаях, где получено решение A3
    assert all(r['a3_f'] < r['a2_f'] for r in main if r.get('a3_f') is not None and r.get('a2_f') is not None)
    # графы дорог: m < 2n; CSW, A3 и спектральное деление лучше PBILS везде, где получены; спектральное деление
    # получено на всех графах дорог и лучше и CSW
    assert all(r['a3_cuda_f'] < r['a2_cuda_f'] for r in main if r.get('a3_cuda_f') is not None)
    assert all(r['m'] < 2 * r['n'] for r in roads)
    for k in (2, 3):  # CSW и A3
        ls = APX[k]
        assert all(r[ls + '_f'] < r['pbils_f'] for r in roads if r['k'] == k and r.get(ls + '_f') is not None)
    sp = [r for r in roads if r['k'] == 2]
    assert sp and all(r.get('spectral_f') is not None and r['spectral_f'] < r['pbils_f'] for r in sp)
    assert all(r['spectral_f'] < r['csw_cuda_f'] for r in sp if r.get('csw_cuda_f') is not None)
    # PBILS получил решения на всех графах при всех k
    # CSW и A3 на GPU запускались на всех графах реальных систем (п. sec:setup)
    assert all(r.get(APX[r['k']] + '_status') in ('ok', 'timeout') for r in real if r['k'] in (2, 3))
    assert all(r.get('pbils_f') is not None for r in main)
    check_connectivity_bound(rows)


def write_numbers_summary(rows, out):
    # Макросы Sum… (сводный абзац п. sec:real) и слова аннотации и заключения английской статьи — по всем парам (граф, p), включая графы с посаженным разбиением:
    # на большинстве задач решение оптимально или близко к оптимуму; PBILS-GWW не хуже приближённых алгоритмов и
    # спектрального деления почти везде и чаще лучше; среди исключений заметны графы дорог; средний относительный
    # разрыв меньше, чем у них, — в целом и при каждом p
    sel = [r for r in rows.values() if r.get('pbils_f') is not None]
    gaps = [r['pbils_f'] / r['lb'] - 1 for r in sel]
    near = sum(g <= 0.05 for g in gaps)
    done = []
    for r in sel:
        rivals = [x for x in (r.get('apx_f'), r.get('spectral_f')) if x is not None]
        if rivals:
            done.append((r, min(rivals)))
    better = sum(r['pbils_f'] < f for r, f in done)
    worse = [r for r, f in done if r['pbils_f'] > f]
    road = sum(r['instance'].startswith(ROADS) for r in worse)
    out.update(SumAll=len(sel), SumNear=near, SumDone=len(done), SumBetter=better, SumWorse=len(worse),
               SumEqual=len(done) - better - len(worse), SumWorseRoad=road)
    assert near > 0.85 * len(sel) and 2 * better > len(done) and len(worse) < 0.05 * len(done) and 2 * road > len(worse)
    for k in [None] + list(GNP_KS):
        part = [(r['pbils_f'] / r['lb'], f / r['lb']) for r, f in done if k is None or r['k'] == k]
        ours, theirs = mean([x for x, _ in part]) - 1, mean([y for _, y in part]) - 1
        assert ours < theirs and (k or theirs > 3 * ours), (k, ours, theirs)
        if k is None:
            out['SumGapOurs'], out['SumGapOther'] = decimal(f'{100 * ours:.1f}'), decimal(f'{100 * theirs:.1f}')


def write_numbers_stats(rows, out, gnp, real, roads):
    # Значимость и интервалы по 30 запускам PBILS и 10 повторам приближённых алгоритмов (только английская статья).
    # Значение: знаково-ранговый критерий Уилкоксона 30 разностей с поправкой Холма по парам утверждения; время:
    # 95-процентный бутстреп-интервал отношения средних времён не содержит 1.
    import numpy as np
    import stats

    def sig(sel, key):
        # (на скольких парах значение алгоритма значимо меньше среднего PBILS, на скольких значимо больше)
        adj = stats.holm([stats.wilcoxon_p(r['pbils_runs_f'], r[key]) for r in sel]) if sel else []
        lower = sum(a < stats.ALPHA and r[key] < r['pbils_f'] for r, a in zip(sel, adj))
        higher = sum(a < stats.ALPHA and r[key] > r['pbils_f'] for r, a in zip(sel, adj))
        return lower, higher

    for fam, word_f in (('gnp', 'Gnp'), ('real', 'Real')):
        for k, word_k in ((2, 'Two'), (3, 'Three')):
            ls = APX[k]
            sel = [r for r in rows.values() if r['family'].startswith(fam) and r['k'] == k and r.get(ls + '_f')
                   and r.get('pbils_f') and (fam == 'real' or r['n'] >= 100)]
            lower, higher = sig(sel, ls + '_f')
            out[f'{word_f}Ls{word_k}BetterSig'], out[f'{word_f}Ls{word_k}WorseSig'] = lower, higher
            if fam == 'gnp' and k == 3:
                assert higher == len(sel), 'текст: A3 значимо хуже PBILS на всех G(n, q)'
    # текст: на каждом G(n, q), где CSW лучше среднего PBILS, хотя бы один запуск PBILS не хуже CSW
    assert out['GnpLsTwoBetterAll'] == 0
    # всё, что текст утверждает без оговорок о значимости, значимо на каждой паре: N¹ₖ (k ≥ 4) хуже PBILS на G(n, q) и
    # на реальных графах; на графах дорог спектральное деление, CSW и A3 лучше PBILS
    for sel, key in (([r for r in gnp if r['k'] >= 4 and r.get('iin_cuda_f')], 'iin_cuda_f'),
                     ([r for r in real if r['k'] >= 4 and r.get('iin_cuda_f')], 'iin_cuda_f')):
        assert sig(sel, key)[1] == len(sel), key
    for sel, key in (([r for r in roads if r['k'] == 2 and r.get('spectral_f') is not None], 'spectral_f'),
                     ([r for r in roads if r['k'] == 2 and r.get('csw_cuda_f')], 'csw_cuda_f'),
                     ([r for r in roads if r['k'] == 3 and r.get('a3_cuda_f')], 'a3_cuda_f')):
        assert sel and sig(sel, key)[0] == len(sel), key
    spec = [r for r in real if r['k'] == 2 and r.get('spectral_f') is not None and r.get('pbils_f')]
    out['SpectralBetterSig'], out['SpectralWorseSig'] = sig(spec, 'spectral_f')
    # текст: на всех реальных графах, где CSW, A3 и спектральное деление лучше PBILS, разность значима
    for word in ('RealLsTwo', 'RealLsThree', 'Spectral'):
        assert out[word + 'BetterSig'] == out[word + 'Better'], word

    # графы реальных систем, кроме дорог и транспортных сетей: на скольких наш алгоритм значимо лучше и значимо хуже
    # CSW, A3 и спектрального деления
    for k, key, word in ((2, 'csw_cuda_f', 'Csw'), (3, 'a3_cuda_f', 'AThree'), (2, 'spectral_f', 'Spec')):
        sel = [r for r in real if r['k'] == k and r.get(key) is not None and r.get('pbils_f')
               and delta_class(r) == 'other']
        out[f'Other{word}Pairs'] = len(sel)
        out[f'Other{word}Worse'], out[f'Other{word}Better'] = sig(sel, key)

    def tci(r, alg):
        # отношение среднего времени алгоритма к среднему времени PBILS с интервалом
        return stats.ratio_ci(r[alg + '_times'], r['pbils_times'], stats.gen('time', r['instance'], r['k'], alg))
    # утверждения о времени: на G(n, q) от 5000 вершин PBILS быстрее CSW и A3, на реальных графах от 1000 вершин —
    # быстрее CSW; интервал отношения нигде не содержит 1
    for r in gnp:
        if r['k'] in APX_LS and r['n'] >= 5000 and r.get(APX[r['k']] + '_times'):
            assert tci(r, APX[r['k']])[1] > 1, r['instance']
    for r in real:
        if r['k'] == 2 and r['n'] >= 1000 and r.get('csw_cuda_status') == 'ok':
            assert tci(r, 'csw_cuda')[1] > 1, r['instance']
    # A3 против PBILS на реальных графах от 2708 вершин: где разность времён незначима, текст называет графы
    a3t = [r for r in real if r['k'] == 3 and r.get('a3_cuda_times') and r.get('pbils_t') and r['n'] >= 2708]
    ns = [r for r in a3t if tci(r, 'a3_cuda')[1] <= 1 <= tci(r, 'a3_cuda')[2]]
    assert all(r['a3_cuda_t'] > r['pbils_t'] for r in ns), 'текст: на этих графах среднее время PBILS меньше'
    out['RealAThreeTimeNsNote'] = (phrase('time_ns').format(names=listing(
        [r['instance'].replace('_', chr(92) + '_') for r in ns], 'list_and')) if ns else '')
    # наибольшее отклонение конца 95-процентного интервала от среднего в процентах среднего (интервалы бутстрепа
    # несимметричны, поэтому берётся дальний конец): значение PBILS — на всех парах; время PBILS и приближённых
    # алгоритмов — на парах со средним временем не меньше 0,1 с; отношения времён на рис. fig:time
    def dev(v, key):
        return 100 * max(v[key + '_mean'] - v[key + '_lo'], v[key + '_hi'] - v[key + '_mean']) / v[key + '_mean']
    summ = stats.pbils_summary()
    half = [dev(v, 'f') for v in summ.values()]
    out['PbilsCostHalfMax'] = decimal(f'{up(max(half), 2):.2f}')
    half_t = [dev(v, 't') for v in summ.values() if v['t_mean'] >= 0.1]
    out['PbilsTimeHalfMax'] = str(math.ceil(max(half_t)))
    apx = stats.approx_timing()
    half_a = [dev(v, 't') for v in apx.values() if v['t_mean'] >= 0.1]
    out['ApxTimeHalfMax'] = str(math.ceil(max(half_a)))
    # полосы рис. fig:time: при n ≥ 200 и отдельно при n = 100, где время PBILS порядка миллисекунды
    bands = time_ratio_bands(rows)
    half_fig = {n: 100 * max(max(v - lo, hi - v) / v for (v, lo, hi, m) in bands.values() if (m == 100) == (n == 100))
                for n in (100, 200)}
    out['TimeFigHalfMax'] = str(math.ceil(half_fig[200]))
    out['TimeFigHalfMaxHundred'] = str(math.ceil(half_fig[100]))
    assert half_fig[100] > half_fig[200]


def time_ratio_bands(rows):
    # (имя набора параметров G(n, q), k) → (отношение среднего по графам набора времени приближённого алгоритма к
    # среднему времени PBILS, концы 95-процентного бутстреп-интервала, n): точки и полосы рис. fig:time. Повторы
    # перевыбираются внутри каждого графа, графы фиксированы.
    import numpy as np
    import stats
    groups = {}
    for r in rows.values():
        if r['family'].startswith('gnp') and r['n'] >= 100:
            groups.setdefault((config_name(r), r['k']), []).append(r)
    out = {}
    for (name, k), rs in groups.items():
        alg = APX[k]
        if len(rs) != len(SEEDS) or not all(r.get(alg + '_times') and r.get('pbils_times') for r in rs):
            continue
        rng = stats.gen('fig_time', name, k)
        num_b = np.mean([stats.boot_means(r[alg + '_times'], rng) for r in rs], axis=0)
        den_b = np.mean([stats.boot_means(r['pbils_times'], rng) for r in rs], axis=0)
        point = mean([mean(r[alg + '_times']) for r in rs]) / mean([mean(r['pbils_times']) for r in rs])
        out[(name, k)] = (point,) + stats.interval(num_b / den_b) + (rs[0]['n'],)
    return out


def ablation_pairs(rows):
    # набор абляции — как в campaign.sh: G(n, q) с n ≥ 1000 и реальные графы до ABLATION_MAX_REAL_N вершин
    return {key for key, r in rows.items() if 'pbils_f' in r and (
        r['family'].startswith('gnp') and r['n'] >= 1000 or r['family'] == 'real' and r['n'] <= ABLATION_MAX_REAL_N)}


def delta_class(r):
    return 'gnp' if r['family'].startswith('gnp') else 'road' if r['instance'].startswith(ROADS) else 'other'


def delta_results(rows):
    # δ → прогоны конфигурации статьи с этим δ на парах абляции и на всех графах дорог: записи stats.ablation с
    # разностью средних значений d = (δ − 0,4)/0,4 в процентах; поправка Холма — по всем парам одного δ
    import stats
    partial = os.environ.get('COMPARE_PARTIAL') == '1'
    expected = ablation_pairs(rows) | {key for key, r in rows.items() if r['family'] == 'real' and 'pbils_f' in r
                                       and r['instance'].startswith(ROADS)}
    res = stats.ablation(configs=stats.DELTAS)
    out = {}
    for config, delta in sorted(stats.DELTAS.items(), key=lambda x: x[1]):
        sel = res[config]
        if not partial:
            assert {(r['instance'], r['k']) for r in sel} == expected, (config, len(sel), len(expected))
            assert all(r['runs'] == REPEAT_RUNS for r in sel), config
        for r in sel:
            row = rows[(r['instance'], r['k'])]
            r.update(n=row['n'], m=row['m'], cls=delta_class(r), row=row)
        out[delta] = sel
    return out


def write_ablation(rows, out):
    # Табл. tab:ablation и макросы Abl…: конфигурация статьи против каждого варианта по парам (граф, p) набора
    # абляции; строки таблицы — p, по блоку столбцов на вариант из ABLATION_PRINTED. Значимо — критерий Манна — Уитни
    # отвергает равенство на уровне 0,05 с поправкой Холма по парам, вошедшим в сравнение варианта; разность — медиана по парам (вариант − статья)/статья в %, положительная — статья лучше;
    # время — среднее геометрическое по парам отношений средних времён (вариант/статья). COMPARE_PARTIAL=1 — черновик
    # до конца кампании: вариант без данных пропускается, его макросы — «??».
    from scipy import stats as st
    import stats
    partial = os.environ.get('COMPARE_PARTIAL') == '1'
    res = stats.ablation()
    table, summary, by_p = {}, {}, {}
    expected = ablation_pairs(rows)
    for config, word in ABLATION:
        sel = res.get(config, [])
        if not partial:
            assert {(r['instance'], r['k']) for r in sel} == expected, (config, len(sel), len(expected))
            assert all(r['runs'] == REPEAT_RUNS for r in sel), config
        for r in sel:
            r['n'] = rows[(r['instance'], r['k'])]['n']
        if config == 'index_ties':
            big = [r for r in sel if r['n'] > SHUFFLE_MAX_N]
            assert all(r['identical'] for r in big), [r['instance'] for r in big if not r['identical']]
            out['AblIndexTiesIdentical'] = len(big) if big or not partial else '??'
            sel = [r for r in sel if r['n'] <= SHUFFLE_MAX_N]
        if not sel:
            assert partial, config
            out.update({f'Abl{word}{x}': '??' for x in ('Pairs', 'Better', 'Worse', 'Median', 'TimeGeo', 'IterGeo',
                                                         'IterTimeGeo')})
            continue
        for r, adj in zip(sel, stats.holm([r['p'] for r in sel])):  # поправка Холма по парам, вошедшим в сравнение
            r['p_holm'] = adj
        ks = sorted({r['k'] for r in sel})

        def geo(values):
            return math.exp(mean([math.log(x) for x in values]))
        for k in ks + [None]:
            part = [r for r in sel if k is None or r['k'] == k]
            better = sum(r['p_holm'] < stats.ALPHA and r['d'] > 0 for r in part)
            worse = sum(r['p_holm'] < stats.ALPHA and r['d'] < 0 for r in part)
            ds = sorted(r['d'] for r in part)
            med = ds[len(ds) // 2] if len(ds) % 2 else mean(ds[len(ds) // 2 - 1:len(ds) // 2 + 1])
            t_geo, it_geo = geo([r['t_ratio'] for r in part]), geo([r['it_ratio'] for r in part])
            by_p[config, k] = (better, med, it_geo)
            if config in ABLATION_PRINTED:
                line = table.setdefault(k, [str(k) if k else phrase('all_p'), str(len(part))])
                assert line[1] == str(len(part)), (config, k)  # число задач в таблице общее для вариантов
                line += [str(better), str(worse),
                         decimal(f'{med + 0.0:.4f}').replace('-0.0000', '0.0000').replace('-', '$-$'),
                         decimal(f'{it_geo:.2f}'), decimal(f'{t_geo:.2f}')]
            if k is None:
                # время на итерацию: среднее геометрическое по парам отношения времён, делённого на отношение итераций
                out.update({f'Abl{word}Pairs': len(part), f'Abl{word}Better': better, f'Abl{word}Worse': worse,
                            f'Abl{word}Median': decimal(f'{med:.3f}'), f'Abl{word}TimeGeo': decimal(f'{t_geo:.2f}'),
                            f'Abl{word}IterGeo': decimal(f'{it_geo:.2f}'),
                            f'Abl{word}IterTimeGeo': decimal(f'{geo([r["t_ratio"] / r["it_ratio"] for r in part]):.2f}')})
                # на скольких парах среднее значение статьи меньше (больше), чем у варианта, и критерий знаков по парам
                lower, higher = sum(r['d'] > 0 for r in part), sum(r['d'] < 0 for r in part)
                sign_p = st.binomtest(lower, lower + higher, 0.5).pvalue
                out.update({f'Abl{word}Lower': lower, f'Abl{word}Higher': higher})
                # выводы текста п. sec:ablation: [BR26] и вариант без шага 3 — статья значимо лучше на большинстве пар и
                # нигде не хуже; T = 5 и ничьи по номеру — по отдельности значимы лишь немногие пары, но среднее
                # значение статьи меньше на большинстве пар (критерий знаков p < 10⁻⁶); варианты делают меньше итераций
                if config in ('original', 'no_gww'):
                    assert worse == 0 and 2 * better > len(part), (config, better, worse, len(part))
                else:
                    assert better + worse < 0.05 * len(part) and lower > 2 * higher and sign_p < 1e-6,                         (config, better, worse, lower, higher, sign_p)
                assert it_geo < 1, (config, it_geo)
                summary[config] = {'better': better, 'worse': worse, 'it': it_geo, 'time': t_geo, 'median': med,
                                   'per_it': geo([r['t_ratio'] / r['it_ratio'] for r in part]),
                                   'better_k2': sum(r['p_holm'] < stats.ALPHA and r['d'] > 0 for r in part
                                                    if r['k'] == 2)}
    write('ablation', '\n'.join(('\\midrule\n' if k is None else '') + cells(line) + ' \\\\'
                                for k, line in table.items()) + '\n')
    if len(summary) == len(ABLATION):
        # слова текста п. sec:ablation, аннотации и заключения: PBILS-GWW значимо лучше PBILS на большинстве задач и нигде не
        # хуже (проверено выше), при p ≥ 3 выигрыш по медиане больше, чем при p = 2, итераций у PBILS меньше при каждом p.
        # Собственные варианты в текст не идут, проверки ниже следят за данными: шаг 3 — основное отличие при p ≥ 3
        g, t5, ties = summary['no_gww'], summary['t5'], summary['index_ties']
        assert all(by_p['original', k][1] > by_p['original', 2][1] for k in GNP_KS if k > 2), by_p
        assert all(by_p['original', k][2] < 1 for k in GNP_KS), by_p
        assert all(by_p['no_gww', k][i] > 0.8 * by_p['original', k][i] for k in GNP_KS if k > 2 for i in (0, 1)), by_p
        assert t5['better'] == t5['worse'] == 0 and ties['better'] > 0 and ties['worse'] > 0, (t5, ties)
        assert g['better'] > max(t5['better'], ties['better']) and g['better_k2'] <= 0.05 * g['better'], g
        assert 0.97 <= g['per_it'] <= 1.05 and g['it'] < 0.95, g
        assert ties['it'] >= 0.95 and ties['per_it'] <= 0.95, ties
        assert all(0.95 <= t5[x] <= 1.05 for x in ('it', 'time')), t5


def write_delta(rows, out):
    # Табл. tab:delta (δ против 0,4 по классам графов и p) и макросы Delta… п. sec:delta. Значимость — как в абляции:
    # критерий Манна — Уитни с поправкой Холма по всем парам одного δ; против детерминированных алгоритмов — Уилкоксон с
    # поправкой Холма по графам. Изменение разрыва f − L — медиана по парам в процентах, отрицательная — меньшее δ лучше.
    import stats
    res = delta_results(rows)

    def median(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if len(xs) % 2 else mean(xs[len(xs) // 2 - 1:len(xs) // 2 + 1])

    def geo(xs):
        return math.exp(mean([math.log(x) for x in xs]))

    def gap_change(r):
        lb = r['row']['lb']
        base, other = r['mean_ours'] - lb, mean(r['runs_f']) - lb
        if base == other:
            return 0.0
        assert base > 0, r['instance']
        return 100 * (other - base) / base

    blocks, table = [], {}
    for cls in ('road', 'other', 'gnp'):
        lines = []
        ks = sorted({r['k'] for sel in res.values() for r in sel if r['cls'] == cls})
        for k in ks:
            line = [phrase('delta_class')[cls] if k == ks[0] else '', str(k)]
            for d, sel in res.items():
                part = [r for r in sel if r['cls'] == cls and r['k'] == k]
                sig = [r for r in part if r['p_holm'] < stats.ALPHA]
                iters = [i for r in part for i in r['iters']]
                t = dict(pairs=len(part), better=sum(r['d'] < 0 for r in sig), worse=sum(r['d'] > 0 for r in sig),
                         med=median([gap_change(r) for r in part]), cap=100 * sum(i >= ITER_MAX for i in iters) / len(iters),
                         it=geo([r['it_ratio'] for r in part]), time=geo([r['t_ratio'] for r in part]))
                assert all(x < PBILS_LIMIT for r in part for x in r['times'])
                table[(cls, k, d)] = t
                if len(line) == 2:
                    line.append(str(t['pairs']))
                med = f"{t['med']:.1f}"
                line += [f"{t['better']}/{t['worse']}", decimal('0.0' if med == '-0.0' else med).replace('-', '$-$'),
                         str(round(t['cap']))]
            lines.append(cells(line) + ' \\\\')
        blocks.append('\n'.join(lines))
    write('delta', '\n\\midrule\n'.join(blocks) + '\n')

    def one(x):
        return decimal(f'{x:.1f}')
    out['DeltaPairs'] = len(res[0.05])
    # графы дорог: любое меньшее δ значимо лучше на каждой паре; медианы уменьшения разрыва, наружу
    road = [t for (cls, k, d), t in table.items() if cls == 'road']
    assert all(t['better'] == t['pairs'] and t['worse'] == 0 for t in road)
    out['DeltaRoadGapMin'] = str(math.floor(min(-t['med'] for t in road)))
    out['DeltaRoadGapMax'] = str(math.ceil(max(-t['med'] for t in road)))
    out['DeltaRoadIterMax'] = one(up(max(t['it'] for t in road), 1))
    out['DeltaRoadTimeMax'] = one(up(max(t['time'] for t in road), 1))
    # G(n, q): при p = 2 δ = 0,2 лучше на всех парах; при p ≥ 3 любое меньшее δ хуже, незначимо только на части пар с
    # p = 3 и δ = 0,2
    t = table[('gnp', 2, 0.2)]
    assert t['better'] == t['pairs']
    out['DeltaGnpTwoPairs'], out['DeltaGnpTwoGap'] = t['pairs'], one(-t['med'])
    big = {key: t for key, t in table.items() if key[0] == 'gnp' and key[1] >= 3}
    ns = [key for key, t in big.items() if t['worse'] < t['pairs']]
    assert ns == [('gnp', 3, 0.2)] and all(t['better'] == 0 for t in big.values()), ns
    out['DeltaGnpThreeNs'], out['DeltaGnpThreePairs'] = big[ns[0]]['pairs'] - big[ns[0]]['worse'], big[ns[0]]['pairs']
    out['DeltaGnpGapMin'] = one(-up(-min(t['med'] for t in big.values()), 1))
    out['DeltaGnpGapMax'] = one(up(max(t['med'] for t in big.values()), 1))
    # другие реальные графы: разности в обе стороны
    other = [t for (cls, k, d), t in table.items() if cls == 'other']
    assert any(t['better'] > t['worse'] for t in other) and any(t['better'] < t['worse'] for t in other)
    # доля запусков, остановленных пределом I_max, при δ = 0,4 — наибольшая по строкам таблицы
    keys = {(r['instance'], r['k']) for r in res[0.05]}
    base = {}
    for key in keys:
        base.setdefault((delta_class(rows[key]), key[1]), []).extend(rows[key]['pbils_runs_iters'])
    out['DeltaCapBaseMax'] = one(up(max(100 * mean([i >= ITER_MAX for i in v]) for v in base.values()), 1))
    # графы дорог против CSW, A3 и спектрального деления: на скольких графах они значимо лучше при каждом меньшем δ
    for k, rival, word in ((2, 'spectral_f', 'Spec'), (2, 'csw_cuda_f', 'Csw'), (3, 'a3_cuda_f', 'AThree')):
        counts = []
        for d, sel in res.items():
            part = [r for r in sel if r['cls'] == 'road' and r['k'] == k and r['row'].get(rival) is not None]
            adj = stats.holm([stats.wilcoxon_p(r['runs_f'], r['row'][rival]) for r in part])
            counts.append(sum(a < stats.ALPHA and mean(r['runs_f']) > r['row'][rival] for a, r in zip(adj, part)))
        out[f'DeltaRoad{word}Pairs'] = len(part)
        out[f'DeltaRoad{word}Min'], out[f'DeltaRoad{word}Max'] = min(counts), max(counts)
    assert out['DeltaRoadSpecMin'] == out['DeltaRoadSpecPairs'], 'текст: спектральное деление лучше при всех δ'


def write_numbers(rows, agg):
    # Числа, которые текст статьи берёт из данных: \newcommand{\Имя}{значение}. Диапазоны и счёт графов — по каждому
    # графу (rows), зависимость от n и k — по средним по графам набора параметров (agg).
    out = {'ALG': ALG_NAME} if LANG == 'en' else {}
    out['Graphs'] = len(SEEDS)
    small = [r for r in rows.values() if r['family'].startswith('gnp') and r.get('n') and r['n'] <= EXACT_MAX_N]
    known = [r for r in small if r.get('opt') is not None]
    out['ExactPairs'] = len(small)
    out['ExactKnown'] = len(known)
    # малые графы: PBILS нашёл OPT в каждом запуске (среднее по запускам равно OPT); из приближённых алгоритмов OPT
    # находили CSW и A3 (на скольких парах из скольких), N¹ₖ при k ≥ 4 — ни разу; наибольшее отношение значения к OPT
    if REPEAT_ACTIVE:
        # по 30 запусков: на скольких парах OPT найден во всех запусках; остальные пары текст называет отдельно (одна
        # фраза: по одному промаху на паре, все такие пары с одним n, промах больше OPT на одно и то же число)
        miss = [r for r in known if any(x != r['opt'] for x in r['pbils_runs_f'])]
        out['ExactPbilsAllPairs'] = len(known) - len(miss)
        out['ExactPbilsRuns'] = num_text(sum(len(r['pbils_runs_f']) for r in known))
        out['ExactPbilsHitRuns'] = num_text(sum(x == r['opt'] for r in known for x in r['pbils_runs_f']))
        if miss:
            hits = {sum(x == r['opt'] for x in r['pbils_runs_f']) for r in miss}
            excess = {x - r['opt'] for r in miss for x in r['pbils_runs_f'] if x != r['opt']}
            sizes = {r['n'] for r in miss}
            assert len(hits) == len(excess) == len(sizes) == 1 and hits == {REPEAT_RUNS - 1}, (hits, excess, sizes)
            assert len(miss) <= 3 and len(known) - len(miss) > len(miss)
            out['ExactPbilsMissNote'] = phrase('exact_miss').format(
                count=phrase('count_word')[len(miss)], all=phrase('all_word')[len(miss)], hit=hits.pop(),
                runs=REPEAT_RUNS, n=sizes.pop(),
                excess=excess.pop())
        else:
            out['ExactPbilsMissNote'] = ''
    else:
        assert all(r.get('pbils_f') == r['opt'] for r in known)
    for alg, word, ks in (('csw', 'Csw', (2,)), ('a3', 'AThree', (3,)), ('iin_cuda', 'Iin', (4, 5))):
        sel = [r for r in known if r['k'] in ks and r.get(alg + '_f') is not None]
        out[f'Exact{word}Pairs'] = len(sel)
        out[f'Exact{word}Opt'] = sum(r[alg + '_f'] == r['opt'] for r in sel)
        out[f'Exact{word}Max'] = fmt_ratio(max(r[alg + '_f'] / r['opt'] for r in sel), ceil=True) if sel else '---'
        if alg == 'iin_cuda':
            assert out[f'Exact{word}Opt'] == 0, alg
        else:
            assert 0 < out[f'Exact{word}Opt'] < len(sel), alg
    # п. sec:setup: A3 против A1 при k = 3 (значения на CPU), на всех парах, где получены оба решения
    both = [r for r in rows.values() if r['k'] == 3 and r.get('a1_f') is not None and r.get('a3_f') is not None]
    a1_better = [r for r in both if r['a1_f'] < r['a3_f']]
    out['AOneAThreePairs'] = len(both)
    out['AOneBetterPairs'] = len(a1_better)
    assert len(a1_better) <= 1, [r['instance'] for r in a1_better]
    out['AOneBetterNote'] = (phrase('a1_better').format(n=a1_better[0]['n'],
                                                        diff=a1_better[0]['a3_f'] - a1_better[0]['a1_f'])
                             if a1_better else '')
    gnp = [r for r in rows.values() if r['family'].startswith('gnp') and r['n'] >= 100]

    def excess(sel, key):
        # на сколько процентов значение алгоритма больше значения PBILS (среднего по запускам)
        return [100 * (r[key] - r['pbils_f']) / r['pbils_f'] for r in sel if r.get(key) and r.get('pbils_f')]

    # N¹ₖ (k ≥ 4) против PBILS по всем плотностям; текст: больше всего при p = 0,1, то есть там все превышения больше,
    # чем при других p
    gnp4 = [r for r in gnp if r['k'] >= 4]
    exc = excess(gnp4, 'iin_cuda_f')
    # концы диапазона наружу (п. sec:setup): нижний вниз, верхний вверх
    out['ExcessIinMin'] = str(math.floor(min(exc))) if exc else '---'
    out['ExcessIinMax'] = str(math.ceil(max(exc))) if exc else '---'
    by_p = {p: excess([r for r in gnp4 if r['p'] == p], 'iin_cuda_f') for p in GNP_DENSITIES}
    assert min(by_p[0.1]) > max(max(v) for p, v in by_p.items() if p != 0.1), by_p
    # f/L для PBILS при n ≥ 200 и при n = 100; границы диапазонов наружу: текст даёт верхнюю и как «не более чем в …»
    for word, sel in (('Gnp', [r for r in gnp if r['n'] >= 200]), ('Hundred', [r for r in gnp if r['n'] == 100])):
        gaps = [r['pbils_f'] / r['lb'] for r in sel if r.get('pbils_f') and r.get('lb')]
        out[f'Gap{word}Min'] = dec3(-up(-min(gaps), 3)) if gaps else '---'
        out[f'Gap{word}Max'] = dec3(up(max(gaps), 3)) if gaps else '---'
        if LANG == 'en':  # то же как погрешность (f − L)/L в процентах, концы наружу
            out[f'GapPct{word}Min'] = decimal(f'{-up(-100 * (min(gaps) - 1), 1):.1f}')
            out[f'GapPct{word}Max'] = decimal(f'{up(100 * (max(gaps) - 1), 1):.1f}')
    # Наибольшее n, при котором алгоритм уложился в лимит, по плотностям: диапазон «от … до …» или одно число.
    for alg, k, word in [('iin_cuda', 4, 'IinFour'), ('iin_cuda', 5, 'IinFive'), ('csw_cuda', 2, 'Csw'),
                         ('a3_cuda', 3, 'AThree')]:
        done = {}
        for r in gnp:
            if r['k'] == k and r.get(alg + '_status') == 'ok':
                done[r['p']] = max(done.get(r['p'], 0), r['n'])
        lo = num_text(min(done.values())) if done else '---'
        hi = num_text(max(done.values())) if done else '---'
        out[f'MaxN{word}'] = f'${lo}$' if lo == hi else f'${lo}$--${hi}$'
    # текст п. sec:gnp: граница N¹ₖ одна для всех p или зависит от p
    same = '--' not in out['MaxNIinFour'] and '--' not in out['MaxNIinFive']
    out['MaxNIinByP'] = phrase('iin_by_p')[0 if same else 1]
    # самый долгий учтённый запуск PBILS на G(n, p)
    out['PbilsMaxTimeGnp'] = sec(max((r['pbils_tmax'] for r in gnp if r.get('pbils_tmax')), default=None), ceil=True)
    real = [r for r in rows.values() if r['family'] == 'real']
    roads = [r for r in real if r['instance'].startswith(ROADS) and r.get('pbils_f')]
    # N¹₅ на графах реальных систем при k = 5 и где он уложился в лимит
    five = [r for r in real if r['k'] == 5]
    out['RealPairsFive'] = len(five)
    out['RealDoneIinFive'] = sum(r.get('iin_cuda_status') == 'ok' for r in five)
    gap = [(r['pbils_f'] - r['lb']) / r['m'] for r in real if r.get('pbils_f') and r.get('lb') and r['n'] >= 2708]
    out['RealGapEdgesMin'] = dec3(-up(-min(gap), 3)) if gap else '---'
    out['RealGapEdgesMax'] = dec3(up(max(gap), 3)) if gap else '---'
    ratio_big = [r['pbils_f'] / r['lb'] for r in real if r.get('pbils_f') and r.get('lb') and r['n'] >= 2708]
    if LANG == 'en':
        out['RealGapPctMax'] = decimal(f'{up(100 * (max(ratio_big) - 1), 2):.2f}')
    out['RealRatioMax'] = decimal(f'{up(max(ratio_big), 3):.3f}') if ratio_big else '---'
    spec = [r for r in real if r['k'] == 2 and r.get('spectral_f') is not None and r.get('pbils_f')]
    out['SpectralPairs'] = len(spec)
    out['SpectralBetter'] = sum(r['spectral_f'] < r['pbils_f'] for r in spec)
    # самый долгий учтённый запуск PBILS на графах реальных систем; текст: по лимиту 3600 с ни один не остановлен
    if REPEAT_ACTIVE:
        # по 30 запусков: лимит остановил часть запусков на одной паре — текст называет её и сколько запусков, а время
        # даёт по остальным парам
        stopped = [r for r in real if r.get('pbils_times') and max(r['pbils_times']) >= PBILS_LIMIT]
        assert len(stopped) == 1, [(r['instance'], r['k']) for r in stopped]
        h = stopped[0]
        out.update(PbilsLimitGraph=h['instance'].replace('_', chr(92) + '_'), PbilsLimitP=h['k'],
                   PbilsLimitRuns=sum(t >= PBILS_LIMIT for t in h['pbils_times']))
        longest = max(r['pbils_tmax'] for r in real if r.get('pbils_tmax') and r is not h)
    else:
        longest = max((r['pbils_tmax'] for r in real if r.get('pbils_tmax')), default=None)
    assert longest is None or longest < PBILS_LIMIT
    out['PbilsMaxTimeReal'] = sec(longest, ceil=True)
    # Алгоритм с локальным поиском (CSW при k = 2, A3 при k = 3) против PBILS: число графов, где он лучше, и разность
    # (f − f_PBILS)/f_PBILS в процентах; на G(n, p) — графы от 100 вершин.
    def pct(x, ceil=False, floor=False):
        # концы диапазонов разностей округляются наружу: текст даёт их и как границы («не более чем на …»)
        digits = 3 if abs(x) < 0.1 else 2
        x = up(x, digits) if ceil else -up(-x, digits) if floor else x
        return decimal(f'{x:.{digits}f}').replace('-', '$-$')

    for fam, word_f in (('gnp', 'Gnp'), ('real', 'Real')):
        for k, word_k in ((2, 'Two'), (3, 'Three')):
            ls = APX[k]
            sel = [r for r in rows.values() if r['family'].startswith(fam) and r['k'] == k and r.get(ls + '_f')
                   and r.get('pbils_f') and (fam == 'real' or r['n'] >= 100)]
            diff = sorted(100 * (r[ls + '_f'] - r['pbils_f']) / r['pbils_f'] for r in sel)
            better = sum(d < 0 for d in diff)
            out[f'{word_f}Ls{word_k}Pairs'] = len(diff)
            if fam == 'gnp' and k == 3:
                # текст и заключение: «больше», а не «не меньше» — равенства тоже нет
                assert better == 0 and diff[0] > 0, 'текст: на G(n, p) значение A3 больше значения PBILS на всех графах'
            else:
                out[f'{word_f}Ls{word_k}Better'] = better
            if fam == 'gnp' and k == 2:
                # из графов, где CSW лучше среднего значения PBILS: на скольких CSW лучше и лучшего из запусков PBILS
                out['GnpLsTwoBetterAll'] = sum(r[ls + '_f'] < r['pbils_fmin'] for r in sel)
            out[f'{word_f}Ls{word_k}DiffMin'] = pct(diff[0], floor=True) if diff else '---'
            out[f'{word_f}Ls{word_k}DiffMax'] = pct(diff[-1], ceil=True) if diff else '---'
    # наибольшее превышение значения PBILS по G(n, p) от 100 вершин и графам реальных систем вместе (заключение: «не
    # более чем на …», поэтому вверх)
    for k, word_k in ((2, 'Two'), (3, 'Three')):
        ls = APX[k]
        diff = [100 * (r[ls + '_f'] - r['pbils_f']) / r['pbils_f'] for r in gnp + real
                if r['k'] == k and r.get(ls + '_f') and r.get('pbils_f')]
        out[f'Ls{word_k}DiffMax'] = pct(max(diff), ceil=True) if diff else '---'
    write_numbers_experiment(rows, out, gnp, real, roads, dec3)
    write_numbers_spectral(rows, out, gnp, real, dec3)
    write_numbers_bounds_fig(rows, out)
    write_numbers_bounds_text(rows, agg, out)
    check_experiment_claims(rows)
    # слова заключения без чисел: «почти всегда», «большинство», «лишь на небольших графах», «большая часть выигрыша»
    assert out['RealSpecBestPairs'] >= 0.85 * out['RealBigPairs']
    assert 2 * out['RealAThreeFaster'] > out['RealAThreeTimePairs']
    assert float(out['GainShareMin'].replace(phrase('dec'), '.')) > 0.5
    iin5 = [r['n'] for r in rows.values() if r['k'] == 5 and r.get('iin_cuda_status') == 'ok']
    assert max(iin5) <= 1222, 'заключение: N¹₅ уложился в лимит лишь на небольших графах'
    assert out['GnpLsTwoBetter'] > 0
    if REPEAT_ACTIVE:
        write_numbers_stats(rows, out, gnp, real, roads)
        write_numbers_summary(rows, out)
        write_ablation(rows, out)
        write_delta(rows, out)
    lines = [f'\\newcommand{{\\{name}}}{{{value}}}' for name, value in out.items()]
    write('numbers', '\n'.join(lines) + '\n')
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    lang_from_args()
    rows = collect()
    for r in rows.values():
        comb = [r.get(key) for key in BOUND_KEYS[:8] if r.get(key) is not None]
        r['best_comb'] = max(comb) if comb else None
    os.makedirs(RESULTS, exist_ok=True)
    keys = sorted({key for r in rows.values() for key in r})
    summary = {'ru': 'summary.csv', 'en': 'summary_en.csv'}[LANG]
    with open(os.path.join(RESULTS, summary), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for key in sorted(rows):
            w.writerow(rows[key])
    # таблицы — по строкам aggregate: средние по графам набора параметров
    agg = aggregate(rows)
    table_exact(agg)
    table_graphs(agg)
    for p in GNP_DENSITIES:
        items = [(gnp_name(n, p), num(n)) for n in GNP_MAIN if (gnp_name(n, p), 2) in agg]
        table_algorithms(agg, items, f'gnp_p{p}')
    for group, (names, _) in REAL_GROUPS.items():
        items = [(name, name.replace('_', '\\_')) for name in names if (name, 2) in agg]
        table_algorithms(agg, items, f'real_{group}', with_spectral=True, with_ratio=group == 'small')
    real_small = [(name, name.replace('_', '\\_')) for name in REAL_GROUPS['small'][0] if (name, 2) in agg]
    table_bounds(agg, real_small, 'bounds_real')
    numbers = write_numbers(rows, agg)
    print(f'строк в сводке: {len(rows)}; таблицы — {article_dir("tables")}')
    print(numbers)


if __name__ == '__main__':
    main()
