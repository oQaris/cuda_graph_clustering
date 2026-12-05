# Сводит результаты docs/data/compare/*.jsonl в одну таблицу (docs/data/compare/summary.csv) и строит таблицы LaTeX
# для статьи (docs/compare/article/tables/*.tex). Ни одно число статьи не набирается вручную.
#   python docs/compare/tables.py
import csv
import json
import math
import os
import sys

from instances import (EXACT_MAX_N, GNP_DENSITIES, GNP_KS, LP_MAX_N, REAL_GROUPS, RESULTS, ROOT, SEEDS, gnp_name,
                       instances, planted_name)
from run import PBILS_RUNS

TABLES = os.path.join(ROOT, 'docs', 'compare', 'article', 'tables')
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
        # совпадает с оценкой spectral_bounds.jsonl
        # текст п. sec:setup: значение подтверждено на всех графах
        assert x['instance'] in certified, f'λ₁(J + Diag z) не подтверждено: {x["instance"]}'
        for k, b in x['k'].items():
            r = row(x['instance'], int(k))
            assert b['sign'] == r['spec0'], (x['instance'], k)
            r.update(spec=b['shift'], spec_t=x['seconds'], spec_method=x['method'])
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
        return '$<$0{,}01'
    digits = 2 if t < 10 else 1 if t < 100 else 0
    if ceil:
        t = up(t, digits)
    if floor:
        t = -up(-t, digits)
    return f'{t:.{digits}f}'.replace('.', '{,}')


def times_word(hi):
    # «в … раз» или «в … раза»: слово согласуется с верхним концом диапазона, записанным в тексте (дробное, с
    # десятичной запятой {,}, — «раза»; \, — пробел между разрядами)
    if '{,}' in hi:
        return 'раза'
    x = int(hi.replace('\\,', ''))
    return 'раза' if x % 10 in (2, 3, 4) and x % 100 not in (12, 13, 14) else 'раз'


def ratio(a, b):
    if a is None or b is None or b == 0:
        return '---'
    return f'{a / b:.3f}'.replace('.', '{,}')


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
    # Табл. tab:exact: OPT, лучший из приближённых алгоритмов, PBILS, ЛП+ и оценка через матрицу знаков. Других оценок
    # в таблице нет: на этих графах наибольшая из пяти оценок — ЛП+ или матрица знаков (проверяет write_numbers_bounds).
    # Строки — пары (n, k), столбцы — блоки по p.
    lines = []
    for n in GNP_SMALL:
        for k in GNP_KS:
            vals = [str(n) if k == GNP_KS[0] else '', str(k)]
            for p in GNP_DENSITIES:
                r = rows.get((gnp_name(n, p), k), {})
                vals += [num(r.get(key)) for key in ('opt', 'apx_f', 'pbils_f', 'lp_plus', 'spec')]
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


def table_algorithms(rows, items, label, with_spectral=False, with_ratio=True):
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
            if with_ratio:
                vals += ['---' if r.get('pbils_ratio') is None else f"{r['pbils_ratio']:.3f}".replace('.', '{,}')]
            if with_spectral:
                vals += [share(r.get('pbils_f'), r.get('lb'), r.get('m')), num(r.get('spectral_f'))]
            lines.append(cells(vals) + ' \\\\')
        lines.append('\\addlinespace')
    write(label, '\n'.join(lines[:-1]) + '\n')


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


def dec3(x):
    return f'{x:.3f}'.replace('.', '{,}')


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
    return f'{math.floor(x):.0f}' if x >= 10 else f'{-up(-x, 1):.1f}'.replace('.', '{,}')


def times_hi(x):
    # верхний конец диапазона «в … раз»: вверх
    return f'{math.ceil(x):.0f}' if x >= 10 else f'{up(x, 1):.1f}'.replace('.', '{,}')


def times_span(out, word, values):
    out[word + 'Min'] = times_lo(min(values)) if values else '---'
    out[word + 'Max'] = times_hi(max(values)) if values else '---'
    out[word + 'Times'] = times_word(out[word + 'Max']) if values else 'раз'


def write_numbers_experiment(rows, out, gnp, real, roads, dec3):
    # Числа раздела «Вычислительный эксперимент» о приближённых алгоритмах: gnp — G(n, p) от 100 вершин, roads — графы
    # дорог и транспортных сетей. Приближённый алгоритм при данном k — APX: наши CSW, A3 и N¹ₖ (k ≥ 4), все на GPU.
    def span(values, digits, word):
        # диапазон в тексте округляется наружу: нижний конец вниз, верхний вверх, digits знаков после запятой
        def fmt(x):
            return f'{x:.{digits}f}'.replace('.', '{,}')
        out[word + 'Min'] = fmt(-up(-min(values), digits)) if values else '---'
        out[word + 'Max'] = fmt(up(max(values), digits)) if values else '---'

    def one(x):
        return f'{x:.1f}'.replace('.', '{,}')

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

    def less(r):
        x = 100 * (1 - r['csw_cuda_t'] / r['pbils_t'])
        return str(math.floor(x)) if x >= 1 else f'{math.floor(10 * x) / 10:.1f}'.replace('.', '{,}')
    out['CswSlowRunsNote'] = (', кроме ' + ', '.join(f'{name(r)}, где время CSW меньше на {less(r)}\\,\\%'
                                                      for r in close)) if close else ''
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
    where = f'всех {len(ra3)} графах' if fast == len(ra3) else f'{fast} из {len(ra3)} графов'
    out['RoadAThreeNote'] = (f', в том числе на {where} дорог и транспортных сетей; на этих графах и значение A3'
                             ' меньше значения PBILS') if fast else ''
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
    def and_list(items):
        return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' и ' + items[-1]

    over = [r for r in real if r.get('pbils_tmax') and r['pbils_tmax'] > 600]
    out['PbilsOverCount'] = len(over)
    # перечень по k: «при k = 3 на …, а при k = 2 на …», сначала k с большим числом графов
    by_k = {}
    for r in over:
        by_k.setdefault(r['k'], []).append(name(r))
    groups = sorted(by_k.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    assert len(groups) <= 2, groups
    out['PbilsOverList'] = ', а '.join(f'при $k={k}$ на ' + and_list(v) for k, v in groups)
    ls_over = [r for r in over if r['k'] in APX_LS and r.get(APX[r['k']] + '_f') is not None]
    if not ls_over:
        out['PbilsOverNote'] = '; на этих парах CSW и A3 не получили решений'
    else:
        # там, где и PBILS дольше 600 с, и CSW или A3 уложился в лимит: на каких графах его значение меньше
        better = [r for r in ls_over if r[APX[r['k']] + '_f'] < r['pbils_f']]
        names = ' и '.join(sorted({words[r['k']] for r in ls_over}))
        one_k = len({r['k'] for r in ls_over}) == 1
        listed = and_list([name(r) if one_k else f"{name(r)} при $k={r['k']}$" for r in ls_over])
        tail = (', и оно лучше решения PBILS' if len(better) == len(ls_over) else
                ', и оно хуже решения PBILS' if not better else
                ', и оно лучше решения PBILS только на ' + ' и '.join(name(r) for r in better))
        out['PbilsOverNote'] = f'; из них {names} получил решение на {listed}{tail}'
    # графы от 148 801 вершины: где CSW (k = 2) и A3 (k = 3) уложились в лимит
    big = [r for r in real if r['n'] >= 148801]
    done = {alg: sorted({name(r) for r in big if r.get(alg + '_status') == 'ok'}) for alg in ('csw_cuda', 'a3_cuda')}
    parts = []
    for i, (alg, title) in enumerate((('csw_cuda', 'CSW'), ('a3_cuda', 'A3'))):
        in_limit = ' в лимит' if i == 0 else ''  # «в лимит» — только в первой части
        parts.append(f'{title} не уложился{in_limit} ни на одном' if not done[alg] else
                     f'{title} уложился{in_limit} только на ' + ' и '.join(done[alg]) if len(done[alg]) < 3 else
                     f'{title} уложился{in_limit} на {len(done[alg])} из них')
    out['RealBigApproxNote'] = ', '.join(parts)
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
        return f'{x:.2f}'.replace('.', '{,}')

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
    out['SignRealBelowEdgesMax'] = f'{up(max(below), 1):.1f}'.replace('.', '{,}')
    under = sorted({r['instance'] for r in big if r['spec'] < r['edges']})
    tail = '' if not under else ', кроме ' + ' и '.join(name.replace('_', '\\_') for name in under)
    out['RealSignBelowEdgesNote'] = (', а с подобранным $z$ она не меньше оценки~\\eqref{eq:edges} на всех этих графах'
                                     + tail)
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
    out['GnpShiftGainMax'] = f'{up(max(shift_gain), 2):.2f}'.replace('.', '{,}')
    roads = [r for r in real if r['instance'].startswith(('osm_', 'gtfs_', 'city_roads'))]
    out['RoadLbEdgesMax'] = f'{up(max((r["lb"] - r["edges"]) / r["m"] for r in roads), 4):.4f}'.replace('.', '{,}')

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
    assert slowest['n'] == 100, 'текст: наибольшее время ЛП+ — при n = 100'
    out['TimeLpPlusMax'] = sec(slowest['lp_plus_t'], ceil=True)
    # подпись рис. bounds_gnp: упаковка цепей вычислена на всех G(n, p) (часть — bounds_free.jsonl); там, где OPT
    # известен, среднее значение PBILS равно OPT
    assert all(r.get('p3') is not None for r in gnp), [r['instance'] for r in gnp if r.get('p3') is None]
    assert all(r['pbils_f'] == r['opt'] for r in gnp if r.get('opt') is not None)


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
        return f'{x:.2f}'.replace('.', '{,}')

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
    out['GnpHundredLpBestWhere'] = (f"$G(100;{pdec(lp_best[0]['p'])})$ при $k={lp_best[0]['k']}$" if lp_best else '---')
    # среднее по графам набора отношение f/L для PBILS на G(n, p) от 100 вершин убывает с ростом n и растёт с ростом k;
    # наибольшее значение при n = 10 000 — по каждому графу
    for p in GNP_DENSITIES:
        gap = {(n, k): agg[(gnp_name(n, p), k)]['pbils_ratio'] for n in GNP_MAIN for k in GNP_KS}
        for k in GNP_KS:
            assert all(gap[(a, k)] > gap[(b, k)] for a, b in zip(GNP_MAIN, GNP_MAIN[1:])), (p, k, gap)
        for n in GNP_MAIN:
            assert all(gap[(n, a)] < gap[(n, b)] for a, b in zip(GNP_KS, GNP_KS[1:])), (p, n, gap)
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
    out['RealSpecOtherList'] = '(' + ', '.join(
        f'{name.replace("_", chr(92) + "_")} при $k={",".join(map(str, ks))}$' for name, ks in by_graph.items()) + ')'
    big = [r for r in real if r['n'] >= 2708]
    out['RealLbEdgesMax'] = dec3(up(max((r['lb'] - r['edges']) / r['m'] for r in big), 3))


def check_experiment_claims(rows):
    # Утверждения разделов «Малые графы с известным оптимумом», «Случайные графы» и «Графы реальных систем», которые
    # текст записывает словами («во всех случаях», «на всех графах дорог»): проверка, что данные их не опровергают.
    main = [r for r in rows.values() if main_family(r)]
    real = [r for r in main if r['family'] == 'real']
    roads = [r for r in real if r['instance'].startswith(('osm_', 'gtfs_', 'city_roads'))]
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


def write_numbers(rows, agg):
    # Числа, которые текст статьи берёт из данных: \newcommand{\Имя}{значение}. Диапазоны и счёт графов — по каждому
    # графу (rows), зависимость от n и k — по средним по графам набора параметров (agg).
    out = {'Graphs': len(SEEDS)}
    small = [r for r in rows.values() if r['family'].startswith('gnp') and r.get('n') and r['n'] <= EXACT_MAX_N]
    known = [r for r in small if r.get('opt') is not None]
    out['ExactPairs'] = len(small)
    out['ExactKnown'] = len(known)
    # малые графы: PBILS нашёл OPT в каждом запуске (среднее по запускам равно OPT); из приближённых алгоритмов OPT
    # находили CSW и A3 (на скольких парах из скольких), N¹ₖ при k ≥ 4 — ни разу; наибольшее отношение значения к OPT
    assert all(r.get('pbils_f') == r['opt'] for r in known)
    for alg, word, ks in (('csw', 'Csw', (2,)), ('a3', 'AThree', (3,)), ('iin_cuda', 'Iin', (4, 5))):
        sel = [r for r in known if r['k'] in ks and r.get(alg + '_f') is not None]
        out[f'Exact{word}Pairs'] = len(sel)
        out[f'Exact{word}Opt'] = sum(r[alg + '_f'] == r['opt'] for r in sel)
        out[f'Exact{word}Max'] = fmt_ratio(max(r[alg + '_f'] / r['opt'] for r in sel)) if sel else '---'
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
    out['AOneBetterNote'] = (f": на графе из {a1_better[0]['n']} вершин, где разность равна "
                             f"{a1_better[0]['a3_f'] - a1_better[0]['a1_f']}" if a1_better else '')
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
    out['MaxNIinByP'] = 'при всех~$p$' if same else 'в зависимости от~$p$'
    # самый долгий учтённый запуск PBILS на G(n, p)
    out['PbilsMaxTimeGnp'] = sec(max((r['pbils_tmax'] for r in gnp if r.get('pbils_tmax')), default=None), ceil=True)
    real = [r for r in rows.values() if r['family'] == 'real']
    roads = [r for r in real if r['instance'].startswith(('osm_', 'gtfs_', 'city_roads')) and r.get('pbils_f')]
    # N¹₅ на графах реальных систем при k = 5 и где он уложился в лимит
    five = [r for r in real if r['k'] == 5]
    out['RealPairsFive'] = len(five)
    out['RealDoneIinFive'] = sum(r.get('iin_cuda_status') == 'ok' for r in five)
    gap = [(r['pbils_f'] - r['lb']) / r['m'] for r in real if r.get('pbils_f') and r.get('lb') and r['n'] >= 2708]
    out['RealGapEdgesMin'] = dec3(-up(-min(gap), 3)) if gap else '---'
    out['RealGapEdgesMax'] = dec3(up(max(gap), 3)) if gap else '---'
    ratio_big = [r['pbils_f'] / r['lb'] for r in real if r.get('pbils_f') and r.get('lb') and r['n'] >= 2708]
    out['RealRatioMax'] = f'{up(max(ratio_big), 3):.3f}'.replace('.', '{,}') if ratio_big else '---'
    spec = [r for r in real if r['k'] == 2 and r.get('spectral_f') is not None and r.get('pbils_f')]
    out['SpectralPairs'] = len(spec)
    out['SpectralBetter'] = sum(r['spectral_f'] < r['pbils_f'] for r in spec)
    # самый долгий учтённый запуск PBILS на графах реальных систем; текст: по лимиту 3600 с ни один не остановлен
    longest = max((r['pbils_tmax'] for r in real if r.get('pbils_tmax')), default=None)
    assert longest is None or longest < 3600
    out['PbilsMaxTimeReal'] = sec(longest, ceil=True)
    # Алгоритм с локальным поиском (CSW при k = 2, A3 при k = 3) против PBILS: число графов, где он лучше, и разность
    # (f − f_PBILS)/f_PBILS в процентах; на G(n, p) — графы от 100 вершин.
    def pct(x, ceil=False, floor=False):
        # концы диапазонов разностей округляются наружу: текст даёт их и как границы («не более чем на …»)
        digits = 3 if abs(x) < 0.1 else 2
        x = up(x, digits) if ceil else -up(-x, digits) if floor else x
        return f'{x:.{digits}f}'.replace('.', '{,}').replace('-', '$-$')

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
    assert float(out['GainShareMin'].replace('{,}', '.')) > 0.5
    iin5 = [r['n'] for r in rows.values() if r['k'] == 5 and r.get('iin_cuda_status') == 'ok']
    assert max(iin5) <= 1222, 'заключение: N¹₅ уложился в лимит лишь на небольших графах'
    assert out['GnpLsTwoBetter'] > 0
    # «на графах реальных систем он почти всегда быстрее CSW»: исключений не больше одного
    assert out['CswSlowRunsNote'].count('где время CSW') <= 1
    lines = [f'\\newcommand{{\\{name}}}{{{value}}}' for name, value in out.items()]
    write('numbers', '\n'.join(lines) + '\n')
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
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
    print(f'строк в сводке: {len(rows)}; таблицы — {TABLES}')
    print(numbers)


if __name__ == '__main__':
    main()
