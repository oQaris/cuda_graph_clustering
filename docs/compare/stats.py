# Статистика повторных запусков (docs/compare/repeat.py): бутстреп-интервалы средних и отношений, тесты PBILS против
# детерминированных приближённых алгоритмов с поправкой Холма, граница Клоппера — Пирсона.
#   python docs/compare/stats.py report [--dir D] [--config ours] [--vs original]   сводка по парам (граф, k)
# Выводы — условные при фиксированных графах: бутстреп повторяет прогоны внутри графа, графы не перевыбираются.
import argparse
import json
import math
import os
import sys
import zlib

import numpy as np
from scipy import stats as st

from instances import RESULTS

REPEAT_DIR = os.path.join(RESULTS, 'repeat')
BASE_RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'compare')
BOOT = 10_000
ALPHA = 0.05
SEED = 20261211


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pbils_runs(config='ours', directory=REPEAT_DIR):
    # (граф, k) → прогоны всех кусков и карт по возрастанию сида; прогрев каждого куска не входит
    out, meta, seen = {}, {}, set()
    if not os.path.isdir(directory):
        return out, meta
    for name in sorted(os.listdir(directory)):
        if name.startswith(f'pbils_{config}_card') and name.endswith('.jsonl'):
            for r in load_jsonl(os.path.join(directory, name)):
                if r['key'] in seen:  # повтор куска, взятого двумя картами до правки замков repeat.py
                    continue
                seen.add(r['key'])
                out.setdefault((r['instance'], r['k']), []).extend(r['runs'])
                meta[(r['instance'], r['k'])] = r['family']
    for key, runs in out.items():
        runs.sort(key=lambda x: x['seed'])
        seeds = [x['seed'] for x in runs]
        assert len(set(seeds)) == len(seeds), (key, seeds)
    return out, meta


def gen(*key):
    # свой генератор на каждый ключ: интервалы не зависят от порядка обхода пар
    return np.random.default_rng([SEED, zlib.crc32(repr(key).encode())])


def boot_means(x, rng, b=BOOT):
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), (b, len(x)))].mean(axis=1)


def interval(samples, alpha=ALPHA):
    return float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1 - alpha / 2))


def mean_ci(x, rng, alpha=ALPHA):
    # среднее и процентильный бутстреп-интервал среднего
    return (float(np.mean(x)),) + interval(boot_means(x, rng), alpha)


def ratio_ci(x, y, rng, alpha=ALPHA):
    # mean(x) / mean(y) для независимых выборок x и y, обе перевыбираются
    return (float(np.mean(x) / np.mean(y)),) + interval(boot_means(x, rng) / boot_means(y, rng), alpha)


def diff_ci(x, y, rng, alpha=ALPHA):
    # mean(x) − mean(y) для независимых выборок
    return (float(np.mean(x) - np.mean(y)),) + interval(boot_means(x, rng) - boot_means(y, rng), alpha)


def mean_of_means_ci(groups, rng, alpha=ALPHA):
    # среднее по фиксированным графам средних по прогонам; перевыбираются только прогоны внутри каждого графа
    point = float(np.mean([np.mean(g) for g in groups]))
    return (point,) + interval(np.mean([boot_means(g, rng) for g in groups], axis=0), alpha)


def wilcoxon_p(x, a):
    # двусторонний знаково-ранговый критерий Уилкоксона для H0: распределение x − a симметрично около нуля;
    # нулевые разности по Пратту участвуют в рангах
    d = np.asarray(x, float) - a
    if not np.any(d):
        return 1.0
    return float(st.wilcoxon(d, zero_method='pratt', method='auto').pvalue)


def mann_whitney_p(x, y):
    if np.all(np.asarray(x) == np.asarray(y)[0]) and np.all(np.asarray(y) == np.asarray(y)[0]):
        return 1.0
    return float(st.mannwhitneyu(x, y, alternative='two-sided').pvalue)


def holm(pvalues):
    # поправка Холма — Бонферрони: скорректированные p-значения в исходном порядке
    order = np.argsort(pvalues)
    m = len(pvalues)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvalues[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def success_lower(successes, n, alpha=ALPHA):
    # односторонняя нижняя граница Клоппера — Пирсона для вероятности успеха прогона
    if successes == 0:
        return 0.0
    return float(st.beta.ppf(alpha, successes, n - successes + 1))


# Абляция: конфигурация статьи (ours) против PBILS из [BR26] (original) и против себя без одного из трёх изменений
ABLATION = ('original', 't5', 'no_gww', 'index_ties')
# Влияние вероятности возмущения: конфигурация статьи (ours, δ = 0,4) против себя с меньшей δ
DELTAS = {'d005': 0.05, 'd01': 0.1, 'd02': 0.2}


def ablation(directory=REPEAT_DIR, configs=ABLATION):
    # config → пары (граф, k), где у обеих конфигураций одинаковое число прогонов: относительная разность средних
    # значений (вариант − ours)/ours в % с интервалом, критерий Манна — Уитни с поправкой Холма по парам варианта,
    # отношение средних времён (вариант/ours) с интервалом, отношение средних чисел итераций (вариант/ours);
    # identical — прогоны совпали значение в значение; runs_f, iters, times — прогоны варианта, mean_ours — среднее
    # значение конфигурации статьи
    ours, meta = pbils_runs('ours', directory)
    out = {}
    for config in configs:
        runs, _ = pbils_runs(config, directory)
        rows = []
        for key in sorted(runs):
            if key not in ours or len(ours[key]) != len(runs[key]):
                continue
            x, y = [r['f'] for r in ours[key]], [r['f'] for r in runs[key]]
            tx, ty = [r['seconds'] for r in ours[key]], [r['seconds'] for r in runs[key]]
            ix, iy = [r['iters'] for r in ours[key]], [r['iters'] for r in runs[key]]
            rng = gen('ablation', config, key)
            base = float(np.mean(x))
            d, lo, hi = diff_ci(y, x, rng)
            t, t_lo, t_hi = ratio_ci(ty, tx, rng)
            rows.append({'instance': key[0], 'k': key[1], 'family': meta[key], 'runs': len(x),
                         'd': 100 * d / base, 'd_lo': 100 * lo / base, 'd_hi': 100 * hi / base,
                         'p': mann_whitney_p(y, x), 't_ratio': t, 't_lo': t_lo, 't_hi': t_hi,
                         'it_ratio': float(np.mean(iy) / np.mean(ix)), 'identical': x == y, 'runs_f': y,
                         'iters': iy, 'times': ty, 'mean_ours': base})
        for r, adj in zip(rows, holm([r['p'] for r in rows]) if rows else []):
            r['p_holm'] = adj
        out[config] = rows
    return out


def approx_values():
    # детерминированные значения приближённых алгоритмов из замеров статьи: (граф, k, алгоритм) → f, время
    return {(r['instance'], r['k'], r['algorithm']): r for r in load_jsonl(os.path.join(BASE_RESULTS, 'approx.jsonl'))
            if r.get('status') == 'ok'}


def old_pbils():
    old = {}
    for name in os.listdir(BASE_RESULTS):
        if name.startswith('pbils_card'):
            for r in load_jsonl(os.path.join(BASE_RESULTS, name)):
                old[(r['instance'], r['k'])] = r
    return old


APX = {2: 'csw_cuda', 3: 'a3_cuda', 4: 'iin_cuda', 5: 'iin_cuda'}


def pbils_summary(config='ours', directory=REPEAT_DIR):
    # (граф, k) → среднее, разброс и 95-процентные интервалы значения и времени PBILS по измеряемым прогонам
    runs, _ = pbils_runs(config, directory)
    out = {}
    for key, rs in runs.items():
        f = np.array([r['f'] for r in rs], float)
        t = np.array([r['seconds'] for r in rs], float)
        fm, flo, fhi = mean_ci(f, gen('f', key))
        tm, tlo, thi = mean_ci(t, gen('t', key))
        out[key] = {'R': len(rs), 'f': f, 't': t, 'f_mean': fm, 'f_lo': flo, 'f_hi': fhi, 'f_min': int(f.min()),
                    'f_max': int(f.max()), 't_mean': tm, 't_lo': tlo, 't_hi': thi, 't_max': float(t.max()),
                    'iters_mean': float(np.mean([r['iters'] for r in rs]))}
    return out


def approx_timing(directory=REPEAT_DIR):
    # (граф, k, алгоритм) → времена повторов и их среднее с интервалом; значение f каждого повтора совпадает с
    # замером статьи: алгоритмы детерминированы
    out = {}
    if not os.path.isdir(directory):
        return out
    for name in sorted(os.listdir(directory)):
        if not (name.startswith('approx_gpu_card') or name == 'approx_cpu.jsonl'):
            continue
        for r in load_jsonl(os.path.join(directory, name)):
            key = (r['instance'], r['k'], r['algorithm'])
            if key in out:
                continue
            assert all(x['f'] == r['f_paper'] for x in r['runs']), key
            t = np.array([x['seconds'] for x in r['runs']], float)
            entry = {'t': t, 't_mean': float(t.mean()), 'runs': r['runs']}
            entry['t_mean'], entry['t_lo'], entry['t_hi'] = mean_ci(t, gen('apx', key))
            if r['algorithm'] == 'a2':  # A3 на CPU = A2 + LS_3 из его ответа
                assert all(x['a3_f'] == r['runs'][0]['a3_f'] for x in r['runs']), key
                t3 = np.array([x['seconds'] + x['ls_seconds'] for x in r['runs']], float)
                out[(r['instance'], r['k'], 'a3')] = dict(zip(('t_mean', 't_lo', 't_hi'),
                                                              mean_ci(t3, gen('apx', key, 'a3'))), t=t3)
            out[key] = entry
    return out


def report(args):
    runs, family = pbils_runs(args.config, args.dir)
    other = pbils_runs(args.vs, args.dir)[0] if args.vs else {}
    apx, old = approx_values(), old_pbils()
    rows, pvals = [], []
    for key in sorted(runs, key=lambda kk: (family[kk], kk)):
        f = np.array([r['f'] for r in runs[key]], float)
        t = np.array([r['seconds'] for r in runs[key]], float)
        m, lo, hi = mean_ci(f, gen('f', key))
        row = {'key': key, 'R': len(f), 'mean': m, 'half': (hi - lo) / 2 / m * 100, 'sd': f.std(ddof=1) / m * 100,
               'distinct': len(set(f)), 'tmean': t.mean(), 'tcv': t.std(ddof=1) / t.mean() * 100}
        o = old.get(key)
        if o:
            # сиды 2–4 прежнего замера должны повториться в новом
            same = {r['seed']: r['f'] for r in runs[key]}
            row['repro'] = all(same.get(2 + i) == r['f'] for i, r in enumerate(o['runs'][-3:])) if 2 in same else None
        a = apx.get((key[0], key[1], APX[key[1]]))
        if a:
            d = (a['f'] - f) / f.mean() * 100
            dm, dlo, dhi = mean_ci(d, gen('d', key))
            row.update(apx=a['f'], dmean=dm, dlo=dlo, dhi=dhi, below_all=bool(np.all(a['f'] < f)),
                       p=wilcoxon_p(f, a['f']))
            pvals.append(row['p'])
        if key in other:
            g = np.array([r['f'] for r in other[key]], float)
            u = np.array([r['seconds'] for r in other[key]], float)
            row.update(vs_diff=diff_ci(f, g, gen('vs', key)), vs_p=mann_whitney_p(f, g),
                       vs_time=ratio_ci(t, u, gen('vt', key)), vs_wins=float(np.mean(f[:, None] < g[None, :])
                                                                              + 0.5 * np.mean(f[:, None] == g[None, :])))
        rows.append(row)
    adj = iter(holm(pvals)) if pvals else iter(())
    for row in rows:
        if 'p' in row:
            row['p_holm'] = next(adj)
    for row in rows:
        inst, k = row['key']
        line = (f'{inst:24s} k={k} R={row["R"]:2d} mean={row["mean"]:.6g} ±{row["half"]:.4f}% sd={row["sd"]:.4f}% '
                f'uniq={row["distinct"]:2d} t={row["tmean"]:.2f}s cv={row["tcv"]:.1f}%')
        if 'repro' in row:
            line += f' repro={row["repro"]}'
        if 'apx' in row:
            line += (f' | apx−pbils={row["dmean"]:+.4f}% [{row["dlo"]:+.4f}, {row["dhi"]:+.4f}] '
                     f'p_holm={row["p_holm"]:.2g} below_all={row["below_all"]}')
        if 'vs_diff' in row:
            dv, dl, dh = row['vs_diff']
            tv, tl, th = row['vs_time']
            line += (f' | {args.config}−{args.vs}={dv / row["mean"] * 100:+.4f}% [{dl / row["mean"] * 100:+.4f}, '
                     f'{dh / row["mean"] * 100:+.4f}] p={row["vs_p"]:.2g} P(win)={row["vs_wins"]:.2f} '
                     f't×{tv:.2f} [{tl:.2f}, {th:.2f}]')
        print(line)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['report'])
    ap.add_argument('--dir', default=REPEAT_DIR)
    ap.add_argument('--config', default='ours')
    ap.add_argument('--vs', default='')
    args = ap.parse_args()
    globals()[args.mode](args)


if __name__ == '__main__':
    main()
