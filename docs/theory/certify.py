# Обёртка прототипа gc_bnb.cpp: проверка корректности и замеры. Сертификат графа: f из PBILS, нижняя оценка из
# ветвления и оценок рукописи, свидетели (разметка, упаковка P3) проверяются здесь независимым кодом.
# Режимы: check (перебор на малых графах), pace (точные графы PACE при k = 2, 4, 8, где оценки не доказали оптимум),
# ce (OPT_k против OPT_CE на PACE), gnp (лестница G(n; 0,33) против MIP из lower_bounds.relax).
import csv
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

from lower_bounds import GPU, ROOT, gnp_matrix, relax
from packing_bounds import PACE_DIR, read_gr

BNB = os.path.join(ROOT, 'bin', 'gc_bnb.exe')
MANUSCRIPT = 'triv,peel,mis,p3,star,loc'
CONFIGS = {'triv': ['--bounds', 'triv'], 'peel': ['--bounds', 'triv,peel,mis'], 'pack': ['--bounds', MANUSCRIPT],
           'rds': ['--bounds', 'triv', '--rds', '1']}
TMP = tempfile.mkdtemp(prefix='gc_bnb_')


def write_matrix(a, path):
    with open(path, 'w') as fh:
        fh.write(f'{len(a)}\n' + '\n'.join(''.join(map(str, row)) for row in a) + '\n')


def run(path, k, seconds, extra, labels=None):
    lab_out, pack_out = path + '.lab', path + '.pack'
    cmd = [BNB, '--graph', path, '--k', str(k), '--seconds', str(seconds), '--labels-out', lab_out,
           '--packing-out', pack_out] + extra
    if labels:
        cmd += ['--labels', labels]
    res = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    res['labels_path'], res['packing_path'] = lab_out, pack_out
    return res


def score(a, lab):
    lab = np.asarray(lab)
    same = lab[:, None] == lab[None, :]
    return int(np.triu(same != (a == 1), 1).sum())


def check_witness(a, k, res):
    # Разметка: ≤ k кластеров и стоимость = f; упаковка: порождённые P3, у троек не больше одной общей вершины.
    if res['f'] >= 0:
        lab = list(map(int, open(res['labels_path']).read().split()))
        assert len(set(lab)) <= k and score(a, lab) == res['f'], ('разметка', res)
    triples = [tuple(map(int, l.split())) for l in open(res['packing_path']) if l.strip()]
    pairs = set()
    for x, b, c in triples:
        assert a[x, b] and a[b, c] and not a[x, c] and x != c, ('не порождённая P3', x, b, c)
        for p in (frozenset((x, b)), frozenset((b, c)), frozenset((x, c))):
            assert p not in pairs, ('пара занята дважды', p)
            pairs.add(p)
    if 'p3' in res['bounds']:
        assert len(triples) == res['root']['p3'], ('размер упаковки', len(triples), res['root'])


def brute(a, k):
    # Минимум по разбиениям не более чем на k блоков (строки ограниченного роста).
    n = len(a)
    best = [10 ** 9]
    lab = [0] * n

    def rec(i, used, cost):
        if cost >= best[0]:
            return
        if i == n:
            best[0] = cost
            return
        for c in range(min(used + 1, k)):
            inc = sum((lab[j] == c) != (a[i, j] == 1) for j in range(i))
            lab[i] = c
            rec(i + 1, max(used, c + 1), cost + inc)

    rec(0, 0, 0)
    return best[0]


def mode_check(count):
    random.seed(7)
    bad = 0
    for it in range(count):
        n = random.randint(1, 10)
        p = random.choice([0.0, 0.15, 0.3, 0.5, 0.7, 0.9])
        a = np.zeros((n, n), dtype=np.int8)
        for i, j in itertools.combinations(range(n), 2):
            if random.random() < p:
                a[i, j] = a[j, i] = 1
        k = random.choice([1, 2, 3, 4, n, n + 2])
        opt = brute(a, min(k, max(n, 1)))
        path = os.path.join(TMP, f'chk{it}.txt')
        write_matrix(a, path)
        for name, extra in CONFIGS.items():
            for seed in ([], ['--ub', str(opt + 1)]):
                res = run(path, k, 30, extra + seed)
                check_witness(a, min(k, n), res)
                if not res['optimal'] or res['f'] != opt or res['lb'] != opt or res['root']['best'] > opt:
                    bad += 1
                    print('ОШИБКА', name, seed, n, k, opt, res)
    print(f'графов {count}, конфигураций {len(CONFIGS)} × 2 запуска, ошибок {bad}')


def pbils_labels(path, k, seconds):
    lab = path + f'.k{k}.pbils'
    subprocess.run([GPU, '--graph', path, '--k', str(k), '--time-limit', str(seconds), '--iters', '100000000',
                    '--early-stop', '100000000', '--labels-out', lab], capture_output=True, check=True)
    return lab


def pace_matrix(file):
    adj = read_gr(os.path.join(PACE_DIR, file))
    a = adj.toarray().astype(np.int8)
    path = os.path.join(TMP, file + '.txt')
    write_matrix(a, path)
    return a, path


def mode_pace(table, ks, seconds, limit):
    # Строки pacek из packing_bounds.txt, где лучшая целая оценка не доказала оптимум, по возрастанию зазора.
    rows = []
    with open(table, encoding='utf-8') as fh:
        lines = [l for l in fh if l.startswith('exact') and ' | ' in l]
    head = None
    with open(table, encoding='utf-8') as fh:
        for l in fh:
            if l.startswith('граф | n | m | k | f'):
                head = [c.strip() for c in l.split(' | ')]
    ix = {h: i for i, h in enumerate(head)}
    for l in lines:
        r = [c.strip() for c in l.split(' | ')]
        if len(r) != len(head):
            continue
        k, f = int(r[ix['k']]), int(r[ix['f']])
        if k not in ks:
            continue
        ints = [float(r[ix[s]].rstrip('*†')) for s in ('trivial', 'peel', 'mis', 'p3', 'star', 'star_k', 'loc')
                if r[ix[s]].rstrip('*†') not in ('—', '')]
        lb = max([0.0] + ints)
        if lb < f:
            rows.append((f - lb, r[0], k, f, int(r[ix['n']])))
    rows.sort()
    print('граф | n | k | f PBILS | оценки рукописи | ' + ' | '.join(f'{c}: lb / f / opt / с' for c in CONFIGS))
    for gap, file, k, f, n in rows[:limit]:
        a, path = pace_matrix(file)
        lab = pbils_labels(path, k, 1)
        cells = []
        for name, extra in CONFIGS.items():
            res = run(path, k, seconds, extra, labels=lab)
            check_witness(a, k, res)
            cells.append(f'{res["lb"]} / {res["f"]} / {"да" if res["optimal"] else "нет"} / {res["seconds"]:.1f}')
        print(f'{file} | {n} | {k} | {f} | {f - gap:.0f} | ' + ' | '.join(cells), flush=True)


def mode_ce(opt_csv, seconds):
    # При k не меньше числа кластеров оптимума cluster editing OPT_k = OPT_CE, при меньшем k OPT_k ≥ OPT_CE.
    with open(opt_csv, encoding='utf-8') as fh:
        rows = [r for r in csv.DictReader(fh) if r['status'] == 'ok' and int(r['clusters']) <= 64]
    print('граф | n | кластеров | OPT_CE | k | f | lb | доказан | с | согласовано')
    for r in sorted(rows, key=lambda r: int(r['n'])):
        a, path = pace_matrix(r['file'])
        k, opt = int(r['clusters']), int(r['opt'])
        res = run(path, k, seconds, CONFIGS['pack'])
        check_witness(a, k, res)
        ok = res['lb'] <= opt <= (res['f'] if res['f'] >= 0 else 10 ** 18) and (not res['optimal'] or res['f'] == opt)
        print(f'{r["file"]} | {r["n"]} | {k} | {opt} | {k} | {res["f"]} | {res["lb"]} | '
              f'{"да" if res["optimal"] else "нет"} | {res["seconds"]:.1f} | {"да" if ok else "НЕТ"}', flush=True)


def mode_gnp(ns, ks, seconds, seeds, names, with_mip):
    print('n | k | сид | MIP: OPT или граница / с | ' + ' | '.join(f'{c}: lb / f / opt / с' for c in names))
    for n in ns:
        for k in ks:
            for seed in range(1, seeds + 1):
                a = gnp_matrix(n, 0.33, seed).astype(np.int8)
                path = os.path.join(TMP, f'gnp{n}_{seed}.txt')
                write_matrix(a, path)
                mip = '—'
                if with_mip:
                    val, st, bound, _, sec = relax(a, k, mip=True, time_limit=seconds)
                    mip = f'{val:.0f} / {sec:.1f}' if st == 'ok' else f'≥ {bound:.1f} / {sec:.0f} (не решён)'
                lab = pbils_labels(path, k, 1)
                cells = []
                for name in names:
                    res = run(path, k, seconds, CONFIGS[name], labels=lab)
                    check_witness(a, k, res)
                    cells.append(f'{res["lb"]} / {res["f"]} / {"да" if res["optimal"] else "нет"} / '
                                 f'{res["seconds"]:.1f}')
                print(f'{n} | {k} | {seed} | {mip} | ' + ' | '.join(cells), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        mode_check(int(sys.argv[2]))
    elif mode == 'pace':
        mode_pace(sys.argv[2], [int(x) for x in sys.argv[3].split(',')], float(sys.argv[4]), int(sys.argv[5]))
    elif mode == 'ce':
        mode_ce(sys.argv[2], float(sys.argv[3]))
    elif mode == 'gnp':
        names = sys.argv[6].split(',') if len(sys.argv) > 6 else list(CONFIGS)
        mode_gnp([int(x) for x in sys.argv[2].split(',')], [int(x) for x in sys.argv[3].split(',')],
                 float(sys.argv[4]), int(sys.argv[5]), names, len(sys.argv) <= 7 or sys.argv[7] == 'mip')
