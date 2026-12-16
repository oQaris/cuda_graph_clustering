# Замеры для сравнения PBILS с нижними оценками и приближёнными алгоритмами. Каждый режим дописывает строки JSON в
# docs/data/compare/<режим>.jsonl и пропускает уже посчитанное, так что прерванный прогон продолжается тем же вызовом.
#   python docs/compare/run.py gen                         графы G(n, p) через cc_cpu --save-graph
#   python docs/compare/run.py approx [--algorithms …]      N¹ₖ, A2 и A3 (bin/approx), CSW, A1 (bin/local_search)
#   python docs/compare/run.py bounds [--only …]            оценки Ут.1–6 и их усиления (bin/bounds), сокет 1
#   python docs/compare/run.py lp [--plus] [--suffix S] [--limit L] [--part I/N]  ЛП (--plus: с усилением) при
#                                                           n ≤ 120 с лимитом L с, результат в lp[_plus]S
#   python docs/compare/run.py exact [--only …]             точный OPT (bin/gc_bnb) при n ≤ 40
#   python docs/compare/run.py pbils --card C --part I/N    PBILS на карте C, доля I из N заданий
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

from instances import EXACT_MAX_N, LP_MAX_N, RESULTS, ROOT, instances

SOCKET0 = '0-9,20-29'      # Xeon 4210 ×2 на сервере с V100: сокет 0 — приближённые алгоритмы
# сокет 1 без ядер 17–19 и 37–39, на них процессы PBILS; COMPARE_BOUNDS_CORES — другие ядра
BOUNDS_CORES = os.environ.get('COMPARE_BOUNDS_CORES', '10-16,30-36')
APPROX_THREADS = 20
APPROX_LIMIT = 600     # с на прогон приближённого алгоритма
# k, при которых запускается алгоритм: N¹ₖ — при всех; CSW (bin/local_search) — при k = 2; A2 (bin/approx, вместе
# с A3 = LS_3 из его ответа) и A1 (bin/local_search) — при k = 3. Наши реализации на GPU (bin/approx_gpu,
# docs/compare/approx_gpu.cu): csw_cuda — CSW при k = 2, a3_cuda — A3 вместе с A2 при k = 3, iin_cuda — N¹ₖ при
# k ≥ 4 (тот же перебор, что у iin на CPU; iin при k = 2, 3 нужен для сравнения с CSW и A2). N≤k больше не
# запускается, его прежние строки в approx.jsonl таблицы не читают. CSW из cc_gpu [BR26] (csw_gpu) убрана из
# сравнения вместе со своими строками в approx.jsonl (они есть в истории git до b426e3a).
APPROX_KS = {'iin': (2, 3, 4, 5), 'csw': (2,), 'a1': (3,), 'a2': (3,), 'csw_cuda': (2,),
             'a3_cuda': (3,), 'iin_cuda': (4, 5), 'nle': ()}
BOUNDS_LIMIT = 600     # с на упаковку P3 и взвешенную оценку Ут.4
LP_LIMIT = 7200        # с на пару (instance, k): ЛП+ с неравенствами для множеств U решается до 2725 с
EXACT_LIMIT = 3600     # с; до 2026-12-03 было 600, нерешённые за 600 с пары пересчитаны с новым лимитом
PBILS_LIMIT = 3600
PBILS_WARMUP_RUNS = 1  # первый прогон отбрасывается: в него входит создание контекста CUDA
PBILS_RUNS = 3
# PBILS статьи: cc_gpu из коммита be3ebb3 (без поиска переменной глубины): GWW и случайные ничьи, без пачек; турнир 2
# лучше 5 по score (A/B 2026-11-20, 80 пар: S = −0,069, 48:32, p = 0,047). С 576e105 по умолчанию --ls-depth 20: при
# сборке новее be3ebb3 к флагам нужно добавить '--ls-depth', '0' (сборка be3ebb3 эту опцию не знает).
PBILS_FLAGS = ['--gww', '0.1', '--shuffle-ties', '--no-ls-batch', '--tournament', '2']


def exe(name):
    return os.path.join(ROOT, 'bin', name + ('.exe' if os.name == 'nt' else ''))


def pinned(cmd, cores):
    return ['taskset', '-c', cores] + cmd if shutil.which('taskset') else cmd


def sizes():
    with open(os.path.join(ROOT, 'data', 'real', 'graphs', 'graphs.json'), encoding='utf-8') as fh:
        real = json.load(fh)
    return lambda inst: inst['n'] if 'n' in inst else real[inst['name']]['n']


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def append(path, rec):
    rec.update(host=socket.gethostname(), stamp=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    with open(path, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def selected(args):
    only = set(args.only.split(',')) if args.only else None
    return [i for i in instances()
            if (only is None or i['name'] in only) and i['family'].startswith(args.family)]


def run_json(cmd, env=None):
    out = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if out.returncode != 0:
        raise RuntimeError(f'{cmd}: {out.stderr.strip()}')
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------- режимы ----------

def mode_gen(args):
    planted_path = os.path.join(RESULTS, 'planted.jsonl')
    planted_done = {r['instance'] for r in load(planted_path)}
    for inst in selected(args):
        if inst['family'] == 'real':
            continue
        if 'c' in inst:  # зашумлённый кластерный граф
            if inst['name'] in planted_done and os.path.exists(inst['path']):
                continue
            from planted import generate
            flips = generate(inst['path'], inst['n'], inst['c'], inst['q'], inst['seed'])
            if inst['name'] not in planted_done:
                append(planted_path, {'instance': inst['name'], 'family': inst['family'], 'n': inst['n'],
                                      'c': inst['c'], 'q': inst['q'], 'f_planted': flips})
            print('graph', inst['name'], flush=True)
            continue
        if os.path.exists(inst['path']):
            continue
        os.makedirs(os.path.dirname(inst['path']), exist_ok=True)
        subprocess.run([exe('cc_cpu'), '--n', str(inst['n']), '--density', str(inst['p']), '--graph-seed',
                        str(inst['seed']), '--save-graph', inst['path'], '--k', '2', '--iters', '1'], check=True,
                       capture_output=True)
        print('graph', inst['name'], flush=True)


def approx_command(alg, k, inst):
    if alg in ('nle', 'iin', 'a2'):
        return [exe('approx'), '--algorithm', alg, '--k', str(k), inst['flag'], inst['path']]
    return [exe('local_search'), '--algorithm', alg, inst['flag'], inst['path']]


def a3_record(base, a2, labels, inst, cores):
    # A3 = LS_3 из ответа A2; время — сумма времён A2 и спуска.
    base = dict(base, algorithm='a3')
    if a2['status'] != 'ok':
        return dict(base, status='skipped', reason='A2 не уложился в лимит')
    cmd = [exe('local_search'), '--algorithm', 'ls', '--k', '3', '--init', labels, inst['flag'], inst['path']]
    ls = run_json(pinned(cmd, cores))
    return dict(base, **dict(ls, algorithm='a3', seconds=a2['seconds'] + ls['seconds'], ls_seconds=ls['seconds'],
                             a2_f=a2['f']))


def mode_approx(args):
    path = os.path.join(RESULTS, 'approx.jsonl')
    done = {(r['instance'], r['k'], r['algorithm']): r for r in load(path)}
    wanted = args.algorithms.split(',')
    size = sizes()
    # (семейство, k, алгоритм) → наименьшее n, при котором алгоритм не уложился в лимит хотя бы на одном графе. На
    # G(n, p) и зашумлённых кластерных графах он не запускается на графах с этим и большим n (семейство общее для
    # графов с разными seed). На реальных графах N¹ₖ при k ≤ 3 и наши CSW и A2 запускаются всегда, N¹ₖ при k ≥ 4
    # (на CPU и GPU) пропускает графы после первого превышения лимита, A1 — графы больше этого n.
    stalled = {}
    for r in done.values():
        if r['status'] in ('timeout', 'skipped'):
            key = (r['family'], r['k'], r['algorithm'])
            stalled[key] = min(stalled.get(key, float('inf')), r.get('n') or float('inf'))
    labels = os.path.join(tempfile.gettempdir(), f'a2_{os.getpid()}.labels')
    for inst in selected(args):
        for k in inst['ks']:
            for alg in wanted:
                if k not in APPROX_KS[alg] or (inst['name'], k, alg) in done:
                    continue
                chain = (inst['family'], k, alg)
                base = {'instance': inst['name'], 'family': inst['family'], 'k': k, 'algorithm': alg}
                if inst['family'] != 'real':
                    skip = size(inst) >= stalled.get(chain, float('inf'))
                elif alg in ('iin', 'iin_cuda'):
                    skip = chain in stalled and k >= 4
                elif alg in ('csw', 'a2', 'csw_cuda', 'a3_cuda'):
                    skip = False
                else:
                    skip = size(inst) > stalled.get(chain, float('inf'))
                if skip:
                    rec = dict(base, status='skipped', reason='при меньшем n превышен лимит')
                elif alg in ('csw_cuda', 'a3_cuda', 'iin_cuda'):
                    # наши CSW, A3 (с A2) и N¹ₖ на GPU; лимит времени — у самой программы
                    cmd = ([exe('approx_gpu'), '--algorithm', alg.split('_')[0]]
                           + (['--k', str(k)] if alg == 'iin_cuda' else [])
                           + [inst['flag'], inst['path'], '--time-limit', str(APPROX_LIMIT)])
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.card))
                    # поле algorithm программы (csw, a3, iin) заменяется меткой запуска: у CPU-версий метки csw, a3, iin
                    rec = dict(run_json(pinned(cmd, args.cores), env=env), **base, card=args.card)
                else:
                    cmd = approx_command(alg, k, inst) + ['--threads', str(APPROX_THREADS), '--time-limit',
                                                          str(APPROX_LIMIT)]
                    if alg == 'a2':
                        cmd += ['--labels-out', labels]
                    rec = dict(base, **run_json(pinned(cmd, args.approx_cores)))
                append(path, rec)
                done[(inst['name'], k, alg)] = rec
                if rec['status'] != 'ok':
                    stalled[chain] = min(stalled.get(chain, float('inf')), rec.get('n') or size(inst))
                if alg == 'a2' and (inst['name'], k, 'a3') not in done:
                    a3 = a3_record(base, rec, labels, inst, args.approx_cores)
                    append(path, a3)
                    done[(inst['name'], k, 'a3')] = a3


def read_edges(path):
    # Как cc_gpu --edges: два номера в строке, вершина — ранг номера, петля сохраняет изолированную вершину.
    ends = []
    with open(path) as fh:
        for line in fh:
            if line[:1] in ('#', '%'):
                continue
            parts = line.replace(',', ' ').split()
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                ends.append((int(parts[0]), int(parts[1])))
    ids = sorted({x for e in ends for x in e})
    rank = {x: i for i, x in enumerate(ids)}
    return len(ids), [(rank[u], rank[v]) for u, v in ends if u != v]


def dense_adjacency(inst):
    if inst['flag'] == '--graph':
        with open(inst['path']) as fh:
            n = int(fh.readline())
            rows = [np.frombuffer(fh.readline().strip().encode(), dtype=np.uint8) - 48 for _ in range(n)]
        return np.array(rows, dtype=np.int8)
    n, edges = read_edges(inst['path'])
    a = np.zeros((n, n), dtype=np.int8)
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    return a


def matrix_path(inst):
    # gc_bnb читает только матрицу: список рёбер переписывается во временный файл.
    if inst['flag'] == '--graph':
        return inst['path']
    a = dense_adjacency(inst)
    path = os.path.join(tempfile.gettempdir(), inst['name'] + '.matrix.txt')
    with open(path, 'w') as fh:
        fh.write(f'{len(a)}\n' + ''.join(''.join(map(str, row)) + '\n' for row in a))
    return path


def mode_bounds(args):
    path = os.path.join(RESULTS, 'bounds.jsonl')
    done = {r['instance'] for r in load(path)}
    for inst in selected(args):
        if inst['name'] in done:
            continue
        cmd = [exe('bounds'), inst['flag'], inst['path'], '--k', ','.join(map(str, inst['ks'])), '--time-limit',
               str(BOUNDS_LIMIT), '--threads', '8']
        t0 = time.time()
        rec = run_json(pinned(cmd, BOUNDS_CORES))
        append(path, dict(instance=inst['name'], family=inst['family'], wall_seconds=time.time() - t0, **rec))


def mode_lp(args):
    # ЛП-релаксация ЦЛП (--plus: с неравенствами для V и множеств U оценки через подмножество вершин,
    # docs/compare/lp.py) при n ≤ LP_MAX_N; доля --part, лимит --limit.
    from lp import relax
    name = 'lp_plus' if args.plus else 'lp'
    path = os.path.join(RESULTS, name + args.suffix + '.jsonl')
    done = {(r['instance'], r['k']) for r in load(path)}
    size = sizes()
    jobs = [(inst, k) for inst in selected(args) if size(inst) <= LP_MAX_N for k in inst['ks']]
    part, parts = map(int, args.part.split('/'))
    for index, (inst, k) in enumerate(jobs):
        if index % parts != part or (inst['name'], k) in done:
            continue
        value, status, rows, sec = relax(dense_adjacency(inst), k, strong=args.plus, time_limit=args.limit)
        append(path, {'instance': inst['name'], 'family': inst['family'], 'k': k, name: value, 'status': status,
                      'rows': rows, 'seconds': sec})


def mode_exact(args):
    path = os.path.join(RESULTS, 'exact.jsonl')
    # пересчитываются пары, которые не решены и остановлены по меньшему лимиту
    done = {(r['instance'], r['k']) for r in load(path) if r['optimal'] or r['seconds'] >= EXACT_LIMIT - 1}
    size = sizes()
    jobs = [(inst, k) for inst in selected(args) if size(inst) <= EXACT_MAX_N for k in inst['ks']]
    part, parts = map(int, args.part.split('/'))
    for index, (inst, k) in enumerate(jobs):
        if index % parts == part and (inst['name'], k) not in done:
            cmd = [exe('gc_bnb'), '--graph', matrix_path(inst), '--k', str(k), '--seconds', str(EXACT_LIMIT), '--rds', '1']
            rec = run_json(pinned(cmd, BOUNDS_CORES))
            append(path, {'instance': inst['name'], 'family': inst['family'], 'k': k, 'f': rec['f'],
                          'lb': rec['lb'], 'optimal': rec['optimal'], 'seconds': rec['seconds']})


def parse_runs(text):
    runs = []
    for line in text.splitlines():
        if line.startswith('run '):
            parts = dict(p.split('=') for p in line.split()[2:] if '=' in p)
            runs.append({'f': int(parts['f']), 'iters': int(parts['iters']),
                         'seconds': float(line.split()[-1].rstrip('s'))})
    return runs


def claim(inst, k):
    # Задание берёт тот процесс, который первым создал файл-замок: карты разбирают общую очередь.
    locks = os.path.join(RESULTS, 'locks')
    os.makedirs(locks, exist_ok=True)
    try:
        os.close(os.open(os.path.join(locks, f'{inst["name"]}_k{k}'), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def mode_pbils(args):
    path = os.path.join(RESULTS, f'pbils_card{args.card}.jsonl')
    done = {(r['instance'], r['k']) for name in os.listdir(RESULTS) if name.startswith('pbils')
            for r in load(os.path.join(RESULTS, name))}
    size = sizes()
    jobs = [(inst, k) for inst in selected(args) for k in inst['ks']]
    jobs.sort(key=lambda job: -size(job[0]))  # крупные раньше: карты загружены ровнее
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.card))
    for inst, k in jobs:
        if (inst['name'], k) in done or not claim(inst, k):
            continue
        # на всех графах одинаково: первый прогон отбрасывается, по остальным PBILS_RUNS — среднее, наименьшее и время
        runs = PBILS_WARMUP_RUNS + PBILS_RUNS
        cmd = [exe('cc_gpu'), inst['flag'], inst['path'], '--k', str(k), '--seed', '1', '--runs', str(runs),
               '--time-limit', str(PBILS_LIMIT)] + PBILS_FLAGS
        out = subprocess.run(pinned(cmd, args.cores), capture_output=True, text=True, env=env)
        if out.returncode != 0:
            raise RuntimeError(out.stderr)
        all_runs = parse_runs(out.stdout)
        measured = all_runs[PBILS_WARMUP_RUNS:]
        f = [r['f'] for r in measured]
        append(path, {'instance': inst['name'], 'family': inst['family'], 'k': k, 'card': args.card,
                      'flags': PBILS_FLAGS, 'runs': all_runs, 'f_mean': sum(f) / len(f), 'f_min': min(f),
                      'f_max': max(f), 'seconds_mean': sum(r['seconds'] for r in measured) / len(measured),
                      'iters_mean': sum(r['iters'] for r in measured) / len(measured)})


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['gen', 'approx', 'bounds', 'lp', 'exact', 'pbils'])
    ap.add_argument('--plus', action='store_true')
    ap.add_argument('--suffix', default='', help='суффикс файла результатов lp, например _v2')
    ap.add_argument('--limit', type=float, default=LP_LIMIT, help='лимит времени ЛП на пару (instance, k), с')
    ap.add_argument('--only', default='')
    ap.add_argument('--card', type=int, default=0)
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--cores', default='17')
    ap.add_argument('--family', default='', help='префикс семейства: gnp или real')
    ap.add_argument('--approx-cores', default=SOCKET0, help='ядра приближённых алгоритмов (20 потоков процессора)')
    ap.add_argument('--algorithms', default='iin,csw,a1,a2', help='приближённые алгоритмы через запятую')
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    globals()['mode_' + args.mode](args)


if __name__ == '__main__':
    main()
