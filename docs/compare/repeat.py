# Повторные запуски для доверительных интервалов: R прогонов PBILS на каждой паре (граф, k) и повторы замеров
# времени приближённых алгоритмов. Пишет в docs/data/compare/repeat/, прежние файлы run.py не трогает.
#   python docs/compare/repeat.py pbils --card C [--config ours] [--runs 30] [--only …] [--family …]
#   python docs/compare/repeat.py approx_gpu --card C [--repeats 10]     CSW, A3 и N¹ₖ на GPU (bin/approx_gpu)
#   python docs/compare/repeat.py approx_cpu [--repeats 10]              CSW, A2 + A3 и N¹₄ на CPU, 20 потоков
# Задание (пара, кусок) берёт процесс, первым создавший файл-замок; замок умершего процесса этого же хоста
# снимается, так что прерванный запуск продолжается той же командой. Замок остаётся и после записи результата,
# поэтому взятое задание ещё раз сверяется с готовыми.
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import tempfile

from instances import RESULTS, instances
from run import (APPROX_LIMIT, APPROX_THREADS, PBILS_FLAGS, PBILS_LIMIT, SOCKET0, append, approx_command, exe,
                 load, parse_runs, pinned, run_json, sizes)

REPEAT_DIR = os.path.join(RESULTS, 'repeat')
BASE_RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'compare')
# Варианты PBILS: ours — конфигурация статьи; original — PBILS из [BR26] (турнир 5, без GWW, ничьи по номеру вершины;
# возмущение случайное, а не жадное, как в [Mor]); no_gww, t5, index_ties — конфигурация статьи без одного из трёх
# изменений; d005, d01, d02 — она же с другой вероятностью возмущения δ (в статье 0,4).
CONFIGS = {
    'ours': PBILS_FLAGS,
    'original': ['--original'],
    'no_gww': PBILS_FLAGS + ['--gww', '0'],
    't5': PBILS_FLAGS + ['--tournament', '5'],
    'index_ties': PBILS_FLAGS + ['--no-shuffle-ties'],
    'd005': PBILS_FLAGS + ['--perturb', '0.05'],
    'd01': PBILS_FLAGS + ['--perturb', '0.1'],
    'd02': PBILS_FLAGS + ['--perturb', '0.2'],
}
CHUNK_SECONDS = 300    # прогон дольше этого (по прежнему замеру) — пара делится на куски по CHUNK_RUNS прогонов
CHUNK_RUNS = 10
GPU_APPROX = ('csw_cuda', 'a3_cuda', 'iin_cuda')
CPU_APPROX = {'csw': (2,), 'a2': (3,), 'iin': (4,)}


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def claim(locks, key):
    # Замок хранит «хост pid»; замок мёртвого процесса этого хоста снимается и берётся заново.
    os.makedirs(locks, exist_ok=True)
    path = os.path.join(locks, key)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f'{socket.gethostname()} {os.getpid()}'.encode())
            os.close(fd)
            return True
        except FileExistsError:
            with open(path) as fh:
                host, pid = (fh.read().split() + ['', '0'])[:2]
            if host != socket.gethostname() or alive(int(pid)):
                return False
            os.remove(path)
    return False


def done_keys(prefix):
    keys = set()
    if os.path.isdir(REPEAT_DIR):
        for name in os.listdir(REPEAT_DIR):
            if name.startswith(prefix) and name.endswith('.jsonl'):
                keys |= {r['key'] for r in load(os.path.join(REPEAT_DIR, name))}
    return keys


def old_seconds():
    # Время одного прогона PBILS по замерам статьи: по нему пары делятся на куски и сортируются.
    est = {}
    for name in os.listdir(BASE_RESULTS):
        if name.startswith('pbils_card'):
            for r in load(os.path.join(BASE_RESULTS, name)):
                est[(r['instance'], r['k'])] = r['seconds_mean']
    return est


def selected(args):
    only = set(args.only.split(',')) if args.only else None
    return [i for i in instances() if (only is None or i['name'] in only) and i['family'].startswith(args.family)]


def pbils_units(args):
    # Кусок j покрывает измеряемые сиды 2 + j·c … 1 + (j + 1)·c; первый прогон процесса (сид 1 + j·c) — прогрев:
    # в его время входит создание контекста CUDA. При c = R сиды 2, 3, 4 повторяют прогоны прежнего замера.
    est, size = old_seconds(), sizes()
    units = []
    for inst in selected(args):
        for k in inst['ks']:
            sec = est.get((inst['name'], k), 1.0)
            chunk = CHUNK_RUNS if sec > CHUNK_SECONDS else args.runs
            for j in range(math.ceil(args.runs / chunk)):
                count = min(chunk, args.runs - j * chunk)
                units.append((sec * (count + 1), size(inst), inst, k, j, chunk, count))
    units.sort(key=lambda u: (-u[0], -u[1]))  # долгие раньше: карты загружены ровнее
    return units


def mode_pbils(args):
    flags = CONFIGS[args.config]
    path = os.path.join(REPEAT_DIR, f'pbils_{args.config}_card{args.card}.jsonl')
    done = done_keys(f'pbils_{args.config}_')
    locks = os.path.join(REPEAT_DIR, f'locks_pbils_{args.config}')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.card))
    for _, _, inst, k, j, chunk, count in pbils_units(args):
        key = f'{inst["name"]}|{k}|{j}'
        if key in done or not claim(locks, key.replace('|', '_')) or key in done_keys(f'pbils_{args.config}_'):
            continue
        first = 1 + j * chunk
        cmd = [exe('cc_gpu'), inst['flag'], inst['path'], '--k', str(k), '--seed', str(first), '--runs',
               str(count + 1), '--time-limit', str(PBILS_LIMIT)] + flags
        out = subprocess.run(pinned(cmd, args.cores), capture_output=True, text=True, env=env)
        if out.returncode != 0:
            raise RuntimeError(out.stderr)
        runs = parse_runs(out.stdout)
        for i, r in enumerate(runs):
            r['seed'] = first + i
        append(path, {'key': key, 'instance': inst['name'], 'family': inst['family'], 'k': k, 'config': args.config,
                      'flags': flags, 'card': args.card, 'chunk': j, 'warmup': runs[0], 'runs': runs[1:]})


def approx_ok():
    # Пары (граф, k, алгоритм), на которых алгоритм уложился в лимит в замерах статьи, и их значения f.
    return {(r['instance'], r['k'], r['algorithm']): r for r in load(os.path.join(BASE_RESULTS, 'approx.jsonl'))
            if r.get('status') == 'ok'}


def repeat_runs(cmd, repeats, env=None):
    return [run_json(cmd, env=env) for _ in range(repeats)]


def mode_approx_gpu(args):
    ok, size = approx_ok(), sizes()
    path = os.path.join(REPEAT_DIR, f'approx_gpu_card{args.card}.jsonl')
    done = done_keys('approx_gpu_')
    locks = os.path.join(REPEAT_DIR, 'locks_approx_gpu')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.card))
    jobs = [(ok[(i['name'], k, a)]['seconds'], i, k, a) for i in selected(args) for k in i['ks'] for a in GPU_APPROX
            if (i['name'], k, a) in ok]
    for _, inst, k, alg in sorted(jobs, key=lambda job: -job[0]):
        key = f'{inst["name"]}|{k}|{alg}'
        if key in done or not claim(locks, key.replace('|', '_')) or key in done_keys('approx_gpu_'):
            continue
        cmd = ([exe('approx_gpu'), '--algorithm', alg.split('_')[0]] + (['--k', str(k)] if alg == 'iin_cuda' else [])
               + [inst['flag'], inst['path'], '--time-limit', str(APPROX_LIMIT)])
        reps = repeat_runs(pinned(cmd, args.cores), args.repeats, env)
        append(path, {'key': key, 'instance': inst['name'], 'family': inst['family'], 'k': k, 'algorithm': alg,
                      'card': args.card, 'n': size(inst), 'f_paper': ok[(inst['name'], k, alg)]['f'], 'runs': reps})


def mode_approx_cpu(args):
    # CSW (k = 2), A2 и A3 = LS_3 из ответа A2 (k = 3), N¹₄ на 20 потоках сокета 0, как в замерах статьи.
    ok, size = approx_ok(), sizes()
    path = os.path.join(REPEAT_DIR, 'approx_cpu.jsonl')
    done = done_keys('approx_cpu')
    labels = os.path.join(tempfile.gettempdir(), f'a2_rep_{os.getpid()}.labels')
    for inst in selected(args):
        for k in inst['ks']:
            for alg, ks in CPU_APPROX.items():
                key = f'{inst["name"]}|{k}|{alg}'
                if k not in ks or (inst['name'], k, alg) not in ok or key in done:
                    continue
                cmd = approx_command(alg, k, inst) + ['--threads', str(APPROX_THREADS), '--time-limit',
                                                      str(APPROX_LIMIT)]
                reps = []
                for _ in range(args.repeats):
                    rec = run_json(pinned(cmd + (['--labels-out', labels] if alg == 'a2' else []), args.approx_cores))
                    if alg == 'a2':
                        ls = run_json(pinned([exe('local_search'), '--algorithm', 'ls', '--k', '3', '--init', labels,
                                              inst['flag'], inst['path']], args.approx_cores))
                        rec['a3_f'], rec['ls_seconds'] = ls['f'], ls['seconds']
                    reps.append(rec)
                append(path, {'key': key, 'instance': inst['name'], 'family': inst['family'], 'k': k,
                              'algorithm': alg, 'n': size(inst), 'f_paper': ok[(inst['name'], k, alg)]['f'],
                              'runs': reps})


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['pbils', 'approx_gpu', 'approx_cpu'])
    ap.add_argument('--config', default='ours', choices=sorted(CONFIGS))
    ap.add_argument('--runs', type=int, default=30, help='измеряемых прогонов PBILS на пару, без прогрева')
    ap.add_argument('--repeats', type=int, default=10, help='повторов замера приближённого алгоритма')
    ap.add_argument('--card', type=int, default=0)
    ap.add_argument('--cores', default='17')
    ap.add_argument('--approx-cores', default=SOCKET0)
    ap.add_argument('--only', default='')
    ap.add_argument('--family', default='')
    args = ap.parse_args()
    os.makedirs(REPEAT_DIR, exist_ok=True)
    globals()['mode_' + args.mode](args)


if __name__ == '__main__':
    main()
