# Сколько блоков брать постоянной сетке ядер k = 2 и k = 3 широкого пути: время итерации при разном --wide-blocks.
# Ответ от числа блоков не зависит (блок берёт особь целиком), поэтому все варианты проходят одну траекторию, и
# сравнивается только время. Готовые точки пропускаются, так что прерванный прогон можно просто запустить снова.
#   python docs/wide_blocks.py [--gpu=N] [--blocks=0,10,20] инстанс:k ...      например nus:2 gplus:3
# Время итерации — среднее по всем, кроме первой: в первую входят загрузка графа на карту и спуск из случайной разметки.
# wide_blocks = 0 — выбор решателя; запрошенное сверх того, что помещается на карту, решатель урезает, и такие
# точки после первой урезанной пропускаются.
#   docs/data/wide_blocks.csv
import csv
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
GPU = os.path.join(ROOT, 'bin', 'cc_gpu')
EDGES = os.path.join(ROOT, 'data', 'real', 'graphs', '{}.edges')
TAGS = os.path.join(ROOT, 'data', 'Tags_{}.json')
OUT = os.path.join(ROOT, 'docs', 'data', 'wide_blocks.csv')

# Инстанс: флаги графа и число итераций. Теги — как в разделе 4 docs/benchmarks.md.
INSTANCES = {
    'gplus': (['--edges', EDGES.format('gplus')], 4),
    'nus': (['--tags', TAGS.format('nus_wide'), '--n', '0'], 4),
    'web_stanford': (['--edges', EDGES.format('web_stanford')], 3),
    'com_dblp': (['--edges', EDGES.format('com_dblp')], 3),
    'so330k': (['--tags', TAGS.format('so'), '--n', '330000', '--graph-seed', '7'], 3),
}
BLOCKS = [0, 10, 20, 30, 40, 50, 60, 70, 80]
FIELDS = ['device', 'instance', 'n', 'k', 'wide_blocks', 'blocks', 'iters', 'first_s', 'iter_s', 'moves_per_ls', 'f']
ITER = re.compile(r'^  iter\s+(\d+)\s+record \d+\s+stall \d+\s+([\d.]+)s', re.M)

options = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--'))
jobs = [a.split(':') for a in sys.argv[1:] if not a.startswith('--')]
blocks_list = [int(b) for b in options['blocks'].split(',')] if 'blocks' in options else BLOCKS
env = dict(os.environ, CUDA_VISIBLE_DEVICES=options.get('gpu', '0'))
device = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader', '-i', env['CUDA_VISIBLE_DEVICES']],
                        capture_output=True, text=True).stdout.strip()
if not os.path.exists(OUT):
    csv.writer(open(OUT, 'w', newline='')).writerow(FIELDS)
rows = list(csv.DictReader(open(OUT)))

for name, k in jobs:
    graph, iters = INSTANCES[name]
    mine = [r for r in rows if (r['device'], r['instance'], r['k']) == (device, name, k)]
    for b in blocks_list:
        if any(int(r['wide_blocks']) == b for r in mine):
            continue
        if b > 0 and any(0 < int(r['blocks']) < int(r['wide_blocks']) <= b for r in mine):
            continue  # больше блоков карта не вмещает
        cmd = [GPU] + graph + ['--k', k, '--original', '--pop', '128', '--seed', '5', '--iters', str(iters),
                               '--early-stop', str(iters), '--no-verify', '--verbose', '--wide-blocks', str(b)]
        out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout
        times = [float(t) for _, t in ITER.findall(out)]
        if len(times) < iters:
            print(name, k, b, 'FAILED', out[-500:], flush=True)
            continue
        row = dict(device=device, instance=name, n=re.search(r'n=(\d+)', out).group(1), k=k, wide_blocks=b,
                   blocks=re.search(r'(\d+) blocks', out).group(1), iters=iters, first_s=times[0],
                   iter_s=round((times[-1] - times[0]) / (iters - 1), 3),
                   moves_per_ls=re.search(r'(\d+) per local search', out).group(1),
                   f=re.search(r'^run \d+\s+f=(\d+)', out, re.M).group(1))
        with open(OUT, 'a', newline='') as f:  # строка за раз: так пишут и несколько процессов, по карте на каждый
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        rows.append({key: str(value) for key, value in row.items()})
        mine.append(rows[-1])
        print(device, name, k, b, row['blocks'], row['iter_s'], 's/iter', flush=True)
