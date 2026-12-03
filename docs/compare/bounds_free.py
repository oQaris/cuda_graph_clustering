# Досчёт оценок без учёта k (упаковка цепей и др.) там, где bin/bounds пропустил их в режиме --free auto как
# заведомо не лучшие, чем оценка через число рёбер. Пишет строки в docs/data/compare/bounds_free.jsonl; tables.py
# подставляет из них значения в строки bounds.jsonl тех же графов.
#   python docs/compare/bounds_free.py [--only …]
import argparse
import os
import time

from instances import RESULTS, instances
from run import BOUNDS_CORES, BOUNDS_LIMIT, append, exe, load, pinned, run_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    only = set(args.only.split(',')) if args.only else None
    skipped = {r['instance'] for r in load(os.path.join(RESULTS, 'bounds.jsonl')) if r.get('free') == 'dominated'}
    path = os.path.join(RESULTS, 'bounds_free.jsonl')
    done = {r['instance'] for r in load(path)}
    for inst in instances():
        name = inst['name']
        if name not in skipped or name in done or (only is not None and name not in only):
            continue
        cmd = [exe('bounds'), inst['flag'], inst['path'], '--k', ','.join(map(str, inst['ks'])), '--time-limit',
               str(BOUNDS_LIMIT), '--threads', '8', '--free', 'on']
        t0 = time.time()
        rec = run_json(pinned(cmd, BOUNDS_CORES))
        append(path, dict(instance=name, family=inst['family'], wall_seconds=time.time() - t0, **rec))


if __name__ == '__main__':
    main()
