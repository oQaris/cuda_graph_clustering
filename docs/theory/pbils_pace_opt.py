# PBILS при k = 64 на точных графах PACE, где у оптимума cluster editing не больше 64 кластеров: f против OPT_CE.
import csv
import os
import subprocess
import sys

ROOT = r'C:\Users\oQaris\Desktop\Git\cuda_graph_clustering'
GPU = os.path.join(ROOT, 'bin', 'cc_gpu.exe')
TMP = os.path.join(ROOT, 'data', 'real', 'lb_tmp')
seconds = sys.argv[1]
rows = [r for r in csv.DictReader(open(os.path.join(ROOT, 'docs', 'theory', 'pace_exact_opt.csv')))
        if r['status'] == 'ok' and int(r['clusters']) <= 64]
print('граф | n | кластеров | OPT_CE | f PBILS | с')
hit = 0
for r in rows:
    out = subprocess.run([GPU, '--graph', os.path.join(TMP, r['file'] + '.txt'), '--k', '64', '--time-limit', seconds,
                          '--iters', '100000000', '--early-stop', '100000000'], capture_output=True, text=True).stdout
    f = min(int(l.split('f=')[1].split()[0]) for l in out.splitlines() if l.startswith('run '))
    hit += f == int(r['opt'])
    print(f"{r['file']} | {r['n']} | {r['clusters']} | {r['opt']} | {f} | {seconds}", flush=True)
print(f'f = OPT_CE: {hit} из {len(rows)}')
