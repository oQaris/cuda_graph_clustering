# Рисунок для статьи: время счёта приближённых алгоритмов и PBILS на G(n, p) в зависимости от n, по панели на p.
# Цвет и форма маркера — k; сплошная линия — N¹ₖ, пунктир — CSW (k = 2) и A3 (k = 3), штриховая — PBILS.
# Данные — docs/data/compare/summary.csv.
#   python docs/compare/plot_time.py
import csv
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from instances import GNP_DENSITIES, GNP_KS, RESULTS, ROOT  # noqa: E402

OUT = os.path.join(ROOT, 'docs', 'compare', 'article', 'figures', 'time_gnp.pdf')
COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100')  # категориальная палитра, порядок слотов фиксирован
MARKERS = ('o', 's', '^', 'D')
MIN_N = 100
LS_TIME = {2: 'csw_t', 3: 'a3_t'}  # пунктир: CSW при k = 2, A3 при k = 3


def main():
    with open(os.path.join(RESULTS, 'summary.csv'), encoding='utf-8') as fh:
        rows = [r for r in csv.DictReader(fh) if r['family'].startswith('gnp')]
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
                         'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6})
    fig, axes = plt.subplots(1, len(GNP_DENSITIES), figsize=(16 / 2.54, 5.0 / 2.54), sharey=True)
    for ax, p in zip(axes, GNP_DENSITIES):
        for i, k in enumerate(GNP_KS):
            sel = sorted((r for r in rows if r['p'] == str(p) and r['k'] == str(k) and int(r['n']) >= MIN_N),
                         key=lambda r: int(r['n']))
            approx = [(int(r['n']), float(r['iin_t'])) for r in sel if r.get('iin_t')]
            pbils = [(int(r['n']), float(r['pbils_t'])) for r in sel if r.get('pbils_t')]
            ls_key = LS_TIME.get(k)
            ls = [(int(r['n']), float(r[ls_key])) for r in sel if ls_key and r.get(ls_key)]
            style = dict(color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.2)
            if approx:
                ax.plot(*zip(*approx), linestyle='-', **style)
            if ls:
                ax.plot(*zip(*ls), linestyle=':', markerfacecolor='none', **style)
            if pbils:
                ax.plot(*zip(*pbils), linestyle='--', markerfacecolor='white', **style)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(f'$p = {p}$'.replace('.', '{,}'), fontsize=8)
        ax.set_xlabel('$n$')
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('время, с')
    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.2, label=f'$k = {k}$')
               for i, k in enumerate(GNP_KS)]
    handles += [Line2D([], [], color='#555555', linestyle='-', linewidth=1.2, label=r'$\mathrm{N}^1_k$'),
                Line2D([], [], color='#555555', linestyle=':', linewidth=1.2, label='CSW, A3'),
                Line2D([], [], color='#555555', linestyle='--', linewidth=1.2, label='PBILS')]
    fig.legend(handles=handles, loc='lower center', ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    print(OUT)


if __name__ == '__main__':
    main()
