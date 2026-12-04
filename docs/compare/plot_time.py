# Рисунок для статьи: время счёта лучшего при данном k приближённого алгоритма (CSW при k = 2 и A3 при k = 3 на GPU,
# N¹ₖ при k = 4, 5 на CPU; tables.APX) и PBILS на G(n, p) в зависимости от n, по панели на p. Цвет и форма маркера — k;
# сплошная линия — приближённый алгоритм, штриховая — PBILS. Точка — среднее время по графам набора параметров
# (tables.aggregate).
#   python docs/compare/plot_time.py
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from instances import GNP_DENSITIES, GNP_KS, ROOT  # noqa: E402

OUT = os.path.join(ROOT, 'docs', 'compare', 'article', 'figures', 'time_gnp.pdf')
COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100')  # категориальная палитра, порядок слотов фиксирован
MARKERS = ('o', 's', '^', 'D')
LABELS = {2: '$k = 2$, CSW', 3: '$k = 3$, A3', 4: '$k = 4$, $\\mathrm{N}^1_4$', 5: '$k = 5$, $\\mathrm{N}^1_5$'}
MIN_N = 100


def main():
    from tables import aggregate, collect
    rows = [r for r in aggregate(collect()).values() if r['family'].startswith('gnp')]
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
                         'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6})
    fig, axes = plt.subplots(1, len(GNP_DENSITIES), figsize=(16 / 2.54, 5.0 / 2.54), sharey=True)
    for ax, p in zip(axes, GNP_DENSITIES):
        for i, k in enumerate(GNP_KS):
            sel = sorted((r for r in rows if r['p'] == p and r['k'] == k and r['n'] >= MIN_N), key=lambda r: r['n'])
            approx = [(r['n'], r['apx_t']) for r in sel if r.get('apx_t')]
            pbils = [(r['n'], r['pbils_t']) for r in sel if r.get('pbils_t')]
            style = dict(color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.2)
            if approx:
                ax.plot(*zip(*approx), linestyle='-', **style)
            if pbils:
                ax.plot(*zip(*pbils), linestyle='--', markerfacecolor='white', **style)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(f'$p = {p}$'.replace('.', '{,}'), fontsize=8)
        ax.set_xlabel('$n$')
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('время, с')
    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.2, label=LABELS[k])
               for i, k in enumerate(GNP_KS)]
    handles += [Line2D([], [], color='#555555', linestyle='--', linewidth=1.2, label='PBILS')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    print(OUT)


if __name__ == '__main__':
    main()
