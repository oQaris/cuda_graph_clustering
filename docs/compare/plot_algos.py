# Рисунок для статьи: на сколько процентов значения приближённых алгоритмов больше значения PBILS (среднего по
# запускам) на G(n, p) в зависимости от n, по панели на p. Цвет и маркер задают k, как на рис. time_gnp (plot_time.py);
# сплошная линия — N¹ₖ, пунктир — CSW (k = 2) и A3 (k = 3), штрихпунктир — A1 (k = 3). A2 не показан: его значения равны
# значениям N¹₃ или меньше их, и линии почти совпадают. Значения меньше FLOOR, в том числе отрицательные, показаны на
# нижней границе оси; отрицательные (алгоритм лучше среднего значения PBILS) отмечены чёрным треугольником. Данные —
# docs/data/compare/*.jsonl, их читает tables.collect.
#   python docs/compare/plot_algos.py
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from instances import GNP_DENSITIES, GNP_KS, ROOT  # noqa: E402
from plot_time import COLORS, MARKERS  # noqa: E402
from tables import GNP_MAIN, collect, gnp_name  # noqa: E402

OUT = os.path.join(ROOT, 'docs', 'compare', 'article', 'figures', 'algos_gnp.pdf')
FLOOR = 1e-3  # %, нижняя граница оси
# алгоритм, k, тип линии, полый маркер
SERIES = [('iin', k, '-', False) for k in GNP_KS] + [('csw', 2, ':', True), ('a3', 3, ':', True), ('a1', 3, '-.', True)]


def excess(r, alg):
    # на сколько процентов значение алгоритма больше значения PBILS; None — решения нет
    if r is None or r.get(alg + '_f') is None or not r.get('pbils_f'):
        return None
    return 100 * (r[alg + '_f'] - r['pbils_f']) / r['pbils_f']


def main():
    rows = collect()
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
                         'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6})
    fig, axes = plt.subplots(1, len(GNP_DENSITIES), figsize=(16 / 2.54, 5.0 / 2.54), sharey=True)
    for ax, p in zip(axes, GNP_DENSITIES):
        for alg, k, ls, hollow in SERIES:
            raw = [(n, excess(rows.get((gnp_name(n, p), k)), alg)) for n in GNP_MAIN]
            pts = [(n, max(x, FLOOR)) for n, x in raw if x is not None]
            below = [n for n, x in raw if x is not None and x < 0]
            i = GNP_KS.index(k)
            style = dict(color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.2, linestyle=ls)
            if hollow:
                style['markerfacecolor'] = 'none'
            if pts:
                ax.plot(*zip(*pts), **style)
            if below:
                ax.plot(below, [FLOOR] * len(below), linestyle='none', marker='v', color='black', markersize=3.5,
                        zorder=5)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(FLOOR / 1.6, 200)
        ax.set_xlim(GNP_MAIN[0] / 1.3, GNP_MAIN[-1] * 1.3)
        ax.set_title(f'$p = {p}$'.replace('.', '{,}'), fontsize=8)
        ax.set_xlabel('$n$')
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('превышение, %')
    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.2, label=f'$k = {k}$')
               for i, k in enumerate(GNP_KS)]
    handles += [Line2D([], [], color='#555555', linestyle='-', linewidth=1.2, label=r'$\mathrm{N}^1_k$'),
                Line2D([], [], color='#555555', linestyle=':', linewidth=1.2, label='CSW, A3'),
                Line2D([], [], color='#555555', linestyle='-.', linewidth=1.2, label='A1'),
                Line2D([], [], color='black', linestyle='none', marker='v', markersize=3.5, label='$<0$')]
    fig.legend(handles=handles, loc='lower center', ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    plt.close(fig)
    print(OUT)


if __name__ == '__main__':
    main()
