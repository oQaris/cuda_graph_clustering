# Рисунок для статьи: на сколько процентов значение лучшего при данном k приближённого алгоритма (CSW при k = 2, A3 при
# k = 3, N¹ₖ при k = 4, 5; tables.APX) больше значения PBILS (среднего по запускам) на G(n, p) в зависимости от n, по
# панели на p. Цвет и маркер задают k, как на рис. time_gnp (plot_time.py). Данные — docs/data/compare/*.jsonl, их
# читает tables.collect; точка — среднее по графам набора параметров (tables.aggregate). Средние положительны
# (проверка ниже): графы, где CSW лучше PBILS, называет текст п. sec:gnp.
#   python docs/compare/plot_algos.py
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from instances import GNP_DENSITIES, GNP_KS, ROOT  # noqa: E402
from plot_time import COLORS, LABELS, MARKERS  # noqa: E402
from tables import GNP_MAIN, aggregate, collect, gnp_name  # noqa: E402

OUT = os.path.join(ROOT, 'docs', 'compare', 'article', 'figures', 'algos_gnp.pdf')


def main():
    rows = aggregate(collect())
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
                         'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6})
    fig, axes = plt.subplots(1, len(GNP_DENSITIES), figsize=(16 / 2.54, 5.0 / 2.54), sharey=True)

    def excess(p, n, k):
        r = rows.get((gnp_name(n, p), k))
        return None if r is None else r.get('excess_apx')

    values = [x for p in GNP_DENSITIES for k in GNP_KS for n in GNP_MAIN if (x := excess(p, n, k)) is not None]
    assert min(values) > 0, 'среднее превышение не положительно: нужна отметка таких точек на рисунке'
    for ax, p in zip(axes, GNP_DENSITIES):
        for i, k in enumerate(GNP_KS):
            pts = [(n, x) for n in GNP_MAIN if (x := excess(p, n, k)) is not None]
            if pts:
                # меньшие k поверх: крупный ромб N¹₅ виден вокруг треугольника N¹₄, где их значения совпадают
                ax.plot(*zip(*pts), color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.2, zorder=10 - i)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylim(min(values) / 1.6, 200)
        ax.set_xlim(GNP_MAIN[0] / 1.3, GNP_MAIN[-1] * 1.3)
        ax.set_title(f'$p = {p}$'.replace('.', '{,}'), fontsize=8)
        ax.set_xlabel('$n$')
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('превышение, %')
    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], markersize=4, linewidth=1.2, label=LABELS[k])
               for i, k in enumerate(GNP_KS)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    plt.close(fig)
    print(OUT)


if __name__ == '__main__':
    main()
