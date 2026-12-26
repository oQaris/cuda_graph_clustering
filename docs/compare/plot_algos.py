# Рисунок для статьи: на сколько процентов значение лучшего при данном k приближённого алгоритма (CSW при k = 2, A3 при
# k = 3, N¹ₖ при k = 4, 5; tables.APX) больше значения PBILS (среднего по запускам) на G(n, p) в зависимости от n:
# столбец панелей на алгоритм, строка на p, на панели одна линия. Значения при разных p местами почти совпадают, поэтому
# серии p разнесены по строкам, а не наложены; ось y общая в столбце. Цвет и тип линии серии p — как в легенде. Данные —
# docs/data/compare/*.jsonl, их читает tables.collect; точка — среднее по графам набора параметров (tables.aggregate).
# Ось y столбца логарифмическая, если все его средние положительны, иначе линейная с линией нуля: графы, где CSW лучше
# PBILS, называет текст п. sec:gnp. Язык подписей и каталог статьи — как в tables.py (--lang).
#   python docs/compare/plot_algos.py [--lang en]
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator  # noqa: E402

import tables  # noqa: E402
from instances import GNP_DENSITIES, GNP_KS  # noqa: E402
from plot_time import ALGOS, COLORS, DASHES, equals, setup, width  # noqa: E402
from tables import GNP_MAIN, aggregate, collect, gnp_name  # noqa: E402

NAME = 'algos_gnp.pdf'
TEXT = {'ru': {'excess': 'превышение, %'}, 'en': {'excess': 'excess, %'}}  # подпись оси y
LINES = (DASHES[0], DASHES[1], DASHES[3])  # тип линии серии p


def number(v, _=None):
    # подпись деления: 0,05 или 20 с десятичным разделителем языка
    return tables.decimal(f'{v:g}', tex=False)


def plot(rows):
    fig, axes = plt.subplots(len(GNP_DENSITIES), len(GNP_KS), figsize=(width(), 10.8 / 2.54), sharex=True,
                             sharey='col', squeeze=False)

    def excess(p, n, k):
        r = rows.get((gnp_name(n, p), k))
        return None if r is None else r.get('excess_apx')

    for j, k in enumerate(GNP_KS):
        lines = {p: [(n, x) for n in GNP_MAIN if (x := excess(p, n, k)) is not None] for p in GNP_DENSITIES}
        values = [x for pts in lines.values() for _, x in pts]
        log = min(values) > 0  # шкала одна на столбец: ось y в нём общая
        for i, p in enumerate(GNP_DENSITIES):
            ax = axes[i, j]
            if lines[p]:
                ax.plot(*zip(*lines[p]), color=COLORS[i], linestyle=LINES[i], linewidth=1.2)
            if not log:
                ax.axhline(0.0, color='#9a9a96', linewidth=0.6, zorder=1)
            ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
            ax.set_axisbelow(True)
        ax = axes[0, j]
        ax.set_xscale('log')
        ax.set_xlim(GNP_MAIN[0] / 1.3, GNP_MAIN[-1] * 1.3)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))  # на узкой панели иначе нет деления 10³
        if log:
            ax.set_yscale('log')
            ax.set_ylim(min(values) / 1.4, max(values) * 1.4)
            # деления 1, 2, 5 в каждой декаде: в столбце одна-две декады
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(number))
        ax.set_title(f'{ALGOS[tables.LANG][k]}, {equals("clusters", k)}', fontsize=8)
        axes[-1, j].set_xlabel('$n$')
    for i, p in enumerate(GNP_DENSITIES):
        axes[i, 0].set_ylabel(equals('density', p))
    fig.supylabel(TEXT[tables.LANG]['excess'], fontsize=8, x=0.01)
    handles = [Line2D([], [], color=COLORS[i], linestyle=LINES[i], linewidth=1.2, label=equals('density', p))
               for i, p in enumerate(GNP_DENSITIES)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0),
               handlelength=3, columnspacing=2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def main():
    tables.lang_from_args()
    rows = aggregate(collect())
    setup()
    fig = plot(rows)
    out = os.path.join(tables.article_dir('figures'), NAME)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
