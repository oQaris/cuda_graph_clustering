# Рисунок для статьи: на сколько процентов значение f_pl посаженного разбиения больше нижних оценок на зашумлённых
# кластерных графах, по строке панелей на n (1000 и 5000) и столбцу на c = k. PBILS на всех графах с n ≥ 1000 находит
# решение со значением f_pl (tables_planted проверяет), поэтому кривая — гарантированная погрешность решения PBILS,
# которую даёт оценка. Оценки: через матрицу знаков с подобранным сдвигом z, она же при z = 0 и упаковка цепей; у
# каждой свои цвет и тип линии, без маркеров (цвет и тип линии матрицы знаков и упаковки цепей — как на рис.
# bounds_gnp, plot_bounds.py). Точка — среднее по графам набора параметров; ноль (оценка равна f_pl) — на нижней
# границе оси, положительных средних ниже неё нет (проверка ниже). Язык подписей и каталог статьи — как в tables.py
# (--lang).
#   python docs/compare/plot_planted.py [--lang en]
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter  # noqa: E402

import instances  # noqa: E402
import plot_bounds  # noqa: E402
import tables  # noqa: E402
import tables_planted  # noqa: E402
from plot_time import symbol, width  # noqa: E402

NAME = 'planted.pdf'
SIZES = (1000, 5000)
# оценка (ключ подписи в TEXT), цвет и тип линии; у матрицы знаков и упаковки цепей — из plot_bounds.SERIES, у матрицы
# знаков при z = 0 — светлый оттенок цвета матрицы знаков (зелёный там у ЛП+)
STYLE = plot_bounds.STYLE
BOUNDS = (('spec',) + STYLE['spec'],
          ('spec0', '#8fb8e8', (0, (5, 2))),
          ('p3',) + STYLE['p3'])
# подписи оценок (по ключам BOUNDS) и оси y
TEXT = {'ru': {'spec': 'матрица знаков', 'spec0': 'матрица знаков, $z=0$', 'p3': 'упаковка цепей',
               'gap': '$(f_{\\mathrm{pl}}-\\mathrm{оценка})/f_{\\mathrm{pl}}$, %'},
        'en': {'spec': 'sign matrix', 'spec0': 'sign matrix, $z=0$', 'p3': '$P_3$ packing',
               'gap': '$(f_{\\mathrm{pl}}-\\mathrm{bound})/f_{\\mathrm{pl}}$, %'}}
FLOOR = 0.01  # %, нижняя граница оси и место нулей


def gap(r, key):
    # на сколько процентов f_pl больше оценки
    return 100 * (r['f_pl'] - max(r[key], 0)) / r['f_pl']


def plot(rows):
    sel = [r for r in tables_planted.planted_rows(rows) if r['n'] in SIZES]
    assert all(tables_planted.lb_final(r) and r['pbils_fmin'] == r['pbils_fmax'] == r['f_pl'] for r in sel)
    clusters = instances.PLANTED_CLUSTERS
    fig, axes = plt.subplots(len(SIZES), len(clusters), figsize=(width(), 10.4 / 2.54), sharex=True, sharey=True)
    text = TEXT[tables.LANG]
    for row, n in zip(axes, SIZES):
        for ax, c in zip(row, clusters):
            for key, color, ls in BOUNDS:
                ys = []
                for q in instances.PLANTED_NOISE:
                    rs = [r for r in sel if r['c'] == c and r['n'] == n and r['q'] == q]
                    ys.append(sum(gap(r, key) for r in rs) / len(rs))
                assert all(y == 0 or y >= FLOOR for y in ys), (n, c, key, ys)
                # zorder выше осей: ноль лежит на нижней границе оси
                ax.plot(instances.PLANTED_NOISE, [max(y, FLOOR) for y in ys], color=color, linestyle=ls,
                        linewidth=1.1, clip_on=False, zorder=3)
            ax.set_title(f'$n = {n}$, $c = {c}$', fontsize=8)
            ax.set_xlim(0, 0.43)
            ax.xaxis.set_major_locator(MultipleLocator(0.1))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: tables.decimal(f'{round(v, 2):g}', tex=False)))
            ax.set_yscale('log')
            ax.set_ylim(FLOOR, 100)
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tables.decimal(f'{v:g}', tex=False)))
            ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
            ax.set_axisbelow(True)
        row[0].set_ylabel(text['gap'])
    for ax in axes[-1]:
        ax.set_xlabel(f'${symbol("noise")}$')
    handles = [Line2D([], [], color=color, linestyle=ls, linewidth=1.1, label=text[key]) for key, color, ls in BOUNDS]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0),
               handlelength=3.2, columnspacing=2)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    return fig


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    tables.lang_from_args()
    rows = tables.collect()
    plot_bounds.setup()
    fig = plot(rows)
    out = os.path.join(tables.article_dir('figures'), NAME)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
