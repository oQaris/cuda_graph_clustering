# Рисунки для статьи о нижних оценках на G(n, p) при k = BOUNDS_FIG_K, по столбцу панелей на p:
#   bounds_gnp.pdf — отношение оценки к значению PBILS (к OPT, если он известен) в зависимости от n, одна строка;
#   bounds_time.pdf — время вычисления оценки в зависимости от n, без чтения графа; две строки (TIME_ROWS), чтобы
#   близкие времена оценок через подмножество вершин и упаковку цепей не лежали на одной панели.
# У каждой оценки свои цвет и тип линии, без маркеров, чтобы рисунок читался и в ч/б; у оценок рис. planted
# (plot_planted.py) те же. Нет линии — оценка не вычислялась: ЛП+ при n > 100. Время меньше TIME_FLOOR показано как
# TIME_FLOOR. Решения ЛП+, остановленные по лимиту времени, не отмечаются: их нет (check_lp_plus).
# Данные — docs/data/compare/*.jsonl, их читает tables.collect; точка — среднее по графам набора параметров
# (tables.aggregate). Язык подписей и каталог статьи — как в tables.py (--lang).
#   python docs/compare/plot_bounds.py [--lang en]
import math
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

import tables  # noqa: E402
from instances import GNP_DENSITIES, GNP_SIZES  # noqa: E402
from plot_time import equals, setup, width  # noqa: E402
from tables import BOUNDS_FIG_K, aggregate, collect  # noqa: E402

# ключ оценки в tables.collect и подписи в TEXT, цвет (категориальная палитра plot_time.py), тип линии
SERIES = (('subset', '#e87ba4', (0, (1, 1.5))),
          ('p3', '#eda100', (0, (6, 1.5, 1, 1.5, 1, 1.5))),
          ('lp_plus', '#1baf7a', (0, (4, 2))),
          ('spec', '#2a78d6', '-'))
# подписи оценок (по ключам SERIES) и осей y
TEXT = {'ru': {'subset': 'подмножество вершин', 'p3': 'упаковка цепей', 'lp_plus': 'ЛП+', 'spec': 'матрица знаков',
               'ratio': 'оценка / значение PBILS', 'time': 'время, с'},
        'en': {'subset': 'vertex subset', 'p3': '$P_3$ packing', 'lp_plus': 'LP+', 'spec': 'sign matrix',
               'ratio': f'bound / {tables.ALG_NAME} cost', 'time': 'time, s'}}
# с; bin/bounds (bounds.cpp) печатает время оценок через подмножество вершин и упаковку цепей с точностью 0,0001 с,
# меньшие времена записаны как 0
TIME_FLOOR = 1e-4
TIME_ROWS = (('subset', 'spec'), ('p3', 'lp_plus'))  # оценки строк bounds_time.pdf (ключи SERIES)
STYLE = {key: (color, ls) for key, color, ls in SERIES}


def style(color, linestyle):
    return dict(color=color, linestyle=linestyle, linewidth=1.1)


def text(key):
    return TEXT[tables.LANG][key]


def panels(height, nrows=1):
    # строки панелей по nrows, столбец на p; оси x и y общие
    fig, axes = plt.subplots(nrows, len(GNP_DENSITIES), figsize=(width(), height / 2.54), sharex=True, sharey=True,
                             squeeze=False)
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.set_xlim(GNP_SIZES[0] / 1.3, GNP_SIZES[-1] * 1.3)
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    for ax, p in zip(axes[0], GNP_DENSITIES):
        ax.set_title(equals('density', p), fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('$n$')
    return fig, axes


def legend(fig, bottom):
    handles = [Line2D([], [], label=text(key), **style(color, ls)) for key, color, ls in SERIES]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0),
               handlelength=3.2, columnspacing=1.8)
    fig.tight_layout(rect=(0, bottom, 1, 1))


def series(rows, p, value):
    # значения по всем n из GNP_SIZES; None — нет точки (разрыв линии)
    out = []
    for n in GNP_SIZES:
        r = rows.get((f'gnp_n{n}_p{p}', BOUNDS_FIG_K))
        out.append(value(r) if r is not None else None)
    return out


def nan(values):
    return [math.nan if v is None else v for v in values]


def check_lp_plus(rows):
    # ЛП+ решена до конца на всех графах рисунков: отметки решений, остановленных по лимиту времени, на рисунках нет
    for p in GNP_DENSITIES:
        status = series(rows, p, lambda r: r.get('lp_plus_status'))
        assert all(s in (None, 'ok') for s in status), (p, status)


def plot_ratio(rows):
    fig, axes = panels(5.8)
    for ax, p in zip(axes[0], GNP_DENSITIES):
        for key, color, ls in SERIES:
            ax.plot(GNP_SIZES, nan(series(rows, p, lambda r: r.get('ratio_' + key))), **style(color, ls))
        # ниже нуля запас: отношение оценки через подмножество вершин при p = 0,5 близко к нулю, линия не должна лечь
        # на рамку панели
        ax.set_ylim(-0.06, 1.05)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tables.decimal(f'{v:.1f}', tex=False)))
    axes[0, 0].set_ylabel(text('ratio'))
    legend(fig, 0.09)
    return fig


def plot_time(rows):
    fig, axes = panels(9.6, len(TIME_ROWS))
    for row, keys in zip(axes, TIME_ROWS):
        for ax, p in zip(row, GNP_DENSITIES):
            for key in keys:
                t = series(rows, p, lambda r: r.get(key + '_t'))
                ax.plot(GNP_SIZES, nan([None if v is None else max(v, TIME_FLOOR) for v in t]), **style(*STYLE[key]))
            ax.set_yscale('log')
            ax.set_ylim(TIME_FLOOR / 1.6, 1e4)  # подбор z на G(10 000; 0,1) — до 3800 с
        row[0].set_ylabel(text('time'))
    legend(fig, 0.055)
    return fig


def main():
    tables.lang_from_args()
    rows = aggregate(collect())
    check_lp_plus(rows)
    setup()
    figures = tables.article_dir('figures')
    os.makedirs(figures, exist_ok=True)
    # в английской статье рисунка с временем нет, наибольшие времена даёт текст п. sec:exp-bounds
    jobs = [('bounds_gnp', plot_ratio)] + ([('bounds_time', plot_time)] if tables.LANG == 'ru' else [])
    for name, make in jobs:
        fig = make(rows)
        out = os.path.join(figures, name + '.pdf')
        fig.savefig(out)
        plt.close(fig)
        print(out)


if __name__ == '__main__':
    main()
