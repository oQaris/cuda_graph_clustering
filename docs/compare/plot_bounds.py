# Рисунки для статьи о нижних оценках на G(n, p) при k = BOUNDS_FIG_K, по панели на p:
#   bounds_gnp.pdf — отношение оценки к значению PBILS (к OPT, если он известен) в зависимости от n;
#   bounds_time.pdf — время вычисления оценки в зависимости от n, без чтения графа.
# У каждой оценки свои цвет, маркер и тип линии, чтобы рисунок читался и в ч/б. Разрыв линии — оценка не вычислялась:
# ЛП+ — при n > 100, упаковка цепей — где она заведомо не лучше оценки через подмножество вершин (при p = 0,1).
# Время меньше TIME_FLOOR показано на нижней границе оси; полый маркер ЛП+ — решение остановлено по лимиту времени.
# Данные — docs/data/compare/*.jsonl, их читает tables.collect; точка — среднее по графам набора параметров
# (tables.aggregate).
#   python docs/compare/plot_bounds.py
import math
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

from instances import GNP_DENSITIES, GNP_SIZES, ROOT  # noqa: E402
from tables import BOUNDS_FIG_K, aggregate, collect  # noqa: E402

FIGURES = os.path.join(ROOT, 'docs', 'compare', 'article', 'figures')
# ключ оценки в tables.collect, подпись, цвет (категориальная палитра plot_time.py), маркер, тип линии
SERIES = (('subset', 'подмножество вершин', '#e87ba4', 'D', ':'),
          ('p3', 'упаковка цепей', '#eda100', 'v', (0, (6, 1.5, 1, 1.5, 1, 1.5))),
          ('lp_plus', 'ЛП+', '#1baf7a', '^', '-.'),
          ('spec', 'матрица знаков', '#2a78d6', 'o', '-'))
TIME_FLOOR = 0.01  # с; в таблицах статьи такие времена тоже даны как «< 0,01»


def style(color, marker, linestyle):
    return dict(color=color, marker=marker, linestyle=linestyle, markersize=3.5, linewidth=1.1)


def setup():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
                         'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6})


def panels(height):
    fig, axes = plt.subplots(1, len(GNP_DENSITIES), figsize=(16 / 2.54, height / 2.54), sharey=True)
    for ax, p in zip(axes, GNP_DENSITIES):
        ax.set_xscale('log')
        ax.set_xlim(GNP_SIZES[0] / 1.3, GNP_SIZES[-1] * 1.3)
        ax.set_title(f'$p = {p}$'.replace('.', '{,}'), fontsize=8)
        ax.set_xlabel('$n$')
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    return fig, axes


def legend(fig, extra=(), ncol=3):
    # легенда в две строки; matplotlib заполняет её по столбцам, поэтому порядок SERIES переставляется так, чтобы
    # он читался по строкам
    handles = [Line2D([], [], label=label, **style(color, marker, ls)) for _, label, color, marker, ls in SERIES]
    handles += list(extra)
    grid = [handles[i:i + ncol] for i in range(0, len(handles), ncol)]
    handles = [row[c] for c in range(ncol) for row in grid if c < len(row)]
    fig.legend(handles=handles, loc='lower center', ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0),
               handlelength=2.6, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.16, 1, 1))


def series(rows, p, value):
    # значения по всем n из GNP_SIZES; None — нет точки (разрыв линии)
    out = []
    for n in GNP_SIZES:
        r = rows.get((f'gnp_n{n}_p{p}', BOUNDS_FIG_K))
        out.append(value(r) if r is not None else None)
    return out


def nan(values):
    return [math.nan if v is None else v for v in values]


def stopped(ax, rows, p, value):
    # ЛП+ там, где её решение остановлено по лимиту времени: полый маркер поверх линии; элемент легенды или None, если
    # таких точек на панели нет
    _, _, color, marker, _ = next(s for s in SERIES if s[0] == 'lp_plus')
    pts = series(rows, p, lambda r: value(r) if r.get('lp_plus_status') not in (None, 'ok') else None)
    if all(v is None for v in pts):
        return None
    ax.plot(GNP_SIZES, nan(pts), linestyle='none', marker=marker, markersize=3.5, color=color,
            markerfacecolor='white', markeredgewidth=1.0, zorder=3)
    return Line2D([], [], linestyle='none', marker=marker, markersize=3.5, color=color, markerfacecolor='white',
                  markeredgewidth=1.0, label='ЛП+, остановлена по лимиту')


def plot_ratio(rows):
    fig, axes = panels(6.2)
    stops = []
    for ax, p in zip(axes, GNP_DENSITIES):
        ax.axhline(1.0, color='#9a9a96', linewidth=0.6, zorder=1)
        for key, label, color, marker, ls in SERIES:
            ax.plot(GNP_SIZES, nan(series(rows, p, lambda r: r.get('ratio_' + key))), **style(color, marker, ls))
        stops.append(stopped(ax, rows, p, lambda r: r.get('ratio_lp_plus')))
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ',')))
    axes[0].set_ylabel('оценка / значение PBILS')
    legend(fig, [s for s in stops if s][:1])
    return fig


def plot_time(rows):
    fig, axes = panels(6.2)
    stops = []
    for ax, p in zip(axes, GNP_DENSITIES):
        for key, label, color, marker, ls in SERIES:
            t = series(rows, p, lambda r: r.get(key + '_t'))
            ax.plot(GNP_SIZES, nan([None if v is None else max(v, TIME_FLOOR) for v in t]), **style(color, marker, ls))
        stops.append(stopped(ax, rows, p, lambda r: max(r['lp_plus_t'], TIME_FLOOR)))
        ax.set_yscale('log')
        ax.set_ylim(TIME_FLOOR / 1.6, 1e4)  # подбор z на G(10 000; 0,1) — до 3800 с
    axes[0].set_ylabel('время, с')
    legend(fig, [s for s in stops if s][:1])
    return fig


def main():
    rows = aggregate(collect())
    setup()
    os.makedirs(FIGURES, exist_ok=True)
    for name, make in (('bounds_gnp', plot_ratio), ('bounds_time', plot_time)):
        fig = make(rows)
        out = os.path.join(FIGURES, name + '.pdf')
        fig.savefig(out)
        plt.close(fig)
        print(out)


if __name__ == '__main__':
    main()
