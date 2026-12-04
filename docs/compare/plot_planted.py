# Рисунок для статьи: на сколько процентов значение f_pl посаженного разбиения больше нижних оценок на зашумлённых
# кластерных графах, по панели на c = k. PBILS на всех графах с n ≥ 1000 находит решение со значением f_pl
# (tables_planted проверяет), поэтому кривая — гарантированная погрешность решения PBILS, которую даёт оценка. Оценки:
# через матрицу знаков с подобранным сдвигом z, она же при z = 0 и упаковка цепей; сплошная линия — n = 1000,
# штриховая — n = 5000. Точка — среднее по графам набора параметров; ноль (оценка равна f_pl) — на нижней границе оси.
#   python docs/compare/plot_planted.py
import math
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

OUT = os.path.join(instances.ROOT, 'docs', 'compare', 'article', 'figures', 'planted.pdf')
SIZES = (1000, 5000)
# оценка, подпись, цвет (категориальная палитра plot_time.py), маркер
BOUNDS = (('spec', 'матрица знаков', '#2a78d6', 'o'),
          # цвет и маркер не из plot_bounds.SERIES: там зелёный ▲ — ЛП+
          ('spec0', 'матрица знаков, $z=0$', '#8fb8e8', 's'),
          ('p3', 'упаковка цепей', '#eda100', 'v'))
LINES = {1000: '-', 5000: '--'}
FLOOR = 0.01  # %, нижняя граница оси и место нулей


def gap(r, key):
    # на сколько процентов f_pl больше оценки
    return 100 * (r['f_pl'] - max(r[key], 0)) / r['f_pl']


def plot(rows):
    sel = [r for r in tables_planted.planted_rows(rows) if r['n'] in SIZES]
    assert all(tables_planted.lb_final(r) and r['pbils_fmin'] == r['pbils_fmax'] == r['f_pl'] for r in sel)
    fig, axes = plt.subplots(1, len(instances.PLANTED_CLUSTERS), figsize=(16 / 2.54, 6.8 / 2.54), sharey=True)
    for ax, c in zip(axes, instances.PLANTED_CLUSTERS):
        for n in SIZES:
            for key, _, color, marker in BOUNDS:
                ys = []
                for q in instances.PLANTED_NOISE:
                    rs = [r for r in sel if r['c'] == c and r['n'] == n and r['q'] == q]
                    ys.append(sum(gap(r, key) for r in rs) / len(rs))
                ax.plot(instances.PLANTED_NOISE, [max(y, FLOOR) for y in ys], color=color, marker=marker,
                        markersize=3.5, linewidth=1.1, linestyle=LINES[n], markerfacecolor='white' if n == 5000 else color,
                        clip_on=False)
        ax.set_title(f'$c = {c}$', fontsize=8)
        ax.set_xlabel('$q$')
        ax.set_xlim(0, 0.43)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{round(v, 2):g}'.replace('.', ',')))
        ax.set_yscale('log')
        ax.set_ylim(FLOOR, 100)
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')))
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('$(f_{\\mathrm{pl}}-\\mathrm{оценка})/f_{\\mathrm{pl}}$, %')
    handles = [Line2D([], [], color=color, marker=marker, markersize=3.5, linewidth=1.1, label=label)
               for _, label, color, marker in BOUNDS]
    # n = 5000 — штриховая линия и полые маркеры
    handles += [Line2D([], [], color='#555555', linestyle=LINES[n], linewidth=1.1, marker='o', markersize=3.5,
                       markerfacecolor='white' if n == 5000 else '#555555', label=f'$n={n}$') for n in SIZES]
    # matplotlib заполняет легенду по столбцам: переставить так, чтобы первая строка — оценки, вторая — n
    grid = [handles[i:i + 3] for i in range(0, len(handles), 3)]
    handles = [row[c] for c in range(3) for row in grid if c < len(row)]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0),
               handlelength=2.6, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    return fig


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    rows = tables.collect()
    plot_bounds.setup()
    fig = plot(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    plt.close(fig)
    print(OUT)


if __name__ == '__main__':
    main()
