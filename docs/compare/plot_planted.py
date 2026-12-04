# Рисунок для статьи: (f − L)/L в процентах по q на зашумлённых кластерных графах из tables_planted.FIG_N вершин, по
# панели на c = k; ось y логарифмическая, так как значения PBILS, CSW и A3 совпадают с f_pl и отличаются от L мало по
# сравнению с N¹ₖ. Точка — среднее по графам набора параметров; она есть, если алгоритм уложился в лимит на всех
# графах набора.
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
# стили: уровень f_pl, PBILS, CSW или A3, N¹ₖ (цвета — категориальная палитра plot_time.py)
FPL = dict(color='#9a9a96', linewidth=0.8, linestyle='-', zorder=1)
PBILS = dict(color='#2a78d6', marker='o', markersize=6, markerfacecolor='white', markeredgewidth=1.0,
             linestyle='none', zorder=3)
LS = dict(color='#1baf7a', marker='D', markersize=2.6, linestyle='none', zorder=4)
IIN = dict(color='#eb6834', marker='s', markersize=3.5, linewidth=1.1, linestyle='--', zorder=2)


def gap(r, f):
    # (f − L)/L в процентах; при f = L (оптимум доказан) значение 0 рисуется на нижней границе логарифмической оси
    if f is None:
        return None
    assert f >= r['lb'], (r['instance'], f, r['lb'])
    return 100 * (f - r['lb']) / r['lb']


def series(r, ls):
    # значения (f − L)/L всех рисуемых величин графа: f_pl, N¹ₖ, PBILS, CSW или A3
    out = [gap(r, r['f_pl']), gap(r, r.get('pbils_f'))]
    if r.get('iin_status') == 'ok':
        out.append(gap(r, r['iin_f']))
    if ls and r.get(ls + '_status') == 'ok':
        out.append(gap(r, r[ls + '_f']))
    return [y for y in out if y is not None]


def mean(rs, value):
    # среднее по графам набора; None, если величины нет хотя бы на одном графе
    ys = [value(r) for r in rs]
    return None if None in ys else sum(ys) / len(ys)


def plot(rows, n=tables_planted.FIG_N):
    sel = [r for r in tables_planted.planted_rows(rows) if r['n'] == n]
    assert all(tables_planted.lb_final(r) and r.get('f_pl') is not None for r in sel)
    fig, axes = plt.subplots(1, len(instances.PLANTED_CLUSTERS), figsize=(16 / 2.54, 6.2 / 2.54), sharey=True)
    values = [y for r in sel for y in series(r, tables.LS_ALGO.get(r['c'])) if y > 0]
    floor = 10 ** math.floor(math.log10(min(values))) / 1.6 if values else 1e-3  # нижняя граница оси и место нулей
    for ax, c in zip(axes, instances.PLANTED_CLUSTERS):
        by_q = {}
        for r in sel:
            if r['c'] == c:
                by_q.setdefault(r['q'], []).append(r)
        ls = tables.LS_ALGO.get(c)

        def draw(value, style):
            # по точке на каждое q; NaN — нет точки, линия рвётся; 0 — на нижней границе
            ys = [mean(by_q[q], value) if q in by_q else None for q in instances.PLANTED_NOISE]
            ax.plot(instances.PLANTED_NOISE, [math.nan if y is None else max(y, floor) for y in ys], clip_on=False,
                    **style)

        draw(lambda r: gap(r, r['f_pl']), FPL)
        draw(lambda r: gap(r, r['iin_f']) if r.get('iin_status') == 'ok' else None, IIN)
        draw(lambda r: gap(r, r.get('pbils_f')), PBILS)
        if ls:
            draw(lambda r: gap(r, r[ls + '_f']) if r.get(ls + '_status') == 'ok' else None, LS)
        missing = [q for q in instances.PLANTED_NOISE if q not in by_q]
        if missing:
            print(f'рис. planted, c = {c}: L ещё не досчитана при q = {missing}', file=sys.stderr)
        ax.set_title(f'$c = {c}$', fontsize=8)
        ax.set_xlabel('$q$')
        ax.set_xlim(0, 0.43)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{round(v, 2):g}'.replace('.', ',')))
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')))
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    if values:  # ось от декады ниже наименьшего положительного значения до удвоенного наибольшего
        axes[0].set_ylim(floor, 2 * max(values))
    axes[0].set_ylabel('$(f-L)/L$, %')
    handles = [Line2D([], [], label='$f_{\\mathrm{pl}}$', **FPL), Line2D([], [], label='PBILS', **PBILS),
               Line2D([], [], label='CSW ($c=2$), A3 ($c=3$)', **LS),
               Line2D([], [], label='$\\mathrm{N}^1_k$', **IIN)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0),
               handlelength=2.6, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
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
