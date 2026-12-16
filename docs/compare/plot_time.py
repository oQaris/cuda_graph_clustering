# Рисунок для статьи: отношение среднего времени счёта лучшего при данном k приближённого алгоритма (CSW при k = 2, A3
# при k = 3, N¹ₖ при k = 4, 5, все на GPU; tables.APX) к среднему времени PBILS на G(n, p) в зависимости от n, по панели
# на p. Серия — k, у неё свои цвет и тип линии (рисунок читается и в ч/б). Средние — по графам набора параметров
# (tables.aggregate); отношение средних, а не среднее отношений. Тонкая линия — отношение 1, выше неё PBILS быстрее.
# Здесь же палитра, типы линий и обозначения, общие для рисунков статьи. Язык подписей и каталог статьи — как в
# tables.py (--lang).
#   python docs/compare/plot_time.py [--lang en]
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import tables  # noqa: E402
from instances import GNP_DENSITIES, GNP_KS  # noqa: E402

NAME = 'time_gnp.pdf'
COLORS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100')  # категориальная палитра, порядок слотов фиксирован
# тип линии к слоту палитры: сплошная, штриховая, штрихпунктирная, пунктирная; периоды разные, чтобы совпадающие
# участки двух серий не сливались
DASHES = ('-', (0, (5, 2)), (0, (7, 1.5, 1.5, 1.5)), (0, (1, 1.3)))
ALGOS = {2: 'CSW', 3: 'A3', 4: '$\\mathrm{N}^1_4$', 5: '$\\mathrm{N}^1_5$'}  # лучший приближённый алгоритм при k
# Обозначения в подписях: в русской статье k — число кластеров, p — вероятность ребра G(n, p), q — шум зашумлённых
# кластерных графов; в английской — p, q и ε
SYMBOLS = {'ru': {'clusters': 'k', 'density': 'p', 'noise': 'q'},
           'en': {'clusters': 'p', 'density': 'q', 'noise': '\\varepsilon'}}
MIN_N = 100
TEXT = {'ru': {'ratio': 'отношение времени'}, 'en': {'ratio': 'time ratio'}}  # подпись оси y


def symbol(name):
    return SYMBOLS[tables.LANG][name]


def equals(name, value):
    # «$p = 0,1$» в обозначениях и с десятичным разделителем языка
    return tables.decimal(f'${symbol(name)} = {value}$')


def label(k):
    # подпись серии k: «$k = 2$, CSW»
    return f'{equals("clusters", k)}, {ALGOS[k]}'


def setup():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
                         'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6, 'pdf.fonttype': 42})  # TrueType вместо Type 3


def plot(rows, bands=None):
    # bands — tables.time_ratio_bands: 95-процентные интервалы отношений (английская статья, повторные запуски)
    bands = bands or {}
    rows = [r for r in rows.values() if r['family'].startswith('gnp')]
    fig, axes = plt.subplots(1, len(GNP_DENSITIES), figsize=(16 / 2.54, 5.4 / 2.54), sharey=True)
    for ax, p in zip(axes, GNP_DENSITIES):
        ax.axhline(1.0, color='#9a9a96', linewidth=0.6, zorder=1)
        for i, k in enumerate(GNP_KS):
            sel = sorted((r for r in rows if r['p'] == p and r['k'] == k and r['n'] >= MIN_N), key=lambda r: r['n'])
            pts = [(r['n'], r['apx_t'] / r['pbils_t']) for r in sel if r.get('apx_t') and r.get('pbils_t')]
            if pts:
                ax.plot(*zip(*pts), color=COLORS[i], linestyle=DASHES[i], linewidth=1.2)
            band = [(r['n'],) + bands[(r['instance'], k)][:3] for r in sel if (r['instance'], k) in bands]
            if band:
                for n, v, _, _ in band:
                    x = dict(pts)[n]
                    assert abs(v - x) <= 1e-9 * x, (n, v, x)
                ns, _, lo, hi = zip(*band)
                ax.fill_between(ns, lo, hi, color=COLORS[i], alpha=0.18, linewidth=0, zorder=0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(equals('density', p), fontsize=8)
        ax.set_xlabel('$n$')
        ax.grid(True, which='major', color='#e4e4e0', linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(TEXT[tables.LANG]['ratio'])
    handles = [Line2D([], [], color=COLORS[i], linestyle=DASHES[i], linewidth=1.2, label=label(k))
               for i, k in enumerate(GNP_KS)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0),
               handlelength=3, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def main():
    tables.lang_from_args()
    raw = tables.collect()
    rows = tables.aggregate(raw)
    setup()
    fig = plot(rows, tables.time_ratio_bands(raw) if tables.REPEAT_ACTIVE else None)
    out = os.path.join(tables.article_dir('figures'), NAME)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    main()
