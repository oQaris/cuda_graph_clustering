# Наборы графов для сравнения PBILS с нижними оценками и приближёнными алгоритмами N¹ₖ, CSW, A1–A3.
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GNP_DIR = os.path.join(ROOT, 'data', 'compare', 'gnp')
REAL_DIR = os.path.join(ROOT, 'data', 'real', 'graphs')
RESULTS = os.environ.get('COMPARE_RESULTS', os.path.join(ROOT, 'docs', 'data', 'compare'))

GNP_SIZES = (20, 30, 40, 100, 200, 500, 1000, 2000, 5000, 10000)
GNP_DENSITIES = (0.1, 0.3, 0.5)
GNP_KS = (2, 3, 4, 5)
# На каждый набор параметров случайного и зашумлённого кластерного графа — по графу на каждое начальное состояние
# генератора. Граф с seed 1 носит имя без суффикса (первые замеры шли на нём одном), остальные — с суффиксом _s<seed>.
SEEDS = (1, 2, 3, 4, 5)

EXACT_MAX_N = 40   # точный OPT перебором с отсечениями (docs/theory/gc_bnb.cpp)
LP_MAX_N = 120     # ЛП-релаксация: на G(200; 0,3) при k = 2 одна ЛП решается 50–90 с, за 300 с не сходится
NARROW_MAX_N = 32767  # больше — широкий путь PBILS, быстрые ядра только при k = 2 и 3

# Реальные графы (имя файла в data/real/graphs) по группам; k — общий для группы.
REAL_GROUPS = {
    'small': (('karate', 'dolphins', 'polbooks', 'football', 'sp_primary_school', 'polblogs'), (2, 3, 5)),
    'medium': (('cora', 'citeseer', 'twitch_ru', 'runet_as', 'lastfm_asia', 'gtfs_spb', 'osm_omsk', 'tolokers',
                'gtfs_moscow', 'pubmed'), (2, 3, 5)),
    'large': (('osm_spb', 'osm_moscow', 'questions', 'artnet', 'city_roads_m', 'city_roads_l', 'city_reviews',
               'ogbn_arxiv', 'wiki_talk_ru', 'osm_moscow_service', 'ruwiki_clickstream'), (2, 3)),
}


# Зашумлённые кластерные графы (docs/compare/planted.py): c посаженных кластеров, каждая пара меняется с
# вероятностью q; k = c. Семейство — своё у каждой пары (c, q), чтобы остановка по лимиту на одном ряду не
# снимала запуски на других.
PLANTED_DIR = os.path.join(ROOT, 'data', 'compare', 'planted')
PLANTED_SIZES = (40, 1000, 5000)
PLANTED_CLUSTERS = (2, 3, 5)
PLANTED_NOISE = (0.05, 0.1, 0.2, 0.3, 0.4)


def suffix(seed):
    return '' if seed == 1 else f'_s{seed}'


def gnp_name(n, p, seed=1):
    return f'gnp_n{n}_p{p}{suffix(seed)}'


def planted_name(n, c, q, seed=1):
    return f'planted_n{n}_c{c}_q{q}{suffix(seed)}'


def instances():
    # (имя, семейство, путь, флаг загрузки, ks, параметры для подписи); порядок — по возрастанию размера, графы с
    # одинаковыми параметрами подряд. Семейство не зависит от seed: остановка по лимиту общая для всех графов ряда.
    out = []
    for p in GNP_DENSITIES:
        for n in GNP_SIZES:
            for seed in SEEDS:
                name = gnp_name(n, p, seed)
                out.append({'name': name, 'family': f'gnp_p{p}', 'path': os.path.join(GNP_DIR, name + '.txt'),
                            'flag': '--graph', 'ks': GNP_KS, 'n': n, 'p': p, 'seed': seed})
    for group, (names, ks) in REAL_GROUPS.items():
        for name in names:
            out.append({'name': name, 'family': 'real', 'group': group,
                        'path': os.path.join(REAL_DIR, name + '.edges'), 'flag': '--edges', 'ks': ks})
    for c in PLANTED_CLUSTERS:
        for q in PLANTED_NOISE:
            for n in PLANTED_SIZES:
                for seed in SEEDS:
                    name = planted_name(n, c, q, seed)
                    out.append({'name': name, 'family': f'planted_c{c}_q{q}',
                                'path': os.path.join(PLANTED_DIR, name + '.txt'), 'flag': '--graph', 'ks': (c,),
                                'n': n, 'c': c, 'q': q, 'seed': seed})
    return out
