# Наборы графов для сравнения PBILS с нижними оценками и приближёнными алгоритмами N≤k и N¹ₖ.
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GNP_DIR = os.path.join(ROOT, 'data', 'compare', 'gnp')
REAL_DIR = os.path.join(ROOT, 'data', 'real', 'graphs')
RESULTS = os.environ.get('COMPARE_RESULTS', os.path.join(ROOT, 'docs', 'data', 'compare'))

GNP_SIZES = (20, 30, 40, 100, 200, 500, 1000, 2000, 5000, 10000)
GNP_DENSITIES = (0.1, 0.3, 0.5)
GNP_KS = (2, 3, 4, 5)
GNP_SEED = 1

EXACT_MAX_N = 40   # точный OPT перебором с отсечениями (docs/theory/gc_bnb.cpp)
LP_MAX_N = 120     # ЛП-релаксация: на G(100; 0,1) при k = 2 не сходится за 300 с
NARROW_MAX_N = 32767  # больше — широкий путь PBILS, быстрые ядра только при k = 2 и 3

# Реальные графы (имя файла в data/real/graphs) по группам; k — общий для группы.
REAL_GROUPS = {
    'small': (('karate', 'dolphins', 'polbooks', 'football', 'sp_primary_school', 'polblogs'), (2, 3, 5)),
    'medium': (('cora', 'citeseer', 'twitch_ru', 'runet_as', 'lastfm_asia', 'gtfs_spb', 'osm_omsk', 'tolokers',
                'gtfs_moscow', 'pubmed'), (2, 3, 5)),
    'large': (('osm_spb', 'osm_moscow', 'questions', 'artnet', 'city_roads_m', 'city_roads_l', 'city_reviews',
               'ogbn_arxiv', 'wiki_talk_ru', 'osm_moscow_service', 'ruwiki_clickstream'), (2, 3)),
}


def gnp_name(n, p):
    return f'gnp_n{n}_p{p}'


def instances():
    # (имя, семейство, путь, флаг загрузки, ks, параметры для подписи); порядок — по возрастанию размера.
    out = []
    for p in GNP_DENSITIES:
        for n in GNP_SIZES:
            path = os.path.join(GNP_DIR, gnp_name(n, p) + '.txt')
            out.append({'name': gnp_name(n, p), 'family': f'gnp_p{p}', 'path': path, 'flag': '--graph',
                        'ks': GNP_KS, 'n': n, 'p': p})
    for group, (names, ks) in REAL_GROUPS.items():
        for name in names:
            out.append({'name': name, 'family': 'real', 'group': group,
                        'path': os.path.join(REAL_DIR, name + '.edges'), 'flag': '--edges', 'ks': ks})
    return out
