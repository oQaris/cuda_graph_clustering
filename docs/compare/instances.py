# Наборы графов для сравнения PBILS с нижними оценками и приближёнными алгоритмами N≤k и N¹ₖ.
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GNP_DIR = os.path.join(ROOT, 'data', 'compare', 'gnp')
REAL_DIR = os.path.join(ROOT, 'data', 'real', 'graphs')
# COMPARE_SET=replicas: вместо основной выборки — повторные графы (replica_instances), результаты в своей папке
COMPARE_SET = os.environ.get('COMPARE_SET', 'main')
RESULTS = os.environ.get('COMPARE_RESULTS', os.path.join(ROOT, 'docs', 'data', 'compare',
                                                         *(('replicas',) if COMPARE_SET == 'replicas' else ())))

GNP_SIZES = (20, 30, 40, 100, 200, 500, 1000, 2000, 5000, 10000)
GNP_DENSITIES = (0.1, 0.3, 0.5)
GNP_KS = (2, 3, 4, 5)
GNP_SEED = 1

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


def gnp_name(n, p):
    return f'gnp_n{n}_p{p}'


def planted_name(n, c, q):
    return f'planted_n{n}_c{c}_q{q}'


# Повторные графы: в режимах, выбранных до запуска, ещё по одному графу на каждый seed из REPLICA_SEEDS (в основной
# выборке seed 1). Режим G(n, p) — (n, p, k), режим зашумлённого кластерного графа — (n, c, q), k = c.
REPLICA_DIR = os.path.join(ROOT, 'data', 'compare', 'replicas')
REPLICA_SEEDS = tuple(range(2, 12))
REPLICA_GNP = ((200, 0.3, 5), (200, 0.5, 2))
REPLICA_PLANTED = ((1000, 3, 0.4), (1000, 5, 0.4))


def replica_instances():
    out = []
    for n, p, k in REPLICA_GNP:
        for seed in REPLICA_SEEDS:
            name = f'{gnp_name(n, p)}_k{k}_s{seed}'
            out.append({'name': name, 'family': f'rep_gnp_p{p}', 'path': os.path.join(REPLICA_DIR, name + '.txt'),
                        'flag': '--graph', 'ks': (k,), 'n': n, 'p': p, 'seed': seed, 'replica': True})
    for n, c, q in REPLICA_PLANTED:
        for seed in REPLICA_SEEDS:
            name = f'{planted_name(n, c, q)}_s{seed}'
            out.append({'name': name, 'family': f'rep_planted_c{c}_q{q}',
                        'path': os.path.join(REPLICA_DIR, name + '.txt'), 'flag': '--graph', 'ks': (c,), 'n': n,
                        'c': c, 'q': q, 'seed': seed, 'replica': True})
    return out


def instances():
    # (имя, семейство, путь, флаг загрузки, ks, параметры для подписи); порядок — по возрастанию размера.
    if COMPARE_SET == 'replicas':
        return replica_instances()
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
    for c in PLANTED_CLUSTERS:
        for q in PLANTED_NOISE:
            for n in PLANTED_SIZES:
                out.append({'name': planted_name(n, c, q), 'family': f'planted_c{c}_q{q}',
                            'path': os.path.join(PLANTED_DIR, planted_name(n, c, q) + '.txt'), 'flag': '--graph',
                            'ks': (c,), 'n': n, 'c': c, 'q': q})
    return out
