# Строит из скачанного (download.sh) простые неориентированные графы без петель для cc_gpu --edges:
#   data/real/graphs/<граф>.edges              ребро один раз, вершина без рёбер — петлёй, чтобы не выпала из рангов
#   data/real/graphs/<граф>.<разметка>.labels.npy  группы вершин в том же порядке, что у --edges
#   data/real/graphs/<граф>.adj.npz            матрица смежности (scipy) для проверки f и сравнения с разметкой
#   data/real/graphs/graphs.json               n, m, плотность, объём битовой матрицы, число групп, доля близнецов,
#                                              компоненты связности и наибольшая из них
# Запуск: python docs/real_graphs/prepare.py [граф ...]; без аргументов — все графы.
import csv
import gzip
import io
import json
import os
import sys
import tarfile
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = os.path.join(ROOT, 'data', 'real', 'raw')
OUT = os.path.join(ROOT, 'data', 'real', 'graphs')


# Каждый источник возвращает (рёбра по номерам, {разметка: pd.Series по номеру}, число вершин или None). При None
# вершины — номера, встреченные в рёбрах, по возрастанию: так нумерует и Graph::LoadEdgeList.
def netzschleuder(name, labels=None, from_edges=False, order=None):
    """labels — {столбец nodes.csv: имя разметки}; from_edges — вершины только из рёбер, как у snap_text;
    order — столбец, по строке которого перенумеровываются вершины."""
    z = zipfile.ZipFile(os.path.join(RAW, name + '.csv.zip'))
    header = [c.strip() for c in z.open('nodes.csv').readline().decode('utf-8').lstrip('#').split(',')]
    columns = list(labels or {}) + ([order] if order else [])
    nodes = pd.read_csv(z.open('nodes.csv'), skiprows=1, header=None, names=header, usecols=['index'] + columns,
                        dtype=str, keep_default_na=False)  # столбцы признаков с массивами не разбираются
    edges = pd.read_csv(z.open('edges.csv'), comment='#', header=None, usecols=[0, 1]).to_numpy()
    if order:
        edges = np.argsort(np.argsort(nodes[order].to_numpy()))[edges]
    return edges, {key: nodes[column] for column, key in (labels or {}).items()}, None if from_edges else len(nodes)


def snap_email():
    edges = np.loadtxt(gzip.open(os.path.join(RAW, 'email-Eu-core.txt.gz')), dtype=np.int64)
    dep = np.loadtxt(gzip.open(os.path.join(RAW, 'email-Eu-core-department-labels.txt.gz')), dtype=np.int64)
    return edges, {'department': pd.Series(dep[:, 1], index=dep[:, 0])}, len(dep)


def musae(archive, prefix, column, key):
    z = zipfile.ZipFile(os.path.join(RAW, archive))
    edges = pd.read_csv(io.BytesIO(z.read(prefix + '_edges.csv'))).to_numpy()
    target = pd.read_csv(io.BytesIO(z.read(prefix + '_target.csv'))).set_index('id')
    return edges, {key: target[column]}, len(target)


def gnn_benchmark(name):
    d = np.load(os.path.join(RAW, name + '.npz'), allow_pickle=True)
    a = sp.csr_matrix((d['adj_data'], d['adj_indices'], d['adj_indptr']), shape=d['adj_shape']).tocoo()
    return np.stack([a.row, a.col], 1), {'class': pd.Series(d['labels'])}, int(d['adj_shape'][0])


def snap_text(file):
    edges = pd.read_csv(os.path.join(RAW, file), sep=r'\s+', comment='#', header=None, usecols=[0, 1], dtype=np.int64)
    return edges.to_numpy(), {}, None


def twitch_gamers():
    z = zipfile.ZipFile(os.path.join(RAW, 'twitch_gamers.zip'))
    edges = pd.read_csv(io.BytesIO(z.read(next(f for f in z.namelist() if f.endswith('edges.csv'))))).to_numpy()
    features = pd.read_csv(io.BytesIO(z.read(next(f for f in z.namelist() if f.endswith('features.csv')))))
    features = features.set_index('numeric_id')
    return edges, {key: features[key] for key in ('language', 'mature', 'affiliate')}, None


def ogbn_arxiv():
    z = zipfile.ZipFile(os.path.join(RAW, 'arxiv.zip'))
    edges = pd.read_csv(io.BytesIO(gzip.decompress(z.read('arxiv/raw/edge.csv.gz'))), header=None).to_numpy()
    subject = pd.read_csv(io.BytesIO(gzip.decompress(z.read('arxiv/raw/node-label.csv.gz'))), header=None)[0]
    return edges, {'subject': subject}, None


def reddit():
    z = zipfile.ZipFile(os.path.join(RAW, 'reddit.zip'))
    g = np.load(io.BytesIO(z.read('reddit_graph.npz')))
    data = np.load(io.BytesIO(z.read('reddit_data.npz')))
    return np.stack([g['row'], g['col']], 1), {'subreddit': pd.Series(data['label'])}, None


def gplus():  # номера — 21-значные id Google+, в 64 бита не помещаются: перенумеровываем по строкам
    e = pd.read_csv(os.path.join(RAW, 'gplus_combined.txt.gz'), sep=' ', header=None, dtype=str)
    codes, _ = pd.factorize(pd.concat([e[0], e[1]]), sort=True)
    return np.stack([codes[:len(e)], codes[len(e):]], 1), {}, None


def authors(name, labels, index='id'):
    """Рёбра и разметка двумя файлами из репозитория авторов (MUSAE, FEATHER); labels — {столбец: имя разметки}."""
    edges = pd.read_csv(os.path.join(RAW, name + '_edges.csv')).to_numpy()
    target = pd.read_csv(os.path.join(RAW, name + '_target.csv')).set_index(index)
    return edges, {key: target[column] for column, key in labels.items()}, len(target)


def konect(name):  # номера с 1 в порядке появления вершин в списке рёбер источника
    t = tarfile.open(os.path.join(RAW, name + '.tar.bz2'))
    edges = pd.read_csv(t.extractfile(f'{name}/out.{name}'), sep=r'\s+', comment='%', header=None, usecols=[0, 1],
                        dtype=np.int64)
    return edges.to_numpy(), {}, None


def heterophilous(name):  # Platonov et al., 2023: каждое ребро записано один раз
    d = np.load(os.path.join(RAW, f'heterophilous_{name}.npz'))
    return d['edges'], {}, len(d['node_labels'])


def graphland(name):  # GraphLand: ребро неориентированного графа записано в обе стороны; вершин столько, сколько целей
    z = zipfile.ZipFile(os.path.join(RAW, name + '.zip'))
    edges = pd.read_csv(z.open(f'{name}/edgelist.csv'), dtype=np.int64).to_numpy()
    return edges, {}, len(pd.read_csv(z.open(f'{name}/targets.csv')))


def gtfs(archive, label=None):
    """Остановки, ребро — две остановки подряд в каком-либо рейсе; вершины — остановки, через которые идут рейсы."""
    z = zipfile.ZipFile(os.path.join(RAW, archive))
    times = pd.read_csv(z.open('stop_times.txt'), usecols=['trip_id', 'stop_id', 'stop_sequence'],
                        dtype={'trip_id': str, 'stop_id': np.int64}).sort_values(['trip_id', 'stop_sequence'])
    trip, stop = times['trip_id'].to_numpy(), times['stop_id'].to_numpy()
    same = trip[1:] == trip[:-1]
    stops = pd.read_csv(z.open('stops.txt'), dtype={'stop_id': np.int64}).set_index('stop_id')
    return np.stack([stop[:-1][same], stop[1:][same]], 1), {label: stops[label]} if label else {}, None


def runet_as():
    """Автономные системы из AS-отношений CAIDA, у которых организация-владелец зарегистрирована в России."""
    rel = pd.read_csv(os.path.join(RAW, '20261001.as-rel.txt.bz2'), sep='|', comment='#', header=None, usecols=[0, 1])
    rows = {'aut': [], 'org_id': []}  # в файле две таблицы, каждой предшествует строка «# format:<первое поле>|...»
    for line in gzip.open(os.path.join(RAW, '20261001.as-org2info.txt.gz'), 'rt', encoding='utf-8'):
        if line.startswith('# format:'):
            table = rows[line[9:].split('|')[0]]
        elif not line.startswith('#'):
            table.append(line.rstrip('\n').split('|'))
    owner = {r[0]: r[-3] for r in rows['aut']}  # поля отсчитаны с конца: в названии может встретиться «|»
    russian = {r[0] for r in rows['org_id'] if r[-2] == 'RU'}
    ids = np.array(sorted(a for a in np.unique(rel.to_numpy()) if owner.get(str(a)) in russian))
    edges = rel.to_numpy()
    edges = edges[np.isin(edges[:, 0], ids) & np.isin(edges[:, 1], ids)]
    return np.searchsorted(ids, edges), {}, len(ids)


def clickstream(file):  # переходы по ссылкам между статьями; названия перенумерованы по строкам, как у gplus
    d = pd.read_csv(os.path.join(RAW, file), sep='\t', header=None, usecols=[0, 1, 2], dtype=str,
                    quoting=csv.QUOTE_NONE, keep_default_na=False)
    d = d[d[2] == 'link']
    codes, _ = pd.factorize(pd.concat([d[0], d[1]]), sort=True)
    return np.stack([codes[:len(d)], codes[len(d):]], 1), {}, None


SOURCES = {
    # малые и средние, с разметкой групп
    'karate': lambda: netzschleuder('karate', {'groups': 'club'}),
    'dolphins': lambda: netzschleuder('dolphins'),
    'football': lambda: netzschleuder('football', {'value': 'conference'}),
    'polbooks': lambda: netzschleuder('polbooks', {'value': 'leaning'}),
    'polblogs': lambda: netzschleuder('polblogs', {'value': 'leaning'}),  # берётся наибольшая компонента, см. LCC
    'email-Eu-core': snap_email,  # зеркала нет
    'sp_primary_school': lambda: netzschleuder('sp_primary_school', {'class': 'class'}),
    'sp_high_school': lambda: netzschleuder('sp_high_school', {'class': 'class'}),
    'cora': lambda: gnn_benchmark('cora'),
    'citeseer': lambda: gnn_benchmark('citeseer'),
    'amazon_photo': lambda: gnn_benchmark('amazon_electronics_photo'),
    # 'lastfm_asia': lambda: musae('lastfm_asia.zip', 'lasftm_asia/lastfm_asia', 'target', 'country'),  # SNAP
    'lastfm_asia': lambda: authors('lastfm_asia', {'target': 'country'}),
    'amazon_computers': lambda: gnn_benchmark('amazon_electronics_computers'),
    'coauthor_cs': lambda: gnn_benchmark('ms_academic_cs'),
    'pubmed': lambda: gnn_benchmark('pubmed'),
    'cora_full': lambda: gnn_benchmark('cora_full'),
    # 'deezer_europe': lambda: musae('deezer_europe.zip', 'deezer_europe/deezer_europe', 'target', 'gender'),  # SNAP
    'deezer_europe': lambda: authors('deezer_europe', {'target': 'gender'}),
    'coauthor_physics': lambda: gnn_benchmark('ms_academic_phy'),
    # 'github': lambda: musae('git_web_ml.zip', 'git_web_ml/musae_git', 'ml_target', 'developer'),  # SNAP
    'github': lambda: authors('github', {'ml_target': 'developer'}),
    # больше 100 тысяч вершин; закомментированы прежние источники со SNAP и OGB, вместо них зеркала
    # 'gplus': gplus,
    'gplus': lambda: netzschleuder('gplus', order='name'),  # порядок вершин тот же, что у gplus()
    # 'twitch_gamers': twitch_gamers,
    'twitch_gamers': lambda: netzschleuder('twitch_gamers', {k: k for k in ('language', 'mature', 'affiliate')}),
    # 'ogbn_arxiv': ogbn_arxiv,
    'ogbn_arxiv': lambda: netzschleuder('ogbn_arxiv', {'subject': 'subject'}),
    # 'loc_gowalla': lambda: snap_text('loc-gowalla_edges.txt.gz'),
    'loc_gowalla': lambda: netzschleuder('loc_gowalla'),
    'reddit': reddit,
    # 'amazon0302': lambda: snap_text('amazon0302.txt.gz'),
    'amazon0302': lambda: netzschleuder('amazon0302'),
    # 'email_euall': lambda: snap_text('email-EuAll.txt.gz'),
    'email_euall': lambda: netzschleuder('email_euall'),
    # 'web_stanford': lambda: snap_text('web-Stanford.txt.gz'),
    'web_stanford': lambda: netzschleuder('web_stanford', from_edges=True),  # в nodes.csv лишняя вершина 0
    # 'com_dblp': lambda: snap_text('com-dblp.ungraph.txt.gz'),
    'com_dblp': lambda: konect('com-dblp'),  # тот же граф, вершины перенумерованы
    # российские системы
    'twitch_ru': lambda: authors('twitch_ru', {'mature': 'mature', 'partner': 'partner'}, 'new_id'),
    'runet_as': runet_as,
    'gtfs_spb': lambda: gtfs('gtfs_spb.zip', 'transport_type'),
    'gtfs_moscow': lambda: gtfs('gtfs_moscow.zip'),
    'wiki_talk_ru': lambda: netzschleuder('wiki_talk_ru'),  # берётся k-ядро, см. CORE
    'ruwiki_clickstream': lambda: clickstream('clickstream-ruwiki-2026-09.tsv.gz'),
    'osm_omsk': lambda: snap_text('osm_omsk.txt.gz'),  # дороги из OpenStreetMap, см. osm_roads.py
    'osm_spb': lambda: snap_text('osm_spb.txt.gz'),
    'osm_moscow': lambda: snap_text('osm_moscow.txt.gz'),
    'osm_moscow_service': lambda: snap_text('osm_moscow_service.txt.gz'),
    # графы Яндекса
    'tolokers': lambda: heterophilous('tolokers'),  # tolokers-2 из GraphLand — тот же граф
    'questions': lambda: heterophilous('questions'),
    'city_roads_m': lambda: graphland('city-roads-M'),
    'city_roads_l': lambda: graphland('city-roads-L'),
    'city_reviews': lambda: graphland('city-reviews'),
    'artnet': lambda: graphland('artnet-exp'),  # по статье, у artnet-views тот же граф
}
LCC = {'polblogs'}  # как в литературе: 1222 блога наибольшей компоненты из 1490
CORE = {'wiki_talk_ru': 2, 'ruwiki_clickstream': 3}  # целиком не помещаются в 16 ГБ: наименьшее k, при котором влезает


def adjacency(edges, n):
    e = edges[edges[:, 0] != edges[:, 1]]
    # bool: повторы сливаются через «или»; в int8 пара из 128+ повторов давала переполнение и пропадала
    a = sp.coo_matrix((np.ones(len(e), dtype=bool), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return (a + a.T).astype(np.int8).tocsr()


def core(a, k):
    """Вершины k-ядра: пока есть вершины со степенью меньше k в оставшемся подграфе, они снимаются."""
    keep = np.ones(a.shape[0], dtype=bool)
    while True:
        low = keep & (a @ keep.astype(np.int32) < k)
        if not low.any():
            return np.flatnonzero(keep)
        keep &= ~low


def twins(a):
    """Истинные близнецы — вершины с одинаковыми замкнутыми окрестностями: доля вершин в классах от двух и больший."""
    closed = (a + sp.eye(a.shape[0], dtype=np.int8, format='csr')).tocsr()
    counts = {}
    for v in range(closed.shape[0]):
        key = hash(closed.indices[closed.indptr[v]:closed.indptr[v + 1]].tobytes())  # индексы строки CSR отсортированы
        counts[key] = counts.get(key, 0) + 1
    sizes = np.array(list(counts.values()))
    return float(sizes[sizes > 1].sum() / closed.shape[0]), int(sizes.max())


def prepare(name):
    edges, labels, n = SOURCES[name]()
    ids = np.arange(n) if n is not None else np.unique(edges)
    a = adjacency(np.searchsorted(ids, edges), len(ids))
    if name in LCC:
        _, component = sp.csgraph.connected_components(a, directed=False)
        keep = np.flatnonzero(component == np.bincount(component).argmax())
        a, ids = a[keep][:, keep].tocsr(), ids[keep]
    if name in CORE:
        keep = core(a, CORE[name])
        a, ids = a[keep][:, keep].tocsr(), ids[keep]
    n, m = a.shape[0], a.nnz // 2
    upper = sp.triu(a, 1).tocoo()
    lonely = np.flatnonzero(np.diff(a.indptr) == 0)
    pairs = np.concatenate([np.stack([upper.row, upper.col], 1), np.stack([lonely, lonely], 1)])
    pd.DataFrame(pairs).to_csv(os.path.join(OUT, name + '.edges'), sep=' ', header=False, index=False)
    sp.save_npz(os.path.join(OUT, name + '.adj.npz'), a)
    twin_share, twin_max = twins(a)
    sizes = np.bincount(sp.csgraph.connected_components(a, directed=False)[1])
    info = dict(n=int(n), m=int(m), density=m / (n * (n - 1) / 2), avg_degree=2 * m / n,
                bits_gib=n * ((n + 31) // 32) * 4 / 2**30, twin_share=round(twin_share, 4), twin_max=twin_max,
                components=len(sizes), largest_component=int(sizes.max()))
    for key, series in labels.items():
        values = series.reindex(ids).to_numpy().astype(str)
        _, groups = np.unique(values, return_inverse=True)
        np.save(os.path.join(OUT, f'{name}.{key}.labels.npy'), groups)
        info[f'groups_{key}'] = int(groups.max() + 1)
    return info


os.makedirs(OUT, exist_ok=True)
summary_path = os.path.join(OUT, 'graphs.json')
summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
for name in sys.argv[1:] or list(SOURCES):
    summary[name] = prepare(name)
    json.dump(summary, open(summary_path, 'w'), indent=1)
    print(name, {k: round(v, 5) if isinstance(v, float) else v for k, v in summary[name].items()}, flush=True)
