# Граф перекрёстков дорожной сети из OpenStreetMap через Overpass API, в data/real/raw:
#   osm_<имя>.json.gz   ответ Overpass (пути с номерами узлов); если он уже есть, запроса нет
#   osm_<имя>.txt.gz    рёбра «узел OSM — узел OSM», дальше их читает prepare.py
# Вершина — узел, общий для двух дорог или встреченный в дорогах дважды, или конец дороги; ребро — участок дороги
# между соседними вершинами. Дороги — пути внутри границы (отношение OSM), отобранные фильтром как в OSMnx.
# Запуск: python -I docs/real_graphs/osm_roads.py <имя> <номер отношения границы> [drive|drive_service]
import collections
import gzip
import json
import os
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = os.path.join(ROOT, 'data', 'real', 'raw')
# Зеркало VK Maps доступно из России, основной сервер — запасной; оба часто перегружены, отсюда повторы.
ENDPOINTS = ['https://maps.mail.ru/osm/tools/overpass/api/interpreter', 'https://overpass-api.de/api/interpreter']
RETRIES, FIRST_PAUSE_S, MAX_PAUSE_S = 60, 30, 120
AREA_BASE = 3600000000  # номер области Overpass = номер отношения + эта база

# Фильтры network_type из OSMnx 2.0 (G. Boeing): drive — проезжие дороги без служебных, drive_service — со служебными
# проездами, кроме парковок и закрытых.
EXCLUDED = ('abandoned|bridleway|bus_guideway|construction|corridor|cycleway|elevator|escalator|footway|no|path|'
            'pedestrian|planned|platform|proposed|raceway|razed|steps|track')
FILTERS = {
    'drive': f'["highway"]["area"!~"yes"]["access"!~"private"]["highway"!~"{EXCLUDED}|service"]["motor_vehicle"!~"no"]'
             '["motorcar"!~"no"]["service"!~"alley|driveway|emergency_access|parking|parking_aisle|private"]',
    'drive_service': f'["highway"]["area"!~"yes"]["access"!~"private"]["highway"!~"{EXCLUDED}"]["motor_vehicle"!~"no"]'
                     '["motorcar"!~"no"]["service"!~"emergency_access|parking|parking_aisle|private"]',
}


def fetch(relation, network):
    query = (f'[out:json][timeout:900][maxsize:1000000000];area(id:{AREA_BASE + relation})->.a;'
             f'way{FILTERS[network]}(area.a);out skel qt;')
    data = urllib.parse.urlencode({'data': query}).encode()
    pause = FIRST_PAUSE_S
    for attempt in range(RETRIES):
        url = ENDPOINTS[attempt % len(ENDPOINTS)]
        request = urllib.request.Request(url, data, {'User-Agent': 'cuda_graph_clustering/1.0 (research)'})
        try:
            with urllib.request.urlopen(request, timeout=1000) as response:
                body = response.read()
            if b'"remark"' not in body[-2000:]:  # при нехватке времени или памяти Overpass обрывает ответ на remark
                return body
            print('remark:', body[-500:].decode(errors='replace'), flush=True)
        except OSError as error:
            print(f'{url}: {error}', flush=True)
        time.sleep(pause)
        pause = min(2 * pause, MAX_PAUSE_S)
    sys.exit('Overpass не ответил')


def junction_edges(ways):
    """Рёбра графа перекрёстков: путь режется в вершинах, повторы и петли отбрасываются."""
    seen = collections.Counter(node for way in ways for node in way)
    ends = {node for way in ways for node in (way[0], way[-1])}
    vertex = {node for node, count in seen.items() if count >= 2} | ends
    edges = set()
    for way in ways:
        start = way[0]
        for node in way[1:]:
            if node in vertex:
                if node != start:
                    edges.add((min(start, node), max(start, node)))
                start = node
    return sorted(edges)


name, relation = sys.argv[1], int(sys.argv[2])
network = sys.argv[3] if len(sys.argv) > 3 else 'drive'
response_path = os.path.join(RAW, f'osm_{name}.json.gz')
if not os.path.exists(response_path):
    body = fetch(relation, network)
    with gzip.open(response_path, 'wb') as f:
        f.write(body)
with gzip.open(response_path, 'rb') as f:
    elements = json.load(f)['elements']
ways = [e['nodes'] for e in elements if e['type'] == 'way' and len(e['nodes']) >= 2]
edges = junction_edges(ways)
with gzip.open(os.path.join(RAW, f'osm_{name}.txt.gz'), 'wt', encoding='utf-8') as f:
    f.write(f'# OpenStreetMap (ODbL), отношение {relation}, фильтр {network}, путей {len(ways)}\n')
    f.writelines(f'{u} {v}\n' for u, v in edges)
print(name, 'путей', len(ways), 'рёбер', len(edges), 'вершин', len({x for e in edges for x in e}))
