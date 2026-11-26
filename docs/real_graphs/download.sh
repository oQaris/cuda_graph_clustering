#!/bin/bash
# Скачивает реальные графы в data/real/raw (около 2 ГБ, в git не попадают). Уже скачанные файлы пропускаются.
# Источники: Netzschleuder (networks.skewed.de), gnn-benchmark (Shchur et al.), репозитории авторов на GitHub, KONECT,
# DGL, SNAP (только email-Eu-core); российские системы — MUSAE (GitHub), Wikimedia, CAIDA, Mobility Database,
# OpenStreetMap (Overpass API); графы Яндекса — GitHub и Zenodo.
cd "$(dirname "$0")/../.."
RAW=data/real/raw
mkdir -p $RAW
get() {  # url [имя файла]
  local file=$RAW/${2:-$(basename "$1")}
  [ -s "$file" ] || curl -sfL -o "$file" "$1" || { rm -f "$file"; echo "FAIL $1"; }
}

NZ=https://networks.skewed.de/net
get $NZ/karate/files/78.csv.zip karate.csv.zip
for net in dolphins football polbooks polblogs sp_primary_school; do get $NZ/$net/files/$net.csv.zip; done
get $NZ/sp_high_school/files/proximity.csv.zip sp_high_school.csv.zip

# snap.stanford.edu из России не открывается. Графы SNAP и OGB берутся из зеркал ниже, прежние строки закомментированы;
# зеркала для email-Eu-core не нашлось, он по-прежнему со SNAP.
SNAP=https://snap.stanford.edu/data
get $SNAP/email-Eu-core.txt.gz
get $SNAP/email-Eu-core-department-labels.txt.gz
# for set in lastfm_asia deezer_europe git_web_ml twitch_gamers; do get $SNAP/$set.zip; done  # SNAP, есть зеркала
# for file in loc-gowalla_edges amazon0302 email-EuAll web-Stanford gplus_combined; do get $SNAP/$file.txt.gz; done
# get $SNAP/bigdata/communities/com-dblp.ungraph.txt.gz

GNN=https://github.com/shchur/gnn-benchmark/raw/master/data/npz
for set in cora citeseer pubmed cora_full amazon_electronics_photo amazon_electronics_computers ms_academic_cs \
  ms_academic_phy; do get $GNN/$set.npz; done

# get http://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip  # OGB со SNAP, есть зеркало
get https://data.dgl.ai/dataset/reddit.zip  # 20.11.2026 не открывается ни из России, ни из Германии

# Зеркала SNAP и OGB. Графы совпадают с собранными из SNAP ребро в ребро, разметка — с точностью до названий групп;
# у KONECT вершины com-dblp перенумерованы в порядке появления в списке рёбер SNAP.
FEATHER=https://raw.githubusercontent.com/benedekrozemberczki/FEATHER/master/new_node_level_dataset
MUSAE=https://raw.githubusercontent.com/benedekrozemberczki/MUSAE/master/input
get $FEATHER/edges/lastfm_asia_edges.csv
get $FEATHER/target/lastfm_asia_target.csv
get $FEATHER/edges/deezer_gendered_edges.csv deezer_europe_edges.csv
get $FEATHER/target/deezer_gendered_target.csv deezer_europe_target.csv
get $MUSAE/edges/git_edges.csv github_edges.csv
get $MUSAE/target/git_target.csv github_target.csv
get $NZ/twitch_social/files/twitch_gamers.csv.zip twitch_gamers.csv.zip
get $NZ/ogbn_arxiv/files/ogbn_arxiv.csv.zip
get $NZ/social_location/files/gowalla.csv.zip loc_gowalla.csv.zip
get $NZ/amazon_copurchases/files/302.csv.zip amazon0302.csv.zip
get $NZ/email_eu/files/email_eu.csv.zip email_euall.csv.zip
get $NZ/stanford_web/files/stanford_web.csv.zip web_stanford.csv.zip
get $NZ/ego_social/files/gplus_combined.csv.zip gplus.csv.zip
get https://konect.cc/files/download.tsv.com-dblp.tar.bz2 com-dblp.tar.bz2

# Российские системы; все адреса открываются из России без VPN (snap.stanford.edu — нет, поэтому Twitch RU с GitHub)
get $MUSAE/edges/RU_edges.csv twitch_ru_edges.csv
get $MUSAE/target/RU_target.csv twitch_ru_target.csv
get $NZ/wiki_talk/files/ru.csv.zip wiki_talk_ru.csv.zip
get https://dumps.wikimedia.org/other/clickstream/2026-09/clickstream-ruwiki-2026-09.tsv.gz
CAIDA=https://publicdata.caida.org/datasets
get $CAIDA/as-relationships/serial-1/20261001.as-rel.txt.bz2
get $CAIDA/as-organizations/20261001.as-org2info.txt.gz
get https://openmobilitydata-data.s3.us-west-1.amazonaws.com/public/feeds/saint-petersburg/826/20210930/gtfs.zip \
  gtfs_spb.zip
get https://files.mobilitydatabase.org/mdb-3226/latest.zip gtfs_moscow.zip  # снимок от 30.06.2026, датированного нет
# Дороги из OpenStreetMap: имя, номер отношения границы города, фильтр дорог (osm_roads.py)
for city in "omsk 3442814 drive" "spb 337422 drive" "moscow 2555133 drive" "moscow_service 2555133 drive_service"; do
  python -I docs/real_graphs/osm_roads.py $city
done

# Графы Яндекса. heterophilous-graphs (GitHub) открывается из России; GraphLand лежит на Zenodo и Kaggle, 20.11.2026 с
# российского сервера Zenodo отвечал 403, Kaggle — 404. tolokers-2 из GraphLand — тот же граф, что tolokers.
HETERO=https://github.com/yandex-research/heterophilous-graphs/raw/main/data
for set in tolokers questions; do get $HETERO/$set.npz heterophilous_$set.npz; done
for set in city-roads-M city-roads-L city-reviews artnet-exp; do
  get "https://zenodo.org/records/16895532/files/$set.zip?download=1" $set.zip
done
ls -la $RAW
