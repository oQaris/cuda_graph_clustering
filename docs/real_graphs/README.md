# Реальные графы

Графы реальных систем, на которых решатель проверяется помимо случайных G(n, p): 19 графов до 40 тысяч вершин
с разметкой групп и 9 графов от 107 до 317 тысяч вершин, а также [графы российских систем](#российские-системы) и
[графы сервисов Яндекса](#графы-яндекса).
Ещё два больших графа, по тегам NUS-WIDE и Stack Overflow из данных оригинала, описаны в
[разделе 4 отчёта о замерах](../benchmarks.md#4-большие-графы).

Под постановку подходит любой невзвешенный неориентированный граф без петель. Ограничения задаёт устройство
решателя:

* **размер** — битовая матрица смежности n²/8 байт и состояние популяции должны поместиться в память карты: на 16 ГБ
  это около 340 тысяч вершин (граф в 317 тысяч вершин занял 12,6 ГиБ);
* **число кластеров** — не больше 64; на графах больше 32 767 вершин быстрые ядра есть только для k = 2 и k = 3,
  при k ≥ 4 работает общее ядро с 32-битной G, и такой прогон идёт часами.

## Как воспроизвести

```bash
docs/real_graphs/download.sh                  # ~2 ГБ в data/real/raw, уже скачанное пропускается
python docs/real_graphs/prepare.py            # списки рёбер, разметка и сводка в data/real/graphs
python docs/real_graphs/run.py karate reddit  # решить и сверить с разметкой; --k=K, --backend=cpu
python docs/real_graphs/spectral.py osm_omsk  # спектральное деление пополам против f PBILS при k = 2
./bin/cc_gpu --edges data/real/graphs/com_dblp.edges --k 2   # или напрямую
```

`data/real/` в git не попадает. Сводка по графам — [`docs/data/real_graphs_stats.json`](../data/real_graphs_stats.json),
результаты — [`docs/data/real_graphs.json`](../data/real_graphs.json). Для `prepare.py` и `run.py` нужны numpy,
scipy, pandas и scikit-learn.

## Как построены

Из каждого источника берётся только структура связей, дальше одни и те же правила:

* направление рёбер отбрасывается: ребро {u, v} есть, если в исходных данных есть u → v или v → u;
* повторы сливаются, петли удаляются, веса и времена не читаются;
* вершины — все объекты источника, включая изолированные: в файле `.edges` изолированная вершина записана петлёй,
  которую загрузчик отбрасывает, но вершину сохраняет;
* нумерация: вершина — ранг номера объекта среди всех номеров в файле, так же нумерует `--edges`, и в том же
  порядке лежит разметка `<граф>.<разметка>.labels.npy`.

Отступления от этих правил:

* **polblogs** — взята наибольшая компонента связности (1 222 блога из 1 490), как принято в литературе;
* **школы SocioPatterns** — исходно это временные сети контактов лицом к лицу, записанных датчиками с шагом 20 с;
  ребро проводится, если за всё время был хотя бы один контакт;
* **Google+** — номера пользователей 21-значные и в 64 бита не помещаются, поэтому перед записью они
  перенумерованы по возрастанию строки.

## Откуда берутся графы SNAP и OGB

snap.stanford.edu, а с ним загрузки SNAP и OGB, из России не открывается, поэтому графы с этого сайта берутся из
зеркал; строки SNAP в `download.sh` и `prepare.py` оставлены закомментированными. Каждое зеркало сверено с графом,
собранным из архива SNAP: матрицы смежности совпадают поэлементно (у com_dblp — после перенумерации), разметка задаёт
то же разбиение.

| граф | зеркало | что сверено |
|---|---|---|
| lastfm_asia, deezer_europe | репозиторий авторов FEATHER на GitHub (MIT) | файлы рёбер и разметки побайтно совпадают с архивом SNAP |
| github | репозиторий авторов MUSAE на GitHub (GPL-3.0) | то же |
| gplus, twitch_gamers, ogbn_arxiv, loc_gowalla, amazon0302, email_euall, web_stanford | Netzschleuder | матрица смежности и разметка |
| com_dblp | KONECT | тот же граф, вершины перенумерованы в порядке появления в списке рёбер SNAP |

Зеркала для email-Eu-core не нашлось: у Netzschleuder под похожими именами лежат другие сети (email_eu_core —
двудольная сеть писем Benson et al., email_eu_core_temporal — 986 сотрудников), у KONECT его нет, в Network
Repository не нашёлся. В SuiteSparse он есть (SNAP/email-Eu-core, 1 005 вершин, 25 571 дуга), но sparse.tamu.edu
с российского сервера не открывается: имя не разрешается. Граф по-прежнему скачивается со SNAP.

У com_dblp из KONECT другая нумерация вершин, чем у прежней версии из SNAP, поэтому результат решателя при том же
`--seed` может отличаться от приведённого ниже. У ogbn_arxiv из Netzschleuder разделы arXiv записаны названиями, а не
номерами, и группы в файле разметки пронумерованы иначе; разбиение то же.

Доля близнецов (вершин с одинаковыми замкнутыми окрестностями) в графах до 40 тысяч вершин не больше 4,5 %, кроме
Cora (8 %) и CiteSeer (20 %); у ogbn-arxiv — 0,9 %. Графы по тегам устроены иначе: на NUS-WIDE 193 734 вершины
образуют всего 4 487 классов близнецов.

## Разметка групп

Там, где у вершин есть известная принадлежность к группе (фракция, конференция, класс школы, тематика статьи), она
сохранена как разметка. С ней найденное разбиение сравнивается двумя мерами: ARI и NMI. Кроме того, для разметки
считается f: сколько разногласий дало бы разбиение ровно по группам. Разметка — это метаданные, а не оптимум задачи:
на всех графах, решённых с k, равным числу групп, у найденного разбиения f ниже, чем у разметки. Поэтому низкий ARI
говорит о том, что группы графа не похожи на плотные кластеры, а не о слабости решателя.

## Графы до 40 тысяч вершин

| граф | вершины и рёбра | n | m | плотность | разметка (групп) |
|---|---|---:|---:|---:|---|
| karate [1] | члены клуба карате, общение вне клуба | 34 | 78 | 13,9 % | фракция после раскола клуба (2) |
| dolphins [2] | афалины залива Даутфул-Саунд, частые совместные появления | 62 | 159 | 8,4 % | — |
| football [3] | команды NCAA Division IA, игры сезона 2000 года | 115 | 613 | 9,4 % | конференция (12) |
| polbooks [4] | книги о политике США (Amazon, 2004), частые совместные покупки | 105 | 441 | 8,1 % | либеральная, консервативная, нейтральная (3) |
| polblogs [5] | политические блоги США (2004), гиперссылки | 1 222 | 16 714 | 2,2 % | либеральный или консервативный (2) |
| email-Eu-core [6] | сотрудники европейского научного института, хотя бы одно письмо | 1 005 | 16 064 | 3,2 % | отдел (42) |
| sp_primary_school [7] | ученики и учителя начальной школы в Лионе (2009), контакты | 242 | 8 317 | 28,5 % | класс, учителя отдельно (11) |
| sp_high_school [8] | ученики девяти классов лицея в Марселе (2013), контакты | 329 | 5 818 | 10,8 % | класс (9) |
| cora [9] | статьи по машинному обучению, цитирование | 2 708 | 5 278 | 0,14 % | тема (7) |
| citeseer [9] | научные статьи, цитирование | 3 312 | 4 536 | 0,08 % | тема (6) |
| amazon_photo [10] | товары Amazon, часто покупаются вместе | 7 650 | 119 081 | 0,41 % | категория товара (8) |
| lastfm_asia [11] | пользователи LastFM из Азии (2020), взаимная подписка | 7 624 | 27 806 | 0,10 % | страна (18) |
| amazon_computers [10] | товары Amazon, часто покупаются вместе | 13 752 | 245 861 | 0,26 % | категория товара (10) |
| coauthor_cs [10] | авторы по информатике (Microsoft Academic Graph), соавторство | 18 333 | 81 894 | 0,05 % | основная область (15) |
| pubmed [9] | статьи PubMed о диабете, цитирование | 19 717 | 44 324 | 0,02 % | экспериментальный, 1-го или 2-го типа (3) |
| cora_full [12] | расширенная Cora, цитирование | 19 793 | 63 421 | 0,03 % | тема (70) |
| deezer_europe [11] | пользователи Deezer из Европы (2020), взаимная подписка | 28 281 | 92 752 | 0,02 % | пол по имени (2) |
| coauthor_physics [10] | авторы-физики (Microsoft Academic Graph), соавторство | 34 493 | 247 962 | 0,04 % | основная область (5) |
| github [13] | разработчики GitHub (2019), взаимная подписка | 37 700 | 289 003 | 0,04 % | веб или машинное обучение (2) |

У football конференции в исходных данных относятся к сезону 2001 года, а игры — к 2000-му; три пары команд сыграли
дважды, здесь такие рёбра слиты [14]. Исправленная разметка есть в файлах Evans
([figshare](https://figshare.com/articles/American_College_Football_Network_Files/93179)), здесь взята исходная, как
в большинстве работ. У email-Eu-core 25 571 направленное ребро сливается в 16 064. У cora_full групп 70, больше
предела в 64 кластера, поэтому решать её можно только с k ≤ 64.

У школ SocioPatterns до 20.11.2026 рёбер было 8 181 и 5 613: матрица смежности собиралась суммой в int8, и из пар
с 128 и более контактами 136 из 160 и 205 из 316 пропадали при переполнении. Теперь m равно числу различных пар.
Результаты для этих двух графов в разделе «Результаты» сняты на прежних версиях.

## Графы больше 100 тысяч вершин

«Битовая матрица» — объём одной только матрицы смежности; память карты при k = 2 и популяции 128 см. в результатах.

| граф | вершины и рёбра | n | m | средняя степень | битовая матрица | разметка (групп) |
|---|---|---:|---:|---:|---:|---|
| gplus [15] | пользователи Google+, поделившиеся кругами; связи из кругов | 107 614 | 12 238 285 | 227 | 1,35 ГиБ | — |
| twitch_gamers [16] | пользователи Twitch (2018), взаимная подписка | 168 114 | 6 797 557 | 81 | 3,29 ГиБ | язык (21), контент 18+ (2), партнёрство (2) |
| ogbn_arxiv [17] | статьи arXiv по информатике, цитирование | 169 343 | 1 157 799 | 14 | 3,34 ГиБ | раздел arXiv cs.* (40) |
| loc_gowalla [18] | пользователи геосоциальной сети Gowalla, дружба | 196 591 | 950 327 | 10 | 4,50 ГиБ | — |
| reddit [19] | посты Reddit (сентябрь 2014), общий комментатор | 232 965 | 57 307 946 | 492 | 6,32 ГиБ | сабреддит (41) |
| amazon0302 [20] | товары Amazon (2 марта 2003), часто покупаются вместе | 262 111 | 899 792 | 7 | 8,00 ГиБ | — |
| email_euall [21] | адреса почты европейского института (2003–2005), хотя бы одно письмо | 265 214 | 364 481 | 3 | 8,19 ГиБ | — |
| web_stanford [22] | страницы stanford.edu (2002), гиперссылки | 281 903 | 1 992 636 | 14 | 9,25 ГиБ | — |
| com_dblp [23] | авторы DBLP, хотя бы одна общая статья | 317 080 | 1 049 866 | 7 | 11,70 ГиБ | — |

Направленные в источнике рёбра после слияния: Google+ 13 673 453 → 12 238 285 (у Netzschleuder рёбра уже слиты),
ogbn-arxiv 1 166 243 → 1 157 799, amazon0302 1 234 877 → 899 792, email-EuAll 420 045 → 364 481, web-Stanford
2 312 497 → 1 992 636. У Gowalla в Netzschleuder каждое ребро записано в обе стороны (1 900 654 записи), у Reddit
в файле DGL — тоже (114 615 892 записи). У web-Stanford в Netzschleuder 281 904 вершины: номера SNAP начинаются с 1,
и вершина 0 лишняя, поэтому вершины берутся из рёбер. У DBLP есть сообщества по местам публикации, но они
пересекаются и разбиением не являются, поэтому разметкой не взяты.

## Российские системы

Графы систем России и русскоязычного сегмента сети. Все адреса из `download.sh` для них открываются из России без
VPN (проверено с российского сервера 29.10.2026). Сайт SNAP из России не открывается, поэтому Twitch RU взят из
репозитория авторов: файлы побайтно совпадают с архивом SNAP.

| граф | вершины и рёбра | n | m | плотность | компоненты (наибольшая) | разметка (групп) |
|---|---|---:|---:|---:|---|---|
| twitch_ru [25] | русскоязычные стримеры Twitch (2018), взаимная подписка | 4 385 | 37 304 | 0,39 % | 1 | контент 18+ (2), партнёрство (2) |
| runet_as [26] | автономные системы российских организаций, связь по BGP (октябрь 2026) | 4 994 | 11 894 | 0,10 % | 82 (4 913) | — |
| gtfs_spb [27] | остановки наземного транспорта Санкт-Петербурга (2021), соседние в рейсе | 7 672 | 9 990 | 0,034 % | 7 (5 570) | вид транспорта (3) |
| gtfs_moscow [28] | остановки наземного транспорта Москвы (2022), соседние в рейсе | 12 735 | 17 395 | 0,021 % | 2 (12 733) | — |
| wiki_talk_ru [29] | участники русской Википедии (2001–2015), запись на странице обсуждения; 2-ядро | 176 242 | 576 188 | 0,0037 % | 1 | — |
| ruwiki_clickstream [30] | статьи русской Википедии, переходы по ссылкам за сентябрь 2026; 3-ядро | 282 480 | 1 780 070 | 0,0045 % | 3 (282 472) | — |
| osm_omsk [31] | перекрёстки дорог Омска (OSM, 29.10.2026), участки дорог | 10 331 | 13 465 | 0,025 % | 33 (10 095) | — |
| osm_spb [31] | то же, Санкт-Петербург | 33 227 | 42 783 | 0,0078 % | 54 (33 031) | — |
| osm_moscow [31] | то же, Москва | 40 988 | 50 611 | 0,0060 % | 60 (40 284) | — |
| osm_moscow_service [31] | то же, Москва вместе со служебными проездами | 206 507 | 248 644 | 0,0012 % | 703 (202 481) | — |

Битовая матрица у wiki_talk_ru занимает 3,62 ГиБ, у osm_moscow_service 4,97 ГиБ, у ruwiki_clickstream 9,29 ГиБ.

Как построены, сверх общих правил:

* **runet_as** — вершины: автономные системы из AS-отношений CAIDA, организация-владелец которых в базе CAIDA AS
  Organizations зарегистрирована в России (4 994 из 5 764 таких AS видны в BGP); ребро — любое отношение между двумя
  такими AS, клиент–провайдер или пиринг. 81 AS связана только с зарубежными и в графе изолирована.
* **GTFS** — вершина: остановка, через которую идёт хотя бы один рейс (в Москве 12 735 из 17 896 остановок
  справочника); ребро — две остановки подряд в каком-либо рейсе. В Петербурге у автобусов, троллейбусов и трамваев
  разные остановки, поэтому компоненты совпадают с видом транспорта: автобусы — 5 570 и ещё 33 остановки в трёх малых
  компонентах, троллейбусы — 1 202, трамваи — 660 и 207. Петербургский фид — снимок фида СПб ГКУ «Организатор
  перевозок» от 30.09.2021 (сайт ГКУ сейчас не открывается), московский — фид Мосгортранса и перевозчиков по
  контракту с расписаниями с 29.10.2022, копия Mobility Database от 30.06.2026.
* **wiki_talk_ru** — 457 017 участников и 849 022 пары не помещаются на карту, поэтому взято 2-ядро: вершины степени
  меньше 2 снимаются, пока они есть. У 60 % участников собеседник один.
* **ruwiki_clickstream** — Wikimedia публикует только пары статей, между которыми за месяц было не меньше 10
  переходов. Из 638 461 статьи взято 3-ядро: 2-ядро (399 886 вершин) на 16 ГБ не помещается. У обоих графов
  Википедии k — наименьшее, при котором ядро помещается.
* **osm_\*** — `osm_roads.py` выгружает через Overpass API пути OpenStreetMap внутри границы города (отношения
  Омск 3442814, Санкт-Петербург 337422, Москва 2555133) и строит граф перекрёстков: вершина — узел, общий для двух
  путей или встреченный в путях дважды, или конец пути; ребро — участок пути между соседними вершинами. Дороги
  отобраны фильтрами OSMnx [31]: `drive` — проезжие улицы без служебных проездов и закрытых для проезда, `drive_service`
  у osm_moscow_service — ещё и служебные проезды, кроме парковочных, аварийных и частных. Путь, пересекающий
  границу, берётся целиком.
  Где улица разбита в OSM на несколько путей, на стыке остаётся вершина степени 2: в Москве и Петербурге таких
  вершин 54 и 44 %. Overpass часто перегружен (ответы 502 и 504), поэтому скрипт повторяет запрос; зеркало
  maps.mail.ru открывается из России.

## Графы Яндекса

Графы из двух наборов Yandex Research: heterophilous-graphs [32] и GraphLand [33]. Из пяти новых графов
heterophilous-graphs с сервисами Яндекса связаны два: tolokers (Толока) и questions (Яндекс Кью); roman-empire построен
по статье английской Википедии, amazon-ratings — по данным Amazon из SNAP, minesweeper синтетический. Из GraphLand
взяты три графа, для которых статья называет источником Яндекс Карты (city-roads-M, city-roads-L, city-reviews), и
artnet с платформы Шедеврум. Веб-граф web-fraud, web-topics и web-traffic (данные поиска Яндекса, 2,9 млн вершин) на
карту не помещается. Остальные графы GraphLand построены по данным H&M, Avazu, Pokec и Twitch.

| граф | вершины и рёбра | n | m | плотность | компоненты (наибольшая) | источник |
|---|---|---:|---:|---:|---|---|
| tolokers [34] | исполнители Толоки из 13 проектов, выполняли одно и то же задание | 11 758 | 519 000 | 0,75 % | 1 | heterophilous-graphs [32] |
| questions | пользователи Яндекс Кью, интересующиеся медициной; ответ на вопрос другого пользователя с сентября 2021 по август 2022 | 48 921 | 153 540 | 0,013 % | 1 | heterophilous-graphs [32] |
| city_roads_m | участки дорог крупного города (Яндекс Карты), переезд с участка на участок | 57 073 | 107 104 | 0,0066 % | 1 | GraphLand [33] |
| city_roads_l | то же, город в несколько раз больше | 142 257 | 231 550 | 0,0023 % | 1 | GraphLand [33] |
| city_reviews | авторы отзывов о местах двух крупных городов (Яндекс Карты), часто оценивают одни организации | 148 801 | 1 165 415 | 0,011 % | 1 | GraphLand [33] |
| artnet | пользователи Шедеврума (генерация изображений), дружба | 50 405 | 280 348 | 0,022 % | 1 | GraphLand [33] |

Битовая матрица у city_roads_l занимает 2,36 ГиБ, у city_reviews 2,58 ГиБ, у остальных меньше 0,4 ГиБ.

* **Сверка с источниками.** У tolokers и questions n и m совпадают с таблицей статьи [32] точно. GraphLand [33] даёт
  размеры округлённо (57,1K и 107,1K; 142,3K и 231,6K; 148,8K и 1,2M; 50,4K и 280,3K) и средние степени
  3,75, 3,26, 15,66 и 11,12; полученные графы с ними сходятся. Все шесть графов связны, как и сказано в статьях.
* **Рёбра GraphLand.** Ребро неориентированного графа записано в обе стороны: у city_reviews 2 330 830 записей,
  у artnet 560 696. Дороги — ориентированные графы, дуга — разрешённый правилами переезд: у city_roads_m 132 570 дуг,
  из них 25 466 пар встречных, после слияния 107 104 ребра; у city_roads_l 279 061 дуга и 231 550 рёбер. Статья
  считает рёбра так же, после слияния встречных дуг.
* **tolokers-2** из GraphLand — тот же граф, что tolokers: матрицы смежности совпадают поэлементно, отличаются только
  признаки вершин. Отдельно он не взят. У artnet-views и artnet-exp, по статье, один граф с разными задачами; взят
  artnet-exp. Шедеврум статья называет платформой генеративного искусства, не указывая владельца; страница
  shedevrum.ai ведёт авторизацию через passport.yandex.ru.
* **Разметка** не сохранена: метки обоих наборов — задачи классификации (бан исполнителя, активность пользователя,
  мошеннические отзывы), а не группы вершин.
* **Доступность из России** (проверено с сервера в Омске 20.11.2026). heterophilous-graphs лежит на GitHub и
  открывается. GraphLand лежит на Zenodo и Kaggle: Zenodo отвечает 403 с текстом «Access to this resource has been
  restricted due to unusual traffic from your network», Kaggle — 404; из другой российской сети не проверялось.
  PyTorch Geometric скачивает GraphLand с того же Zenodo, других копий на Hugging Face и GitHub не нашлось.

## Результаты

Популяция 128, `--seed 5`, остальные параметры по умолчанию (ранний останов после 6 итераций без рекорда); RTX 4070
Ti SUPER. Результаты сняты с PBILS оригинала (`--original`), до улучшений из docs/hypotheses.md; `run.py` идёт с
параметрами по умолчанию, то есть уже с ними.
Малые графы — k по числу групп разметки, время второго из двух прогонов (в первый входит создание контекста CUDA).
Большие — k = 2, один прогон.

| граф | k | ARI | NMI | время |
|---|---:|---:|---:|---:|
| sp_high_school | 9 | 0,981 | 0,981 | 3 мс |
| football | 12 | 0,906 | 0,931 | 2 мс |
| karate | 2 | 0,772 | 0,677 | 1 мс |
| polblogs | 2 | 0,772 | 0,675 | 3 мс |
| sp_primary_school | 11 | 0,758 | 0,876 | 2 мс |
| polbooks | 3 | 0,535 | 0,542 | 1 мс |
| amazon_photo | 8 | 0,389 | 0,488 | 1,6 с |
| email-Eu-core | 42 | 0,313 | 0,590 | 71 мс |
| coauthor_cs | 15 | 0,307 | 0,470 | 196 с |
| lastfm_asia | 18 | 0,272 | 0,446 | 6,2 с |
| amazon_computers | 10 | 0,203 | 0,409 | 7,2 с |
| cora | 7 | 0,200 | 0,289 | 0,23 с |
| pubmed | 3 | 0,163 | 0,150 | 5,6 с |
| citeseer | 6 | 0,088 | 0,101 | 0,37 с |

| граф | итерация | итераций | последний рекорд | до останова | разрезано рёбер | память карты |
|---|---:|---:|---:|---:|---:|---:|
| gplus | 1,7 с | 21 | 15 | 37 с | 4,1 % | 1,7 ГиБ |
| twitch_gamers | 5,2 с | 16 | 10 | 85 с | 11,5 % | 3,8 ГиБ |
| ogbn_arxiv | 4,9 с | 7 | 1 | 36 с | 3,3 % | 3,8 ГиБ |
| loc_gowalla | 6,8 с | 17 | 11 | 119 с | 5,8 % | 5,1 ГиБ |
| reddit | 12,6 с | 7 | 1 | 92 с | 4,9 % | 7,0 ГиБ |
| amazon0302 | 16,8 с | 35 | 29 | 591 с | 6,4 % | 8,7 ГиБ |
| email_euall | 11,3 с | 8 | 2 | 92 с | 12,8 % | 8,9 ГиБ |
| web_stanford | 20,2 с | 8 | 2 | 167 с | 1,6 % | 10,1 ГиБ |
| com_dblp | 28,9 с | 50 | 44 | 1450 с | 7,6 % | 12,6 ГиБ |

* Там, где группы — плотные подграфы (классы школы, конференции, два лагеря блогов), решение их почти
  восстанавливает. На разреженных графах цитирования и покупок группы плотными кластерами не являются, и совпадение
  слабое, хотя f решения ниже, чем у разметки.
* При k = 2 на разреженном графе f = C(S₀, 2) + C(S₁, 2) − m + 2 · разрез: решатель ищет почти равные половины
  (размеры отличаются не больше чем на 61 вершину) с малым разрезом. Случайное деление пополам разрезало бы около
  половины рёбер.
* В отличие от графа по тегам NUS-WIDE, на большинстве больших графов рекорд растёт до 10–44-й итерации.
* На Google+ две итерации заняли 4,4 с на GPU и 802 с на CPU в 16 потоков, с одинаковыми рекордами.
* Не посчитаны: cora_full, deezer_europe, coauthor_physics, github и k = 3 на больших графах; `run.py` для них готов.

### Российские системы

`run.py` с параметрами по умолчанию (29.10.2026: GWW 0,1, турнир 2, поиск переменной глубины 20, случайные ничьи,
пачки; на графах больше 32 767 вершин из правил спуска действуют только GWW и турнир). k = 2, у gtfs_spb — 3 по виду
транспорта.
Для сравнения — спектральное деление пополам (`spectral.py`): вектор Фидлера наибольшей компоненты, разрез по
медиане, малые компоненты добавлены в меньшую половину.

| граф | k | итераций | последний рекорд | время | разрезано рёбер | f PBILS − f спектрального |
|---|---:|---:|---:|---:|---:|---:|
| twitch_ru | 2 | 9 | 3 | 0,08 с | 17,2 % | −2 828 |
| runet_as | 2 | 19 | 13 | 0,28 с | 16,1 % | −1 952 |
| gtfs_spb | 3 | 19 | 13 | 0,51 с | — | — |
| gtfs_moscow | 2 | 12 | 6 | 0,57 с | 15,0 % | +5 036 |
| osm_omsk | 2 | 15 | 9 | 0,73 с | 10,8 % | +2 814 |
| osm_spb | 2 | 10 | 4 | 0,88 с | 14,2 % | +12 002 |
| osm_moscow | 2 | 13 | 7 | 1,65 с | 14,3 % | +14 326 |
| wiki_talk_ru | 2 | 8 | 2 | 54 с | 4,1 % | −735 |
| osm_moscow_service | 2 | 10 | 4 | 76 с | 11,1 % | +54 704 |
| ruwiki_clickstream | 2 | 28 | 22 | 594 с | 7,8 % | не считали |

* **На дорожных и транспортных графах PBILS проигрывает спектральному делению.** Спектральный разрез режет
  0,06–0,5 % рёбер, PBILS — 11–15 %: одиночные переносы из случайного старта не находят геометрического разреза
  почти планарного графа. На osm_omsk это 18 % пути от спектрального решения до случайной кластеризации. На
  соцсети, графе автономных систем и wiki_talk_ru, где такого разреза нет, PBILS лучше спектрального.
* Разметка с f не согласована: у twitch_ru (18+, партнёрство) и gtfs_spb (вид транспорта, он же компонента
  связности) ARI ≈ 0, а f разметки в 1,3–1,7 раза выше f решения.
* При k = 8 на графах узкого пути, где действуют все правила спуска: twitch_ru 0,9 с, runet_as 1,6 с, gtfs_spb 1,9 с,
  gtfs_moscow 4,3 с, osm_omsk 1,7 с; рекорд растёт до 19–59-й итерации.

## Что не вошло

* **Facebook100** (сети дружбы 100 университетов, используются в работе о LambdaCC [24]) открыто распространять
  нельзя: набор выложен только архивом на archive.org.
* **Facebook page-page** (SNAP, MUSAE): файл `facebook_large.zip` сейчас отдаёт 404.
* Графы больше примерно 340 тысяч вершин (com-Amazon, LiveJournal, Pokec, веб-граф Яндекса из GraphLand) не помещаются
  на 16 ГБ.
* Из российских систем: **ВКонтакте** — открытого графа дружбы с лицензией нет, правила VK API запрещают
  распространять собранные данные; **Хабр** (набор IlyaGusev/habr на Hugging Face) отдаёт 401 без входа;
  **LiveJournal** (SNAP, 2006) — весь сервис, а не русский сегмент, 4,8 млн вершин; **авиамаршруты** OpenFlights по
  России — меньше 2 тысяч вершин и данные 2014 года; **энергосистема** — открытых данных о топологии ЕЭС нет, а по OSM
  связи линий с подстанциями пришлось бы восстанавливать по геометрии; **ссылки русской Википедии** (Netzschleuder) —
  3,4 млн статей и 93 млн ссылок.

## Источники

Лицензии и просьбы о цитировании — на страницах источников.

1. W. W. Zachary. An information flow model for conflict and fission in small groups. *J. Anthropological Research*
   33(4), 1977. Netzschleuder, [karate/78](https://networks.skewed.de/net/karate).
2. D. Lusseau et al. The bottlenose dolphin community of Doubtful Sound features a large proportion of long-lasting
   associations. *Behav. Ecol. Sociobiol.* 54, 2003. [Netzschleuder](https://networks.skewed.de/net/dolphins).
3. M. Girvan, M. E. J. Newman. Community structure in social and biological networks. *PNAS* 99(12), 2002.
   [Netzschleuder](https://networks.skewed.de/net/football).
4. V. Krebs. The political books network, не опубликовано; разметка M. E. J. Newman.
   [Netzschleuder](https://networks.skewed.de/net/polbooks).
5. L. A. Adamic, N. Glance. The political blogosphere and the 2004 U.S. election: divided they blog. *LinkKDD*, 2005.
   [Netzschleuder](https://networks.skewed.de/net/polblogs).
6. H. Yin, A. R. Benson, J. Leskovec, D. F. Gleich. Local higher-order graph clustering. *KDD*, 2017.
   [SNAP](https://snap.stanford.edu/data/email-Eu-core.html); из России не открывается, зеркала не нашлось.
7. J. Stehlé et al. High-resolution measurements of face-to-face contact patterns in a primary school. *PLoS ONE*
   6(8), 2011. [Netzschleuder](https://networks.skewed.de/net/sp_primary_school).
8. R. Mastrandrea, J. Fournet, A. Barrat. Contact patterns in a high school: a comparison between data collected using
   wearable sensors, contact diaries and friendship surveys. *PLoS ONE* 10(9), 2015; подсеть proximity.
   [Netzschleuder](https://networks.skewed.de/net/sp_high_school).
9. P. Sen et al. Collective classification in network data. *AI Magazine* 29(3), 2008 (Cora, CiteSeer); G. Namata et al.
   Query-driven active surveying for collective classification. *MLG*, 2012 (PubMed).
   [gnn-benchmark](https://github.com/shchur/gnn-benchmark).
10. O. Shchur, M. Mumme, A. Bojchevski, S. Günnemann. Pitfalls of graph neural network evaluation. *R2L @ NeurIPS*,
    2018. [gnn-benchmark](https://github.com/shchur/gnn-benchmark).
11. B. Rozemberczki, R. Sarkar. Characteristic functions on graphs: birds of a feather, from statistical descriptors to
    parametric models. *CIKM*, 2020. Граф берётся из репозитория авторов
    [FEATHER](https://github.com/benedekrozemberczki/FEATHER) (MIT), файлы совпадают с архивами SNAP; у Deezer Europe
    там имя `deezer_gendered`.
12. A. Bojchevski, S. Günnemann. Deep Gaussian embedding of graphs. *ICLR*, 2018.
    [gnn-benchmark](https://github.com/shchur/gnn-benchmark).
13. B. Rozemberczki, C. Allen, R. Sarkar. Multi-scale attributed node embedding. arXiv:1909.13021, 2019. Граф берётся
    из репозитория авторов [MUSAE](https://github.com/benedekrozemberczki/MUSAE) (GPL-3.0), файлы совпадают с архивом
    SNAP.
14. T. S. Evans. Clique graphs and overlapping communities. *J. Stat. Mech.*, P12037, 2010.
15. J. McAuley, J. Leskovec. Learning to discover social circles in ego networks. *NIPS*, 2012. Исходно SNAP
    (ego-Gplus), граф берётся из [Netzschleuder](https://networks.skewed.de/net/ego_social), сеть `gplus_combined`.
16. B. Rozemberczki, R. Sarkar. Twitch Gamers: a dataset for evaluating proximity preserving and structural role-based
    node embeddings. arXiv:2101.03091, 2021. Исходно SNAP, граф берётся из
    [Netzschleuder](https://networks.skewed.de/net/twitch_social), сеть `twitch_gamers`.
17. W. Hu et al. Open Graph Benchmark: datasets for machine learning on graphs. *NeurIPS*, 2020; лицензия ODC-BY.
    Исходно OGB, граф берётся из [Netzschleuder](https://networks.skewed.de/net/ogbn_arxiv).
18. E. Cho, S. A. Myers, J. Leskovec. Friendship and mobility: user movement in location-based social networks. *KDD*,
    2011. Исходно SNAP, граф берётся из [Netzschleuder](https://networks.skewed.de/net/social_location), сеть `gowalla`.
19. W. L. Hamilton, R. Ying, J. Leskovec. Inductive representation learning on large graphs. *NIPS*, 2017.
    [DGL](https://data.dgl.ai/dataset/reddit.zip); 20.11.2026 адрес не открывается ни из России, ни из Германии.
20. J. Leskovec, L. A. Adamic, B. A. Huberman. The dynamics of viral marketing. *ACM TWEB* 1(1), 2007. Исходно SNAP,
    граф берётся из [Netzschleuder](https://networks.skewed.de/net/amazon_copurchases), сеть `302`.
21. J. Leskovec, J. Kleinberg, C. Faloutsos. Graph evolution: densification and shrinking diameters. *ACM TKDD* 1(1),
    2007. Исходно SNAP, граф берётся из [Netzschleuder](https://networks.skewed.de/net/email_eu).
22. J. Leskovec, K. Lang, A. Dasgupta, M. Mahoney. Community structure in large networks: natural cluster sizes and the
    absence of large well-defined clusters. *Internet Mathematics* 6(1), 2009. Исходно SNAP, граф берётся из
    [Netzschleuder](https://networks.skewed.de/net/stanford_web).
23. J. Yang, J. Leskovec. Defining and evaluating network communities based on ground-truth. *ICDM*, 2012. Исходно
    SNAP, граф берётся из [KONECT](https://konect.cc/networks/com-dblp/): J. Kunegis. KONECT — the Koblenz Network
    Collection. *WWW Companion*, 2013, 1343–1350.
24. N. Veldt, D. F. Gleich, A. Wirth. A correlation clustering framework for community detection. *WWW*, 2018.
25. B. Rozemberczki, C. Allen, R. Sarkar. Multi-scale attributed node embedding. *J. Complex Networks* 9(2), 2021.
    [MUSAE](https://github.com/benedekrozemberczki/MUSAE), GPL-3.0.
26. CAIDA. AS Relationships (serial-1) и AS Organizations, выпуски 2026-10-01.
    [CAIDA](https://www.caida.org/catalog/datasets/as-relationships/), условия CAIDA AUA со ссылкой на источник;
    M. Luckie et al. AS relationships, customer cones, and validation. *IMC*, 2013.
27. СПб ГКУ «Организатор перевозок». GTFS-фид наземного транспорта Санкт-Петербурга, снимок 30.09.2021.
    [Mobility Database, mdb-1186](https://mobilitydatabase.org/feeds/gtfs/mdb-1186); лицензия в фиде не указана.
28. GTFS-фид наземного транспорта Москвы (формат портала data.mos.ru).
    [Mobility Database, mdb-3226](https://mobilitydatabase.org/feeds/gtfs/mdb-3226); лицензия в фиде не указана.
29. J. Sun, J. Kunegis. Wiki-Talk Datasets. Zenodo, 2016,
    [doi:10.5281/zenodo.49561](https://doi.org/10.5281/zenodo.49561), CC BY-SA 4.0.
    [Netzschleuder](https://networks.skewed.de/net/wiki_talk), сеть `ru`.
30. Wikimedia Foundation. Wikipedia Clickstream, ruwiki, 2026-09.
    [dumps.wikimedia.org](https://dumps.wikimedia.org/other/clickstream/), CC0.
31. © участники OpenStreetMap, ODbL, выгрузка [Overpass API](https://overpass-api.de/) 29.10.2026; фильтры дорог —
    G. Boeing. OSMnx: new methods for acquiring, constructing, analyzing, and visualizing complex street networks.
    *Computers, Environment and Urban Systems* 65, 2017.
32. O. Platonov, D. Kuznedelev, M. Diskin, A. Babenko, L. Prokhorenkova. A critical look at the evaluation of GNNs
    under heterophily: are we really making progress? *ICLR*, 2023 (arXiv:2302.11640).
    [heterophilous-graphs](https://github.com/yandex-research/heterophilous-graphs), MIT.
33. G. Bazhenov, O. Platonov, L. Prokhorenkova. GraphLand: evaluating graph machine learning models on diverse
    industrial data. *NeurIPS Datasets and Benchmarks Track*, 2025 (arXiv:2409.14500). Данные:
    [Zenodo, doi:10.5281/zenodo.16895532](https://doi.org/10.5281/zenodo.16895532), Apache 2.0; код —
    [GitHub](https://github.com/yandex-research/graphland).
34. D. Likhobaba, N. Pavlichenko, D. Ustalov. Toloker Graph: interaction of crowd annotators. Zenodo, 2023,
    [doi:10.5281/zenodo.7620795](https://doi.org/10.5281/zenodo.7620795), CC BY 4.0;
    [GitHub](https://github.com/Toloka/TolokerGraph).
