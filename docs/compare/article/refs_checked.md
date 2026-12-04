# Проверка библиографии (CE≤k)

Проверено 2026-11-20. Отметки статуса:

- **первоисточник** — данные взяты со страницы статьи у издателя (сайт журнала, mathnet.ru, LIPIcs/DROPS, PMLR, Springer) или из PDF статьи;
- **DOI/Crossref** — разновидность первоисточника: метаданные, которые издатель сам депонировал в Crossref или DataCite по DOI; страницу издателя при этом не открывали;
- **вторичные данные** — данные из цитирующих работ, OpenAlex, README и т. п.;
- **не найдено**.

## Расхождения с нашими данными

| П. | Что у нас | Что проверено |
|----|-----------|---------------|
| 3 | С. 3–11 (`docs/theory.md:495`) | С. 3–15, выпуск «Сер. 1». Следующая статья номера занимает с. 16–32. Ошибка «3–11» есть и в списке литературы Моршинина 2025 (ссылка 10), вероятно, она взята оттуда |
| 3 | Талевнин | По-русски «Талевнин» верно (mathnet). На английской странице mathnet стоит «Televnin», в JAIM и Crossref «Talevnin» |
| 7 | DOI нет | У русской версии есть DOI 10.33048/daio.2020.27.680 |
| 6 | DOI 10.17223/20710410/70/3 | DOI напечатан в статье и указан на сайте журнала, но на 2026-11-20 doi.org и Crossref отвечают 404: № 70 ПДМ не депонирован. № 69, 71 и 72 депонированы |
| 6 | Препринт PILS | Журнальная публикация не найдена. У препринта есть DOI ResearchGate (DataCite) 10.13140/RG.2.2.31716.13446 |
| 1, 16 | Нет номера выпуска | Machine Learning 56, No. 1–3; DAM 144, No. 1–2 |
| 2 | — | В Theory of Computing у статей номера (Art. 13), а не выпуски. «No. 1» у Crossref и у Моршинина 2025 — условный номер |
| 11 | 2018 | Вышла онлайн 14.12.2017, в печати март 2018; год тома 2018 |
| 19 | Helmberg, Mohar, Poljak, Rendl (так в задании и в препринте) | Crossref и OpenAlex для журнальной версии дают порядок Helmberg, Rendl, Mohar, Poljak; в записи `HMPR95` взят он. Препринт (PDF, 19 с.) и версия IPCO 1993 (zbMATH) — Helmberg, Mohar, Poljak, Rendl |
| 27а | Math. Program. 1993, 59 (выпуск не указан) | Crossref: № 1–3; страница Springer (citation_issue) и zbMATH Open (Zbl 0774.90082): № 1 (серия A). Взят № 1 |
| 27в | Math. Program. 1993 (62) | Crossref: № 1–3; страница Springer (citation_issue): № 1; zbMATH Open (Zbl 0797.90107): № 3 (серия A). Взят № 3 по zbMATH |

## 1. Bansal, Blum, Chawla

Bansal N., Blum A., Chawla S. Correlation clustering // Machine Learning. 2004. Vol. 56, No. 1–3. P. 89–113. DOI: 10.1023/B:MACH.0000033116.57574.95.

- https://doi.org/10.1023/B:MACH.0000033116.57574.95
- Статус: **DOI/Crossref** (Springer). Выпуск — июль 2004.

## 2. Giotis, Guruswami

Giotis I., Guruswami V. Correlation clustering with a fixed number of clusters // Theory of Computing. 2006. Vol. 2, Art. 13. P. 249–266. DOI: 10.4086/toc.2006.v002a013.

- https://theoryofcomputing.org/articles/v002a013/
- Статус: **первоисточник** (сайт журнала). Crossref даёт те же том и страницы.

## 3. Агеев, Ильев, Кононов, Талевнин

Агеев А. А., Ильев В. П., Кононов А. В., Талевнин А. С. Вычислительная сложность задачи аппроксимации графов // Дискрет. анализ и исслед. операций. Сер. 1. 2006. Т. 13, № 1. С. 3–15.

Перевод: Ageev A. A., Il'ev V. P., Kononov A. V., Talevnin A. S. Computational complexity of the graph approximation problem // Journal of Applied and Industrial Mathematics. 2007. Vol. 1, No. 1. P. 1–8. DOI: 10.1134/S1990478907010012.

- https://www.mathnet.ru/rus/da20 (английская страница https://www.mathnet.ru/eng/da20)
- Статус: **первоисточник** (mathnet, русская и английская страницы; перевод проверен ещё и по Crossref). Статья поступила 20.09.2005.
- Страницы: mathnet даёт 3–15, следующая статья выпуска начинается со с. 16. Вариант «3–11» ошибочен.

## 4. Ильев, Ильева, Навроцкая

Ильев В. П., Ильева С. Д., Навроцкая А. А. Приближённые алгоритмы для задач аппроксимации графов // Дискрет. анализ и исслед. операций. 2011. Т. 18, № 1. С. 41–60.

Перевод: Il'ev V. P., Il'eva S. D., Navrotskaya A. A. Approximation algorithms for graph approximation problems // Journal of Applied and Industrial Mathematics. 2011. Vol. 5, No. 4. P. 569–581. DOI: 10.1134/S1990478911040120.

- https://www.mathnet.ru/rus/da637
- Статус: **первоисточник** (mathnet; перевод проверен ещё и по Crossref). У русской версии DOI на mathnet нет. В аннотации: задача аппроксимации графами с ограниченным числом компонент связности принадлежит классу APX.

## 5. Ильев, Ильева, Моршинин (ПДМ 2019)

Ильев В. П., Ильева С. Д., Моршинин А. В. Алгоритмы приближённого решения одной задачи кластеризации графа // Прикладная дискретная математика. 2019. № 45. С. 64–77. DOI: 10.17223/20710410/45/7.

Английское название: Approximate algorithms for graph clustering problem.

- https://www.mathnet.ru/rus/pdm672 ; https://doi.org/10.17223/20710410/45/7
- Статус: **первоисточник** (mathnet; Crossref совпадает: № 45, с. 64–77, сентябрь 2019). Рубрика «Прикладная теория графов». В аннотации: случай с числом кластеров не больше 3, лучшая оценка точности 6 − 12/n.
- В ORCID Моршинина эта статья отнесена к 2020 году. Журнал и Crossref дают 2019.

## 6. Моршинин А. В.

### 6а. ЦЛП, ПДМ 2025

Моршинин А. В. О целочисленном линейном программировании для задач кластеризации вершин графа // Прикладная дискретная математика. 2025. № 70. С. 45–64. DOI: 10.17223/20710410/70/3.

Английское название в статье: On an integer linear programming for correlation clustering.

- Оглавление номера: https://journals.tsu.ru/pdm/&journal_page=archive&id=2677 ; страница статьи: https://journals.tsu.ru/pdm/&journal_page=archive&id=2677&article_id=54376
- Статус: **первоисточник** (оглавление № 70 на сайте журнала и PDF статьи: шапка «2025, Прикладная теория графов, № 70», УДК 519.1, 519.8, DOI в шапке). Аффилиация: Институт математики им. С. Л. Соболева СО РАН, Омск. Грант РНФ № 22-71-10015. Месяц выхода на сайте журнала — 12/2025.
- DOI на 2026-11-20 не разрешается: doi.org и Crossref отвечают 404. Страница № 70 на mathnet пока пустая.

### 6б. Препринт PILS

Morshinin A. V. Population-based iterated local search for k-correlation clustering with a small number of clusters: preprint. 2026. DOI: 10.13140/RG.2.2.31716.13446.

- https://doi.org/10.13140/RG.2.2.31716.13446 (ведёт на ResearchGate)
- Статус: **вторичные данные**. Запись DataCite: тип Preprint, издатель «Unpublished», 2026 год, автор «Aleksandr Morshinin». OpenAlex даёт ту же запись (в OpenAlex за 2025–2026 у автора только этот препринт и статья ПДМ 2025). Страница ResearchGate вернула 403, поэтому связь DOI с публикацией RG 415310940 установлена только по совпадению названия. Объём «20 с.» из `docs/theory.md` не проверен.
- Журнальная публикация: **не найдена**. Проверены Crossref (поиск по автору и названию), OpenAlex, ORCID 0000-0002-2203-6528 (записи нет), оглавления ПДМ 2026, № 71–73 (Моршинина нет). Отсутствие записи в Crossref мало что доказывает для ПДМ: № 70 там тоже нет. Поэтому ПДМ проверен по оглавлениям на сайте журнала.

## 7. Ильев, Ильева, Моршинин (ДАИО 2020)

Ильев В. П., Ильева С. Д., Моршинин А. В. 2-приближённые алгоритмы для двух задач кластеризации на графах // Дискрет. анализ и исслед. операций. 2020. Т. 27, № 3. С. 88–108. DOI: 10.33048/daio.2020.27.680.

Перевод: Il'ev V. P., Il'eva S. D., Morshinin A. V. 2-Approximation algorithms for two graph clustering problems // Journal of Applied and Industrial Mathematics. 2020. Vol. 14, No. 3. P. 490–502. DOI: 10.1134/S1990478920030084.

- https://www.mathnet.ru/rus/da958 ; https://doi.org/10.33048/daio.2020.27.680
- Статус: **первоисточник** (mathnet; Crossref совпадает для обеих версий).

## 8. Coleman, Saunderson, Wirth

Coleman T., Saunderson J., Wirth A. A local-search 2-approximation for 2-correlation-clustering // Algorithms – ESA 2008: 16th Annual European Symposium, Karlsruhe, Germany, September 15–17, 2008 / ed. by D. Halperin, K. Mehlhorn. Springer, 2008. (Lecture Notes in Computer Science; vol. 5193). P. 308–319. DOI: 10.1007/978-3-540-87744-8_26.

- https://doi.org/10.1007/978-3-540-87744-8_26
- Статус: **первоисточник** (страница сборника Springer: LNCS 5193, название конференции) и **DOI/Crossref** (страницы, редакторы).

## 9. Aldous, Vazirani

Aldous D., Vazirani U. "Go with the winners" algorithms // Proceedings 35th Annual Symposium on Foundations of Computer Science (FOCS 1994). Santa Fe, NM, USA: IEEE, 1994. P. 492–501. DOI: 10.1109/SFCS.1994.365742.

- https://doi.org/10.1109/SFCS.1994.365742
- Статус: **DOI/Crossref**. Метаданные IEEE: название сборника, место, страницы. Даты в записи нет, год 1994 взят из DOI и номера симпозиума. IEEE Xplore и dblp автоматически не открылись (защита от ботов).

## 10. Grötschel, Wakabayashi

Grötschel M., Wakabayashi Y. A cutting plane algorithm for a clustering problem // Mathematical Programming. 1989. Vol. 45, No. 1–3. P. 59–96. DOI: 10.1007/BF01589097.

- https://doi.org/10.1007/BF01589097
- Статус: библиография — **DOI/Crossref**. Полный текст платный, не читался. Роль источника — **вторичные данные**: отчёт PACE 2021 ссылается на эту статью как на «standard ILP formulation» с переменной на каждую пару вершин и ограничением на каждую тройку.
- С 2026-11-25 в статье не цитируется: в разделе оценок модель ЦЛП теперь приписана [CGW05], запись `\bibitem{GW89}` удалена из `references.tex`.

## 11. Huangfu, Hall (HiGHS)

Huangfu Q., Hall J. A. J. Parallelizing the dual revised simplex method // Mathematical Programming Computation. 2018. Vol. 10, No. 1. P. 119–142. DOI: 10.1007/s12532-017-0130-5.

- https://doi.org/10.1007/s12532-017-0130-5
- Статус: **DOI/Crossref**. Вышла онлайн 14.12.2017, в печати март 2018. README HiGHS (https://github.com/ERGO-Code/HiGHS) просит при использовании HiGHS цитировать именно эту статью.

## 12. Нижние оценки для cluster editing через упаковки

### Основные источники

**[a] Bläsius и др., SEA 2022** — самый полный источник: упаковки P3 и звёзд, общая теорема и эксперименты.

Bläsius T., Fischbeck P., Gottesbüren L., Hamann M., Heuer T., Spinner J., Weyand C., Wilhelm M. A branch-and-bound algorithm for cluster editing // 20th International Symposium on Experimental Algorithms (SEA 2022). Schloss Dagstuhl – Leibniz-Zentrum für Informatik, 2022. (LIPIcs; vol. 233). P. 13:1–13:19. DOI: 10.4230/LIPIcs.SEA.2022.13.

- https://doi.org/10.4230/LIPIcs.SEA.2022.13
- Статус: **первоисточник** (полный текст, DROPS).
- Разд. 3.2: «conflict-packing» — набор P3, не пересекающихся по парам вершин («vertex-pair disjoint P3s»); размер набора — нижняя оценка. Упаковка P3 не может превысить |E|/2, поэтому авторы обобщают её до упаковки весовых функций (теорема 1) и применяют упаковку звёзд: звезде S_k с k листьями (k рёбер и C(k, 2) не-рёбер между листьями, то есть индуцированной) нужно не меньше k − 1 правок. Упаковка K_{a,b} даёт не меньше a(b − 1) правок. По качеству она близка к звёздам, но медленнее. За упаковкой P3 в cluster editing авторы отсылают к Hartung–Hoos [b4], за локальным поиском упаковки — к Gottesbüren и др. (SEA 2020, quasi-threshold editing).
- Это решатель KaPoCE: «Our solver won the exact track of the 2021 PACE challenge». Код: https://github.com/kittobi1992/cluster_editing. Zenodo: Bläsius T. и др. KaPoCE – An Exact and Heuristic Solver for the Cluster Editing Problem. 2021. DOI: 10.5281/zenodo.4892524. Авторы и их порядок взяты из DROPS и DataCite (Zenodo). В отчёте PACE та же команда перечислена с Gottesbüren первым.

**[b] Отчёт PACE 2021** — обзор, кто какую оценку применял.

Kellerhals L., Koana T., Nichterlein A., Zschoche P. The PACE 2021 Parameterized Algorithms and Computational Experiments Challenge: Cluster Editing // 16th International Symposium on Parameterized and Exact Computation (IPEC 2021) / ed. by P. A. Golovach, M. Zehavi (редакторы указаны в PDF статьи). Schloss Dagstuhl – Leibniz-Zentrum für Informatik, 2021. (LIPIcs; vol. 214). P. 26:1–26:18. DOI: 10.4230/LIPIcs.IPEC.2021.26.

- https://doi.org/10.4230/LIPIcs.IPEC.2021.26
- Статус: **первоисточник** (полный текст, DROPS).
- Разд. 4.1 «Strategies Used in the Submissions»: оценки строятся упаковкой непересекающихся подграфов. Почти все решатели строят упаковку «modification-disjoint induced P3's» (два P3 имеют не больше одной общей вершины). Gottesbüren и др. (1-е место, KaPoCE) и Bartier и др. (3-е место, PaSTEC) добавляют звёзды: каждой индуцированной K_{1,ℓ} нужно не меньше ℓ − 1 правок. Dirks и др. (4-е место) используют LP-релаксацию стандартной ILP-формулировки, ссылка [41] = Grötschel–Wakabayashi 1989.

**[c] Böcker, Briesemeister, Klau, Algorithmica 2011** — ранняя явная оценка через конфликтные тройки.

Böcker S., Briesemeister S., Klau G. W. Exact algorithms for cluster editing: evaluation and experiments // Algorithmica. 2011. Vol. 60, No. 2. P. 316–334. DOI: 10.1007/s00453-009-9339-7.

- https://doi.org/10.1007/s00453-009-9339-7 ; препринт авторов: https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/BoeckerEtAl_ExactAlgorithmsClusterEditing_Algorithmica_2011_preprint.pdf
- Статус: библиография — **DOI/Crossref** (онлайн 15.07.2009, в печати июнь 2011). Содержание — **по препринту авторов**, журнальная версия не читалась.
- В препринте три нижние оценки для взвешенной задачи. Третья, по словам авторов самая удачная: для множества CT рёберно-непересекающихся конфликтных троек («edge-disjoint conflict triples») сумма min{s(uv), s(uw), −s(vw)} по тройкам vuw ∈ CT — нижняя оценка. CT строится жадно. Звёзд в препринте нет. Термин авторов — «edge-disjoint». Наша трактовка: имеются в виду пары вершин, включая не-рёбра, то есть то же, что «vertex-pair disjoint» у Bläsius и др. и «modification-disjoint» в отчёте PACE.

### Дополнительно (по одной строке)

- [b1] Bläsius T. и др. PACE Solver Description: The KaPoCE Exact Cluster Editing Algorithm // IPEC 2021. LIPIcs 214. P. 27:1–27:3. DOI: 10.4230/LIPIcs.IPEC.2021.27. **Первоисточник**: разд. 4 — упаковки P3 обобщены на произвольные структуры, звёзды обходят предел |E|/2.
- [b2] Bläsius T. и др. PACE Solver Description: KaPoCE: A Heuristic Cluster Editing Algorithm // IPEC 2021. LIPIcs 214. P. 31:1–31:4. DOI: 10.4230/LIPIcs.IPEC.2021.31. **DataCite**, текст не читался.
- [b3] Bartier V., Bathie G., Bousquet N., Heinrich M., Pierron T., Prieto U. PACE Solver Description: PaSTEC – PAths, Stars and Twins to Edit Towards Clusters // IPEC 2021. LIPIcs 214. P. 29:1–29:4. DOI: 10.4230/LIPIcs.IPEC.2021.29. **Первоисточник**: P3, попарно пересекающиеся не больше чем по одной вершине, жадно расширяются до звёзд (K_{1,ℓ} → ℓ − 1). Для графов до 120 вершин — LP с «fractional stars».
- [b4] Hartung S., Hoos H. H. Programming by optimisation meets parameterised algorithmics: a case study for cluster editing // Learning and Intelligent Optimization (LION 9). Springer, 2015. (LNCS; vol. 8994). P. 43–58. DOI: 10.1007/978-3-319-19084-6_5. Библиография — **первоисточник** (Springer: LNCS 8994; Crossref: страницы). Использование упаковки P3 — **вторичные данные**: в аннотации об этом ничего нет, полный текст платный. По словам авторов [a], Hartung и Hoos строят максимальное по включению множество P3 эвристикой малой степени со случайными возмущениями.
- [b5] Li S., Pilipczuk M., Sorge M. Cluster editing parameterized above modification-disjoint P3-packings // STACS 2021. LIPIcs 187. P. 49:1–49:16. DOI: 10.4230/LIPIcs.STACS.2021.49. **DataCite**. Теоретическая работа: параметризация над размером такой упаковки.
- [b6] van Bevern R., Froese V., Komusiewicz C. Parameterizing edge modification problems above lower bounds // Theory of Computing Systems. 2018. Vol. 62, No. 3. P. 739–770. DOI: 10.1007/s00224-016-9746-5. **Crossref**. Теоретическая работа: параметризация над упаковкой P3, не пересекающихся по вершинам (по отчёту PACE).

### Справка: какая работа какую оценку использует

| Оценка | Где явно описана |
|--------|------------------|
| Упаковка конфликтных троек (P3), не пересекающихся по парам вершин | Böcker и др. 2011 (взвешенный вариант, жадно); Hartung–Hoos 2015 (по данным [a]); отчёт PACE 2021 («почти все решатели»); Bläsius и др. 2022 |
| Упаковка индуцированных звёзд K_{1,ℓ} (оценка ℓ − 1) | Bläsius и др. 2022 (с доказательством через упаковку весовых функций) и [b1]; Bartier и др. [b3]; отчёт PACE 2021 (1-е и 3-е места) |
| LP-релаксация с неравенствами треугольника | отчёт PACE 2021 (Dirks и др., ссылка на Grötschel–Wakabayashi) |
| Упаковка открытых клиньев, не пересекающихся по парам вершин, и LP MinSTC+ | Veldt 2022 (п. 13) |

## 13. Veldt

Veldt N. Correlation clustering via strong triadic closure labeling: fast approximation algorithms and practical lower bounds // Proceedings of the 39th International Conference on Machine Learning / ed. by K. Chaudhuri, S. Jegelka, L. Song, C. Szepesvari, G. Niu, S. Sabato. PMLR, 2022. (Proceedings of Machine Learning Research; vol. 162). P. 22060–22083.

- https://proceedings.mlr.press/v162/veldt22a.html ; arXiv:2111.10699 (первая версия называлась «Faster deterministic approximation algorithms for correlation clustering and cluster deletion»)
- Статус: библиография — **первоисточник** (PMLR). Содержание — **по arXiv v2**.
- В статье две нижние оценки для cluster editing. (1) Оптимум MinSTC+ не больше оптимума cluster editing; MinSTC+ — вершинное покрытие 3-однородного гиперграфа H, где гиперрёбра — открытые клинья. Автор решает LP-релаксацию (LP-STC+). Формулировка «покрытие клиньев» — наш пересказ этой оценки. (2) Комбинаторная оценка: максимальное по включению паросочетание в H — это набор открытых клиньев, не пересекающихся по парам вершин («node-pair disjoint»), и его размер ограничивает cluster editing снизу. Сам Veldt связывает упаковки открытых клиньев («bad triangle packings») с Bansal и др. 2004 и Ailon и др. 2008. Есть эксперименты на графах PACE 2021 и сравнение с KaPoCE.

## 14. Lamm и др. (KaMIS)

Lamm S., Sanders P., Schulz C., Strash D., Werneck R. F. Finding near-optimal independent sets at scale // Journal of Heuristics. 2017. Vol. 23, No. 4. P. 207–229. DOI: 10.1007/s10732-017-9337-x.

- https://doi.org/10.1007/s10732-017-9337-x
- Статус: **DOI/Crossref** (онлайн 23.05.2017, в печати август 2017). README KaMIS (https://github.com/KarlsruheMIS/KaMIS) приводит эту статью в BibTeX для цитирования.

## 15. Donath, Hoffman

Donath W. E., Hoffman A. J. Lower bounds for the partitioning of graphs // IBM Journal of Research and Development. 1973. Vol. 17, No. 5. P. 420–425. DOI: 10.1147/rd.175.0420.

- https://doi.org/10.1147/rd.175.0420
- Статус: **DOI/Crossref** (сентябрь 1973). Повторно сверено 2026-11-27 по `https://api.crossref.org/works/10.1147/rd.175.0420`: том 17, № 5, с. 420–425.
- Содержание статьи не читалось (платный доступ). С 2026-11-27 цитируется в разделе оценок как `\cite{DH73}` (теорема о числе рёбер между частями разбиения). Вид неравенства 2·cut ≥ Σ n_i λ_i(L + Diag z) − Σ z_j в статье выведен из теоремы 5 работы [HMPR95] (п. 19), а не взят из DH73; поэтому теорема th:dh дана со ссылкой на обе работы `\cite{DH73,HMPR95}`, а её вывод оформлен доказательством. Вторичное подтверждение: van Dam, Sotirov (п. 22, arXiv:1503.06595, разд. 3.1) пишут, что оценка [DH73] для разбиения графа на k частей содержит k собственных значений возмущённой матрицы Кирхгофа.

## 16. Shamir, Sharan, Tsur

Shamir R., Sharan R., Tsur D. Cluster graph modification problems // Discrete Applied Mathematics. 2004. Vol. 144, No. 1–2. P. 173–182. DOI: 10.1016/j.dam.2004.01.007.

- https://doi.org/10.1016/j.dam.2004.01.007
- Статус: **DOI/Crossref** (ноябрь 2004). Те же данные — в списках литературы отчёта PACE 2021 и Моршинина 2025.

## 17. Источники введения из рукописи PBILS (проверено 2026-11-25)

Записи взяты из списка литературы рукописи PBILS (в скобках номер в рукописи) и сверены по DOI с Crossref
(`https://api.crossref.org/works/<DOI>`). Где DOI нет, данные сверены со страницей издателя. В `references.tex` DOI
не печатаются, как и в остальных журнальных записях.

| Ключ | DOI | Как проверено | Расхождения с рукописью |
|------|-----|---------------|-------------------------|
| BSY99 [5] | 10.1089/106652799318274 | **DOI/Crossref** | В рукописи и в [IIM19] «Yakhimi», верно Yakhini |
| KKZ09 [6] | 10.1145/1497577.1497578 | **DOI/Crossref** | В рукописи No. 3, по Crossref No. 1 (март 2009). Crossref даёт название без подзаголовка, подзаголовок взят из рукописи |
| WL93 [7] | 10.1109/34.244673 | **DOI/Crossref** | Нет |
| KM86 [8] | 10.1007/BF00289116 | **DOI/Crossref** | В рукописи нет выпуска, по Crossref No. 3 (июнь 1986). В тексте рукописи «Kržánek», в её списке литературы верно Křivánek |
| CGW05 [9] | 10.1016/j.jcss.2004.10.012 | **DOI/Crossref** | Нет |
| ACN08 [10] | 10.1145/1411509.1411513 | **DOI/Crossref** | Нет. Crossref даёт название без подзаголовка «Ranking and clustering», он взят из рукописи и [IIM19] |
| CMSY15 [11] | 10.1145/2746539.2746604 | **DOI/Crossref** | Нет. STOC 2015, с. 219–228 |
| CLN22 [12] | 10.1109/FOCS54457.2022.00068 | **DOI/Crossref** | Нет |
| CLLN23 [13] | 10.1109/FOCS57990.2023.00065 | **DOI/Crossref** | Нет |
| CCLLNV24 [14] | 10.1145/3618260.3649749 | **DOI/Crossref**; оценка по странице arXiv:2404.17509 | Библиографических расхождений нет. Версия STOC 2024 и рукопись заявляют 1,437. В arXiv:2404.17509v3 (31.10.2025) авторы пишут, что в доказательстве 1,437 есть пробел, и доказывают 1,485. В статье указано 1,485, в записи добавлена ссылка на v3 |
| BCCGM25 [15] | нет | **первоисточник**: страница PMLR https://proceedings.mlr.press/v267/behnezhad25a.html (PMLR 267, с. 3473–3499, ICML 2025) | Нет. В аннотации сказано только «3 − ε₀». Оценка 2,997 в среднем проверена по тексту arXiv:2404.06797v3, теорема 2 |
| ABJ18 [16] | 10.1007/978-3-319-77404-6_2 | **DOI/Crossref**; том LNCS 10807 по странице сборника Springer | Нет |
| Hol92 [19] | 10.7551/mitpress/1090.001.0001 | **DOI/Crossref** (MIT Press, 1992) | Нет. Crossref даёт название без подзаголовка, подзаголовок взят из рукописи |
| GH88 [21] | 10.1023/A:1022602019183 | **DOI/Crossref** | В рукописи нет выпуска, по Crossref No. 2–3 (октябрь 1988) |
| MG95 [20] | нет | Том 9, выпуск 3 по странице журнала Complex Systems (https://www.complex-systems.com/abstracts/v09_i03_a02/). Год и страницы 193–212 только по рукописи | В рукописи нет выпуска |
| CHW99 [22] | 10.1016/S0898-1221(99)00090-5 | **DOI/Crossref** | Нет |
| Ges05 [23] | 10.1186/1471-2105-6-289 | **DOI/Crossref** и Europe PMC | В рукописи «V. Gesù», «G. Bosco». По Crossref и Europe PMC фамилии Di Gesú и Lo Bosco. Номер 289 — номер статьи, а не выпуск |
| Zha08 [24] | 10.1109/CEC.2008.4631230 | **DOI/Crossref** | Нет. В Crossref имена авторов записаны одной строкой, инициалы взяты из рукописи |
| ARKM14 [25] | 10.1145/2576768.2598284 | **DOI/Crossref** | Нет |
| MC18 [26] | 10.1007/978-3-319-91086-4_9 | **DOI/Crossref**; редакторы Gendreau, Potvin и том ISOR 272 по Crossref и странице книги Springer | В рукописи 2018 и нет DOI. Глава вышла онлайн 21.09.2018, год книги 2019. В записи стоит 2019, ключ оставлен MC18 |
| Ike25 [27] | 10.1016/j.swevo.2025.102060 | **DOI/Crossref** | Нет. 102060 — номер статьи |
| HFS25 [28] | 10.1137/1.9781611978339.7 | **DOI/Crossref** (SIAM, ALENEX 2025) | Нет |
| VAL98 [29] | 10.1016/S0305-0548(97)00093-2 | **DOI/Crossref** | Нет |
| LMS03 [30] | 10.1007/0-306-48056-5_11 | **DOI/Crossref**; редакторы Glover, Kochenberger, год 2003 по записи книги 10.1007/b101874; том ISOR 57 по странице книги Springer | В рукописи нет DOI. У записи главы в Crossref нет даты |
| APR12 [31] | 10.1145/2330163.2330213 | **DOI/Crossref** | Нет |
| SGTK22 [32] | 10.1109/TASE.2021.3097778 | **DOI/Crossref** | Нет |
| CK23 [33] | 10.1007/978-3-031-49611-0_1 | **DOI/Crossref**; том LNCS 14461 по странице сборника Springer | В рукописи нет тома LNCS. Онлайн 09.12.2023, год тома 2024. В записи стоит 2024, как у HH18, ключ оставлен CK23 |

Названия в Crossref местами искажены (`&amp;`, «CorrelationClustering» без пробела в CMSY15), в записях они исправлены.

Факты введения об NP-трудности и схеме [GG06] (проверено 2026-11-25):
- NP-трудность задачи с ровно k кластерами при любом фиксированном k ≥ 2 доказана в [SST04]. Аннотация версии WG 2002
  (LNCS 2573, DOI 10.1007/3-540-36379-3_33) на странице https://cris.tau.ac.il/en/publications/cluster-graph-modification-problems/
  (**вторичные данные**: аннотация на странице репозитория Тель-Авивского университета, страница Springer не
  открылась): «When the desired solution must contain exactly p clusters, we show that Cluster Editing is NP-complete
  for every p ≥ 2». То же подтверждает PDF [GG06] (см. ниже), который прочитан.
- [GG06], PDF статьи: задачи MinDisAgree[k] и MaxAgree[k] определены через наибольшее допустимое число кластеров
  («the maximum number of clusters that we are allowed to use is stipulated to be a fixed constant k», с. 250), то есть
  для не более чем k кластеров. В п. 1.1 (с. 251) и разд. 2 (с. 252–253) сказано, что NP-трудность при каждом
  фиксированном k ≥ 2 доказана в [17] = SST, а редукция [BBC04] «does not yield any hardness when the number of
  clusters is a fixed constant k» (с. 252). Там же дано более простое доказательство для MinDisAgree[k] (теорема 2.2,
  с. 254). Сноска 1 на с. 252: схемы рандомизированные, оценка выполняется с высокой вероятностью. Поэтому во введении
  NP-трудность при фиксированном числе кластеров приписана [SST04] и [GG06], а схема [GG06] отнесена к задаче с
  ограниченным числом кластеров и названа рандомизированной.
- В рукописи PBILS (§1.1) и в [IIM19] (введение) NP-трудность задачи с ровно k кластерами приписана [BBC04], а схема
  [GG06] отнесена к задаче GCk с ровно k кластерами. Это противоречит [GG06] и [SST04]; во введении статьи использованы
  первоисточники.
- NP-трудность задач с двумя и с не более чем двумя кластерами на кубических графах доказана в [AIKT06] (по [IIM19]).

## 18. Ильев, Моршинин (доклад 2026)

Ильев В. П., Моршинин А. В. (2k − 1)-приближённый алгоритм для одной задачи кластеризации вершин графа. Доклад. Омск, 2026.

- Опубликованных тезисов нет, проверять нечего.
- С 2026-11-26 в статье не цитируется: алгоритм N≤k убран из статьи по замечанию соавтора, запись `\bibitem{IM26}` удалена из `references.tex`.

## 19. Helmberg, Rendl, Mohar, Poljak (проверено 2026-11-27)

Helmberg C., Rendl F., Mohar B., Poljak S. A spectral approach to bandwidth and separator problems in graphs // Linear and Multilinear Algebra. 1995. Vol. 39, No. 1–2. P. 73–90. DOI: 10.1080/03081089508818381.

- Ключ `HMPR95`. Статус: библиография — **DOI/Crossref** (июль 1995). Страница Taylor & Francis вернула 403.
- Порядок авторов: Crossref и OpenAlex — Helmberg, Rendl, Mohar, Poljak (взят он). В PDF препринта и в версии IPCO 1993 (Erice, с. 183–194, по zbMATH) — Helmberg, Mohar, Poljak, Rendl.
- Содержание — **по препринту** (PDF, 19 с.). Теорема 5: для симметричных A порядка n и B порядка k ≤ n минимум tr(AXBXᵀ) при XᵀX = I_k равен минимуму Σ λ_i(B) λ_φ(i)(A) по инъекциям φ; авторы называют её вариантом неравенства Хоффмана–Виландта. Номер теоремы в журнальной версии не сверен, поэтому в статье ссылка дана без номера.

## 20. Frieze, Jerrum (проверено 2026-11-27)

Frieze A., Jerrum M. Improved approximation algorithms for MAX k-CUT and MAX BISECTION // Algorithmica. 1997. Vol. 18, No. 1. P. 67–81. DOI: 10.1007/BF02523688.

- Ключ `FJ97`. Статус: библиография — **DOI/Crossref** (май 1997).
- Содержание — **по препринту авторов** (https://www.math.cmu.edu/~af1p/Texfiles/cuts.pdf, «June 1994; revised June 1995»). Разд. 2: переменная, принимающая k значений, моделируется векторами a_1, …, a_k — вершинами правильного симплекса с a_i·a_j = −1/(k − 1) при i ≠ j (формула (2)); в релаксации добавлено условие v_i·v_j ≥ −1/(k − 1). Этим вложением в статье доказывается утверждение pr:sign.

## 21. Mohar, Poljak (проверено 2026-11-27)

Mohar B., Poljak S. Eigenvalues and the max-cut problem // Czechoslovak Mathematical Journal. 1990. Vol. 40, No. 2. P. 343–352. DOI: 10.21136/CMJ.1990.102386.

- Ключ `MP90`. Статус: библиография — **DOI/Crossref**. Содержание — **вторичные данные**: по van Dam, Sotirov (п. 22) в этой работе получена оценка максимального разреза через наибольшее собственное значение матрицы Кирхгофа; при k = 2 она совпадает с оценкой их теоремы 3. Сама статья не читалась.

## 22. van Dam, Sotirov (проверено 2026-11-27)

van Dam E. R., Sotirov R. New bounds for the max-k-cut and chromatic number of a graph // Linear Algebra and its Applications. 2016. Vol. 488. P. 216–234. DOI: 10.1016/j.laa.2015.09.043.

- Ключ `vDS16`. Статус: библиография — **DOI/Crossref** (январь 2016). Содержание — **по arXiv:1503.06595** (PDF): теорема 3 — оптимум релаксации (5) (tr Y = n, kY − 11ᵀ ⪰ 0) равен n(k − 1)/(2k)·λ_max(L); авторы называют её первой оценкой максимального k-разреза через собственное значение при k > 2 и обобщением оценки Mohar–Poljak. Номер теоремы в журнальной версии не сверен, в статье ссылка без номера.

## 23. SciPy (проверено 2026-11-27)

Virtanen P., Gommers R., Oliphant T. E. et al. SciPy 1.0: fundamental algorithms for scientific computing in Python // Nature Methods. 2020. Vol. 17, No. 3. P. 261–272. DOI: 10.1038/s41592-019-0686-2.

- Ключ `Vir20`. Статус: **DOI/Crossref** (112 авторов, в записи первые три и «et al.»). Спектральные оценки считались SciPy 1.14.1 (`scipy.linalg.eigh`, `scipy.sparse.linalg.eigsh`).

## 24. Lanczos (проверено 2026-11-27)

Lanczos C. An iteration method for the solution of the eigenvalue problem of linear differential and integral operators // Journal of Research of the National Bureau of Standards. 1950. Vol. 45, No. 4. P. 255–282. DOI: 10.6028/jres.045.026.

- Ключ `Lan50`. Статус: **DOI/Crossref** (`https://api.crossref.org/works/10.6028/jres.045.026`: том 45, № 4, начальная страница 255, октябрь 1950). Конечная страница 282: PDF статьи на сайте NIST (`https://nvlpubs.nist.gov/nistpubs/jres/045/jresv45n4p255_A1b.pdf`) содержит 28 страниц, 255–282.
- В статье цитируется в п. «Трудоёмкость вычисления оценок» как источник метода Ланцоша.

## 25. Lehoucq, Sorensen, Yang (ARPACK, проверено 2026-11-27)

Lehoucq R. B., Sorensen D. C., Yang C. ARPACK users' guide: solution of large-scale eigenvalue problems with implicitly restarted Arnoldi methods. Philadelphia: SIAM, 1998. DOI: 10.1137/1.9780898719628.

- Ключ `LSY98`. Статус: **DOI/Crossref** (монография SIAM, 1998, ISBN 9780898714074). Место издания (Philadelphia) в Crossref не указано, взято из ссылки [2] документации `scipy.sparse.linalg.eigsh` (SciPy 1.14.1).
- Содержание — **по документации SciPy**: `eigsh` вызывает функции ARPACK, реализующие метод Ланцоша с неявными перезапусками, а при заданном `sigma` работает в режиме со сдвигом и обращением. Само руководство не читалось. В статье цитируется в п. «Условия» раздела эксперимента.

## 26. Источники модели зашумлённых кластерных графов (проверено 2026-11-27)

Модель эксперимента: n вершин делятся на c кластеров, внутри кластеров все пары смежны, между кластерами смежных пар нет, затем каждая пара независимо меняется с вероятностью q. dblp не открылся (защита от ботов), поэтому выходные данные сверены по Crossref. В задаче CE≤k при k = c посаженное разбиение допустимо, поэтому f_pl ≥ OPT; для этого ссылка не нужна. Ни одна из трёх работ не рассматривает ограничение на число кластеров.

### 26а. Ben-Dor, Shamir, Yakhini

Запись `BSY99` уже была в `references.tex` (п. 17), вторую не добавляли. Crossref (`https://api.crossref.org/works/10.1089/106652799318274`) повторно дал том 6, № 3–4, с. 281–297, октябрь 1999.

- Полный текст не прочитан. Страница ACM с версией RECOMB 1999 (DOI 10.1145/299432.299448) и Academia.edu с техотчётом HPL-98-190 вернули 403, страницы курса UW требуют входа.
- Аннотация (PubMed, PMID 10582567): **первоисточник**. Авторы задают стохастическую модель ошибок на входе и доказывают, что в ней алгоритм с высокой вероятностью восстанавливает кластерную структуру за время O(n²(log n)^c).
- Вид модели: **вторичные данные**. Диссертация R. Sharan (Тель-Авивский университет, 2002, руководитель R. Shamir), разд. 6.4.4: правильная структура задана кластерным графом, затем для каждой пары вершин независимо, с одной вероятностью, ребро удаляется или добавляется; если размер каждого кластера не меньше cn при константе c > 0, алгоритм решает задачу с высокой вероятностью. Символ вероятности при извлечении текста потерян. Makarychev, Makarychev, Vijayaraghavan (arXiv:1406.5667) тоже пишут, что в модели Ben-Dor и др. метка каждой пары меняется с вероятностью ε независимо. Название «corrupted clique graph» взято из конспекта лекций курса Шамира (https://cs.tau.ac.il/~rshamir/algmb/00/scribe00/html/lec12/node5.html). Порог на вероятность известен нам только из конспектов, в статье его не приводим.

### 26б. Mathieu, Schudy

Mathieu C., Schudy W. Correlation clustering with noisy input // Proceedings of the Twenty-First Annual ACM-SIAM Symposium on Discrete Algorithms (SODA 2010). SIAM, 2010. P. 712–728. DOI: 10.1137/1.9781611973075.58.

- https://doi.org/10.1137/1.9781611973075.58
- Ключ `MS10`. Библиография: **DOI/Crossref** (издатель SIAM, дата 17.01.2010). Страница SIAM вернула 403.
- Содержание: **по аннотации** из OpenAlex (`https://api.openalex.org/works/doi:10.1137/1.9781611973075.58`), полный текст не прочитан. Модель полуслучайная: берётся произвольное разбиение вершин, каждая пара независимо портится с вероятностью p, затем противник задаёт значения испорченных пар как хочет. Наша модель получается, если противник меняет каждую испорченную пару (p = q). При p ≤ 1/2 − n^{−1/3} алгоритм авторов (релаксация полуопределённого программирования и округление) находит кластеризацию со значением не больше (1 + O(n^{−1/6}))·OPT. При больших кластерах он восстанавливает посаженное разбиение точно; порог на размер кластеров в тексте аннотации из OpenAlex искажён («at least1»), в статье его не приводим. При p ≤ n^{−δ/60} алгоритм восстанавливает кластеры размера не меньше 3150/δ и выдаёт сертификат того, что они входят в любое оптимальное решение. Число кластеров не ограничено.

### 26в. Joachims, Hopcroft

Joachims T., Hopcroft J. Error bounds for correlation clustering // Proceedings of the 22nd International Conference on Machine Learning (ICML 2005). Bonn: ACM Press, 2005. P. 385–392. DOI: 10.1145/1102351.1102400.

- https://doi.org/10.1145/1102351.1102400 ; PDF: https://icml.cc/Conferences/2005/proceedings/papers/049_Error_JoachimsHopcroft.pdf
- Ключ `JH05`. Библиография: **DOI/Crossref** (ACM Press, ICML '05, Бонн, 7–11.08.2005); страницы совпадают с https://mlanthology.org/icml/2005/joachims2005icml-error.
- Содержание: **первоисточник** (PDF статьи, 8 с.). Определение 1, разд. 3 (обобщённая модель посаженного разбиения): веса пар независимы и лежат в [a, b]; средний вес пары внутри кластера истинного разбиения не меньше μ₊ > 0, между кластерами не больше μ₋ < 0; число и размеры кластеров произвольны. Следствие 1: пара внутри кластера смежна с вероятностью не меньше p₊, пара из разных кластеров — не больше p₋ < p₊. Теорема 1: P(Err(Ŝ, S*) ≥ ε) ≤ exp(n ln n − 2εn(n − 1)μ²/(b − a)²), где Ŝ — оптимальное решение корреляционной кластеризации без ограничения на число кластеров, Err — доля пар, по-разному разделённых в Ŝ и S*, μ = min{μ₊, −μ₋}. Разд. 5.2: если число кластеров фиксировано и они растут пропорционально n, доля неверно отнесённых вершин стремится к нулю.
- Наш вывод (в статье JH05 его нет). Наша модель — частный случай с весами ±1: a = −1, b = 1, μ = 1 − 2q при q < 1/2. Граница теоремы 1 меньше единицы только при ε > 2 ln n / ((n − 1)(1 − 2q)²). При q = 0,4 правая часть больше 1 для n = 40 (граница ничего не даёт), около 0,35 для n = 1000 и около 0,085 для n = 5000. Объединение по всем разбиениям в доказательстве покрывает и разбиения не более чем на k частей, поэтому при k = c та же граница верна для оптимума CE≤k. Работу цитируем как источник модели, а не как гарантию близости посаженного разбиения к оптимуму на графах эксперимента.

## 27. Источники к ЛП+ и спектральным оценкам (проверено 2026-11-28)

### 27а. Chopra, Rao 1993

Chopra S., Rao M. R. The partition problem // Mathematical Programming. 1993. Vol. 59, No. 1. P. 87–115. DOI: 10.1007/BF01581239.

- https://doi.org/10.1007/BF01581239
- Ключ `CR93`. Библиография: **DOI/Crossref** (март 1993, выпуск «1-3») и страница Springer (поступила 17.04.1989, исправлена 13.06.1991, выпуск март 1993, citation_issue 1); zbMATH Open: Math. Program. 59, No. 1 (A), 87–115. Полный текст закрыт (Springer, OpenAlex: closed), не прочитан.
- Аннотация (Springer): **первоисточник**. Несколько вариантов задачи k-разбиения, их формулировки ЦЛП, размерности многогранников, базовые и другие фасеты.
- Рецензия zbMATH (H. Noltemeier): **вторичные данные**. Задача GPP1(k) — разбить вершины на r ≤ k частей с наименьшим весом рёбер между частями; для неё исследованы неравенства неотрицательности, циклов, кликовые, колёс и двойных колёс. В рецензии неравенство названо кликовым, без слова «обобщённое».
- Вид неравенства: **вторичные данные**, по FL17 (п. 27б) и Fairbrother, Letchford, Briggs (п. 27б); у обеих работ общие авторы, независимый источник с формулой открыть не удалось (см. CR95 ниже). При y_uv = 1, если u и v в одной части, для клики C с t = ⌊|C|/k⌋, r = |C| mod k выполнено Σ_{u,v∈C} y_uv ≥ r·C(t+1, 2) + (k − r)·C(t, 2). При y = 1 − x это неравенство (6) статьи, так как правая часть равна B_k(|C|). В формулировке только через переменные пар граф дополняется до полного, и неравенство записывается для любого множества C. Модель (3)–(5) статьи — эта формулировка Chopra и Rao при y = 1 − x: (4) — неравенства транзитивности, (5) — кликовые неравенства для k + 1 вершин, частный случай общего при |C| = k + 1 (B_k(k + 1) = 1). Фасеты: при k ≥ 3, t ≥ 1 и r ≠ 0. При r = 0 неравенство не фасетное: Fairbrother, Letchford, Briggs (лемма 3.1) ссылаются на CR93.
- Наш вывод (в источниках его нет). Если k делит n, неравенство (6) для S = V равно среднему неравенств (6) для n множеств V∖{v} (проверено алгебраически и перебором для k ≤ 7, n < 60). В ЛП+ этих неравенств нет, поэтому (6) для S = V в ЛП+ не лишнее. Пример раздела (6 вершин, k = 2) как раз имеет r = 0.
- Номер утверждения или раздела в CR93 не сверен, ссылка в статье без номера. Название «обобщённое кликовое неравенство» в CR93 не подтверждено: у Fairbrother, Letchford, Briggs — generalised clique inequalities, у Wang, Hijazi (arXiv:1709.00485v2, разд. 2) — general clique inequalities, у FL17 и в рецензии zbMATH — clique inequalities.

### 27б. Fairbrother, Letchford 2017; Fairbrother, Letchford, Briggs

Fairbrother J., Letchford A. N. Projection results for the k-partition problem // Discrete Optimization. 2017. Vol. 26. P. 97–111. DOI: 10.1016/j.disopt.2017.08.001.

- Ключ `FL17` (если ссылаться). Библиография: **DOI/Crossref** (ноябрь 2017) и zbMATH Open (Zbl 1387.90213). Содержание: **первоисточник**, PDF журнальной версии на странице автора (https://www.lancaster.ac.uk/staff/letchfoa/articles/2017-kpp-projection.pdf, 15 с.).
- Разд. 1: k-PP — разбиение V не более чем на k частей с наименьшим весом рёбер внутри частей. Разд. 2.1, формула (8): кликовые неравенства Chopra и Rao в виде п. 27а; по Chopra и Rao они фасетны при k ≥ 3, t ≥ 1, r ≠ 0. Разд. 2.2: формулировка только через переменные пар (13)–(16) на полном графе K_n с фиктивными рёбрами нулевого веса; (14) — транзитивность, (15) — неравенство для k + 1 вершин, по словам авторов частный случай (8); неравенства (8), содержащие только y, верны и для этой формулировки. Приложение A: по Chopra и Rao кликовое неравенство обращается в равенство ровно тогда, когда каждая часть содержит t или t + 1 вершин клики.

Fairbrother J., Letchford A. N., Briggs K. A two-level graph partitioning problem arising in mobile wireless communications. arXiv:1705.08773v1. 2017. Журнальная версия: Computational Optimization and Applications. 2018. Vol. 69, No. 3. P. 653–676. DOI: 10.1007/s10589-017-9967-9 (Crossref; не открывалась, номера разделов в ней не сверены).

- Содержание: **по arXiv v1** (PDF, 23 с.). Разд. 2.2: две формулировки Chopra и Rao, (5) — кликовые неравенства для k + 1 вершин, (6) — транзитивность. Разд. 2.3, формула (7): обобщённые кликовые неравенства в виде п. 27а; в формулировке через переменные пар они задаются для любого C ⊆ V с |C| > k, так как в полном графе любое множество вершин — клика; при k ≥ 3 и r ≠ 0 фасетны; при |C| = k + 1 совпадают с (5). Разд. 2.4: по CR93 разделение для них NP-трудно.

### Chopra, Rao 1995 (не цитируется)

Chopra S., Rao M. R. Facets of the k-partition polytope // Discrete Applied Mathematics. 1995. Vol. 61, No. 1. P. 27–48. DOI: 10.1016/0166-218X(93)E0175-X.

- Не цитируется. Библиография: **DOI/Crossref** (июль 1995; лицензия CC BY-NC-ND с 05.04.2000, открытый архив Elsevier). ScienceDirect вернул проверку на робота (curl) и 403 (WebFetch), полный текст не прочитан.
- Аннотация (OpenAlex): **вторичные данные**. Многогранник P_{k,n} — выпуклая оболочка множеств рёбер полного графа, разрезанных r-разбиениями при r ≤ k, k ≥ 3; обобщены гиперметрические неравенства и неравенства циклов, неравенство антисети фасетно, процедуры подъёма фасет. То есть Chopra и Rao работают с полным графом и не более чем k частями, переменные — индикаторы разрезанных рёбер (x статьи, а не y = 1 − x). Ориентация переменных в самой CR93 не сверена; на вид неравенства она не влияет.
- Независимые от Fairbrother и Letchford источники с формулой (Ghaddar, Anjos, Liers 2011, препринт на kups.ub.uni-koeln.de; de Sousa, Anjos, Le Digabel, PDF на core.ac.uk) не открылись: проверка на робота.

### 27в. Delorme, Poljak 1993

Delorme C., Poljak S. Laplacian eigenvalues and the maximum cut problem // Mathematical Programming. 1993. Vol. 62, No. 3. P. 557–574. DOI: 10.1007/BF01585184.

- Ключ `DP93`. Библиография: **DOI/Crossref** (февраль 1993) и страница Springer (поступила 30.08.1990, исправлена 03.02.1993); выпуск — по zbMATH Open (см. таблицу расхождений). Полный текст закрыт, не прочитан.
- Аннотация (Springer): **первоисточник**. Верхняя оценка φ(G) максимального разреза взвешенного графа через собственные значения; φ не хуже 1,131·mc(G) на планарных и слабо двудольных графах с неотрицательными весами; двойственная характеризация φ; φ вычисляется за полиномиальное время с любой точностью.
- Вид оценки: **вторичные данные**, по Goemans, Williamson (п. 27д), разд. 4.3, лемма 4.3.1: для u с Σu_i = 0 величина (n/4)·λ_max(L + diag(u)) не меньше максимального разреза; оценка Delorme и Poljak — инфимум по таким u.

### 27г. Poljak, Rendl 1995

Poljak S., Rendl F. Nonpolyhedral relaxations of graph-bisection problems // SIAM Journal on Optimization. 1995. Vol. 5, No. 3. P. 467–487. DOI: 10.1137/0805024.

- Ключ `PR95`. Библиография: **DOI/Crossref** (август 1995, онлайн 13.07.2006) и zbMATH Open (Zbl 0838.90130). Свободного полного текста не нашли, не прочитан.
- Аннотация (Crossref, депонирована SIAM): **первоисточник**. Задача деления графа на две части заданных размеров; две нижние оценки через релаксацию векторов инцидентности разрезов по вершинам и по рёбрам; обе дают одну оценку; аналогичный результат для максимального разреза.
- Равносильность оценки Delorme и Poljak (собственное значение со сдвигом диагонали) и релаксации полуопределённого программирования для максимального разреза: **вторичные данные**, Goemans, Williamson (п. 27д), введение и разд. 4.3 приписывают её [Poljak, Rendl 1995a] = эта статья. Burer, Monteiro (п. 27е), разд. 4.2, ссылаются на неё как на предшественницу релаксации максимального разреза. Только k = 2; для k > 2 и для pr:sign источник ничего не утверждает.

### 27д. Goemans, Williamson 1995

Goemans M. X., Williamson D. P. Improved approximation algorithms for maximum cut and satisfiability problems using semidefinite programming // Journal of the ACM. 1995. Vol. 42, No. 6. P. 1115–1145. DOI: 10.1145/227683.227684.

- Ключ `GW95` (если ссылаться). Библиография: **DOI/Crossref** (ноябрь 1995) и zbMATH Open (Zbl 0885.68088). Содержание: **первоисточник**, PDF журнальной версии (https://math.mit.edu/~goemans/PAPERS/maxcut-jacm.pdf, 31 с.).
- Разд. 4.3: оценка Delorme и Poljak [1993b] = DP93 (лемма 4.3.1 и задача (EIG)); равносильность (EIG) и релаксации (SD) установлена Poljak и Rendl [1995a] = PR95; в том же разделе авторы выводят её заново через двойственную задачу (D).

### 27е. Burer, Monteiro 2003

Burer S., Monteiro R. D. C. A nonlinear programming algorithm for solving semidefinite programs via low-rank factorization // Mathematical Programming. Ser. B. 2003. Vol. 95, No. 2. P. 329–357. DOI: 10.1007/s10107-002-0352-8.

- Ключ `BM03`. Библиография: **первоисточник**, PDF журнальной версии на странице второго автора (https://sites.gatech.edu/renato-monteiro/files/2021/02/lowrank.pdf): в шапке Math. Program., Ser. B 95: 329–357 (2003); поступила 22.03.2001, принята 30.08.2002, онлайн 09.12.2002. Crossref и zbMATH Open (Zbl 1030.90077, No. 2 (B)) дают те же данные.
- Содержание: замена X = RRᵀ с прямоугольной R наименьшего ранга, при котором задача равносильна исходной (аннотация). Разд. 2.1, теорема 1 (Barvinok, Pataki): если допустимое множество имеет крайнюю точку, есть оптимальное решение ранга r с r(r + 1)/2 ≤ m, где m — число ограничений-равенств. Разд. 4.2: релаксация максимального разреза (17) с diag(X) = e, X ⪰ 0; после замены ограничения означают единичные нормы строк R, и задача сводится к задаче без ограничений (18).

Дополнение к п. 20 (Frieze, Jerrum), проверено 2026-11-28 по тому же препринту (разд. 2, формула (3), а не журнальная версия): в SDP_k векторы v_j единичные, то есть Y_jj = 1, и добавлено v_i·v_j ≥ −1/(k − 1) при i ≠ j; авторы отмечают, что в форме CP (Y ⪰ 0, Y_jj = 1) это линейное ограничение Y_ij ≥ −1/(k − 1).

### 27ж. Knyazev 2001

Knyazev A. V. Toward the optimal preconditioned eigensolver: locally optimal block preconditioned conjugate gradient method // SIAM Journal on Scientific Computing. 2001. Vol. 23, No. 2. P. 517–541. DOI: 10.1137/S1064827500366124.

- Ключ `Kny01`. Библиография: **DOI/Crossref** (проверено 2026-11-29: название, автор, журнал, том 23, выпуск 2, страницы 517–541, 2001). Метод LOBPCG; в SciPy — `scipy.sparse.linalg.lobpcg`, применён для λ₁(J + Diag z) на четырёх графах, где ARPACK не сошёлся.

## Добавлено 2026-12-04 (введение: прикладной смысл ограничения на k, большие графы; проверено агентами по страницам)

### 28а. Ильев, Фридман 1982

Ильев В. П., Фридман Г. Ш. К задаче аппроксимации графами с фиксированным числом компонент // Доклады АН СССР. 1982. Т. 264, № 3. С. 533–538.

- Ключ `IF82`. **Первоисточник**: https://www.mathnet.ru/rus/dan45307 и PDF статьи (поступила 23.10.1980). Фраза с. 533 (по изображению страницы): «Задача аппроксимации графов является одной из формализаций задачи агрегирования больших систем взаимосвязанных объектов». Теорема B о не более чем k компонентах приписана там И. Томеску (1973, 1974).

### 28б. Aref, Neal 2021

Aref S., Neal Z. P. Identifying hidden coalitions in the US House of Representatives by optimally partitioning signed networks based on generalized balance // Scientific Reports. 2021. Vol. 11. Art. 19939. DOI: 10.1038/s41598-021-98139-w.

- Ключ `AN21`. **Первоисточник**: https://www.nature.com/articles/s41598-021-98139-w (открытый доступ). Цитата: «intra-cluster negative and inter-cluster positive edges (frustrated edges), where k is selected in advance».

### 28в. Pan et al. 2015

Pan X., Papailiopoulos D., Oymak S., Recht B., Ramchandran K., Jordan M. I. Parallel correlation clustering on big graphs // Advances in Neural Information Processing Systems. 2015. Vol. 28.

- Ключ `Pan15`. **Первоисточник**: страница и PDF NeurIPS (страниц и DOI у тома нет). Эксперименты на графах с 10^7–10^8 вершинами и около 10^9 рёбер (WebBase-2001, IT-2004); цитата «our algorithms can cluster billion-edge graphs in under 5 seconds on 32 cores».

### 28г. Shi et al. 2021

Shi J., Dhulipala L., Eisenstat D., Łącki J., Mirrokni V. Scalable community detection via parallel correlation clustering // Proceedings of the VLDB Endowment. 2021. Vol. 14, No. 11. P. 2305–2313. DOI: 10.14778/3476249.3476282.

- Ключ `Shi21`. **Первоисточник**: https://www.vldb.org/pvldb/vol14/p2305-shi.pdf. Цитата: «scale to large data sets of billions of edges».

### 28д. Levorato et al. 2017

Levorato M., Drummond L., Figueiredo R., Frota Y. A distributed GPU-based correlation clustering algorithm for large-scale signed social networks // Anais do XVIII Simpósio em Sistemas Computacionais de Alto Desempenho (SSCAD 2017). SBC, 2017. P. 280–291. DOI: 10.5753/wscad.2017.256.

- Ключ `LDFF17`. **Первоисточник**: https://sol.sbc.org.br/index.php/sscad/article/view/256 и Crossref. Итеративный локальный поиск на GPU; наибольший граф — 10^6 вершин и 8·10^6 рёбер.

### Удалены ссылки на данные (2026-12-04)

В `PKDBP23`, `BPP25`, `RAS21`, `RS20` убраны «Данные: …» (GitHub, Zenodo): данные описаны в самих статьях. Веб-адреса оставлены только у источников без журнальной публикации: OSM, Netzschleuder (`Pei`), CAIDA, Mobility Database (`GTFSspb`, `GTFSmsk`), дампы Wikimedia (`WMF`).
