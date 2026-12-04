// Приближённые алгоритмы задачи CE≤k на окрестностях вершин: N¹ₖ (Ильев, Ильева, Навроцкая, ДАИО 2011, т. 18, № 1,
// процедура P(G, k), оценка 3^(k−1)), A2 при k = 3 (Ильев, Ильева, Моршинин, ПДМ 2019, № 45, оценка 6 − 12/n) и N≤k
// (Ильев, Моршинин, доклад 2026, оценка 2k − 1; в статье не используется). N¹ₖ и N≤k возвращают ближайший к G граф
// среди K(v_1, …, v_t): опорные v_j попарно несмежны, V_j = N[v_j] \ (V_1 ∪ … ∪ V_{j−1}), последний кластер — остаток.
// N≤k берёт наборы длины 0 … k − 1 (длина 0 — K_n), N¹ₖ — те, на которых останавливается рекурсия P(G, i).
// A2 перебирает пары (u, v) с v ≠ u, в том числе v ∈ N(u) (тогда v вынимается из N[u]), и K_n.
// Перебор — обход в глубину по опорным. ρ кандидата — сумма вкладов кластеров, вклад кластера N_R[w] считается по
// степеням и треугольникам в G[R] (R — непокрытые вершины), так что узел обходится за время подсчёта треугольников.
// Сборка: g++ -O2 -std=c++17 -fopenmp -march=native approx.cpp -o approx; cl /O2 /std:c++17 /EHsc /openmp approx.cpp.
// Без -march=native (или -mpopcnt) PopCount не становится командой popcnt, и N¹ₖ и A2 считают в 2–4 раза дольше.
#include <atomic>
#include <cstdio>
#include <cstring>

#include "compare_graph.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

constexpr double kBitsetBytesLimit = 8e9;  // больше — только списки смежности
constexpr int kRootChunk = 64;             // вершин на порцию при параллельном подсчёте в корне

// ---------- узел перебора: остаток R и его степени, треугольники, объёмы ----------

struct Level {
  std::vector<int> members;     // вершины R
  std::vector<char> in;         // признак v ∈ R (режим списков)
  std::vector<uint64_t> rbits;  // R битами (битовый режим)
  std::vector<int> d;           // d_R(v)
  std::vector<i64> t;           // треугольники G[R] при v (в битовом режиме сначала вдвое больше)
  std::vector<i64> vol;         // Σ d_R по соседям v в R
  i64 edges = 0;                // m_R
};

struct Search {
  const Graph& g;
  int k;
  bool full;  // N≤k: кандидаты во всех узлах
  bool a2;    // A2: пары опорных, вторая может лежать в N(u)
  bool use_bits;
  double deadline;
  std::atomic<bool> stopped{false};  // лимит времени: флаг только поднимается
};

struct Worker {
  std::vector<Level> levels;
  std::vector<uint32_t> mark;  // метки соседей для подсчёта треугольников списками
  uint32_t tag = 0;
  std::vector<int> pivots;
  i64 best = kInf;
  i64 best_key = kInf;  // A2: при равном ρ берётся меньший номер пары u · n + v, у K_n номер −1
  bool best_carve = false;  // A2: вторая опорная вынута из N[u]
  std::vector<int> best_pivots;
  i64 nodes = 0;
  void Offer(i64 cost, int extra = -1, int extra2 = -1) {
    if (cost >= best) return;
    best = cost;
    best_pivots = pivots;
    if (extra >= 0) best_pivots.push_back(extra);
    if (extra2 >= 0) best_pivots.push_back(extra2);
  }
  void OfferPair(i64 cost, i64 key, int u, int v, bool carve) {
    if (cost > best || (cost == best && key >= best_key)) return;
    best = cost;
    best_key = key;
    best_carve = carve;
    best_pivots.clear();
    if (u >= 0) best_pivots = {u, v};
  }
  uint32_t NextTag() {
    if (++tag == 0) std::fill(mark.begin(), mark.end(), 0), tag = 1;
    return tag;
  }
};

void Allocate(Level& L, const Graph& g, bool bits) {
  L.d.assign(g.n, 0);
  L.t.assign(g.n, 0);
  L.vol.assign(g.n, 0);
  if (bits) L.rbits.assign(g.words, 0);
  else L.in.assign(g.n, 0);
}

// Треугольники при вершине x, списками: x → y → z по рёбрам к старшим, z проверяется по метке соседей x.
void TrianglesFrom(const Graph& g, const Level& L, int x, std::vector<uint32_t>& mark, uint32_t tag,
                   std::vector<i64>& t, bool atomic) {
  for (i64 i = g.out_start[x]; i < g.out_start[x + 1]; ++i) {
    if (L.in[g.out[i]]) mark[g.out[i]] = tag;
  }
  for (i64 i = g.out_start[x]; i < g.out_start[x + 1]; ++i) {
    const int y = g.out[i];
    if (!L.in[y]) continue;
    for (i64 j = g.out_start[y]; j < g.out_start[y + 1]; ++j) {
      const int z = g.out[j];
      if (mark[z] != tag || !L.in[z]) continue;
      if (atomic) {
#pragma omp atomic
        ++t[x];
#pragma omp atomic
        ++t[y];
#pragma omp atomic
        ++t[z];
      } else {
        ++t[x], ++t[y], ++t[z];
      }
    }
  }
}

// Треугольники через рёбра x–y, x < y, битами: c = |N_R(x) ∩ N_R(y)| идёт в t[x] и t[y], итог вдвое больше.
void TrianglesBits(const Graph& g, const Level& L, int x, std::vector<i64>& t, bool atomic) {
  const uint64_t* rx = g.Row(x);
  for (int w = x / kWordBits; w < g.words; ++w) {
    uint64_t word = rx[w] & L.rbits[w];
    if (w == x / kWordBits) word &= ~uint64_t(0) << (x % kWordBits) << 1;
    while (word) {
      const int y = w * kWordBits + LowBit(word);
      word &= word - 1;
      const uint64_t* ry = g.Row(y);
      i64 c = 0;
      for (int q = 0; q < g.words; ++q) c += PopCount(rx[q] & ry[q] & L.rbits[q]);
      if (atomic) {
#pragma omp atomic
        t[x] += c;
#pragma omp atomic
        t[y] += c;
      } else {
        t[x] += c, t[y] += c;
      }
    }
  }
}

template <class F>
void ForNeighborsInR(const Graph& g, const Level& L, bool bits, int v, F f) {
  if (bits) {
    const uint64_t* rv = g.Row(v);
    for (int w = 0; w < g.words; ++w) {
      uint64_t word = rv[w] & L.rbits[w];
      while (word) {
        f(w * kWordBits + LowBit(word));
        word &= word - 1;
      }
    }
  } else {
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
      if (L.in[g.nbr[i]]) f(g.nbr[i]);
    }
  }
}

// Заполняет d, t, vol и m_R узла. parallel — считать всеми потоками (корень).
void Evaluate(const Search& s, Level& L, Worker& wk, bool parallel) {
  const Graph& g = s.g;
  const int r = int(L.members.size());
  auto degree = [&](int i) {
    const int x = L.members[i];
    int d = 0;
    if (s.use_bits) {
      const uint64_t* rx = g.Row(x);
      for (int q = 0; q < g.words; ++q) d += PopCount(rx[q] & L.rbits[q]);
    } else {
      for (i64 j = g.start[x]; j < g.start[x + 1]; ++j) d += L.in[g.nbr[j]];
    }
    L.d[x] = d;
    L.t[x] = 0;
  };
  if (parallel) {
#pragma omp parallel for schedule(dynamic, kRootChunk)
    for (int i = 0; i < r; ++i) degree(i);
  } else {
    for (int i = 0; i < r; ++i) degree(i);
  }
  i64 vol_total = 0;
  for (int x : L.members) vol_total += L.d[x];
  L.edges = vol_total / 2;
  if (parallel) {
#pragma omp parallel
    {
      std::vector<uint32_t> mark;
      if (!s.use_bits) mark.assign(g.n, 0);
      uint32_t tag = 0;
#pragma omp for schedule(dynamic, kRootChunk)
      for (int i = 0; i < r; ++i) {
        if (s.use_bits) TrianglesBits(g, L, L.members[i], L.t, true);
        else TrianglesFrom(g, L, L.members[i], mark, ++tag, L.t, true);
      }
    }
  } else {
    for (int x : L.members) {
      if (s.use_bits) {
        TrianglesBits(g, L, x, L.t, false);
      } else {
        if (++wk.tag == 0) std::fill(wk.mark.begin(), wk.mark.end(), 0), wk.tag = 1;
        TrianglesFrom(g, L, x, wk.mark, wk.tag, L.t, false);
      }
    }
  }
  auto volume = [&](int i) {
    const int x = L.members[i];
    if (s.use_bits) L.t[x] /= 2;
    i64 v = 0;
    ForNeighborsInR(g, L, s.use_bits, x, [&](int y) { v += L.d[y]; });
    L.vol[x] = v;
  };
  if (parallel) {
#pragma omp parallel for schedule(dynamic, kRootChunk)
    for (int i = 0; i < r; ++i) volume(i);
  } else {
    for (int i = 0; i < r; ++i) volume(i);
  }
}

// Вклад кластера V = N_R[w] (недостающие рёбра внутри и разрез с R \ V) и ρ кандидата, где остаток — последний кластер.
struct Split {
  i64 cluster;  // вклад V
  i64 leaf;     // acc + вклад V + недостающие рёбра остатка
  i64 rest;     // |R \ V|
};

Split SplitAt(const Level& L, int w, i64 acc) {
  const i64 a = L.d[w] + 1;
  const i64 e_v = L.d[w] + L.t[w];
  const i64 vol_v = L.d[w] + L.vol[w];
  const i64 cluster = Pairs(a) - e_v + (vol_v - 2 * e_v);
  const i64 rest = i64(L.members.size()) - a;
  const i64 e_rest = L.edges - vol_v + e_v;
  return {cluster, acc + cluster + Pairs(rest) - e_rest, rest};
}

// Строит дочерний узел R \ N_R[w].
void MakeChild(const Search& s, const Level& P, Level& C, int w) {
  const Graph& g = s.g;
  C.members.clear();
  if (s.use_bits) {
    const uint64_t* rw = g.Row(w);
    for (int q = 0; q < g.words; ++q) C.rbits[q] = P.rbits[q] & ~rw[q];
    C.rbits[w / kWordBits] &= ~(uint64_t(1) << (w % kWordBits));
    for (int x : P.members) {
      if ((C.rbits[x / kWordBits] >> (x % kWordBits)) & 1) C.members.push_back(x);
    }
  } else {
    for (int x : P.members) C.in[x] = 1;
    C.in[w] = 0;
    for (i64 i = g.start[w]; i < g.start[w + 1]; ++i) C.in[g.nbr[i]] = 0;
    for (int x : P.members) {
      if (C.in[x]) C.members.push_back(x);
    }
  }
}

void ClearChild(const Search& s, Level& C) {
  if (!s.use_bits) {
    for (int x : C.members) C.in[x] = 0;
  }
}

void Node(Search& s, Worker& wk, int depth, i64 acc);

// Кандидаты от опорной w в узле L (после depth опорных) и, если нужно, спуск в дочерний узел levels[depth + 1].
void Expand(Search& s, Worker& wk, const Level& L, int depth, i64 acc, int w) {
  const Split sp = SplitAt(L, w, acc);
  const bool deeper = depth + 2 <= s.k - 1;  // после w ещё можно взять опорную
  wk.pivots.push_back(w);
  if (s.full) {
    wk.Offer(sp.leaf);
    if (deeper && sp.rest > 0) {
      MakeChild(s, L, wk.levels[depth + 1], w);
      Node(s, wk, depth + 1, acc + sp.cluster);
      ClearChild(s, wk.levels[depth + 1]);
    }
  } else if (!deeper || sp.rest == 0) {
    wk.Offer(sp.leaf);  // i = 2: алгоритм N¹₂ на G[R]; или N_R[w] = R
  } else {
    Level& C = wk.levels[depth + 1];
    MakeChild(s, L, C, w);
    if (sp.rest <= 2) {
      // P(G₁, i − 1) при |V(G₁)| ≤ 2 возвращает сам G₁, ρ(G₁, G₁) = 0; две несмежные вершины — два кластера
      const int a = C.members[0];
      const bool apart = sp.rest == 2 && !std::binary_search(s.g.nbr.begin() + s.g.start[a],
                                                             s.g.nbr.begin() + s.g.start[a + 1], C.members[1]);
      wk.Offer(acc + sp.cluster, apart ? a : -1);
    } else {
      Node(s, wk, depth + 1, acc + sp.cluster);
    }
    ClearChild(s, C);
  }
  wk.pivots.pop_back();
}

// Узел с остатком R = levels[depth] после depth опорных; acc — вклад уже построенных кластеров.
void Node(Search& s, Worker& wk, int depth, i64 acc) {
  if (s.stopped) return;
  if (Now() > s.deadline) {
    s.stopped = true;
    return;
  }
  ++wk.nodes;
  Level& L = wk.levels[depth];
  Evaluate(s, L, wk, false);
  if (s.full) wk.Offer(acc + Pairs(i64(L.members.size())) - L.edges);  // остаток R — последний кластер
  for (int w : L.members) {
    if (s.stopped) return;
    Expand(s, wk, L, depth, acc, w);
  }
}

// ---------- A2 ----------

// d_R(v), число рёбер G[N_R(v)] и Σ d_R(a) по a ∈ N_R(v) для вершины v вне R (узел R уже посчитан).
struct Outside {
  i64 d = 0, t = 0, vol = 0;
};

Outside AroundOutside(const Search& s, const Level& R, Worker& wk, int v) {
  const Graph& g = s.g;
  Outside o;
  if (s.use_bits) {
    const uint64_t* rv = g.Row(v);
    ForNeighborsInR(g, R, true, v, [&](int a) {
      ++o.d, o.vol += R.d[a];
      const uint64_t* ra = g.Row(a);
      for (int q = 0; q < g.words; ++q) o.t += PopCount(ra[q] & rv[q] & R.rbits[q]);
    });
  } else {
    const uint32_t tag = wk.NextTag();
    ForNeighborsInR(g, R, false, v, [&](int a) { wk.mark[a] = tag, ++o.d, o.vol += R.d[a]; });
    ForNeighborsInR(g, R, false, v, [&](int a) {
      for (i64 i = g.start[a]; i < g.start[a + 1]; ++i) o.t += wk.mark[g.nbr[i]] == tag;
    });
  }
  o.t /= 2;  // каждое ребро G[N_R(v)] посчитано с обоих концов
  return o;
}

// Кандидаты A2 с первой опорной u: V_1 = N[u] \ {v}, V_2 = {v} ∪ N_R(v), V_3 — остаток, где R = V \ V_1.
// При v ∉ N[u] это K(u, v), и ρ даёт SplitAt в узле R = V \ N[u]. При v ∈ N(u) имеем R = (V \ N[u]) ∪ {v} и
// ρ = m + C(|V_1|, 2) + C(|V_2|, 2) + C(|V_3|, 2) − 2 (e(V_1) + e(V_2) + e(V_3)), где |V_1| = d(u),
// e(V_1) = d(u) + τ(u) − 1 − |N(u) ∩ N(v)|, а V_2 и V_3 выражаются через d_R(v), e(N_R(v)) и Σ d_R по N_R(v).
void PairsFrom(Search& s, Worker& wk, const Level& root, int u) {
  const Graph& g = s.g;
  Level& R = wk.levels[1];
  MakeChild(s, root, R, u);
  Evaluate(s, R, wk, false);
  ++wk.nodes;
  const i64 rest = i64(R.members.size());
  const i64 first = SplitAt(root, u, 0).cluster;
  for (int v : R.members) wk.OfferPair(SplitAt(R, v, first).leaf, i64(u) * g.n + v, u, v, false);
  const i64 du = root.d[u], tu = root.t[u];
  for (i64 i = g.start[u]; i < g.start[u + 1]; ++i) {
    const int v = g.nbr[i];
    const Outside o = AroundOutside(s, R, wk, v);
    const i64 common = g.Degree(v) - 1 - o.d;
    const i64 inside = (du + tu - 1 - common) + (o.d + o.t) + (R.edges - o.vol + o.t);
    const i64 cost = g.m + Pairs(du) + Pairs(1 + o.d) + Pairs(rest - o.d) - 2 * inside;
    wk.OfferPair(cost, i64(u) * g.n + v, u, v, true);
  }
  ClearChild(s, R);
}

// ---------- проверка ответа ----------

// Разбиение A2 с вынутой опорной: V_1 = N[u] \ {v}, V_2 = {v} ∪ (N(v) \ N[u]), V_3 — остальные.
std::vector<int> CarvedLabels(const Graph& g, int u, int v) {
  std::vector<int> lab(g.n, 2);
  lab[u] = 0;
  for (i64 i = g.start[u]; i < g.start[u + 1]; ++i) lab[g.nbr[i]] = 0;
  lab[v] = 1;
  for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
    if (lab[g.nbr[i]] == 2) lab[g.nbr[i]] = 1;
  }
  return lab;
}

std::vector<int> Labels(const Graph& g, const std::vector<int>& pivots) {
  const int rest = int(pivots.size());
  std::vector<int> lab(g.n, rest);
  for (int j = 0; j < rest; ++j) {
    const int v = pivots[j];
    if (lab[v] != rest) throw std::runtime_error("pivot inside an earlier cluster");
    lab[v] = j;
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
      if (lab[g.nbr[i]] == rest) lab[g.nbr[i]] = j;
    }
  }
  return lab;
}

// ---------- запуск ----------

struct Options {
  std::string algorithm = "nle";
  int k = 2;
  std::string graph, edges, labels_out, mode = "auto";
  int threads = 0;
  double time_limit = 0;
};

Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--algorithm") o.algorithm = next();
    else if (a == "--k") o.k = std::stoi(next());
    else if (a == "--graph") o.graph = next();
    else if (a == "--edges") o.edges = next();
    else if (a == "--threads") o.threads = std::stoi(next());
    else if (a == "--time-limit") o.time_limit = std::stod(next());
    else if (a == "--labels-out") o.labels_out = next();
    else if (a == "--mode") o.mode = next();
    else throw std::runtime_error("unknown option " + a);
  }
  if (o.algorithm != "nle" && o.algorithm != "iin" && o.algorithm != "a2") {
    throw std::runtime_error("--algorithm nle | iin | a2");
  }
  if (o.algorithm == "a2") o.k = 3;
  if (o.k < 2) throw std::runtime_error("--k >= 2");
  if (o.graph.empty() == o.edges.empty()) throw std::runtime_error("one of --graph, --edges");
  return o;
}

int main(int argc, char** argv) {
  try {
    const Options o = Parse(argc, argv);
#ifdef _OPENMP
    if (o.threads > 0) omp_set_num_threads(o.threads);
    const int threads = omp_get_max_threads();
#else
    const int threads = 1;
#endif
    const double t_load = Now();
    Graph g = o.graph.empty() ? ReadEdges(o.edges) : ReadMatrix(o.graph);
    // Битами дешевле, когда соседи плотные: m_R · n/64 слов против Σ по рёбрам x → y длины списка y.
    double list_cost = 0;
    for (int x = 0; x < g.n; ++x) {
      for (i64 i = g.out_start[x]; i < g.out_start[x + 1]; ++i) {
        const int y = g.out[i];
        list_cost += double(g.out_start[y + 1] - g.out_start[y]);
      }
    }
    const double words = double((g.n + kWordBits - 1) / kWordBits);
    const double bits_cost = double(g.m) * words;
    const bool fits = double(g.n) * words * 8 <= kBitsetBytesLimit;
    const bool use_bits = o.mode == "bitset" || (o.mode == "auto" && fits && bits_cost < list_cost);
    if (use_bits) BuildBits(g);
    const double load_seconds = Now() - t_load;

    const double t0 = Now();
    Search s{g, o.k, o.algorithm == "nle", o.algorithm == "a2", use_bits, o.time_limit > 0 ? t0 + o.time_limit : 1e300};
    const bool iin_small = o.algorithm == "iin" && g.n <= 2;
    std::vector<Worker> workers(threads);
    for (auto& wk : workers) {
      wk.levels.resize(o.k);
      for (int d = 1; d < o.k; ++d) Allocate(wk.levels[d], g, use_bits);
      if (!use_bits) wk.mark.assign(g.n, 0);
    }
    Level root;
    Allocate(root, g, use_bits);
    for (int v = 0; v < g.n; ++v) root.members.push_back(v);
    if (use_bits) {
      for (int v = 0; v < g.n; ++v) root.rbits[v / kWordBits] |= uint64_t(1) << (v % kWordBits);
    } else {
      std::fill(root.in.begin(), root.in.end(), 1);
    }
    i64 roots_done = 0;
    if (iin_small) {
      workers[0].Offer(0, g.n == 2 && g.m == 0 ? 0 : -1);  // P(G, k) при |V| ≤ 2 возвращает сам G
    } else {
      Evaluate(s, root, workers[0], true);
      workers[0].nodes = 1;
      if (s.full) workers[0].Offer(Pairs(g.n) - g.m);  // K_n
      if (s.a2) workers[0].OfferPair(Pairs(g.n) - g.m, -1, -1, -1, false);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : roots_done)
      for (int w = 0; w < g.n; ++w) {
#ifdef _OPENMP
        Worker& wk = workers[omp_get_thread_num()];
#else
        Worker& wk = workers[0];
#endif
        if (s.stopped) continue;
        if (s.a2) PairsFrom(s, wk, root, w);
        else Expand(s, wk, root, 0, 0, w);
        if (Now() > s.deadline) s.stopped = true;
        if (!s.stopped) ++roots_done;
      }
    }
    const double seconds = Now() - t0;
    // Перебор полный, если обработаны все первые опорные; поднятый после этого флаг лимита не в счёт.
    const bool complete = iin_small || roots_done == g.n;

    const Worker* best = &workers[0];
    i64 nodes = 0;
    for (auto& wk : workers) {
      nodes += wk.nodes;
      if (wk.best < best->best || (wk.best == best->best && wk.best_key < best->best_key)) best = &wk;
    }
    if (best->best >= kInf) {  // лимит истёк раньше первого кандидата (N¹ₖ не предлагает K_n)
      std::printf("{\"algorithm\": \"%s\", \"k\": %d, \"n\": %d, \"m\": %lld, \"f\": null, \"status\": \"timeout\", "
                  "\"seconds\": %.6f, \"roots_done\": %lld, \"threads\": %d}\n",
                  o.algorithm.c_str(), o.k, g.n, g.m, seconds, roots_done, threads);
      return 0;
    }
    const std::vector<int> lab = best->best_carve ? CarvedLabels(g, best->best_pivots[0], best->best_pivots[1])
                                                  : Labels(g, best->best_pivots);
    const i64 check = Cost(g, lab);
    if (check != best->best) {
      std::fprintf(stderr, "cost mismatch: search %lld, labels %lld\n", best->best, check);
      return 2;
    }
    const int clusters = ClusterCount(lab);
    if (!o.labels_out.empty()) {
      std::ofstream out(o.labels_out);
      for (int c : lab) out << c << '\n';
    }
    std::printf("{\"algorithm\": \"%s\", \"k\": %d, \"n\": %d, \"m\": %lld, \"f\": %lld, \"clusters\": %d, "
                "\"pivots\": %d, \"status\": \"%s\", \"seconds\": %.6f, \"load_seconds\": %.3f, \"roots_done\": %lld, "
                "\"nodes\": %lld, \"mode\": \"%s\", \"threads\": %d}\n",
                o.algorithm.c_str(), o.k, g.n, g.m, best->best, clusters, int(best->best_pivots.size()),
                complete ? "ok" : "timeout", seconds, load_seconds, roots_done, nodes,
                use_bits ? "bitset" : "lists", threads);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
