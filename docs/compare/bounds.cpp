// Нижние оценки OPT задачи CE≤k из рукописи (Ут.1–6) и их усиления, без ЛП. Ут.1: B_k(n) − m; Ут.2: B_k(|S|) для
// независимого S; усиление обеих: max_U B_k(|U|) − e(G[U]) снятием вершин наибольшей степени. Ут.3: упаковка
// порождённых P3 с попарно непересекающимися множествами пар; Ут.4: ⌈t/Δ⌉ и усиление ⌈Σ_P 1/max_{e∈Q(P)} f(e)⌉;
// Ут.5–6: упаковка порождённых звёзд, у любых двух не больше одной общей вершины, Σ (r − 1) и усиление с учётом k.
// Ут.3–6 без поправки на k не больше OPT без ограничения на k, то есть ≤ m. Свидетели упаковок проверяются.
// Сборка: g++ -O2 -std=c++17 -fopenmp bounds.cpp -o bounds; cl /O2 /std:c++17 /EHsc /openmp bounds.cpp.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
inline int PopCount(uint64_t x) { return int(__popcnt64(x)); }
#else
inline int PopCount(uint64_t x) { return __builtin_popcountll(x); }
#endif

using i64 = long long;
constexpr int kWordBits = 64;
constexpr i64 kInf = std::numeric_limits<i64>::max() / 4;
constexpr double kPairBitsLimit = 2e9;    // байт на битовые матрицы смежности и занятых пар
constexpr double kCommonBytesLimit = 4e9;  // байт на матрицу общих соседей (оценки Ут.4)
constexpr double kRoundSlack = 1e-9;

inline i64 Pairs(i64 s) { return s * (s - 1) / 2; }

double Now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------- граф: те же загрузчики, что у approx ----------

struct Graph {
  int n = 0;
  i64 m = 0;
  std::vector<i64> start;
  std::vector<int> nbr;
  int words = 0;
  std::vector<uint64_t> bits;
  int Degree(int v) const { return int(start[v + 1] - start[v]); }
  bool Has(int u, int v) const { return (bits[size_t(u) * words + v / kWordBits] >> (v % kWordBits)) & 1; }
};

Graph Build(int n, std::vector<std::pair<int, int>>& edges) {
  for (auto& e : edges) {
    if (e.first > e.second) std::swap(e.first, e.second);
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
  edges.erase(std::remove_if(edges.begin(), edges.end(), [](auto& e) { return e.first == e.second; }), edges.end());
  Graph g;
  g.n = n;
  g.m = i64(edges.size());
  g.start.assign(n + 1, 0);
  for (auto& e : edges) ++g.start[e.first + 1], ++g.start[e.second + 1];
  for (int v = 0; v < n; ++v) g.start[v + 1] += g.start[v];
  g.nbr.resize(size_t(2 * g.m));
  std::vector<i64> pos(g.start.begin(), g.start.end() - 1);
  for (auto& e : edges) g.nbr[pos[e.first]++] = e.second, g.nbr[pos[e.second]++] = e.first;
  for (int v = 0; v < n; ++v) std::sort(g.nbr.begin() + g.start[v], g.nbr.begin() + g.start[v + 1]);
  return g;
}

std::string ReadWholeFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

Graph ReadMatrix(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  int n = 0;
  in >> n;
  std::vector<std::pair<int, int>> edges;
  std::string row;
  for (int u = 0; u < n; ++u) {
    in >> row;
    for (int v = u + 1; v < n; ++v) {
      if (row[v] == '1') edges.emplace_back(u, v);
    }
  }
  return Build(n, edges);
}

Graph ReadEdges(const std::string& path) {
  const std::string text = ReadWholeFile(path);
  std::vector<uint64_t> ends;
  size_t pos = 0;
  auto read_id = [&](uint64_t& id) {
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == ',')) ++pos;
    if (pos >= text.size() || text[pos] < '0' || text[pos] > '9') return false;
    for (id = 0; pos < text.size() && text[pos] >= '0' && text[pos] <= '9'; ++pos) id = id * 10 + (text[pos] - '0');
    return true;
  };
  while (pos < text.size()) {
    const size_t line_end = std::min(text.find('\n', pos), text.size());
    uint64_t u = 0, v = 0;
    if (text[pos] != '#' && text[pos] != '%' && read_id(u) && read_id(v)) ends.push_back(u), ends.push_back(v);
    pos = line_end + 1;
  }
  std::vector<uint64_t> ids(ends);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  auto rank = [&](uint64_t id) { return int(std::lower_bound(ids.begin(), ids.end(), id) - ids.begin()); };
  std::vector<std::pair<int, int>> edges;
  edges.reserve(ends.size() / 2);
  for (size_t i = 0; i < ends.size(); i += 2) edges.emplace_back(rank(ends[i]), rank(ends[i + 1]));
  return Build(int(ids.size()), edges);
}

void BuildBits(Graph& g) {
  g.words = (g.n + kWordBits - 1) / kWordBits;
  g.bits.assign(size_t(g.n) * g.words, 0);
  for (int v = 0; v < g.n; ++v) {
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
      g.bits[size_t(v) * g.words + g.nbr[i] / kWordBits] |= uint64_t(1) << (g.nbr[i] % kWordBits);
    }
  }
}

// ---------- оценки с k ----------

i64 MinPairs(i64 s, int k) {  // B_k(s): минимум Σ C(s_i, 2) по не более чем k кластерам
  if (s <= k) return 0;
  const i64 q = s / k, r = s % k;
  return (k - r) * Pairs(q) + r * Pairs(q + 1);
}

// Вершины по возрастанию степени, при равенстве — по номеру.
std::vector<int> ByDegree(const Graph& g, bool descending) {
  std::vector<int> order(g.n);
  for (int v = 0; v < g.n; ++v) order[v] = v;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return descending ? g.Degree(a) > g.Degree(b) : g.Degree(a) < g.Degree(b);
  });
  return order;
}

// Ут.2: жадное независимое множество по возрастанию степени.
std::vector<int> GreedyIndependent(const Graph& g) {
  std::vector<char> blocked(g.n, 0);
  std::vector<int> set;
  for (int v : ByDegree(g, false)) {
    if (blocked[v]) continue;
    set.push_back(v);
    blocked[v] = 1;
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) blocked[g.nbr[i]] = 1;
  }
  return set;
}

// max_U B_k(|U|) − e(G[U]) по цепочке U: из V снимается вершина наибольшей степени в G[U].
i64 Peel(const Graph& g, int k) {
  std::vector<int> deg(g.n);
  std::vector<char> alive(g.n, 1);
  std::priority_queue<std::pair<int, int>> heap;  // (степень, −номер): старшая степень, затем меньший номер
  for (int v = 0; v < g.n; ++v) deg[v] = g.Degree(v), heap.push({deg[v], -v});
  i64 s = g.n, value = MinPairs(g.n, k) - g.m, best = value;
  while (!heap.empty()) {
    const auto [d, minus_v] = heap.top();
    heap.pop();
    const int v = -minus_v;
    if (!alive[v] || d != deg[v]) continue;
    value += deg[v] - (MinPairs(s, k) - MinPairs(s - 1, k));
    --s;
    alive[v] = 0;
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
      const int u = g.nbr[i];
      if (alive[u]) heap.push({--deg[u], -u});
    }
    best = std::max(best, value);
  }
  return best;
}

i64 StarValue(int r, int k) {  // t листьев в кластере центра, остальные в ≤ k − 1 кластерах
  i64 best = kInf;
  for (int t = 0; t <= r; ++t) {
    const i64 rest = k == 1 ? (t == r ? 0 : kInf) : MinPairs(r - t, k - 1);
    if (rest < kInf) best = std::min(best, i64(r - t) + Pairs(t) + rest);
  }
  return best;
}

// ---------- упаковки: занятые пары вершин ----------

struct PairSet {  // пары {u, v}, уже покрытые упаковкой
  int words = 0;
  std::vector<uint64_t> bits;
  explicit PairSet(int n) : words((n + kWordBits - 1) / kWordBits), bits(size_t(n) * words, 0) {}
  bool Has(int u, int v) const { return (bits[size_t(u) * words + v / kWordBits] >> (v % kWordBits)) & 1; }
  void Add(int u, int v) {
    bits[size_t(u) * words + v / kWordBits] |= uint64_t(1) << (v % kWordBits);
    bits[size_t(v) * words + u / kWordBits] |= uint64_t(1) << (u % kWordBits);
  }
};

// Ут.3: центры по возрастанию степени, соседи центра по возрастанию степени; цепь a–b–c берётся, если ac ∉ E и все
// три пары свободны. Возвращает цепи (b, a, c).
std::vector<std::array<int, 3>> PackP3(const Graph& g, double deadline, bool& done) {
  PairSet used(g.n);
  std::vector<std::array<int, 3>> chains;
  std::vector<int> nb;
  done = true;
  for (int b : ByDegree(g, false)) {
    if (Now() > deadline) {
      done = false;
      break;
    }
    nb.assign(g.nbr.begin() + g.start[b], g.nbr.begin() + g.start[b + 1]);
    std::stable_sort(nb.begin(), nb.end(), [&](int x, int y) { return g.Degree(x) < g.Degree(y); });
    for (size_t i = 0; i < nb.size(); ++i) {
      const int a = nb[i];
      if (used.Has(a, b)) continue;
      for (size_t j = i + 1; j < nb.size(); ++j) {
        const int c = nb[j];
        if (g.Has(a, c) || used.Has(b, c) || used.Has(a, c)) continue;
        used.Add(a, b), used.Add(b, c), used.Add(a, c);
        chains.push_back({b, a, c});
        break;  // пара ab занята, дальше от a ничего не взять
      }
    }
  }
  return chains;
}

// Ут.5–6: центры по убыванию степени, листья по возрастанию степени; лист берётся, если он не смежен с уже
// взятыми листьями и ни одна прежняя звезда не содержит его вместе с вершиной текущей звезды.
std::vector<std::vector<int>> PackStars(const Graph& g) {
  std::vector<std::vector<int>> member(g.n);  // номера звёзд с вершиной v
  std::vector<int> stamp;                     // stamp[звезда] = attempt, если она уже задета текущей звездой
  std::vector<std::vector<int>> stars;
  std::vector<char> near(g.n, 0);
  std::vector<int> nb, touched_near;
  int attempt = 0;
  for (int v : ByDegree(g, true)) {
    ++attempt;
    std::vector<int> star{v};
    for (int s : member[v]) stamp[s] = attempt;
    nb.assign(g.nbr.begin() + g.start[v], g.nbr.begin() + g.start[v + 1]);
    std::stable_sort(nb.begin(), nb.end(), [&](int x, int y) { return g.Degree(x) < g.Degree(y); });
    touched_near.clear();
    for (int u : nb) {
      if (near[u]) continue;
      bool clash = false;
      for (int s : member[u]) clash |= stamp[s] == attempt;
      if (clash) continue;
      star.push_back(u);
      for (int s : member[u]) stamp[s] = attempt;
      for (i64 i = g.start[u]; i < g.start[u + 1]; ++i) {
        if (!near[g.nbr[i]]) near[g.nbr[i]] = 1, touched_near.push_back(g.nbr[i]);
      }
    }
    for (int x : touched_near) near[x] = 0;
    if (star.size() >= 3) {
      const int id = int(stars.size());
      for (int x : star) member[x].push_back(id);
      stamp.push_back(0);
      stars.push_back(star);
    }
  }
  return stars;
}

// Проверка свидетелей без матрицы пар: подграф порождённый (центр — первая вершина, смежен с остальными, остальные
// попарно несмежны), у любых двух подграфов не больше одной общей вершины.
void CheckPacking(const Graph& g, const std::vector<std::vector<int>>& sets) {
  std::vector<std::vector<int>> member(g.n);
  std::vector<int> seen(sets.size(), -1), mark(g.n, -1);
  for (int id = 0; id < int(sets.size()); ++id) {
    const auto& s = sets[id];
    for (int x : s) {
      if (mark[x] == id) throw std::runtime_error("repeated vertex in a packed subgraph");
      mark[x] = id;
    }
    const auto first = g.nbr.begin() + g.start[s[0]], last = g.nbr.begin() + g.start[s[0] + 1];
    for (size_t i = 1; i < s.size(); ++i) {
      if (!std::binary_search(first, last, s[i])) throw std::runtime_error("packed subgraph is not induced");
      for (i64 j = g.start[s[i]]; j < g.start[s[i] + 1]; ++j) {
        if (g.nbr[j] != s[0] && mark[g.nbr[j]] == id) throw std::runtime_error("packed subgraph is not induced");
      }
    }
    for (int x : s) {
      for (int other : member[x]) {
        if (seen[other] == id) throw std::runtime_error("packed subgraphs share a pair");
        seen[other] = id;
      }
    }
    for (int x : s) member[x].push_back(id);
  }
}

// ---------- Ут.4: f(пара) — число порождённых P3, содержащих пару ----------

struct WedgeBounds {
  i64 chains = 0;     // t
  i64 delta = 0;      // Δ
  i64 t_over = 0;     // ⌈t/Δ⌉
  i64 weighted = -1;  // ⌈Σ_P 1/max f⌉, −1 если не досчитано
  double seconds_weighted = 0;
};

WedgeBounds Wedges(const Graph& g, double deadline) {
  const int n = g.n;
  std::vector<int> common(size_t(n) * n, 0);  // |N(u) ∩ N(v)|
#pragma omp parallel for schedule(dynamic, 16)
  for (int u = 0; u < n; ++u) {
    const uint64_t* ru = &g.bits[size_t(u) * g.words];
    for (int v = u + 1; v < n; ++v) {
      const uint64_t* rv = &g.bits[size_t(v) * g.words];
      int c = 0;
      for (int q = 0; q < g.words; ++q) c += PopCount(ru[q] & rv[q]);
      common[size_t(u) * n + v] = common[size_t(v) * n + u] = c;
    }
  }
  auto f = [&](int u, int v) -> i64 {  // ребро: третья вершина смежна ровно с одним концом; не ребро: общий сосед
    const i64 c = common[size_t(u) * n + v];
    return g.Has(u, v) ? g.Degree(u) + g.Degree(v) - 2 - 2 * c : c;
  };
  WedgeBounds w;
  for (int u = 0; u < n; ++u) {
    for (int v = u + 1; v < n; ++v) {
      if (!g.Has(u, v)) w.chains += common[size_t(u) * n + v];
      if (common[size_t(u) * n + v] > 0 || g.Has(u, v)) w.delta = std::max(w.delta, f(u, v));
    }
  }
  if (w.chains == 0) {
    w.weighted = 0;
    return w;
  }
  w.t_over = (w.chains + w.delta - 1) / w.delta;
  // Σ_P 1/max φ считается точно: cnt[d] — число цепей с max φ = d, сумма = Σ ⌊cnt/d⌋ + Σ (cnt mod d)/d.
  const double t0 = Now();
  std::vector<i64> cnt(size_t(w.delta) + 1, 0);
  std::atomic<bool> late{false};
#pragma omp parallel
  {
    std::vector<i64> local(cnt.size(), 0);
#pragma omp for schedule(dynamic, 4)
    for (int b = 0; b < n; ++b) {
      if (late) continue;
      for (i64 i = g.start[b]; i < g.start[b + 1]; ++i) {
        const int a = g.nbr[i];
        const i64 fab = f(a, b);
        for (i64 j = i + 1; j < g.start[b + 1]; ++j) {
          const int c = g.nbr[j];
          if (!g.Has(a, c)) ++local[size_t(std::max({fab, f(b, c), f(a, c)}))];
        }
      }
      if (Now() > deadline) late = true;
    }
#pragma omp critical
    for (size_t d = 0; d < cnt.size(); ++d) cnt[d] += local[d];
  }
  w.seconds_weighted = Now() - t0;
  if (!late) {
    i64 whole = 0;
    long double frac = 0;
    for (size_t d = 1; d < cnt.size(); ++d) whole += cnt[d] / i64(d), frac += (long double)(cnt[d] % i64(d)) / d;
    // Дробная часть близка к целому только из-за погрешности: округляем в безопасную сторону, вниз.
    w.weighted = whole + i64(std::ceil(frac - kRoundSlack));
  }
  return w;
}

// ---------- запуск ----------

std::vector<int> ParseList(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(std::stoi(item));
  return out;
}

int main(int argc, char** argv) {
  try {
    std::string graph, edges, free_mode = "auto";
    std::vector<int> ks{2};
    double time_limit = 600;
    int threads = 0;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
        return argv[++i];
      };
      if (a == "--graph") graph = next();
      else if (a == "--edges") edges = next();
      else if (a == "--k") ks = ParseList(next());
      else if (a == "--free") free_mode = next();
      else if (a == "--time-limit") time_limit = std::stod(next());
      else if (a == "--threads") threads = std::stoi(next());
      else throw std::runtime_error("unknown option " + a);
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    if (graph.empty() == edges.empty()) throw std::runtime_error("one of --graph, --edges");
    Graph g = graph.empty() ? ReadEdges(edges) : ReadMatrix(graph);
    const int k_max = *std::max_element(ks.begin(), ks.end());
    // Цепи и Σ(r − 1) не зависят от k и не больше OPT без ограничения на k, а оно ≤ m: если B_k(n) − m ≥ m при всех k
    // списка (то есть при наибольшем), они заведомо не лучше Ут.1 и не считаются.
    const bool useful = MinPairs(g.n, k_max) - g.m < g.m;
    const double pair_bytes = 2.0 * double(g.n) * double(g.n) / 8;
    const bool want_free = free_mode == "on" || (free_mode == "auto" && useful);
    const bool can_free = pair_bytes <= kPairBitsLimit;

    std::printf("{\"n\": %d, \"m\": %lld", g.n, g.m);
    double t = Now();
    const i64 mis = i64(GreedyIndependent(g).size());
    std::printf(", \"mis_size\": %lld, \"mis_seconds\": %.4f", mis, Now() - t);
    std::printf(", \"k\": {");
    for (size_t i = 0; i < ks.size(); ++i) {
      const int k = ks[i];
      t = Now();
      const i64 peel = Peel(g, k);
      const double peel_seconds = Now() - t;
      std::printf("%s\"%d\": {\"trivial\": %lld, \"mis\": %lld, \"peel\": %lld, \"peel_seconds\": %.4f}",
                  i ? ", " : "", k, std::max<i64>(0, MinPairs(g.n, k) - g.m), MinPairs(mis, k), peel, peel_seconds);
    }
    std::printf("}, \"dominated\": {");  // для каких k оценки без k заведомо не лучше Ут.1
    for (size_t i = 0; i < ks.size(); ++i) {
      std::printf("%s\"%d\": %s", i ? ", " : "", ks[i], MinPairs(g.n, ks[i]) - g.m >= g.m ? "true" : "false");
    }
    std::printf("}");
    // Звёзды считаются всегда: Σ σ_k(r_i) зависит от k и не ограничена числом m.
    t = Now();
    const auto stars = PackStars(g);
    const double star_seconds = Now() - t;
    CheckPacking(g, stars);
    i64 star_free = 0;
    for (const auto& s : stars) star_free += i64(s.size()) - 2;
    std::printf(", \"star\": %lld, \"star_seconds\": %.4f, \"star_k\": {", star_free, star_seconds);
    for (size_t i = 0; i < ks.size(); ++i) {
      i64 sum = 0;
      for (const auto& s : stars) sum += StarValue(int(s.size()) - 1, ks[i]);
      std::printf("%s\"%d\": %lld", i ? ", " : "", ks[i], sum);
    }
    std::printf("}");
    if (want_free && can_free) {
      BuildBits(g);
      const double deadline = Now() + time_limit;
      t = Now();
      bool done = true;
      const auto chains = PackP3(g, deadline, done);
      const double p3_seconds = Now() - t;
      std::vector<std::vector<int>> as_sets;
      for (const auto& c : chains) as_sets.push_back({c[0], c[1], c[2]});
      CheckPacking(g, as_sets);
      std::printf(", \"p3\": %lld, \"p3_done\": %s, \"p3_seconds\": %.4f", i64(chains.size()), done ? "true" : "false",
                  p3_seconds);
      if (double(g.n) * double(g.n) * 4 <= kCommonBytesLimit) {
        t = Now();
        const WedgeBounds w = Wedges(g, Now() + time_limit);
        std::printf(", \"chains\": %lld, \"delta\": %lld, \"t_over_delta\": %lld, \"weighted\": %lld, "
                    "\"wedge_seconds\": %.4f, \"weighted_seconds\": %.4f",
                    w.chains, w.delta, w.t_over, w.weighted, Now() - t, w.seconds_weighted);
      }
    }
    std::printf(", \"free\": \"%s\"}\n", want_free ? (can_free ? "computed" : "too large") : "dominated");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
