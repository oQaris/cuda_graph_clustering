// Прототип точного решателя GC≤k (2026-11-19): ветвление по назначению вершин в статическом порядке. Оценка узла:
// стоимость пар внутри назначенных + по каждой свободной вершине минимум стоимости её пар с назначенными и текущей
// вершиной + оценка остатка G[U_d]. Остаток оценивают границы из рукописи по суффиксам порядка (--bounds) или точные
// значения суффиксов (--rds, «матрёшка»: суффиксы решаются от коротких к длинным).
// Сборка: cl /O2 /std:c++17 /EHsc gc_bnb.cpp. Читает матрицу в формате cc_gpu --graph, печатает JSON в stdout.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
inline int PopCount(uint64_t x) { return int(__popcnt64(x)); }
#else
inline int PopCount(uint64_t x) { return __builtin_popcountll(x); }
#endif

using i64 = long long;
constexpr i64 kInf = std::numeric_limits<i64>::max() / 4;
constexpr int kWordBits = 64;
constexpr int kExpensiveSamples = 32;   // глубины, где считаем дорогие оценки остатка (всё, кроме тривиальной и P3)
constexpr i64 kTimeCheckMask = 4095;    // часы смотрим раз в 4096 узлов
constexpr long double kRoundSlack = 1e-9L;

// ---------- граф ----------

struct Graph {
  int n = 0;
  int words = 0;
  std::vector<uint64_t> bits;
  std::vector<std::vector<int>> adj;
  bool Has(int u, int v) const { return (bits[size_t(u) * words + v / kWordBits] >> (v % kWordBits)) & 1; }
  const uint64_t* Row(int u) const { return &bits[size_t(u) * words]; }
};

Graph ReadMatrix(const std::string& path) {
  std::ifstream in(path);
  Graph g;
  in >> g.n;
  g.words = (g.n + kWordBits - 1) / kWordBits;
  g.bits.assign(size_t(g.n) * g.words, 0);
  g.adj.assign(g.n, {});
  std::string row;
  for (int u = 0; u < g.n; ++u) {
    in >> row;
    for (int v = 0; v < g.n; ++v) {
      if (v != u && row[v] == '1') {
        g.bits[size_t(u) * g.words + v / kWordBits] |= uint64_t(1) << (v % kWordBits);
        g.adj[u].push_back(v);
      }
    }
  }
  return g;
}

i64 MinPairs(i64 s, int k) {  // B_k(s): минимум Σ C(s_i, 2) по не более чем k кластерам
  if (s <= k) return 0;
  i64 q = s / k, r = s % k;
  return (k - r) * q * (q - 1) / 2 + r * (q + 1) * q / 2;
}

i64 StarValue(int r, int k) {  // Ут.5 с учётом k: t листьев с центром, остальные в ≤ k − 1 кластерах
  i64 best = kInf;
  for (int t = 0; t <= r; ++t) {
    i64 rest = k == 1 ? (t == r ? 0 : kInf) : MinPairs(r - t, k - 1);
    if (rest < kInf) best = std::min(best, i64(r - t) + i64(t) * (t - 1) / 2 + rest);
  }
  return best;
}

// ---------- оценки остатка по суффиксам U_d = {order[d], …, order[n − 1]} ----------

struct SuffixBounds {
  std::vector<i64> triv, peel, mis, p3, star, star_k, loc, best;
  std::vector<std::array<int, 3>> root_p3;  // упаковка P3 всего графа: свидетель оценки p3 в корне
};

struct Suffix {
  const Graph& g;
  int k;
  const std::vector<int>& order;
  std::vector<int> pos;

  Suffix(const Graph& graph, int kk, const std::vector<int>& ord) : g(graph), k(kk), order(ord), pos(graph.n) {
    for (int i = 0; i < g.n; ++i) pos[order[i]] = i;
  }
  bool In(int v, int d) const { return pos[v] >= d; }

  i64 Peel(int d) const {  // max_U B_k(|U|) − e(U) снятием вершины наибольшей степени
    std::vector<int> deg(g.n, 0);
    i64 s = g.n - d, e = 0;
    for (int i = d; i < g.n; ++i) {
      int v = order[i];
      for (int w : g.adj[v]) deg[v] += In(w, d);
      e += deg[v];
    }
    e /= 2;
    i64 value = MinPairs(s, k) - e, best = value;
    std::priority_queue<std::pair<int, int>> heap;
    for (int i = d; i < g.n; ++i) heap.push({deg[order[i]], order[i]});
    std::vector<char> alive(g.n, 0);
    for (int i = d; i < g.n; ++i) alive[order[i]] = 1;
    while (!heap.empty()) {
      auto [dv, v] = heap.top();
      heap.pop();
      if (!alive[v] || dv != deg[v]) continue;
      value += deg[v] - (MinPairs(s, k) - MinPairs(s - 1, k));
      --s;
      alive[v] = 0;
      for (int w : g.adj[v]) {
        if (alive[w]) heap.push({--deg[w], w});
      }
      best = std::max(best, value);
    }
    return best;
  }

  i64 Mis(int d) const {  // Ут.2: жадное независимое множество по возрастанию степени в G[U_d]
    std::vector<std::pair<int, int>> byDeg;
    for (int i = d; i < g.n; ++i) {
      int v = order[i], dv = 0;
      for (int w : g.adj[v]) dv += In(w, d);
      byDeg.push_back({dv, v});
    }
    std::sort(byDeg.begin(), byDeg.end());
    std::vector<char> blocked(g.n, 0);
    i64 size = 0;
    for (auto [dv, v] : byDeg) {
      if (blocked[v]) continue;
      ++size;
      blocked[v] = 1;
      for (int w : g.adj[v]) blocked[w] = 1;
    }
    return MinPairs(size, k);
  }

  // Жадные звёзды на G[U_d]: у любых двух не больше одной общей вершины. Возвращает (Σ (r − 1), Σ StarValue).
  std::pair<i64, i64> Stars(int d) const {
    std::vector<uint64_t> usedPair(size_t(g.n) * g.words, 0);
    auto used = [&](int a, int b) { return (usedPair[size_t(a) * g.words + b / kWordBits] >> (b % kWordBits)) & 1; };
    auto mark = [&](int a, int b) {
      usedPair[size_t(a) * g.words + b / kWordBits] |= uint64_t(1) << (b % kWordBits);
      usedPair[size_t(b) * g.words + a / kWordBits] |= uint64_t(1) << (a % kWordBits);
    };
    std::vector<int> deg(g.n, 0), centers;
    for (int i = d; i < g.n; ++i) {
      int v = order[i];
      for (int w : g.adj[v]) deg[v] += In(w, d);
      centers.push_back(v);
    }
    std::sort(centers.begin(), centers.end(), [&](int a, int b) { return deg[a] > deg[b] || (deg[a] == deg[b] && a < b); });
    i64 freeSum = 0, kSum = 0;
    std::vector<char> nearLeaf(g.n, 0);
    for (int v : centers) {
      std::vector<int> cand;
      for (int w : g.adj[v]) {
        if (In(w, d)) cand.push_back(w);
      }
      std::sort(cand.begin(), cand.end(), [&](int a, int b) { return deg[a] < deg[b] || (deg[a] == deg[b] && a < b); });
      std::vector<int> leaves;
      for (int u : cand) {
        if (nearLeaf[u] || used(u, v)) continue;
        bool ok = true;
        for (int w : leaves) ok = ok && !used(u, w);
        if (!ok) continue;
        leaves.push_back(u);
        for (int w : g.adj[u]) nearLeaf[w] = 1;
      }
      for (int u : cand) {
        for (int w : g.adj[u]) nearLeaf[w] = 0;
      }
      if (leaves.size() < 2) continue;
      for (size_t i = 0; i < leaves.size(); ++i) {
        mark(v, leaves[i]);
        for (size_t j = i + 1; j < leaves.size(); ++j) mark(leaves[i], leaves[j]);
      }
      freeSum += i64(leaves.size()) - 1;
      kSum += StarValue(int(leaves.size()), k);
    }
    return {freeSum, kSum};
  }

  // Дробная по P3: Σ 1/max f по парам цепи, f(пара) считает порождённые P3 в G[U_d] с этой парой. Целую часть суммы
  // по гистограмме max f считаем точно, дробную округляем вверх с запасом вниз.
  i64 Loc(int d) const {
    int n = g.n;
    std::vector<uint64_t> mask(g.words, 0);
    for (int i = d; i < n; ++i) mask[order[i] / kWordBits] |= uint64_t(1) << (order[i] % kWordBits);
    std::vector<int> deg(n, 0);
    for (int i = d; i < n; ++i) {
      int v = order[i];
      for (int w : g.adj[v]) deg[v] += In(w, d);
    }
    auto common = [&](int a, int b) {
      int c = 0;
      const uint64_t *ra = g.Row(a), *rb = g.Row(b);
      for (int w = 0; w < g.words; ++w) c += PopCount(ra[w] & rb[w] & mask[w]);
      return c;
    };
    std::vector<int> com(size_t(n) * n, -1);
    auto cm = [&](int a, int b) {
      int& c = com[size_t(std::min(a, b)) * n + std::max(a, b)];
      if (c < 0) c = common(a, b);
      return c;
    };
    std::vector<i64> hist(2 * n + 2, 0);
    for (int i = d; i < n; ++i) {
      int b = order[i];
      std::vector<int> nb;
      for (int w : g.adj[b]) {
        if (In(w, d)) nb.push_back(w);
      }
      for (size_t x = 0; x < nb.size(); ++x) {
        int a = nb[x];
        int fab = deg[a] + deg[b] - 2 - 2 * cm(a, b);
        for (size_t y = x + 1; y < nb.size(); ++y) {
          int c = nb[y];
          if (g.Has(a, c)) continue;
          int fbc = deg[b] + deg[c] - 2 - 2 * cm(b, c);
          ++hist[std::max({fab, fbc, cm(a, c)})];
        }
      }
    }
    i64 whole = 0;
    long double frac = 0;
    for (size_t j = 1; j < hist.size(); ++j) {
      whole += hist[j] / i64(j);
      frac += (long double)(hist[j] % i64(j)) / (long double)j;
    }
    return whole + i64(std::ceil(frac - kRoundSlack));
  }

  // Ут.3 нарастающей упаковкой: вершины добавляются от конца порядка, к упаковке суффикса d + 1 добавляются
  // цепи с новой вершиной, все три пары которых свободны. Упаковка суффикса d годится и для меньших d.
  std::vector<i64> P3Incremental(std::vector<std::array<int, 3>>& triples) const {
    std::vector<uint64_t> usedPair(size_t(g.n) * g.words, 0);
    auto used = [&](int a, int b) { return (usedPair[size_t(a) * g.words + b / kWordBits] >> (b % kWordBits)) & 1; };
    auto mark = [&](int a, int b) {
      usedPair[size_t(a) * g.words + b / kWordBits] |= uint64_t(1) << (b % kWordBits);
      usedPair[size_t(b) * g.words + a / kWordBits] |= uint64_t(1) << (a % kWordBits);
    };
    auto take = [&](int a, int b, int c) {  // цепь a–b–c с центром b
      if (used(a, b) || used(b, c) || used(a, c)) return;
      mark(a, b);
      mark(b, c);
      mark(a, c);
      triples.push_back({a, b, c});
    };
    std::vector<i64> res(g.n + 1, 0);
    for (int d = g.n - 1; d >= 0; --d) {
      int v = order[d];
      std::vector<int> nb;
      for (int w : g.adj[v]) {
        if (In(w, d + 1)) nb.push_back(w);
      }
      for (size_t x = 0; x < nb.size(); ++x) {  // v в центре
        for (size_t y = x + 1; y < nb.size(); ++y) {
          if (!g.Has(nb[x], nb[y])) take(nb[x], v, nb[y]);
        }
      }
      for (int b : nb) {  // v на конце цепи v–b–c
        for (int c : g.adj[b]) {
          if (c != v && In(c, d + 1) && !g.Has(v, c)) take(v, b, c);
        }
      }
      res[d] = i64(triples.size());
    }
    return res;
  }

  SuffixBounds Compute(const std::vector<std::string>& names) const {
    auto on = [&](const char* s) { return std::find(names.begin(), names.end(), s) != names.end(); };
    int n = g.n;
    SuffixBounds sb;
    for (auto* v : {&sb.triv, &sb.peel, &sb.mis, &sb.p3, &sb.star, &sb.star_k, &sb.loc, &sb.best}) v->assign(n + 1, 0);
    i64 e = 0;
    for (int d = n - 1; d >= 0; --d) {
      for (int w : g.adj[order[d]]) e += In(w, d + 1);
      sb.triv[d] = std::max<i64>(0, MinPairs(n - d, k) - e);
    }
    if (on("p3")) sb.p3 = P3Incremental(sb.root_p3);
    int stride = std::max(1, n / kExpensiveSamples);
    for (int d = 0; d < n; ++d) {
      bool sample = d % stride == 0;
      if (sample && on("peel")) sb.peel[d] = Peel(d);
      if (sample && on("mis")) sb.mis[d] = Mis(d);
      if (sample && on("star")) std::tie(sb.star[d], sb.star_k[d]) = Stars(d);
      if (sample && on("loc")) sb.loc[d] = Loc(d);
    }
    for (int d = n - 1; d >= 0; --d) {
      sb.best[d] = std::max({sb.triv[d], sb.peel[d], sb.mis[d], sb.p3[d], sb.star[d], sb.star_k[d], sb.loc[d],
                             sb.best[d + 1]});  // OPT(G[U_d]) ≥ OPT(G[U_{d+1}])
    }
    return sb;
  }
};

// ---------- ветвление ----------

using Clock = std::chrono::steady_clock;

struct Search {
  const Graph& g;
  int k;
  const std::vector<int>& order;
  const std::vector<i64>& rest;  // rest[d]: нижняя оценка OPT(G[U_d]), rest[n] = 0
  int start;
  Clock::time_point deadline;

  std::vector<int> label, size, cnt, degA;
  int used = 0;
  i64 costA = 0, ub = kInf, nodes = 0;
  std::vector<int> bestLabel;
  bool timedOut = false;
  std::vector<std::vector<std::pair<i64, int>>> kids;  // по глубине: (оценка, кластер) детей в порядке обхода
  std::vector<size_t> kidAt;

  Search(const Graph& graph, int kk, const std::vector<int>& ord, const std::vector<i64>& r, int st,
         Clock::time_point dl)
      : g(graph), k(kk), order(ord), rest(r), start(st), deadline(dl), label(graph.n, -1), size(kk, 0),
        cnt(size_t(graph.n) * kk, 0), degA(graph.n, 0), kids(graph.n + 1), kidAt(graph.n + 1, 0) {}

  i64 Cost(int w, int c) const { return size[c] + degA[w] - 2 * i64(cnt[size_t(w) * k + c]); }

  void Assign(int v, int c, i64 inc) {
    label[v] = c;
    costA += inc;
    if (c == used) ++used;
    ++size[c];
    for (int w : g.adj[v]) {
      ++cnt[size_t(w) * k + c];
      ++degA[w];
    }
  }

  void Undo(int v, int c, i64 inc) {
    for (int w : g.adj[v]) {
      --cnt[size_t(w) * k + c];
      --degA[w];
    }
    --size[c];
    if (size[c] == 0) --used;  // новый кластер всегда последний по номеру
    costA -= inc;
    label[v] = -1;
  }

  // Оценки детей узла глубины d: для каждой свободной вершины w минимум стоимости её пар с назначенными и v.
  void Children(int d, std::vector<std::pair<i64, int>>& out) {
    int v = order[d];
    int nChild = used + (used < k ? 1 : 0);
    std::vector<i64> sum(nChild, 0);
    for (int i = d + 1; i < g.n; ++i) {
      int w = order[i];
      i64 b1 = kInf, b2 = kInf;
      int a1 = -1;
      for (int c = 0; c < used; ++c) {
        i64 x = Cost(w, c);
        if (x < b1) {
          b2 = b1;
          b1 = x;
          a1 = c;
        } else if (x < b2) {
          b2 = x;
        }
      }
      i64 adj = g.Has(w, v);
      i64 empty = used < k ? degA[w] : kInf;  // все пустые кластеры для w равноценны
      for (int c = 0; c < used; ++c) {
        i64 other = std::min(c == a1 ? b2 : b1, empty);
        sum[c] += std::min(Cost(w, c) + 1 - adj, other + adj);
      }
      if (used < k) {
        i64 m = std::min(i64(degA[w]) + 1 - adj, b1 + adj);
        if (used + 1 < k) m = std::min(m, i64(degA[w]) + adj);
        sum[used] += m;
      }
    }
    out.clear();
    for (int c = 0; c < nChild; ++c) {
      i64 inc = c < used ? Cost(v, c) : degA[v];
      out.push_back({costA + inc + sum[c] + rest[d + 1], c});
    }
    std::sort(out.begin(), out.end());
  }

  void Dfs(int d) {
    if ((++nodes & kTimeCheckMask) == 0 && Clock::now() > deadline) timedOut = true;
    if (timedOut) return;
    if (d == g.n) {
      if (costA < ub) {
        ub = costA;
        bestLabel = label;
      }
      return;
    }
    auto& ch = kids[d];
    Children(d, ch);
    int v = order[d];
    for (kidAt[d] = 0; kidAt[d] < ch.size(); ++kidAt[d]) {
      auto [bound, c] = ch[kidAt[d]];
      if (bound >= ub) break;
      i64 inc = c < used ? Cost(v, c) : degA[v];
      Assign(v, c, inc);
      Dfs(d + 1);
      Undo(v, c, inc);
      if (timedOut) return;
    }
    ch.clear();
  }

  // Нижняя оценка после остановки: минимум оценок необойдённых детей на текущем пути (включая начатого).
  i64 OpenBound(i64 rootBound) const {
    i64 lb = ub;
    bool any = false;
    for (int d = start; d <= g.n; ++d) {
      for (size_t i = kidAt[d]; i < kids[d].size(); ++i) {
        lb = std::min(lb, kids[d][i].first);
        any = true;
      }
    }
    return any ? lb : std::min(ub, rootBound);
  }

  void Run() {
    if (start == g.n) {
      ub = 0;
      return;
    }
    Dfs(start);
  }
};

// Стоимость разметки, пересчитанная по всем парам: независимая проверка свидетеля.
i64 Score(const Graph& g, const std::vector<int>& lab, int from, const std::vector<int>& order) {
  i64 f = 0;
  for (int i = from; i < g.n; ++i) {
    for (int j = i + 1; j < g.n; ++j) {
      int a = order[i], b = order[j];
      f += (lab[a] == lab[b]) != g.Has(a, b);
    }
  }
  return f;
}

// ---------- запуск ----------

struct Options {
  std::string graph, labels, labelsOut, packingOut, orderMode = "degree";
  int k = 2;
  double seconds = 60;
  i64 ub = kInf;
  bool rds = false;
  std::vector<std::string> bounds = {"triv"};
};

Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string key = argv[i], val = argv[i + 1];
    if (key == "--graph") o.graph = val;
    else if (key == "--k") o.k = std::stoi(val);
    else if (key == "--seconds") o.seconds = std::stod(val);
    else if (key == "--labels") o.labels = val;
    else if (key == "--labels-out") o.labelsOut = val;
    else if (key == "--packing-out") o.packingOut = val;
    else if (key == "--ub") o.ub = std::stoll(val);
    else if (key == "--order") o.orderMode = val;
    else if (key == "--rds") o.rds = val == "1";
    else if (key == "--bounds") {
      o.bounds.clear();
      std::stringstream ss(val);
      for (std::string t; std::getline(ss, t, ',');) o.bounds.push_back(t);
    }
  }
  return o;
}

int main(int argc, char** argv) {
  Options o = Parse(argc, argv);
  Graph g = ReadMatrix(o.graph);
  int n = g.n, k = std::max(1, std::min(o.k, std::max(1, n)));
  auto t0 = Clock::now();
  auto deadline = t0 + std::chrono::microseconds(i64(o.seconds * 1e6));
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  if (o.orderMode == "degree") {
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return g.adj[a].size() > g.adj[b].size(); });
  }
  i64 m = 0;
  for (int v = 0; v < n; ++v) m += i64(g.adj[v].size());
  m /= 2;

  Suffix suffix(g, k, order);
  SuffixBounds sb = suffix.Compute(o.bounds);
  double boundSeconds = std::chrono::duration<double>(Clock::now() - t0).count();

  // Начальная верхняя граница: разметка из файла (номера кластеров сжимаются), иначе --ub.
  i64 ub = o.ub;
  std::vector<int> bestLabel;
  if (!o.labels.empty()) {
    std::ifstream in(o.labels);
    std::vector<int> lab(n), map;
    for (int& x : lab) in >> x;
    std::vector<int> ids(lab);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (int(ids.size()) <= k) {
      for (int& x : lab) x = int(std::lower_bound(ids.begin(), ids.end(), x) - ids.begin());
      i64 f = Score(g, lab, 0, order);
      if (f < ub + 1) {
        ub = f + 1;  // ищем не хуже: решение из файла само станет рекордом, если лучше не найдём
        bestLabel = lab;
      }
    }
  }

  std::vector<i64> rest = sb.best;
  int rdsDone = 0;
  i64 nodes = 0, lb = 0, best = kInf;
  bool done = false;
  if (o.rds) {
    // Матрёшка: точные OPT(G[U_d]) от d = n − 1 до 0. Рекорд суффикса: решение предыдущего и лучшее место order[d].
    std::vector<int> prevLabel(n, -1);
    rest[n] = 0;
    for (int d = n - 1; d >= 0; --d) {
      int v = order[d];
      std::vector<int> lab = prevLabel;
      i64 seed = kInf;
      int used = 0;
      for (int i = d + 1; i < n; ++i) used = std::max(used, lab[order[i]] + 1);
      int bestC = -1;
      for (int c = 0; c < std::min(used + 1, k); ++c) {
        i64 inc = 0;
        for (int i = d + 1; i < n; ++i) inc += (lab[order[i]] == c) != g.Has(v, order[i]);
        if (d + 1 == n || inc < seed) seed = inc, bestC = c;
      }
      lab[v] = bestC;
      i64 seedF = (d + 1 < n ? rest[d + 1] : 0) + seed;
      Search s(g, k, order, rest, d, deadline);
      s.ub = seedF + 1;
      s.bestLabel = lab;
      s.Run();
      nodes += s.nodes;
      if (s.timedOut) {
        lb = std::max(sb.best[0], s.OpenBound(rest[d]));
        break;
      }
      rest[d] = s.ub < seedF + 1 ? s.ub : seedF;
      prevLabel = s.ub < seedF + 1 ? s.bestLabel : lab;
      ++rdsDone;
      if (d == 0) {
        done = true;
        best = rest[0];
        bestLabel = prevLabel;
        lb = best;
      }
    }
    if (!done && !bestLabel.empty()) best = Score(g, bestLabel, 0, order);
  } else {
    Search s(g, k, order, rest, 0, deadline);
    s.ub = ub;
    s.bestLabel = bestLabel;
    s.Run();
    nodes = s.nodes;
    if (!s.bestLabel.empty()) {
      bestLabel = s.bestLabel;
      best = Score(g, bestLabel, 0, order);
    }
    done = !s.timedOut;
    lb = done ? (best < kInf ? best : ub) : std::max(sb.best[0], s.OpenBound(sb.best[0]));
  }
  double seconds = std::chrono::duration<double>(Clock::now() - t0).count();

  if (!o.labelsOut.empty() && !bestLabel.empty()) {
    std::ofstream out(o.labelsOut);
    for (int v = 0; v < n; ++v) out << bestLabel[v] << (v + 1 == n ? "\n" : " ");
  }
  if (!o.packingOut.empty()) {
    std::ofstream out(o.packingOut);
    for (auto& t : sb.root_p3) out << t[0] << ' ' << t[1] << ' ' << t[2] << '\n';
  }
  std::string bl;
  for (auto& s : o.bounds) bl += (bl.empty() ? "" : ",") + s;
  std::printf("{\"n\": %d, \"m\": %lld, \"k\": %d, \"bounds\": \"%s\", \"rds\": %d, \"root\": {\"triv\": %lld, "
              "\"peel\": %lld, \"mis\": %lld, \"p3\": %lld, \"star\": %lld, \"star_k\": %lld, \"loc\": %lld, \"best\": "
              "%lld}, \"f\": %lld, \"lb\": %lld, \"optimal\": %s, \"nodes\": %lld, \"rds_done\": %d, "
              "\"bound_seconds\": %.3f, \"seconds\": %.3f}\n",
              n, m, k, bl.c_str(), int(o.rds), sb.triv[0], sb.peel[0], sb.mis[0], sb.p3[0], sb.star[0], sb.star_k[0],
              sb.loc[0], sb.best[0], best < kInf ? best : -1, lb, done ? "true" : "false", nodes, rdsDone, boundSeconds,
              seconds);
  return 0;
}
