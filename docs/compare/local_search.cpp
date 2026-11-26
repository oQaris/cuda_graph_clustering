// Локальный поиск для задачи CE≤k и приближённые алгоритмы на его основе: CSW (Coleman, Saunderson, Wirth, ESA 2008;
// k = 2, оценка 2), A1 (Ильев, Ильева, Моршинин, ПДМ 2019, № 45, алгоритм 4; k = 3, оценка 6) и LS_k из заданного
// разбиения (A3 той же работы — LS_3 после A2 из approx.cpp).
// Шаг LS переносит одну вершину в другой кластер с наибольшим уменьшением ρ; при равенстве берётся вершина с меньшим
// номером, затем кластер с меньшим номером, как в спуске cc_gpu без --shuffle-ties. Лучший ход ищется деревьями
// максимумов по парам кластеров (откуда, куда), поэтому ход стоит O(k² + k · d(v) · log n).
// Сборка: g++ -O2 -std=c++17 -fopenmp local_search.cpp -o local_search;
//         cl /O2 /std:c++17 /EHsc /openmp /utf-8 local_search.cpp.
#include <atomic>
#include <cstdio>

#include "compare_graph.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

constexpr i64 kEmpty = std::numeric_limits<i64>::min();
constexpr i64 kLow = i64(1) << 32;

// Ключ хода: сначала выигрыш, при равенстве меньшая вершина.
inline i64 Pack(i64 gain, int v) { return gain * kLow + (kLow - 1 - v); }
inline i64 GainOf(i64 key) { return key >> 32; }
inline int VertexOf(i64 key) { return int(kLow - 1 - (key & (kLow - 1))); }

// Подграф G[S] с номерами 0 … r − 1 по возрастанию номера в G, так что порядок вершин сохраняется.
struct Sub {
  int r = 0;
  i64 m = 0;
  std::vector<i64> start;
  std::vector<int> nbr;
  std::vector<int> orig;
};

void Induce(const Graph& g, const std::vector<char>& keep, Sub& s, std::vector<int>& local) {
  s.orig.clear();
  for (int v = 0; v < g.n; ++v) {
    if (keep[v]) local[v] = int(s.orig.size()), s.orig.push_back(v);
  }
  s.r = int(s.orig.size());
  s.start.assign(s.r + 1, 0);
  s.nbr.clear();
  for (int i = 0; i < s.r; ++i) {
    const int v = s.orig[i];
    for (i64 j = g.start[v]; j < g.start[v + 1]; ++j) {
      if (keep[g.nbr[j]]) s.nbr.push_back(local[g.nbr[j]]);
    }
    s.start[i + 1] = i64(s.nbr.size());
  }
  s.m = i64(s.nbr.size()) / 2;
}

struct MaxTree {
  int size = 1;
  std::vector<i64> a;
  void Reset(int r) {
    size = 1;
    while (size < r) size <<= 1;
    a.assign(size_t(2) * size, kEmpty);
  }
  void Build() {
    for (int i = size - 1; i >= 1; --i) a[i] = std::max(a[2 * i], a[2 * i + 1]);
  }
  void Set(int i, i64 value) {
    i += size;
    a[i] = value;
    for (i >>= 1; i >= 1; i >>= 1) a[i] = std::max(a[2 * i], a[2 * i + 1]);
  }
  i64 Top() const { return a[1]; }
};

// Состояние LS_k на подграфе: метки, число соседей в каждом кластере, размеры, деревья ходов (a, b).
struct Local {
  int k = 2;
  std::vector<int> lab;
  std::vector<int> cnt;  // cnt[x · k + c] — соседи x в кластере c
  std::vector<i64> size;
  std::vector<MaxTree> trees;  // trees[a · k + b], a ≠ b: вершины кластера a, ключ 2 (cnt_b − cnt_a)
  i64 rho = 0;
  i64 moves = 0;

  i64 Key(int x, int to) const { return Pack(2 * i64(cnt[size_t(x) * k + to] - cnt[size_t(x) * k + lab[x]]), x); }

  void Start(const Sub& s) {
    cnt.assign(size_t(s.r) * k, 0);
    size.assign(k, 0);
    trees.resize(size_t(k) * k);
    i64 own = 0;
    for (int x = 0; x < s.r; ++x) {
      ++size[lab[x]];
      for (i64 j = s.start[x]; j < s.start[x + 1]; ++j) ++cnt[size_t(x) * k + lab[s.nbr[j]]];
      own += cnt[size_t(x) * k + lab[x]];
    }
    rho = s.m - own;
    for (int c = 0; c < k; ++c) rho += Pairs(size[c]);
    for (int a = 0; a < k; ++a) {
      for (int b = 0; b < k; ++b) {
        if (a != b) trees[a * k + b].Reset(s.r);
      }
    }
    for (int x = 0; x < s.r; ++x) {
      for (int b = 0; b < k; ++b) {
        if (b != lab[x]) trees[lab[x] * k + b].a[trees[lab[x] * k + b].size + x] = Key(x, b);
      }
    }
    for (int a = 0; a < k; ++a) {
      for (int b = 0; b < k; ++b) {
        if (a != b) trees[a * k + b].Build();
      }
    }
  }

  void Refresh(int x) {
    for (int b = 0; b < k; ++b) {
      if (b != lab[x]) trees[lab[x] * k + b].Set(x, Key(x, b));
    }
  }

  // Спуск до локального оптимума.
  void Descend(const Sub& s) {
    for (;;) {
      i64 best_gain = 0;
      int best_v = -1, best_to = -1;
      for (int a = 0; a < k; ++a) {
        for (int b = 0; b < k; ++b) {
          if (a == b) continue;
          const i64 top = trees[a * k + b].Top();
          if (top == kEmpty) continue;
          const i64 gain = size[a] - size[b] - 1 + GainOf(top);
          const int v = VertexOf(top);
          if (gain > best_gain || (gain == best_gain && best_v >= 0 && (v < best_v || (v == best_v && b < best_to)))) {
            best_gain = gain, best_v = v, best_to = b;
          }
        }
      }
      if (best_v < 0) return;
      const int v = best_v, from = lab[v], to = best_to;
      for (int b = 0; b < k; ++b) {
        if (b != from) trees[from * k + b].Set(v, kEmpty);
      }
      lab[v] = to;
      --size[from], ++size[to];
      for (i64 j = s.start[v]; j < s.start[v + 1]; ++j) {
        const int y = s.nbr[j];
        --cnt[size_t(y) * k + from], ++cnt[size_t(y) * k + to];
        Refresh(y);
      }
      Refresh(v);
      rho -= best_gain;
      ++moves;
    }
  }
};

// CSW на подграфе: старт из каждой вершины v (N[v] — кластер 0, остальные — 1), спуск LS_2, лучший результат.
// Старты по возрастанию v, при равном ρ остаётся более ранний. Возвращает false, если истёк лимит.
struct Best {
  i64 rho = kInf;
  i64 key = kInf;  // порядок кандидата для выбора при равном ρ
  std::vector<int> lab;
  void Offer(i64 rho_, i64 key_, const std::vector<int>& lab_) {
    if (rho_ > rho || (rho_ == rho && key_ >= key)) return;
    rho = rho_, key = key_, lab = lab_;
  }
};

void StartLabels(const Sub& s, int v, std::vector<int>& lab) {
  lab.assign(s.r, 1);
  lab[v] = 0;
  for (i64 j = s.start[v]; j < s.start[v + 1]; ++j) lab[s.nbr[j]] = 0;
}

bool CswSequential(const Sub& s, Local& ls, Best& best, double deadline, const std::atomic<bool>& stopped) {
  ls.k = 2;
  for (int v = 0; v < s.r; ++v) {
    if (stopped || Now() > deadline) return false;
    StartLabels(s, v, ls.lab);
    ls.Start(s);
    ls.Descend(s);
    best.Offer(ls.rho, v, ls.lab);
  }
  return true;
}

// ---------- запуск ----------

struct Options {
  std::string algorithm = "csw";
  int k = 0;
  std::string graph, edges, init, labels_out;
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
    else if (a == "--init") o.init = next();
    else if (a == "--threads") o.threads = std::stoi(next());
    else if (a == "--time-limit") o.time_limit = std::stod(next());
    else if (a == "--labels-out") o.labels_out = next();
    else throw std::runtime_error("unknown option " + a);
  }
  if (o.algorithm == "csw") o.k = 2;
  else if (o.algorithm == "a1") o.k = 3;
  else if (o.algorithm != "ls") throw std::runtime_error("--algorithm csw | a1 | ls");
  if (o.algorithm == "ls" && (o.k < 2 || o.init.empty())) throw std::runtime_error("ls: --k >= 2 and --init");
  if (o.graph.empty() == o.edges.empty()) throw std::runtime_error("one of --graph, --edges");
  return o;
}

struct Outcome {
  Best best;
  bool complete = true;
  i64 roots_done = 0;
  i64 moves = 0;
};

Outcome RunCsw(const Graph& g, int threads, double deadline) {
  Sub s;
  std::vector<char> keep(g.n, 1);
  std::vector<int> local(g.n);
  Induce(g, keep, s, local);
  std::vector<Best> best(threads);
  std::vector<Local> ls(threads);
  std::atomic<bool> stopped{false};
  i64 done = 0, moves = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : done, moves)
  for (int v = 0; v < g.n; ++v) {
#ifdef _OPENMP
    const int t = omp_get_thread_num();
#else
    const int t = 0;
#endif
    if (stopped || Now() > deadline) {
      stopped = true;
      continue;
    }
    Local& w = ls[t];
    w.k = 2;
    w.moves = 0;
    StartLabels(s, v, w.lab);
    w.Start(s);
    w.Descend(s);
    best[t].Offer(w.rho, v, w.lab);
    moves += w.moves;
    ++done;
  }
  Outcome out;
  for (auto& b : best) out.best.Offer(b.rho, b.key, b.lab);
  out.roots_done = done;
  out.complete = done == g.n;
  out.moves = moves;
  return out;
}

// A1: для каждой w кластер V_1 = N[w]; если V_1 = V, кандидат K_n, иначе CSW на G[V \ V_1] даёт V_2, V_3.
Outcome RunA1(const Graph& g, int threads, double deadline) {
  Outcome out;
  if (g.n <= 2) {  // шаг 1: M_1 = G
    std::vector<int> lab(g.n, 0);
    if (g.n == 2 && g.m == 0) lab[1] = 1;
    out.best.Offer(0, 0, lab);
    return out;
  }
  std::vector<Best> best(threads);
  std::atomic<bool> stopped{false};
  i64 done = 0, moves = 0;
#pragma omp parallel reduction(+ : done, moves)
  {
#ifdef _OPENMP
    const int t = omp_get_thread_num();
#else
    const int t = 0;
#endif
    Sub s;
    Local ls;
    Best inner;
    std::vector<char> keep(g.n);
    std::vector<int> local(g.n), lab(g.n);
#pragma omp for schedule(dynamic, 1)
    for (int w = 0; w < g.n; ++w) {
      if (stopped || Now() > deadline) {
        stopped = true;
        continue;
      }
      std::fill(keep.begin(), keep.end(), 1);
      keep[w] = 0;
      for (i64 j = g.start[w]; j < g.start[w + 1]; ++j) keep[g.nbr[j]] = 0;
      const i64 a = g.Degree(w) + 1;
      if (a == g.n) {
        std::fill(lab.begin(), lab.end(), 0);
        best[t].Offer(Pairs(g.n) - g.m, w, lab);
        ++done;
        continue;
      }
      i64 twice_inside = 0, cut = 0;  // рёбра внутри V_1 (дважды) и между V_1 и остальными
      for (int x = 0; x < g.n; ++x) {
        if (keep[x]) continue;
        for (i64 j = g.start[x]; j < g.start[x + 1]; ++j) (keep[g.nbr[j]] ? cut : twice_inside) += 1;
      }
      const i64 first = Pairs(a) - twice_inside / 2 + cut;
      Induce(g, keep, s, local);
      inner = Best();
      ls.moves = 0;
      const bool full = CswSequential(s, ls, inner, deadline, stopped);
      moves += ls.moves;
      if (inner.rho < kInf) {
        for (int x = 0; x < g.n; ++x) lab[x] = keep[x] ? 1 + inner.lab[local[x]] : 0;
        best[t].Offer(first + inner.rho, w, lab);
      }
      if (full) ++done;
      else stopped = true;
    }
  }
  for (auto& b : best) out.best.Offer(b.rho, b.key, b.lab);
  out.roots_done = done;
  out.complete = done == g.n;
  out.moves = moves;
  return out;
}

Outcome RunLs(const Graph& g, int k, const std::string& init) {
  std::ifstream in(init);
  if (!in) throw std::runtime_error("cannot read " + init);
  Sub s;
  std::vector<char> keep(g.n, 1);
  std::vector<int> local(g.n);
  Induce(g, keep, s, local);
  Local ls;
  ls.k = k;
  ls.lab.resize(g.n);
  for (int v = 0; v < g.n; ++v) {
    if (!(in >> ls.lab[v]) || ls.lab[v] < 0 || ls.lab[v] >= k) throw std::runtime_error("bad label in " + init);
  }
  ls.Start(s);
  ls.Descend(s);
  Outcome out;
  out.best.Offer(ls.rho, 0, ls.lab);
  out.moves = ls.moves;
  return out;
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
    const Graph g = o.graph.empty() ? ReadEdges(o.edges) : ReadMatrix(o.graph);
    const double load_seconds = Now() - t_load;
    const double t0 = Now();
    const double deadline = o.time_limit > 0 ? t0 + o.time_limit : 1e300;
    Outcome out = o.algorithm == "csw" ? RunCsw(g, threads, deadline)
                  : o.algorithm == "a1" ? RunA1(g, threads, deadline)
                                        : RunLs(g, o.k, o.init);
    const double seconds = Now() - t0;
    if (out.best.rho >= kInf) {
      std::printf("{\"algorithm\": \"%s\", \"k\": %d, \"n\": %d, \"m\": %lld, \"f\": null, \"status\": \"timeout\", "
                  "\"seconds\": %.6f, \"roots_done\": %lld, \"threads\": %d}\n",
                  o.algorithm.c_str(), o.k, g.n, g.m, seconds, out.roots_done, threads);
      return 0;
    }
    const i64 check = Cost(g, out.best.lab);
    if (check != out.best.rho) {
      std::fprintf(stderr, "cost mismatch: search %lld, labels %lld\n", out.best.rho, check);
      return 2;
    }
    if (!o.labels_out.empty()) {
      std::ofstream file(o.labels_out);
      for (int c : out.best.lab) file << c << '\n';
    }
    std::printf("{\"algorithm\": \"%s\", \"k\": %d, \"n\": %d, \"m\": %lld, \"f\": %lld, \"clusters\": %d, "
                "\"status\": \"%s\", \"seconds\": %.6f, \"load_seconds\": %.3f, \"roots_done\": %lld, \"moves\": %lld, "
                "\"threads\": %d}\n",
                o.algorithm.c_str(), o.k, g.n, g.m, out.best.rho, ClusterCount(out.best.lab),
                out.complete ? "ok" : "timeout", seconds, load_seconds, out.roots_done, out.moves, threads);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
