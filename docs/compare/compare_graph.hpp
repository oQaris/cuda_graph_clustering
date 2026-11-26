// Граф для программ сравнения (approx.cpp, local_search.cpp): чтение матрицы и списка рёбер, списки смежности,
// рёбра к старшим вершинам для подсчёта треугольников, битовая матрица и значение ρ разбиения.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
inline int PopCount(uint64_t x) { return int(__popcnt64(x)); }
inline int LowBit(uint64_t x) {
  unsigned long i;
  _BitScanForward64(&i, x);
  return int(i);
}
#else
inline int PopCount(uint64_t x) { return __builtin_popcountll(x); }
inline int LowBit(uint64_t x) { return __builtin_ctzll(x); }
#endif

using i64 = long long;
constexpr int kWordBits = 64;
constexpr i64 kInf = std::numeric_limits<i64>::max() / 4;

inline i64 Pairs(i64 s) { return s * (s - 1) / 2; }

inline double Now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct Graph {
  int n = 0;
  i64 m = 0;
  std::vector<i64> start;  // списки смежности подряд, по возрастанию номера
  std::vector<int> nbr;
  std::vector<i64> out_start;  // рёбра к вершинам старше по порядку (степень, номер): каждый треугольник один раз
  std::vector<int> out;
  int words = 0;
  std::vector<uint64_t> bits;  // битовая матрица, пусто в режиме списков
  int Degree(int v) const { return int(start[v + 1] - start[v]); }
  const uint64_t* Row(int v) const { return &bits[size_t(v) * words]; }
  bool Adjacent(int a, int b) const { return std::binary_search(nbr.begin() + start[a], nbr.begin() + start[a + 1], b); }
};

inline Graph Build(int n, std::vector<std::pair<int, int>>& edges) {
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
  auto older = [&](int a, int b) { return std::make_pair(g.Degree(a), a) < std::make_pair(g.Degree(b), b); };
  g.out_start.assign(n + 1, 0);
  for (int v = 0; v < n; ++v) {
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) g.out_start[v + 1] += older(v, g.nbr[i]);
  }
  for (int v = 0; v < n; ++v) g.out_start[v + 1] += g.out_start[v];
  g.out.resize(size_t(g.out_start[n]));
  for (int v = 0; v < n; ++v) {
    i64 p = g.out_start[v];
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
      if (older(v, g.nbr[i])) g.out[p++] = g.nbr[i];
    }
  }
  return g;
}

inline std::string ReadWholeFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Матрица в формате cc_gpu --save-graph: n, затем n строк из 0 и 1.
inline Graph ReadMatrix(const std::string& path) {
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

// Список рёбер как у cc_gpu --edges: номера любые, вершина — ранг номера; петля сохраняет изолированную вершину.
inline Graph ReadEdges(const std::string& path) {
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

inline void BuildBits(Graph& g) {
  g.words = (g.n + kWordBits - 1) / kWordBits;
  g.bits.assign(size_t(g.n) * g.words, 0);
  for (int v = 0; v < g.n; ++v) {
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
      const int u = g.nbr[i];
      g.bits[size_t(v) * g.words + u / kWordBits] |= uint64_t(1) << (u % kWordBits);
    }
  }
}

// ρ(G, M) для разбиения с номерами кластеров lab[v] ∈ [0, n]: m + Σ C(|V_c|, 2) − 2 · (рёбра внутри кластеров).
inline i64 Cost(const Graph& g, const std::vector<int>& lab) {
  std::vector<i64> size(g.n + 1, 0);
  for (int c : lab) ++size[c];
  i64 f = g.m;
  for (i64 s : size) f += Pairs(s);
  for (int v = 0; v < g.n; ++v) {
    for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
      if (g.nbr[i] > v && lab[g.nbr[i]] == lab[v]) f -= 2;
    }
  }
  return f;
}

// Число кластеров разбиения (непустых номеров).
inline int ClusterCount(const std::vector<int>& lab) {
  std::vector<char> used(lab.size() + 1, 0);
  int clusters = 0;
  for (int c : lab) clusters += !used[c], used[c] = 1;
  return clusters;
}
