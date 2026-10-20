// Спуск при k = 2. Отдельные ядра, а не общее: у вершины единственный ход — в другой кластер, и её состояние
// сводится к одному числу e = G[1][v] - G[0][v], которое не зависит от метки:
//   Δf(0 -> 1) = s - 2e,  Δf(1 -> 0) = 2 - s + 2e,  где s = n1 - n0 + 1;
//   перенос любой вершины в кластер 1 прибавляет к e каждого её соседа 2, в кластер 0 — вычитает, а своё e не меняет.
// Так состояние особи помещается в регистры (узкий путь) или в одно слово на вершину (широкий), а ход не читает G.
// В ключе хода вместо пары кластеров — метка вершины: цель однозначна.
#pragma once

#include "cc_gpu_common.cuh"
#include "cc_gpu_tuning.cuh"
#include "cc_graph.hpp"

namespace cc::gpu {

constexpr int kEStep = 2;  // на сколько перенос вершины меняет e её соседа
// Вершины варпа лежат в одном слове строки смежности: загрузка одна на варп, а бит потока в слове — его lane.
static_assert(kWarpSize == (int)kWordBits, "one adjacency word per warp");

// s = n1 - n0 + 1 и Δ переноса вершины с меткой label и разностью e при нём.
__device__ __forceinline__ int K2Gap(int n, int n0) { return n - 2 * n0 + 1; }
__device__ __forceinline__ int K2Delta(unsigned label, int s, int e) { return label ? 2 - s + 2 * e : s - 2 * e; }

// Поток ядер k = 2 узкого пути: e и бит метки каждой своей вершины u = tid + j * kThreads, j < kVpt, и лучший ход
// среди них. kShuffle: ничьи по перестановке вершин, как у общего ядра; в ключе хода тогда вместо вершины её ранг.
template <int kThreads, int kVpt, bool kShuffle>
struct K2Thread {
  using Key = MoveKey<unsigned>;
  static_assert(kVpt <= (int)(8 * sizeof(unsigned)), "labels of a thread are packed into one unsigned");
  static_assert(kMaxVerticesNarrow < Key::kOffset && 2 * kMaxVerticesNarrow < (1 << Key::kHalfBits),
                "n and vertex << 1 | label must fit the halves of a 32-bit key");
  static constexpr int kIdleE = -(1 << 29);  // e вершины за n: её перенос не улучшает f, а правку отсекает active

  int e[kVpt];
  unsigned label = 0;
  unsigned active = 0;
  VertexRanks ranks;
  int rank_first = 0;
  int rank_step = 0;
  int best_delta = 0;  // лучший ход: Δ, номер j, ранг и e его вершины
  int best_j = 0;
  int best_rank = -1;
  int best_e = 0;

  __device__ __forceinline__ K2Thread(int n, const int* labels, const Gain* g, uint64_t ties, int sol) {
#pragma unroll
    for (int j = 0; j < kVpt; ++j) {
      const int v = threadIdx.x + j * kThreads;
      e[j] = kIdleE;
      if (v < n) {
        e[j] = (int)g[n + v] - (int)g[v];
        label |= (unsigned)labels[v] << j;
        active |= 1u << j;
      }
    }
    if constexpr (kShuffle) {
      ranks = SlotRanks(ties, sol, n);
      rank_first = ranks.Rank(threadIdx.x);
      rank_step = ranks.Step(kThreads);  // ранги своих вершин поток получает приращением, без деления
    }
  }

  // Лучший ход по своим вершинам; перед оценкой вершины j вызывается shift(j). Перебор по возрастанию j со строгим
  // сравнением даёт при равной Δ меньшую вершину, с kShuffle сравниваются ранги.
  template <typename Shift>
  __device__ __forceinline__ void Scan(int s, Shift&& shift) {
    best_delta = 0;
    best_rank = -1;
    int rank = rank_first;
#pragma unroll
    for (int j = 0; j < kVpt; ++j) {
      shift(j);
      const int delta = K2Delta((label >> j) & 1u, s, e[j]);
      if (delta < best_delta || (kShuffle && delta == best_delta && rank < best_rank)) {
        best_delta = delta;
        best_j = j;
        best_rank = rank;
        best_e = e[j];
      }
      if constexpr (kShuffle) rank = ranks.Next(rank, rank_step);
    }
  }
  __device__ __forceinline__ void Scan(int s) {
    Scan(s, [](int) {});
  }

  // Перенос вершины со строкой смежности row на step меняет e её соседей. За конец строки выходят только вершины за
  // пределами n: им хватит последнего слова.
  __device__ __forceinline__ void Shift(int j, const uint32_t* row, int words, int step) {
    const int word = min((int)((threadIdx.x + j * kThreads) / kWordBits), words - 1);
    if ((__ldg(row + word) & (1u << threadIdx.x % kWordBits)) && ((active >> j) & 1u)) e[j] += step;
  }

  // Ключ лучшего хода: Δ и вершина << 1 | метка (цель однозначна); kNone, если улучшающего хода нет.
  __device__ __forceinline__ unsigned BestKey() const {
    if (best_delta >= 0) return Key::kNone;
    const unsigned vertex = kShuffle ? best_rank : threadIdx.x + best_j * kThreads;
    return Key::Pack(best_delta, vertex << 1 | ((label >> best_j) & 1u));
  }
  __device__ __forceinline__ int Vertex(unsigned key) const {
    const int packed = (int)(Key::Move(key) >> 1);
    return kShuffle ? ranks.Vertex(packed) : packed;
  }
  __device__ __forceinline__ void Flip(int v) {
    if (v % kThreads == (int)threadIdx.x) label ^= 1u << (v / kThreads);
  }

  // G восстанавливается из e и степени: глобальная G за спуск не менялась, а сумма её строк и есть степень.
  __device__ __forceinline__ void Store(int n, int* labels, Gain* g) const {
#pragma unroll
    for (int j = 0; j < kVpt; ++j) {
      const int v = threadIdx.x + j * kThreads;
      if (v < n) {
        const int degree = (int)g[v] + (int)g[n + v];
        labels[v] = (label >> j) & 1u;
        g[v] = (Gain)((degree - e[j]) / 2);
        g[n + v] = (Gain)((degree + e[j]) / 2);
      }
    }
  }
};

// Узкий путь, всё состояние в регистрах, n0 каждый поток ведёт сам (выбранный ход видят все). За ход память читает
// только строку смежности v, правка e слита со сканом следующего хода.
template <int kThreads, int kVpt, bool kShuffle>
__global__ void __launch_bounds__(kThreads)
    KernelLocalSearch2(const uint32_t* __restrict__ bits, int words, int n, int* all_labels, Gain* all_g, int* sizes,
                       long long* f, unsigned long long* moves, uint64_t ties) {
  using Thread = K2Thread<kThreads, kVpt, kShuffle>;
  using Key = typename Thread::Key;
  constexpr int kWarps = kThreads / kWarpSize;

  const int sol = blockIdx.x;
  int* labels = all_labels + (size_t)sol * n;
  Gain* g = all_g + (size_t)sol * 2 * n;
  __shared__ unsigned warp_best[2][kWarps];

  Thread t(n, labels, g, ties, sol);
  int n0 = sizes[(size_t)sol * 2];
  long long objective = f[sol];
  t.Scan(K2Gap(n, n0));
  unsigned long long applied = 0;
  for (int parity = 0;; parity ^= 1) {
    const unsigned best = BlockMin<kWarps>(t.BestKey(), warp_best[parity]);
    if (best == Key::kNone) break;
    const int v = t.Vertex(best);
    const unsigned from = Key::Move(best) & 1u;
    const int step = from ? -kEStep : kEStep;
    n0 += from ? 1 : -1;
    t.Flip(v);
    const uint32_t* row = bits + (size_t)v * words;
    t.Scan(K2Gap(n, n0), [&](int j) { t.Shift(j, row, words, step); });
    objective += Key::Delta(best);
    ++applied;
  }

  t.Store(n, labels, g);
  if (threadIdx.x == 0) {
    sizes[(size_t)sol * 2] = n0;
    sizes[(size_t)sol * 2 + 1] = n - n0;
  }
  StoreDescent(&f[sol], objective, moves, applied);
}

// Широкий путь: e и метки в регистры блока уже не помещаются. Состояние вершины — слово w = 2e + метка в глобальной
// памяти на месте строки G[0]: G на время спуска не нужна и в конце восстанавливается из e и степени. Через w
// Δ = s - w при метке 0 и w + 1 - s при метке 1. Сетка постоянная, блоков столько, чтобы состояние (4n байт на
// особь) помещалось в L2.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
    KernelLocalSearch2Wide(const uint32_t* __restrict__ bits, int words, int n, int population,
                           const int* __restrict__ degrees, int* all_labels, WideGain* all_g, int* sizes, long long* f,
                           unsigned long long* moves, int* next_individual) {
  using Key = MoveKey<unsigned long long>;
  constexpr int kWarps = kThreads / kWarpSize;

  const int tid = threadIdx.x;
  const uint32_t lane_bit = 1u << (threadIdx.x % kWordBits);
  __shared__ unsigned long long warp_best[2][kWarps];

  for (int sol = ClaimIndividual(next_individual); sol < population; sol = ClaimIndividual(next_individual)) {
    int* labels = all_labels + (size_t)sol * n;
    WideGain* g = all_g + (size_t)sol * 2 * n;
    int* state = g;  // строка G[0]

    auto key_of = [&](int delta, int u, int word) {
      return u < 0 ? Key::kNone : Key::Pack(delta, (unsigned)u << 1 | (unsigned)(word & 1));
    };
    int n0 = sizes[(size_t)sol * 2];
    long long objective = f[sol];
    int s = n - 2 * n0 + 1;
    int best_delta = 0;
    int best_u = -1;
    int best_word = 0;
    for (int u = tid; u < n; u += kThreads) {
      const int word = 2 * (g[n + u] - g[u]) + labels[u];
      state[u] = word;
      const int delta = (word & 1) ? word + 1 - s : s - word;
      if (delta < best_delta) {
        best_delta = delta;
        best_u = u;
        best_word = word;
      }
    }
    unsigned long long key = key_of(best_delta, best_u, best_word);

    unsigned long long applied = 0;
    int parity = 0;
    while (true) {
      const unsigned long long best = BlockMin<kWarps>(key, warp_best[parity]);
      if (best == Key::kNone) break;
      parity ^= 1;

      const unsigned move = Key::Move(best);
      const int v = (int)(move >> 1);
      const int from = (int)(move & 1u);
      n0 += from ? 1 : -1;
      s = n - 2 * n0 + 1;
      const int shift = from ? -2 * kEStep : 2 * kEStep;  // w = 2e + метка меняется вдвое сильнее e
      if (v % kThreads == tid) state[v] ^= 1;

      const uint32_t* row = bits + (size_t)v * words;
      best_delta = 0;
      best_u = -1;
#pragma unroll(tuning::kWideUnroll)
      for (int u = tid; u < n; u += kThreads) {
        int word = state[u];
        if (__ldg(row + u / kWordBits) & lane_bit) {
          word += shift;
          state[u] = word;
        }
        const int delta = (word & 1) ? word + 1 - s : s - word;
        if (delta < best_delta) {
          best_delta = delta;
          best_u = u;
          best_word = word;
        }
      }
      key = key_of(best_delta, best_u, best_word);
      objective += Key::Delta(best);
      ++applied;
    }

    for (int u = tid; u < n; u += kThreads) {
      const int word = state[u];
      const int e = word >> 1;
      const int degree = degrees[u];
      labels[u] = word & 1;
      g[u] = (degree - e) / 2;
      g[n + u] = (degree + e) / 2;
    }
    if (tid == 0) {
      sizes[(size_t)sol * 2] = n0;
      sizes[(size_t)sol * 2 + 1] = n - n0;
    }
    StoreDescent(&f[sol], objective, moves, applied);
  }
}

}  // namespace cc::gpu
