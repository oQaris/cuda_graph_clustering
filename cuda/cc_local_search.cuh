// Общее ядро спуска: годится для любого k и обоих путей. Его рабочее состояние, скан и правку G делит с ним общее ядро
// спуска пачками.
#pragma once

#include <type_traits>

#include "cc_gpu_common.cuh"
#include "cc_graph.hpp"
#include "cc_math.hpp"

namespace cc::gpu {

// G и метки особи на время спуска. kShared: копия в разделяемой памяти (2kn + n байт, хост проверяет заранее), иначе
// сама глобальная память; оба варианта проходят одну траекторию. Поток владеет вершинами v = tid (mod kThreads) и в
// копировании, и в скане, и в правке G: читает и пишет только свои элементы, поэтому барьеры после копирования и после
// хода не нужны.
template <bool kShared, int kThreads, typename GainT>
struct Working {
  using Label = std::conditional_t<kShared, signed char, int>;  // байт на метку: в разделяемую влезает больший граф
  using Key = MoveKey<unsigned long long>;
  using Move = PackedMove<BitWidth(kMaxClusters - 1)>;

  GainT* g;
  Label* labels;

  __device__ __forceinline__ Working(int n, int k, GainT* global_g, int* global_labels) {
    if constexpr (kShared) {
      g = DynamicShared<GainT>();
      labels = reinterpret_cast<Label*>(g + (size_t)k * n);
      for (int c = 0; c < k; ++c) {
        for (int v = threadIdx.x; v < n; v += kThreads) g[(size_t)c * n + v] = global_g[(size_t)c * n + v];
      }
      for (int v = threadIdx.x; v < n; v += kThreads) labels[v] = (Label)global_labels[v];
    } else {
      g = global_g;
      labels = global_labels;
    }
  }

  __device__ __forceinline__ void Store(int n, int k, GainT* global_g, int* global_labels) const {
    if constexpr (kShared) {
      for (int c = 0; c < k; ++c) {
        for (int v = threadIdx.x; v < n; v += kThreads) global_g[(size_t)c * n + v] = g[(size_t)c * n + v];
      }
      for (int v = threadIdx.x; v < n; v += kThreads) global_labels[v] = labels[v];
    }
  }

  // Ключ лучшего улучшающего хода по своим вершинам, kNone — такого нет; size_of(c) — размер кластера c. Перебор по
  // возрастанию вершины со строгим сравнением даёт при равной Δ меньшую вершину; с kShuffle сравниваются ранги, и в
  // ключ вместо вершины идёт её ранг.
  template <bool kShuffle, typename SizeOf>
  __device__ __forceinline__ unsigned long long BestKey(int n, int k, const VertexRanks& ranks, int rank_step,
                                                        SizeOf&& size_of) const {
    int best_delta = 0;
    int best_v = -1;
    int best_from = 0;
    int best_to = 0;
    int rank = ranks.Rank(threadIdx.x);
    for (int v = threadIdx.x; v < n; v += kThreads, rank = ranks.Next(rank, rank_step)) {
      const int from = labels[v];
      const int size_from = size_of(from);
      const int g_from = g[from * n + v];
      for (int c = 0; c < k; ++c) {
        if (c == from) continue;
        const int delta = MoveDelta(size_from, size_of(c), g_from, g[c * n + v]);
        if (delta < best_delta || (kShuffle && delta == best_delta && rank < best_v)) {
          best_delta = delta;
          best_v = kShuffle ? rank : v;
          best_from = from;
          best_to = c;
        }
      }
    }
    return best_v < 0 ? Key::kNone : Key::Pack(best_delta, Move::Pack(best_v, best_from, best_to));
  }

  // Перенос вершины v из from в to: G её соседей и её метка.
  __device__ __forceinline__ void Apply(const uint32_t* bits, int words, int n, int v, int from, int to) {
    const uint32_t* row = bits + (size_t)v * words;
    GainT* g_from = g + from * n;
    GainT* g_to = g + to * n;
    for (int u = threadIdx.x; u < n; u += kThreads) {
      if ((row[u / kWordBits] >> (u % kWordBits)) & 1u) {
        g_from[u] -= 1;
        g_to[u] += 1;
      }
    }
    if (v % kThreads == (int)threadIdx.x) labels[v] = (Label)to;
  }
};

// Наискорейший спуск по одиночным переносам вершин до локального оптимума, блок на особь, один барьер на ход.
// kShuffle: ничьи по перестановке вершин особи из сида ties.
template <bool kShared, int kThreads, typename GainT, bool kShuffle>
__global__ void __launch_bounds__(kThreads)
    KernelLocalSearch(const uint32_t* __restrict__ bits, int words, int n, int k, int* all_labels, GainT* all_g,
                      int* all_sizes, long long* f, unsigned long long* moves, uint64_t ties) {
  using State = Working<kShared, kThreads, GainT>;
  using Key = typename State::Key;
  using Move = typename State::Move;
  constexpr int kWarps = kThreads / kWarpSize;

  const int sol = blockIdx.x;
  const int tid = threadIdx.x;
  int* labels = all_labels + (size_t)sol * n;
  GainT* g = all_g + (size_t)sol * k * n;
  int* sizes = all_sizes + (size_t)sol * k;
  const VertexRanks ranks = kShuffle ? SlotRanks(ties, sol, n) : VertexRanks();
  const int rank_step = ranks.Step(kThreads);  // ранги своих вершин поток получает приращением, без деления
  State state(n, k, g, labels);

  // Размеры кластеров — двойной буфер: в скане хода i буфер i & 1 хранит размеры до хода i - 1, а поправку за сам
  // ход i - 1 поток берёт из регистров. Массив на поток ушёл бы в стек: при k >= 16 это до 15 % времени (замер).
  __shared__ int cluster_size[2][kMaxClusters];
  __shared__ unsigned long long warp_best[2][kWarps];
  for (int c = tid; c < k; c += kThreads) cluster_size[0][c] = cluster_size[1][c] = sizes[c];
  __syncthreads();

  long long objective = f[sol];
  unsigned long long applied = 0;
  int parity = 0;
  int prev_from = -1;  // последний ход, ещё не учтённый в буфере parity
  int prev_to = -1;
  while (true) {
    const int* sizes_now = cluster_size[parity];
    const unsigned long long key = state.template BestKey<kShuffle>(
        n, k, ranks, rank_step, [&](int c) { return sizes_now[c] + (c == prev_to) - (c == prev_from); });
    const unsigned long long best = BlockMin<kWarps>(key, warp_best[parity]);
    if (best == Key::kNone) break;

    const unsigned move = Key::Move(best);
    const int v = kShuffle ? ranks.Vertex(Move::Vertex(move)) : Move::Vertex(move);
    const int from = Move::From(move);
    const int to = Move::To(move);
    // Буфер parity все уже дочитали (прошли барьер): доводим его до размеров после этого хода.
    for (int c = tid; c < k; c += kThreads) {
      cluster_size[parity][c] += (c == prev_to) - (c == prev_from) + (c == to) - (c == from);
    }
    prev_from = from;
    prev_to = to;
    parity ^= 1;
    state.Apply(bits, words, n, v, from, to);
    objective += Key::Delta(best);
    ++applied;
  }

  state.Store(n, k, g, labels);
  // Буфер parity после выхода никто не пишет: остаётся прибавить к нему последний ход.
  for (int c = tid; c < k; c += kThreads) sizes[c] = cluster_size[parity][c] + (c == prev_to) - (c == prev_from);
  StoreDescent(&f[sol], objective, moves, applied);
}

}  // namespace cc::gpu
