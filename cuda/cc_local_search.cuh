// Общее ядро спуска: годится для любого k и обоих путей. Его рабочее состояние, скан и правку G делит с ним общее ядро
// спуска пачками.
#pragma once

#include <limits>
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

  // Ключ лучшего хода по своим вершинам с Δ < bound (по умолчанию — улучшающего), kNone — такого нет; size_of(c) —
  // размер кластера c, с kLocked вершины с битом в locked пропускаются. Перебор по возрастанию вершины со строгим
  // сравнением даёт при равной Δ меньшую вершину; с kShuffle сравниваются ранги, и в ключ вместо вершины идёт её ранг.
  template <bool kShuffle, bool kLocked = false, typename SizeOf>
  __device__ __forceinline__ unsigned long long BestKey(int n, int k, const VertexRanks& ranks, int rank_step,
                                                        SizeOf&& size_of, int bound = 0,
                                                        const unsigned* locked = nullptr) const {
    int best_delta = bound;
    int best_v = -1;
    int best_from = 0;
    int best_to = 0;
    int rank = ranks.Rank(threadIdx.x);
    for (int v = threadIdx.x; v < n; v += kThreads, rank = ranks.Next(rank, rank_step)) {
      if constexpr (kLocked) {
        if ((locked[v / kWordBits] >> (v % kWordBits)) & 1u) continue;
      }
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

// Поиск переменной глубины (variable-depth search, гипотеза H5), как проход Кернигана–Лина: из локального оптимума
// цепочка до depth лучших ходов по вершинам, ещё не ходившим в ней, даже ухудшающих. Как только сумма Δ цепочки < 0,
// ходы остаются и спуск продолжается; если за depth ходов этого не случилось, цепочка откатывается. Только узкий путь.
constexpr int kLockWords = kMaxVerticesNarrow / kWordBits + 1;
constexpr int kAnyDelta = std::numeric_limits<int>::max();  // цепочка берёт и ухудшающий ход

// Наискорейший спуск по одиночным переносам вершин до локального оптимума, блок на особь, один барьер на ход.
// kShuffle: ничьи по перестановке вершин особи из сида ties. kVariableDepth: экземпляр с поиском переменной глубины.
template <bool kShared, int kThreads, typename GainT, bool kShuffle, bool kVariableDepth>
__global__ void __launch_bounds__(kThreads)
    KernelLocalSearch(const uint32_t* __restrict__ bits, int words, int n, int k, int* all_labels, GainT* all_g,
                      int* all_sizes, long long* f, unsigned long long* moves, uint64_t ties, int depth) {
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
  // Поиск переменной глубины: журнал ходов цепочки и заблокированные вершины (бит ставит и читает только владелец).
  enum Mode { kDescend, kChain, kUndo };
  constexpr int kLogSize = kVariableDepth ? kMaxDepth : 1;
  constexpr int kLocks = kVariableDepth ? kLockWords : 1;
  __shared__ unsigned chain_log[kLogSize];
  __shared__ int chain_delta[kLogSize];
  __shared__ unsigned locked[kLocks];
  if constexpr (kVariableDepth) {
    for (int w = tid; w < kLocks; w += kThreads) locked[w] = 0u;
  }
  int mode = kDescend;
  int chain_length = 0;
  int chain_sum = 0;
  for (int c = tid; c < k; c += kThreads) cluster_size[0][c] = cluster_size[1][c] = sizes[c];
  __syncthreads();

  long long objective = f[sol];
  unsigned long long applied = 0;
  int parity = 0;
  int round = 0;       // половина буфера минимума: чередуется на каждом поиске хода, даже без хода
  int prev_from = -1;  // последний ход, ещё не учтённый в буфере parity
  int prev_to = -1;
  while (true) {
    int v;
    int from;
    int to;
    int delta;
    if (kVariableDepth && mode == kUndo) {  // откат цепочки с конца: ход обратный, Δ — с обратным знаком
      if (chain_length == 0) break;
      __syncthreads();  // последнюю запись журнала поток 0 сделал уже после барьера поиска
      --chain_length;
      v = Move::Vertex(chain_log[chain_length]);
      from = Move::To(chain_log[chain_length]);
      to = Move::From(chain_log[chain_length]);
      delta = -chain_delta[chain_length];
    } else {
      const int* sizes_now = cluster_size[parity];
      const unsigned long long key = state.template BestKey<kShuffle, kVariableDepth>(
          n, k, ranks, rank_step, [&](int c) { return sizes_now[c] + (c == prev_to) - (c == prev_from); },
          mode == kChain ? kAnyDelta : 0, locked);
      const unsigned long long best = BlockMin<kWarps>(key, warp_best[round]);
      round ^= 1;
      if (best == Key::kNone) {
        if (!kVariableDepth || depth == 0) break;
        mode = mode == kDescend ? kChain : kUndo;  // спуск упёрся — цепочка; ходить больше некому — откат
        continue;
      }
      const unsigned move = Key::Move(best);
      v = kShuffle ? ranks.Vertex(Move::Vertex(move)) : Move::Vertex(move);
      from = Move::From(move);
      to = Move::To(move);
      delta = Key::Delta(best);
    }
    // Буфер parity все уже дочитали (прошли барьер): доводим его до размеров после этого хода.
    for (int c = tid; c < k; c += kThreads) {
      cluster_size[parity][c] += (c == prev_to) - (c == prev_from) + (c == to) - (c == from);
    }
    prev_from = from;
    prev_to = to;
    parity ^= 1;
    state.Apply(bits, words, n, v, from, to);
    objective += delta;
    ++applied;

    if (kVariableDepth && mode == kChain) {
      if (tid == 0) {
        chain_log[chain_length] = Move::Pack(v, from, to);
        chain_delta[chain_length] = delta;
      }
      if (v % kThreads == tid) atomicOr(&locked[v / kWordBits], 1u << (v % kWordBits));
      ++chain_length;
      chain_sum += delta;
      if (chain_sum < 0) {  // цепочка окупилась: ходы остаются, блокировки снимаются, дальше обычный спуск
        __syncthreads();    // журнал этой цепочки записан
        for (int i = 0; i < chain_length; ++i) {
          const int u = Move::Vertex(chain_log[i]);
          if (u % kThreads == tid) atomicAnd(&locked[u / kWordBits], ~(1u << (u % kWordBits)));
        }
        mode = kDescend;
        chain_length = 0;
        chain_sum = 0;
      } else if (chain_length == depth) {
        mode = kUndo;
      }
    }
  }

  state.Store(n, k, g, labels);
  // Буфер parity после выхода никто не пишет: остаётся прибавить к нему последний ход.
  for (int c = tid; c < k; c += kThreads) sizes[c] = cluster_size[parity][c] + (c == prev_to) - (c == prev_from);
  StoreDescent(&f[sol], objective, moves, applied);
}

}  // namespace cc::gpu
