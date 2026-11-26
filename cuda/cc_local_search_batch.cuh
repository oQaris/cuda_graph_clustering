// Спуск составными ходами (compound move): за раунд применяется пачка ходов несмежных вершин, а не один ход. Общее ядро
// узкого пути и ядро k = 2.
#pragma once

#include "cc_gpu_common.cuh"
#include "cc_graph.hpp"
#include "cc_local_search.cuh"
#include "cc_local_search_k2.cuh"
#include "cc_math.hpp"
#include "cc_pbils.hpp"

namespace cc::gpu {

// Группа вершины — варп её потока по модулю kBatchGroups, поэтому блок кратен kBatchThreads: траектория не должна
// зависеть от настройки запуска.
constexpr int kBatchThreads = kBatchGroups * kBatchGroupSize;
static_assert(kBatchGroupSize == kWarpSize, "a batch group is a warp");
static_assert(kBatchGroups * kBatchGroups <= kBatchThreads, "one thread per pair of proposals");

// Смежность предложений, поток на пару: бит j слова adjacent[i] — вершины предложений i и j смежны. vertex[i] < 0 —
// предложения нет. adjacent обнулён заранее.
template <int kGroups>
__device__ __forceinline__ void MarkAdjacent(const uint32_t* bits, int words, const int* vertex, unsigned* adjacent) {
  const int i = threadIdx.x / kGroups;
  const int j = threadIdx.x % kGroups;
  if (threadIdx.x >= kGroups * kGroups || i >= j || vertex[i] < 0 || vertex[j] < 0) return;
  if ((bits[(size_t)vertex[i] * words + vertex[j] / kWordBits] >> (vertex[j] % kWordBits)) & 1u) {
    atomicOr(&adjacent[i], 1u << j);
    atomicOr(&adjacent[j], 1u << i);
  }
}

// Пачка раунда, поток 0: предложения идут по возрастанию ключа, ход берётся, если его вершина не смежна с уже
// взятыми, а Δ после них — delta_of(i) — отрицательна и проходит порог batch_min (BatchAccepts) от Δ первого. G
// несмежной вершины чужие ходы не меняют, так что Δ точна. Первым всегда идёт лучший ход блока, и пустая пачка значит
// локальный оптимум. accept(i, Δ, номер в пачке) применяет ход. Возвращает размер пачки.
template <int kGroups, typename Key, typename DeltaOf, typename Accept>
__device__ int PickBatch(const Key* proposal, const unsigned* adjacent, int batch_min, DeltaOf&& delta_of,
                         Accept&& accept) {
  int order[kGroups];
  int count = 0;
  for (int i = 0; i < kGroups; ++i) {
    if (proposal[i] == ~Key(0)) continue;
    int at = count++;
    for (; at > 0 && proposal[order[at - 1]] > proposal[i]; --at) order[at] = order[at - 1];
    order[at] = i;
  }
  unsigned taken = 0u;
  int size = 0;
  int first_delta = 0;
  for (int at = 0; at < count; ++at) {
    const int i = order[at];
    if (adjacent[i] & taken) continue;
    const int delta = delta_of(i);
    if (delta >= 0 || (size > 0 && !BatchAccepts(delta, first_delta, batch_min))) continue;
    if (size == 0) first_delta = delta;
    taken |= 1u << i;
    accept(i, delta, size++);
  }
  return size;
}

// Общее ядро: за раунд каждый варп предлагает лучший улучшающий ход по своим вершинам, поток 0 отбирает пачку. Три
// барьера на раунд вместо одного на ход. kShuffle — ничьи по перестановке вершин особи.
template <bool kShared, typename GainT, bool kShuffle>
__global__ void __launch_bounds__(kBatchThreads)
    KernelLocalSearchBatch(const uint32_t* __restrict__ bits, int words, int n, int k, int* all_labels, GainT* all_g,
                           int* all_sizes, long long* f, unsigned long long* moves, int batch_min, uint64_t ties) {
  using State = Working<kShared, kBatchThreads, GainT>;
  using Key = typename State::Key;
  using Move = typename State::Move;
  constexpr int kWarps = kBatchGroups;

  const int sol = blockIdx.x;
  const int tid = threadIdx.x;
  int* labels = all_labels + (size_t)sol * n;
  GainT* g = all_g + (size_t)sol * k * n;
  int* sizes = all_sizes + (size_t)sol * k;
  const VertexRanks ranks = kShuffle ? SlotRanks(ties, sol, n) : VertexRanks();
  const int rank_step = ranks.Step(kBatchThreads);
  State state(n, k, g, labels);

  __shared__ int cluster_size[kMaxClusters];
  __shared__ unsigned long long proposal[kWarps];
  __shared__ int vertex[kWarps];
  __shared__ unsigned adjacent[kWarps];
  __shared__ unsigned batch[kWarps];  // принятые ходы раунда
  __shared__ int batch_size;
  for (int c = tid; c < k; c += kBatchThreads) cluster_size[c] = sizes[c];
  __syncthreads();

  long long objective = f[sol];  // точна у потока 0, он и принимает ходы
  unsigned long long applied = 0;
  while (true) {
    const unsigned long long key = WarpMin(
        state.template BestKey<kShuffle>(n, k, ranks, rank_step, [&](int c) { return cluster_size[c]; }));
    if (tid % kWarpSize == 0) {
      const int packed = Move::Vertex(Key::Move(key));
      proposal[tid / kWarpSize] = key;
      vertex[tid / kWarpSize] = key == Key::kNone ? -1 : kShuffle ? ranks.Vertex(packed) : packed;
      adjacent[tid / kWarpSize] = 0u;
    }
    __syncthreads();
    MarkAdjacent<kWarps>(bits, words, vertex, adjacent);
    __syncthreads();

    if (tid == 0) {
      auto delta_of = [&](int w) {
        const unsigned move = Key::Move(proposal[w]);
        const int from = Move::From(move);
        const int to = Move::To(move);
        return MoveDelta(cluster_size[from], cluster_size[to], state.g[from * n + vertex[w]],
                         state.g[to * n + vertex[w]]);
      };
      auto accept = [&](int w, int delta, int at) {
        const unsigned move = Key::Move(proposal[w]);
        --cluster_size[Move::From(move)];
        ++cluster_size[Move::To(move)];
        objective += delta;
        batch[at] = Move::Pack(vertex[w], Move::From(move), Move::To(move));
      };
      batch_size = PickBatch<kWarps>(proposal, adjacent, batch_min, delta_of, accept);
    }
    __syncthreads();

    const int m = batch_size;
    if (m == 0) break;
    for (int b = 0; b < m; ++b) {
      state.Apply(bits, words, n, Move::Vertex(batch[b]), Move::From(batch[b]), Move::To(batch[b]));
    }
    applied += m;
  }

  state.Store(n, k, g, labels);
  for (int c = tid; c < k; c += kBatchThreads) sizes[c] = cluster_size[c];
  StoreDescent(&f[sol], objective, moves, applied);
}

// k = 2, состояние в регистрах, как у KernelLocalSearch2. При kThreads > kBatchThreads у группы несколько варпов, и её
// предложение — лучшее из их предложений. С ключом идёт e вершины: по нему и n0 после уже взятых ходов поток 0
// пересчитывает Δ. Траектория та же, что у общего ядра пачками.
template <int kThreads, int kVpt, bool kShuffle>
__global__ void __launch_bounds__(kThreads)
    KernelLocalSearch2Batch(const uint32_t* __restrict__ bits, int words, int n, int* all_labels, Gain* all_g,
                            int* sizes, long long* f, unsigned long long* moves, int batch_min, uint64_t ties) {
  using Thread = K2Thread<kThreads, kVpt, kShuffle>;
  using Key = typename Thread::Key;
  constexpr int kWarps = kThreads / kWarpSize;
  static_assert(kThreads % kBatchThreads == 0, "the group of a vertex is the warp of its thread modulo kBatchGroups");

  const int sol = blockIdx.x;
  const int tid = threadIdx.x;
  int* labels = all_labels + (size_t)sol * n;
  Gain* g = all_g + (size_t)sol * 2 * n;
  __shared__ unsigned proposal[kWarps];
  __shared__ int proposal_e[kWarps];
  __shared__ int vertex[kBatchGroups];
  __shared__ unsigned adjacent[kBatchGroups];
  __shared__ unsigned batch[kBatchGroups];  // принятые ходы раунда: вершина << 1 | метка
  __shared__ int batch_size;

  Thread t(n, labels, g, ties, sol);
  int n0 = sizes[(size_t)sol * 2];
  long long objective = f[sol];  // точна у потока 0, он и принимает ходы
  unsigned long long applied = 0;
  t.Scan(K2Gap(n, n0));
  while (true) {
    const unsigned key = t.BestKey();
    const unsigned warp_key = WarpMin(key);
    if (key == warp_key && (key != Key::kNone || tid % kWarpSize == 0)) {
      proposal[tid / kWarpSize] = key;
      proposal_e[tid / kWarpSize] = t.best_e;
    }
    __syncthreads();
    if (tid < kBatchGroups) {
      for (int w = tid + kBatchGroups; w < kWarps; w += kBatchGroups) {
        if (proposal[w] < proposal[tid]) {
          proposal[tid] = proposal[w];
          proposal_e[tid] = proposal_e[w];
        }
      }
      vertex[tid] = proposal[tid] == Key::kNone ? -1 : t.Vertex(proposal[tid]);
      adjacent[tid] = 0u;
    }
    __syncthreads();
    MarkAdjacent<kBatchGroups>(bits, words, vertex, adjacent);
    __syncthreads();

    if (tid == 0) {
      int n0_after = n0;
      auto delta_of = [&](int w) {
        return K2Delta(Key::Move(proposal[w]) & 1u, K2Gap(n, n0_after), proposal_e[w]);
      };
      auto accept = [&](int w, int delta, int at) {
        const unsigned from = Key::Move(proposal[w]) & 1u;
        n0_after += from ? 1 : -1;
        objective += delta;
        batch[at] = (unsigned)vertex[w] << 1 | from;
      };
      batch_size = PickBatch<kBatchGroups>(proposal, adjacent, batch_min, delta_of, accept);
    }
    __syncthreads();

    const int m = batch_size;
    if (m == 0) break;
    for (int b = 0; b < m; ++b) {
      const int v = (int)(batch[b] >> 1);
      const unsigned from = batch[b] & 1u;
      const uint32_t* row = bits + (size_t)v * words;
      n0 += from ? 1 : -1;
      t.Flip(v);
#pragma unroll
      for (int j = 0; j < kVpt; ++j) t.Shift(j, row, words, from ? -kEStep : kEStep);
    }
    applied += m;
    t.Scan(K2Gap(n, n0));
  }

  t.Store(n, labels, g);
  if (tid == 0) {
    sizes[(size_t)sol * 2] = n0;
    sizes[(size_t)sol * 2 + 1] = n - n0;
  }
  StoreDescent(&f[sol], objective, moves, applied);
}

}  // namespace cc::gpu
