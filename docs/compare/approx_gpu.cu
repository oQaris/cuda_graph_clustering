// A2 и A3 (Ильев, Ильева, Моршинин, ПДМ 2019, № 45) на CUDA. Перебор A2 тот же, что в approx.cpp: для каждой первой
// опорной u остаток R = V \ N[u], степени d_R, треугольники и объёмы в G[R], кандидаты со второй опорной v ∈ R (кластер
// N_R[v]) и v ∈ N(u) (v вынимается из N[u]) и K_n; при равном ρ берётся меньший номер пары u · n + v, у K_n номер −1.
// A3 — спуск LS_3 из ответа A2 по правилу local_search.cpp: ход с наибольшим уменьшением ρ, при равенстве меньшая
// вершина, затем меньший кластер. Режим (биты или списки) выбирается так же, как в approx.cpp, и считаются в нём те же
// величины; на GPU блок ведёт одну u, а вершины x делят потоки блока.
// --algorithm csw — CSW (k = 2) из local_search.cpp: старт из каждой вершины, спуск LS_2 тем же правилом, блок на старт.
// --algorithm iin --k K — N¹ₖ (Ильев, Ильева, Навроцкая, ДАИО 2011) тем же перебором, что в approx.cpp, битами.
// Время — от копирования графа на устройство до ответа; контекст CUDA создаётся до отсчёта, чтение графа и
// построение списков и битов на хосте не входят, как и в approx.cpp.
// Сборка: nvcc -O3 -std=c++17 --generate-code arch=compute_70,code=sm_70 approx_gpu.cu -o approx_gpu
//   approx_gpu [--algorithm a3|csw|iin] [--k K] --graph G.txt | --edges G.edges [--time-limit 600]
//              [--mode auto|bitset|lists] [--labels-out F]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <string>
#include <vector>

#include "compare_graph.hpp"

#define CHECK(call)                                                                                     \
  do {                                                                                                  \
    const cudaError_t e_ = (call);                                                                      \
    if (e_ != cudaSuccess) throw std::runtime_error(std::string("cuda: ") + cudaGetErrorString(e_)); \
  } while (0)

namespace {

using u64 = unsigned long long;
constexpr int kWarp = 32;
constexpr long long kNone = 0x3fffffffffffffffLL;

// ---------- свёртки ----------

__device__ __forceinline__ long long WarpSum(long long x) {
  for (int o = kWarp / 2; o > 0; o /= 2) x += __shfl_down_sync(0xffffffffu, x, o);
  return __shfl_sync(0xffffffffu, x, 0);
}

// Лучший кандидат: меньший ρ, затем меньший ключ пары.
struct Cand {
  long long cost, key;
  int carve;
};

__host__ __device__ __forceinline__ bool Better(long long c, long long k, long long bc, long long bk) {
  return c < bc || (c == bc && k < bk);
}

// Сумма по блоку, итог у всех потоков; shared — kWarp ячеек.
__device__ long long BlockSum(long long x, long long* shared) {
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  x = WarpSum(x);
  __syncthreads();
  if (lane == 0) shared[warp] = x;
  __syncthreads();
  long long total = 0;
  for (int w = 0; w < warps; ++w) total += shared[w];
  __syncthreads();
  return total;
}

// Лучший кандидат по блоку, пишет поток 0.
__device__ void BlockBest(Cand c, Cand* shared, Cand* out) {
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  for (int o = kWarp / 2; o > 0; o /= 2) {
    const long long oc = __shfl_down_sync(0xffffffffu, c.cost, o);
    const long long ok = __shfl_down_sync(0xffffffffu, c.key, o);
    const int ov = __shfl_down_sync(0xffffffffu, c.carve, o);
    if (Better(oc, ok, c.cost, c.key)) c = {oc, ok, ov};
  }
  __syncthreads();
  if (lane == 0) shared[warp] = c;
  __syncthreads();
  if (threadIdx.x == 0) {
    Cand best = shared[0];
    for (int w = 1; w < warps; ++w) {
      if (Better(shared[w].cost, shared[w].key, best.cost, best.key)) best = shared[w];
    }
    *out = best;
  }
  __syncthreads();
}

__device__ __forceinline__ long long PairsD(long long s) { return s * (s - 1) / 2; }

// Вклад кластера N_R[w] и ρ кандидата, как SplitAt в approx.cpp.
__device__ __forceinline__ long long SplitLeaf(long long d, long long t, long long vol, long long size_r,
                                              long long edges_r, long long acc) {
  const long long a = d + 1, e_v = d + t, vol_v = d + vol;
  const long long cluster = PairsD(a) - e_v + (vol_v - 2 * e_v);
  const long long rest = size_r - a;
  const long long e_rest = edges_r - vol_v + e_v;
  return acc + cluster + PairsD(rest) - e_rest;
}

// ρ кандидата с вынутой опорной v ∈ N(u), как в PairsFrom из approx.cpp; od, ot, ovol — d_R(v), e(N_R(v)),
// Σ d_R по N_R(v).
__device__ __forceinline__ long long CarveCost(long long m, long long du, long long tu, long long deg_v, long long od,
                                              long long ot, long long ovol, long long size_r, long long edges_r) {
  const long long common = deg_v - 1 - od;
  const long long inside = (du + tu - 1 - common) + (od + ot) + (edges_r - ovol + ot);
  return m + PairsD(du) + PairsD(1 + od) + PairsD(size_r - od) - 2 * inside;
}

// ---------- битовый режим ----------

// Для каждой x: w = N(x) ∩ R, |w|, рёбра G[w] и Σ d_R по w. R — все вершины: корневые d, t, vol.
// Варп на вершину; w — в разделяемой памяти варпа.
__global__ void KernelRootBits(const u64* __restrict__ bits, int words, int n, const int* __restrict__ deg,
                               long long* t, long long* vol) {
  extern __shared__ u64 sh[];
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  u64* w = sh + (size_t)warp * words;
  for (int x = blockIdx.x * warps + warp; x < n; x += gridDim.x * warps) {
    const u64* rx = bits + (size_t)x * words;
    for (int j = lane; j < words; j += kWarp) w[j] = rx[j];
    __syncwarp();
    long long acc = 0, v = 0;
    for (int j = 0; j < words; ++j) {
      u64 word = w[j];
      while (word) {
        const int y = j * 64 + __ffsll((long long)word) - 1;
        word &= word - 1;
        const u64* ry = bits + (size_t)y * words;
        for (int q = lane; q < words; q += kWarp) acc += __popcll(ry[q] & w[q]);
        v += deg[y];
      }
    }
    acc = WarpSum(acc);
    if (lane == 0) t[x] = acc / 2, vol[x] = v;
    __syncwarp();
  }
}

// Перебор A2 для u из [u_begin, u_end), блок на u. Разделяемая память: R (words) и w каждого варпа (words).
__global__ void KernelA2Bits(const u64* __restrict__ bits, int words, int n, long long m, const int* __restrict__ deg,
                             const long long* __restrict__ t_root, const long long* __restrict__ vol_root, int u_begin,
                             int u_end, int* scratch, Cand* out) {
  extern __shared__ u64 sh[];
  __shared__ long long sums[kWarp];
  __shared__ Cand bests[kWarp];
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  u64* r = sh;
  u64* w = sh + (size_t)(1 + warp) * words;
  int* d_r = scratch + (size_t)blockIdx.x * n;
  for (int u = u_begin + blockIdx.x; u < u_end; u += gridDim.x) {
    const u64* ru = bits + (size_t)u * words;
    for (int j = threadIdx.x; j < words; j += blockDim.x) {
      u64 x = ~ru[j];
      if (j == u / 64) x &= ~(1ull << (u % 64));
      if (j == words - 1 && n % 64) x &= (1ull << (n % 64)) - 1;
      r[j] = x;
    }
    __syncthreads();
    long long sum = 0;
    for (int x = warp; x < n; x += warps) {
      const u64* rx = bits + (size_t)x * words;
      long long c = 0;
      for (int j = lane; j < words; j += kWarp) c += __popcll(rx[j] & r[j]);
      c = WarpSum(c);
      if (lane == 0) {
        d_r[x] = (int)c;
        if ((r[x / 64] >> (x % 64)) & 1) sum += c;
      }
    }
    const long long edges_r = BlockSum(sum, sums) / 2;
    const long long du = deg[u], tu = t_root[u], size_r = n - du - 1;
    const long long first = PairsD(du + 1) - (du + tu) + ((du + vol_root[u]) - 2 * (du + tu));
    Cand best = {kNone, kNone, 0};
    for (int x = warp; x < n; x += warps) {
      if (x == u) continue;
      const u64* rx = bits + (size_t)x * words;
      long long dw = 0;
      for (int j = lane; j < words; j += kWarp) {
        const u64 v = rx[j] & r[j];
        w[j] = v;
        dw += __popcll(v);
      }
      dw = WarpSum(dw);
      __syncwarp();
      long long acc = 0, vol = 0;
      for (int j = 0; j < words; ++j) {
        u64 word = w[j];
        while (word) {
          const int y = j * 64 + __ffsll((long long)word) - 1;
          word &= word - 1;
          const u64* ry = bits + (size_t)y * words;
          for (int q = lane; q < words; q += kWarp) acc += __popcll(ry[q] & w[q]);
          vol += d_r[y];
        }
      }
      acc = WarpSum(acc);
      __syncwarp();
      if (lane == 0) {
        const long long tw = acc / 2;
        const bool in_r = (r[x / 64] >> (x % 64)) & 1;
        const long long cost = in_r ? SplitLeaf(dw, tw, vol, size_r, edges_r, first)
                                    : CarveCost(m, du, tu, deg[x], dw, tw, vol, size_r, edges_r);
        const long long key = (long long)u * n + x;
        if (Better(cost, key, best.cost, best.key)) best = {cost, key, in_r ? 0 : 1};
      }
    }
    BlockBest(best, bests, out + u);
  }
}

// ---------- N¹ₖ ----------

// Перебор N¹ₖ из approx.cpp (Node и Expand) битами, блок на первую опорную w₁. Узел глубины D — остаток R_D после D
// опорных: его биты и d_{R_D} лежат в части scratch блока. Во внутреннем узле опорные w ∈ R_D идут по возрастанию, блок
// считает d, t, vol опорной в G[R_D] и решает, как Expand: лист, кластер с остатком из не более чем двух вершин или
// спуск. Узел глубины k − 2 даёт листья по всем x ∈ R_D (варп на x, как KernelA2Bits). Ключ кандидата — опорные
// цифрами по основанию n + 1, нужен только для восстановления меток; stop поднимает хост по лимиту времени.
constexpr int kIinMaxK = 8;
// Строка не длиннее kNarrowWords слов (n ≤ 1024): поток считает вершину целиком, иначе слова строки делят потоки
// варпа. При коротких строках второй способ занимает лишь words потоков варпа из 32.
constexpr int kNarrowWords = 16;

__device__ __forceinline__ long long PushKey(long long key, int v, int n) { return key * (n + 1) + (v + 1); }

__device__ __forceinline__ bool InBits(const u64* r, int x) { return (r[x / 64] >> (x % 64)) & 1; }

// d_R по всем x ∈ R (в d), |R| и m_R; варп на x.
__device__ void EvalLevel(const u64* __restrict__ bits, int words, int n, const u64* r, int* d, long long* sums,
                          long long* size, long long* edges) {
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  long long sum = 0;
  if (words <= kNarrowWords) {
    for (int x = threadIdx.x; x < n; x += blockDim.x) {
      if (!InBits(r, x)) continue;
      const u64* rx = bits + (size_t)x * words;
      int c = 0;
      for (int j = 0; j < words; ++j) c += __popcll(rx[j] & r[j]);
      d[x] = c;
      sum += c;
    }
  } else {
    for (int x = warp; x < n; x += warps) {
      if (!InBits(r, x)) continue;
      const u64* rx = bits + (size_t)x * words;
      long long c = 0;
      for (int j = lane; j < words; j += kWarp) c += __popcll(rx[j] & r[j]);
      c = WarpSum(c);
      if (lane == 0) d[x] = (int)c, sum += c;
    }
  }
  long long cnt = 0;
  for (int j = threadIdx.x; j < words; j += blockDim.x) cnt += __popcll(r[j]);
  *edges = BlockSum(sum, sums) / 2;
  *size = BlockSum(cnt, sums);
}

// d, t, vol опорной w в G[R] (R — r, d_R — dr; без dr степени d_R(y) считаются заново) всем блоком; nw — N_R(w) в
// разделяемой памяти.
__device__ void PivotStats(const u64* __restrict__ bits, int words, const u64* r, const int* dr, int w, u64* nw,
                           long long* sums, long long* d, long long* t, long long* vol) {
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  const u64* rw = bits + (size_t)w * words;
  long long dw = 0;
  for (int j = threadIdx.x; j < words; j += blockDim.x) {
    const u64 v = rw[j] & r[j];
    nw[j] = v;
    dw += __popcll(v);
  }
  *d = BlockSum(dw, sums);  // внутри — __syncthreads: nw готово
  long long tt = 0, vv = 0;
  int idx = 0;
  const bool narrow = words <= kNarrowWords;
  for (int j = 0; j < words; ++j) {
    u64 word = nw[j];
    while (word) {
      const int y = j * 64 + __ffsll((long long)word) - 1;
      word &= word - 1;
      const u64* ry = bits + (size_t)y * words;
      if (narrow) {  // поток на y
        if (idx++ % (int)blockDim.x != (int)threadIdx.x) continue;
        for (int q = 0; q < words; ++q) {
          tt += __popcll(ry[q] & nw[q]);
          if (!dr) vv += __popcll(ry[q] & r[q]);
        }
        if (dr) vv += dr[y];
        continue;
      }
      if (idx++ % warps != warp) continue;
      for (int q = lane; q < words; q += kWarp) {
        tt += __popcll(ry[q] & nw[q]);
        if (!dr) vv += __popcll(ry[q] & r[q]);
      }
      if (dr && lane == 0) vv += dr[y];
    }
  }
  *t = BlockSum(tt, sums) / 2;
  *vol = BlockSum(vv, sums);
}

// Задача блока — префикс из split первых опорных: при split = 1 это w₁ = idx, при split = 2 пара w₁ = idx / n,
// w₂ = idx % n (задачи с w₂ ∉ R₁ пусты, кандидат самой w₁ без спуска предлагает задача с w₂ = 0). Дальше перебор
// идёт внутри блока с уровня split. Лучший кандидат блока копится в out[blockIdx.x] через все запуски.
// Narrow — строки не длиннее kNarrowWords слов: листья поток на x с N_R(x) в регистрах; в другом варианте ядра этих
// регистров нет, и широкие строки идут без лишнего расхода регистров.
template <bool Narrow>
__global__ void KernelIin(const u64* __restrict__ bits, int words, int n, long long m, int k, int split,
                          const int* __restrict__ deg, const long long* __restrict__ t_root,
                          const long long* __restrict__ vol_root, long long i_begin, long long i_end,
                          u64* rscratch, int* dscratch, const volatile int* stop, Cand* out,
                          unsigned long long* done) {
  extern __shared__ u64 sh[];
  __shared__ long long sums[kWarp];
  __shared__ Cand bests[kWarp];
  __shared__ long long s_size[kIinMaxK], s_edges[kIinMaxK], s_acc[kIinMaxK], s_key[kIinMaxK];
  __shared__ int s_pos[kIinMaxK];
  __shared__ int s_w, s_stop;
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  u64* nw = sh;                                     // N_R(w) опорной внутреннего узла
  u64* wb = sh + (size_t)(1 + warp) * words;        // N_R(x) варпа в узле с листьями
  u64* rs = rscratch + (size_t)blockIdx.x * k * words;
  int* ds = dscratch + (size_t)blockIdx.x * k * n;
  Cand best = {kNone, kNone, 0};
  // флаг лежит в памяти хоста, чтение идёт через шину: его читает один поток (блок выходит целиком) раз в kStopEvery
  // шагов перебора
  constexpr unsigned kStopEvery = 64;
  unsigned steps = 0;
  if (threadIdx.x == 0) s_stop = 0;
  for (long long idx = i_begin + blockIdx.x; idx < i_end; idx += gridDim.x) {
    if (steps++ % kStopEvery == 0) {
      if (threadIdx.x == 0) s_stop = *stop;
      __syncthreads();
      if (s_stop) break;
    }
    const int w1 = split == 1 ? int(idx) : int(idx / n);
    const int w2 = split == 1 ? -1 : int(idx % n);
    // ρ-вклады и решение Expand для опорной w в узле глубины D по её d, t, vol в G[R_D]; true — спуск
    auto expand = [&](int D, int w, long long d, long long t, long long vol) -> bool {
      const long long a = d + 1, e_v = d + t, vol_v = d + vol;
      const long long cluster = PairsD(a) - e_v + (vol_v - 2 * e_v);
      const long long rest = s_size[D] - a;
      const long long e_rest = s_edges[D] - vol_v + e_v;
      const long long acc = s_acc[D];
      const long long key = PushKey(s_key[D], w, n);
      const bool deeper = D + 2 <= k - 1;
      if (!deeper || rest == 0) {
        if (threadIdx.x == 0 && Better(acc + cluster + PairsD(rest) - e_rest, key, best.cost, best.key))
          best = {acc + cluster + PairsD(rest) - e_rest, key, 0};
        return false;
      }
      if (rest <= 2) {
        // P(G₁, i − 1) при |V(G₁)| ≤ 2 — сам G₁; две несмежные вершины — два кластера (лишняя опорная в ключе)
        if (threadIdx.x == 0) {
          const u64* rd = D == 0 ? nullptr : rs + (size_t)D * words;
          const u64* rw = bits + (size_t)w * words;
          int first = -1, second = -1;
          for (int j = 0; j < words; ++j) {
            u64 word = ~rw[j] & (rd ? rd[j] : ~0ull);
            if (j == w / 64) word &= ~(1ull << (w % 64));
            if (j == words - 1 && n % 64) word &= (1ull << (n % 64)) - 1;
            while (word) {
              const int y = j * 64 + __ffsll((long long)word) - 1;
              word &= word - 1;
              if (first < 0) first = y; else second = y;
            }
          }
          const bool apart = second >= 0 && !InBits(bits + (size_t)first * words, second);
          const long long kk = apart ? PushKey(key, first, n) : key;
          if (Better(acc + cluster, kk, best.cost, best.key)) best = {acc + cluster, kk, 0};
        }
        return false;
      }
      // спуск: R_{D+1} = R_D \ N_{R_D}[w]
      u64* child = rs + (size_t)(D + 1) * words;
      const u64* rw = bits + (size_t)w * words;
      for (int j = threadIdx.x; j < words; j += blockDim.x) {
        u64 x = ~rw[j] & (D == 0 ? ~0ull : rs[(size_t)D * words + j]);
        if (j == w / 64) x &= ~(1ull << (w % 64));
        if (j == words - 1 && n % 64) x &= (1ull << (n % 64)) - 1;
        child[j] = x;
      }
      if (threadIdx.x == 0) s_acc[D + 1] = acc + cluster, s_key[D + 1] = key, s_pos[D + 1] = 0;
      if (D == 0 && split == 2) {
        // R₁ нужен задаче только для опорной w₂: |R₁| и m_{R₁} уже известны, d_{R₁} не считается
        if (threadIdx.x == 0) s_size[1] = rest, s_edges[1] = e_rest;
        __syncthreads();
        return true;
      }
      __syncthreads();
      EvalLevel(bits, words, n, child, ds + (size_t)(D + 1) * n, sums, &s_size[D + 1], &s_edges[D + 1]);
      return true;
    };
    if (threadIdx.x == 0) s_size[0] = n, s_edges[0] = m, s_acc[0] = 0, s_key[0] = 0;
    __syncthreads();
    const Cand saved = best;
    int D = expand(0, w1, deg[w1], t_root[w1], vol_root[w1]) ? 1 : 0;
    if (D == 0 && split == 2 && w2 != 0) best = saved;  // кандидат w₁ без спуска — только в задаче с w₂ = 0
    __syncthreads();
    if (split == 2) {
      if (D == 1 && InBits(rs + words, w2)) {
        long long d, t, vol;
        PivotStats(bits, words, rs + words, nullptr, w2, nw, sums, &d, &t, &vol);
        D = expand(1, w2, d, t, vol) ? 2 : 1;
        __syncthreads();
      }
      if (D < 2) D = 0;  // уровень 1 перебирают другие задачи
    }
    while (D >= split && D > 0) {
      if (steps++ % kStopEvery == 0) {
        if (threadIdx.x == 0) s_stop = *stop;
        __syncthreads();
        if (s_stop) break;
      }
      const u64* r = rs + (size_t)D * words;
      const int* dr = ds + (size_t)D * n;
      if (Narrow && D == k - 2) {
        // листья, узкие строки: поток на x, N_R(x) — в регистрах
        for (int x = threadIdx.x; x < n; x += blockDim.x) {
          if (!InBits(r, x)) continue;
          const u64* rx = bits + (size_t)x * words;
          u64 nx[kNarrowWords];
#pragma unroll
          for (int j = 0; j < kNarrowWords; ++j) nx[j] = j < words ? rx[j] & r[j] : 0;
          long long t = 0, vol = 0;
#pragma unroll
          for (int j = 0; j < kNarrowWords; ++j) {
            u64 word = nx[j];
            while (word) {
              const int y = j * 64 + __ffsll((long long)word) - 1;
              word &= word - 1;
              const u64* ry = bits + (size_t)y * words;
#pragma unroll
              for (int q = 0; q < kNarrowWords; ++q) {  // постоянные индексы: nx остаётся в регистрах
                if (q < words) t += __popcll(ry[q] & nx[q]);
              }
              vol += dr[y];
            }
          }
          const long long cost = SplitLeaf(dr[x], t / 2, vol, s_size[D], s_edges[D], s_acc[D]);
          const long long key = PushKey(s_key[D], x, n);
          if (Better(cost, key, best.cost, best.key)) best = {cost, key, 0};
        }
        __syncthreads();
        --D;
        continue;
      }
      if (D == k - 2) {
        // листья: каждая x ∈ R_D — опорная последнего уровня, варп на x
        for (int x = warp; x < n; x += warps) {
          if (!InBits(r, x)) continue;
          const u64* rx = bits + (size_t)x * words;
          for (int j = lane; j < words; j += kWarp) wb[j] = rx[j] & r[j];
          __syncwarp();
          long long t = 0, vol = 0;
          for (int j = 0; j < words; ++j) {
            u64 word = wb[j];
            while (word) {
              const int y = j * 64 + __ffsll((long long)word) - 1;
              word &= word - 1;
              const u64* ry = bits + (size_t)y * words;
              for (int q = lane; q < words; q += kWarp) t += __popcll(ry[q] & wb[q]);
              vol += dr[y];
            }
          }
          t = WarpSum(t);
          __syncwarp();
          if (lane == 0) {
            const long long cost = SplitLeaf(dr[x], t / 2, vol, s_size[D], s_edges[D], s_acc[D]);
            const long long key = PushKey(s_key[D], x, n);
            if (Better(cost, key, best.cost, best.key)) best = {cost, key, 0};
          }
        }
        __syncthreads();
        --D;
        continue;
      }
      // внутренний узел: следующая опорная после s_pos[D]
      if (threadIdx.x == 0) {
        int w = -1;
        for (int x = s_pos[D]; x < n && w < 0; ++x) {
          const u64 word = r[x / 64] >> (x % 64);
          if (!word) x = (x / 64 + 1) * 64 - 1;
          else x += __ffsll((long long)word) - 1, w = x;
        }
        s_w = w;
        if (w >= 0) s_pos[D] = w + 1;
      }
      __syncthreads();
      const int w = s_w;
      if (w < 0) {
        --D;
        continue;
      }
      long long d, t, vol;
      PivotStats(bits, words, r, dr, w, nw, sums, &d, &t, &vol);
      if (expand(D, w, d, t, vol)) ++D;
      __syncthreads();
    }
    if (s_stop) break;
    if (threadIdx.x == 0) atomicAdd(done, 1ull);
  }
  // лучший кандидат блока за этот запуск — к накопленному в out[blockIdx.x]
  __shared__ Cand merged;
  BlockBest(best, bests, &merged);
  if (threadIdx.x == 0 && Better(merged.cost, merged.key, out[blockIdx.x].cost, out[blockIdx.x].key)) {
    out[blockIdx.x] = merged;
  }
}

// ---------- режим списков ----------

__device__ __forceinline__ bool Contains(const int* a, long long lo, long long hi, int z) {
  while (lo < hi) {
    const long long mid = (lo + hi) / 2;
    const int v = a[mid];
    if (v == z) return true;
    if (v < z) lo = mid + 1;
    else hi = mid;
  }
  return false;
}

// Корневые треугольники и объёмы: поток на x, треугольник x → y → z по рёбрам к старшим, z ищется в out(x).
__global__ void KernelRootLists(const long long* __restrict__ start, const int* __restrict__ nbr,
                                const long long* __restrict__ out_start, const int* __restrict__ out, int n,
                                const int* __restrict__ deg, unsigned long long* t, long long* vol) {
  for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < n; x += gridDim.x * blockDim.x) {
    long long v = 0;
    for (long long i = start[x]; i < start[x + 1]; ++i) v += deg[nbr[i]];
    vol[x] = v;
    for (long long i = out_start[x]; i < out_start[x + 1]; ++i) {
      const int y = out[i];
      for (long long j = out_start[y]; j < out_start[y + 1]; ++j) {
        const int z = out[j];
        if (Contains(out, out_start[x], out_start[x + 1], z)) {
          atomicAdd(&t[x], 1ull), atomicAdd(&t[y], 1ull), atomicAdd(&t[z], 1ull);
        }
      }
    }
  }
}

struct ListScratch {
  unsigned char* in;  // x ∈ R
  int* d_r;
  unsigned long long* t;
  int* mark;
};

__global__ void KernelA2Lists(const long long* __restrict__ start, const int* __restrict__ nbr,
                              const long long* __restrict__ out_start, const int* __restrict__ out, int n, long long m,
                              const int* __restrict__ deg, const long long* __restrict__ t_root,
                              const long long* __restrict__ vol_root, int u_begin, int u_end, ListScratch s,
                              Cand* res) {
  __shared__ long long sums[kWarp];
  __shared__ Cand bests[kWarp];
  const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp, warps = blockDim.x / kWarp;
  unsigned char* in = s.in + (size_t)blockIdx.x * n;
  int* d_r = s.d_r + (size_t)blockIdx.x * n;
  unsigned long long* t = s.t + (size_t)blockIdx.x * n;
  int* mark = s.mark + (size_t)blockIdx.x * n;
  for (int x = tid; x < n; x += blockDim.x) mark[x] = -1;
  __syncthreads();
  for (int u = u_begin + blockIdx.x; u < u_end; u += gridDim.x) {
    for (int x = tid; x < n; x += blockDim.x) in[x] = 1, t[x] = 0;
    __syncthreads();
    if (tid == 0) in[u] = 0;
    for (long long i = start[u] + tid; i < start[u + 1]; i += blockDim.x) in[nbr[i]] = 0;
    __syncthreads();
    long long sum = 0;
    for (int x = tid; x < n; x += blockDim.x) {
      if (!in[x]) continue;
      int c = 0;
      for (long long i = start[x]; i < start[x + 1]; ++i) c += in[nbr[i]];
      d_r[x] = c;
      sum += c;
    }
    const long long edges_r = BlockSum(sum, sums) / 2;
    for (int x = tid; x < n; x += blockDim.x) {
      if (!in[x]) continue;
      for (long long i = out_start[x]; i < out_start[x + 1]; ++i) {
        const int y = out[i];
        if (!in[y]) continue;
        for (long long j = out_start[y]; j < out_start[y + 1]; ++j) {
          const int z = out[j];
          if (in[z] && Contains(out, out_start[x], out_start[x + 1], z)) {
            atomicAdd(&t[x], 1ull), atomicAdd(&t[y], 1ull), atomicAdd(&t[z], 1ull);
          }
        }
      }
    }
    __syncthreads();
    const long long du = deg[u], tu = t_root[u], size_r = n - du - 1;
    const long long first = PairsD(du + 1) - (du + tu) + ((du + vol_root[u]) - 2 * (du + tu));
    Cand best = {kNone, kNone, 0};
    for (int x = tid; x < n; x += blockDim.x) {
      if (!in[x]) continue;
      long long vol = 0;
      for (long long i = start[x]; i < start[x + 1]; ++i) {
        if (in[nbr[i]]) vol += d_r[nbr[i]];
      }
      const long long cost = SplitLeaf(d_r[x], (long long)t[x], vol, size_r, edges_r, first);
      const long long key = (long long)u * n + x;
      if (Better(cost, key, best.cost, best.key)) best = {cost, key, 0};
    }
    // вынутые опорные v ∈ N(u): метки N(v), затем рёбра G[N_R(v)] по спискам соседей a ∈ N_R(v)
    for (long long iv = start[u]; iv < start[u + 1]; ++iv) {
      const int v = nbr[iv];
      for (long long i = start[v] + tid; i < start[v + 1]; i += blockDim.x) mark[nbr[i]] = v;
      __syncthreads();
      long long od = 0, ovol = 0, twice = 0;
      for (long long i = start[v] + warp; i < start[v + 1]; i += warps) {
        const int a = nbr[i];
        if (!in[a]) continue;
        long long c = 0;
        for (long long j = start[a] + lane; j < start[a + 1]; j += kWarp) {
          const int z = nbr[j];
          c += (mark[z] == v && in[z]);
        }
        if (lane == 0) ++od, ovol += d_r[a];
        twice += c;
      }
      od = BlockSum(od, sums);
      ovol = BlockSum(ovol, sums);
      twice = BlockSum(twice, sums);
      if (tid == 0) {
        const long long cost = CarveCost(m, du, tu, deg[v], od, twice / 2, ovol, size_r, edges_r);
        const long long key = (long long)u * n + v;
        if (Better(cost, key, best.cost, best.key)) best = {cost, key, 1};
      }
      for (long long i = start[v] + tid; i < start[v + 1]; i += blockDim.x) mark[nbr[i]] = -1;
      __syncthreads();
    }
    BlockBest(best, bests, res + u);
  }
}

// ---------- LS_3 ----------

// Ход в ключе для максимума: выигрыш в старших битах, затем меньшая вершина, затем меньший кластер.
__device__ __forceinline__ u64 MoveKey(long long gain, int x, int b) {
  return ((u64)gain << 32) | ((u64)(0x3fffffffu - (unsigned)x) << 2) | (u64)(3 - b);
}

__global__ void KernelCounts(const long long* __restrict__ start, const int* __restrict__ nbr, int n,
                             const int* __restrict__ lab, int* cnt) {
  for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < n; x += gridDim.x * blockDim.x) {
    int c[3] = {0, 0, 0};
    for (long long i = start[x]; i < start[x + 1]; ++i) ++c[lab[nbr[i]]];
    cnt[3 * x] = c[0], cnt[3 * x + 1] = c[1], cnt[3 * x + 2] = c[2];
  }
}

// Спуск одним блоком. Выигрыш переноса x из a в b равен s_a − s_b − 1 + 2 (cnt_b − cnt_a): размеры кластеров общие
// для всех вершин пары (a, b), поэтому, как деревья максимумов в local_search.cpp, ядро хранит для каждой из шести пар
// и каждой группы из kChunk подряд идущих вершин наибольший ключ 2 (cnt_b − cnt_a), при равенстве — меньшую вершину.
// Шаг: лучший ход по максимумам групп; перенос; пересчёт только групп, где у вершин сменились метка или счётчики.
constexpr int kChunk = 256;
constexpr long long kDeltaOffset = 1LL << 22;  // |2 (cnt_b − cnt_a)| < 2n < 2^21

__device__ __forceinline__ int PairOf(int a, int b) { return a * 2 + (b > a ? b - 1 : b); }

__device__ __forceinline__ u64 ChunkKey(const int* cnt, int x, int a, int b) {
  const long long delta = 2LL * (cnt[3 * x + b] - cnt[3 * x + a]);
  return ((u64)(delta + kDeltaOffset) << 32) | (u64)(0xffffffffu - (unsigned)x);
}

// Пересчёт максимумов группы c одним варпом.
__device__ void RecomputeChunk(int c, int n, const int* lab, const int* cnt, u64* chunk_key, int chunks) {
  const int lane = threadIdx.x % kWarp;
  u64 best[6] = {0, 0, 0, 0, 0, 0};
  for (int x = c * kChunk + lane; x < min(n, (c + 1) * kChunk); x += kWarp) {
    const int a = lab[x];
    for (int b = 0; b < 3; ++b) {
      if (b == a) continue;
      const u64 key = ChunkKey(cnt, x, a, b);
      const int p = PairOf(a, b);
      if (key > best[p]) best[p] = key;
    }
  }
  for (int p = 0; p < 6; ++p) {
    for (int o = kWarp / 2; o > 0; o /= 2) {
      const u64 other = __shfl_down_sync(0xffffffffu, best[p], o);
      if (other > best[p]) best[p] = other;
    }
    if (lane == 0) chunk_key[(size_t)p * chunks + c] = best[p];
  }
}

__global__ void KernelDescend3(const long long* __restrict__ start, const int* __restrict__ nbr, int n, int* lab,
                               int* cnt, long long* sizes_io, u64* chunk_key, unsigned char* dirty, long long* gain_total,
                               long long* moves_out) {
  __shared__ u64 part[kWarp];
  __shared__ long long size[3];
  __shared__ u64 chosen;
  __shared__ int chosen_from;  // метка вершины хода до переноса
  const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp, warps = blockDim.x / kWarp;
  const int chunks = (n + kChunk - 1) / kChunk;
  if (tid < 3) size[tid] = sizes_io[tid];
  for (int c = warp; c < chunks; c += warps) RecomputeChunk(c, n, lab, cnt, chunk_key, chunks);
  for (int c = tid; c < chunks; c += blockDim.x) dirty[c] = 0;
  __syncthreads();
  long long total = 0, moves = 0;
  for (;;) {
    u64 best = 0;
    for (int i = tid; i < 6 * chunks; i += blockDim.x) {
      const u64 key2 = chunk_key[i];
      if (key2 == 0) continue;
      const int p = i / chunks, a = p / 2, b = (p % 2) + (p % 2 >= a ? 1 : 0);
      const long long gain = size[a] - size[b] - 1 + ((long long)(key2 >> 32) - kDeltaOffset);
      if (gain <= 0) continue;
      const int x = (int)(0xffffffffu - (unsigned)(key2 & 0xffffffffu));
      const u64 key = MoveKey(gain, x, b);
      if (key > best) best = key;
    }
    for (int o = kWarp / 2; o > 0; o /= 2) {
      const u64 other = __shfl_down_sync(0xffffffffu, best, o);
      if (other > best) best = other;
    }
    if (lane == 0) part[warp] = best;
    __syncthreads();
    if (tid == 0) {
      u64 b = 0;
      for (int w = 0; w < warps; ++w) b = part[w] > b ? part[w] : b;
      chosen = b;
      if (b != 0) chosen_from = lab[(int)(0x3fffffffu - (unsigned)((b >> 2) & 0x3fffffffu))];
    }
    __syncthreads();
    const u64 key = chosen;
    if (key == 0) break;
    const long long gain = (long long)(key >> 32);
    const int v = (int)(0x3fffffffu - (unsigned)((key >> 2) & 0x3fffffffu));
    const int to = 3 - (int)(key & 3);
    const int from = chosen_from;
    for (long long i = start[v] + tid; i < start[v + 1]; i += blockDim.x) {
      const int y = nbr[i];
      --cnt[3 * y + from], ++cnt[3 * y + to];
      dirty[y / kChunk] = 1;
    }
    if (tid == 0) lab[v] = to, --size[from], ++size[to], dirty[v / kChunk] = 1;
    total += gain, ++moves;
    __syncthreads();
    for (int c = warp; c < chunks; c += warps) {
      if (!dirty[c]) continue;
      RecomputeChunk(c, n, lab, cnt, chunk_key, chunks);
      if (lane == 0) dirty[c] = 0;
    }
    __syncthreads();
  }
  if (tid == 0) *gain_total = total, *moves_out = moves;
}

// ---------- CSW ----------

// CSW (local_search.cpp): для каждой вершины v старт M(N[v], V \ N[v]), спуск LS_2, лучший результат; при равном ρ —
// меньшая v. Блок ведёт свои v, состояние спуска (метки, счётчики, максимумы групп) — в своей части памяти. Спуск тот
// же, что у LS_3 выше, при двух кластерах: пара (a, 1 − a) задаётся кластером a.
constexpr int kCswThreads = 256;

__device__ void RecomputeChunk2(int c, int n, const int* lab, const int* cnt, u64* chunk_key, int chunks) {
  const int lane = threadIdx.x % kWarp;
  u64 best[2] = {0, 0};
  for (int x = c * kChunk + lane; x < min(n, (c + 1) * kChunk); x += kWarp) {
    const int a = lab[x];
    const long long delta = 2LL * (cnt[2 * x + 1 - a] - cnt[2 * x + a]);
    const u64 key = ((u64)(delta + kDeltaOffset) << 32) | (u64)(0xffffffffu - (unsigned)x);
    if (key > best[a]) best[a] = key;
  }
  for (int p = 0; p < 2; ++p) {
    for (int o = kWarp / 2; o > 0; o /= 2) {
      const u64 other = __shfl_down_sync(0xffffffffu, best[p], o);
      if (other > best[p]) best[p] = other;
    }
    if (lane == 0) chunk_key[(size_t)p * chunks + c] = best[p];
  }
}

__global__ void __launch_bounds__(kCswThreads)
    KernelCsw(const long long* __restrict__ start, const int* __restrict__ nbr, int n, long long m, int v_begin,
              int v_end, int* lab_all, int* cnt_all, u64* key_all, unsigned char* dirty_all, long long* rho_out,
              long long* moves_out, int* labels_out) {
  __shared__ u64 part[kCswThreads / kWarp];
  __shared__ long long sums[kWarp];
  __shared__ long long size[2];
  __shared__ u64 chosen;
  __shared__ int chosen_from;  // метка вершины хода до переноса
  const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp, warps = blockDim.x / kWarp;
  const int chunks = (n + kChunk - 1) / kChunk;
  int* lab = lab_all + (size_t)blockIdx.x * n;
  int* cnt = cnt_all + (size_t)blockIdx.x * 2 * n;
  u64* chunk_key = key_all + (size_t)blockIdx.x * 2 * chunks;
  unsigned char* dirty = dirty_all + (size_t)blockIdx.x * chunks;
  for (int s = v_begin + blockIdx.x; s < v_end; s += gridDim.x) {
    for (int x = tid; x < n; x += blockDim.x) lab[x] = 1;
    __syncthreads();
    for (long long i = start[s] + tid; i < start[s + 1]; i += blockDim.x) lab[nbr[i]] = 0;
    if (tid == 0) lab[s] = 0;
    __syncthreads();
    long long own = 0;
    for (int x = tid; x < n; x += blockDim.x) {
      int c0 = 0, c1 = 0;
      for (long long i = start[x]; i < start[x + 1]; ++i) (lab[nbr[i]] == 0 ? c0 : c1) += 1;
      cnt[2 * x] = c0, cnt[2 * x + 1] = c1;
      own += lab[x] == 0 ? c0 : c1;
    }
    own = BlockSum(own, sums);
    const long long s0 = start[s + 1] - start[s] + 1, s1 = n - s0;
    if (tid == 0) size[0] = s0, size[1] = s1;
    const long long rho0 = m + PairsD(s0) + PairsD(s1) - own;
    for (int c = warp; c < chunks; c += warps) RecomputeChunk2(c, n, lab, cnt, chunk_key, chunks);
    for (int c = tid; c < chunks; c += blockDim.x) dirty[c] = 0;
    __syncthreads();
    long long total = 0, moves = 0;
    for (;;) {
      u64 best = 0;
      for (int i = tid; i < 2 * chunks; i += blockDim.x) {
        const u64 key2 = chunk_key[i];
        if (key2 == 0) continue;
        const int a = i / chunks, b = 1 - a;
        const long long gain = size[a] - size[b] - 1 + ((long long)(key2 >> 32) - kDeltaOffset);
        if (gain <= 0) continue;
        const int x = (int)(0xffffffffu - (unsigned)(key2 & 0xffffffffu));
        const u64 key = MoveKey(gain, x, b);
        if (key > best) best = key;
      }
      for (int o = kWarp / 2; o > 0; o /= 2) {
        const u64 other = __shfl_down_sync(0xffffffffu, best, o);
        if (other > best) best = other;
      }
      if (lane == 0) part[warp] = best;
      __syncthreads();
      if (tid == 0) {
        u64 b = 0;
        for (int w = 0; w < warps; ++w) b = part[w] > b ? part[w] : b;
        chosen = b;
        if (b != 0) chosen_from = lab[(int)(0x3fffffffu - (unsigned)((b >> 2) & 0x3fffffffu))];
      }
      __syncthreads();
      const u64 key = chosen;
      if (key == 0) break;
      const long long gain = (long long)(key >> 32);
      const int v = (int)(0x3fffffffu - (unsigned)((key >> 2) & 0x3fffffffu));
      const int to = 3 - (int)(key & 3);
      const int from = chosen_from;
      for (long long i = start[v] + tid; i < start[v + 1]; i += blockDim.x) {
        const int y = nbr[i];
        --cnt[2 * y + from], ++cnt[2 * y + to];
        dirty[y / kChunk] = 1;
      }
      if (tid == 0) lab[v] = to, --size[from], ++size[to], dirty[v / kChunk] = 1;
      total += gain, ++moves;
      __syncthreads();
      for (int c = warp; c < chunks; c += warps) {
        if (!dirty[c]) continue;
        RecomputeChunk2(c, n, lab, cnt, chunk_key, chunks);
        if (lane == 0) dirty[c] = 0;
      }
      __syncthreads();
    }
    if (tid == 0) rho_out[s] = rho0 - total, moves_out[s] = moves;
    if (labels_out != nullptr) {
      for (int x = tid; x < n; x += blockDim.x) labels_out[x] = lab[x];
    }
    __syncthreads();
  }
}

// ---------- хост ----------

template <class T>
T* Upload(const std::vector<T>& v) {
  T* p = nullptr;
  CHECK(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
  if (!v.empty()) CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

template <class T>
T* Zeros(size_t count) {
  T* p = nullptr;
  CHECK(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)));
  CHECK(cudaMemset(p, 0, std::max<size_t>(1, count) * sizeof(T)));
  return p;
}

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

std::vector<int> PairLabels(const Graph& g, int u, int v) {
  std::vector<int> lab(g.n, 2);
  lab[u] = 0;
  for (i64 i = g.start[u]; i < g.start[u + 1]; ++i) lab[g.nbr[i]] = 0;
  if (lab[v] != 2) throw std::runtime_error("pivot inside an earlier cluster");
  lab[v] = 1;
  for (i64 i = g.start[v]; i < g.start[v + 1]; ++i) {
    if (lab[g.nbr[i]] == 2) lab[g.nbr[i]] = 1;
  }
  return lab;
}

struct Options {
  std::string algorithm = "a3", graph, edges, labels_out, mode = "auto";
  int k = 0;
  double time_limit = 0;
};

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

// N¹ₖ (approx.cpp --algorithm iin) битами: первые опорные пакетами; по лимиту времени хост поднимает флаг в
// отображённой памяти, и блоки выходят на ближайшем узле. Время — от копирования графа до ответа, как у A3.
int RunIin(Graph& g, const Options& o, int sms, double load_seconds) {
  const int n = g.n, k = o.k;
  if (n <= 2) {  // P(G, k) при |V| ≤ 2 возвращает сам G
    std::printf("{\"algorithm\": \"iin\", \"k\": %d, \"n\": %d, \"m\": %lld, \"f\": 0, \"status\": \"ok\", "
                "\"seconds\": 0, \"device\": \"gpu\"}\n", k, n, g.m);
    return 0;
  }
  double room = 1;
  for (int i = 0; i < k; ++i) room *= double(n + 1);
  if (room > 4e18) throw std::runtime_error("pivot key does not fit 64 bits");
  int device = 0, shared_optin = 0;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaDeviceGetAttribute(&shared_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  int warps = 8;
  const size_t row_bytes = size_t(g.words) * sizeof(u64);
  while (warps > 1 && (1 + warps) * row_bytes > (size_t)shared_optin) warps /= 2;
  if ((1 + warps) * row_bytes > (size_t)shared_optin) throw std::runtime_error("row too long");
  const int block = warps * kWarp;
  std::vector<int> deg(n);
  for (int v = 0; v < n; ++v) deg[v] = g.Degree(v);
  const double t0 = Now();
  std::vector<u64> bits(g.bits.begin(), g.bits.end());
  u64* d_bits = Upload(bits);
  int* d_deg = Upload(deg);
  long long* d_t = Zeros<long long>(n);
  long long* d_vol = Zeros<long long>(n);
  size_t shared = size_t(warps) * row_bytes;
  CHECK(cudaFuncSetAttribute(KernelRootBits, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
  KernelRootBits<<<sms * 4, block, shared>>>(d_bits, g.words, n, d_deg, d_t, d_vol);
  CHECK(cudaGetLastError());
  shared = size_t(1 + warps) * row_bytes;
  const bool narrow = g.words <= kNarrowWords;
  const void* kernel = narrow ? (const void*)KernelIin<true> : (const void*)KernelIin<false>;
  CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
  int per_sm = 0;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block, shared));
  // задача блока — w₁ (k ≤ 3) или пара (w₁, w₂) (k ≥ 4): так блоков хватает и при больших k
  const int split = k >= 4 ? 2 : 1;
  const long long total = split == 1 ? (long long)n : (long long)n * n;
  const int grid = int(std::max(1LL, std::min(total, (long long)sms * std::max(1, per_sm))));
  u64* d_rs = Zeros<u64>(size_t(grid) * k * g.words);
  int* d_ds = Zeros<int>(size_t(grid) * k * n);
  std::vector<Cand> init(grid, Cand{kNone, kNone, 0});
  Cand* d_res = Upload(init);
  unsigned long long* d_done = Zeros<unsigned long long>(1);
  int* stop_host = nullptr;
  int* stop_dev = nullptr;
  CHECK(cudaHostAlloc(&stop_host, sizeof(int), cudaHostAllocMapped));
  *stop_host = 0;
  CHECK(cudaHostGetDevicePointer(&stop_dev, stop_host, 0));
  const double deadline = o.time_limit > 0 ? t0 + o.time_limit : 1e300;
  long long begin = 0, batch = grid;
  bool stopped = false;
  while (begin < total && !stopped) {
    const long long end = std::min(total, begin + batch);
    const double tb = Now();
    (narrow ? KernelIin<true> : KernelIin<false>)<<<grid, block, shared>>>(
        d_bits, g.words, n, g.m, k, split, d_deg, d_t, d_vol, begin, end, d_rs, d_ds,
                                       stop_dev, d_res, d_done);
    CHECK(cudaGetLastError());
    while (cudaStreamQuery(0) == cudaErrorNotReady) {
      if (Now() > deadline && !*stop_host) {
        *stop_host = 1;
        stopped = true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(cudaDeviceSynchronize());
    begin = end;
    if (Now() > deadline) stopped = true;
    // пакет удлиняется до 10 с: в конце пакета блоки ждут самый долгий, а лимит времени соблюдает флаг stop
    if (Now() - tb < 10) batch = std::min(total, batch * 2);
  }
  unsigned long long tasks_done = 0;
  CHECK(cudaMemcpy(&tasks_done, d_done, sizeof(tasks_done), cudaMemcpyDeviceToHost));
  std::vector<Cand> res(grid);
  CHECK(cudaMemcpy(res.data(), d_res, grid * sizeof(Cand), cudaMemcpyDeviceToHost));
  Cand best{kNone, kNone, 0};
  for (const Cand& c : res) {
    if (Better(c.cost, c.key, best.cost, best.key)) best = c;
  }
  const double seconds = Now() - t0;
  const bool complete = (long long)tasks_done == total;
  if (!complete || best.cost >= kNone) {
    std::printf("{\"algorithm\": \"iin\", \"k\": %d, \"n\": %d, \"m\": %lld, \"f\": null, \"status\": \"timeout\", "
                "\"seconds\": %.6f, \"tasks_done\": %llu, \"tasks\": %lld, \"device\": \"gpu\"}\n",
                k, n, g.m, seconds, tasks_done, total);
    return 0;
  }
  std::vector<int> pivots;
  for (long long key = best.key; key > 0; key /= (n + 1)) pivots.push_back(int(key % (n + 1)) - 1);
  std::reverse(pivots.begin(), pivots.end());
  const std::vector<int> lab = Labels(g, pivots);
  const i64 check = Cost(g, lab);
  if (check != best.cost) {
    std::fprintf(stderr, "N1k cost mismatch: search %lld, labels %lld\n", best.cost, check);
    return 2;
  }
  if (!o.labels_out.empty()) {
    std::ofstream out(o.labels_out);
    for (int c : lab) out << c << '\n';
  }
  std::printf("{\"algorithm\": \"iin\", \"k\": %d, \"n\": %d, \"m\": %lld, \"f\": %lld, \"clusters\": %d, "
              "\"pivots\": %d, \"status\": \"ok\", \"seconds\": %.6f, \"load_seconds\": %.3f, \"tasks\": %lld, "
              "\"mode\": \"bitset\", \"grid\": %d, \"block\": %d, \"device\": \"gpu\"}\n",
              k, n, g.m, best.cost, ClusterCount(lab), int(pivots.size()), seconds, load_seconds, total, grid,
              block);
  return 0;
}

// CSW: старты пакетами с проверкой лимита времени, затем лучший старт ещё раз, чтобы получить его метки. Время — от
// копирования графа до меток, как у A3.
int RunCsw(const Graph& g, const Options& o, int sms, double load_seconds) {
  const int n = g.n;
  const double t0 = Now();
  const double deadline = o.time_limit > 0 ? t0 + o.time_limit : 1e300;
  long long* d_start = Upload(g.start);
  int* d_nbr = Upload(g.nbr);
  int per_sm = 0;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, KernelCsw, kCswThreads, 0));
  const int grid = std::max(1, std::min(n, sms * std::max(1, per_sm)));
  const int chunks = (n + kChunk - 1) / kChunk;
  int* d_lab = Zeros<int>(size_t(grid) * n);
  int* d_cnt = Zeros<int>(size_t(grid) * 2 * n);
  u64* d_key = Zeros<u64>(size_t(grid) * 2 * chunks);
  unsigned char* d_dirty = Zeros<unsigned char>(size_t(grid) * chunks);
  long long* d_rho = Zeros<long long>(n);
  long long* d_moves = Zeros<long long>(n);
  int done = 0, batch = grid;
  bool stopped = false;
  while (done < n) {
    if (Now() > deadline) {
      stopped = true;
      break;
    }
    const int end = std::min(n, done + batch);
    const double tb = Now();
    KernelCsw<<<grid, kCswThreads>>>(d_start, d_nbr, n, g.m, done, end, d_lab, d_cnt, d_key, d_dirty, d_rho, d_moves,
                                     nullptr);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    done = end;
    if (Now() - tb < 0.5) batch = std::min(n, batch * 2);
  }
  if (stopped) {
    std::printf("{\"algorithm\": \"csw\", \"k\": 2, \"n\": %d, \"m\": %lld, \"f\": null, \"status\": \"timeout\", "
                "\"seconds\": %.6f, \"roots_done\": %d, \"device\": \"gpu\"}\n",
                n, g.m, Now() - t0, done);
    return 0;
  }
  std::vector<long long> rho(n), moves(n);
  CHECK(cudaMemcpy(rho.data(), d_rho, n * sizeof(long long), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(moves.data(), d_moves, n * sizeof(long long), cudaMemcpyDeviceToHost));
  int best = 0;
  for (int v = 1; v < n; ++v) {
    if (rho[v] < rho[best]) best = v;  // при равном ρ остаётся меньшая v
  }
  int* d_out = Zeros<int>(n);
  KernelCsw<<<1, kCswThreads>>>(d_start, d_nbr, n, g.m, best, best + 1, d_lab, d_cnt, d_key, d_dirty, d_rho, d_moves,
                                d_out);
  CHECK(cudaGetLastError());
  std::vector<int> lab(n);
  CHECK(cudaMemcpy(lab.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost));
  const double seconds = Now() - t0;
  const i64 f = Cost(g, lab);
  if (f != rho[best]) {
    std::fprintf(stderr, "CSW cost mismatch: descent %lld, labels %lld\n", rho[best], f);
    return 2;
  }
  if (!o.labels_out.empty()) {
    std::ofstream out(o.labels_out);
    for (int c : lab) out << c << '\n';
  }
  long long total_moves = 0;
  for (long long x : moves) total_moves += x;
  std::printf("{\"algorithm\": \"csw\", \"k\": 2, \"n\": %d, \"m\": %lld, \"f\": %lld, \"clusters\": %d, "
              "\"status\": \"ok\", \"seconds\": %.6f, \"moves\": %lld, \"load_seconds\": %.3f, \"grid\": %d, "
              "\"block\": %d, \"device\": \"gpu\"}\n",
              n, g.m, f, ClusterCount(lab), seconds, total_moves, load_seconds, grid, kCswThreads);
  return 0;
}

Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--algorithm") o.algorithm = next();
    else if (a == "--graph") o.graph = next();
    else if (a == "--edges") o.edges = next();
    else if (a == "--time-limit") o.time_limit = std::stod(next());
    else if (a == "--labels-out") o.labels_out = next();
    else if (a == "--mode") o.mode = next();
    else if (a == "--k") o.k = std::stoi(next());
    else throw std::runtime_error("unknown option " + a);
  }
  if (o.graph.empty() == o.edges.empty()) throw std::runtime_error("one of --graph, --edges");
  if (o.algorithm != "a3" && o.algorithm != "csw" && o.algorithm != "iin") {
    throw std::runtime_error("--algorithm a3 | csw | iin");
  }
  if (o.algorithm == "iin" && (o.k < 2 || o.k > kIinMaxK)) throw std::runtime_error("iin: --k from 2 to 8");
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = Parse(argc, argv);
    const double t_load = Now();
    Graph g = o.graph.empty() ? ReadEdges(o.edges) : ReadMatrix(o.graph);
    if (g.n < 3 && o.algorithm != "iin") throw std::runtime_error("A2 needs n >= 3");
    // тот же выбор режима, что в approx.cpp
    double list_cost = 0;
    for (int x = 0; x < g.n; ++x) {
      for (i64 i = g.out_start[x]; i < g.out_start[x + 1]; ++i) {
        const int y = g.out[i];
        list_cost += double(g.out_start[y + 1] - g.out_start[y]);
      }
    }
    const double wordsd = double((g.n + kWordBits - 1) / kWordBits);
    const bool fits = double(g.n) * wordsd * 8 <= 8e9;
    bool use_bits = o.mode == "bitset" || (o.mode == "auto" && fits && double(g.m) * wordsd < list_cost);
    if (o.algorithm == "csw") use_bits = false;  // CSW идёт только по спискам смежности
    if (o.algorithm == "iin") {  // N¹ₖ — только битами
      if (!fits) throw std::runtime_error("iin: bitset does not fit");
      use_bits = true;
    }
    if (use_bits) BuildBits(g);
    std::vector<int> deg(g.n);
    for (int v = 0; v < g.n; ++v) deg[v] = g.Degree(v);
    const double load_seconds = Now() - t_load;

    int device = 0, sms = 0, shared_optin = 0;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CHECK(cudaDeviceGetAttribute(&shared_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    CHECK(cudaFree(nullptr));  // контекст CUDA и загрузка ядер (при ленивой загрузке модулей) — до отсчёта времени
    cudaFuncAttributes attributes;
    for (const void* kernel : {(const void*)KernelRootBits, (const void*)KernelA2Bits, (const void*)KernelRootLists,
                               (const void*)KernelA2Lists, (const void*)KernelCounts, (const void*)KernelDescend3,
                               (const void*)KernelCsw, (const void*)KernelIin<true>,
                               (const void*)KernelIin<false>}) {
      CHECK(cudaFuncGetAttributes(&attributes, kernel));
    }
    if (o.algorithm == "csw") return RunCsw(g, o, sms, load_seconds);
    if (o.algorithm == "iin") return RunIin(g, o, sms, load_seconds);
    // разделяемая память битового режима: R и w каждого варпа по words слов
    int bit_warps = 8;
    const size_t row_bytes = size_t(g.words) * sizeof(u64);
    while (use_bits && bit_warps > 1 && (1 + bit_warps) * row_bytes > (size_t)shared_optin) bit_warps /= 2;
    if (use_bits && (1 + bit_warps) * row_bytes > (size_t)shared_optin) throw std::runtime_error("row too long");

    const double t0 = Now();
    const double deadline = o.time_limit > 0 ? t0 + o.time_limit : 1e300;
    const int n = g.n;
    int* d_deg = Upload(deg);
    long long* d_start = Upload(g.start);
    int* d_nbr = Upload(g.nbr);
    long long* d_t = Zeros<long long>(n);
    long long* d_vol = Zeros<long long>(n);
    Cand* d_res = Zeros<Cand>(n);
    u64* d_bits = nullptr;
    long long* d_out_start = nullptr;
    int* d_out = nullptr;
    int grid = 0, block = 0;
    size_t shared = 0;
    int* d_scratch = nullptr;
    ListScratch ls{};
    if (use_bits) {
      std::vector<u64> bits(g.bits.begin(), g.bits.end());
      d_bits = Upload(bits);
      block = bit_warps * kWarp;
      shared = size_t(bit_warps) * row_bytes;
      CHECK(cudaFuncSetAttribute(KernelRootBits, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
      KernelRootBits<<<sms * 4, block, shared>>>(d_bits, g.words, n, d_deg, d_t, d_vol);
      CHECK(cudaGetLastError());
      shared = size_t(1 + bit_warps) * row_bytes;
      CHECK(cudaFuncSetAttribute(KernelA2Bits, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
      int per_sm = 0;
      CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, KernelA2Bits, block, shared));
      grid = std::max(1, std::min(n, sms * std::max(1, per_sm)));
      d_scratch = Zeros<int>(size_t(grid) * n);
    } else {
      d_out_start = Upload(g.out_start);
      d_out = Upload(g.out);
      unsigned long long* t_root = Zeros<unsigned long long>(n);
      KernelRootLists<<<sms * 8, 256>>>(d_start, d_nbr, d_out_start, d_out, n, d_deg, t_root, d_vol);
      CHECK(cudaGetLastError());
      CHECK(cudaMemcpy(d_t, t_root, n * sizeof(long long), cudaMemcpyDeviceToDevice));
      CHECK(cudaFree(t_root));
      block = 256;
      int per_sm = 0;
      CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, KernelA2Lists, block, 0));
      grid = std::max(1, std::min(n, sms * std::max(1, per_sm)));
      ls.in = Zeros<unsigned char>(size_t(grid) * n);
      ls.d_r = Zeros<int>(size_t(grid) * n);
      ls.t = Zeros<unsigned long long>(size_t(grid) * n);
      ls.mark = Zeros<int>(size_t(grid) * n);
    }
    // перебор по u пакетами, между пакетами — проверка лимита времени
    int done = 0;
    int batch = grid;
    bool stopped = false;
    while (done < n) {
      if (Now() > deadline) {
        stopped = true;
        break;
      }
      const int end = std::min(n, done + batch);
      const double tb = Now();
      if (use_bits) {
        KernelA2Bits<<<grid, block, shared>>>(d_bits, g.words, n, g.m, d_deg, d_t, d_vol, done, end, d_scratch,
                                               d_res);
      } else {
        KernelA2Lists<<<grid, block>>>(d_start, d_nbr, d_out_start, d_out, n, g.m, d_deg, d_t, d_vol, done, end, ls,
                                       d_res);
      }
      CHECK(cudaGetLastError());
      CHECK(cudaDeviceSynchronize());
      done = end;
      if (Now() - tb < 0.5) batch = std::min(n, batch * 2);  // пакет короче 0,5 с — вдвое больше
    }
    std::vector<Cand> res(n);
    CHECK(cudaMemcpy(res.data(), d_res, n * sizeof(Cand), cudaMemcpyDeviceToHost));
    Cand best{Pairs(n) - g.m, -1, 0};  // K_n
    for (int u = 0; u < done; ++u) {
      if (res[u].cost < best.cost || (res[u].cost == best.cost && res[u].key < best.key)) best = res[u];
    }
    std::vector<int> lab(n, 0);
    if (best.key >= 0) {
      const int u = int(best.key / n), v = int(best.key % n);
      lab = best.carve ? CarvedLabels(g, u, v) : PairLabels(g, u, v);
    }
    const double a2_seconds = Now() - t0;  // как в approx.cpp: проверка ρ меток — вне отсчёта
    if (stopped) {
      std::printf("{\"algorithm\": \"a3\", \"k\": 3, \"n\": %d, \"m\": %lld, \"f\": null, \"status\": \"timeout\", "
                  "\"seconds\": %.6f, \"roots_done\": %d, \"device\": \"gpu\"}\n",
                  n, g.m, a2_seconds, done);
      return 0;
    }
    const i64 a2_f = Cost(g, lab);
    if (a2_f != best.cost) {
      std::fprintf(stderr, "A2 cost mismatch: search %lld, labels %lld\n", best.cost, a2_f);
      return 2;
    }
    // LS_3 на GPU
    const double t_ls = Now();
    int* d_lab = Upload(lab);
    int* d_cnt = Zeros<int>(size_t(3) * n);
    std::vector<long long> sizes(3, 0);
    for (int c : lab) ++sizes[c];
    long long* d_sizes = Upload(sizes);
    long long* d_gain = Zeros<long long>(1);
    long long* d_moves = Zeros<long long>(1);
    KernelCounts<<<sms * 8, 256>>>(d_start, d_nbr, n, d_lab, d_cnt);
    CHECK(cudaGetLastError());
    const int chunks = (n + kChunk - 1) / kChunk;
    u64* d_chunk_key = Zeros<u64>(size_t(6) * chunks);
    unsigned char* d_dirty = Zeros<unsigned char>(chunks);
    KernelDescend3<<<1, 1024>>>(d_start, d_nbr, n, d_lab, d_cnt, d_sizes, d_chunk_key, d_dirty, d_gain, d_moves);
    CHECK(cudaGetLastError());
    long long gain = 0, moves = 0;
    CHECK(cudaMemcpy(&gain, d_gain, sizeof(gain), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&moves, d_moves, sizeof(moves), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(lab.data(), d_lab, n * sizeof(int), cudaMemcpyDeviceToHost));
    const double ls_seconds = Now() - t_ls;
    const double seconds = a2_seconds + ls_seconds;
    const i64 a3_f = Cost(g, lab);
    if (a3_f != a2_f - gain) {
      std::fprintf(stderr, "A3 cost mismatch: descent %lld, labels %lld\n", a2_f - gain, a3_f);
      return 2;
    }
    if (!o.labels_out.empty()) {
      std::ofstream out(o.labels_out);
      for (int c : lab) out << c << '\n';
    }
    std::printf("{\"algorithm\": \"a3\", \"k\": 3, \"n\": %d, \"m\": %lld, \"f\": %lld, \"a2_f\": %lld, "
                "\"clusters\": %d, \"status\": \"ok\", \"seconds\": %.6f, \"a2_seconds\": %.6f, \"ls_seconds\": %.6f, "
                "\"moves\": %lld, \"load_seconds\": %.3f, \"mode\": \"%s\", \"grid\": %d, \"block\": %d, "
                "\"device\": \"gpu\"}\n",
                n, g.m, a3_f, a2_f, ClusterCount(lab), seconds, a2_seconds, ls_seconds, moves, load_seconds,
                use_bits ? "bitset" : "lists", grid, block);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
