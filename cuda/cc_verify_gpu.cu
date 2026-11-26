// Neighborhood: GPU должен совпасть с последовательным перебором, включая метки при ничьих и число ходов.
// PBILS: GPU на всех ядрах узкого пути должен пройти ту же траекторию, что CPU, с правилами спуска и без.
#include <cstdio>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

#include "cc_gpu.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

void Check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("  FAIL  %s\n", what.c_str());
  }
}

cc::PbilsResult Reference(const cc::Graph& graph, bool local_search) {
  cc::PbilsResult result;
  cc::State state;
  state.Init((int)graph.Size(), 2);
  for (unsigned v = 0; v < graph.Size(); ++v) {
    for (unsigned u = 0; u < graph.Size(); ++u) state.labels[u] = (u == v || graph.IsJoined(v, u)) ? 0 : 1;
    state.Rebuild(graph);
    if (local_search) cc::LocalSearch(graph, state, &result.accepted_moves);
    if (result.objective < 0 || state.f < result.objective) {
      result.objective = state.f;
      result.labels = state.labels;
    }
  }
  return result;
}

void Compare(const cc::Graph& graph, int batch, int kernel) {
  cc::PbilsParams params;
  params.population = batch;
  params.ls_kernel = kernel;
  for (bool local_search : {false, true}) {
    const auto expected = Reference(graph, local_search);
    const auto got = local_search ? cc::SolveNeighborhoodWithManyLocalSearchesGpu(graph, params)
                                  : cc::SolveNeighborhoodGpu(graph, params);
    const std::string context = "n=" + std::to_string(graph.Size()) + " batch=" + std::to_string(batch) +
                                " kernel=" + std::to_string(kernel) + " ls=" + std::to_string(local_search);
    Check(got.objective == expected.objective, context + " objective");
    Check(got.labels == expected.labels, context + " labels and tie-breaking");
    Check(got.objective == cc::ObjectiveDirect(graph, got.labels), context + " pairwise recount");
    Check(got.accepted_moves == expected.accepted_moves, context + " moves");
    Check(got.local_searches == (local_search ? graph.Size() : 0), context + " searches");
    Check(got.clusters_used == cc::CountClustersUsed(expected.labels, 2), context + " clusters");
  }
}

cc::PbilsParams Pbils(int k, bool shuffle, bool batch, int depth = 0, int population = 48, int iterations = 6) {
  cc::PbilsParams params;
  params.k = k;
  params.population = population;
  params.iterations = iterations;
  params.early_stop = iterations;
  params.shuffle_ties = shuffle;
  params.ls_batch = batch;
  params.ls_depth = depth;
  params.threads = 0;
  return params;
}

void ComparePbils(const cc::Graph& graph, cc::PbilsParams params, std::initializer_list<int> kernels) {
  const cc::PbilsResult cpu = cc::SolveCpu(graph, params);
  for (int kernel : kernels) {
    params.ls_kernel = kernel;
    const cc::PbilsResult gpu = cc::SolveGpu(graph, params);
    const std::string context = "PBILS n=" + std::to_string(graph.Size()) + " k=" + std::to_string(params.k) +
                                " kernel=" + std::to_string(kernel) +
                                " shuffle=" + std::to_string(params.shuffle_ties) +
                                " depth=" + std::to_string(params.ls_depth) + " batch=" +
                                std::to_string(params.ls_batch) + "/" + std::to_string(params.ls_batch_min);
    Check(gpu.objective == cpu.objective, context + " objective");
    Check(gpu.labels == cpu.labels, context + " labels");
    Check(gpu.accepted_moves == cpu.accepted_moves, context + " moves");
  }
}

void TestPbilsTrajectories() {
  const std::initializer_list<int> narrow = {cc::PbilsParams::kLocalSearchAuto, cc::PbilsParams::kLocalSearchGlobal,
                                             cc::PbilsParams::kLocalSearchShared};
  // Разреженный граф даёт много ничьих; размеры задевают разные блоки и число вершин на поток у ядер k = 2, в том
  // числе две группы пачек на блок (n > 6144).
  for (const auto& [n, density] : {std::pair{300u, 0.3}, {1500u, 0.3}, {1500u, 0.005}, {4000u, 0.3}, {7000u, 0.05}}) {
    const auto graph = cc::Graph::ErdosRenyi(n, density, 7 + n);
    for (int k : {2, 3, 6}) {
      if (n > 1500 && k > 2) continue;  // CPU-эталон дорог
      for (bool shuffle : {false, true}) {
        for (bool batch : {false, true}) ComparePbils(graph, Pbils(k, shuffle, batch), narrow);
      }
      if (n <= 1500) {  // поиск переменной глубины есть только у общих ядер, так что k = 2 с ним идёт общими
        for (bool batch : {false, true}) ComparePbils(graph, Pbils(k, true, batch, 20), narrow);
        ComparePbils(graph, Pbils(k, false, true, 60), narrow);
      }
    }
  }
  // Крошечные графы, порог пачки 0 и 1, k у предела ядер, 16 вершин на поток у ядер k = 2.
  for (unsigned n : {1u, 2u, 31u, 33u}) {
    for (int k : {2, 3}) ComparePbils(cc::Graph::ErdosRenyi(n, 0.5, n), Pbils(k, true, true, 20), narrow);
  }
  for (double share : {0.0, 1.0}) {
    cc::PbilsParams params = Pbils(3, true, true);
    params.ls_batch_min = share;
    ComparePbils(cc::Graph::ErdosRenyi(1500, 0.3, 21), params, narrow);
  }
  ComparePbils(cc::Graph::ErdosRenyi(300, 0.3, 23), Pbils(60, true, true), narrow);
  const auto large = cc::Graph::ErdosRenyi(13000, 0.02, 25);
  for (bool batch : {false, true}) {
    ComparePbils(large, Pbils(2, true, batch, 0, 16, 3), {cc::PbilsParams::kLocalSearchAuto});
  }
  // Широкий путь на малом графе — только без правил спуска: у его ядер их нет, с правилами решатель отказывается.
  const auto small = cc::Graph::ErdosRenyi(1500, 0.3, 27);
  for (int k : {2, 3}) ComparePbils(small, Pbils(k, false, false), {cc::PbilsParams::kLocalSearchWide});
  cc::PbilsParams rules = Pbils(2, true, false);
  rules.ls_kernel = cc::PbilsParams::kLocalSearchWide;
  bool threw = false;
  try {
    cc::SolveGpu(small, rules);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Check(threw, "wide path rejects descent rules");
}

void TestInvalidInput() {
  auto rejected = [](const cc::Graph& graph, const cc::PbilsParams& params) {
    for (auto solve : {&cc::SolveNeighborhoodGpu, &cc::SolveNeighborhoodWithManyLocalSearchesGpu}) {
      bool threw = false;
      try {
        solve(graph, params);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      Check(threw, "invalid input rejected");
    }
  };
  cc::PbilsParams params;
  rejected(cc::Graph(), params);
  params.k = 3;
  rejected(cc::Graph(1), params);
  params.k = 2;
  params.population = 0;
  rejected(cc::Graph(1), params);
}

}  // namespace

int main() {
  try {
    TestInvalidInput();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      std::printf("SKIP: CUDA device unavailable; %d input checks, %d failures\n", g_checks, g_failures);
      return g_failures == 0 ? 77 : 1;
    }
    // Все графы до четырёх вершин: пустые и полные графы дают много равенств, n = 1 допускает пустой кластер.
    for (unsigned n = 1; n <= 4; ++n) {
      const unsigned pairs = n * (n - 1) / 2;
      for (unsigned mask = 0; mask < (1u << pairs); ++mask) {
        cc::Graph graph(n);
        unsigned bit = 0;
        for (unsigned v = 0; v < n; ++v) {
          for (unsigned u = v + 1; u < n; ++u, ++bit) {
            if ((mask >> bit) & 1u) graph.AddEdge(v, u);
          }
        }
        Compare(graph, 3, cc::PbilsParams::kLocalSearchAuto);
      }
    }
    // Границы слова и блока, неполный последний пакет, один слот и пакет больше графа; все ядра спуска.
    for (unsigned n : {31u, 32u, 33u, 127u, 129u, 257u}) {
      for (double density : {0.0, 0.2, 0.5, 1.0}) {
        const auto graph = cc::Graph::ErdosRenyi(n, density, 19 + n);
        for (int kernel : {cc::PbilsParams::kLocalSearchAuto, cc::PbilsParams::kLocalSearchGlobal,
                           cc::PbilsParams::kLocalSearchShared, cc::PbilsParams::kLocalSearchWide}) {
          Compare(graph, 17, kernel);
        }
        Compare(graph, 1, cc::PbilsParams::kLocalSearchAuto);
        Compare(graph, (int)n + 3, cc::PbilsParams::kLocalSearchAuto);
      }
    }
    TestPbilsTrajectories();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::printf("FAIL: %s\n", error.what());
    return 1;
  }
}
