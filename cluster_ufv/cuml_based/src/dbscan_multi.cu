/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Independent multi-parameter DBSCAN orchestration informed by cuML's
 * degree -> adjacency/CSR -> connected-components decomposition.
 */
#include "dbscan_multi.cuh"

#include "graph_backend_selection.cuh"
#include "internal.cuh"
#include "packed_levels.cuh"
#include "parameter_grid.cuh"
#include "streaming_graph.cuh"
#include "workspace.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbscan_multi {
namespace {

cudaDeviceProp validate_input(DeviceInput input, const RunOptions& options)
{
  if (input.data == nullptr) { throw std::invalid_argument("input.data must be a device pointer"); }
  if (input.n_rows < 1 || input.n_cols < 1) {
    throw std::invalid_argument("N and D must both be >= 1");
  }
  if (!std::isfinite(options.memory_fraction) || options.memory_fraction <= 0.0 ||
      options.memory_fraction > 1.0) {
    throw std::invalid_argument("memory_fraction must be in (0, 1]");
  }
  if (options.batch_rows < 0 || options.configuration_batch_size < 0) {
    throw std::invalid_argument("batch sizes cannot be negative");
  }

  cudaDeviceProp properties{};
  int device = 0;
  DBSCAN_CUDA_TRY(cudaGetDevice(&device));
  DBSCAN_CUDA_TRY(cudaGetDeviceProperties(&properties, device));
  if (options.threads < 1 || options.threads > properties.maxThreadsPerBlock) {
    throw std::invalid_argument("threads must be supported by the selected CUDA device");
  }
  return properties;
}

void compact_one_configuration(std::int32_t* labels, int n)
{
  std::unordered_map<std::int32_t, std::int32_t> compact;
  compact.reserve(static_cast<std::size_t>(n) / 4 + 1);
  std::int32_t next = 0;
  for (int point = 0; point < n; ++point) {
    const std::int32_t label = labels[point];
    if (label < 0) { continue; }
    auto [position, inserted] = compact.emplace(label, next);
    if (inserted) { ++next; }
    labels[point] = position->second;
  }
}

std::size_t as_budget(std::size_t free_bytes, double fraction)
{
  return static_cast<std::size_t>(static_cast<long double>(free_bytes) * fraction);
}

// cuBLAS owns device-side state that is not exposed through its public handle.
// Keep explicit headroom for that state instead of allowing the dot-product
// tile and the CSR to consume the complete user-selected workspace budget.
inline constexpr std::size_t kCublasLibraryReserveBytes =
  std::size_t{32} * 1024 * 1024;
inline constexpr int kGraphDensitySampleSide = 512;

struct GraphSelection {
  GraphBackend backend = GraphBackend::kStreaming;
  GraphSelectionReason reason =
    GraphSelectionReason::kAutoStreamingMemoryFallback;
  double density = 0.0;
  std::int64_t estimated_nnz = 0;
  std::uint64_t sampled_pairs = 0;
  std::uint64_t sampled_edges = 0;
  std::size_t estimated_packed_graph_bytes = 0;
  std::size_t estimated_csr_graph_bytes = 0;
  std::size_t estimated_packed_peak_bytes = 0;
  std::size_t estimated_csr_peak_bytes = 0;
  std::uint64_t estimated_packed_distance_evaluations = 0;
  std::uint64_t estimated_csr_distance_evaluations = 0;
  bool packed_fits = false;
  bool csr_fits = false;
};

struct GraphDensitySample {
  double density = 0.0;
  std::uint64_t sampled_pairs = 0;
  std::uint64_t sampled_edges = 0;
};

class GraphCapacityError : public std::runtime_error {
 public:
  explicit GraphCapacityError(const std::string& message)
    : std::runtime_error(message)
  {
  }
};

__global__ void sample_graph_density_kernel(const float* data,
                                            int n,
                                            int d,
                                            float max_eps_squared,
                                            int sample_side,
                                            unsigned long long* edge_count)
{
  const int sample_column =
    static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int sample_row =
    static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  bool is_edge = false;
  if (sample_row < sample_side && sample_column < sample_side &&
      sample_row < sample_column) {
    const int row =
      sample_side == 1
        ? 0
        : static_cast<int>(
            static_cast<std::int64_t>(sample_row) * (n - 1) /
            (sample_side - 1));
    const int column =
      sample_side == 1
        ? 0
        : static_cast<int>(
            static_cast<std::int64_t>(sample_column) * (n - 1) /
            (sample_side - 1));
    float distance_squared = 0.0f;
    const std::int64_t row_base =
      static_cast<std::int64_t>(row) * d;
    const std::int64_t column_base =
      static_cast<std::int64_t>(column) * d;
    for (int feature = 0; feature < d; ++feature) {
      const float delta =
        data[row_base + feature] - data[column_base + feature];
      distance_squared += delta * delta;
      if (distance_squared > max_eps_squared) { break; }
    }
    is_edge = distance_squared <= max_eps_squared;
  }

  const int edges_in_block = __syncthreads_count(is_edge);
  if (threadIdx.x == 0 && threadIdx.y == 0 && edges_in_block != 0) {
    atomicAdd(edge_count,
              static_cast<unsigned long long>(edges_in_block));
  }
}

GraphDensitySample estimate_graph_density(DeviceInput input,
                                          float max_eps_squared)
{
  if (input.n_rows <= 1) { return {}; }
  const int sample_side =
    std::min(input.n_rows, kGraphDensitySampleSide);
  DeviceBuffer<unsigned long long> device_edges(1);
  CudaStream stream;
  DBSCAN_CUDA_TRY(cudaMemsetAsync(
    device_edges.data(), 0, sizeof(unsigned long long), stream));
  constexpr int block_side = 16;
  const dim3 block{block_side, block_side, 1};
  const dim3 grid{
    static_cast<unsigned int>(
      (sample_side + block_side - 1) / block_side),
    static_cast<unsigned int>(
      (sample_side + block_side - 1) / block_side),
    1};
  sample_graph_density_kernel<<<grid, block, 0, stream>>>(
    input.data,
    input.n_rows,
    input.n_cols,
    max_eps_squared,
    sample_side,
    device_edges.data());
  DBSCAN_CUDA_TRY(cudaGetLastError());
  unsigned long long sampled_edges = 0;
  DBSCAN_CUDA_TRY(cudaMemcpyAsync(&sampled_edges,
                                  device_edges.data(),
                                  sizeof(sampled_edges),
                                  cudaMemcpyDeviceToHost,
                                  stream));
  DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
  const std::uint64_t sampled_pairs =
    static_cast<std::uint64_t>(sample_side) * (sample_side - 1) / 2;
  const double density =
    sampled_pairs == 0
      ? 0.0
      : static_cast<double>(sampled_edges) /
          static_cast<double>(sampled_pairs);
  return GraphDensitySample{density,
                            sampled_pairs,
                            static_cast<std::uint64_t>(sampled_edges)};
}

bool graph_cap_allows(std::size_t graph_bytes, const RunOptions& options)
{
  if (options.max_graph_mib <= 0.0) { return true; }
  const long double graph_mib =
    static_cast<long double>(graph_bytes) / (1024.0L * 1024.0L);
  return graph_mib <= options.max_graph_mib;
}

GraphSelection select_graph_backend_auto(DeviceInput input,
                                         const ParameterGrid& grid,
                                         int n_minpts,
                                         const RunOptions& options)
{
  const int n = input.n_rows;
  const int d = input.n_cols;
  const int n_eps = static_cast<int>(grid.eps.size());
  const std::int64_t groups =
    static_cast<std::int64_t>(n_eps) * n_minpts;
  const GraphDensitySample sample =
    estimate_graph_density(input, grid.eps_squared.back());
  const double density = sample.density;
  // The CSR omits self-edges. Counts still include the point itself, but only
  // off-diagonal directed edges consume graph storage.
  const long double estimated_directed =
    static_cast<long double>(density) * n * (n - 1);
  const std::int64_t estimated_nnz = static_cast<std::int64_t>(
    std::min<long double>(
      std::ceil(estimated_directed),
      static_cast<long double>(std::numeric_limits<std::int64_t>::max())));

  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  DBSCAN_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  (void)total_bytes;
  const std::size_t budget = as_budget(free_bytes, options.memory_fraction);
  const std::size_t count_items =
    checked_elements(static_cast<std::size_t>(n_eps),
                     static_cast<std::size_t>(n));
  const std::size_t parameter_bytes =
    checked_sum({
      checked_bytes(static_cast<std::size_t>(n_eps), sizeof(float)),
      checked_bytes(static_cast<std::size_t>(n_minpts), sizeof(int))});
  const std::size_t count_bytes =
    checked_bytes(count_items, sizeof(int));
  const std::size_t core_bytes =
    checked_bytes(
      count_items,
      parameter_index_width(choose_core_limit_storage(n_minpts)));
  const std::size_t one_config_bytes =
    checked_bytes(static_cast<std::size_t>(n),
                  sizeof(int) + sizeof(std::uint8_t));
  const std::size_t requested_configurations =
    options.configuration_batch_size > 0
      ? static_cast<std::size_t>(std::min<std::int64_t>(
          options.configuration_batch_size, groups))
      : 1;
  const std::size_t requested_config_bytes =
    checked_elements(requested_configurations, one_config_bytes);
  const bool packed_may_use_cublas =
    options.distance_backend == DistanceBackend::kAuto ||
    options.distance_backend == DistanceBackend::kCublas;
  const bool csr_uses_cublas =
    options.distance_backend == DistanceBackend::kCublas ||
    (options.distance_backend == DistanceBackend::kAuto &&
     n >= 128 && d >= 128);

  const std::size_t pairs =
    checked_elements(static_cast<std::size_t>(n),
                     static_cast<std::size_t>(n - 1)) /
    2;
  const std::size_t packed_bytes =
    checked_bytes(
      pairs,
      parameter_index_width(choose_pair_level_storage(n_eps)));
  const int minimum_pair_side =
    options.batch_rows > 0
      ? std::min(options.batch_rows, n)
      : std::min(n, 512);
  const std::size_t minimum_pair_cells =
    checked_elements(static_cast<std::size_t>(minimum_pair_side),
                     static_cast<std::size_t>(minimum_pair_side));
  const std::size_t packed_tile_bytes =
    checked_bytes(
      minimum_pair_cells,
      sizeof(int) + (packed_may_use_cublas ? sizeof(float) : 0));
  const std::size_t packed_cublas_bytes =
    packed_may_use_cublas
      ? checked_sum({
          checked_bytes(static_cast<std::size_t>(n), sizeof(float)),
          kCublasLibraryReserveBytes})
      : 0;
  const std::size_t packed_count_peak =
    checked_sum({packed_bytes,
                 parameter_bytes,
                 count_bytes,
                 core_bytes,
                 packed_cublas_bytes,
                 packed_tile_bytes});
  const std::size_t packed_state_peak =
    checked_sum({packed_bytes,
                 core_bytes,
                 requested_config_bytes,
                 packed_may_use_cublas
                   ? kCublasLibraryReserveBytes
                   : 0});
  const std::size_t packed_peak =
    std::max(packed_count_peak, packed_state_peak);
  const bool packed_fits =
    packed_peak <= budget &&
    graph_cap_allows(packed_bytes, options);

  bool csr_fits = false;
  std::size_t csr_bytes = 0;
  std::size_t csr_peak = 0;
  if (estimated_nnz <= std::numeric_limits<int>::max()) {
    const std::size_t nnz = static_cast<std::size_t>(estimated_nnz);
    csr_bytes = checked_sum({
      checked_bytes(static_cast<std::size_t>(n) + 1, sizeof(int)),
      checked_bytes(nnz, sizeof(int)),
      n_eps == 1
        ? 0
        : checked_bytes(
            nnz,
            parameter_index_width(choose_edge_level_storage(n_eps)))});
    // CUB scan scratch is implementation-dependent. Four int32 words per row
    // is a deliberately conservative sizing estimate; the exact planner
    // remains authoritative inside the CSR implementation.
    const std::size_t scan_scratch_estimate =
      checked_bytes(static_cast<std::size_t>(n), sizeof(int) * 4);
    const std::size_t csr_distance_bytes =
      csr_uses_cublas
        ? checked_bytes(static_cast<std::size_t>(n), sizeof(float) * 3)
        : 0;
    const std::size_t csr_common_phase_bytes =
      checked_sum({parameter_bytes,
                   count_bytes,
                   sizeof(unsigned long long),
                   scan_scratch_estimate,
                   csr_uses_cublas ? kCublasLibraryReserveBytes : 0});
    const std::size_t csr_construction_peak =
      checked_sum({csr_bytes,
                   csr_common_phase_bytes,
                   std::max(core_bytes, csr_distance_bytes)});
    const std::size_t csr_state_peak =
      checked_sum({csr_bytes,
                   core_bytes,
                   requested_config_bytes,
                   csr_uses_cublas
                     ? kCublasLibraryReserveBytes
                     : 0});
    csr_peak = std::max(csr_construction_peak, csr_state_peak);
    csr_fits =
      csr_peak <= budget &&
      graph_cap_allows(csr_bytes, options);
  }

  const std::uint64_t packed_distance_evaluations =
    static_cast<std::uint64_t>(pairs);
  const bool csr_fixed_eps_triangular =
    n_eps == 1 && !csr_uses_cublas &&
    (options.distance_backend == DistanceBackend::kDirect ||
     (options.distance_backend == DistanceBackend::kAuto && d < 32));
  const std::size_t csr_fixed_eps_bitset_bytes =
    csr_fixed_eps_triangular
      ? checked_bytes((pairs + 31) / 32, sizeof(std::uint32_t))
      : 0;
  const bool csr_fixed_eps_bitset_fits =
    csr_fixed_eps_bitset_bytes != 0 &&
    graph_cap_allows(csr_fixed_eps_bitset_bytes, options) &&
    csr_peak <= budget &&
    csr_fixed_eps_bitset_bytes <= budget - csr_peak;
  const std::uint64_t csr_distance_evaluations =
    csr_fixed_eps_triangular
      ? (csr_fixed_eps_bitset_fits
           ? static_cast<std::uint64_t>(pairs)
           : std::uint64_t{2} * static_cast<std::uint64_t>(pairs))
      : std::uint64_t{2} * static_cast<std::uint64_t>(n) *
          static_cast<std::uint64_t>(n);
  const detail::GraphSelectionPolicyDecision decision =
    detail::choose_graph_backend_from_estimates({
      n,
      d,
      n_eps,
      n_minpts,
      density,
      packed_fits,
      csr_fits,
      budget,
      packed_peak,
      packed_distance_evaluations,
      csr_distance_evaluations});
  return GraphSelection{decision.backend,
                        decision.reason,
                        density,
                        estimated_nnz,
                        sample.sampled_pairs,
                        sample.sampled_edges,
                        packed_bytes,
                        csr_bytes,
                        packed_peak,
                        csr_peak,
                        packed_distance_evaluations,
                        csr_distance_evaluations,
                        packed_fits,
                        csr_fits};
}

int choose_cublas_tile_rows(int requested_rows,
                            int n,
                            std::size_t non_tile_bytes,
                            std::size_t workspace_budget)
{
  if (requested_rows < 1 || n < 1) {
    throw std::invalid_argument(
      "requested cuBLAS tile dimensions must be positive");
  }
  const std::size_t bytes_per_row =
    checked_bytes(static_cast<std::size_t>(n), sizeof(float));
  const std::size_t minimum_required =
    checked_sum({non_tile_bytes, kCublasLibraryReserveBytes, bytes_per_row});
  if (minimum_required > workspace_budget) {
    throw GraphCapacityError(
      "the configured memory budget cannot hold one cuBLAS dot-product row "
      "and the reserved cuBLAS library workspace");
  }
  const std::size_t available_for_tile =
    workspace_budget - non_tile_bytes - kCublasLibraryReserveBytes;
  const std::size_t rows_that_fit = available_for_tile / bytes_per_row;
  return static_cast<int>(
    std::min<std::size_t>(static_cast<std::size_t>(requested_rows),
                          rows_that_fit));
}

DistanceBackend resolve_distance_backend(DistanceBackend requested,
                                         int n,
                                         int d,
                                         int batch_rows,
                                         const cudaDeviceProp& properties)
{
  constexpr std::size_t tiled_shared_bytes =
    static_cast<std::size_t>(
      detail::kTiledDistanceRows * detail::kTiledDistanceFeatureTile +
      detail::kTiledDistanceFeatureTile *
        (detail::kTiledDistanceColumns + 1)) *
    sizeof(float);
  const bool tiled_supported =
    properties.warpSize == 32 &&
    properties.maxThreadsPerBlock >=
      detail::kTiledDistanceRows * properties.warpSize &&
    static_cast<std::size_t>(properties.sharedMemPerBlock) >=
      tiled_shared_bytes;

  switch (requested) {
    case DistanceBackend::kDirect: return DistanceBackend::kDirect;
    case DistanceBackend::kTiled:
      if (!tiled_supported) {
        throw std::invalid_argument(
          "the selected CUDA device cannot launch the tiled distance backend");
      }
      return DistanceBackend::kTiled;
    case DistanceBackend::kCublas:
      return DistanceBackend::kCublas;
    case DistanceBackend::kAuto:
      // Pedantic FP32 GEMM becomes attractive once both operands are large
      // enough to amortize handle/GEMM setup. This conservative policy is a
      // fallback until an input/device-specific calibration cache is present.
      if (n >= 128 && d >= 128) { return DistanceBackend::kCublas; }
      // Tiling amortizes its barriers once there are enough rows to expose
      // parallel blocks and enough features to reuse each shared-memory load.
      return tiled_supported && n >= 64 && d >= 32 &&
             batch_rows >= detail::kTiledDistanceRows
               ? DistanceBackend::kTiled
               : DistanceBackend::kDirect;
  }
  throw std::invalid_argument("unknown distance backend");
}

void require_graph_budget(std::size_t graph_bytes,
                          std::size_t fixed_phase_bytes,
                          std::size_t workspace_budget,
                          const RunOptions& options)
{
  const long double graph_mib =
    static_cast<long double>(graph_bytes) / (1024.0L * 1024.0L);
  if (options.max_graph_mib > 0.0 && graph_mib > options.max_graph_mib) {
    throw GraphCapacityError(
      "max-eps CSR requires " +
      std::to_string(static_cast<double>(graph_mib)) +
      " MiB, exceeding --max-graph-mbytes=" +
      std::to_string(options.max_graph_mib));
  }
  if (fixed_phase_bytes > workspace_budget ||
      graph_bytes > workspace_budget - fixed_phase_bytes) {
    throw GraphCapacityError(
      "insufficient device memory for max-eps CSR and graph-construction workspace");
  }
}

} // namespace

RunResult run_dbscan_grid_csr(DeviceInput input,
                              const float* eps_values,
                              int n_eps,
                              const int* minpts_values,
                              int n_minpts,
                              const RunOptions& options)
{
  const cudaDeviceProp device_properties = validate_input(input, options);
  const ParameterGrid grid =
    ParameterGrid::make(eps_values, n_eps, minpts_values, n_minpts);
  const int n      = input.n_rows;
  const int d      = input.n_cols;
  const int groups = n_eps * n_minpts;
  const std::size_t count_items =
    checked_elements(static_cast<std::size_t>(n_eps), static_cast<std::size_t>(n));
  const std::size_t group_items =
    checked_elements(static_cast<std::size_t>(groups), static_cast<std::size_t>(n));

  RunResult result;
  result.n_rows   = n;
  result.n_cols   = d;
  result.n_eps    = n_eps;
  result.n_minpts = n_minpts;
  result.labels.resize(group_items);
  result.core_mask.resize(group_items);
  result.neighbor_counts.resize(count_items);
  result.workspace.edge_level_storage = choose_edge_level_storage(n_eps);
  result.workspace.core_limit_storage = choose_core_limit_storage(n_minpts);
  result.workspace.graph_backend = GraphBackend::kCsr;
  const bool fixed_eps = n_eps == 1;
  result.workspace.edge_levels_materialized = !fixed_eps;
  const std::size_t core_limit_bytes =
    checked_bytes(count_items,
                  parameter_index_width(result.workspace.core_limit_storage));
  result.workspace.batch_rows =
    options.batch_rows > 0 ? std::min(options.batch_rows, n) : std::min(n, 8192);
  result.workspace.distance_backend =
    resolve_distance_backend(
      options.distance_backend,
      n,
      d,
      result.workspace.batch_rows,
      device_properties);
  if (result.workspace.distance_backend == DistanceBackend::kTiled) {
    result.workspace.distance_tile_rows = detail::kTiledDistanceRows;
    result.workspace.distance_tile_columns = detail::kTiledDistanceColumns;
    result.workspace.distance_feature_tile = detail::kTiledDistanceFeatureTile;
  } else if (result.workspace.distance_backend == DistanceBackend::kCublas) {
    result.workspace.distance_tile_rows =
      std::min({n,
                result.workspace.batch_rows,
                detail::kCublasDistanceMaxRows});
    result.workspace.distance_tile_columns = n;
    result.workspace.distance_feature_tile = d;
  }
  std::size_t initial_free_bytes = 0;
  std::size_t device_total_bytes = 0;
  DBSCAN_CUDA_TRY(cudaMemGetInfo(&initial_free_bytes, &device_total_bytes));
  const std::size_t workspace_budget =
    as_budget(initial_free_bytes, options.memory_fraction);
  result.workspace.memory_budget_bytes = workspace_budget;

  CudaStream stream;
  DeviceBuffer<float> device_eps(n_eps);
  DeviceBuffer<int> device_minpts(n_minpts);
  DeviceBuffer<int> counts(count_items);
  DeviceBuffer<int> row_offsets(static_cast<std::size_t>(n) + 1);
  const bool use_cublas =
    result.workspace.distance_backend == DistanceBackend::kCublas;
  const bool fixed_eps_triangular =
    fixed_eps && result.workspace.distance_backend == DistanceBackend::kDirect;
  const bool needs_nnz_overflow_check =
    static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(n - 1) >
    static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  const bool needs_build_status =
    fixed_eps_triangular ||
    result.workspace.distance_backend == DistanceBackend::kTiled || use_cublas;
  DeviceBuffer<unsigned long long> device_status(
    needs_nnz_overflow_check || needs_build_status ? 1 : 0);
  DeviceBuffer<int> csr_write_positions(
    fixed_eps_triangular || use_cublas ? static_cast<std::size_t>(n) : 0);
  DeviceBuffer<float> cublas_squared_norms(
    use_cublas ? static_cast<std::size_t>(n) : 0);
  DeviceBuffer<float> cublas_dot_products;

  DBSCAN_CUDA_TRY(cudaMemcpyAsync(device_eps.data(),
                                  grid.eps_squared.data(),
                                  checked_bytes(static_cast<std::size_t>(n_eps), sizeof(float)),
                                  cudaMemcpyHostToDevice,
                                  stream));
  DBSCAN_CUDA_TRY(cudaMemcpyAsync(device_minpts.data(),
                                  grid.minpts.data(),
                                  checked_bytes(static_cast<std::size_t>(n_minpts), sizeof(int)),
                                  cudaMemcpyHostToDevice,
                                  stream));

  const int* max_eps_counts =
    counts.data() + static_cast<std::size_t>(n_eps - 1) * n;
  const std::size_t scan_bytes =
    detail::scan_temp_storage_bytes_excluding_self(
      max_eps_counts, row_offsets.data(), n, stream);
  DeviceBuffer<std::uint8_t> scan_temporary(scan_bytes);
  DeviceBuffer<std::uint32_t> fixed_eps_pair_bits;
  const std::size_t candidate_bitset_bytes =
    fixed_eps_triangular ? detail::fixed_eps_pair_bitset_bytes(n) : 0;
  if (candidate_bitset_bytes != 0 &&
      graph_cap_allows(candidate_bitset_bytes, options)) {
    const std::size_t base_without_bitset =
      checked_sum({device_eps.bytes(),
                   device_minpts.bytes(),
                   counts.bytes(),
                   row_offsets.bytes(),
                   device_status.bytes(),
                   csr_write_positions.bytes(),
                   scan_temporary.bytes()});
    if (base_without_bitset <= workspace_budget &&
        candidate_bitset_bytes <= workspace_budget - base_without_bitset) {
      fixed_eps_pair_bits.allocate(
        candidate_bitset_bytes / sizeof(std::uint32_t));
    }
  }
  result.workspace.fixed_eps_triangular = fixed_eps_triangular;
  if (use_cublas) {
    const std::size_t non_tile_bytes =
      checked_sum({device_eps.bytes(),
                   device_minpts.bytes(),
                   counts.bytes(),
                   row_offsets.bytes(),
                   device_status.bytes(),
                   scan_temporary.bytes(),
                   cublas_squared_norms.bytes(),
                   csr_write_positions.bytes()});
    result.workspace.distance_tile_rows =
      choose_cublas_tile_rows(result.workspace.distance_tile_rows,
                              n,
                              non_tile_bytes,
                              workspace_budget);
    const std::size_t cublas_dot_items =
      checked_elements(
        static_cast<std::size_t>(result.workspace.distance_tile_rows),
        static_cast<std::size_t>(n));
    cublas_dot_products.allocate(cublas_dot_items);
  }
  result.workspace.distance_workspace_bytes =
    checked_sum({cublas_squared_norms.bytes(),
                 cublas_dot_products.bytes(),
                 (fixed_eps_triangular || use_cublas)
                   ? csr_write_positions.bytes()
                   : 0});
  const std::size_t neighborhood_peak_bytes =
    checked_sum({device_eps.bytes(),
                 device_minpts.bytes(),
                 counts.bytes(),
                 row_offsets.bytes(),
                 device_status.bytes(),
                 fixed_eps_pair_bits.bytes(),
                 scan_temporary.bytes(),
                 result.workspace.distance_workspace_bytes,
                 use_cublas ? kCublasLibraryReserveBytes : 0});

  float count_and_sum_ms = measure_gpu(stream, [&] {
    switch (result.workspace.distance_backend) {
      case DistanceBackend::kDirect:
        if (fixed_eps_triangular) {
          detail::launch_count_neighbors_fixed_eps_triangular_direct(
            input.data,
            n,
            d,
            grid.eps_squared.front(),
            counts.data(),
            fixed_eps_pair_bits.data(),
            fixed_eps_pair_bits.size(),
            options.threads,
            stream);
        } else {
          detail::launch_count_neighbors_direct(input.data,
                                                n,
                                                d,
                                                device_eps.data(),
                                                n_eps,
                                                counts.data(),
                                                result.workspace.batch_rows,
                                                options.threads,
                                                stream);
        }
        break;
      case DistanceBackend::kTiled:
        detail::launch_count_neighbors_tiled(input.data,
                                             n,
                                             d,
                                             device_eps.data(),
                                             n_eps,
                                             counts.data(),
                                             result.workspace.batch_rows,
                                             options.threads,
                                             stream);
        break;
      case DistanceBackend::kCublas:
        detail::launch_compute_squared_norms_cublas(input.data,
                                                    n,
                                                    d,
                                                    cublas_squared_norms.data(),
                                                    options.threads,
                                                    stream);
        detail::launch_count_neighbors_cublas(
          input.data,
          n,
          d,
          cublas_squared_norms.data(),
          device_eps.data(),
          n_eps,
          counts.data(),
          result.workspace.distance_tile_rows,
          options.threads,
          cublas_dot_products.data(),
          cublas_dot_products.size(),
          stream);
        break;
      case DistanceBackend::kAuto:
        throw std::logic_error("auto distance backend was not resolved");
    }
    if (needs_nnz_overflow_check) {
      detail::launch_sum_degrees(
        max_eps_counts, n, device_status.data(), options.threads, stream);
    }
  });

  unsigned long long exact_stored_nnz = 0;
  if (needs_nnz_overflow_check) {
    unsigned long long inclusive_nnz = 0;
    DBSCAN_CUDA_TRY(cudaMemcpyAsync(&inclusive_nnz,
                                    device_status.data(),
                                    sizeof(inclusive_nnz),
                                    cudaMemcpyDeviceToHost,
                                    stream));
    DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
    if (inclusive_nnz < static_cast<unsigned long long>(n)) {
      throw std::runtime_error("neighbor counts omitted the DBSCAN self-neighbor");
    }
    exact_stored_nnz = inclusive_nnz - static_cast<unsigned long long>(n);
    if (exact_stored_nnz >
        static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
      throw GraphCapacityError(
        "max-eps graph has more than INT_MAX stored directed edges; "
        "int32 CSR is unsupported");
    }
  }

  const float scan_ms = measure_gpu(stream, [&] {
    detail::inclusive_scan_degrees_excluding_self(max_eps_counts,
                                                  row_offsets.data(),
                                                  n,
                                                  scan_temporary.data(),
                                                  scan_bytes,
                                                  stream);
  });

  int nnz = 0;
  DBSCAN_CUDA_TRY(cudaMemcpyAsync(&nnz,
                                  row_offsets.data() + n,
                                  sizeof(nnz),
                                  cudaMemcpyDeviceToHost,
                                  stream));
  DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
  if (nnz < 0 ||
      (needs_nnz_overflow_check &&
       static_cast<unsigned long long>(nnz) != exact_stored_nnz)) {
    throw GraphCapacityError(
      "max-eps graph overflowed int32 CSR row offsets");
  }
  result.workspace.nnz = nnz;

  const std::size_t edge_level_bytes =
    fixed_eps
      ? 0
      : checked_bytes(static_cast<std::size_t>(nnz),
                      parameter_index_width(result.workspace.edge_level_storage));
  const std::size_t graph_bytes =
    checked_sum({checked_bytes(static_cast<std::size_t>(n) + 1, sizeof(int)),
                 checked_bytes(static_cast<std::size_t>(nnz), sizeof(int)),
                 edge_level_bytes});
  if (use_cublas) {
    // The count pass can use all remaining memory for its GEMM tile because
    // the CSR does not exist yet. Once nnz is exact, shrink the same buffer
    // only when necessary so adjacency construction leaves room for the
    // graph. This avoids rejecting a valid CSR merely because count chose a
    // larger transient tile.
    const std::size_t adjacency_non_tile_bytes =
      checked_sum({graph_bytes,
                   device_eps.bytes(),
                   device_minpts.bytes(),
                   counts.bytes(),
                   device_status.bytes(),
                   scan_temporary.bytes(),
                   cublas_squared_norms.bytes(),
                   csr_write_positions.bytes()});
    const int adjacency_tile_rows =
      choose_cublas_tile_rows(result.workspace.distance_tile_rows,
                              n,
                              adjacency_non_tile_bytes,
                              workspace_budget);
    if (adjacency_tile_rows < result.workspace.distance_tile_rows) {
      result.workspace.distance_tile_rows = adjacency_tile_rows;
      cublas_dot_products.allocate(
        checked_elements(static_cast<std::size_t>(adjacency_tile_rows),
                         static_cast<std::size_t>(n)));
      result.workspace.distance_workspace_bytes =
        checked_sum({cublas_squared_norms.bytes(),
                     cublas_dot_products.bytes(),
                     csr_write_positions.bytes()});
    }
  }
  // After path flattening, parent roots are already the final labels for core
  // points. Border assignment only overwrites non-core slots, so the parent
  // allocation can safely serve as the output-label allocation too.
  const std::size_t minimum_config_bytes =
    checked_bytes(static_cast<std::size_t>(n), sizeof(int) + sizeof(std::uint8_t));
  const auto graph_phase_bytes = [&] {
    return checked_sum({device_eps.bytes(),
                        device_minpts.bytes(),
                        counts.bytes(),
                        device_status.bytes(),
                        scan_temporary.bytes(),
                        use_cublas ? kCublasLibraryReserveBytes : 0,
                        std::max(core_limit_bytes,
                                 checked_sum({
                                   result.workspace.distance_workspace_bytes,
                                   fixed_eps_pair_bits.bytes()}))});
  };
  std::size_t fixed_phase_bytes = graph_phase_bytes();
  if (fixed_eps_pair_bits &&
      (fixed_phase_bytes > workspace_budget ||
       graph_bytes > workspace_budget - fixed_phase_bytes)) {
    // The count pass can still use a bitset opportunistically. If the exact
    // CSR leaves no room to retain it through build, release it and fall back
    // to a second triangular distance pass without rejecting a valid graph.
    fixed_eps_pair_bits.release();
    fixed_phase_bytes = graph_phase_bytes();
  }
  result.workspace.fixed_eps_bitset = static_cast<bool>(fixed_eps_pair_bits);
  result.workspace.fixed_eps_bitset_bytes = fixed_eps_pair_bits.bytes();
  require_graph_budget(graph_bytes,
                       fixed_phase_bytes,
                       workspace_budget,
                       options);

  DeviceBuffer<int> column_indices(nnz);
  DeviceBuffer<std::uint8_t> edge_levels(edge_level_bytes);
  const float adjacency_ms = measure_gpu(stream, [&] {
    switch (result.workspace.distance_backend) {
      case DistanceBackend::kDirect:
        if (fixed_eps_triangular) {
          detail::launch_build_adjacency_fixed_eps_triangular_direct(
            input.data,
            n,
            d,
            grid.eps_squared.front(),
            fixed_eps_pair_bits.data(),
            fixed_eps_pair_bits.size(),
            row_offsets.data(),
            column_indices.data(),
            csr_write_positions.data(),
            device_status.data(),
            options.threads,
            stream);
        } else {
          detail::launch_build_adjacency_direct(
            input.data,
            n,
            d,
            device_eps.data(),
            n_eps,
            row_offsets.data(),
            column_indices.data(),
            edge_levels.data(),
            result.workspace.edge_level_storage,
            result.workspace.batch_rows,
            options.threads,
            stream);
        }
        break;
      case DistanceBackend::kTiled:
        detail::launch_build_adjacency_tiled(
          input.data,
          n,
          d,
          device_eps.data(),
          n_eps,
          row_offsets.data(),
          column_indices.data(),
          edge_levels.data(),
          result.workspace.edge_level_storage,
          result.workspace.batch_rows,
          device_status.data(),
          stream);
        break;
      case DistanceBackend::kCublas:
        detail::launch_build_adjacency_cublas(
          input.data,
          n,
          d,
          cublas_squared_norms.data(),
          device_eps.data(),
          n_eps,
          row_offsets.data(),
          column_indices.data(),
          edge_levels.data(),
          result.workspace.edge_level_storage,
          result.workspace.distance_tile_rows,
          options.threads,
          cublas_dot_products.data(),
          cublas_dot_products.size(),
          csr_write_positions.data(),
          device_status.data(),
          stream);
        break;
      case DistanceBackend::kAuto:
        throw std::logic_error("auto distance backend was not resolved");
    }
  });
  if (needs_build_status) {
    unsigned long long build_error = 0;
    DBSCAN_CUDA_TRY(cudaMemcpyAsync(&build_error,
                                    device_status.data(),
                                    sizeof(build_error),
                                    cudaMemcpyDeviceToHost,
                                    stream));
    DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
    if (build_error != 0) {
      throw std::runtime_error(
        std::string{distance_backend_name(result.workspace.distance_backend)} +
        " neighborhood count/build mismatch while constructing CSR");
    }
  }
  fixed_eps_pair_bits.release();
  csr_write_positions.release();
  cublas_dot_products.release();
  cublas_squared_norms.release();
  result.timings.csr_count_and_sum_ms = count_and_sum_ms;
  result.timings.csr_scan_ms = scan_ms;
  result.timings.csr_adjacency_build_ms = adjacency_ms;
  result.timings.neighborhood_ms = count_and_sum_ms + scan_ms + adjacency_ms;

  DeviceBuffer<std::uint8_t> core_limits(core_limit_bytes);
  result.timings.core_marking_ms = measure_gpu(stream, [&] {
    detail::launch_compute_core_limits(counts.data(),
                                       n,
                                       n_eps,
                                       device_minpts.data(),
                                       n_minpts,
                                       core_limits.data(),
                                       result.workspace.core_limit_storage,
                                       options.threads,
                                       stream);
  });

  for (int sorted_eps = 0; sorted_eps < n_eps; ++sorted_eps) {
    const int original_eps = grid.eps_sorted_to_original[sorted_eps];
    DBSCAN_CUDA_TRY(cudaMemcpyAsync(
      result.neighbor_counts.data() + static_cast<std::size_t>(original_eps) * n,
      counts.data() + static_cast<std::size_t>(sorted_eps) * n,
      checked_bytes(static_cast<std::size_t>(n), sizeof(int)),
      cudaMemcpyDeviceToHost,
      stream));
  }
  DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));

  // These buffers are not needed by connected components or border
  // assignment. Releasing them before configuration batching keeps the
  // single memory budget valid and increases the number of configurations
  // that can share one batch.
  device_eps.release();
  device_minpts.release();
  counts.release();
  device_status.release();
  scan_temporary.release();

  const std::size_t bytes_per_configuration = minimum_config_bytes;
  const std::size_t live_graph_and_core =
    checked_sum({graph_bytes,
                 core_limits.bytes(),
                 use_cublas ? kCublasLibraryReserveBytes : 0});
  if (live_graph_and_core > workspace_budget ||
      bytes_per_configuration > workspace_budget - live_graph_and_core) {
    throw GraphCapacityError(
      "the configured memory budget cannot hold one configuration batch");
  }
  const std::size_t configuration_budget =
    workspace_budget - live_graph_and_core;
  int config_batch_size = options.configuration_batch_size;
  if (config_batch_size == 0) {
    const std::size_t possible =
      configuration_budget / bytes_per_configuration;
    config_batch_size =
      static_cast<int>(std::min<std::size_t>(groups, std::max<std::size_t>(1, possible)));
  } else {
    config_batch_size = std::min(config_batch_size, groups);
    const std::size_t requested =
      checked_elements(static_cast<std::size_t>(config_batch_size), bytes_per_configuration);
    if (requested > configuration_budget) {
      throw GraphCapacityError(
        "requested configuration batch does not fit the memory budget");
    }
  }
  result.workspace.configuration_batch_size = config_batch_size;

  const std::size_t batch_items =
    checked_elements(static_cast<std::size_t>(config_batch_size), static_cast<std::size_t>(n));
  DeviceBuffer<int> parents(batch_items);
  DeviceBuffer<std::uint8_t> batch_core_mask(batch_items);

  for (int group_offset = 0; group_offset < groups;) {
    const int batch_groups = std::min(config_batch_size, groups - group_offset);
    result.timings.graph_or_union_ms += measure_gpu(stream, [&] {
      detail::launch_initialize_parents(
        parents.data(), batch_groups, n, options.threads, stream);
      detail::launch_connect_components(row_offsets.data(),
                                        column_indices.data(),
                                        edge_levels.data(),
                                        result.workspace.edge_level_storage,
                                        core_limits.data(),
                                        result.workspace.core_limit_storage,
                                        parents.data(),
                                        n,
                                        n_eps,
                                        n_minpts,
                                        group_offset,
                                        batch_groups,
                                        options.threads,
                                        stream);
      detail::launch_flatten_parents(
        parents.data(), batch_groups, n, options.threads, stream);
    });

    result.timings.border_assignment_ms += measure_gpu(stream, [&] {
      detail::launch_assign_borders(row_offsets.data(),
                                    column_indices.data(),
                                    edge_levels.data(),
                                    result.workspace.edge_level_storage,
                                    core_limits.data(),
                                    result.workspace.core_limit_storage,
                                    parents.data(),
                                    parents.data(),
                                    batch_core_mask.data(),
                                    n,
                                    n_eps,
                                    n_minpts,
                                    group_offset,
                                    batch_groups,
                                    options.threads,
                                    stream);
    });

    for (int local_group = 0; local_group < batch_groups; ++local_group) {
      const int sorted_group   = group_offset + local_group;
      const int sorted_eps     = sorted_group / n_minpts;
      const int sorted_minpts  = sorted_group - sorted_eps * n_minpts;
      const int original_eps   = grid.eps_sorted_to_original[sorted_eps];
      const int original_minpts = grid.minpts_sorted_to_original[sorted_minpts];
      const int original_group = original_eps * n_minpts + original_minpts;
      DBSCAN_CUDA_TRY(cudaMemcpyAsync(
        result.labels.data() + static_cast<std::size_t>(original_group) * n,
        parents.data() + static_cast<std::size_t>(local_group) * n,
        checked_bytes(static_cast<std::size_t>(n), sizeof(int)),
        cudaMemcpyDeviceToHost,
        stream));
      DBSCAN_CUDA_TRY(cudaMemcpyAsync(
        result.core_mask.data() + static_cast<std::size_t>(original_group) * n,
        batch_core_mask.data() + static_cast<std::size_t>(local_group) * n,
        checked_bytes(static_cast<std::size_t>(n), sizeof(std::uint8_t)),
        cudaMemcpyDeviceToHost,
        stream));
    }
    DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
    group_offset += batch_groups;
  }

  if (options.compact_labels) {
    for (int group = 0; group < groups; ++group) {
      compact_one_configuration(
        result.labels.data() + static_cast<std::size_t>(group) * n, n);
    }
  }

  result.timings.total_ms = result.timings.neighborhood_ms +
                            result.timings.core_marking_ms +
                            result.timings.graph_or_union_ms +
                            result.timings.border_assignment_ms;
  result.workspace.fixed_bytes = fixed_phase_bytes;
  result.workspace.graph_bytes = graph_bytes;
  result.workspace.config_batch_bytes =
    parents.bytes() + batch_core_mask.bytes();
  const std::size_t graph_construction_peak =
    checked_sum({result.workspace.fixed_bytes, result.workspace.graph_bytes});
  const std::size_t configuration_peak =
    checked_sum({result.workspace.graph_bytes,
                 core_limits.bytes(),
                 result.workspace.config_batch_bytes,
                 use_cublas ? kCublasLibraryReserveBytes : 0});
  result.workspace.peak_bytes =
    std::max({neighborhood_peak_bytes,
              graph_construction_peak,
              configuration_peak});
  return result;
}

RunResult run_dbscan_grid(DeviceInput input,
                          const float* eps_values,
                          int n_eps,
                          const int* minpts_values,
                          int n_minpts,
                          const RunOptions& options)
{
  GraphBackend selected = options.graph_backend;
  GraphSelection selection;
  if (selected == GraphBackend::kAuto) {
    (void)validate_input(input, options);
    const ParameterGrid grid =
      ParameterGrid::make(eps_values, n_eps, minpts_values, n_minpts);
    selection =
      select_graph_backend_auto(input, grid, n_minpts, options);
    selected = selection.backend;
  }

  RunResult result;
  switch (selected) {
    case GraphBackend::kStreaming: {
      RunOptions streaming_options = options;
      streaming_options.graph_backend = GraphBackend::kStreaming;
      result = detail::run_dbscan_grid_streaming(input,
                                                 eps_values,
                                                 n_eps,
                                                 minpts_values,
                                                 n_minpts,
                                                 streaming_options);
      break;
    }
    case GraphBackend::kCsr:
      try {
        result = run_dbscan_grid_csr(input,
                                     eps_values,
                                     n_eps,
                                     minpts_values,
                                     n_minpts,
                                     options);
      } catch (const GraphCapacityError&) {
        if (options.graph_backend != GraphBackend::kAuto) { throw; }
        // Sampling is intentionally advisory. If the exact directed edge
        // count disproves its capacity estimate, retry a representation whose
        // memory bound does not depend on sampled density.
        RunOptions fallback_options = options;
        if (selection.packed_fits) {
          fallback_options.graph_backend = GraphBackend::kPacked;
          selection.reason =
            GraphSelectionReason::kAutoCsrCapacityFallbackPacked;
          result = detail::run_dbscan_grid_packed(input,
                                                  eps_values,
                                                  n_eps,
                                                  minpts_values,
                                                  n_minpts,
                                                  fallback_options);
        } else {
          fallback_options.graph_backend = GraphBackend::kStreaming;
          selection.reason =
            GraphSelectionReason::kAutoCsrCapacityFallbackStreaming;
          result = detail::run_dbscan_grid_streaming(input,
                                                     eps_values,
                                                     n_eps,
                                                     minpts_values,
                                                     n_minpts,
                                                     fallback_options);
        }
      }
      break;
    case GraphBackend::kPacked: {
      RunOptions packed_options = options;
      packed_options.graph_backend = GraphBackend::kPacked;
      result = detail::run_dbscan_grid_packed(input,
                                              eps_values,
                                              n_eps,
                                              minpts_values,
                                              n_minpts,
                                              packed_options);
      break;
    }
    case GraphBackend::kAuto:
      throw std::logic_error("automatic graph backend remained unresolved");
    default:
      throw std::invalid_argument("unknown graph backend");
  }
  if (options.graph_backend == GraphBackend::kAuto) {
    result.workspace.graph_selection_reason = selection.reason;
    result.workspace.estimated_graph_density = selection.density;
    result.workspace.estimated_nnz = selection.estimated_nnz;
    result.workspace.graph_density_sampled_pairs = selection.sampled_pairs;
    result.workspace.graph_density_sampled_edges = selection.sampled_edges;
    result.workspace.estimated_packed_graph_bytes =
      selection.estimated_packed_graph_bytes;
    result.workspace.estimated_csr_graph_bytes =
      selection.estimated_csr_graph_bytes;
    result.workspace.estimated_packed_peak_bytes =
      selection.estimated_packed_peak_bytes;
    result.workspace.estimated_csr_peak_bytes =
      selection.estimated_csr_peak_bytes;
    result.workspace.estimated_packed_distance_evaluations =
      selection.estimated_packed_distance_evaluations;
    result.workspace.estimated_csr_distance_evaluations =
      selection.estimated_csr_distance_evaluations;
    result.workspace.estimated_packed_fits = selection.packed_fits;
    result.workspace.estimated_csr_fits = selection.csr_fits;
  }
  return result;
}

} // namespace dbscan_multi
