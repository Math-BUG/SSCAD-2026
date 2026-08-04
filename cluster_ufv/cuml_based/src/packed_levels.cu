/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Exact upper-triangular first-epsilon cache. Distances are classified once;
 * connected-components and border assignment subsequently consume compact
 * levels without recomputing L2 or materializing a directed CSR.
 */
#include "packed_levels.cuh"

#include "internal.cuh"
#include "parameter_grid.cuh"
#include "streaming_graph.cuh"
#include "union_find.cuh"
#include "workspace.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace dbscan_multi {
namespace detail {
namespace {

constexpr int kPairBlockSide = 16;
constexpr int kDefaultPackedTileSide = 2048;
constexpr std::size_t kCublasLibraryReserveBytes =
  std::size_t{32} * 1024 * 1024;

std::size_t as_budget(std::size_t free_bytes, double fraction)
{
  return static_cast<std::size_t>(
    static_cast<long double>(free_bytes) * fraction);
}

std::size_t pair_count(int n)
{
  if (n < 1) { throw std::invalid_argument("N must be >= 1"); }
  return checked_elements(static_cast<std::size_t>(n),
                          static_cast<std::size_t>(n - 1)) /
         2;
}

int launch_blocks(std::int64_t items, int threads)
{
  if (items < 1 || threads < 1) {
    throw std::invalid_argument(
      "CUDA launches require positive item and thread counts");
  }
  return static_cast<int>(std::min<std::int64_t>(
    65535, (items + threads - 1) / threads));
}

cudaDeviceProp validate_input(DeviceInput input,
                              const RunOptions& options,
                              int* device)
{
  if (input.data == nullptr) {
    throw std::invalid_argument("input.data must be a device pointer");
  }
  if (input.n_rows < 1 || input.n_cols < 1) {
    throw std::invalid_argument("N and D must both be >= 1");
  }
  if (!std::isfinite(options.memory_fraction) ||
      options.memory_fraction <= 0.0 || options.memory_fraction > 1.0) {
    throw std::invalid_argument("memory_fraction must be in (0, 1]");
  }
  if (options.batch_rows < 0 || options.configuration_batch_size < 0) {
    throw std::invalid_argument("batch sizes cannot be negative");
  }
  if (options.graph_backend != GraphBackend::kPacked &&
      options.graph_backend != GraphBackend::kAuto) {
    throw std::invalid_argument(
      "the packed entry point requires graph_backend=packed or auto");
  }

  DBSCAN_CUDA_TRY(cudaGetDevice(device));
  cudaDeviceProp properties{};
  DBSCAN_CUDA_TRY(cudaGetDeviceProperties(&properties, *device));
  if (options.threads < 1 ||
      options.threads > properties.maxThreadsPerBlock) {
    throw std::invalid_argument(
      "threads must be supported by the selected CUDA device");
  }
  return properties;
}

int choose_tile_side(int n,
                     int requested,
                     std::size_t budget,
                     std::size_t base_bytes,
                     std::size_t bytes_per_cell)
{
  if (base_bytes >= budget) {
    throw std::runtime_error(
      "packed first-epsilon state exceeds the configured memory budget");
  }
  const std::size_t cells = (budget - base_bytes) / bytes_per_cell;
  const std::size_t max_side =
    static_cast<std::size_t>(std::sqrt(static_cast<long double>(cells)));
  if (max_side < 1) {
    throw std::runtime_error(
      "the configured memory budget cannot hold one packed pair tile");
  }

  if (requested > 0) {
    const int side = std::min(requested, n);
    if (static_cast<std::size_t>(side) > max_side) {
      throw std::runtime_error(
        "requested --batch-rows does not fit the packed pair-tile budget");
    }
    return side;
  }
  return static_cast<int>(std::min<std::size_t>(
    std::min(n, kDefaultPackedTileSide), max_side));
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

__host__ __device__ inline std::size_t upper_pair_index(int row,
                                                       int column,
                                                       int n)
{
  const std::uint64_t r = static_cast<std::uint64_t>(row);
  const std::uint64_t width = static_cast<std::uint64_t>(n);
  const std::uint64_t prefix = r * (2ULL * width - r - 1ULL) / 2ULL;
  return static_cast<std::size_t>(
    prefix + static_cast<std::uint64_t>(column - row - 1));
}

__global__ void initialize_histogram_kernel(int* histogram, int n)
{
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t point =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       point < n;
       point += stride) {
    // eps values are non-negative, so every point is its own level-0 neighbor.
    histogram[point] = 1;
  }
}

template <typename PairLevel>
__global__ void pack_tile_kernel(const int* tile_levels,
                                 int row_start,
                                 int row_count,
                                 int column_start,
                                 int column_count,
                                 int n,
                                 int n_eps,
                                 PairLevel* packed_levels,
                                 int* fallback_histogram)
{
  const int local_column =
    static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int local_row =
    static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (local_row >= row_count || local_column >= column_count) { return; }

  const int row = row_start + local_row;
  const int column = column_start + local_column;
  if (row >= column) { return; }

  const std::size_t tile_index =
    static_cast<std::size_t>(local_row) * column_count + local_column;
  const int level = tile_levels[tile_index];
  packed_levels[upper_pair_index(row, column, n)] =
    static_cast<PairLevel>(level);
  if (fallback_histogram != nullptr && level < n_eps) {
    atomicAdd(
      fallback_histogram + static_cast<std::size_t>(level) * n + row, 1);
    atomicAdd(
      fallback_histogram + static_cast<std::size_t>(level) * n + column, 1);
  }
}

template <typename PairLevel>
__global__ void count_packed_rows_kernel(const PairLevel* packed_levels,
                                         int* counts,
                                         int n,
                                         int n_eps)
{
  extern __shared__ int histogram[];
  for (int row = static_cast<int>(blockIdx.x);
       row < n;
       row += static_cast<int>(gridDim.x)) {
    for (int eps_index = threadIdx.x;
         eps_index < n_eps;
         eps_index += blockDim.x) {
      histogram[eps_index] = 0;
    }
    __syncthreads();

    for (int column = threadIdx.x;
         column < n;
         column += blockDim.x) {
      if (column == row) { continue; }
      const int lhs = min(row, column);
      const int rhs = max(row, column);
      const int level = static_cast<int>(
        packed_levels[upper_pair_index(lhs, rhs, n)]);
      if (level < n_eps) { atomicAdd(histogram + level, 1); }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      int cumulative = 1;  // Inclusive DBSCAN neighborhood contains itself.
      for (int eps_index = 0; eps_index < n_eps; ++eps_index) {
        cumulative += histogram[eps_index];
        counts[static_cast<std::size_t>(eps_index) * n + row] =
          cumulative;
      }
    }
    // Required before a grid-stride block reuses the histogram for another
    // row. It is harmless when this block processes only one row.
    __syncthreads();
  }
}

__global__ void cumulative_counts_kernel(int* counts, int n, int n_eps)
{
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t point =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       point < n;
       point += stride) {
    int cumulative = 0;
    for (int eps_index = 0; eps_index < n_eps; ++eps_index) {
      const std::size_t offset =
        static_cast<std::size_t>(eps_index) * n + point;
      cumulative += counts[offset];
      counts[offset] = cumulative;
    }
  }
}

template <typename PairLevel, typename LimitIndex>
__global__ void connect_packed_tile_kernel(const PairLevel* packed_levels,
                                           int row_start,
                                           int row_count,
                                           int column_start,
                                           int column_count,
                                           const LimitIndex* core_limits,
                                           int* parents,
                                           int n,
                                           int n_eps,
                                           int n_minpts,
                                           int group_offset,
                                           int batch_groups,
                                           bool reused_previous_eps)
{
  const int local_column =
    static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int local_row =
    static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (local_row >= row_count || local_column >= column_count) { return; }

  const int row = row_start + local_row;
  const int column = column_start + local_column;
  if (row >= column) { return; }

  const int level = static_cast<int>(
    packed_levels[upper_pair_index(row, column, n)]);
  if (level >= n_eps) { return; }

  const int group_limit = group_offset + batch_groups;
  const int first_batch_eps = group_offset / n_minpts;
  const int last_batch_eps = (group_limit - 1) / n_minpts;
  const int first_eps = max(level, first_batch_eps);
  for (int eps_index = first_eps;
       eps_index <= last_batch_eps && eps_index < n_eps;
       ++eps_index) {
    const int eps_group_begin = eps_index * n_minpts;
    const int minpts_begin = max(0, group_offset - eps_group_begin);
    const int minpts_end =
      min(n_minpts, group_limit - eps_group_begin);
    if (minpts_begin >= minpts_end) { continue; }

    const int row_limit = static_cast<int>(
      core_limits[static_cast<std::size_t>(eps_index) * n + row]);
    const int column_limit = static_cast<int>(
      core_limits[static_cast<std::size_t>(eps_index) * n + column]);
    const int active_end = min(minpts_end, min(row_limit, column_limit));
    int active_begin = minpts_begin;
    if (reused_previous_eps && eps_index > 0 && level < eps_index) {
      const int previous_row_limit = static_cast<int>(
        core_limits[
          static_cast<std::size_t>(eps_index - 1) * n + row]);
      const int previous_column_limit = static_cast<int>(
        core_limits[
          static_cast<std::size_t>(eps_index - 1) * n + column]);
      // The copied forest already contains this edge for every threshold
      // where both endpoints were core at eps-1.
      active_begin =
        max(active_begin, min(previous_row_limit, previous_column_limit));
    }
    for (int minpts_index = active_begin;
         minpts_index < active_end;
         ++minpts_index) {
      const int local_group =
        eps_group_begin + minpts_index - group_offset;
      const std::int64_t parent_base =
        static_cast<std::int64_t>(local_group) * n;
      union_roots(parents, parent_base, row, column);
    }
  }
}

template <typename LimitIndex>
__global__ void initialize_outputs_in_place_kernel(
  const LimitIndex* core_limits,
  int* labels,
  std::uint8_t* core_mask,
  int n,
  int n_minpts,
  int group_offset,
  std::int64_t total)
{
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t item =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += stride) {
    const int local_group = static_cast<int>(item / n);
    const int point = static_cast<int>(
      item - static_cast<std::int64_t>(local_group) * n);
    const int global_group = group_offset + local_group;
    const int eps_index = global_group / n_minpts;
    const int minpts_index = global_group - eps_index * n_minpts;
    const bool is_core =
      static_cast<int>(
        core_limits[static_cast<std::size_t>(eps_index) * n + point]) >
      minpts_index;
    core_mask[item] = is_core ? std::uint8_t{1} : std::uint8_t{0};
    // Core roots stay immutable. Only non-core slots become border candidates,
    // so labels may safely alias the flattened parent array.
    if (!is_core) { labels[item] = std::numeric_limits<int>::max(); }
  }
}

template <typename PairLevel, typename LimitIndex>
__global__ void assign_border_packed_tile_kernel(
  const PairLevel* packed_levels,
  int row_start,
  int row_count,
  int column_start,
  int column_count,
  const LimitIndex* core_limits,
  int* labels,
  int n,
  int n_eps,
  int n_minpts,
  int group_offset,
  int batch_groups)
{
  const int local_column =
    static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int local_row =
    static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (local_row >= row_count || local_column >= column_count) { return; }

  const int row = row_start + local_row;
  const int column = column_start + local_column;
  if (row >= column) { return; }

  const int level = static_cast<int>(
    packed_levels[upper_pair_index(row, column, n)]);
  if (level >= n_eps) { return; }

  const int group_limit = group_offset + batch_groups;
  const int first_batch_eps = group_offset / n_minpts;
  const int last_batch_eps = (group_limit - 1) / n_minpts;
  const int first_eps = max(level, first_batch_eps);
  for (int eps_index = first_eps;
       eps_index <= last_batch_eps && eps_index < n_eps;
       ++eps_index) {
    const int eps_group_begin = eps_index * n_minpts;
    const int minpts_begin = max(0, group_offset - eps_group_begin);
    const int minpts_end =
      min(n_minpts, group_limit - eps_group_begin);
    if (minpts_begin >= minpts_end) { continue; }

    const int row_limit = static_cast<int>(
      core_limits[static_cast<std::size_t>(eps_index) * n + row]);
    const int column_limit = static_cast<int>(
      core_limits[static_cast<std::size_t>(eps_index) * n + column]);
    if (row_limit == column_limit) { continue; }

    const bool row_is_core_side = row_limit > column_limit;
    const int border_begin =
      max(minpts_begin, min(row_limit, column_limit));
    const int border_end =
      min(minpts_end, max(row_limit, column_limit));
    for (int minpts_index = border_begin;
         minpts_index < border_end;
         ++minpts_index) {
      const int local_group =
        eps_group_begin + minpts_index - group_offset;
      const std::int64_t base =
        static_cast<std::int64_t>(local_group) * n;
      if (row_is_core_side) {
        atomicMin(labels + base + column, labels[base + row]);
      } else {
        atomicMin(labels + base + row, labels[base + column]);
      }
    }
  }
}

__global__ void finalize_noise_kernel(int* labels, std::int64_t total)
{
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t item =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += stride) {
    if (labels[item] == std::numeric_limits<int>::max()) {
      labels[item] = -1;
    }
  }
}

dim3 pair_grid(int row_count, int column_count)
{
  return dim3{
    static_cast<unsigned int>(
      (column_count + kPairBlockSide - 1) / kPairBlockSide),
    static_cast<unsigned int>(
      (row_count + kPairBlockSide - 1) / kPairBlockSide),
    1};
}

template <typename PairLevel>
void launch_pack_tile(const int* tile_levels,
                      int row_start,
                      int row_count,
                      int column_start,
                      int column_count,
                      int n,
                      int n_eps,
                      void* packed_levels,
                      int* fallback_histogram,
                      cudaStream_t stream)
{
  const dim3 block{kPairBlockSide, kPairBlockSide, 1};
  pack_tile_kernel<PairLevel>
    <<<pair_grid(row_count, column_count), block, 0, stream>>>(
      tile_levels,
      row_start,
      row_count,
      column_start,
      column_count,
      n,
      n_eps,
      static_cast<PairLevel*>(packed_levels),
      fallback_histogram);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_pack_tile(const int* tile_levels,
                      int row_start,
                      int row_count,
                      int column_start,
                      int column_count,
                      int n,
                      int n_eps,
                      void* packed_levels,
                      ParameterIndexStorage storage,
                      int* fallback_histogram,
                      cudaStream_t stream)
{
  switch (storage) {
    case ParameterIndexStorage::kUint8:
      return launch_pack_tile<std::uint8_t>(tile_levels,
                                            row_start,
                                            row_count,
                                            column_start,
                                            column_count,
                                            n,
                                            n_eps,
                                            packed_levels,
                                            fallback_histogram,
                                            stream);
    case ParameterIndexStorage::kUint16:
      return launch_pack_tile<std::uint16_t>(tile_levels,
                                             row_start,
                                             row_count,
                                             column_start,
                                             column_count,
                                             n,
                                             n_eps,
                                             packed_levels,
                                             fallback_histogram,
                                             stream);
    case ParameterIndexStorage::kInt32:
      return launch_pack_tile<std::int32_t>(tile_levels,
                                            row_start,
                                            row_count,
                                            column_start,
                                            column_count,
                                            n,
                                            n_eps,
                                            packed_levels,
                                            fallback_histogram,
                                            stream);
  }
  throw std::logic_error("unknown packed pair-level storage");
}

template <typename PairLevel>
void launch_count_packed_rows_typed(const void* packed_levels,
                                    int* counts,
                                    int n,
                                    int n_eps,
                                    int threads,
                                    cudaStream_t stream)
{
  const int blocks = std::min(n, 65535);
  const std::size_t shared_bytes =
    checked_bytes(static_cast<std::size_t>(n_eps), sizeof(int));
  count_packed_rows_kernel<PairLevel>
    <<<blocks, threads, shared_bytes, stream>>>(
      static_cast<const PairLevel*>(packed_levels), counts, n, n_eps);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_count_packed_rows(const void* packed_levels,
                              ParameterIndexStorage storage,
                              int* counts,
                              int n,
                              int n_eps,
                              int threads,
                              cudaStream_t stream)
{
  switch (storage) {
    case ParameterIndexStorage::kUint8:
      return launch_count_packed_rows_typed<std::uint8_t>(
        packed_levels, counts, n, n_eps, threads, stream);
    case ParameterIndexStorage::kUint16:
      return launch_count_packed_rows_typed<std::uint16_t>(
        packed_levels, counts, n, n_eps, threads, stream);
    case ParameterIndexStorage::kInt32:
      return launch_count_packed_rows_typed<std::int32_t>(
        packed_levels, counts, n, n_eps, threads, stream);
  }
  throw std::logic_error("unknown packed pair-level storage");
}

template <typename PairLevel, typename LimitIndex>
void launch_connect_packed_typed(const void* packed_levels,
                                 int row_start,
                                 int row_count,
                                 int column_start,
                                 int column_count,
                                 const void* core_limits,
                                 int* parents,
                                 int n,
                                 int n_eps,
                                 int n_minpts,
                                 int group_offset,
                                 int batch_groups,
                                 bool reused_previous_eps,
                                 cudaStream_t stream)
{
  const dim3 block{kPairBlockSide, kPairBlockSide, 1};
  connect_packed_tile_kernel<PairLevel, LimitIndex>
    <<<pair_grid(row_count, column_count), block, 0, stream>>>(
      static_cast<const PairLevel*>(packed_levels),
      row_start,
      row_count,
      column_start,
      column_count,
      static_cast<const LimitIndex*>(core_limits),
      parents,
      n,
      n_eps,
      n_minpts,
      group_offset,
      batch_groups,
      reused_previous_eps);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

template <typename PairLevel>
void dispatch_connect_limits(const void* packed_levels,
                             int row_start,
                             int row_count,
                             int column_start,
                             int column_count,
                             const void* core_limits,
                             ParameterIndexStorage limit_storage,
                             int* parents,
                             int n,
                             int n_eps,
                             int n_minpts,
                             int group_offset,
                             int batch_groups,
                             bool reused_previous_eps,
                             cudaStream_t stream)
{
  switch (limit_storage) {
    case ParameterIndexStorage::kUint8:
      return launch_connect_packed_typed<PairLevel, std::uint8_t>(
        packed_levels,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        parents,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        reused_previous_eps,
        stream);
    case ParameterIndexStorage::kUint16:
      return launch_connect_packed_typed<PairLevel, std::uint16_t>(
        packed_levels,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        parents,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        reused_previous_eps,
        stream);
    case ParameterIndexStorage::kInt32:
      return launch_connect_packed_typed<PairLevel, std::int32_t>(
        packed_levels,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        parents,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        reused_previous_eps,
        stream);
  }
  throw std::logic_error("unknown packed core-limit storage");
}

void launch_connect_packed(const void* packed_levels,
                           ParameterIndexStorage pair_storage,
                           int row_start,
                           int row_count,
                           int column_start,
                           int column_count,
                           const void* core_limits,
                           ParameterIndexStorage limit_storage,
                           int* parents,
                           int n,
                           int n_eps,
                           int n_minpts,
                           int group_offset,
                           int batch_groups,
                           bool reused_previous_eps,
                           cudaStream_t stream)
{
  switch (pair_storage) {
    case ParameterIndexStorage::kUint8:
      return dispatch_connect_limits<std::uint8_t>(packed_levels,
                                                   row_start,
                                                   row_count,
                                                   column_start,
                                                   column_count,
                                                   core_limits,
                                                   limit_storage,
                                                   parents,
                                                   n,
                                                   n_eps,
                                                   n_minpts,
                                                   group_offset,
                                                   batch_groups,
                                                   reused_previous_eps,
                                                   stream);
    case ParameterIndexStorage::kUint16:
      return dispatch_connect_limits<std::uint16_t>(packed_levels,
                                                    row_start,
                                                    row_count,
                                                    column_start,
                                                    column_count,
                                                    core_limits,
                                                    limit_storage,
                                                    parents,
                                                    n,
                                                    n_eps,
                                                    n_minpts,
                                                    group_offset,
                                                    batch_groups,
                                                    reused_previous_eps,
                                                    stream);
    case ParameterIndexStorage::kInt32:
      return dispatch_connect_limits<std::int32_t>(packed_levels,
                                                   row_start,
                                                   row_count,
                                                   column_start,
                                                   column_count,
                                                   core_limits,
                                                   limit_storage,
                                                   parents,
                                                   n,
                                                   n_eps,
                                                   n_minpts,
                                                   group_offset,
                                                   batch_groups,
                                                   reused_previous_eps,
                                                   stream);
  }
  throw std::logic_error("unknown packed pair-level storage");
}

template <typename LimitIndex>
void launch_initialize_outputs_in_place_typed(const void* core_limits,
                                              int* labels,
                                              std::uint8_t* core_mask,
                                              int n,
                                              int n_minpts,
                                              int group_offset,
                                              std::int64_t total,
                                              int threads,
                                              cudaStream_t stream)
{
  initialize_outputs_in_place_kernel<LimitIndex>
    <<<launch_blocks(total, threads), threads, 0, stream>>>(
      static_cast<const LimitIndex*>(core_limits),
      labels,
      core_mask,
      n,
      n_minpts,
      group_offset,
      total);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_initialize_outputs_in_place(const void* core_limits,
                                        ParameterIndexStorage storage,
                                        int* labels,
                                        std::uint8_t* core_mask,
                                        int n,
                                        int n_minpts,
                                        int group_offset,
                                        std::int64_t total,
                                        int threads,
                                        cudaStream_t stream)
{
  switch (storage) {
    case ParameterIndexStorage::kUint8:
      return launch_initialize_outputs_in_place_typed<std::uint8_t>(
        core_limits,
        labels,
        core_mask,
        n,
        n_minpts,
        group_offset,
        total,
        threads,
        stream);
    case ParameterIndexStorage::kUint16:
      return launch_initialize_outputs_in_place_typed<std::uint16_t>(
        core_limits,
        labels,
        core_mask,
        n,
        n_minpts,
        group_offset,
        total,
        threads,
        stream);
    case ParameterIndexStorage::kInt32:
      return launch_initialize_outputs_in_place_typed<std::int32_t>(
        core_limits,
        labels,
        core_mask,
        n,
        n_minpts,
        group_offset,
        total,
        threads,
        stream);
  }
  throw std::logic_error("unknown packed core-limit storage");
}

template <typename PairLevel, typename LimitIndex>
void launch_border_packed_typed(const void* packed_levels,
                                int row_start,
                                int row_count,
                                int column_start,
                                int column_count,
                                const void* core_limits,
                                int* labels,
                                int n,
                                int n_eps,
                                int n_minpts,
                                int group_offset,
                                int batch_groups,
                                cudaStream_t stream)
{
  const dim3 block{kPairBlockSide, kPairBlockSide, 1};
  assign_border_packed_tile_kernel<PairLevel, LimitIndex>
    <<<pair_grid(row_count, column_count), block, 0, stream>>>(
      static_cast<const PairLevel*>(packed_levels),
      row_start,
      row_count,
      column_start,
      column_count,
      static_cast<const LimitIndex*>(core_limits),
      labels,
      n,
      n_eps,
      n_minpts,
      group_offset,
      batch_groups);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

template <typename PairLevel>
void dispatch_border_limits(const void* packed_levels,
                            int row_start,
                            int row_count,
                            int column_start,
                            int column_count,
                            const void* core_limits,
                            ParameterIndexStorage limit_storage,
                            int* labels,
                            int n,
                            int n_eps,
                            int n_minpts,
                            int group_offset,
                            int batch_groups,
                            cudaStream_t stream)
{
  switch (limit_storage) {
    case ParameterIndexStorage::kUint8:
      return launch_border_packed_typed<PairLevel, std::uint8_t>(
        packed_levels,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        labels,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        stream);
    case ParameterIndexStorage::kUint16:
      return launch_border_packed_typed<PairLevel, std::uint16_t>(
        packed_levels,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        labels,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        stream);
    case ParameterIndexStorage::kInt32:
      return launch_border_packed_typed<PairLevel, std::int32_t>(
        packed_levels,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        labels,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        stream);
  }
  throw std::logic_error("unknown packed core-limit storage");
}

void launch_border_packed(const void* packed_levels,
                          ParameterIndexStorage pair_storage,
                          int row_start,
                          int row_count,
                          int column_start,
                          int column_count,
                          const void* core_limits,
                          ParameterIndexStorage limit_storage,
                          int* labels,
                          int n,
                          int n_eps,
                          int n_minpts,
                          int group_offset,
                          int batch_groups,
                          cudaStream_t stream)
{
  switch (pair_storage) {
    case ParameterIndexStorage::kUint8:
      return dispatch_border_limits<std::uint8_t>(packed_levels,
                                                  row_start,
                                                  row_count,
                                                  column_start,
                                                  column_count,
                                                  core_limits,
                                                  limit_storage,
                                                  labels,
                                                  n,
                                                  n_eps,
                                                  n_minpts,
                                                  group_offset,
                                                  batch_groups,
                                                  stream);
    case ParameterIndexStorage::kUint16:
      return dispatch_border_limits<std::uint16_t>(packed_levels,
                                                   row_start,
                                                   row_count,
                                                   column_start,
                                                   column_count,
                                                   core_limits,
                                                   limit_storage,
                                                   labels,
                                                   n,
                                                   n_eps,
                                                   n_minpts,
                                                   group_offset,
                                                   batch_groups,
                                                   stream);
    case ParameterIndexStorage::kInt32:
      return dispatch_border_limits<std::int32_t>(packed_levels,
                                                  row_start,
                                                  row_count,
                                                  column_start,
                                                  column_count,
                                                  core_limits,
                                                  limit_storage,
                                                  labels,
                                                  n,
                                                  n_eps,
                                                  n_minpts,
                                                  group_offset,
                                                  batch_groups,
                                                  stream);
  }
  throw std::logic_error("unknown packed pair-level storage");
}

} // namespace

RunResult run_dbscan_grid_packed(DeviceInput input,
                                 const float* eps_values,
                                 int n_eps,
                                 const int* minpts_values,
                                 int n_minpts,
                                 const RunOptions& options)
{
  int device = 0;
  const cudaDeviceProp properties =
    validate_input(input, options, &device);
  const ParameterGrid grid =
    ParameterGrid::make(eps_values, n_eps, minpts_values, n_minpts);
  const int n = input.n_rows;
  const int d = input.n_cols;
  const std::int64_t groups_wide =
    static_cast<std::int64_t>(n_eps) * n_minpts;
  if (groups_wide < 1 ||
      groups_wide > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(
      "eps x minPts must fit a positive int32 configuration count");
  }
  const int groups = static_cast<int>(groups_wide);
  const std::size_t count_items =
    checked_elements(static_cast<std::size_t>(n_eps),
                     static_cast<std::size_t>(n));
  const std::size_t group_items =
    checked_elements(static_cast<std::size_t>(groups),
                     static_cast<std::size_t>(n));

  RunResult result;
  result.n_rows = n;
  result.n_cols = d;
  result.n_eps = n_eps;
  result.n_minpts = n_minpts;
  result.labels.resize(group_items);
  result.core_mask.resize(group_items);
  result.neighbor_counts.resize(count_items);
  result.workspace.graph_backend = GraphBackend::kPacked;
  result.workspace.edge_level_storage =
    choose_pair_level_storage(n_eps);
  result.workspace.core_limit_storage =
    choose_core_limit_storage(n_minpts);
  DistanceBackend backend = options.distance_backend;
  const bool tiled_supported =
    supports_tiled_distance_backend(properties);
  if (backend == DistanceBackend::kTiled && !tiled_supported) {
    throw std::invalid_argument(
      "the selected CUDA device cannot launch the tiled distance backend");
  }
  const bool may_use_cublas =
    backend == DistanceBackend::kAuto ||
    backend == DistanceBackend::kCublas;

  const std::size_t packed_items = pair_count(n);
  const std::size_t graph_bytes =
    checked_bytes(packed_items,
                  parameter_index_width(
                    result.workspace.edge_level_storage));
  const long double graph_mib =
    static_cast<long double>(graph_bytes) / (1024.0L * 1024.0L);
  if (options.max_graph_mib > 0.0 &&
      graph_mib > options.max_graph_mib) {
    throw std::runtime_error(
      "packed first-epsilon cache requires " +
      std::to_string(static_cast<double>(graph_mib)) +
      " MiB, exceeding --max-graph-mbytes=" +
      std::to_string(options.max_graph_mib));
  }

  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  DBSCAN_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  (void)total_bytes;
  const std::size_t budget =
    as_budget(free_bytes, options.memory_fraction);
  result.workspace.memory_budget_bytes = budget;

  const std::size_t parameter_bytes =
    checked_sum({
      checked_bytes(static_cast<std::size_t>(n_eps), sizeof(float)),
      checked_bytes(static_cast<std::size_t>(n_minpts), sizeof(int))});
  const std::size_t core_limit_bytes =
    checked_bytes(
      count_items,
      parameter_index_width(result.workspace.core_limit_storage));
  const std::size_t norm_bytes =
    may_use_cublas
      ? checked_bytes(static_cast<std::size_t>(n), sizeof(float))
      : 0;
  const std::size_t count_phase_base =
    checked_sum({graph_bytes,
                 parameter_bytes,
                 checked_bytes(count_items, sizeof(int)),
                 core_limit_bytes,
                 norm_bytes,
                 may_use_cublas ? kCublasLibraryReserveBytes : 0});
  const std::size_t bytes_per_tile_cell =
    sizeof(int) + (may_use_cublas ? sizeof(float) : 0);
  const int tile_side =
    choose_tile_side(n,
                     options.batch_rows,
                     budget,
                     count_phase_base,
                     bytes_per_tile_cell);
  result.workspace.batch_rows = tile_side;
  const std::size_t tile_items =
    checked_elements(static_cast<std::size_t>(tile_side),
                     static_cast<std::size_t>(tile_side));

  const std::size_t bytes_per_configuration =
    checked_bytes(static_cast<std::size_t>(n),
                  sizeof(int) + sizeof(std::uint8_t));
  const std::size_t state_fixed =
    checked_sum({graph_bytes,
                 core_limit_bytes,
                 may_use_cublas ? kCublasLibraryReserveBytes : 0});
  if (state_fixed >= budget ||
      bytes_per_configuration > budget - state_fixed) {
    throw std::runtime_error(
      "packed graph and core state leave no room for one configuration");
  }
  const std::size_t possible_batches =
    (budget - state_fixed) / bytes_per_configuration;
  int config_batch = options.configuration_batch_size;
  if (config_batch > 0) {
    config_batch = std::min(config_batch, groups);
    const std::size_t requested =
      checked_elements(static_cast<std::size_t>(config_batch),
                       bytes_per_configuration);
    if (requested > budget - state_fixed) {
      throw std::runtime_error(
        "requested configuration batch does not fit packed memory budget");
    }
  } else {
    config_batch = static_cast<int>(std::min<std::size_t>(
      static_cast<std::size_t>(groups),
      std::max<std::size_t>(1, possible_batches)));
  }
  result.workspace.configuration_batch_size = config_batch;
  const std::size_t batch_items =
    checked_elements(static_cast<std::size_t>(config_batch),
                     static_cast<std::size_t>(n));

  CudaStream stream;
  DeviceBuffer<float> device_eps(static_cast<std::size_t>(n_eps));
  DeviceBuffer<int> device_minpts(static_cast<std::size_t>(n_minpts));
  DeviceBuffer<int> counts(count_items);
  DeviceBuffer<std::uint8_t> core_limits(core_limit_bytes);
  DeviceBuffer<std::uint8_t> packed_levels(graph_bytes);
  DeviceBuffer<int> first_eps(tile_items);
  DeviceBuffer<float> squared_norms(
    may_use_cublas ? static_cast<std::size_t>(n) : 0);
  DeviceBuffer<float> dot_products(
    may_use_cublas ? tile_items : 0);
  const std::size_t row_histogram_bytes =
    checked_bytes(static_cast<std::size_t>(n_eps), sizeof(int));
  const bool use_shared_row_counts =
    row_histogram_bytes <=
    static_cast<std::size_t>(properties.sharedMemPerBlock);

  DBSCAN_CUDA_TRY(cudaMemcpyAsync(
    device_eps.data(),
    grid.eps_squared.data(),
    checked_bytes(static_cast<std::size_t>(n_eps), sizeof(float)),
    cudaMemcpyHostToDevice,
    stream));
  DBSCAN_CUDA_TRY(cudaMemcpyAsync(
    device_minpts.data(),
    grid.minpts.data(),
    checked_bytes(static_cast<std::size_t>(n_minpts), sizeof(int)),
    cudaMemcpyHostToDevice,
    stream));

  bool squared_norms_ready = false;
  float precomputed_norm_ms = 0.0f;
  if (backend == DistanceBackend::kAuto) {
    const DistanceAutotuneResult tuned =
      autotune_first_eps_distance_backend(device,
                                          tiled_supported,
                                          input.data,
                                          n,
                                          d,
                                          grid.eps_squared,
                                          device_eps.data(),
                                          n_eps,
                                          tile_side,
                                          options.threads,
                                          squared_norms.data(),
                                          dot_products.data(),
                                          dot_products.size(),
                                          first_eps.data(),
                                          first_eps.size(),
                                          stream);
    backend = tuned.backend;
    squared_norms_ready = tuned.squared_norms_ready;
    precomputed_norm_ms = tuned.squared_norms_ms;
    result.workspace.distance_autotune_direct_ms = tuned.direct_median_ms;
    result.workspace.distance_autotune_tiled_ms = tuned.tiled_median_ms;
    result.workspace.distance_autotune_cublas_ms = tuned.cublas_median_ms;
    result.workspace.distance_autotune_sample_tiles = tuned.sample_tiles;
    result.workspace.distance_autotune_samples_per_candidate =
      tuned.timing_samples_per_candidate;
    result.workspace.distance_autotune_cache_hit = tuned.cache_hit;
  }
  if (backend == DistanceBackend::kAuto) {
    throw std::logic_error(
      "auto distance backend remained unresolved after autotuning");
  }
  result.workspace.distance_backend = backend;
  const bool use_cublas = backend == DistanceBackend::kCublas;

  result.timings.neighborhood_ms = measure_gpu(stream, [&] {
    if (!use_shared_row_counts) {
      DBSCAN_CUDA_TRY(cudaMemsetAsync(
        counts.data(), 0, counts.bytes(), stream));
      initialize_histogram_kernel
        <<<launch_blocks(n, options.threads),
           options.threads,
           0,
           stream>>>(counts.data(), n);
      DBSCAN_CUDA_TRY(cudaGetLastError());
    }
    if (use_cublas && !squared_norms_ready) {
      launch_compute_squared_norms_cublas(input.data,
                                          n,
                                          d,
                                          squared_norms.data(),
                                          options.threads,
                                          stream);
    }
    for (int row_start = 0; row_start < n; row_start += tile_side) {
      const int row_count = std::min(tile_side, n - row_start);
      for (int column_start = row_start;
           column_start < n;
           column_start += tile_side) {
        const int column_count =
          std::min(tile_side, n - column_start);
        launch_first_eps_tile(backend,
                              input.data,
                              n,
                              d,
                              squared_norms.data(),
                              device_eps.data(),
                              n_eps,
                              row_start,
                              row_count,
                              column_start,
                              column_count,
                              options.threads,
                              dot_products.data(),
                              dot_products.size(),
                              first_eps.data(),
                              first_eps.size(),
                              stream);
        launch_pack_tile(first_eps.data(),
                         row_start,
                         row_count,
                         column_start,
                         column_count,
                         n,
                         n_eps,
                         packed_levels.data(),
                         result.workspace.edge_level_storage,
                         use_shared_row_counts ? nullptr : counts.data(),
                         stream);
      }
    }
    if (use_shared_row_counts) {
      launch_count_packed_rows(packed_levels.data(),
                               result.workspace.edge_level_storage,
                               counts.data(),
                               n,
                               n_eps,
                               options.threads,
                               stream);
    } else {
      cumulative_counts_kernel
        <<<launch_blocks(n, options.threads),
           options.threads,
           0,
           stream>>>(counts.data(), n, n_eps);
      DBSCAN_CUDA_TRY(cudaGetLastError());
    }
  });
  if (use_cublas && squared_norms_ready) {
    result.timings.neighborhood_ms += precomputed_norm_ms;
  }

  result.timings.core_marking_ms = measure_gpu(stream, [&] {
    launch_compute_core_limits(counts.data(),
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
      result.neighbor_counts.data() +
        static_cast<std::size_t>(original_eps) * n,
      counts.data() + static_cast<std::size_t>(sorted_eps) * n,
      checked_bytes(static_cast<std::size_t>(n), sizeof(int)),
      cudaMemcpyDeviceToHost,
      stream));
  }
  DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
  const int original_max_eps =
    grid.eps_sorted_to_original[n_eps - 1];
  std::int64_t directed_nnz = 0;
  for (int point = 0; point < n; ++point) {
    const int inclusive_count = result.neighbor_counts[
      static_cast<std::size_t>(original_max_eps) * n + point];
    if (inclusive_count < 1 || inclusive_count > n) {
      throw std::runtime_error(
        "packed neighbor counts must contain one self-neighbor per point");
    }
    directed_nnz += static_cast<std::int64_t>(inclusive_count - 1);
  }
  result.workspace.nnz = directed_nnz;

  device_eps.release();
  device_minpts.release();
  counts.release();
  first_eps.release();
  dot_products.release();
  squared_norms.release();

  DeviceBuffer<int> labels_and_parents(batch_items);
  DeviceBuffer<std::uint8_t> batch_core_mask(batch_items);
  for (int group_offset = 0;
       group_offset < groups;
       group_offset += config_batch) {
    const int batch_groups =
      std::min(config_batch, groups - group_offset);
    const std::size_t active_items =
      checked_elements(static_cast<std::size_t>(batch_groups),
                       static_cast<std::size_t>(n));

    result.timings.graph_or_union_ms += measure_gpu(stream, [&] {
      launch_initialize_parents(labels_and_parents.data(),
                                batch_groups,
                                n,
                                options.threads,
                                stream);
      int local_group = 0;
      while (local_group < batch_groups) {
        const int global_group = group_offset + local_group;
        const int eps_index = global_group / n_minpts;
        const int minpts_begin =
          global_group - eps_index * n_minpts;
        int segment_groups = std::min(
          batch_groups - local_group, n_minpts - minpts_begin);

        // A predecessor at eps-1 is resident exactly after the first
        // n_minpts local configurations. Split the first segment at that
        // boundary so every launch has one uniform reuse policy.
        const bool reused_previous_eps = local_group >= n_minpts;
        if (!reused_previous_eps &&
            local_group + segment_groups > n_minpts) {
          segment_groups = n_minpts - local_group;
        }
        if (reused_previous_eps) {
          const std::size_t copy_items =
            checked_elements(static_cast<std::size_t>(segment_groups),
                             static_cast<std::size_t>(n));
          DBSCAN_CUDA_TRY(cudaMemcpyAsync(
            labels_and_parents.data() +
              static_cast<std::int64_t>(local_group) * n,
            labels_and_parents.data() +
              static_cast<std::int64_t>(local_group - n_minpts) * n,
            checked_bytes(copy_items, sizeof(int)),
            cudaMemcpyDeviceToDevice,
            stream));
        }

        for (int row_start = 0; row_start < n; row_start += tile_side) {
          const int row_count = std::min(tile_side, n - row_start);
          for (int column_start = row_start;
               column_start < n;
               column_start += tile_side) {
            const int column_count =
              std::min(tile_side, n - column_start);
            launch_connect_packed(
              packed_levels.data(),
              result.workspace.edge_level_storage,
              row_start,
              row_count,
              column_start,
              column_count,
              core_limits.data(),
              result.workspace.core_limit_storage,
              labels_and_parents.data() +
                static_cast<std::int64_t>(local_group) * n,
              n,
              n_eps,
              n_minpts,
              global_group,
              segment_groups,
              reused_previous_eps,
              stream);
          }
        }
        local_group += segment_groups;
      }
      launch_flatten_parents(labels_and_parents.data(),
                             batch_groups,
                             n,
                             options.threads,
                             stream);
    });

    result.timings.border_assignment_ms += measure_gpu(stream, [&] {
      launch_initialize_outputs_in_place(
        core_limits.data(),
        result.workspace.core_limit_storage,
        labels_and_parents.data(),
        batch_core_mask.data(),
        n,
        n_minpts,
        group_offset,
        static_cast<std::int64_t>(active_items),
        options.threads,
        stream);
      for (int row_start = 0; row_start < n; row_start += tile_side) {
        const int row_count = std::min(tile_side, n - row_start);
        for (int column_start = row_start;
             column_start < n;
             column_start += tile_side) {
          const int column_count =
            std::min(tile_side, n - column_start);
          launch_border_packed(packed_levels.data(),
                               result.workspace.edge_level_storage,
                               row_start,
                               row_count,
                               column_start,
                               column_count,
                               core_limits.data(),
                               result.workspace.core_limit_storage,
                               labels_and_parents.data(),
                               n,
                               n_eps,
                               n_minpts,
                               group_offset,
                               batch_groups,
                               stream);
        }
      }
      finalize_noise_kernel
        <<<launch_blocks(static_cast<std::int64_t>(active_items),
                         options.threads),
           options.threads,
           0,
           stream>>>(labels_and_parents.data(),
                     static_cast<std::int64_t>(active_items));
      DBSCAN_CUDA_TRY(cudaGetLastError());
    });

    for (int local_group = 0; local_group < batch_groups; ++local_group) {
      const int sorted_group = group_offset + local_group;
      const int sorted_eps = sorted_group / n_minpts;
      const int sorted_minpts =
        sorted_group - sorted_eps * n_minpts;
      const int original_eps =
        grid.eps_sorted_to_original[sorted_eps];
      const int original_minpts =
        grid.minpts_sorted_to_original[sorted_minpts];
      const int original_group =
        original_eps * n_minpts + original_minpts;
      DBSCAN_CUDA_TRY(cudaMemcpyAsync(
        result.labels.data() +
          static_cast<std::size_t>(original_group) * n,
        labels_and_parents.data() +
          static_cast<std::size_t>(local_group) * n,
        checked_bytes(static_cast<std::size_t>(n), sizeof(int)),
        cudaMemcpyDeviceToHost,
        stream));
      DBSCAN_CUDA_TRY(cudaMemcpyAsync(
        result.core_mask.data() +
          static_cast<std::size_t>(original_group) * n,
        batch_core_mask.data() +
          static_cast<std::size_t>(local_group) * n,
        checked_bytes(static_cast<std::size_t>(n), sizeof(std::uint8_t)),
        cudaMemcpyDeviceToHost,
        stream));
    }
    DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
  }

  if (options.compact_labels) {
    for (int group = 0; group < groups; ++group) {
      compact_one_configuration(
        result.labels.data() + static_cast<std::size_t>(group) * n, n);
    }
  }

  if (result.workspace.distance_backend == DistanceBackend::kTiled) {
    result.workspace.distance_tile_rows = kTiledDistanceRows;
    result.workspace.distance_tile_columns = kTiledDistanceColumns;
    result.workspace.distance_feature_tile = kTiledDistanceFeatureTile;
  } else {
    result.workspace.distance_tile_rows = tile_side;
    result.workspace.distance_tile_columns = tile_side;
    result.workspace.distance_feature_tile = d;
  }
  result.workspace.distance_workspace_bytes =
    checked_sum({checked_bytes(tile_items, sizeof(int)),
                 may_use_cublas
                   ? checked_bytes(tile_items, sizeof(float))
                   : 0,
                 norm_bytes});
  result.workspace.fixed_bytes =
    checked_sum({parameter_bytes,
                 checked_bytes(count_items, sizeof(int)),
                 core_limit_bytes,
                 norm_bytes,
                 may_use_cublas ? kCublasLibraryReserveBytes : 0});
  result.workspace.graph_bytes = graph_bytes;
  result.workspace.config_batch_bytes =
    labels_and_parents.bytes() + batch_core_mask.bytes();
  const std::size_t count_peak =
    checked_sum({result.workspace.fixed_bytes,
                 graph_bytes,
                 checked_bytes(tile_items, sizeof(int)),
                 may_use_cublas
                   ? checked_bytes(tile_items, sizeof(float))
                   : 0});
  const std::size_t state_peak =
    checked_sum({graph_bytes,
                 core_limit_bytes,
                 result.workspace.config_batch_bytes,
                 may_use_cublas ? kCublasLibraryReserveBytes : 0});
  result.workspace.peak_bytes = std::max(count_peak, state_peak);
  result.timings.total_ms =
    result.timings.neighborhood_ms +
    result.timings.core_marking_ms +
    result.timings.graph_or_union_ms +
    result.timings.border_assignment_ms;
  return result;
}

} // namespace detail
} // namespace dbscan_multi
