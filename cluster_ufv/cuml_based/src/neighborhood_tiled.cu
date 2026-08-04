/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Fused tiled brute-force epsilon-neighborhood implementation. Distances are
 * classified while they are computed; no N x N distance matrix is created.
 */
#include "internal.cuh"

#include "dbscan_common.cuh"
#include "workspace.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace dbscan_multi {
namespace detail {
namespace {

constexpr unsigned int kFullWarpMask = 0xffffffffu;
constexpr int kWarpSize              = 32;
constexpr int kThreadsPerBlock       = kTiledDistanceRows * kWarpSize;

static_assert(kTiledDistanceColumns == kWarpSize,
              "one warp lane must own one column");
static_assert(kTiledDistanceFeatureTile == kWarpSize,
              "the cooperative loaders assume one feature per lane");

__device__ __forceinline__ int first_compatible_eps_tiled(float distance_squared,
                                                          const float* eps_squared,
                                                          int n_eps)
{
  int first = 0;
  int last  = n_eps;
  while (first < last) {
    const int middle = first + (last - first) / 2;
    if (distance_squared <= eps_squared[middle]) {
      last = middle;
    } else {
      first = middle + 1;
    }
  }
  return first;
}

template <bool Build, typename ParameterIndex>
__global__ void tiled_neighborhood_kernel(const float* data,
                                          int n,
                                          int dimensions,
                                          const float* eps_squared,
                                          int n_eps,
                                          int* histogram_counts,
                                          const int* row_offsets,
                                          int* column_indices,
                                          ParameterIndex* edge_levels,
                                          unsigned long long* build_error,
                                          int row_start,
                                          int row_count)
{
  __shared__ float row_tile[kTiledDistanceRows][kTiledDistanceFeatureTile];
  // The padded leading dimension makes the cooperative transpose
  // conflict-free when one warp loads a row-major input point.
  __shared__ float column_tile[kTiledDistanceFeatureTile]
                                      [kTiledDistanceColumns + 1];

  const int warp      = threadIdx.x / kWarpSize;
  const int lane      = threadIdx.x % kWarpSize;
  const int local_row = static_cast<int>(blockIdx.x) * kTiledDistanceRows + warp;
  const bool row_valid = local_row < row_count;
  const std::int64_t row_candidate =
    static_cast<std::int64_t>(row_start) + local_row;
  const int row = row_valid ? static_cast<int>(row_candidate) : 0;
  const float cutoff   = eps_squared[n_eps - 1];

  std::int64_t write_position = 0;
  std::int64_t write_limit    = 0;
  if constexpr (Build) {
    if (row_valid) {
      write_position = row_offsets[row];
      write_limit    = row_offsets[row + 1];
    }
  }

  // A block owns its rows and visits every column tile in ascending order.
  // Consequently one warp is the sole writer of a row histogram/CSR row.
  for (std::int64_t column_start = 0; column_start < n;
       column_start += kTiledDistanceColumns) {
    const std::int64_t column_candidate = column_start + lane;
    const bool column_valid = column_candidate < n;
    const int column =
      column_valid ? static_cast<int>(column_candidate) : 0;
    float distance_squared = 0.0f;
    bool alive = row_valid && column_valid && (!Build || row != column);

    for (std::int64_t feature_start = 0; feature_start < dimensions;
         feature_start += kTiledDistanceFeatureTile) {
      const std::int64_t feature_candidate = feature_start + lane;
      const bool feature_valid = feature_candidate < dimensions;
      const int feature =
        feature_valid ? static_cast<int>(feature_candidate) : 0;
      row_tile[warp][lane] =
        row_valid && feature_valid
          ? data[static_cast<std::int64_t>(row) * dimensions + feature]
          : 0.0f;

      // Eight warps cooperatively load 32 complete input rows. Within each
      // load, the lanes access consecutive features in row-major storage.
      for (int local_column = warp; local_column < kTiledDistanceColumns;
           local_column += kTiledDistanceRows) {
        const std::int64_t input_column = column_start + local_column;
        column_tile[lane][local_column] =
          input_column < n && feature_valid
            ? data[input_column * dimensions + feature]
            : 0.0f;
      }
      __syncthreads();

      const int feature_count = static_cast<int>(
        dimensions - feature_start > kTiledDistanceFeatureTile
          ? kTiledDistanceFeatureTile
          : dimensions - feature_start);
      for (int local_feature = 0; local_feature < feature_count; ++local_feature) {
        if (alive) {
          const float delta =
            row_tile[warp][local_feature] - column_tile[local_feature][lane];
          distance_squared += delta * delta;
          if (distance_squared > cutoff) { alive = false; }
        }
      }

      // This synchronizes before the next feature tile overwrites shared
      // memory and permits an early exit when every pair in the block failed.
      const int active_pairs = __syncthreads_count(alive);
      if (active_pairs == 0) { break; }
    }

    const int level = alive
                        ? first_compatible_eps_tiled(
                            distance_squared, eps_squared, n_eps)
                        : n_eps;

    if constexpr (Build) {
      const unsigned int active =
        __ballot_sync(kFullWarpMask, row_valid && level < n_eps);
      if (row_valid && level < n_eps) {
        const unsigned int lanes_before =
          lane == 0 ? 0u : active & ((1u << lane) - 1u);
        const std::int64_t position =
          write_position + __popc(lanes_before);
        if (position < write_limit) {
          column_indices[position] = column;
          if (edge_levels != nullptr) {
            edge_levels[position] = static_cast<ParameterIndex>(level);
          }
        } else {
          atomicExch(build_error, 1ULL);
        }
      }
      write_position += __popc(active);
    } else {
      unsigned int remaining =
        __ballot_sync(kFullWarpMask, row_valid && level < n_eps);
      while (remaining != 0u) {
        const int leader = __ffs(static_cast<int>(remaining)) - 1;
        const int key = __shfl_sync(kFullWarpMask, level, leader);
        const unsigned int group =
          __ballot_sync(kFullWarpMask, level == key) & remaining;
        // Lane zero is always the sole histogram writer for this row, even
        // when the elected leader changes between column tiles.
        if (lane == 0) {
          histogram_counts[static_cast<std::size_t>(key) * n + row] +=
            __popc(group);
        }
        remaining &= ~group;
      }
    }
  }

  if constexpr (Build) {
    if (row_valid && lane == 0 && write_position != write_limit) {
      atomicExch(build_error, 1ULL);
    }
  }
}

__global__ void cumulative_counts_kernel(int* counts, int n, int n_eps)
{
  const std::int64_t row =
    static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n) { return; }

  int cumulative = 0;
  for (int eps_index = 0; eps_index < n_eps; ++eps_index) {
    const std::size_t offset =
      static_cast<std::size_t>(eps_index) * n + static_cast<std::size_t>(row);
    cumulative += counts[offset];
    counts[offset] = cumulative;
  }
}

template <typename ParameterIndex>
void launch_build_tiled_typed(const float* data,
                              int n,
                              int d,
                              const float* eps_squared,
                              int n_eps,
                              const int* row_offsets,
                              int* column_indices,
                              void* edge_levels,
                              int batch_rows,
                              unsigned long long* build_error,
                              cudaStream_t stream)
{
  auto* typed_levels = static_cast<ParameterIndex*>(edge_levels);
  for (int row_start = 0; row_start < n;) {
    const int rows = std::min(batch_rows, n - row_start);
    const int blocks = static_cast<int>(
      (static_cast<std::int64_t>(rows) + kTiledDistanceRows - 1) /
      kTiledDistanceRows);
    tiled_neighborhood_kernel<true, ParameterIndex>
      <<<blocks, kThreadsPerBlock, 0, stream>>>(data,
                                                n,
                                                d,
                                                eps_squared,
                                                n_eps,
                                                nullptr,
                                                row_offsets,
                                                column_indices,
                                                typed_levels,
                                                build_error,
                                                row_start,
                                                rows);
    row_start += rows;
  }
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

} // namespace

void launch_count_neighbors_tiled(const float* data,
                                  int n,
                                  int d,
                                  const float* eps_squared,
                                  int n_eps,
                                  int* counts,
                                  int batch_rows,
                                  int threads,
                                  cudaStream_t stream)
{
  if (batch_rows < 1 || threads < 1) {
    throw std::invalid_argument("batch_rows and threads must be positive");
  }
  const std::size_t count_items =
    checked_elements(static_cast<std::size_t>(n_eps),
                     static_cast<std::size_t>(n));
  const std::size_t count_bytes = checked_bytes(count_items, sizeof(int));
  DBSCAN_CUDA_TRY(
    cudaMemsetAsync(counts, 0, count_bytes, stream));

  for (int row_start = 0; row_start < n;) {
    const int rows = std::min(batch_rows, n - row_start);
    const int blocks = static_cast<int>(
      (static_cast<std::int64_t>(rows) + kTiledDistanceRows - 1) /
      kTiledDistanceRows);
    tiled_neighborhood_kernel<false, std::uint8_t>
      <<<blocks, kThreadsPerBlock, 0, stream>>>(data,
                                                n,
                                                d,
                                                eps_squared,
                                                n_eps,
                                                counts,
                                                nullptr,
                                                nullptr,
                                                nullptr,
                                                nullptr,
                                                row_start,
                                                rows);
    row_start += rows;
  }

  const int blocks = static_cast<int>(
    (static_cast<std::int64_t>(n) + threads - 1) / threads);
  cumulative_counts_kernel<<<blocks, threads, 0, stream>>>(
    counts, n, n_eps);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_build_adjacency_tiled(const float* data,
                                  int n,
                                  int d,
                                  const float* eps_squared,
                                  int n_eps,
                                  const int* row_offsets,
                                  int* column_indices,
                                  void* edge_levels,
                                  ParameterIndexStorage edge_storage,
                                  int batch_rows,
                                  unsigned long long* build_error,
                                  cudaStream_t stream)
{
  if (batch_rows < 1 || build_error == nullptr) {
    throw std::invalid_argument(
      "batch_rows must be positive and build_error must not be null");
  }
  DBSCAN_CUDA_TRY(
    cudaMemsetAsync(build_error, 0, sizeof(unsigned long long), stream));
  switch (edge_storage) {
    case ParameterIndexStorage::kUint8:
      launch_build_tiled_typed<std::uint8_t>(data,
                                             n,
                                             d,
                                             eps_squared,
                                             n_eps,
                                             row_offsets,
                                             column_indices,
                                             edge_levels,
                                             batch_rows,
                                             build_error,
                                             stream);
      return;
    case ParameterIndexStorage::kUint16:
      launch_build_tiled_typed<std::uint16_t>(data,
                                              n,
                                              d,
                                              eps_squared,
                                              n_eps,
                                              row_offsets,
                                              column_indices,
                                              edge_levels,
                                              batch_rows,
                                              build_error,
                                              stream);
      return;
    case ParameterIndexStorage::kInt32:
      launch_build_tiled_typed<std::int32_t>(data,
                                             n,
                                             d,
                                             eps_squared,
                                             n_eps,
                                             row_offsets,
                                             column_indices,
                                             edge_levels,
                                             batch_rows,
                                             build_error,
                                             stream);
      return;
  }
  throw std::logic_error("unknown edge-level storage");
}

} // namespace detail
} // namespace dbscan_multi
