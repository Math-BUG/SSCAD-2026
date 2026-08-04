/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Independent brute-force epsilon-neighborhood implementation. It follows the
 * two-pass degree/CSR shape used by cuML, but depends only on CUDA Runtime and
 * the CUB distribution shipped with the CUDA Toolkit.
 */
#include "internal.cuh"

#include "dbscan_common.cuh"

#include <cub/device/device_scan.cuh>
#include <cub/iterator/transform_input_iterator.cuh>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace dbscan_multi {
namespace detail {
namespace {

__device__ __forceinline__ float squared_distance_with_cutoff(const float* data,
                                                               int lhs,
                                                               int rhs,
                                                               int dimensions,
                                                               float cutoff)
{
  float sum          = 0.0f;
  const std::int64_t lhs_base = static_cast<std::int64_t>(lhs) * dimensions;
  const std::int64_t rhs_base = static_cast<std::int64_t>(rhs) * dimensions;
  for (int feature = 0; feature < dimensions; ++feature) {
    const float delta = data[lhs_base + feature] - data[rhs_base + feature];
    sum += delta * delta;
    if (sum > cutoff) { break; }
  }
  return sum;
}

__device__ __forceinline__ int first_compatible_eps(float distance_squared,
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

inline constexpr int kTriangularTileSide = 16;

__host__ __device__ __forceinline__ std::uint64_t upper_pair_index_fixed_eps(
  int row,
  int column,
  int n)
{
  return static_cast<std::uint64_t>(row) *
           static_cast<std::uint64_t>(2LL * n - row - 1) / 2ULL +
         static_cast<std::uint64_t>(column - row - 1);
}

__device__ __forceinline__ std::uint64_t upper_tile_row_offset(int tile_row,
                                                               int tile_count)
{
  return static_cast<std::uint64_t>(tile_row) * tile_count -
         static_cast<std::uint64_t>(tile_row) * (tile_row - 1) / 2ULL;
}

__device__ __forceinline__ void decode_upper_tile(std::uint64_t tile_index,
                                                   int tile_count,
                                                   int* tile_row,
                                                   int* tile_column)
{
  int low  = 0;
  int high = tile_count;
  while (low + 1 < high) {
    const int middle = low + (high - low) / 2;
    if (upper_tile_row_offset(middle, tile_count) <= tile_index) {
      low = middle;
    } else {
      high = middle;
    }
  }
  const std::uint64_t row_offset = upper_tile_row_offset(low, tile_count);
  *tile_row                      = low;
  *tile_column = low + static_cast<int>(tile_index - row_offset);
}

__global__ void initialize_fixed_eps_counts_kernel(int* counts, int n)
{
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t row =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < n;
       row += stride) {
    // DBSCAN includes the point itself in its epsilon-neighborhood.
    counts[row] = 1;
  }
}

__global__ void count_fixed_eps_triangular_kernel(const float* data,
                                                   int n,
                                                   int dimensions,
                                                   float eps_squared,
                                                   int* counts,
                                                   std::uint32_t* pair_bits,
                                                   std::uint64_t tile_count_total,
                                                   int tile_count)
{
  __shared__ int shared_tile_row;
  __shared__ int shared_tile_column;

  for (std::uint64_t tile_index = blockIdx.x;
       tile_index < tile_count_total;
       tile_index += gridDim.x) {
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      decode_upper_tile(
        tile_index, tile_count, &shared_tile_row, &shared_tile_column);
    }
    __syncthreads();

    const int row = shared_tile_row * kTriangularTileSide + threadIdx.y;
    const int column =
      shared_tile_column * kTriangularTileSide + threadIdx.x;
    if (row < n && column < n && row < column) {
      const float distance =
        squared_distance_with_cutoff(data, row, column, dimensions, eps_squared);
      if (distance <= eps_squared) {
        atomicAdd(counts + row, 1);
        atomicAdd(counts + column, 1);
        if (pair_bits != nullptr) {
          const std::uint64_t pair_index =
            upper_pair_index_fixed_eps(row, column, n);
          atomicOr(pair_bits + pair_index / 32ULL,
                   std::uint32_t{1} << (pair_index & 31ULL));
        }
      }
    }
    __syncthreads();
  }
}

template <bool UseBitset>
__global__ void build_fixed_eps_triangular_kernel(
  const float* data,
  int n,
  int dimensions,
  float eps_squared,
  const std::uint32_t* pair_bits,
  const int* row_offsets,
  int* column_indices,
  int* write_positions,
  unsigned long long* build_error,
  std::uint64_t tile_count_total,
  int tile_count)
{
  __shared__ int shared_tile_row;
  __shared__ int shared_tile_column;

  for (std::uint64_t tile_index = blockIdx.x;
       tile_index < tile_count_total;
       tile_index += gridDim.x) {
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      decode_upper_tile(
        tile_index, tile_count, &shared_tile_row, &shared_tile_column);
    }
    __syncthreads();

    const int row = shared_tile_row * kTriangularTileSide + threadIdx.y;
    const int column =
      shared_tile_column * kTriangularTileSide + threadIdx.x;
    if (row < n && column < n && row < column) {
      bool is_neighbor = false;
      if constexpr (UseBitset) {
        const std::uint64_t pair_index =
          upper_pair_index_fixed_eps(row, column, n);
        is_neighbor =
          (pair_bits[pair_index / 32ULL] &
           (std::uint32_t{1} << (pair_index & 31ULL))) != 0;
      } else {
        const float distance = squared_distance_with_cutoff(
          data, row, column, dimensions, eps_squared);
        is_neighbor = distance <= eps_squared;
      }
      if (is_neighbor) {
        const int row_position = atomicAdd(write_positions + row, 1);
        const int column_position = atomicAdd(write_positions + column, 1);
        const bool row_position_valid = row_position < row_offsets[row + 1];
        const bool column_position_valid =
          column_position < row_offsets[column + 1];
        if (row_position_valid) { column_indices[row_position] = column; }
        if (column_position_valid) { column_indices[column_position] = row; }
        if (!row_position_valid || !column_position_valid) {
          atomicExch(build_error, 1ULL);
        }
      }
    }
    __syncthreads();
  }
}

__global__ void verify_fixed_eps_write_positions_kernel(
  const int* row_offsets,
  const int* write_positions,
  int n,
  unsigned long long* build_error)
{
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t row =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < n;
       row += stride) {
    if (write_positions[row] != row_offsets[row + 1]) {
      atomicAdd(build_error, 1ULL);
    }
  }
}

inline dim3 triangular_pair_block()
{
  return dim3(kTriangularTileSide, kTriangularTileSide, 1);
}

inline int triangular_pair_grid_blocks(int n)
{
  const int tiles = (n + kTriangularTileSide - 1) / kTriangularTileSide;
  const std::uint64_t total =
    static_cast<std::uint64_t>(tiles) * (tiles + 1ULL) / 2ULL;
  return static_cast<int>(std::min<std::uint64_t>(65535ULL, total));
}

__global__ void count_neighbors_kernel(const float* data,
                                       int n,
                                       int dimensions,
                                       const float* eps_squared,
                                       int n_eps,
                                       int* counts,
                                       int row_start,
                                       int row_count)
{
  const std::int64_t local_row =
    static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local_row >= row_count) { return; }
  const int row =
    static_cast<int>(static_cast<std::int64_t>(row_start) + local_row);

  // This row is owned by one thread. Before the prefix pass these locations
  // are a histogram of first_eps_index, so no atomics or E*N boolean matrix
  // are needed.
  for (int eps_index = 0; eps_index < n_eps; ++eps_index) {
    counts[static_cast<std::size_t>(eps_index) * n + row] = 0;
  }

  const float max_eps_squared = eps_squared[n_eps - 1];
  for (int column = 0; column < n; ++column) {
    const float distance =
      squared_distance_with_cutoff(data, row, column, dimensions, max_eps_squared);
    if (distance > max_eps_squared) { continue; }
    const int first_eps = first_compatible_eps(distance, eps_squared, n_eps);
    if (first_eps < n_eps) {
      ++counts[static_cast<std::size_t>(first_eps) * n + row];
    }
  }

  int cumulative = 0;
  for (int eps_index = 0; eps_index < n_eps; ++eps_index) {
    const std::size_t offset = static_cast<std::size_t>(eps_index) * n + row;
    cumulative += counts[offset];
    counts[offset] = cumulative;
  }
}

__global__ void sum_degrees_kernel(const int* degree, int n, unsigned long long* total)
{
  __shared__ unsigned long long warp_totals[32];

  unsigned long long local = 0;
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t index =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n;
       index += stride) {
    local += static_cast<unsigned long long>(degree[index]);
  }

  const int lane_id        = threadIdx.x & 31;
  const int warp_id        = threadIdx.x >> 5;
  const int warp_remaining = static_cast<int>(blockDim.x) - warp_id * 32;
  const int threads_here   = warp_remaining < 32 ? warp_remaining : 32;
  const unsigned warp_mask = __activemask();
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned long long other =
      __shfl_down_sync(warp_mask, local, offset);
    if (lane_id + offset < threads_here) { local += other; }
  }
  if (lane_id == 0) { warp_totals[warp_id] = local; }
  __syncthreads();

  if (warp_id == 0) {
    const int warp_count = (static_cast<int>(blockDim.x) + 31) / 32;
    unsigned long long block_total = lane_id < warp_count
                                       ? warp_totals[lane_id]
                                       : 0ULL;
    const int first_warp_threads =
      static_cast<int>(blockDim.x) < 32 ? static_cast<int>(blockDim.x) : 32;
    const unsigned first_warp_mask = __activemask();
    for (int offset = 16; offset > 0; offset >>= 1) {
      const unsigned long long other =
        __shfl_down_sync(first_warp_mask, block_total, offset);
      if (lane_id + offset < first_warp_threads) { block_total += other; }
    }
    if (lane_id == 0 && block_total != 0) { atomicAdd(total, block_total); }
  }
}

template <typename ParameterIndex>
__global__ void build_adjacency_kernel(const float* data,
                                       int n,
                                       int dimensions,
                                       const float* eps_squared,
                                       int n_eps,
                                       const int* row_offsets,
                                       int* column_indices,
                                       ParameterIndex* edge_levels,
                                       int row_start,
                                       int row_count)
{
  const std::int64_t local_row =
    static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local_row >= row_count) { return; }
  const int row = static_cast<int>(
    static_cast<std::int64_t>(row_start) + local_row);
  int write_position          = row_offsets[row];
  const float max_eps_squared = eps_squared[n_eps - 1];

  for (int column = 0; column < n; ++column) {
    if (column == row) { continue; }
    const float distance =
      squared_distance_with_cutoff(data, row, column, dimensions, max_eps_squared);
    if (distance > max_eps_squared) { continue; }
    const int first_eps = first_compatible_eps(distance, eps_squared, n_eps);
    if (first_eps < n_eps) {
      column_indices[write_position] = column;
      if (edge_levels != nullptr) {
        edge_levels[write_position] = static_cast<ParameterIndex>(first_eps);
      }
      ++write_position;
    }
  }
}

struct SubtractSelfNeighbor {
  __host__ __device__ int operator()(int inclusive_degree) const
  {
    return inclusive_degree - 1;
  }
};

template <typename ParameterIndex>
void launch_build_typed(const float* data,
                        int n,
                        int d,
                        const float* eps_squared,
                        int n_eps,
                        const int* row_offsets,
                        int* column_indices,
                        void* edge_levels,
                        int batch_rows,
                        int threads,
                        cudaStream_t stream)
{
  auto* typed_levels = static_cast<ParameterIndex*>(edge_levels);
  for (int row_start = 0; row_start < n;) {
    const int rows   = std::min(batch_rows, n - row_start);
    const int blocks = static_cast<int>(
      (static_cast<std::int64_t>(rows) + threads - 1) / threads);
    build_adjacency_kernel<<<blocks, threads, 0, stream>>>(data,
                                                           n,
                                                           d,
                                                           eps_squared,
                                                           n_eps,
                                                           row_offsets,
                                                           column_indices,
                                                           typed_levels,
                                                           row_start,
                                                           rows);
    row_start += rows;
  }
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

} // namespace

std::size_t fixed_eps_pair_bitset_bytes(int n)
{
  if (n < 1) { throw std::invalid_argument("n must be positive"); }
  const std::size_t pairs =
    static_cast<std::size_t>(n) * static_cast<std::size_t>(n - 1) / 2;
  const std::size_t words = (pairs + 31) / 32;
  return words * sizeof(std::uint32_t);
}

void launch_count_neighbors_fixed_eps_triangular_direct(
  const float* data,
  int n,
  int d,
  float eps_squared,
  int* counts,
  std::uint32_t* pair_bits,
  std::size_t pair_bit_words,
  int threads,
  cudaStream_t stream)
{
  if (n < 1 || d < 1 || threads < 1) {
    throw std::invalid_argument("n, d, and threads must be positive");
  }
  const int row_blocks = static_cast<int>(std::min<std::int64_t>(
    65535, (static_cast<std::int64_t>(n) + threads - 1) / threads));
  initialize_fixed_eps_counts_kernel<<<row_blocks, threads, 0, stream>>>(
    counts, n);
  if (pair_bits != nullptr) {
    const std::size_t required_words =
      (static_cast<std::size_t>(n) * static_cast<std::size_t>(n - 1) / 2 + 31) /
      32;
    if (pair_bit_words < required_words) {
      throw std::invalid_argument("fixed-eps pair bitset is too small");
    }
    DBSCAN_CUDA_TRY(cudaMemsetAsync(
      pair_bits, 0, required_words * sizeof(std::uint32_t), stream));
  }

  const int tile_count =
    (n + kTriangularTileSide - 1) / kTriangularTileSide;
  const std::uint64_t tile_count_total =
    static_cast<std::uint64_t>(tile_count) * (tile_count + 1ULL) / 2ULL;
  count_fixed_eps_triangular_kernel
    <<<triangular_pair_grid_blocks(n), triangular_pair_block(), 0, stream>>>(
      data,
      n,
      d,
      eps_squared,
      counts,
      pair_bits,
      tile_count_total,
      tile_count);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_build_adjacency_fixed_eps_triangular_direct(
  const float* data,
  int n,
  int d,
  float eps_squared,
  const std::uint32_t* pair_bits,
  std::size_t pair_bit_words,
  const int* row_offsets,
  int* column_indices,
  int* write_positions,
  unsigned long long* build_error,
  int threads,
  cudaStream_t stream)
{
  if (n < 1 || d < 1 || threads < 1 || write_positions == nullptr ||
      build_error == nullptr) {
    throw std::invalid_argument("invalid fixed-eps CSR build arguments");
  }
  const std::size_t required_words =
    (static_cast<std::size_t>(n) * static_cast<std::size_t>(n - 1) / 2 + 31) /
    32;
  if (pair_bits != nullptr && pair_bit_words < required_words) {
    throw std::invalid_argument("fixed-eps pair bitset is too small");
  }
  DBSCAN_CUDA_TRY(cudaMemcpyAsync(write_positions,
                                  row_offsets,
                                  static_cast<std::size_t>(n) * sizeof(int),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
  DBSCAN_CUDA_TRY(
    cudaMemsetAsync(build_error, 0, sizeof(unsigned long long), stream));

  const int tile_count =
    (n + kTriangularTileSide - 1) / kTriangularTileSide;
  const std::uint64_t tile_count_total =
    static_cast<std::uint64_t>(tile_count) * (tile_count + 1ULL) / 2ULL;
  if (pair_bits != nullptr) {
    build_fixed_eps_triangular_kernel<true>
      <<<triangular_pair_grid_blocks(n), triangular_pair_block(), 0, stream>>>(
        data,
        n,
        d,
        eps_squared,
        pair_bits,
        row_offsets,
        column_indices,
        write_positions,
        build_error,
        tile_count_total,
        tile_count);
  } else {
    build_fixed_eps_triangular_kernel<false>
      <<<triangular_pair_grid_blocks(n), triangular_pair_block(), 0, stream>>>(
        data,
        n,
        d,
        eps_squared,
        nullptr,
        row_offsets,
        column_indices,
        write_positions,
        build_error,
        tile_count_total,
        tile_count);
  }
  DBSCAN_CUDA_TRY(cudaGetLastError());
  const int row_blocks = static_cast<int>(std::min<std::int64_t>(
    65535, (static_cast<std::int64_t>(n) + threads - 1) / threads));
  verify_fixed_eps_write_positions_kernel<<<row_blocks, threads, 0, stream>>>(
    row_offsets, write_positions, n, build_error);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

std::size_t scan_temp_storage_bytes_excluding_self(const int* inclusive_degree,
                                                   int* row_offsets,
                                                   int n,
                                                   cudaStream_t stream)
{
  using DegreeIterator = cub::TransformInputIterator<
    int, SubtractSelfNeighbor, const int*>;
  DegreeIterator degree_without_self(inclusive_degree, SubtractSelfNeighbor{});
  std::size_t bytes = 0;
  DBSCAN_CUDA_TRY(cub::DeviceScan::InclusiveSum(
    nullptr, bytes, degree_without_self, row_offsets + 1, n, stream));
  return bytes;
}

void inclusive_scan_degrees_excluding_self(const int* inclusive_degree,
                                           int* row_offsets,
                                           int n,
                                           void* temporary_storage,
                                           std::size_t temporary_storage_bytes,
                                           cudaStream_t stream)
{
  using DegreeIterator = cub::TransformInputIterator<
    int, SubtractSelfNeighbor, const int*>;
  DegreeIterator degree_without_self(inclusive_degree, SubtractSelfNeighbor{});
  DBSCAN_CUDA_TRY(cudaMemsetAsync(row_offsets, 0, sizeof(int), stream));
  DBSCAN_CUDA_TRY(cub::DeviceScan::InclusiveSum(temporary_storage,
                                                temporary_storage_bytes,
                                                degree_without_self,
                                                row_offsets + 1,
                                                n,
                                                stream));
}

void launch_count_neighbors_direct(const float* data,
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
  for (int row_start = 0; row_start < n;) {
    const int rows   = std::min(batch_rows, n - row_start);
    const int blocks = static_cast<int>(
      (static_cast<std::int64_t>(rows) + threads - 1) / threads);
    count_neighbors_kernel<<<blocks, threads, 0, stream>>>(
      data, n, d, eps_squared, n_eps, counts, row_start, rows);
    row_start += rows;
  }
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_sum_degrees(const int* degree,
                        int n,
                        unsigned long long* total,
                        int threads,
                        cudaStream_t stream)
{
  DBSCAN_CUDA_TRY(cudaMemsetAsync(total, 0, sizeof(unsigned long long), stream));
  const int blocks = static_cast<int>(std::min<std::int64_t>(
    65535, (static_cast<std::int64_t>(n) + threads - 1) / threads));
  sum_degrees_kernel<<<blocks, threads, 0, stream>>>(degree, n, total);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_build_adjacency_direct(const float* data,
                                   int n,
                                   int d,
                                   const float* eps_squared,
                                   int n_eps,
                                   const int* row_offsets,
                                   int* column_indices,
                                   void* edge_levels,
                                   ParameterIndexStorage edge_storage,
                                   int batch_rows,
                                   int threads,
                                   cudaStream_t stream)
{
  switch (edge_storage) {
    case ParameterIndexStorage::kUint8:
      launch_build_typed<std::uint8_t>(data,
                                       n,
                                       d,
                                       eps_squared,
                                       n_eps,
                                       row_offsets,
                                       column_indices,
                                       edge_levels,
                                       batch_rows,
                                       threads,
                                       stream);
      return;
    case ParameterIndexStorage::kUint16:
      launch_build_typed<std::uint16_t>(data,
                                        n,
                                        d,
                                        eps_squared,
                                        n_eps,
                                        row_offsets,
                                        column_indices,
                                        edge_levels,
                                        batch_rows,
                                        threads,
                                        stream);
      return;
    case ParameterIndexStorage::kInt32:
      launch_build_typed<std::int32_t>(data,
                                       n,
                                       d,
                                       eps_squared,
                                       n_eps,
                                       row_offsets,
                                       column_indices,
                                       edge_levels,
                                       batch_rows,
                                       threads,
                                       stream);
      return;
  }
  throw std::logic_error("unknown edge level storage");
}

} // namespace detail
} // namespace dbscan_multi
