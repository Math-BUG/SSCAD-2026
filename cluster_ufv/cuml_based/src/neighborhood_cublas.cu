/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Batched L2-squared epsilon-neighborhood backend. A row tile is multiplied
 * by the complete input through cuBLAS and immediately classified:
 *
 *   ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i^T x_j.
 *
 * Only tile_rows x N dot products are resident. FP32 pedantic GEMM disables
 * implicit TF32. Numerically ambiguous classifications are recomputed from
 * coordinate differences before a first-epsilon level is emitted.
 */
#include "internal.cuh"

#include "dbscan_common.cuh"
#include "workspace.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace dbscan_multi {
namespace detail {
namespace {

void cublas_check(cublasStatus_t status,
                  const char* expression,
                  const char* file,
                  int line)
{
  if (status == CUBLAS_STATUS_SUCCESS) { return; }
  throw CudaError(std::string{"cuBLAS failure at "} + file + ":" +
                  std::to_string(line) + " while evaluating " + expression +
                  ": status=" + std::to_string(static_cast<int>(status)));
}

#define DBSCAN_CUBLAS_TRY(expression) \
  ::dbscan_multi::detail::cublas_check( \
    (expression), #expression, __FILE__, __LINE__)

class ThreadLocalCublasHandle {
 public:
  ThreadLocalCublasHandle() = default;

  ~ThreadLocalCublasHandle()
  {
    if (handle_ != nullptr) { cublasDestroy(handle_); }
  }

  ThreadLocalCublasHandle(const ThreadLocalCublasHandle&) = delete;
  ThreadLocalCublasHandle& operator=(const ThreadLocalCublasHandle&) = delete;

  cublasHandle_t get(cudaStream_t stream)
  {
    int current_device = 0;
    DBSCAN_CUDA_TRY(cudaGetDevice(&current_device));
    if (handle_ == nullptr || current_device != device_) {
      if (handle_ != nullptr) {
        cublasDestroy(handle_);
        handle_ = nullptr;
      }
      DBSCAN_CUBLAS_TRY(cublasCreate(&handle_));
      device_ = current_device;
      stream_is_configured_ = false;
      fixed_state_is_configured_ = false;
    }
    if (!fixed_state_is_configured_) {
      // CUBLAS_COMPUTE_32F_PEDANTIC below is the primary TF32 guard; the
      // handle mode also protects any legacy path from changing arithmetic.
      DBSCAN_CUBLAS_TRY(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
      DBSCAN_CUBLAS_TRY(
        cublasSetAtomicsMode(handle_, CUBLAS_ATOMICS_NOT_ALLOWED));
      fixed_state_is_configured_ = true;
    }
    if (!stream_is_configured_ || stream != stream_) {
      DBSCAN_CUBLAS_TRY(cublasSetStream(handle_, stream));
      stream_ = stream;
      stream_is_configured_ = true;
    }
    return handle_;
  }

 private:
  cublasHandle_t handle_ = nullptr;
  int device_            = -1;
  cudaStream_t stream_    = nullptr;
  bool stream_is_configured_      = false;
  bool fixed_state_is_configured_ = false;
};

cublasHandle_t cached_cublas_handle(cudaStream_t stream)
{
  thread_local ThreadLocalCublasHandle cached;
  return cached.get(stream);
}

int launch_blocks(std::int64_t items, int threads)
{
  const std::int64_t requested = (items + threads - 1) / threads;
  return static_cast<int>(std::min<std::int64_t>(requested, 65535));
}

constexpr int kWarpSize = 32;

int warp_aligned_threads(int requested_threads)
{
  const int clamped = std::min(requested_threads, 1024);
  return std::max(
    kWarpSize,
    ((clamped + kWarpSize - 1) / kWarpSize) * kWarpSize);
}

struct DeviceLaunchLimits {
  std::size_t shared_memory_per_block = 0;
  int max_grid_x                      = 0;
};

DeviceLaunchLimits current_device_launch_limits()
{
  int device = 0;
  DBSCAN_CUDA_TRY(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  DBSCAN_CUDA_TRY(cudaGetDeviceProperties(&properties, device));
  DeviceLaunchLimits limits;
  limits.shared_memory_per_block = properties.sharedMemPerBlock;
  limits.max_grid_x              = properties.maxGridSize[0];
  return limits;
}

void validate_tile_buffers(int n,
                           int d,
                           int n_eps,
                           int row_start,
                           int row_count,
                           int column_start,
                           int column_count,
                           int threads,
                           std::size_t dot_product_items)
{
  if (n < 1 || d < 1 || n_eps < 1 || threads < 1) {
    throw std::invalid_argument(
      "N, D, n_eps, and threads must be positive for the cuBLAS backend");
  }
  if (row_start < 0 || row_count < 1 || row_start > n - row_count) {
    throw std::invalid_argument("invalid cuBLAS distance row tile");
  }
  if (column_start < 0 || column_count < 1 ||
      column_start > n - column_count) {
    throw std::invalid_argument("invalid cuBLAS distance column tile");
  }
  const std::size_t required =
    checked_elements(static_cast<std::size_t>(row_count),
                     static_cast<std::size_t>(column_count));
  if (dot_product_items < required) {
    throw std::invalid_argument("cuBLAS dot-product tile buffer is too small");
  }
}

__global__ void squared_norms_kernel(const float* data,
                                     int n,
                                     int dimensions,
                                     float* squared_norms)
{
  const int lane          = threadIdx.x & (kWarpSize - 1);
  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warps_per_block = blockDim.x / kWarpSize;
  const std::int64_t first_warp =
    static_cast<std::int64_t>(blockIdx.x) * warps_per_block +
    warp_in_block;
  const std::int64_t warp_stride =
    static_cast<std::int64_t>(gridDim.x) * warps_per_block;

  for (std::int64_t row = first_warp;
       row < n;
       row += warp_stride) {
    float sum = 0.0f;
    const std::int64_t base = row * dimensions;
    // Adjacent lanes read adjacent features. This keeps the input transaction
    // coalesced while exposing enough parallelism for high-dimensional rows.
    for (int feature = lane; feature < dimensions; feature += kWarpSize) {
      const float value = data[base + feature];
      sum = fmaf(value, value, sum);
    }
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      sum += __shfl_down_sync(0xffffffffU, sum, offset);
    }
    if (lane == 0) { squared_norms[row] = sum; }
  }
}

__device__ __forceinline__ int first_compatible_eps_cublas(
  float distance_squared, const float* eps_squared, int n_eps)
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

__device__ __forceinline__ float direct_squared_distance(
  const float* data,
  int lhs,
  int rhs,
  int dimensions,
  float max_eps_squared)
{
  const std::int64_t lhs_base =
    static_cast<std::int64_t>(lhs) * dimensions;
  const std::int64_t rhs_base =
    static_cast<std::int64_t>(rhs) * dimensions;
  float sum = 0.0f;
  for (int feature = 0; feature < dimensions; ++feature) {
    const float delta = data[lhs_base + feature] -
                        data[rhs_base + feature];
    sum = fmaf(delta, delta, sum);
    if (sum > max_eps_squared) { break; }
  }
  return sum;
}

__device__ __forceinline__ int classify_dot_product(
  const float* data,
  const float* squared_norms,
  float dot_product,
  int row,
  int column,
  int dimensions,
  const float* eps_squared,
  int n_eps)
{
  const float norm_sum = squared_norms[row] + squared_norms[column];
  float distance_squared = norm_sum - 2.0f * dot_product;

  // A conservative FP32 cancellation bound. When a candidate lies within
  // this bound of either adjacent epsilon boundary, direct L2 recomputation
  // decides the level. Negative values also take that path instead of being
  // blindly accepted as zero-distance neighbors.
  const float magnitude =
    fmaxf(fabsf(squared_norms[row]) + fabsf(squared_norms[column]) +
            2.0f * fabsf(dot_product),
          1.0f);
  const float relative_bound =
    fminf(0.5f,
          8.0f * FLT_EPSILON *
            static_cast<float>(dimensions));
  const float error_bound = relative_bound * magnitude;

  bool refine = !isfinite(distance_squared) || distance_squared < 0.0f;
  int level   = n_eps;
  if (!refine) {
    // Clamp signed zero/small representational residue before searching.
    if (distance_squared == 0.0f) { distance_squared = 0.0f; }
    level = first_compatible_eps_cublas(
      distance_squared, eps_squared, n_eps);
    if (level < n_eps &&
        fabsf(distance_squared - eps_squared[level]) <= error_bound) {
      refine = true;
    }
    if (level > 0 &&
        fabsf(distance_squared - eps_squared[level - 1]) <= error_bound) {
      refine = true;
    }
  }

  if (refine) {
    distance_squared = direct_squared_distance(data,
                                               row,
                                               column,
                                               dimensions,
                                               eps_squared[n_eps - 1]);
    // fmaxf(NaN, 0) returns the numeric operand. Preserve the no-edge sentinel
    // for non-finite input/overflow instead of accidentally turning NaN into a
    // zero-distance neighbor.
    if (!isfinite(distance_squared)) { return n_eps; }
    // The direct sum is non-negative for finite input, but retain an explicit
    // clamp so a tiny negative cannot escape if compiler arithmetic changes.
    distance_squared = fmaxf(distance_squared, 0.0f);
    level = first_compatible_eps_cublas(
      distance_squared, eps_squared, n_eps);
  }
  return level;
}

void launch_dot_product_tile(cublasHandle_t handle,
                             const float* data,
                             int n,
                             int d,
                             int row_start,
                             int row_count,
                             int column_start,
                             int column_count,
                             float* dot_products)
{
  constexpr float alpha = 1.0f;
  constexpr float beta  = 0.0f;
  const float* row_tile =
    data + checked_elements(static_cast<std::size_t>(row_start),
                            static_cast<std::size_t>(d));
  const float* column_tile =
    data + checked_elements(static_cast<std::size_t>(column_start),
                            static_cast<std::size_t>(d));

  // Row-major X[N,D] is column-major X^T[D,N]. The result is column-major
  // [column_count,row_count], which has exactly the desired row-major
  // [row_count,column_count] byte layout.
  DBSCAN_CUBLAS_TRY(cublasGemmEx(handle,
                                 CUBLAS_OP_T,
                                 CUBLAS_OP_N,
                                 column_count,
                                 row_count,
                                 d,
                                 &alpha,
                                 column_tile,
                                 CUDA_R_32F,
                                 d,
                                 row_tile,
                                 CUDA_R_32F,
                                 d,
                                 &beta,
                                 dot_products,
                                 CUDA_R_32F,
                                 column_count,
                                 CUBLAS_COMPUTE_32F_PEDANTIC,
                                 CUBLAS_GEMM_DEFAULT));
}

__global__ void classify_first_eps_kernel(const float* data,
                                          int n,
                                          int dimensions,
                                          const float* squared_norms,
                                          const float* dot_products,
                                          const float* eps_squared,
                                          int n_eps,
                                          int row_start,
                                          int row_count,
                                          int column_start,
                                          int column_count,
                                          int* first_eps)
{
  (void)n;
  for (int local_row = blockIdx.y;
       local_row < row_count;
       local_row += gridDim.y) {
    const int row       = row_start + local_row;
    const std::size_t tile_row_offset =
      static_cast<std::size_t>(local_row) * column_count;
    for (int local_column =
           static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         local_column < column_count;
         local_column += blockDim.x * gridDim.x) {
      const int column = column_start + local_column;
      const std::size_t index =
        tile_row_offset + static_cast<std::size_t>(local_column);
      first_eps[index] =
        row < column
          ? classify_dot_product(data,
                                 squared_norms,
                                 dot_products[index],
                                 row,
                                 column,
                                 dimensions,
                                 eps_squared,
                                 n_eps)
          : n_eps;
    }
  }
}

__device__ __forceinline__ void warp_aggregated_add(int* destination,
                                                    int key)
{
  const unsigned int active_lanes = __activemask();
  const unsigned int peers = __match_any_sync(active_lanes, key);
  const int leader_lane = __ffs(static_cast<int>(peers)) - 1;
  if ((threadIdx.x & (kWarpSize - 1)) == leader_lane) {
    atomicAdd(destination, __popc(peers));
  }
}

__global__ void classify_count_shared_kernel(const float* data,
                                             int n,
                                             int dimensions,
                                             const float* squared_norms,
                                             const float* dot_products,
                                             const float* eps_squared,
                                             int n_eps,
                                             int* histogram_counts,
                                             int row_start,
                                             int row_count)
{
  extern __shared__ int row_histogram[];
  for (int local_row = blockIdx.x;
       local_row < row_count;
       local_row += gridDim.x) {
    for (int eps_index = threadIdx.x;
         eps_index < n_eps;
         eps_index += blockDim.x) {
      row_histogram[eps_index] = 0;
    }
    __syncthreads();

    const int row       = row_start + local_row;
    const std::size_t dot_row_offset =
      static_cast<std::size_t>(local_row) * n;
    for (int column = threadIdx.x; column < n; column += blockDim.x) {
      const int level =
        classify_dot_product(data,
                             squared_norms,
                             dot_products[dot_row_offset + column],
                             row,
                             column,
                             dimensions,
                             eps_squared,
                             n_eps);
      if (level < n_eps) {
        // Threads in a warp commonly choose the same level. Coalescing those
        // votes before the shared-memory atomic removes the dense-graph
        // hotspot without changing the exact histogram.
        warp_aggregated_add(row_histogram + level, level);
      }
    }
    __syncthreads();

    for (int eps_index = threadIdx.x;
         eps_index < n_eps;
         eps_index += blockDim.x) {
      histogram_counts[static_cast<std::size_t>(eps_index) * n + row] =
        row_histogram[eps_index];
    }
    __syncthreads();
  }
}

__global__ void classify_count_global_kernel(const float* data,
                                             int n,
                                             int dimensions,
                                             const float* squared_norms,
                                             const float* dot_products,
                                             const float* eps_squared,
                                             int n_eps,
                                             int* histogram_counts,
                                             int row_start,
                                             int row_count)
{
  for (int local_row = blockIdx.x;
       local_row < row_count;
       local_row += gridDim.x) {
    const int row = row_start + local_row;
    const std::size_t dot_row_offset =
      static_cast<std::size_t>(local_row) * n;
    for (int column = threadIdx.x; column < n; column += blockDim.x) {
      const int level =
        classify_dot_product(data,
                             squared_norms,
                             dot_products[dot_row_offset + column],
                             row,
                             column,
                             dimensions,
                             eps_squared,
                             n_eps);
      if (level < n_eps) {
        // This fallback is used when n_eps cannot fit in one CTA's shared
        // memory. Each CTA still owns one row, so matching only the epsilon
        // level is sufficient to aggregate the global updates safely.
        warp_aggregated_add(
          histogram_counts + static_cast<std::size_t>(level) * n + row,
          level);
      }
    }
  }
}

__global__ void cumulative_counts_cublas_kernel(int* counts,
                                                 int n,
                                                 int n_eps)
{
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t row =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < n;
       row += stride) {
    int cumulative = 0;
    for (int eps_index = 0; eps_index < n_eps; ++eps_index) {
      const std::size_t offset =
        static_cast<std::size_t>(eps_index) * n +
        static_cast<std::size_t>(row);
      cumulative += counts[offset];
      counts[offset] = cumulative;
    }
  }
}

template <typename ParameterIndex>
__global__ void classify_build_rows_kernel(const float* data,
                                           int n,
                                           int dimensions,
                                           const float* squared_norms,
                                           const float* dot_products,
                                           const float* eps_squared,
                                           int n_eps,
                                           const int* row_offsets,
                                           int* write_positions,
                                           int* column_indices,
                                           ParameterIndex* edge_levels,
                                           unsigned long long* build_error,
                                           int row_start,
                                           int row_count)
{
  __shared__ int row_write_position;

  for (int local_row = blockIdx.x;
       local_row < row_count;
       local_row += gridDim.x) {
    const int row = row_start + local_row;
    const int row_end = row_offsets[row + 1];
    if (threadIdx.x == 0) {
      row_write_position = row_offsets[row];
    }
    __syncthreads();

    const std::size_t dot_row_offset =
      static_cast<std::size_t>(local_row) * n;
    for (int column_base = 0;
         column_base < n;
         column_base += blockDim.x) {
      const int column = column_base + threadIdx.x;
      int level        = n_eps;
      if (column < n) {
        level = classify_dot_product(data,
                                     squared_norms,
                                     dot_products[dot_row_offset + column],
                                     row,
                                     column,
                                     dimensions,
                                     eps_squared,
                                     n_eps);
      }

      const bool emit = column < n && column != row && level < n_eps;
      const unsigned int emitted_lanes =
        __ballot_sync(0xffffffffU, emit);
      const int lane = threadIdx.x & (kWarpSize - 1);
      int warp_position = 0;
      if (lane == 0) {
        warp_position =
          atomicAdd(&row_write_position, __popc(emitted_lanes));
      }
      warp_position =
        __shfl_sync(0xffffffffU, warp_position, 0);

      if (emit) {
        const unsigned int lanes_before =
          lane == 0 ? 0U : ((1U << lane) - 1U);
        const int position =
          warp_position + __popc(emitted_lanes & lanes_before);
        if (position < row_end) {
          column_indices[position] = column;
          if (edge_levels != nullptr) {
            edge_levels[position] = static_cast<ParameterIndex>(level);
          }
        } else {
          atomicExch(build_error, 1ULL);
        }
      }
      // All warp reservations from this column chunk must reach the shared
      // counter before the next chunk starts.
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      write_positions[row] = row_write_position;
      if (row_write_position != row_end) {
        atomicExch(build_error, 1ULL);
      }
    }
    __syncthreads();
  }
}

template <typename ParameterIndex>
__global__ void classify_build_atomic_kernel(const float* data,
                                             int n,
                                             int dimensions,
                                             const float* squared_norms,
                                             const float* dot_products,
                                             const float* eps_squared,
                                             int n_eps,
                                             const int* row_offsets,
                                             int* write_positions,
                                             int* column_indices,
                                             ParameterIndex* edge_levels,
                                             unsigned long long* build_error,
                                             int row_start,
                                             int row_count)
{
  const std::int64_t items =
    static_cast<std::int64_t>(row_count) * n;
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t index =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < items;
       index += stride) {
    const int local_row = static_cast<int>(index / n);
    const int column    = static_cast<int>(index -
                                       static_cast<std::int64_t>(local_row) * n);
    const int row       = row_start + local_row;
    const int level = classify_dot_product(data,
                                           squared_norms,
                                           dot_products[index],
                                           row,
                                           column,
                                           dimensions,
                                           eps_squared,
                                           n_eps);
    if (column != row && level < n_eps) {
      const int position = atomicAdd(write_positions + row, 1);
      if (position < row_offsets[row + 1]) {
        column_indices[position] = column;
        if (edge_levels != nullptr) {
          edge_levels[position] = static_cast<ParameterIndex>(level);
        }
      } else {
        atomicExch(build_error, 1ULL);
      }
    }
  }
}

__global__ void verify_write_positions_kernel(const int* row_offsets,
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
      atomicExch(build_error, 1ULL);
    }
  }
}

template <typename ParameterIndex>
void launch_build_typed(cublasHandle_t handle,
                        const float* data,
                        int n,
                        int d,
                        const float* squared_norms,
                        const float* eps_squared,
                        int n_eps,
                        const int* row_offsets,
                        int* column_indices,
                        void* edge_levels,
                        int tile_rows,
                        int threads,
                        float* dot_products,
                        int* write_positions,
                        unsigned long long* build_error,
                        cudaStream_t stream)
{
  auto* typed_levels = static_cast<ParameterIndex*>(edge_levels);
  const DeviceLaunchLimits limits = current_device_launch_limits();
  const bool use_row_cta =
    threads >= kWarpSize && threads <= 1024 &&
    (threads % kWarpSize) == 0 && limits.max_grid_x > 0;
  for (int row_start = 0; row_start < n;) {
    const int rows = std::min(tile_rows, n - row_start);
    launch_dot_product_tile(
      handle, data, n, d, row_start, rows, 0, n, dot_products);
    if (use_row_cta) {
      const int row_blocks = std::min(rows, limits.max_grid_x);
      classify_build_rows_kernel
        <<<row_blocks, threads, 0, stream>>>(data,
                                             n,
                                             d,
                                             squared_norms,
                                             dot_products,
                                             eps_squared,
                                             n_eps,
                                             row_offsets,
                                             write_positions,
                                             column_indices,
                                             typed_levels,
                                             build_error,
                                             row_start,
                                             rows);
    } else {
      // Retain the original per-edge atomic path for unusual launch
      // configurations that cannot safely use full-warp CTA scans.
      const std::int64_t items =
        static_cast<std::int64_t>(rows) * n;
      classify_build_atomic_kernel
        <<<launch_blocks(items, threads), threads, 0, stream>>>(
          data,
          n,
          d,
          squared_norms,
          dot_products,
          eps_squared,
          n_eps,
          row_offsets,
          write_positions,
          column_indices,
          typed_levels,
          build_error,
          row_start,
          rows);
    }
    row_start += rows;
  }
}

} // namespace

void launch_compute_squared_norms_cublas(const float* data,
                                         int n,
                                         int d,
                                         float* squared_norms,
                                         int threads,
                                         cudaStream_t stream)
{
  if (data == nullptr || squared_norms == nullptr ||
      n < 1 || d < 1 || threads < 1) {
    throw std::invalid_argument(
      "invalid squared-norm arguments for the cuBLAS backend");
  }
  const int norm_threads = warp_aligned_threads(threads);
  const int warps_per_block = norm_threads / kWarpSize;
  const int norm_blocks = static_cast<int>(
    std::min<std::int64_t>(
      (static_cast<std::int64_t>(n) + warps_per_block - 1) /
        warps_per_block,
      65535));
  squared_norms_kernel
    <<<norm_blocks, norm_threads, 0, stream>>>(data, n, d, squared_norms);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_first_eps_tile_cublas(const float* data,
                                  int n,
                                  int d,
                                  const float* squared_norms,
                                  const float* eps_squared,
                                  int n_eps,
                                  int row_start,
                                  int row_count,
                                  int column_start,
                                  int column_count,
                                  int threads,
                                  float* dot_products,
                                  std::size_t dot_product_items,
                                  int* first_eps,
                                  std::size_t first_eps_items,
                                  cudaStream_t stream)
{
  validate_tile_buffers(n,
                        d,
                        n_eps,
                        row_start,
                        row_count,
                        column_start,
                        column_count,
                        threads,
                        dot_product_items);
  const std::size_t required =
    checked_elements(static_cast<std::size_t>(row_count),
                     static_cast<std::size_t>(column_count));
  if (data == nullptr || squared_norms == nullptr ||
      eps_squared == nullptr || dot_products == nullptr ||
      first_eps == nullptr || first_eps_items < required) {
    throw std::invalid_argument(
      "invalid first-epsilon tile buffers for the cuBLAS backend");
  }

  const cublasHandle_t handle = cached_cublas_handle(stream);
  launch_dot_product_tile(
    handle,
    data,
    n,
    d,
    row_start,
    row_count,
    column_start,
    column_count,
    dot_products);
  const int column_blocks = launch_blocks(column_count, threads);
  const int row_blocks = std::min(row_count, 65535);
  classify_first_eps_kernel
    <<<dim3(column_blocks, row_blocks), threads, 0, stream>>>(data,
                                                              n,
                                                              d,
                                                              squared_norms,
                                                              dot_products,
                                                              eps_squared,
                                                              n_eps,
                                                              row_start,
                                                              row_count,
                                                              column_start,
                                                              column_count,
                                                              first_eps);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_count_neighbors_cublas(const float* data,
                                   int n,
                                   int d,
                                   const float* squared_norms,
                                   const float* eps_squared,
                                   int n_eps,
                                   int* counts,
                                   int tile_rows,
                                   int threads,
                                   float* dot_products,
                                   std::size_t dot_product_items,
                                   cudaStream_t stream)
{
  validate_tile_buffers(n,
                        d,
                        n_eps,
                        0,
                        std::min(tile_rows, n),
                        0,
                        n,
                        threads,
                        dot_product_items);
  if (data == nullptr || squared_norms == nullptr ||
      eps_squared == nullptr || counts == nullptr ||
      dot_products == nullptr ||
      tile_rows < 1) {
    throw std::invalid_argument(
      "invalid count buffers for the cuBLAS backend");
  }
  const std::size_t count_items =
    checked_elements(static_cast<std::size_t>(n_eps),
                     static_cast<std::size_t>(n));
  DBSCAN_CUDA_TRY(cudaMemsetAsync(
    counts, 0, checked_bytes(count_items, sizeof(int)), stream));

  const cublasHandle_t handle = cached_cublas_handle(stream);
  const DeviceLaunchLimits limits = current_device_launch_limits();
  const std::size_t histogram_bytes =
    checked_bytes(static_cast<std::size_t>(n_eps), sizeof(int));
  const bool use_shared_histogram =
    histogram_bytes <= limits.shared_memory_per_block &&
    limits.max_grid_x > 0;
  for (int row_start = 0; row_start < n;) {
    const int rows = std::min(tile_rows, n - row_start);
    launch_dot_product_tile(
      handle, data, n, d, row_start, rows, 0, n, dot_products);
    const int row_blocks =
      std::min(rows, std::max(limits.max_grid_x, 1));
    if (use_shared_histogram) {
      classify_count_shared_kernel
        <<<row_blocks, threads, histogram_bytes, stream>>>(data,
                                                            n,
                                                            d,
                                                            squared_norms,
                                                            dot_products,
                                                            eps_squared,
                                                            n_eps,
                                                            counts,
                                                            row_start,
                                                            rows);
    } else {
      classify_count_global_kernel
        <<<row_blocks, threads, 0, stream>>>(data,
                                             n,
                                             d,
                                             squared_norms,
                                             dot_products,
                                             eps_squared,
                                             n_eps,
                                             counts,
                                             row_start,
                                             rows);
    }
    row_start += rows;
  }

  cumulative_counts_cublas_kernel
    <<<launch_blocks(n, threads), threads, 0, stream>>>(
      counts, n, n_eps);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_build_adjacency_cublas(const float* data,
                                   int n,
                                   int d,
                                   const float* squared_norms,
                                   const float* eps_squared,
                                   int n_eps,
                                   const int* row_offsets,
                                   int* column_indices,
                                   void* edge_levels,
                                   ParameterIndexStorage edge_storage,
                                   int tile_rows,
                                   int threads,
                                   float* dot_products,
                                   std::size_t dot_product_items,
                                   int* write_positions,
                                   unsigned long long* build_error,
                                   cudaStream_t stream)
{
  validate_tile_buffers(n,
                        d,
                        n_eps,
                        0,
                        std::min(tile_rows, n),
                        0,
                        n,
                        threads,
                        dot_product_items);
  if (data == nullptr || squared_norms == nullptr ||
      eps_squared == nullptr || row_offsets == nullptr ||
      dot_products == nullptr || write_positions == nullptr ||
      build_error == nullptr || tile_rows < 1) {
    throw std::invalid_argument(
      "invalid adjacency buffers for the cuBLAS backend");
  }
  DBSCAN_CUDA_TRY(cudaMemcpyAsync(write_positions,
                                  row_offsets,
                                  checked_bytes(
                                    static_cast<std::size_t>(n), sizeof(int)),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
  DBSCAN_CUDA_TRY(
    cudaMemsetAsync(build_error, 0, sizeof(unsigned long long), stream));

  const cublasHandle_t handle = cached_cublas_handle(stream);
  switch (edge_storage) {
    case ParameterIndexStorage::kUint8:
      launch_build_typed<std::uint8_t>(handle,
                                       data,
                                       n,
                                       d,
                                       squared_norms,
                                       eps_squared,
                                       n_eps,
                                       row_offsets,
                                       column_indices,
                                       edge_levels,
                                       tile_rows,
                                       threads,
                                       dot_products,
                                       write_positions,
                                       build_error,
                                       stream);
      break;
    case ParameterIndexStorage::kUint16:
      launch_build_typed<std::uint16_t>(handle,
                                        data,
                                        n,
                                        d,
                                        squared_norms,
                                        eps_squared,
                                        n_eps,
                                        row_offsets,
                                        column_indices,
                                        edge_levels,
                                        tile_rows,
                                        threads,
                                        dot_products,
                                        write_positions,
                                        build_error,
                                        stream);
      break;
    case ParameterIndexStorage::kInt32:
      launch_build_typed<std::int32_t>(handle,
                                       data,
                                       n,
                                       d,
                                       squared_norms,
                                       eps_squared,
                                       n_eps,
                                       row_offsets,
                                       column_indices,
                                       edge_levels,
                                       tile_rows,
                                       threads,
                                       dot_products,
                                       write_positions,
                                       build_error,
                                       stream);
      break;
    default: throw std::logic_error("unknown edge-level storage");
  }

  verify_write_positions_kernel
    <<<launch_blocks(n, threads), threads, 0, stream>>>(
      row_offsets, write_positions, n, build_error);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

} // namespace detail
} // namespace dbscan_multi
