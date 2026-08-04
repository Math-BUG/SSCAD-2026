/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 *
 * Exact, memory-bounded DBSCAN graph construction. Every spatial pass visits
 * only unordered pairs; a transient first-epsilon tile is consumed before it
 * is reused, and no global CSR is materialized.
 */
#include "streaming_graph.cuh"

#include "internal.cuh"
#include "parameter_grid.cuh"
#include "union_find.cuh"
#include "workspace.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dbscan_multi {
namespace detail {
namespace {

constexpr int kWarpSize = 32;
constexpr int kTiledThreads = kTiledDistanceRows * kWarpSize;
constexpr int kDefaultPairTileSide = 1024;
constexpr int kAutotuneTileSide = 512;
// Keeping every configuration resident avoids two complete pair-matrix passes
// for every extra configuration batch. A 512x512 tile is still large enough
// for the distance autotuner and cuBLAS to do useful work, so the automatic
// planner may trade tile capacity down to this bound before splitting state.
constexpr int kMinimumUsefulPairTileSide = kAutotuneTileSide;
// An odd sample count makes the median an observed launch time. Candidate
// launches are interleaved below, so a fixed execution order cannot give the
// last backend a systematic warm-cache or thermal advantage.
constexpr int kAutotuneRepetitions = 5;
// Prefer the simpler deterministic backend whenever its median is within 5%
// of the fastest candidate. This bounds tuner regret while preventing small
// timing fluctuations from changing the selected implementation.
constexpr float kAutotuneRelativeTolerance = 0.05f;
// cuBLAS keeps device-side state outside the buffers visible to this file.
// Match the CSR planner's explicit headroom without consuming the full
// user-selected budget with pair tiles and DBSCAN state.
constexpr std::size_t kCublasLibraryReserveBytes =
  std::size_t{32} * 1024 * 1024;

static_assert(kTiledDistanceColumns == kWarpSize,
              "the tiled streaming producer assigns one column to each lane");
static_assert(kTiledDistanceFeatureTile == kWarpSize,
              "the tiled streaming producer assigns one feature to each lane");

struct AutotuneKey {
  int device;
  int n;
  int d;
  int tile_side;
  int n_eps;
  int threads;
  std::uintptr_t data;
  std::uint64_t eps_hash;

  bool operator==(const AutotuneKey& other) const
  {
    return device == other.device && n == other.n && d == other.d &&
           tile_side == other.tile_side && n_eps == other.n_eps &&
           threads == other.threads && data == other.data &&
           eps_hash == other.eps_hash;
  }
};

struct AutotuneKeyHash {
  std::size_t operator()(const AutotuneKey& key) const
  {
    std::size_t value = static_cast<std::size_t>(key.eps_hash);
    const auto mix = [&](std::size_t part) {
      value ^= part + std::size_t{0x9e3779b97f4a7c15ULL} +
               (value << 6) + (value >> 2);
    };
    mix(static_cast<std::size_t>(key.device));
    mix(static_cast<std::size_t>(key.n));
    mix(static_cast<std::size_t>(key.d));
    mix(static_cast<std::size_t>(key.tile_side));
    mix(static_cast<std::size_t>(key.n_eps));
    mix(static_cast<std::size_t>(key.threads));
    mix(static_cast<std::size_t>(key.data));
    return value;
  }
};

struct AutotuneDecision {
  DistanceBackend backend = DistanceBackend::kDirect;
  float direct_median_ms = -1.0f;
  float tiled_median_ms = -1.0f;
  float cublas_median_ms = -1.0f;
  int sample_tiles = 0;
  int timing_samples_per_candidate = 0;
};

struct AutotuneSample {
  int row_start;
  int row_count;
  int column_start;
  int column_count;
};

std::mutex& autotune_cache_mutex()
{
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<AutotuneKey, AutotuneDecision, AutotuneKeyHash>&
autotune_cache()
{
  static std::unordered_map<AutotuneKey,
                            AutotuneDecision,
                            AutotuneKeyHash> cache;
  return cache;
}

bool find_cached_decision(const AutotuneKey& key,
                          AutotuneDecision* decision)
{
  std::lock_guard<std::mutex> lock(autotune_cache_mutex());
  const auto position = autotune_cache().find(key);
  if (position == autotune_cache().end()) { return false; }
  *decision = position->second;
  return true;
}

std::uint64_t hash_eps(const std::vector<float>& eps_squared)
{
  std::uint64_t hash = 1469598103934665603ULL;
  for (float value : eps_squared) {
    std::uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    hash ^= bits;
    hash *= 1099511628211ULL;
  }
  return hash;
}

int launch_blocks(std::int64_t items, int threads)
{
  if (items < 1 || threads < 1) {
    throw std::invalid_argument(
      "CUDA launches require positive item and thread counts");
  }
  const std::int64_t requested = (items + threads - 1) / threads;
  return static_cast<int>(std::min<std::int64_t>(requested, 65535));
}

std::size_t as_budget(std::size_t free_bytes, double fraction)
{
  return static_cast<std::size_t>(
    static_cast<long double>(free_bytes) * fraction);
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
  if (options.graph_backend == GraphBackend::kCsr) {
    throw std::invalid_argument(
      "the streaming entry point cannot run the CSR graph backend");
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

bool supports_tiled(const cudaDeviceProp& properties)
{
  constexpr std::size_t shared_bytes =
    static_cast<std::size_t>(
      kTiledDistanceRows * kTiledDistanceFeatureTile +
      kTiledDistanceFeatureTile * (kTiledDistanceColumns + 1)) *
    sizeof(float);
  return properties.warpSize == kWarpSize &&
         properties.maxThreadsPerBlock >= kTiledThreads &&
         static_cast<std::size_t>(properties.sharedMemPerBlock) >=
           shared_bytes;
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

void validate_pair_tile(const float* data,
                        int n,
                        int d,
                        const float* eps_squared,
                        int n_eps,
                        int row_start,
                        int row_count,
                        int column_start,
                        int column_count,
                        int* first_eps,
                        std::size_t first_eps_items)
{
  if (data == nullptr || eps_squared == nullptr || first_eps == nullptr ||
      n < 1 || d < 1 || n_eps < 1) {
    throw std::invalid_argument("invalid streaming pair-tile buffers");
  }
  if (row_start < 0 || row_count < 1 || row_start > n - row_count ||
      column_start < 0 || column_count < 1 ||
      column_start > n - column_count) {
    throw std::invalid_argument("invalid streaming pair-tile bounds");
  }
  const std::size_t required =
    checked_elements(static_cast<std::size_t>(row_count),
                     static_cast<std::size_t>(column_count));
  if (first_eps_items < required) {
    throw std::invalid_argument(
      "streaming first-epsilon tile buffer is too small");
  }
}

__device__ __forceinline__ int first_compatible_eps(float distance_squared,
                                                    const float* eps_squared,
                                                    int n_eps)
{
  int first = 0;
  int last = n_eps;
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

__device__ __forceinline__ float squared_distance_with_cutoff(
  const float* data,
  int lhs,
  int rhs,
  int dimensions,
  float cutoff)
{
  float sum = 0.0f;
  const std::int64_t lhs_base =
    static_cast<std::int64_t>(lhs) * dimensions;
  const std::int64_t rhs_base =
    static_cast<std::int64_t>(rhs) * dimensions;
  for (int feature = 0; feature < dimensions; ++feature) {
    const float delta =
      data[lhs_base + feature] - data[rhs_base + feature];
    sum += delta * delta;
    if (sum > cutoff) { break; }
  }
  return sum;
}

__global__ void first_eps_tile_direct_kernel(const float* data,
                                             int dimensions,
                                             const float* eps_squared,
                                             int n_eps,
                                             int row_start,
                                             int row_count,
                                             int column_start,
                                             int column_count,
                                             int* first_eps)
{
  const std::int64_t items =
    static_cast<std::int64_t>(row_count) * column_count;
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t index =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < items;
       index += stride) {
    const int local_row = static_cast<int>(index / column_count);
    const int local_column = static_cast<int>(
      index - static_cast<std::int64_t>(local_row) * column_count);
    const int row = row_start + local_row;
    const int column = column_start + local_column;
    int level = n_eps;
    if (row < column) {
      const float distance = squared_distance_with_cutoff(
        data,
        row,
        column,
        dimensions,
        eps_squared[n_eps - 1]);
      if (distance <= eps_squared[n_eps - 1]) {
        level = first_compatible_eps(distance, eps_squared, n_eps);
      }
    }
    first_eps[index] = level;
  }
}

__global__ void first_eps_tile_tiled_kernel(const float* data,
                                            int dimensions,
                                            const float* eps_squared,
                                            int n_eps,
                                            int row_start,
                                            int row_count,
                                            int column_start,
                                            int column_count,
                                            int* first_eps)
{
  __shared__ float row_tile[kTiledDistanceRows]
                           [kTiledDistanceFeatureTile];
  __shared__ float column_tile[kTiledDistanceFeatureTile]
                              [kTiledDistanceColumns + 1];

  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int local_row =
    static_cast<int>(blockIdx.y) * kTiledDistanceRows + warp;
  const int local_column =
    static_cast<int>(blockIdx.x) * kTiledDistanceColumns + lane;
  const bool row_valid = local_row < row_count;
  const bool column_valid = local_column < column_count;
  const int row = row_valid ? row_start + local_row : 0;
  const int column = column_valid ? column_start + local_column : 0;
  const float cutoff = eps_squared[n_eps - 1];
  float distance_squared = 0.0f;
  bool alive = row_valid && column_valid && row < column;

  for (std::int64_t feature_start = 0;
       feature_start < dimensions;
       feature_start += kTiledDistanceFeatureTile) {
    const std::int64_t feature_candidate = feature_start + lane;
    const bool feature_valid = feature_candidate < dimensions;
    const int feature =
      feature_valid ? static_cast<int>(feature_candidate) : 0;
    row_tile[warp][lane] =
      row_valid && feature_valid
        ? data[static_cast<std::int64_t>(row) * dimensions + feature]
        : 0.0f;

    for (int tile_column = warp;
         tile_column < kTiledDistanceColumns;
         tile_column += kTiledDistanceRows) {
      const int candidate =
        static_cast<int>(blockIdx.x) * kTiledDistanceColumns + tile_column;
      const bool valid = candidate < column_count;
      const int global_column =
        valid ? column_start + candidate : 0;
      column_tile[lane][tile_column] =
        valid && feature_valid
          ? data[static_cast<std::int64_t>(global_column) * dimensions +
                 feature]
          : 0.0f;
    }
    __syncthreads();

    const int feature_count = static_cast<int>(
      dimensions - feature_start > kTiledDistanceFeatureTile
        ? kTiledDistanceFeatureTile
        : dimensions - feature_start);
    for (int local_feature = 0;
         local_feature < feature_count;
         ++local_feature) {
      if (alive) {
        const float delta =
          row_tile[warp][local_feature] -
          column_tile[local_feature][lane];
        distance_squared += delta * delta;
        if (distance_squared > cutoff) { alive = false; }
      }
    }

    const int active_pairs = __syncthreads_count(alive);
    if (active_pairs == 0) { break; }
  }

  if (row_valid && column_valid) {
    const std::int64_t index =
      static_cast<std::int64_t>(local_row) * column_count + local_column;
    first_eps[index] =
      alive
        ? first_compatible_eps(distance_squared, eps_squared, n_eps)
        : n_eps;
  }
}

__global__ void initialize_histogram_kernel(int* histogram, int n)
{
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t point =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       point < n;
       point += stride) {
    // eps is sorted and non-negative, so distance(i,i)==0 belongs to level 0.
    histogram[point] = 1;
  }
}

__device__ __forceinline__ void warp_aggregated_increment(int* address)
{
  const unsigned active = __activemask();
  const auto key = static_cast<unsigned long long>(
    reinterpret_cast<std::uintptr_t>(address));
  const unsigned peers = __match_any_sync(active, key);
  const int leader = __ffs(static_cast<int>(peers)) - 1;
  if ((static_cast<int>(threadIdx.x) & (kWarpSize - 1)) == leader) {
    atomicAdd(address, __popc(peers));
  }
}

__global__ void consume_count_tile_kernel(const int* first_eps,
                                          int row_start,
                                          int row_count,
                                          int column_start,
                                          int column_count,
                                          int n,
                                          int n_eps,
                                          int* histogram)
{
  const std::int64_t items =
    static_cast<std::int64_t>(row_count) * column_count;
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t index =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < items;
       index += stride) {
    const int local_row = static_cast<int>(index / column_count);
    const int local_column = static_cast<int>(
      index - static_cast<std::int64_t>(local_row) * column_count);
    const int row = row_start + local_row;
    const int column = column_start + local_column;
    const int level = first_eps[index];
    if (row < column && level < n_eps) {
      // Dense tiles commonly put a warp on one row and one first-eps level.
      // Coalesce identical destinations before reaching global memory. The
      // column update sees less grouping but remains exact.
      warp_aggregated_increment(
        histogram + static_cast<std::size_t>(level) * n + row);
      warp_aggregated_increment(
        histogram + static_cast<std::size_t>(level) * n + column);
    }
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
        static_cast<std::size_t>(eps_index) * n +
        static_cast<std::size_t>(point);
      cumulative += counts[offset];
      counts[offset] = cumulative;
    }
  }
}

template <typename LimitIndex>
__global__ void connect_tile_kernel(const int* first_eps,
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
                                    int batch_groups)
{
  const std::int64_t tile_items =
    static_cast<std::int64_t>(row_count) * column_count;
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t pair_index =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pair_index < tile_items;
       pair_index += stride) {
    const int local_row = static_cast<int>(pair_index / column_count);
    const int local_column = static_cast<int>(
      pair_index - static_cast<std::int64_t>(local_row) * column_count);
    const int row = row_start + local_row;
    const int column = column_start + local_column;
    if (row >= column) { continue; }

    const int level = first_eps[pair_index];
    if (level >= n_eps) { continue; }

    // Configurations are stored eps-major, then minPts-major. One pair owns
    // all of its useful segments inside this contiguous batch: it skips eps
    // levels before first_eps, and at each remaining eps visits only the
    // minPts prefix for which both endpoints are core.
    const int group_end = group_offset + batch_groups;
    int eps_index = group_offset / n_minpts;
    if (eps_index < level) { eps_index = level; }
    const int last_eps = (group_end - 1) / n_minpts;

    for (; eps_index <= last_eps; ++eps_index) {
      const int eps_group_begin = eps_index * n_minpts;
      int minpts_begin = group_offset - eps_group_begin;
      if (minpts_begin < 0) { minpts_begin = 0; }
      int minpts_end = group_end - eps_group_begin;
      if (minpts_end > n_minpts) { minpts_end = n_minpts; }

      const std::size_t row_core =
        static_cast<std::size_t>(eps_index) * n + row;
      const std::size_t column_core =
        static_cast<std::size_t>(eps_index) * n + column;
      const int row_limit = static_cast<int>(core_limits[row_core]);
      const int column_limit =
        static_cast<int>(core_limits[column_core]);
      const int common_limit =
        row_limit < column_limit ? row_limit : column_limit;
      if (minpts_end > common_limit) { minpts_end = common_limit; }

      for (int minpts_index = minpts_begin;
           minpts_index < minpts_end;
           ++minpts_index) {
        const int local_group =
          eps_group_begin + minpts_index - group_offset;
        const std::int64_t parent_base =
          static_cast<std::int64_t>(local_group) * n;
        union_roots(parents, parent_base, row, column);
      }
    }
  }
}

template <typename LimitIndex>
__global__ void initialize_outputs_kernel(const LimitIndex* core_limits,
                                          const int* parents,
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
    const int minpts_index =
      global_group - eps_index * n_minpts;
    const std::size_t core_slot =
      static_cast<std::size_t>(eps_index) * n + point;
    const bool is_core =
      static_cast<int>(core_limits[core_slot]) > minpts_index;
    // parents and labels may intentionally alias after flattening. Capture the
    // root before writing MAX into a non-core slot; core slots remain immutable
    // sources while the following border pass updates only non-core targets.
    const int root = parents[item];
    core_mask[item] = is_core ? std::uint8_t{1} : std::uint8_t{0};
    labels[item] =
      is_core ? root : std::numeric_limits<int>::max();
  }
}

template <typename LimitIndex>
__global__ void assign_border_tile_kernel(const int* first_eps,
                                          int row_start,
                                          int row_count,
                                          int column_start,
                                          int column_count,
                                          const LimitIndex* core_limits,
                                          const int* parents,
                                          int* labels,
                                          int n,
                                          int n_eps,
                                          int n_minpts,
                                          int group_offset,
                                          int batch_groups)
{
  const std::int64_t tile_items =
    static_cast<std::int64_t>(row_count) * column_count;
  const std::int64_t stride =
    static_cast<std::int64_t>(blockDim.x) * gridDim.x;
  for (std::int64_t pair_index =
         static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pair_index < tile_items;
       pair_index += stride) {
    const int local_row = static_cast<int>(pair_index / column_count);
    const int local_column = static_cast<int>(
      pair_index - static_cast<std::int64_t>(local_row) * column_count);
    const int row = row_start + local_row;
    const int column = column_start + local_column;
    if (row >= column) { continue; }

    const int level = first_eps[pair_index];
    if (level >= n_eps) { continue; }

    const int group_end = group_offset + batch_groups;
    int eps_index = group_offset / n_minpts;
    if (eps_index < level) { eps_index = level; }
    const int last_eps = (group_end - 1) / n_minpts;

    // For one eps, exactly one endpoint is core only in the half-open minPts
    // interval [min(row_limit,column_limit), max(...)). This skips both the
    // both-core prefix and the both-noise suffix instead of testing every
    // configuration in the batch for every pair.
    for (; eps_index <= last_eps; ++eps_index) {
      const int eps_group_begin = eps_index * n_minpts;
      int batch_minpts_begin = group_offset - eps_group_begin;
      if (batch_minpts_begin < 0) { batch_minpts_begin = 0; }
      int batch_minpts_end = group_end - eps_group_begin;
      if (batch_minpts_end > n_minpts) {
        batch_minpts_end = n_minpts;
      }

      const std::size_t row_core =
        static_cast<std::size_t>(eps_index) * n + row;
      const std::size_t column_core =
        static_cast<std::size_t>(eps_index) * n + column;
      const int row_limit = static_cast<int>(core_limits[row_core]);
      const int column_limit =
        static_cast<int>(core_limits[column_core]);
      if (row_limit == column_limit) { continue; }

      const bool row_is_core = row_limit > column_limit;
      int minpts_begin =
        row_is_core ? column_limit : row_limit;
      int minpts_end =
        row_is_core ? row_limit : column_limit;
      if (minpts_begin < batch_minpts_begin) {
        minpts_begin = batch_minpts_begin;
      }
      if (minpts_end > batch_minpts_end) {
        minpts_end = batch_minpts_end;
      }

      for (int minpts_index = minpts_begin;
           minpts_index < minpts_end;
           ++minpts_index) {
        const int local_group =
          eps_group_begin + minpts_index - group_offset;
        const std::int64_t parent_base =
          static_cast<std::int64_t>(local_group) * n;
        if (row_is_core) {
          atomicMin(labels + parent_base + column,
                    parents[parent_base + row]);
        } else {
          atomicMin(labels + parent_base + row,
                    parents[parent_base + column]);
        }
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

template <typename LimitIndex>
void launch_connect_tile_typed(const int* first_eps,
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
                               int threads,
                               cudaStream_t stream)
{
  const std::int64_t tile_items =
    static_cast<std::int64_t>(row_count) * column_count;
  connect_tile_kernel
    <<<launch_blocks(tile_items, threads), threads, 0, stream>>>(
    first_eps,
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
    batch_groups);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_connect_tile(const int* first_eps,
                         int row_start,
                         int row_count,
                         int column_start,
                         int column_count,
                         const void* core_limits,
                         ParameterIndexStorage storage,
                         int* parents,
                         int n,
                         int n_eps,
                         int n_minpts,
                         int group_offset,
                         int batch_groups,
                         int threads,
                         cudaStream_t stream)
{
  switch (storage) {
    case ParameterIndexStorage::kUint8:
      return launch_connect_tile_typed<std::uint8_t>(
        first_eps,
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
        threads,
        stream);
    case ParameterIndexStorage::kUint16:
      return launch_connect_tile_typed<std::uint16_t>(
        first_eps,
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
        threads,
        stream);
    case ParameterIndexStorage::kInt32:
      return launch_connect_tile_typed<std::int32_t>(
        first_eps,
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
        threads,
        stream);
  }
  throw std::logic_error("unknown core-limit storage");
}

template <typename LimitIndex>
void launch_initialize_outputs_typed(const void* core_limits,
                                     const int* parents,
                                     int* labels,
                                     std::uint8_t* core_mask,
                                     int n,
                                     int n_minpts,
                                     int group_offset,
                                     std::int64_t total,
                                     int threads,
                                     cudaStream_t stream)
{
  initialize_outputs_kernel<<<launch_blocks(total, threads),
                              threads,
                              0,
                              stream>>>(
    static_cast<const LimitIndex*>(core_limits),
    parents,
    labels,
    core_mask,
    n,
    n_minpts,
    group_offset,
    total);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_initialize_outputs(const void* core_limits,
                               ParameterIndexStorage storage,
                               const int* parents,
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
      return launch_initialize_outputs_typed<std::uint8_t>(
        core_limits,
        parents,
        labels,
        core_mask,
        n,
        n_minpts,
        group_offset,
        total,
        threads,
        stream);
    case ParameterIndexStorage::kUint16:
      return launch_initialize_outputs_typed<std::uint16_t>(
        core_limits,
        parents,
        labels,
        core_mask,
        n,
        n_minpts,
        group_offset,
        total,
        threads,
        stream);
    case ParameterIndexStorage::kInt32:
      return launch_initialize_outputs_typed<std::int32_t>(
        core_limits,
        parents,
        labels,
        core_mask,
        n,
        n_minpts,
        group_offset,
        total,
        threads,
        stream);
  }
  throw std::logic_error("unknown core-limit storage");
}

template <typename LimitIndex>
void launch_assign_border_tile_typed(const int* first_eps,
                                     int row_start,
                                     int row_count,
                                     int column_start,
                                     int column_count,
                                     const void* core_limits,
                                     const int* parents,
                                     int* labels,
                                     int n,
                                     int n_eps,
                                     int n_minpts,
                                     int group_offset,
                                     int batch_groups,
                                     int threads,
                                     cudaStream_t stream)
{
  const std::int64_t tile_items =
    static_cast<std::int64_t>(row_count) * column_count;
  assign_border_tile_kernel
    <<<launch_blocks(tile_items, threads), threads, 0, stream>>>(
      first_eps,
      row_start,
      row_count,
      column_start,
      column_count,
      static_cast<const LimitIndex*>(core_limits),
      parents,
      labels,
      n,
      n_eps,
      n_minpts,
      group_offset,
      batch_groups);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_assign_border_tile(const int* first_eps,
                               int row_start,
                               int row_count,
                               int column_start,
                               int column_count,
                               const void* core_limits,
                               ParameterIndexStorage storage,
                               const int* parents,
                               int* labels,
                               int n,
                               int n_eps,
                               int n_minpts,
                               int group_offset,
                               int batch_groups,
                               int threads,
                               cudaStream_t stream)
{
  switch (storage) {
    case ParameterIndexStorage::kUint8:
      return launch_assign_border_tile_typed<std::uint8_t>(
        first_eps,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        parents,
        labels,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        threads,
        stream);
    case ParameterIndexStorage::kUint16:
      return launch_assign_border_tile_typed<std::uint16_t>(
        first_eps,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        parents,
        labels,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        threads,
        stream);
    case ParameterIndexStorage::kInt32:
      return launch_assign_border_tile_typed<std::int32_t>(
        first_eps,
        row_start,
        row_count,
        column_start,
        column_count,
        core_limits,
        parents,
        labels,
        n,
        n_eps,
        n_minpts,
        group_offset,
        batch_groups,
        threads,
        stream);
  }
  throw std::logic_error("unknown core-limit storage");
}

int choose_tile_side(int n,
                     int requested,
                     std::size_t budget,
                     std::size_t base_peak,
                     std::size_t bytes_per_tile_cell)
{
  if (base_peak >= budget) {
    throw std::runtime_error(
      "the streaming DBSCAN fixed/configuration state exceeds the memory budget");
  }
  const std::size_t available = budget - base_peak;
  const long double cells =
    static_cast<long double>(available / bytes_per_tile_cell);
  const std::size_t max_side =
    static_cast<std::size_t>(std::sqrt(cells));
  if (max_side < 1) {
    throw std::runtime_error(
      "the streaming DBSCAN memory budget cannot hold one pair tile");
  }

  if (requested > 0) {
    const int side = std::min(requested, n);
    if (static_cast<std::size_t>(side) > max_side) {
      throw std::runtime_error(
        "requested --batch-rows does not fit the streaming pair-tile budget");
    }
    return side;
  }
  return static_cast<int>(std::min<std::size_t>(
    static_cast<std::size_t>(n),
    std::min<std::size_t>(kDefaultPairTileSide, max_side)));
}

void produce_tile(DistanceBackend backend,
                  const float* data,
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
  switch (backend) {
    case DistanceBackend::kDirect:
      return launch_first_eps_tile_direct(data,
                                          n,
                                          d,
                                          eps_squared,
                                          n_eps,
                                          row_start,
                                          row_count,
                                          column_start,
                                          column_count,
                                          threads,
                                          first_eps,
                                          first_eps_items,
                                          stream);
    case DistanceBackend::kTiled:
      return launch_first_eps_tile_tiled(data,
                                         n,
                                         d,
                                         eps_squared,
                                         n_eps,
                                         row_start,
                                         row_count,
                                         column_start,
                                         column_count,
                                         first_eps,
                                         first_eps_items,
                                         stream);
    case DistanceBackend::kCublas:
      return launch_first_eps_tile_cublas(data,
                                          n,
                                          d,
                                          squared_norms,
                                          eps_squared,
                                          n_eps,
                                          row_start,
                                          row_count,
                                          column_start,
                                          column_count,
                                          threads,
                                          dot_products,
                                          dot_product_items,
                                          first_eps,
                                          first_eps_items,
                                          stream);
    case DistanceBackend::kAuto:
      break;
  }
  throw std::logic_error("auto distance backend reached a tile producer");
}

float median_elapsed(std::vector<float> values)
{
  if (values.empty()) {
    throw std::logic_error(
      "distance autotuner cannot take the median of an empty sample");
  }
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  if ((values.size() & 1U) != 0U) { return values[middle]; }
  return 0.5f * (values[middle - 1] + values[middle]);
}

std::vector<AutotuneSample> make_autotune_samples(int n, int tile_side)
{
  const int sample_side = std::min({n, tile_side, kAutotuneTileSide});
  std::vector<AutotuneSample> samples;
  samples.reserve(3);

  // A diagonal tile represents the branch-heavy triangular producer used by
  // every graph traversal.
  samples.push_back({0, sample_side, 0, sample_side});

  // Full off-diagonal tiles dominate large pair matrices. Once one exists,
  // keep three total regions so five repetitions still produce an odd-sized
  // median sample. The third region is another off-diagonal tile for large N,
  // or the trailing diagonal tile for the two-tile boundary case.
  if (n >= 2 * sample_side) {
    samples.push_back({0, sample_side, sample_side, sample_side});
    if (n >= 3 * sample_side) {
      samples.push_back(
        {n - 2 * sample_side,
         sample_side,
         n - sample_side,
         sample_side});
    } else {
      samples.push_back(
        {n - sample_side,
         sample_side,
         n - sample_side,
         sample_side});
    }
  }
  return samples;
}

AutotuneDecision autotune_distance_backend(
  const AutotuneKey& key,
  bool tiled_supported,
  const float* data,
  int n,
  int d,
  const float* squared_norms,
  const float* eps_squared,
  int n_eps,
  int tile_side,
  int threads,
  float* dot_products,
  std::size_t dot_product_items,
  int* first_eps,
  std::size_t first_eps_items,
  cudaStream_t stream)
{
  AutotuneDecision cached;
  if (find_cached_decision(key, &cached)) { return cached; }

  const std::vector<AutotuneSample> samples =
    make_autotune_samples(n, tile_side);
  struct CandidateMeasurements {
    DistanceBackend backend;
    std::vector<float> elapsed_ms;
  };
  std::array<CandidateMeasurements, 3> candidates{
    CandidateMeasurements{DistanceBackend::kDirect, {}},
    CandidateMeasurements{DistanceBackend::kTiled, {}},
    CandidateMeasurements{DistanceBackend::kCublas, {}}};
  const int candidate_count = tiled_supported ? 3 : 2;
  if (!tiled_supported) {
    // Keep the active candidates contiguous while preserving the fixed
    // direct -> tiled -> cuBLAS preference when tiled is available.
    candidates[1].backend = DistanceBackend::kCublas;
  }
  const std::size_t timing_sample_count =
    samples.size() * static_cast<std::size_t>(kAutotuneRepetitions);
  for (int candidate_index = 0;
       candidate_index < candidate_count;
       ++candidate_index) {
    candidates[candidate_index].elapsed_ms.reserve(timing_sample_count);
  }

  const auto launch = [&](DistanceBackend backend,
                          const AutotuneSample& sample) {
    produce_tile(backend,
                 data,
                 n,
                 d,
                 squared_norms,
                 eps_squared,
                 n_eps,
                 sample.row_start,
                 sample.row_count,
                 sample.column_start,
                 sample.column_count,
                 threads,
                 dot_products,
                 dot_product_items,
                 first_eps,
                 first_eps_items,
                 stream);
  };

  for (const AutotuneSample& sample : samples) {
    // Warm every producer on every data region before collecting events.
    for (int candidate_index = 0;
         candidate_index < candidate_count;
         ++candidate_index) {
      launch(candidates[candidate_index].backend, sample);
    }
    DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));

    // Rotate the first candidate in a deterministic order. This interleaving
    // spreads clock and cache drift across all implementations.
    for (int repetition = 0;
         repetition < kAutotuneRepetitions;
         ++repetition) {
      for (int candidate_offset = 0;
           candidate_offset < candidate_count;
           ++candidate_offset) {
        const int candidate_index =
          (repetition + candidate_offset) % candidate_count;
        CandidateMeasurements& candidate = candidates[candidate_index];
        candidate.elapsed_ms.push_back(measure_gpu(stream, [&] {
          launch(candidate.backend, sample);
        }));
      }
    }
  }

  AutotuneDecision decision;
  decision.direct_median_ms = median_elapsed(candidates[0].elapsed_ms);
  if (tiled_supported) {
    decision.tiled_median_ms = median_elapsed(candidates[1].elapsed_ms);
    decision.cublas_median_ms = median_elapsed(candidates[2].elapsed_ms);
  } else {
    decision.cublas_median_ms = median_elapsed(candidates[1].elapsed_ms);
  }
  decision.sample_tiles = static_cast<int>(samples.size());
  decision.timing_samples_per_candidate =
    static_cast<int>(timing_sample_count);

  const float fastest =
    tiled_supported
      ? std::min({decision.direct_median_ms,
                  decision.tiled_median_ms,
                  decision.cublas_median_ms})
      : std::min(decision.direct_median_ms,
                 decision.cublas_median_ms);
  const float accepted = fastest * (1.0f + kAutotuneRelativeTolerance);

  // Fixed preference order is the tie breaker inside the tolerance band.
  // It chooses a more complex producer only for a measurable improvement.
  if (decision.direct_median_ms <= accepted) {
    decision.backend = DistanceBackend::kDirect;
  } else if (tiled_supported &&
             decision.tiled_median_ms <= accepted) {
    decision.backend = DistanceBackend::kTiled;
  } else {
    decision.backend = DistanceBackend::kCublas;
  }

  std::lock_guard<std::mutex> lock(autotune_cache_mutex());
  const auto inserted = autotune_cache().emplace(key, decision);
  // If another host thread populated this key while the GPU work was in
  // flight, use that first complete deterministic decision consistently.
  return inserted.first->second;
}

} // namespace

bool supports_tiled_distance_backend(const cudaDeviceProp& properties)
{
  return supports_tiled(properties);
}

void launch_first_eps_tile(DistanceBackend backend,
                           const float* data,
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
  produce_tile(backend,
               data,
               n,
               d,
               squared_norms,
               eps_squared,
               n_eps,
               row_start,
               row_count,
               column_start,
               column_count,
               threads,
               dot_products,
               dot_product_items,
               first_eps,
               first_eps_items,
               stream);
}

DistanceAutotuneResult autotune_first_eps_distance_backend(
  int device,
  bool tiled_supported,
  const float* data,
  int n,
  int d,
  const std::vector<float>& host_eps_squared,
  const float* device_eps_squared,
  int n_eps,
  int tile_side,
  int threads,
  float* squared_norms,
  float* dot_products,
  std::size_t dot_product_items,
  int* first_eps,
  std::size_t first_eps_items,
  cudaStream_t stream)
{
  if (static_cast<int>(host_eps_squared.size()) != n_eps) {
    throw std::invalid_argument(
      "host epsilon grid does not match n_eps during distance autotuning");
  }
  const AutotuneKey key{device,
                        n,
                        d,
                        tile_side,
                        n_eps,
                        threads,
                        reinterpret_cast<std::uintptr_t>(data),
                        hash_eps(host_eps_squared)};
  DistanceAutotuneResult result;
  AutotuneDecision decision;
  if (find_cached_decision(key, &decision)) {
    result.backend = decision.backend;
    result.direct_median_ms = decision.direct_median_ms;
    result.tiled_median_ms = decision.tiled_median_ms;
    result.cublas_median_ms = decision.cublas_median_ms;
    result.sample_tiles = decision.sample_tiles;
    result.timing_samples_per_candidate =
      decision.timing_samples_per_candidate;
    result.cache_hit = true;
    return result;
  }

  // cuBLAS is always a candidate on a cache miss. Compute norms once outside
  // candidate timings; the selected production pass reuses them when cuBLAS
  // wins and accounts for their event time as neighborhood work.
  result.squared_norms_ms = measure_gpu(stream, [&] {
    launch_compute_squared_norms_cublas(
      data, n, d, squared_norms, threads, stream);
  });
  result.squared_norms_ready = true;
  decision = autotune_distance_backend(key,
                                       tiled_supported,
                                       data,
                                       n,
                                       d,
                                       squared_norms,
                                       device_eps_squared,
                                       n_eps,
                                       tile_side,
                                       threads,
                                       dot_products,
                                       dot_product_items,
                                       first_eps,
                                       first_eps_items,
                                       stream);
  result.backend = decision.backend;
  result.direct_median_ms = decision.direct_median_ms;
  result.tiled_median_ms = decision.tiled_median_ms;
  result.cublas_median_ms = decision.cublas_median_ms;
  result.sample_tiles = decision.sample_tiles;
  result.timing_samples_per_candidate =
    decision.timing_samples_per_candidate;
  return result;
}

void launch_first_eps_tile_direct(const float* data,
                                  int n,
                                  int d,
                                  const float* eps_squared,
                                  int n_eps,
                                  int row_start,
                                  int row_count,
                                  int column_start,
                                  int column_count,
                                  int threads,
                                  int* first_eps,
                                  std::size_t first_eps_items,
                                  cudaStream_t stream)
{
  validate_pair_tile(data,
                     n,
                     d,
                     eps_squared,
                     n_eps,
                     row_start,
                     row_count,
                     column_start,
                     column_count,
                     first_eps,
                     first_eps_items);
  if (threads < 1) {
    throw std::invalid_argument(
      "threads must be positive for the direct pair-tile producer");
  }
  const std::int64_t items =
    static_cast<std::int64_t>(row_count) * column_count;
  first_eps_tile_direct_kernel
    <<<launch_blocks(items, threads), threads, 0, stream>>>(data,
                                                            d,
                                                            eps_squared,
                                                            n_eps,
                                                            row_start,
                                                            row_count,
                                                            column_start,
                                                            column_count,
                                                            first_eps);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

void launch_first_eps_tile_tiled(const float* data,
                                 int n,
                                 int d,
                                 const float* eps_squared,
                                 int n_eps,
                                 int row_start,
                                 int row_count,
                                 int column_start,
                                 int column_count,
                                 int* first_eps,
                                 std::size_t first_eps_items,
                                 cudaStream_t stream)
{
  validate_pair_tile(data,
                     n,
                     d,
                     eps_squared,
                     n_eps,
                     row_start,
                     row_count,
                     column_start,
                     column_count,
                     first_eps,
                     first_eps_items);
  const dim3 blocks(
    static_cast<unsigned int>(
      (static_cast<std::int64_t>(column_count) +
       kTiledDistanceColumns - 1) /
      kTiledDistanceColumns),
    static_cast<unsigned int>(
      (static_cast<std::int64_t>(row_count) +
       kTiledDistanceRows - 1) /
      kTiledDistanceRows));
  first_eps_tile_tiled_kernel<<<blocks, kTiledThreads, 0, stream>>>(
    data,
    d,
    eps_squared,
    n_eps,
    row_start,
    row_count,
    column_start,
    column_count,
    first_eps);
  DBSCAN_CUDA_TRY(cudaGetLastError());
}

RunResult run_dbscan_grid_streaming(DeviceInput input,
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
  const ParameterIndexStorage core_storage =
    choose_core_limit_storage(n_minpts);
  const std::size_t core_limit_bytes =
    checked_bytes(count_items, parameter_index_width(core_storage));
  const std::size_t state_bytes_per_configuration =
    checked_bytes(static_cast<std::size_t>(n),
                  sizeof(int) + sizeof(std::uint8_t));
  const bool may_use_cublas =
    options.distance_backend == DistanceBackend::kAuto ||
    options.distance_backend == DistanceBackend::kCublas;

  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  DBSCAN_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  const std::size_t budget =
    as_budget(free_bytes, options.memory_fraction);
  const std::size_t parameter_bytes =
    checked_sum({checked_bytes(static_cast<std::size_t>(n_eps), sizeof(float)),
                 checked_bytes(static_cast<std::size_t>(n_minpts), sizeof(int))});
  const std::size_t cublas_norm_bytes =
    may_use_cublas
      ? checked_bytes(static_cast<std::size_t>(n), sizeof(float))
      : 0;
  const std::size_t cublas_library_reserve =
    may_use_cublas ? kCublasLibraryReserveBytes : 0;
  const std::size_t count_phase_base =
    checked_sum({parameter_bytes,
                 checked_bytes(count_items, sizeof(int)),
                 core_limit_bytes,
                 cublas_norm_bytes,
                 cublas_library_reserve});
  const std::size_t state_phase_fixed =
    checked_sum({checked_bytes(static_cast<std::size_t>(n_eps), sizeof(float)),
                 core_limit_bytes,
                 cublas_norm_bytes,
                 cublas_library_reserve});
  const std::size_t bytes_per_tile_cell =
    sizeof(int) + (may_use_cublas ? sizeof(float) : 0);
  int config_batch = 0;
  int tile_side = 0;
  if (options.configuration_batch_size > 0) {
    config_batch =
      std::min(options.configuration_batch_size, groups);
    const std::size_t requested_state_bytes =
      checked_elements(static_cast<std::size_t>(config_batch),
                       state_bytes_per_configuration);
    const std::size_t requested_state_base =
      checked_sum({state_phase_fixed, requested_state_bytes});
    tile_side = choose_tile_side(
      n,
      options.batch_rows,
      budget,
      std::max(count_phase_base, requested_state_base),
      bytes_per_tile_cell);
  } else {
    const int desired_tile_side =
      options.batch_rows > 0
        ? std::min(options.batch_rows, n)
        : std::min(kDefaultPairTileSide, n);
    const std::size_t desired_tile_items =
      checked_elements(static_cast<std::size_t>(desired_tile_side),
                       static_cast<std::size_t>(desired_tile_side));
    const std::size_t desired_tile_bytes =
      checked_bytes(desired_tile_items, bytes_per_tile_cell);
    const std::size_t one_state_base =
      checked_sum({state_phase_fixed,
                   state_bytes_per_configuration});
    const std::size_t all_state_bytes =
      checked_elements(static_cast<std::size_t>(groups),
                       state_bytes_per_configuration);
    const std::size_t all_state_base =
      checked_sum({state_phase_fixed, all_state_bytes});
    const bool desired_fits_count =
      count_phase_base <= budget &&
      desired_tile_bytes <= budget - count_phase_base;
    const bool desired_fits_all_state =
      all_state_base <= budget &&
      desired_tile_bytes <= budget - all_state_base;

    if (desired_fits_count && desired_fits_all_state) {
      // The common case: keep the complete grid resident so graph and border
      // construction each traverse the unordered pair matrix exactly once.
      tile_side = desired_tile_side;
      config_batch = groups;
    } else {
      // Before splitting the state, see whether every configuration fits with
      // a still-useful tile. This deliberately favors eliminating repeated
      // O(N^2*D) distance passes over retaining a larger transient tile.
      const int useful_tile_side =
        std::min(desired_tile_side, kMinimumUsefulPairTileSide);
      const std::size_t useful_tile_items =
        checked_elements(static_cast<std::size_t>(useful_tile_side),
                         static_cast<std::size_t>(useful_tile_side));
      const std::size_t useful_tile_bytes =
        checked_bytes(useful_tile_items, bytes_per_tile_cell);
      const std::size_t all_phase_base =
        std::max(count_phase_base, all_state_base);
      const bool all_fit_useful =
        all_phase_base <= budget &&
        useful_tile_bytes <= budget - all_phase_base;

      if (all_fit_useful) {
        config_batch = groups;
        tile_side = choose_tile_side(n,
                                     0,
                                     budget,
                                     all_phase_base,
                                     bytes_per_tile_cell);
      } else if (desired_fits_count &&
                 one_state_base <= budget &&
                 desired_tile_bytes <= budget - one_state_base) {
        // Full residency is impossible with a useful tile. Maximize the
        // resident batch while preserving the desired tile.
        tile_side = desired_tile_side;
        const std::size_t state_budget =
          budget - state_phase_fixed - desired_tile_bytes;
        const std::size_t possible =
          state_budget / state_bytes_per_configuration;
        config_batch = static_cast<int>(std::min<std::size_t>(
          static_cast<std::size_t>(groups), possible));
      } else {
        // Only shrink below the useful bound after proving it cannot coexist
        // with even one configuration. An explicit --batch-rows stays strict.
        config_batch = 1;
        tile_side = choose_tile_side(
          n,
          options.batch_rows,
          budget,
          std::max(count_phase_base, one_state_base),
          bytes_per_tile_cell);
      }
    }
  }
  if (config_batch < 1 || tile_side < 1) {
    throw std::logic_error(
      "streaming memory planner produced an empty batch or tile");
  }
  const std::size_t state_bytes =
    checked_elements(static_cast<std::size_t>(config_batch),
                     state_bytes_per_configuration);
  const std::size_t state_phase_base =
    checked_sum({state_phase_fixed, state_bytes});
  const std::size_t tile_items =
    checked_elements(static_cast<std::size_t>(tile_side),
                     static_cast<std::size_t>(tile_side));
  const std::size_t batch_items =
    checked_elements(static_cast<std::size_t>(config_batch),
                     static_cast<std::size_t>(n));

  RunResult result;
  result.n_rows = n;
  result.n_cols = d;
  result.n_eps = n_eps;
  result.n_minpts = n_minpts;
  result.labels.resize(group_items);
  result.core_mask.resize(group_items);
  result.neighbor_counts.resize(count_items);
  result.workspace.memory_budget_bytes = budget;
  result.workspace.edge_level_storage =
    choose_edge_level_storage(n_eps);
  result.workspace.core_limit_storage = core_storage;
  result.workspace.graph_backend = GraphBackend::kStreaming;
  result.workspace.batch_rows = tile_side;
  result.workspace.configuration_batch_size =
    config_batch;

  CudaStream stream;
  DeviceBuffer<float> device_eps(static_cast<std::size_t>(n_eps));
  DeviceBuffer<int> device_minpts(static_cast<std::size_t>(n_minpts));
  DeviceBuffer<int> counts(count_items);
  DeviceBuffer<std::uint8_t> core_limits(core_limit_bytes);
  DeviceBuffer<int> first_eps(tile_items);
  DeviceBuffer<float> squared_norms(
    may_use_cublas ? static_cast<std::size_t>(n) : 0);
  DeviceBuffer<float> dot_products(
    may_use_cublas ? tile_items : 0);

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

  DistanceBackend backend = options.distance_backend;
  if (backend == DistanceBackend::kTiled &&
      !supports_tiled_distance_backend(properties)) {
    throw std::invalid_argument(
      "the selected CUDA device cannot launch the tiled distance backend");
  }
  bool squared_norms_ready = false;
  float precomputed_norm_ms = 0.0f;
  if (backend == DistanceBackend::kAuto) {
    const DistanceAutotuneResult tuned =
      autotune_first_eps_distance_backend(
        device,
        supports_tiled_distance_backend(properties),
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
  result.workspace.distance_backend = backend;
  switch (backend) {
    case DistanceBackend::kTiled:
      // Report the physical CUDA microtile. The transient outer pair buffer
      // remains tile_side squared and is reported by batch_rows/workspace.
      result.workspace.distance_tile_rows =
        kTiledDistanceRows;
      result.workspace.distance_tile_columns =
        kTiledDistanceColumns;
      result.workspace.distance_feature_tile =
        kTiledDistanceFeatureTile;
      break;
    case DistanceBackend::kDirect:
    case DistanceBackend::kCublas:
      // Direct and cuBLAS both classify one complete transient pair tile.
      // Their feature depth is the runtime dimensionality.
      result.workspace.distance_tile_rows = tile_side;
      result.workspace.distance_tile_columns = tile_side;
      result.workspace.distance_feature_tile = d;
      break;
    case DistanceBackend::kAuto:
      throw std::logic_error(
        "auto distance backend remained unresolved after autotuning");
  }

  const auto produce = [&](int row_start,
                           int row_count,
                           int column_start,
                           int column_count) {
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
  };

  result.timings.neighborhood_ms = measure_gpu(stream, [&] {
    DBSCAN_CUDA_TRY(cudaMemsetAsync(
      counts.data(), 0, counts.bytes(), stream));
    initialize_histogram_kernel
      <<<launch_blocks(n, options.threads),
         options.threads,
         0,
         stream>>>(counts.data(), n);
    DBSCAN_CUDA_TRY(cudaGetLastError());
    if (backend == DistanceBackend::kCublas &&
        !squared_norms_ready) {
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
        produce(row_start, row_count, column_start, column_count);
        const std::int64_t items =
          static_cast<std::int64_t>(row_count) * column_count;
        consume_count_tile_kernel
          <<<launch_blocks(items, options.threads),
             options.threads,
             0,
             stream>>>(first_eps.data(),
                       row_start,
                       row_count,
                       column_start,
                       column_count,
                       n,
                       n_eps,
                       counts.data());
        DBSCAN_CUDA_TRY(cudaGetLastError());
      }
    }
    cumulative_counts_kernel
      <<<launch_blocks(n, options.threads),
         options.threads,
         0,
         stream>>>(counts.data(), n, n_eps);
    DBSCAN_CUDA_TRY(cudaGetLastError());
  });
  if (backend == DistanceBackend::kCublas &&
      squared_norms_ready) {
    result.timings.neighborhood_ms += precomputed_norm_ms;
  }

  result.timings.core_marking_ms = measure_gpu(stream, [&] {
    launch_compute_core_limits(counts.data(),
                               n,
                               n_eps,
                               device_minpts.data(),
                               n_minpts,
                               core_limits.data(),
                               core_storage,
                               options.threads,
                               stream);
  });

  for (int sorted_eps = 0; sorted_eps < n_eps; ++sorted_eps) {
    const int original_eps =
      grid.eps_sorted_to_original[sorted_eps];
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
        "streaming neighbor counts must contain one self-neighbor per point");
    }
    directed_nnz += static_cast<std::int64_t>(inclusive_count - 1);
  }
  result.workspace.nnz = directed_nnz;

  counts.release();
  device_minpts.release();

  // After flattening, Union-Find is never used again for this batch. Reuse its
  // int32 storage in place for final labels: core entries retain their root;
  // non-core entries become MAX and are the only atomicMin targets in border
  // assignment. Thus core roots remain safe read sources under the alias.
  DeviceBuffer<int> parents(batch_items);
  DeviceBuffer<std::uint8_t> device_core_mask(batch_items);

  for (int group_offset = 0;
       group_offset < groups;
       group_offset += config_batch) {
    const int batch_groups =
      std::min(config_batch, groups - group_offset);
    const std::size_t active_batch_items =
      checked_elements(static_cast<std::size_t>(batch_groups),
                       static_cast<std::size_t>(n));

    result.timings.graph_or_union_ms += measure_gpu(stream, [&] {
      launch_initialize_parents(parents.data(),
                                batch_groups,
                                n,
                                options.threads,
                                stream);
      for (int row_start = 0; row_start < n; row_start += tile_side) {
        const int row_count =
          std::min(tile_side, n - row_start);
        for (int column_start = row_start;
             column_start < n;
             column_start += tile_side) {
          const int column_count =
            std::min(tile_side, n - column_start);
          produce(row_start,
                  row_count,
                  column_start,
                  column_count);
          launch_connect_tile(first_eps.data(),
                              row_start,
                              row_count,
                              column_start,
                              column_count,
                              core_limits.data(),
                              core_storage,
                              parents.data(),
                              n,
                              n_eps,
                              n_minpts,
                              group_offset,
                              batch_groups,
                              options.threads,
                              stream);
        }
      }
      launch_flatten_parents(parents.data(),
                             batch_groups,
                             n,
                             options.threads,
                             stream);
    });

    result.timings.border_assignment_ms += measure_gpu(stream, [&] {
      launch_initialize_outputs(core_limits.data(),
                                core_storage,
                                parents.data(),
                                parents.data(),
                                device_core_mask.data(),
                                n,
                                n_minpts,
                                group_offset,
                                static_cast<std::int64_t>(
                                  active_batch_items),
                                options.threads,
                                stream);
      for (int row_start = 0; row_start < n; row_start += tile_side) {
        const int row_count =
          std::min(tile_side, n - row_start);
        for (int column_start = row_start;
             column_start < n;
             column_start += tile_side) {
          const int column_count =
            std::min(tile_side, n - column_start);
          produce(row_start,
                  row_count,
                  column_start,
                  column_count);
          launch_assign_border_tile(first_eps.data(),
                                    row_start,
                                    row_count,
                                    column_start,
                                    column_count,
                                    core_limits.data(),
                                    core_storage,
                                    parents.data(),
                                    parents.data(),
                                    n,
                                    n_eps,
                                    n_minpts,
                                    group_offset,
                                    batch_groups,
                                    options.threads,
                                    stream);
        }
      }
      finalize_noise_kernel
        <<<launch_blocks(static_cast<std::int64_t>(
                           active_batch_items),
                         options.threads),
           options.threads,
           0,
           stream>>>(parents.data(),
                     static_cast<std::int64_t>(
                       active_batch_items));
      DBSCAN_CUDA_TRY(cudaGetLastError());
    });

    for (int local_group = 0;
         local_group < batch_groups;
         ++local_group) {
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
        parents.data() +
          static_cast<std::size_t>(local_group) * n,
        checked_bytes(static_cast<std::size_t>(n), sizeof(int)),
        cudaMemcpyDeviceToHost,
        stream));
      DBSCAN_CUDA_TRY(cudaMemcpyAsync(
        result.core_mask.data() +
          static_cast<std::size_t>(original_group) * n,
        device_core_mask.data() +
          static_cast<std::size_t>(local_group) * n,
        checked_bytes(static_cast<std::size_t>(n),
                      sizeof(std::uint8_t)),
        cudaMemcpyDeviceToHost,
        stream));
    }
    DBSCAN_CUDA_TRY(cudaStreamSynchronize(stream));
  }

  if (options.compact_labels) {
    for (int group = 0; group < groups; ++group) {
      compact_one_configuration(
        result.labels.data() + static_cast<std::size_t>(group) * n,
        n);
    }
  }

  result.timings.total_ms =
    result.timings.neighborhood_ms +
    result.timings.core_marking_ms +
    result.timings.graph_or_union_ms +
    result.timings.border_assignment_ms;
  const std::size_t tile_level_bytes = first_eps.bytes();
  const std::size_t cublas_workspace_bytes =
    squared_norms.bytes() + dot_products.bytes();
  result.workspace.fixed_bytes = count_phase_base;
  result.workspace.graph_bytes = 0;
  result.workspace.config_batch_bytes =
    parents.bytes() + device_core_mask.bytes();
  result.workspace.distance_workspace_bytes =
    tile_level_bytes + cublas_workspace_bytes;
  const std::size_t count_peak =
    checked_sum({count_phase_base,
                 tile_level_bytes,
                 may_use_cublas ? dot_products.bytes() : 0});
  const std::size_t state_peak =
    checked_sum({state_phase_base,
                 tile_level_bytes,
                 may_use_cublas ? dot_products.bytes() : 0});
  result.workspace.peak_bytes = std::max(count_peak, state_peak);
  return result;
}

} // namespace detail
} // namespace dbscan_multi
