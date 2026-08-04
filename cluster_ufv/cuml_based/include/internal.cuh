/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include "dbscan_common.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace dbscan_multi {
namespace detail {

inline constexpr int kTiledDistanceRows        = 8;
inline constexpr int kTiledDistanceColumns     = 32;
inline constexpr int kTiledDistanceFeatureTile = 32;
inline constexpr int kCublasDistanceMaxRows    = 1024;

std::size_t scan_temp_storage_bytes_excluding_self(const int* inclusive_degree,
                                                   int* row_offsets,
                                                   int n,
                                                   cudaStream_t stream);

void inclusive_scan_degrees_excluding_self(const int* inclusive_degree,
                                           int* row_offsets,
                                           int n,
                                           void* temporary_storage,
                                           std::size_t temporary_storage_bytes,
                                           cudaStream_t stream);

void launch_count_neighbors_direct(const float* data,
                                   int n,
                                   int d,
                                   const float* eps_squared,
                                   int n_eps,
                                   int* counts,
                                   int batch_rows,
                                   int threads,
                                   cudaStream_t stream);

// Fixed-eps direct path. Each unordered pair is evaluated once per pass and
// contributes to both endpoint degrees. When pair_bits is non-null, the count
// pass also caches one adjacency bit per upper-triangular pair so CSR build can
// avoid recomputing distances entirely.
std::size_t fixed_eps_pair_bitset_bytes(int n);

void launch_count_neighbors_fixed_eps_triangular_direct(
  const float* data,
  int n,
  int d,
  float eps_squared,
  int* counts,
  std::uint32_t* pair_bits,
  std::size_t pair_bit_words,
  int threads,
  cudaStream_t stream);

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
  cudaStream_t stream);

void launch_count_neighbors_tiled(const float* data,
                                  int n,
                                  int d,
                                  const float* eps_squared,
                                  int n_eps,
                                  int* counts,
                                  int batch_rows,
                                  int threads,
                                  cudaStream_t stream);

void launch_compute_squared_norms_cublas(const float* data,
                                         int n,
                                         int d,
                                         float* squared_norms,
                                         int threads,
                                         cudaStream_t stream);

// Computes first_eps for a transient row_count x column_count tile. The output is
// row-major and uses n_eps as the sentinel for pairs outside max(eps) and for
// the diagonal/lower triangle (global row >= global column).
// This lower-level entry point lets graph builders consume classified tiles
// without materializing an N x N distance or level matrix.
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
                                  cudaStream_t stream);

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
                                   cudaStream_t stream);

void launch_sum_degrees(const int* degree,
                        int n,
                        unsigned long long* total,
                        int threads,
                        cudaStream_t stream);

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
                                   cudaStream_t stream);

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
                                  cudaStream_t stream);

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
                                   cudaStream_t stream);

void launch_compute_core_limits(const int* counts,
                                int n,
                                int n_eps,
                                const int* minpts,
                                int n_minpts,
                                void* core_limits,
                                ParameterIndexStorage limit_storage,
                                int threads,
                                cudaStream_t stream);

void launch_initialize_parents(int* parents,
                               int batch_groups,
                               int n,
                               int threads,
                               cudaStream_t stream);

void launch_connect_components(const int* row_offsets,
                               const int* column_indices,
                               const void* edge_levels,
                               ParameterIndexStorage edge_storage,
                               const void* core_limits,
                               ParameterIndexStorage limit_storage,
                               int* parents,
                               int n,
                               int n_eps,
                               int n_minpts,
                               int group_offset,
                               int batch_groups,
                               int threads,
                               cudaStream_t stream);

void launch_flatten_parents(int* parents,
                            int batch_groups,
                            int n,
                            int threads,
                            cudaStream_t stream);

void launch_assign_borders(const int* row_offsets,
                           const int* column_indices,
                           const void* edge_levels,
                           ParameterIndexStorage edge_storage,
                           const void* core_limits,
                           ParameterIndexStorage limit_storage,
                           const int* parents,
                           int* labels,
                           std::uint8_t* core_mask,
                           int n,
                           int n_eps,
                           int n_minpts,
                           int group_offset,
                           int batch_groups,
                           int threads,
                           cudaStream_t stream);

} // namespace detail
} // namespace dbscan_multi
