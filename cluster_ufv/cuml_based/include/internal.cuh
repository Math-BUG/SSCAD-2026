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

std::size_t scan_temp_storage_bytes(const int* degree, int* row_offsets, int n, cudaStream_t stream);

void inclusive_scan_degrees(const int* degree,
                            int* row_offsets,
                            int n,
                            void* temporary_storage,
                            std::size_t temporary_storage_bytes,
                            cudaStream_t stream);

void launch_count_neighbors(const float* data,
                            int n,
                            int d,
                            const float* eps_squared,
                            int n_eps,
                            int* counts,
                            int* max_degree,
                            int batch_rows,
                            int threads,
                            cudaStream_t stream);

void launch_sum_degrees(const int* degree,
                        int n,
                        unsigned long long* total,
                        int threads,
                        cudaStream_t stream);

void launch_build_adjacency(const float* data,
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
