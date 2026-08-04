/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include "dbscan_common.cuh"

namespace dbscan_multi {
namespace detail {

// Exact DBSCAN pipeline that computes every unordered distance once and keeps
// only first_eps(i,j) in a compact upper-triangular array. The representation
// is substantially smaller than a dense directed CSR and removes all distance
// recomputation from connected-components and border assignment.
RunResult run_dbscan_grid_packed(DeviceInput input,
                                 const float* eps_values,
                                 int n_eps,
                                 const int* minpts_values,
                                 int n_minpts,
                                 const RunOptions& options);

} // namespace detail
} // namespace dbscan_multi
