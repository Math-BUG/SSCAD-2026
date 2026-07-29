/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include "dbscan_common.cuh"

namespace dbscan_multi {

// Parameter arrays are ordinary host pointers. DeviceInput::data is the only
// device pointer in this API; outputs are returned in host vectors.
RunResult run_dbscan_grid(DeviceInput input,
                          const float* eps_values,
                          int n_eps,
                          const int* minpts_values,
                          int n_minpts,
                          const RunOptions& options = {});

RunResult run_dbscan_single(DeviceInput input,
                            float eps,
                            int minpts,
                            const RunOptions& options = {});

RunResult run_dbscan_multi_eps(DeviceInput input,
                               const float* eps_values,
                               int n_eps,
                               int minpts,
                               const RunOptions& options = {});

RunResult run_dbscan_multi_minpts(DeviceInput input,
                                  float eps,
                                  const int* minpts_values,
                                  int n_minpts,
                                  const RunOptions& options = {});

RunResult run_dbscan_multi_both(DeviceInput input,
                                const float* eps_values,
                                int n_eps,
                                const int* minpts_values,
                                int n_minpts,
                                const RunOptions& options = {});

} // namespace dbscan_multi
