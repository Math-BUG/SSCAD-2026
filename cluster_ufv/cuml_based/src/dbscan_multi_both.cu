/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#include "dbscan_multi.cuh"

namespace dbscan_multi {

RunResult run_dbscan_multi_both(DeviceInput input,
                                const float* eps_values,
                                int n_eps,
                                const int* minpts_values,
                                int n_minpts,
                                const RunOptions& options)
{
  return run_dbscan_grid(input, eps_values, n_eps, minpts_values, n_minpts, options);
}

} // namespace dbscan_multi
