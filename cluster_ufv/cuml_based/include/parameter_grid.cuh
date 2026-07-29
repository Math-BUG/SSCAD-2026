/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dbscan_multi {

struct ParameterGrid {
  std::vector<float> eps;
  std::vector<float> eps_squared;
  std::vector<int> minpts;
  std::vector<int> eps_sorted_to_original;
  std::vector<int> minpts_sorted_to_original;

  static ParameterGrid make(const float* eps_values,
                            int n_eps,
                            const int* minpts_values,
                            int n_minpts)
  {
    if (eps_values == nullptr || n_eps < 1) {
      throw std::invalid_argument("eps_values must contain at least one value");
    }
    if (minpts_values == nullptr || n_minpts < 1) {
      throw std::invalid_argument("minpts_values must contain at least one value");
    }
    if (static_cast<std::int64_t>(n_eps) * n_minpts > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("eps x minPts has more than INT_MAX configurations");
    }

    ParameterGrid grid;
    grid.eps.assign(eps_values, eps_values + n_eps);
    grid.minpts.assign(minpts_values, minpts_values + n_minpts);
    grid.eps_sorted_to_original.resize(n_eps);
    grid.minpts_sorted_to_original.resize(n_minpts);
    std::iota(grid.eps_sorted_to_original.begin(), grid.eps_sorted_to_original.end(), 0);
    std::iota(grid.minpts_sorted_to_original.begin(), grid.minpts_sorted_to_original.end(), 0);

    for (float eps : grid.eps) {
      if (!std::isfinite(eps) || eps < 0.0f) {
        throw std::invalid_argument("every eps must be finite and >= 0");
      }
      if (eps > std::sqrt(std::numeric_limits<float>::max())) {
        throw std::invalid_argument("eps squared is not representable as float32");
      }
    }
    for (int minpts : grid.minpts) {
      if (minpts < 1) { throw std::invalid_argument("every minPts must be >= 1"); }
    }

    std::stable_sort(grid.eps_sorted_to_original.begin(),
                     grid.eps_sorted_to_original.end(),
                     [&](int lhs, int rhs) { return grid.eps[lhs] < grid.eps[rhs]; });
    std::stable_sort(grid.minpts_sorted_to_original.begin(),
                     grid.minpts_sorted_to_original.end(),
                     [&](int lhs, int rhs) { return grid.minpts[lhs] < grid.minpts[rhs]; });

    std::vector<float> sorted_eps(n_eps);
    std::vector<int> sorted_minpts(n_minpts);
    for (int sorted = 0; sorted < n_eps; ++sorted) {
      sorted_eps[sorted] = grid.eps[grid.eps_sorted_to_original[sorted]];
    }
    for (int sorted = 0; sorted < n_minpts; ++sorted) {
      sorted_minpts[sorted] = grid.minpts[grid.minpts_sorted_to_original[sorted]];
    }
    grid.eps = std::move(sorted_eps);
    grid.minpts = std::move(sorted_minpts);
    grid.eps_squared.resize(n_eps);
    std::transform(grid.eps.begin(), grid.eps.end(), grid.eps_squared.begin(), [](float value) {
      return value * value;
    });
    return grid;
  }
};

} // namespace dbscan_multi
