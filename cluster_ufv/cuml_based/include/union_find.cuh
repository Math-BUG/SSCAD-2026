/*
 * Copyright 2026 SSCAD contributors
 * Licensed under the Apache License, Version 2.0.
 */
#pragma once

#include <cuda/atomic>
#include <cuda_runtime.h>

namespace dbscan_multi {
namespace detail {

__device__ __forceinline__ int atomic_load_parent(const int* address)
{
  // A relaxed device-scope load is sufficient because parent links carry no
  // payload: correctness depends only on observing an atomic value while CAS
  // monotonically moves roots toward a smaller representative.
  cuda::atomic_ref<int, cuda::thread_scope_device> parent(
    *const_cast<int*>(address));
  return parent.load(cuda::memory_order_relaxed);
}

__device__ __forceinline__ int find_root(int* parent, long long base, int point)
{
  // Every successful union hooks a larger root below a smaller root.  Parent
  // values are therefore monotonically non-increasing, which makes concurrent
  // path splitting safe: a CAS can only shorten a path and can never create a
  // cycle.  The CAS also avoids racing a hook performed by union_roots.
  int current = point;
  while (true) {
    const int next = atomic_load_parent(parent + base + current);
    if (next == current) { return current; }

    const int grandparent = atomic_load_parent(parent + base + next);
    if (grandparent != next) {
      (void)atomicCAS(parent + base + current, next, grandparent);
    }
    current = next;
  }
}

__device__ __forceinline__ void union_roots(int* parent, long long base, int lhs, int rhs)
{
  while (true) {
    const int lhs_root = find_root(parent, base, lhs);
    const int rhs_root = find_root(parent, base, rhs);
    if (lhs_root == rhs_root) { return; }

    const int higher = lhs_root > rhs_root ? lhs_root : rhs_root;
    const int lower  = lhs_root > rhs_root ? rhs_root : lhs_root;
    const int old    = atomicCAS(parent + base + higher, higher, lower);
    if (old == higher) { return; }
  }
}

} // namespace detail
} // namespace dbscan_multi
