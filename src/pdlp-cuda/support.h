// Minimal stand-ins for the RAFT and RMM types and macros that the code in
// pdlp_functors.h and pdlp_kernels.h refers to.

#ifndef SUPPORT_H
#define SUPPORT_H

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>

#include <cub/device/device_transform.cuh>
#include <cuda/std/cmath>
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

#define CHECK(call)                                                    \
  do {                                                                 \
    const int status_ = static_cast<int>(call);                        \
    if (status_ != 0) {                                                \
      fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__,   \
              #call, status_);                                         \
      exit(1);                                                         \
    }                                                                  \
  } while (0)

#define HD  __host__ __device__
#define HDI inline __host__ __device__
#define DI  inline __device__

// Disabled in the release build of cuOpt
#define cuopt_assert(cond, msg)
#define PDLP_DEBUG_DEVICE_LOG(...)

namespace raft {

constexpr int WarpSize = 32;

template <typename T> HDI T abs(T x) { return cuda::std::abs(x); }
template <typename T> HDI T sqrt(T x) { return cuda::std::sqrt(x); }
template <typename T> HDI T exp(T x) { return cuda::std::exp(x); }
template <typename T> HDI T log(T x) { return cuda::std::log(x); }
template <typename T> HDI T pow(T x, T y) { return cuda::std::pow(x, y); }
template <typename T> HDI T min(T x, T y) { return y < x ? y : x; }
template <typename T> HDI T max(T x, T y) { return x < y ? y : x; }

// Sum over the lanes of a warp; the result is valid in every lane
template <typename T>
DI T warpReduce(T val)
{
  for (int offset = WarpSize / 2; offset > 0; offset /= 2)
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  return val;
}

// The values are non-negative, so they are ordered as their bit patterns
DI void myAtomicMax(double* address, double val)
{
  atomicMax(reinterpret_cast<unsigned long long*>(address),
            static_cast<unsigned long long>(__double_as_longlong(val)));
}

}  // namespace raft

namespace rmm {

template <typename T>
class device_uvector {
 public:
  explicit device_uvector(size_t n) : size_(n)
  {
    CHECK(cudaMalloc(&data_, n * sizeof(T)));
    CHECK(cudaMemset(data_, 0, n * sizeof(T)));
  }
  explicit device_uvector(const std::vector<T>& v) : size_(v.size())
  {
    CHECK(cudaMalloc(&data_, size_ * sizeof(T)));
    CHECK(cudaMemcpy(data_, v.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~device_uvector() { cudaFree(data_); }
  device_uvector(const device_uvector&) = delete;
  device_uvector& operator=(const device_uvector&) = delete;

  T* data() { return data_; }
  const T* data() const { return data_; }
  size_t size() const { return size_; }

  // Read or write one element, which synchronizes with the device
  T element(size_t i) const
  {
    T v;
    CHECK(cudaMemcpy(&v, data_ + i, sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
  void set_element(size_t i, T v)
  {
    CHECK(cudaMemcpy(data_ + i, &v, sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> host() const
  {
    std::vector<T> v(size_);
    CHECK(cudaMemcpy(v.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }

 private:
  T* data_ = nullptr;
  size_t size_;
};

}  // namespace rmm

#include "pdlp_types.h"

#endif
