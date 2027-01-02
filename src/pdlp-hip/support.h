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

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipsparse/hipsparse.h>

#include <hipcub/device/device_transform.hpp>  // ROCm 7.1 or later
#include <thrust/functional.h>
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

// The functions of libcu++ that the verbatim code calls
namespace cuda::std {
template <typename T> HDI T abs(T x) { return ::fabs(x); }
template <typename T> HDI T sqrt(T x) { return ::sqrt(x); }
template <typename T> HDI T exp(T x) { return ::exp(x); }
template <typename T> HDI T log(T x) { return ::log(x); }
template <typename T> HDI T log10(T x) { return ::log10(x); }
template <typename T> HDI T pow(T x, T y) { return ::pow(x, y); }
template <typename T> HDI T max(T x, T y) { return x < y ? y : x; }
}  // namespace cuda::std

namespace raft {

// Not the size of a wavefront, which is 64 in many AMD GPUs: reductions work on
// groups of 32 lanes. A wavefront of 64 lanes holds two such groups.
constexpr int WarpSize = 32;

template <typename T> HDI T abs(T x) { return cuda::std::abs(x); }
template <typename T> HDI T sqrt(T x) { return cuda::std::sqrt(x); }
template <typename T> HDI T exp(T x) { return cuda::std::exp(x); }
template <typename T> HDI T log(T x) { return cuda::std::log(x); }
template <typename T> HDI T pow(T x, T y) { return cuda::std::pow(x, y); }
template <typename T> HDI T min(T x, T y) { return y < x ? y : x; }
template <typename T> HDI T max(T x, T y) { return x < y ? y : x; }

// Sum over a group of WarpSize lanes; the result is valid in every lane. The
// offsets are less than WarpSize, so lanes do not read from another group. The
// version with a mask does not fit: a group may be half of the active wavefront.
template <typename T>
DI T warpReduce(T val)
{
  for (int offset = WarpSize / 2; offset > 0; offset /= 2)
    val += __shfl_xor(val, offset);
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
    CHECK(hipMalloc(&data_, n * sizeof(T)));
    CHECK(hipMemset(data_, 0, n * sizeof(T)));
  }
  explicit device_uvector(const std::vector<T>& v) : size_(v.size())
  {
    CHECK(hipMalloc(&data_, size_ * sizeof(T)));
    CHECK(hipMemcpy(data_, v.data(), size_ * sizeof(T), hipMemcpyHostToDevice));
  }
  ~device_uvector() { CHECK(hipFree(data_)); }
  device_uvector(const device_uvector&) = delete;
  device_uvector& operator=(const device_uvector&) = delete;

  T* data() { return data_; }
  const T* data() const { return data_; }
  size_t size() const { return size_; }

  // Read or write one element, which synchronizes with the device
  T element(size_t i) const
  {
    T v;
    CHECK(hipMemcpy(&v, data_ + i, sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
  void set_element(size_t i, T v)
  {
    CHECK(hipMemcpy(data_ + i, &v, sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> host() const
  {
    std::vector<T> v(size_);
    CHECK(hipMemcpy(v.data(), data_, size_ * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }

 private:
  T* data_ = nullptr;
  size_t size_;
};

}  // namespace rmm

#include "../pdlp-cuda/pdlp_types.h"

#endif
