// Minimal stand-ins for the CUDA, Thrust, RAFT and RMM names that the verbatim
// code in pdlp_functors.h refers to. Include it after the library headers.

#ifndef SUPPORT_H
#define SUPPORT_H

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <tuple>
#include <vector>

#include <sycl/sycl.hpp>

// The headers of cuBLAS and hipBLAS may define the first three
#undef __host__
#undef __device__
#undef __forceinline__
#define __host__
#define __device__
#define __forceinline__ inline
#define HD
#define HDI inline

// Disabled in the release build of cuOpt
#define cuopt_assert(cond, msg)
#define PDLP_DEBUG_DEVICE_LOG(...)

namespace cuda::std {
template <typename T> T abs(T x) { return sycl::fabs(x); }
template <typename T> T sqrt(T x) { return sycl::sqrt(x); }
template <typename T> T exp(T x) { return sycl::exp(x); }
template <typename T> T log(T x) { return sycl::log(x); }
template <typename T> T log10(T x) { return sycl::log10(x); }
template <typename T> T max(T x, T y) { return x < y ? y : x; }
}  // namespace cuda::std

namespace thrust {

template <typename... T>
using tuple = std::tuple<T...>;
using std::get;

inline int make_counting_iterator(int start) { return start; }

// op(start), op(start + 1), ...
template <typename Op>
struct transform_iterator {
  int start;
  Op op;
  auto operator[](size_t i) const
  {
    Op f = op;  // some functors of cuOpt are not constant
    return f(start + static_cast<int>(i));
  }
};

template <typename Op>
transform_iterator<Op> make_transform_iterator(int start, Op op) { return {start, op}; }

}  // namespace thrust

namespace raft {

template <typename T> T abs(T x) { return sycl::fabs(x); }
template <typename T> T sqrt(T x) { return sycl::sqrt(x); }
template <typename T> T exp(T x) { return sycl::exp(x); }
template <typename T> T log(T x) { return sycl::log(x); }
template <typename T> T pow(T x, T y) { return sycl::pow(x, y); }
template <typename T> T min(T x, T y) { return y < x ? y : x; }
template <typename T> T max(T x, T y) { return x < y ? y : x; }

// The values are non-negative, so they are ordered as their bit patterns
inline void myAtomicMax(double* address, double val)
{
  sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space>
    ref(*reinterpret_cast<unsigned long long*>(address));
  ref.fetch_max(sycl::bit_cast<unsigned long long>(val));
}

}  // namespace raft

namespace rmm {

template <typename T>
class device_uvector {
 public:
  device_uvector(size_t n, sycl::queue& q) : q_(q), size_(n)
  {
    data_ = allocate();
    q_.memset(data_, 0, n * sizeof(T));
  }
  device_uvector(const std::vector<T>& v, sycl::queue& q) : q_(q), size_(v.size())
  {
    data_ = allocate();
    q_.memcpy(data_, v.data(), size_ * sizeof(T)).wait();
  }
  ~device_uvector()
  {
    q_.wait();
    sycl::free(data_, q_);
  }
  device_uvector(const device_uvector&) = delete;
  device_uvector& operator=(const device_uvector&) = delete;

  T* data() { return data_; }
  const T* data() const { return data_; }
  size_t size() const { return size_; }

  // Read or write one element, which synchronizes with the device
  T element(size_t i) const
  {
    T v;
    q_.memcpy(&v, data_ + i, sizeof(T)).wait();
    return v;
  }
  void set_element(size_t i, T v) { q_.memcpy(data_ + i, &v, sizeof(T)).wait(); }
  std::vector<T> host() const
  {
    std::vector<T> v(size_);
    q_.memcpy(v.data(), data_, size_ * sizeof(T)).wait();
    return v;
  }

 private:
  T* allocate()
  {
    T* p = sycl::malloc_device<T>(size_, q_);
    if (p == nullptr) {
      fprintf(stderr, "Failed to allocate %zu bytes on the device\n", size_ * sizeof(T));
      exit(1);
    }
    return p;
  }
  sycl::queue& q_;
  T* data_ = nullptr;
  size_t size_;
};

}  // namespace rmm

namespace cuopt {
struct double2 {
  double x, y;
};
using sycl::isfinite;
}  // namespace cuopt

#include "../pdlp-cuda/pdlp_types.h"

#endif
