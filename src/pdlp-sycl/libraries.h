// Sparse matrix-vector product, dot product, and norm. oneMKL is the default.
// The open-source DPC++ compiler has no oneMKL for NVIDIA and AMD GPUs, where
// the libraries of the CUDA and HIP versions are called on the native queue:
//   USE_CUDA_LIBRARIES: cuBLAS and cuSPARSE
//   USE_HIP_LIBRARIES:  hipBLAS and hipSPARSE
// As in those versions, the scalar results are written to device memory.

#ifndef LIBRARIES_H
#define LIBRARIES_H

#if defined(USE_CUDA_LIBRARIES)

#include <cublas_v2.h>
#include <cusparse.h>
#define BLAS(name) cublas##name
#define BLAS_ENUM(name) CUBLAS_##name
#define SPARSE(name) cusparse##name
#define SPARSE_ENUM(name) CUSPARSE_##name
#define NATIVE_DOUBLE CUDA_R_64F
#define NATIVE_BACKEND sycl::backend::ext_oneapi_cuda

#elif defined(USE_HIP_LIBRARIES)

#include <hipblas/hipblas.h>
#include <hipsparse/hipsparse.h>
#define BLAS(name) hipblas##name
#define BLAS_ENUM(name) HIPBLAS_##name
#define SPARSE(name) hipsparse##name
#define SPARSE_ENUM(name) HIPSPARSE_##name
#define NATIVE_DOUBLE HIP_R_64F
#define NATIVE_BACKEND sycl::backend::ext_oneapi_hip

#else

#include <oneapi/mkl.hpp>

#endif

#include "../include/sycl_enqueue.h"
#include "../pdlp-cuda/cvar.h"
#include "support.h"

template <typename T>
using dvec = rmm::device_uvector<T>;

#ifdef NATIVE_BACKEND

#define CHECK(call)                                                    \
  do {                                                                 \
    const int status_ = static_cast<int>(call);                        \
    if (status_ != 0) {                                                \
      fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__,   \
              #call, status_);                                         \
      exit(1);                                                         \
    }                                                                  \
  } while (0)

// Call f(native queue) in the order of the SYCL queue
template <typename F>
void native_call(sycl::queue& q, F f)
{
  submit(q, [&](sycl::handler& cgh) {
    cgh.ext_codeplay_enqueue_native_command(
      [=](sycl::interop_handle ih) { f(ih.get_native_queue<NATIVE_BACKEND>()); });
  });
}

// A vector and its descriptor
struct spvec : dvec<double> {
  SPARSE(DnVecDescr_t) descr;
  spvec(size_t n, sycl::queue& q) : dvec<double>(n, q)
  {
    CHECK(SPARSE(CreateDnVec)(&descr, n, data(), NATIVE_DOUBLE));
  }
  ~spvec() { SPARSE(DestroyDnVec)(descr); }
};

// Libraries, and the constants one and zero on the device
struct handle_t {
  sycl::queue& q;
  BLAS(Handle_t) blas;
  SPARSE(Handle_t) sparse;
  dvec<double> one{std::vector<double>{1}, q}, zero{std::vector<double>{0}, q};
  explicit handle_t(sycl::queue& q) : q(q)
  {
    native_call(q, [this](auto native) {
      CHECK(BLAS(Create)(&blas));
      CHECK(BLAS(SetPointerMode)(blas, BLAS_ENUM(POINTER_MODE_DEVICE)));
      CHECK(BLAS(SetStream)(blas, native));
      CHECK(SPARSE(Create)(&sparse));
      CHECK(SPARSE(SetPointerMode)(sparse, SPARSE_ENUM(POINTER_MODE_DEVICE)));
      CHECK(SPARSE(SetStream)(sparse, native));
    });
    q.wait();
  }
  ~handle_t()
  {
    native_call(q, [this](auto) {
      BLAS(Destroy)(blas);
      SPARSE(Destroy)(sparse);
    });
    q.wait();
  }
  void dot(size_t n, const dvec<double>& x, const dvec<double>& y, dvec<double>& result)
  {
    native_call(q, [b = blas, n, x = x.data(), y = y.data(), r = result.data()](auto native) {
      CHECK(BLAS(SetStream)(b, native));
      CHECK(BLAS(Ddot)(b, (int)n, x, 1, y, 1, r));
    });
  }
  void norm(const dvec<double>& x, dvec<double>& result)
  {
    native_call(q, [b = blas, n = x.size(), x = x.data(), r = result.data()](auto native) {
      CHECK(BLAS(SetStream)(b, native));
      CHECK(BLAS(Dnrm2)(b, (int)n, x, 1, r));
    });
  }
};

struct matrix_t {
  handle_t& h;
  dvec<int> offsets, indices;
  dvec<double> values;
  SPARSE(SpMatDescr_t) descr;
  dvec<char>* buffer = nullptr;

  matrix_t(handle_t& h, const csr_t& A)
    : h(h), offsets(A.offsets, h.q), indices(A.indices, h.q), values(A.values, h.q)
  {
    CHECK(SPARSE(CreateCsr)(&descr, A.rows, A.cols, A.values.size(), offsets.data(),
                            indices.data(), values.data(), SPARSE_ENUM(INDEX_32I),
                            SPARSE_ENUM(INDEX_32I), SPARSE_ENUM(INDEX_BASE_ZERO), NATIVE_DOUBLE));
    spvec x(A.cols, h.q), y(A.rows, h.q);
    size_t bytes = 0;
    native_call(h.q, [&, this](auto) {
      CHECK(SPARSE(SpMV_bufferSize)(this->h.sparse, SPARSE_ENUM(OPERATION_NON_TRANSPOSE),
                                    this->h.one.data(), descr, x.descr, this->h.zero.data(),
                                    y.descr, NATIVE_DOUBLE, SPARSE_ENUM(SPMV_CSR_ALG2), &bytes));
    });
    h.q.wait();
    if (bytes > 0) buffer = new dvec<char>(bytes, h.q);
    // Analyze the sparsity pattern, which does not change when the values are scaled
    native_call(h.q, [&, this](auto native) {
      CHECK(SPARSE(SetStream)(this->h.sparse, native));
      CHECK(SPARSE(SpMV_preprocess)(this->h.sparse, SPARSE_ENUM(OPERATION_NON_TRANSPOSE),
                                    this->h.one.data(), descr, x.descr, this->h.zero.data(),
                                    y.descr, NATIVE_DOUBLE, SPARSE_ENUM(SPMV_CSR_ALG2),
                                    buffer ? buffer->data() : nullptr));
    });
    h.q.wait();
  }
  ~matrix_t()
  {
    h.q.wait();
    SPARSE(DestroySpMat)(descr);
    delete buffer;
  }
  void values_changed() {}
  // y = A x
  void spmv(const spvec& x, spvec& y)
  {
    native_call(h.q, [s = h.sparse, one = h.one.data(), zero = h.zero.data(), A = descr,
                      x = x.descr, y = y.descr,
                      b = buffer ? buffer->data() : nullptr](auto native) {
      CHECK(SPARSE(SetStream)(s, native));
      CHECK(SPARSE(SpMV)(s, SPARSE_ENUM(OPERATION_NON_TRANSPOSE), one, A, x, zero, y,
                         NATIVE_DOUBLE, SPARSE_ENUM(SPMV_CSR_ALG2), b));
    });
  }
};

#else  // oneMKL

using spvec = dvec<double>;

// Newer oneMKL releases take the number of nonzeros; older ones do not
template <typename I>
auto set_csr(int, sycl::queue& q, oneapi::mkl::sparse::matrix_handle_t A, I rows, I cols, I nnz,
             I* offsets, I* indices, double* values)
  -> decltype(oneapi::mkl::sparse::set_csr_data(q, A, rows, cols, nnz,
                                                oneapi::mkl::index_base::zero, offsets, indices,
                                                values))
{
  return oneapi::mkl::sparse::set_csr_data(q, A, rows, cols, nnz, oneapi::mkl::index_base::zero,
                                           offsets, indices, values);
}
template <typename I>
auto set_csr(long, sycl::queue& q, oneapi::mkl::sparse::matrix_handle_t A, I rows, I cols, I,
             I* offsets, I* indices, double* values)
  -> decltype(oneapi::mkl::sparse::set_csr_data(q, A, rows, cols, oneapi::mkl::index_base::zero,
                                                offsets, indices, values))
{
  return oneapi::mkl::sparse::set_csr_data(q, A, rows, cols, oneapi::mkl::index_base::zero,
                                           offsets, indices, values);
}

struct handle_t {
  sycl::queue& q;
  const bool is_cpu;
  dvec<double> one{std::vector<double>{1}, q};
  explicit handle_t(sycl::queue& q) : q(q), is_cpu(q.get_device().is_cpu()) {}
  // On a CPU device, oneMKL 2025.2 may start before the kernels submitted earlier
  // to the in-order queue are complete. The error was not seen with oneMKL 2026.3,
  // where the solver is still faster with the wait.
  void sync() { if (is_cpu) q.wait(); }
  void dot(size_t n, const dvec<double>& x, const dvec<double>& y, dvec<double>& result)
  {
    sync();
    oneapi::mkl::blas::column_major::dot(q, n, x.data(), 1, y.data(), 1, result.data());
  }
  void norm(const dvec<double>& x, dvec<double>& result)
  {
    sync();
    oneapi::mkl::blas::column_major::nrm2(q, x.size(), x.data(), 1, result.data());
  }
};

struct matrix_t {
  handle_t& h;
  const int rows, cols;
  dvec<int> offsets, indices;
  dvec<double> values;
  oneapi::mkl::sparse::matrix_handle_t descr = nullptr;

  matrix_t(handle_t& h, const csr_t& A)
    : h(h), rows(A.rows), cols(A.cols), offsets(A.offsets, h.q), indices(A.indices, h.q),
      values(A.values, h.q)
  {
    analyze();
  }
  ~matrix_t() { oneapi::mkl::sparse::release_matrix_handle(h.q, &descr).wait(); }
  void analyze()
  {
    oneapi::mkl::sparse::init_matrix_handle(&descr);
    set_csr(0, h.q, descr, rows, cols, (int)values.size(), offsets.data(), indices.data(),
            values.data());
    oneapi::mkl::sparse::optimize_gemv(h.q, oneapi::mkl::transpose::nontrans, descr);
    h.q.wait();
  }
  // The analysis may copy the values, and setting the data of an analyzed matrix
  // again does not replace the copy (oneMKL 2025.2 and 2026.3 on a CPU device), so
  // a new handle is needed
  void values_changed()
  {
    h.q.wait();
    oneapi::mkl::sparse::release_matrix_handle(h.q, &descr).wait();
    analyze();
  }
  // y = A x
  void spmv(const spvec& x, spvec& y)
  {
    h.sync();
    oneapi::mkl::sparse::gemv(h.q, oneapi::mkl::transpose::nontrans, 1.0, descr, x.data(), 0.0,
                              y.data());
  }
};

#endif

#endif
