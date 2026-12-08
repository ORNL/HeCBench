#include "hip/hip_runtime.h"
#include <cassert>
#include <iostream>
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include <unistd.h>
#include <cmath>
#include <utility>

#include "eigen.h"
#include "matrix.h"
#include "lanczos.h"
#include "cycle_timer.h"

#define THREADS_PER_BLOCK 256

// Wavefront-level barrier. __syncwarp() is available on the NVIDIA backend and
// in ROCm 7.0 and newer; older ROCm releases fall back to a block barrier,
// which every thread of the block reaches as well.
#if defined(__HIP_PLATFORM_NVIDIA__) || defined(__HIP_PLATFORM_NVCC__) || \
    (HIP_VERSION_MAJOR >= 7)
#define WARP_SYNC() __syncwarp()
#else
#define WARP_SYNC() __syncthreads()
#endif

using std::cout;
using std::endl;
using std::vector;

/**
 * @brief   Cuda kernel function for vector dot product.
 *
 * @param   N   The vector size.
 * @param   x   The first input vector.
 * @param   y   The second input vector.
 * @param   z   The temp sum per block.
 */
template <typename T>
__global__ void dot_product_kernel(const int N, const T *x, const T *y,
    T *z) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ T result[THREADS_PER_BLOCK];

    if (index < N) {
        result[threadIdx.x] = x[index] * y[index];
    } else {
        result[threadIdx.x] = 0;
    }
    __syncthreads();

    int half = THREADS_PER_BLOCK / 2;
    while (half > 0) {
        if (threadIdx.x < half) {
            result[threadIdx.x] += result[threadIdx.x + half];
        }
        __syncthreads();
        half /= 2;
    }

    if (threadIdx.x == 0) {
        z[blockIdx.x] = result[0];
    }
}

/**
 * @brief   Cuda kernel function for vector multiply in place.
 *
 * @param   N   The vector size.
 * @param   x   The input vector.
 * @param   k   The value to multiply.
 */
template <typename T>
__global__ void multiply_inplace_kernel(const int N, T *x, const T k) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < N) {
        x[index] = x[index] * k;
    }
}



/**
 * @brief   Cuda kernel function for vector saxpy in place(y += a * x).
 *
 * @param   N   The vector size.
 * @param   y   The output vector.
 * @param   x   The input vector.
 * @param   a   The value to multiply.
 */
template <typename T>
__global__ void saxpy_inplace_kernel(const int N, T *y, const T *x,
    const T a) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < N) {
        y[index] += a * x[index];
    }
}


/**
 * @brief   Cuda kernel function for warp sparse matrix multiplication.
 *
 * @param   group_size  The number of threads used to calculate one row.
 * @param   rows        The row number of the matrix.
 * @param   begin_row   The row to begin from in this kernel launch.
 * @param   row_ptr     Row pointers in the CSR matrix.
 * @param   col_ind     Column indexes in the CSR matrix.
 * @param   values      Data values in the CSR matrix.
 * @param   x           The input vector x to multiply.
 * @param   y           The output vector y.
 */
template <typename T>
__global__ void warp_multiply_kernel(const int group_size, const int rows,
    const int begin_row, const int *row_ptr, const int *col_ind,
    const T *values, const T *x, T *y) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int r = index / group_size + begin_row;
    int lane = index % group_size;
    __shared__ volatile T result[THREADS_PER_BLOCK];

    result[threadIdx.x] = 0;
    if (r < rows) {
        int start = row_ptr[r];
        int end = row_ptr[r + 1];
        for (int i = start + lane; i < end; i+= group_size) {
            result[threadIdx.x] += values[i] * x[col_ind[i]];
        }
    }
    // All threads of the warp must reach the barriers below, so the reduction
    // is outside of the (r < rows) branch. A group of at most 32 threads never
    // spans a warp or wavefront.
    int half = group_size / 2;
    while (half > 0) {
        WARP_SYNC();
        if (lane < half) {
            result[threadIdx.x] += result[threadIdx.x + half];
        }
        half /= 2;
    }
    if (r < rows && lane == 0) {
        y[r] = result[threadIdx.x];
    }
}

template <typename T>
T device_dot_product(int n, const T *device_x, const T *device_y, T *device_scratch) {
    const int blocks = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    // Run kernel
    hipLaunchKernelGGL(HIP_KERNEL_NAME(dot_product_kernel<T>), dim3(blocks), dim3(THREADS_PER_BLOCK), 0, 0, 
        n, device_x, device_y, device_scratch);

    // Transfer result back from device to host
    T host_scratch[blocks];
    T result(0);
    hipMemcpy(host_scratch, device_scratch, sizeof(T) * blocks, hipMemcpyDeviceToHost);
    for (int i = 0; i < blocks; i++) {
        result += host_scratch[i];
    }
    return result;
}



/**
 * @brief   Caller function for naive Lanczos algorithm in CUDA.
 *
 * @param   m       The matrix to do operations on.
 * @param   v       The initial vector with norm 1.
 * @param   steps   The iteration times for lanczos algorithm.
 *
 * @return  The tridiagonal matrix result of lanczos algorithm.
 */
template <typename T>
symm_tridiag_matrix<T> gpu_lanczos(const csr_matrix<T> &m,
    const vector<T> &v, const int steps) {
    symm_tridiag_matrix<T> result(steps + 1);

    int rows = m.row_size();
    int cols = m.col_size();
    int nonzeros = m.nonzeros();
    const int blocks = (rows + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    assert(rows == cols);
    assert(cols == v.size());

    // Malloc device space
    int *row_ptr, *col_ind;
    T *values, *x, *x_prev, *y, *scratch;
    hipMalloc(&row_ptr, sizeof(int) * (rows + 1));
    hipMalloc(&col_ind, sizeof(int) * nonzeros);
    hipMalloc(&values, sizeof(T) * nonzeros);
    hipMalloc(&x, sizeof(T) * cols);
    hipMalloc(&x_prev, sizeof(T) * cols);
    hipMalloc(&y, sizeof(T) * cols);
    hipMalloc(&scratch, sizeof(T) * blocks);

    // Transfer data from host to device
    hipMemcpy(row_ptr, m.row_ptr_data(), sizeof(int) * (rows + 1),
        hipMemcpyHostToDevice);
    hipMemcpy(col_ind, m.col_ind_data(), sizeof(int) * nonzeros,
        hipMemcpyHostToDevice);
    hipMemcpy(values, m.values_data(), sizeof(T) * nonzeros,
        hipMemcpyHostToDevice);
    hipMemcpy(x, v.data(), sizeof(T) * cols, hipMemcpyHostToDevice);

    const int row_nonzeros = nonzeros / rows;
    int group_size = row_nonzeros > 16 ? 32 : 16;
    group_size = row_nonzeros > 8 ? group_size : 8;
    group_size = row_nonzeros > 4 ? group_size : 4;
    group_size = row_nonzeros > 2 ? group_size : 2;
    const int groups_per_block = THREADS_PER_BLOCK / group_size;
    const int multiply_blocks = (rows + groups_per_block - 1) / groups_per_block;
    // Run kernel and the values of alpha and beta are saved in the 'result' array
    double start_time = cycle_timer::current_seconds();
    for (int i = 0; i < steps; i++) {
        // y_i = M*x_i
        hipLaunchKernelGGL(HIP_KERNEL_NAME(warp_multiply_kernel<T>), dim3(multiply_blocks), dim3(THREADS_PER_BLOCK), 0, 0, group_size,
            rows, 0, row_ptr, col_ind, values, x, y);

        // alpha_i <- y_i*x_i
        T product = device_dot_product(rows, x, y, scratch);

        result.alpha(i) = product;

        // y_i <- y_i - alpha_i*x_i - beta_i*x_(i-1)
        hipLaunchKernelGGL(HIP_KERNEL_NAME(saxpy_inplace_kernel<T>), dim3(blocks), dim3(THREADS_PER_BLOCK), 0, 0, rows, y, x, -product);

        if (i > 0) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(saxpy_inplace_kernel<T>), dim3(blocks), dim3(THREADS_PER_BLOCK), 0, 0, rows,
                y, x_prev, -result.beta(i - 1));
        }
        std::swap(x, x_prev);

        // beta_(i+1) <- ||y_i||
        result.beta(i) = T(sqrt(device_dot_product(rows, y, y, scratch)));

        // x_(i+1) <- y_i / beta_(i+1)
        hipLaunchKernelGGL(HIP_KERNEL_NAME(multiply_inplace_kernel<T>), dim3(blocks), dim3(THREADS_PER_BLOCK), 0, 0, rows, y, 1 / result.beta(i));
        std::swap(x, y);
    }
    hipDeviceSynchronize();
    double end_time = cycle_timer::current_seconds();
    cout << "GPU Lanczos iterations: " << steps << endl;
    cout << "GPU Lanczos time: " << end_time - start_time << " sec" << endl;

    // Release device space
    hipFree(row_ptr);
    hipFree(col_ind);
    hipFree(values);
    hipFree(x);
    hipFree(x_prev);
    hipFree(y);
    hipFree(scratch);

    result.resize(steps);
    return result;
}

/**
 * @brief   Lanczos algorithm for eigendecomposition in CUDA.
 * 
 * @param   matrix  CSR matrix to decompose
 * @param   k       number of largest eigenvalues to compute
 * @param   steps   maximum steps for the iteration
 * @tparam  T       matrix element data type
 * @return  list of eigenvalues
 */
template <typename T>
vector<T> gpu_lanczos_eigen(const csr_matrix<T> &matrix, int k, int steps) {
    int cols = matrix.col_size();
    assert(cols > 0);
    vector<T> v(cols, 0);
    v[0] = 1;
    symm_tridiag_matrix<T> tridiag = gpu_lanczos(matrix, v, steps);
    return lanczos_no_spurious(tridiag, k);
}


template vector<float> gpu_lanczos_eigen(const csr_matrix<float> &matrix, int k, int steps);
template vector<double> gpu_lanczos_eigen(const csr_matrix<double> &matrix, int k, int steps);
