/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "vector.h"
#include <string.h>    // memcpy
#define BLOCK_SIZE 256

#ifndef CPU_ONLY
__global__ void gpu_set_zero(int number_of_elements, 
  real* __restrict__ g_state_real, 
  real* __restrict__ g_state_imag)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_elements) {
    g_state_real[n] = 0;
    g_state_imag[n] = 0;
  }
}
#else
void cpu_set_zero(int number_of_elements, real* g_state_real, real* g_state_imag)
{
  for (int n = 0; n < number_of_elements; ++n) {
    g_state_real[n] = 0;
    g_state_imag[n] = 0;
  }
}
#endif

#ifndef CPU_ONLY
void Vector::initialize_gpu(int n)
{
  this->n = n;
  array_size = n * sizeof(real);
  CHECK(hipMalloc((void**)&real_part, array_size));
  CHECK(hipMalloc((void**)&imag_part, array_size));
}
#else
void Vector::initialize_cpu(int n)
{
  this->n = n;
  array_size = n * sizeof(real);
  real_part = new real[n];
  imag_part = new real[n];
}
#endif

Vector::Vector(int n)
{
#ifndef CPU_ONLY
  initialize_gpu(n);
  hipLaunchKernelGGL(gpu_set_zero, dim3((n - 1) / BLOCK_SIZE + 1), dim3(BLOCK_SIZE), 0, 0, n, real_part, imag_part);
  CHECK(hipGetLastError());
#else
  initialize_cpu(n);
  cpu_set_zero(n, real_part, imag_part);
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_copy_state(
  const int N,
  const real* __restrict__ in_real,
  const real* __restrict__ in_imag, 
        real* __restrict__ out_real, 
        real* __restrict__ out_imag)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    out_real[n] = in_real[n];
    out_imag[n] = in_imag[n];
  }
}
#else
void cpu_copy_state(int N, real* in_real, real* in_imag, real* out_real, real* out_imag)
{
  for (int n = 0; n < N; ++n) {
    out_real[n] = in_real[n];
    out_imag[n] = in_imag[n];
  }
}
#endif

Vector::Vector(Vector& original)
{
  // Just teach myself: one can access private members of another instance
  // of the class from within the class
#ifndef CPU_ONLY
  initialize_gpu(original.n);
  hipLaunchKernelGGL(gpu_copy_state, dim3((n - 1) / BLOCK_SIZE + 1), dim3(BLOCK_SIZE), 0, 0, 
    n, original.real_part, original.imag_part, real_part, imag_part);
  CHECK(hipGetLastError());
#else
  initialize_cpu(original.n);
  cpu_copy_state(n, original.real_part, original.imag_part, real_part, imag_part);
#endif
}

Vector::~Vector()
{
#ifndef CPU_ONLY
  CHECK(hipDeviceSynchronize());
  CHECK(hipFree(real_part));
  CHECK(hipFree(imag_part));
#else
  delete[] real_part;
  delete[] imag_part;
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_add_state(
  const int n, 
  const real*__restrict__ in_real,
  const real*__restrict__ in_imag, 
        real*__restrict__ out_real, 
        real*__restrict__ out_imag)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out_real[i] += in_real[i];
    out_imag[i] += in_imag[i];
  }
}
#else
void cpu_add_state(int n, real* in_real, real* in_imag, real* out_real, real* out_imag)
{
  for (int i = 0; i < n; ++i) {
    out_real[i] += in_real[i];
    out_imag[i] += in_imag[i];
  }
}
#endif

void Vector::add(Vector& other)
{
#ifndef CPU_ONLY
  hipLaunchKernelGGL(gpu_add_state, dim3((n - 1) / BLOCK_SIZE + 1), dim3(BLOCK_SIZE), 0, 0, 
    n, other.real_part, other.imag_part, real_part, imag_part);
  CHECK(hipGetLastError());
#else
  cpu_add_state(n, other.real_part, other.imag_part, real_part, imag_part);
#endif
}

void Vector::copy(Vector& other)
{
#ifndef CPU_ONLY
  hipLaunchKernelGGL(gpu_copy_state, dim3((n - 1) / BLOCK_SIZE + 1), dim3(BLOCK_SIZE), 0, 0, 
    n, other.real_part, other.imag_part, real_part, imag_part);
  CHECK(hipGetLastError());
#else
  cpu_copy_state(n, other.real_part, other.imag_part, real_part, imag_part);
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_apply_sz(
  const int n, 
  const real* __restrict__ in_real, 
  const real* __restrict__ in_imag, 
        real* __restrict__ out_real, 
        real* __restrict__ out_imag)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    if (i % 2 == 0) {
      out_real[i] = in_real[i];
      out_imag[i] = in_imag[i];
    } else {
      out_real[i] = -in_real[i];
      out_imag[i] = -in_imag[i];
    }
  }
}
#else
void cpu_apply_sz(int n, real* in_real, real* in_imag, real* out_real, real* out_imag)
{
  for (int i = 0; i < n; ++i) {
    if (i % 2 == 0) {
      out_real[i] = in_real[i];
      out_imag[i] = in_imag[i];
    } else {
      out_real[i] = -in_real[i];
      out_imag[i] = -in_imag[i];
    }
  }
}
#endif

void Vector::apply_sz(Vector& other)
{
#ifndef CPU_ONLY
  hipLaunchKernelGGL(gpu_apply_sz, dim3((n - 1) / BLOCK_SIZE + 1), dim3(BLOCK_SIZE), 0, 0, 
    n, other.real_part, other.imag_part, real_part, imag_part);
  CHECK(hipGetLastError());
#else
  cpu_apply_sz(n, other.real_part, other.imag_part, real_part, imag_part);
#endif
}

void Vector::copy_from_host(real* other_real, real* other_imag)
{
#ifndef CPU_ONLY
  CHECK(hipMemcpy(real_part, other_real, array_size, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(imag_part, other_imag, array_size, hipMemcpyHostToDevice));
#else
  memcpy(real_part, other_real, array_size);
  memcpy(imag_part, other_imag, array_size);
#endif
}

void Vector::copy_to_host(real* target_real, real* target_imag)
{
#ifndef CPU_ONLY
  CHECK(hipMemcpy(target_real, real_part, array_size, hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(target_imag, imag_part, array_size, hipMemcpyDeviceToHost));
#else
  memcpy(target_real, real_part, array_size);
  memcpy(target_imag, imag_part, array_size);
#endif
}

void Vector::swap(Vector& other)
{
  real* tmp_real = real_part;
  real* tmp_imag = imag_part;
  real_part = other.real_part, imag_part = other.imag_part;
  other.real_part = tmp_real;
  other.imag_part = tmp_imag;
}

#ifndef CPU_ONLY
// Keep the block-wide barriers for portability. Starting at the barrier
// after the offset-32 step, the first wave covers the remaining dependencies.
// A wave-wide __syncwarp() could replace those barriers only if every live
// lane of that wave calls it, including lanes 32-63 on wave64. Do not put
// the call inside the per-step lane predicate.
__device__ void warp_reduce(real* s_real, real* s_imag, int t)
{
  for (int m = 32; m > 0; m >>= 1) {
    if (t < m) {
      s_real[t] += s_real[t + m];
      s_imag[t] += s_imag[t + m];
    }
    __syncthreads();
  }
}
#endif

#ifndef CPU_ONLY
__global__ void gpu_find_inner_product_1(
  const int number_of_atoms,
  const real* __restrict__ g_final_state_real,
  const real* __restrict__ g_final_state_imag,
  const real* __restrict__ g_random_state_real,
  const real* __restrict__ g_random_state_imag,
        real* __restrict__ g_inner_product_real,
        real* __restrict__ g_inner_product_imag,
  const int g_offset)
{
  int tid = threadIdx.x;
  int n = blockIdx.x * blockDim.x + tid;
  int m;
  real a, b, c, d;
  __shared__ real s_data_real[BLOCK_SIZE];
  __shared__ real s_data_imag[BLOCK_SIZE];
  s_data_real[tid] = 0.0;
  s_data_imag[tid] = 0.0;

  if (n < number_of_atoms) {
    a = g_final_state_real[n];
    b = g_final_state_imag[n];
    c = g_random_state_real[n];
    d = g_random_state_imag[n];
    s_data_real[tid] = (a * c + b * d);
    s_data_imag[tid] = (b * c - a * d);
  }
  __syncthreads();

/*
  if (tid < 256) {
    m = tid + 256;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
*/

  if (tid < 128) {
    m = tid + 128;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
  if (tid < 64) {
    m = tid + 64;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
  warp_reduce(s_data_real, s_data_imag, tid);
  if (tid == 0) {
    g_inner_product_real[blockIdx.x + g_offset] = s_data_real[0];
    g_inner_product_imag[blockIdx.x + g_offset] = s_data_imag[0];
  }
}
#else
void cpu_find_inner_product_1(
  int grid_size,
  int number_of_atoms,
  real* g_final_state_real,
  real* g_final_state_imag,
  real* g_random_state_real,
  real* g_random_state_imag,
  real* g_inner_product_real,
  real* g_inner_product_imag,
  int g_offset)
{
  for (int m = 0; m < grid_size; ++m) {
    real s_data_real = 0.0;
    real s_data_imag = 0.0;
    for (int k = 0; k < BLOCK_SIZE; ++k) {
      int n = m * BLOCK_SIZE + k;
      if (n < number_of_atoms) {
        real a = g_final_state_real[n];
        real b = g_final_state_imag[n];
        real c = g_random_state_real[n];
        real d = g_random_state_imag[n];
        s_data_real += (a * c + b * d);
        s_data_imag += (b * c - a * d);
      }
    }
    g_inner_product_real[m + g_offset] = s_data_real;
    g_inner_product_imag[m + g_offset] = s_data_imag;
  }
}
#endif

void Vector::inner_product_1(int number_of_atoms, Vector& other, Vector& target, int offset)
{
  int grid_size = (number_of_atoms - 1) / BLOCK_SIZE + 1;
#ifndef CPU_ONLY
  hipLaunchKernelGGL(gpu_find_inner_product_1, dim3(grid_size), dim3(BLOCK_SIZE), 0, 0, 
    number_of_atoms, real_part, imag_part, other.real_part, other.imag_part, target.real_part,
    target.imag_part, offset);
  CHECK(hipGetLastError());
#else
  cpu_find_inner_product_1(
    grid_size, number_of_atoms, real_part, imag_part, other.real_part, other.imag_part,
    target.real_part, target.imag_part, offset);
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_find_inner_product_2(
  const int number_of_atoms,
  const real* __restrict__ g_inner_product_1_real,
  const real* __restrict__ g_inner_product_1_imag,
        real* __restrict__ g_inner_product_2_real,
        real* __restrict__ g_inner_product_2_imag)
{
  //<<<para.number_of_energy_points, BLOCK_SIZE)>>>
  int tid = threadIdx.x;
  int patch, n, m;

  __shared__ real s_data_real[BLOCK_SIZE];
  __shared__ real s_data_imag[BLOCK_SIZE];
  s_data_real[tid] = 0.0;
  s_data_imag[tid] = 0.0;
  int number_of_blocks = (number_of_atoms - 1) / BLOCK_SIZE + 1;
  int number_of_patches = (number_of_blocks - 1) / BLOCK_SIZE + 1;

  for (patch = 0; patch < number_of_patches; ++patch) {
    n = tid + patch * BLOCK_SIZE;
    if (n < number_of_blocks) {
      m = blockIdx.x * number_of_blocks + n;
      s_data_real[tid] += g_inner_product_1_real[m];
      s_data_imag[tid] += g_inner_product_1_imag[m];
    }
  }
  __syncthreads();

/*
  if (tid < 256) {
    m = tid + 256;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
*/

  if (tid < 128) {
    m = tid + 128;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
  if (tid < 64) {
    m = tid + 64;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
  warp_reduce(s_data_real, s_data_imag, tid);
  if (tid == 0) {
    g_inner_product_2_real[blockIdx.x] = s_data_real[0];
    g_inner_product_2_imag[blockIdx.x] = s_data_imag[0];
  }
}
#else
void cpu_find_inner_product_2(
  int number_of_moments,
  int grid_size,
  real* g_inner_product_1_real,
  real* g_inner_product_1_imag,
  real* g_inner_product_2_real,
  real* g_inner_product_2_imag)
{
  for (int m = 0; m < number_of_moments; ++m) {
    real s_data_real = 0.0;
    real s_data_imag = 0.0;
    for (int k = 0; k < grid_size; ++k) {
      int n = m * grid_size + k;
      s_data_real += g_inner_product_1_real[n];
      s_data_imag += g_inner_product_1_imag[n];
    }
    g_inner_product_2_real[m] = s_data_real;
    g_inner_product_2_imag[m] = s_data_imag;
  }
}
#endif

void Vector::inner_product_2(int number_of_atoms, int number_of_moments, Vector& target)
{
#ifndef CPU_ONLY
  hipLaunchKernelGGL(gpu_find_inner_product_2, dim3(number_of_moments), dim3(BLOCK_SIZE), 0, 0, 
    number_of_atoms, real_part, imag_part, target.real_part, target.imag_part);
  CHECK(hipGetLastError());
#else
  int grid_size = (number_of_atoms - 1) / BLOCK_SIZE + 1;
  cpu_find_inner_product_2(
    number_of_moments, grid_size, real_part, imag_part, target.real_part, target.imag_part);
#endif
}
