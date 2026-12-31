/*
   Copyright (c) 2022 Advanced Micro Devices, Inc. All rights reserved.

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
 */

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <openacc.h>


#define DO_NOT_OPTIMIZE_AWAY \
  unsigned i = 0;            \
  if (out) *out = args.args[i];

struct SmallKernelArgs {
  char args[16];
};

struct MediumKernelArgs {
  char args[256];
};

struct LargeKernelArgs {
  char args[4096];
};

// By reference: nvc++ copies a struct passed by value to a routine on the
// device, which for the 4 KB struct took about 100 us per launch.
#pragma acc routine seq
void KernelWithSmallArgs(const SmallKernelArgs& args, char* out) { DO_NOT_OPTIMIZE_AWAY; }

#pragma acc routine seq
void KernelWithMediumArgs(const MediumKernelArgs& args, char* out) { DO_NOT_OPTIMIZE_AWAY; }

#pragma acc routine seq
void KernelWithLargeArgs(const LargeKernelArgs& args, char* out) { DO_NOT_OPTIMIZE_AWAY; }

int main(int argc, char* argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  SmallKernelArgs small_kernel_args;
  MediumKernelArgs medium_kernel_args;
  LargeKernelArgs large_kernel_args;

  // warmup
  for (int i = 0; i < repeat; i++) {
    #pragma acc parallel copyin(small_kernel_args) num_gangs(1) num_workers(1) vector_length(1)
    {
      KernelWithSmallArgs(small_kernel_args, nullptr);
    }
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    #pragma acc parallel copyin(small_kernel_args) num_gangs(1) num_workers(1) vector_length(1)
    {
      KernelWithSmallArgs(small_kernel_args, nullptr);
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of kernelWithSmallArgs: %f (us)\n", (time * 1e-3f) / repeat);

  // warmup
  for (int i = 0; i < repeat; i++) {
    #pragma acc parallel copyin(medium_kernel_args) num_gangs(1) num_workers(1) vector_length(1)
    {
      KernelWithMediumArgs(medium_kernel_args, nullptr);
    }
  }

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    #pragma acc parallel copyin(medium_kernel_args) num_gangs(1) num_workers(1) vector_length(1)
    {
      KernelWithMediumArgs(medium_kernel_args, nullptr);
    }
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of kernelWithMediumArgs: %f (us)\n", (time * 1e-3f) / repeat);

  // warmup
  for (int i = 0; i < repeat; i++) {
    #pragma acc parallel copyin(large_kernel_args) num_gangs(1) num_workers(1) vector_length(1)
    {
      KernelWithLargeArgs(large_kernel_args, nullptr);
    }
  }

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    #pragma acc parallel copyin(large_kernel_args) num_gangs(1) num_workers(1) vector_length(1)
    {
      KernelWithLargeArgs(large_kernel_args, nullptr);
    }
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of kernelWithLargeArgs: %f (us)\n", (time * 1e-3f) / repeat);

  return 0;
}
