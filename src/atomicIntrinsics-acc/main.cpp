#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#include <openacc.h>
#include "reference.h"

template <class T>
void testcase(const int num, const int repeat)
{
  const size_t len = 1UL << num;
  unsigned int numThreads = 256;
  unsigned int numData = 7;
  unsigned int memSize = sizeof(T) * numData;
  const T data[] = {0, 0, (T)-256, 256, 255, 0, 255};
  T gpuData[7];

#pragma acc data create(gpuData[0:7])
  {
    for (int n = 0; n < repeat; n++) {
      memcpy(gpuData, data, memSize);
      #pragma acc update device (gpuData[0:7])

      #pragma acc parallel loop vector_length(numThreads)
      for (size_t i = 0; i < len; ++i)
      {
         #pragma acc atomic update
          gpuData[0] += (T)10;
         #pragma acc atomic update
          gpuData[1] -= (T)10;
         //#pragma acc atomic compare  
         // gpuData[2] = (gpuData[2] < number[i]) ? number[i] : gpuData[2];
         //#pragma acc atomic compare  
         // gpuData[3] = (gpuData[3] > number[i]) ? number[i] : gpuData[3];
         #pragma acc atomic update
          gpuData[4] &= (T)(2*i+7);
         #pragma acc atomic update
          gpuData[5] |= (T)(1 << i);
         #pragma acc atomic update
          gpuData[6] ^= (T)i;
      }

      #pragma acc parallel loop vector_length(256) reduction(max: gpuData[2])
      for (size_t i = 0; i < len; ++i)
         gpuData[2] = max(gpuData[2], (T)i);

      #pragma acc parallel loop vector_length(256) reduction(min: gpuData[3])
      for (size_t i = 0; i < len; ++i)
         gpuData[3] = min(gpuData[3], (T)i);
    }

    #pragma acc update host (gpuData[0:7])
    computeGold<T>(gpuData, len, false);

    auto start = std::chrono::steady_clock::now();

    for (int n = 0; n < repeat; n++) {
      // ignore result verification
      #pragma acc parallel loop vector_length(numThreads)
      for (size_t i = 0; i < len; ++i)
      {
         #pragma acc atomic update
          gpuData[0] += (T)10;
         #pragma acc atomic update
          gpuData[1] -= (T)10;
         //#pragma acc atomic compare  
         // gpuData[2] = (gpuData[2] < number[i]) ? number[i] : gpuData[2];
         //#pragma acc atomic compare  
         // gpuData[3] = (gpuData[3] > number[i]) ? number[i] : gpuData[3];
         #pragma acc atomic update
          gpuData[4] &= (T)(2*i+7);
         #pragma acc atomic update
          gpuData[5] |= (T)(1 << i);
         #pragma acc atomic update
          gpuData[6] ^= (T)i;
      }

      #pragma acc parallel loop vector_length(256) reduction(max: gpuData[2])
      for (size_t i = 0; i < len; ++i)
         gpuData[2] = max(gpuData[2], (T)i);

      #pragma acc parallel loop vector_length(256) reduction(min: gpuData[3])
      for (size_t i = 0; i < len; ++i)
         gpuData[3] = min(gpuData[3], (T)i);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);
  }
}

int main(int argc, char **argv)
{
  if (argc != 3) {
    printf("Usage: %s <number of atomic operations> <repeat>\n", argv[0]);
    return 1;
  }

  const int num = atoi(argv[1]);
  const int repeat = atoi(argv[2]);
  testcase<int>(num, repeat);
  testcase<unsigned int>(num, repeat);
  return 0;
}
