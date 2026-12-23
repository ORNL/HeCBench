#include <chrono>
#include <stdio.h>
#include <hip/hip_runtime.h>

// reference
// https://stackoverflow.com/questions/59879285/whats-the-alternative-for-match-any-sync-on-compute-capability-6

// Return the mask of lanes that hold the same value as the calling lane.
// The loop runs once per distinct value and every lane takes the same number of
// iterations. __ballot() returns 64 bits for both wave sizes; the upper half is
// zero for wave32.
__device__ inline unsigned long long matchAny(unsigned long long value) {
  const unsigned lo = (unsigned)value, hi = (unsigned)(value >> 32);
  unsigned long long mask = 0;
  unsigned long long remaining = __ballot(1);
  while (remaining) {
    const int lane = __builtin_ctzll(remaining);
    const bool same = __builtin_amdgcn_readlane(lo, lane) == lo &&
                      __builtin_amdgcn_readlane(hi, lane) == hi;
    const unsigned long long matched = __ballot(same);
    if (same) mask = matched;
    remaining &= ~matched;
  }
  return mask;
}

// increment the value at ptr by 1 and return the old value (wave32 and wave64)
__device__ int atomicAggInc(int* ptr) {
  const unsigned long long mask = matchAny((unsigned long long)ptr);
  // number of lanes in the mask below the calling lane
  const int rank = __mbcnt_hi((unsigned)(mask >> 32), __mbcnt_lo((unsigned)mask, 0));
  int res = 0;
  if (rank == 0) {                          // leader does the update
    res = atomicAdd(ptr, __popcll(mask));
  }
  res = __shfl(res, __builtin_ctzll(mask)); // get leader's old value
  return res + rank;                        // compute old value
}

__global__ void k(int *d, int s) {
  int *ptr = d + threadIdx.x % s;
  atomicAggInc(ptr);
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  const int nBlocks = 65536;
  const int blockSize = 256;

  for (int ds = 32; ds >= 1; ds = ds / 2) {
    int *d_d, *h_d;
    h_d = new int[ds];
    hipMalloc(&d_d, ds*sizeof(int));
    hipMemset(d_d, 0, ds*sizeof(int));

    hipDeviceSynchronize();

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++)
      k<<<nBlocks, blockSize>>>(d_d, ds);
    hipDeviceSynchronize();

    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<float> time = end - start;
    printf("Total kernel time (%d locations): %f (s)\n", ds, time.count());

    hipMemcpy(h_d, d_d, ds*sizeof(int), hipMemcpyDeviceToHost);

    bool ok = true;
    for (int i = 0; i < ds; i++) {
      if (h_d[i] != blockSize / ds * nBlocks * repeat) {
        ok = false;
        break;
      }
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    hipFree(d_d);
    delete [] h_d;
  }
  return 0;
}
