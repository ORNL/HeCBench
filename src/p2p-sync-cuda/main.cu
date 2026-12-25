/*
 * p2p-sync: round-trip time of a 120-byte exchange between one warp on each of
 * two peer GPUs, using five synchronization protocols (Counter, LL8, LL128,
 * LL128-fenced, Sentinel).
 *
 * Reference: https://uccl-project.github.io/distml/gpu-communication/nvlink/
 * License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
 *
 * As upstream, the spin loops have no timeout, so a lost message hangs the
 * program. LL128 relies on NVLink keeping a 128-byte store from one warp
 * together; the payload checks detect a violation but do not prevent one.
 * LL128-fenced does not need that guarantee: the epoch is stored with
 * system-scope release after the payload, and polled with acquire before the
 * payload is read.
 *
 * Timer: all versions use the host's steady clock. Each trial launches the two
 * kernels twice, with the warm-up rounds only and with warm-up plus timed
 * rounds, and subtracts the two durations. This cancels the warm-up and the
 * average launch and wait cost. Their variation remains, divided by the number
 * of rounds.
 */
#include <cuda/atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "common.h"

#define CHECK(call)                                                     \
  do {                                                                  \
    auto err = (call);                                                  \
    if (err != cudaSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

template <class T>
using SysAtomic = cuda::atomic_ref<T, cuda::thread_scope_system>;

__device__ unsigned value(unsigned epoch, unsigned rank, unsigned word) {
  return 1 + (epoch * 2 + rank) * 32 +
         word;  // changes each exchange; zero is reserved
}
__device__ uint4 loadVector(uint4 const* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ void storeVector(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
// The two 64-bit halves of line[7]: payload words 28-29, then the epoch
__device__ u64& lineTail(Inbox* inbox, int half) {
  return reinterpret_cast<u64*>(&inbox->line[7])[half];
}

template <Mode M>
__device__ void send(Inbox* peer, unsigned epoch, unsigned rank) {
  unsigned const lane = threadIdx.x;
  unsigned const word = value(epoch, rank, lane);
  if constexpr (M == Counter) {
    if (lane < words) peer->data[lane] = word;
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.sys.global.add.u64 [%0], 1;" ::"l"(&peer->epoch)
                   : "memory");
    }
  } else if constexpr (M == LL8) {
    if (lane < words)
      SysAtomic<u64>(peer->packets[lane])
          .store((u64(epoch) << 32) | word, cuda::memory_order_relaxed);
  } else if constexpr (M == LL128) {
    unsigned x = value(epoch, rank, lane * 4);
    if (lane < 8)
      storeVector(peer->line + lane,
                  make_uint4(x, x + 1, lane == 7 ? epoch : x + 2,
                             lane == 7 ? 0 : x + 3));
  } else if constexpr (M == LL128Fenced) {
    unsigned x = value(epoch, rank, lane * 4);
    if (lane < 7)
      storeVector(peer->line + lane, make_uint4(x, x + 1, x + 2, x + 3));
    else if (lane == 7)
      SysAtomic<u64>(lineTail(peer, 0))
          .store((u64(x + 1) << 32) | x, cuda::memory_order_relaxed);
    __syncwarp();
    if (lane == 7)
      SysAtomic<u64>(lineTail(peer, 1))
          .store(u64(epoch), cuda::memory_order_release);
  } else if (lane < words) {
    // Publish after resetting our own slot in the preceding receive.
    SysAtomic<unsigned>(peer->data[lane])
        .store(word, cuda::memory_order_release);
  }
}

template <Mode M>
__device__ bool receive(Inbox* local, unsigned epoch, unsigned sender) {
  unsigned const lane = threadIdx.x;
  unsigned const expected = value(epoch, sender, lane);
  bool good = true;
  if constexpr (M == Counter) {
    if (lane == 0)
      while (SysAtomic<u64>(local->epoch).load(cuda::memory_order_acquire) <
             epoch) {
      }
    __syncwarp();
    if (lane < words) good = local->data[lane] == expected;
  } else if constexpr (M == LL8) {
    if (lane < words) {
      u64 packet;
      do {
        packet = SysAtomic<u64>(local->packets[lane])
                     .load(cuda::memory_order_relaxed);
      } while ((packet >> 32) != epoch);
      good = packet == ((u64(epoch) << 32) | expected);
    }
  } else if constexpr (M == LL128 || M == LL128Fenced) {
    if constexpr (M == LL128Fenced) {
      if (lane == 7)
        while (SysAtomic<u64>(lineTail(local, 1))
                   .load(cuda::memory_order_acquire) != epoch) {
        }
      __syncwarp();
    }
    if (lane < 8) {
      uint4 v;
      if constexpr (M == LL128) {
        do {
          v = loadVector(local->line + lane);
        } while (__any_sync(0xff, lane == 7 && (v.z != epoch || v.w != 0)));
      }
      v = loadVector(local->line + lane);  // reload after the flag, as in NCCL
      unsigned x = value(epoch, sender, lane * 4);
      good = v.x == x && v.y == x + 1 &&
             (lane == 7 || (v.z == x + 2 && v.w == x + 3));
    }
  } else if (lane < words) {
    SysAtomic<unsigned> slot(local->data[lane]);
    unsigned word;
    do {
      word = slot.load(cuda::memory_order_acquire);
    } while (word == 0);
    good = word == expected;
    slot.store(0, cuda::memory_order_relaxed);
  }
  __syncwarp();  // consume the whole message before replying or reusing a slot
  return good;
}

template <Mode M>
__global__ void exchange(Inbox* local, Inbox* peer, unsigned* badLanes,
                         unsigned rank, unsigned total) {
  bool good = true;
  for (unsigned e = 1; e <= total; ++e) {
    if (rank == 0) {
      send<M>(peer, e, rank);
      good &= receive<M>(local, e, 1);
    } else {
      good &= receive<M>(local, e, 0);
      send<M>(peer, e, rank);
    }
  }
  unsigned bad = __ballot_sync(0xffffffffu, !good);
  if (threadIdx.x == 0) *badLanes = bad;
}

// First pair with peer access and native atomics in both directions.
bool findPair(int (&gpu)[2]) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      int access[2], atomics[2];
      CHECK(cudaDeviceCanAccessPeer(&access[0], i, j));
      CHECK(cudaDeviceCanAccessPeer(&access[1], j, i));
      if (!access[0] || !access[1]) continue;
      CHECK(cudaDeviceGetP2PAttribute(
          &atomics[0], cudaDevP2PAttrNativeAtomicSupported, i, j));
      CHECK(cudaDeviceGetP2PAttribute(
          &atomics[1], cudaDevP2PAttrNativeAtomicSupported, j, i));
      if (atomics[0] && atomics[1]) {
        gpu[0] = i;
        gpu[1] = j;
        return true;
      }
    }
  return false;
}

int main(int argc, char** argv) {
  int const rounds = argc > 1 ? std::atoi(argv[1]) : 131072;
  if (argc > 2 || rounds < 1 || rounds > maxRounds) {
    std::fprintf(stderr, "Usage: %s [rounds, 1 to %d]\n", argv[0], maxRounds);
    return 1;
  }
  int gpu[2];
  if (!findPair(gpu)) {
    std::printf("Two or more GPUs with Peer-to-Peer access and native peer "
                "atomics are required for %s.\nWaiving test.\n", argv[0]);
    return 0;
  }

  Inbox* inbox[2];
  unsigned* badLanes[2];
  for (int rank : {0, 1}) {
    CHECK(cudaSetDevice(gpu[rank]));
    CHECK(cudaDeviceEnablePeerAccess(gpu[1 - rank], 0));
    CHECK(cudaMalloc(&inbox[rank], sizeof(Inbox)));
    CHECK(cudaMalloc(&badLanes[rank], sizeof(unsigned)));
  }
  char const* names[] = {"Counter", "LL8", "LL128", "LL128-fenced", "Sentinel"};
  auto const kernels = std::array{exchange<Counter>, exchange<LL8>,
                                  exchange<LL128>, exchange<LL128Fenced>,
                                  exchange<Sentinel>};
  std::array<double, trials> times[modes];
  bool failed = false;
  bool unresolved = false;  // timed rounds lost in launch-time variation
  // Run each protocol across multiple trials, rotating order to reduce bias.
  // Trial -1 only ramps up the GPU clocks; its time is not recorded.
  for (int trial = -1; trial < trials; ++trial) {
    int const timedRounds = trial < 0 ? rampRounds : rounds;
    for (int offset = 0; offset < modes; ++offset) {
      int mode = (trial + modes + offset) % modes;
      // Measure warm-up only (0) and warm-up + timed rounds (1) so their
      // difference cancels warm-up and average launch overhead
      double elapsed[2];  // us
      for (int timed : {0, 1}) {
        // Clear both inboxes and synchronize before starting the exchange
        for (int rank : {0, 1}) {
          CHECK(cudaSetDevice(gpu[rank]));
          CHECK(cudaMemset(inbox[rank], 0, sizeof(Inbox)));
          CHECK(cudaDeviceSynchronize());
        }
        auto const start = std::chrono::steady_clock::now();
        // Launch responder (rank 1) before initiator (rank 0); submit both
        // before waiting since the two kernels synchronize with each other
        for (int rank : {1, 0}) {
          CHECK(cudaSetDevice(gpu[rank]));
          kernels[mode]<<<1, 32>>>(inbox[rank], inbox[1 - rank], badLanes[rank],
                                   rank, timed ? warmup + timedRounds : warmup);
          CHECK(cudaGetLastError());
        }
        for (int rank : {0, 1}) {
          CHECK(cudaSetDevice(gpu[rank]));
          CHECK(cudaDeviceSynchronize());
        }
        elapsed[timed] = std::chrono::duration<double, std::micro>(
                             std::chrono::steady_clock::now() - start)
                             .count();
        // Verify payload integrity on both ranks
        for (int rank : {0, 1}) {
          unsigned bad;
          CHECK(cudaSetDevice(gpu[rank]));
          CHECK(cudaMemcpy(&bad, badLanes[rank], sizeof(bad),
                           cudaMemcpyDeviceToHost));
          if (bad) {
            std::fprintf(stderr, "%s rank %d payload mismatch: %x\n",
                         names[mode], rank, bad);
            failed = true;
          }
        }
        if (failed) goto cleanup;
      }
      if (trial < 0) continue;
      times[mode][trial] = (elapsed[1] - elapsed[0]) / rounds;
      unresolved |= elapsed[1] <= elapsed[0];
    }
  }
  if (unresolved)
    std::fprintf(stderr, "Warning: %d rounds are too few for reliable timing\n",
                 rounds);
  std::puts("protocol,payload_bytes,median_rtt_us");
  for (int mode = 0; mode < modes; ++mode) {
    auto& samples = times[mode];
    std::sort(samples.begin(), samples.end());
    std::printf("%s,%zu,%.4f\n", names[mode], words * sizeof(unsigned),
                samples[trials / 2]);
  }
cleanup:
  std::puts(failed ? "FAIL" : "PASS");
  for (int rank : {0, 1}) {
    CHECK(cudaSetDevice(gpu[rank]));
    CHECK(cudaFree(inbox[rank]));
    CHECK(cudaFree(badLanes[rank]));
  }
  return failed ? 1 : 0;
}
