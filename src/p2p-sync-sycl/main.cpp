/*
 * p2p-sync: round-trip time of a 120-byte exchange between one 32-item
 * work-group on each of two peer GPUs, using five synchronization protocols
 * (Counter, LL8, LL128, LL128-fenced, Sentinel).
 *
 * Reference: https://uccl-project.github.io/distml/gpu-communication/nvlink/
 * License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
 *
 * Differences from CUDA:
 * - Lanes: a lane is a work-item of a 32-item work-group. The barrier is a
 *   sub-group barrier if one sub-group holds the whole group (as on NVIDIA
 *   GPUs), otherwise a work-group barrier.
 * - Memory: on AMD GPUs the inboxes must be fine-grained, as in the HIP version.
 *   Default (coarse-grained) device memory is only coherent between GPUs at
 *   kernel boundaries, and polling it hangs on MI210. SYCL cannot request
 *   fine-grained device memory, so with USE_HIP the inboxes are allocated with
 *   the HIP API. Without USE_HIP the test is waived on AMD GPUs.
 * - LL128: fence-free LL128 needs a single 16-byte access per lane and an
 *   interconnect that keeps a 128-byte store from one warp together. SYCL
 *   guarantees neither. A plain vector type (rawUint4) provides the first, and
 *   NVLink is relied on for the second on NVIDIA GPUs; on AMD GPUs the second
 *   is not guaranteed. The payload checks detect a violation but do not prevent
 *   one. LL128-fenced needs neither: the epoch is stored with system-scope
 *   release after the payload, and polled with acquire before the payload is
 *   read.
 *
 * As in the CUDA version, the spin loops have no timeout, so a lost message
 * hangs the program.
 *
 * Timer: all versions use the host's steady clock. Each trial launches the two
 * kernels twice, with the warm-up rounds only and with warm-up plus timed
 * rounds, and subtracts the two durations. This cancels the warm-up and the
 * average launch and wait cost. Their variation remains, divided by the number
 * of rounds.
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <sycl/sycl.hpp>
#ifdef USE_HIP
#include <hip/hip_runtime_api.h>
#include <sycl/ext/oneapi/backend/hip.hpp>
#endif
#include "common.h"

using order = sycl::memory_order;
template <class T>
using SysAtomic =
    sycl::atomic_ref<T, order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>;
constexpr unsigned lanes = 32;
// sycl::uint4 is a class; this plain vector makes each access a single
// 16-byte load or store
typedef unsigned rawUint4 __attribute__((ext_vector_type(4)));

struct Lanes {
  sycl::nd_item<1> item;
  bool oneSubGroup;

  explicit Lanes(sycl::nd_item<1> const& it)
      : item(it),
        oneSubGroup(it.get_sub_group().get_group_linear_range() == 1) {}
  unsigned id() const { return item.get_local_linear_id(); }
  void barrier() const {
    if (oneSubGroup)
      sycl::group_barrier(item.get_sub_group());
    else
      sycl::group_barrier(item.get_group());
  }
  bool any(bool p) const {
    return oneSubGroup ? sycl::any_of_group(item.get_sub_group(), p)
                       : sycl::any_of_group(item.get_group(), p);
  }
};

inline unsigned value(unsigned epoch, unsigned rank, unsigned word) {
  return 1 + (epoch * 2 + rank) * 32 +
         word;  // changes each exchange; zero is reserved
}
inline sycl::uint4 loadVector(sycl::uint4 const* p) {
  rawUint4 v = *reinterpret_cast<rawUint4 const volatile*>(p);
  return sycl::uint4(v.x, v.y, v.z, v.w);
}
inline void storeVector(sycl::uint4* p, sycl::uint4 v) {
  *reinterpret_cast<rawUint4 volatile*>(p) =
      rawUint4{v.x(), v.y(), v.z(), v.w()};
}
// The two 64-bit halves of line[7]: payload words 28-29, then the epoch
inline u64& lineTail(Inbox* inbox, int half) {
  return reinterpret_cast<u64*>(&inbox->line[7])[half];
}

template <Mode M>
void send(Lanes const& group, Inbox* peer, unsigned epoch, unsigned rank) {
  unsigned const lane = group.id();
  unsigned const word = value(epoch, rank, lane);
  if constexpr (M == Counter) {
    if (lane < words) peer->data[lane] = word;
    group.barrier();
    if (lane == 0) SysAtomic<u64>(peer->epoch).fetch_add(1, order::release);
  } else if constexpr (M == LL8) {
    if (lane < words)
      SysAtomic<u64>(peer->packets[lane])
          .store((u64(epoch) << 32) | word, order::relaxed);
  } else if constexpr (M == LL128) {
    unsigned x = value(epoch, rank, lane * 4);
    if (lane < 8)
      storeVector(peer->line + lane,
                  sycl::uint4(x, x + 1, lane == 7 ? epoch : x + 2,
                              lane == 7 ? 0 : x + 3));
  } else if constexpr (M == LL128Fenced) {
    unsigned x = value(epoch, rank, lane * 4);
    if (lane < 7)
      storeVector(peer->line + lane, sycl::uint4(x, x + 1, x + 2, x + 3));
    else if (lane == 7)
      SysAtomic<u64>(lineTail(peer, 0))
          .store((u64(x + 1) << 32) | x, order::relaxed);
    group.barrier();
    if (lane == 7)
      SysAtomic<u64>(lineTail(peer, 1)).store(epoch, order::release);
  } else if (lane < words) {
    // Publish after resetting our own slot in the preceding receive.
    SysAtomic<unsigned>(peer->data[lane]).store(word, order::release);
  }
}

template <Mode M>
bool receive(Lanes const& group, Inbox* local, unsigned epoch, unsigned sender) {
  unsigned const lane = group.id();
  unsigned const expected = value(epoch, sender, lane);
  bool good = true;
  if constexpr (M == Counter) {
    if (lane == 0)
      while (SysAtomic<u64>(local->epoch).load(order::acquire) < epoch) {
      }
    group.barrier();
    if (lane < words) good = local->data[lane] == expected;
  } else if constexpr (M == LL8) {
    if (lane < words) {
      u64 packet;
      do {
        packet = SysAtomic<u64>(local->packets[lane]).load(order::relaxed);
      } while ((packet >> 32) != epoch);
      good = packet == ((u64(epoch) << 32) | expected);
    }
  } else if constexpr (M == LL128 || M == LL128Fenced) {
    if constexpr (M == LL128Fenced) {
      if (lane == 7)
        while (SysAtomic<u64>(lineTail(local, 1)).load(order::acquire) !=
               epoch) {
        }
      group.barrier();
    } else {
      // lanes 8..31 take part in the vote.
      bool wait;
      do {
        wait = false;
        if (lane < 8) {
          sycl::uint4 v = loadVector(local->line + lane);
          wait = lane == 7 && (v.z() != epoch || v.w() != 0);
        }
      } while (group.any(wait));
    }
    if (lane < 8) {
      sycl::uint4 v =
          loadVector(local->line + lane);  // reload after the flag, as in NCCL
      unsigned x = value(epoch, sender, lane * 4);
      good = v.x() == x && v.y() == x + 1 &&
             (lane == 7 || (v.z() == x + 2 && v.w() == x + 3));
    }
  } else if (lane < words) {
    SysAtomic<unsigned> slot(local->data[lane]);
    unsigned word;
    do {
      word = slot.load(order::acquire);
    } while (word == 0);
    good = word == expected;
    slot.store(0, order::relaxed);
  }
  group.barrier();  // consume the whole message before replying or reusing a slot
  return good;
}

template <Mode M>
sycl::event exchange(sycl::queue& q, Inbox* local, Inbox* peer, unsigned* badLanes,
                     unsigned rank, unsigned total) {
  return q.parallel_for(
      sycl::nd_range<1>(lanes, lanes), [=](sycl::nd_item<1> item) {
        Lanes const group(item);
        bool good = true;
        for (unsigned e = 1; e <= total; ++e) {
          if (rank == 0) {
            send<M>(group, peer, e, rank);
            good &= receive<M>(group, local, e, 1);
          } else {
            good &= receive<M>(group, local, e, 0);
            send<M>(group, peer, e, rank);
          }
        }
        unsigned const bit = 1u << group.id();
        unsigned bad = sycl::reduce_over_group(
            item.get_group(), good ? 0u : bit, sycl::bit_or<unsigned>());
        if (group.id() == 0) *badLanes = bad;
      });
}

template <class T>
bool contains(std::vector<T> const& v, T x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

bool isHip(sycl::device const& d) {
  return d.get_backend() == sycl::backend::ext_oneapi_hip;
}

// Allocates an inbox that a kernel can poll while the peer GPU writes to it
Inbox* allocInbox(sycl::queue& q) {
#ifdef USE_HIP
  if (isHip(q.get_device())) {
    void* p = nullptr;
    int id = sycl::get_native<sycl::backend::ext_oneapi_hip>(q.get_device());
    if (hipSetDevice(id) != hipSuccess ||
        hipExtMallocWithFlags(&p, sizeof(Inbox), hipDeviceMallocFinegrained) !=
            hipSuccess)
      return nullptr;
    return static_cast<Inbox*>(p);
  }
#endif
  return sycl::aligned_alloc_device<Inbox>(alignof(Inbox), 1, q);
}
void freeInbox(Inbox* p, sycl::queue& q) {
#ifdef USE_HIP
  if (isHip(q.get_device())) {
    (void)hipFree(p);
    return;
  }
#endif
  sycl::free(p, q);
}

bool suitable(sycl::device const& d) {
#ifdef USE_HIP
  // DPC++ does not report system scope for AMD GPUs, but compiles system-scope
  // atomics correctly; they work between GPUs on fine-grained memory
  bool const systemScope = isHip(d);
#else
  bool const systemScope = false;
#endif
  auto orders = d.get_info<sycl::info::device::atomic_memory_order_capabilities>();
  auto scopes = d.get_info<sycl::info::device::atomic_memory_scope_capabilities>();
  auto sizes = d.get_info<sycl::info::device::max_work_group_size>();
  return d.has(sycl::aspect::atomic64) &&
         d.has(sycl::aspect::usm_device_allocations) &&
         sizes >= lanes &&
         contains(orders, order::acquire) && contains(orders, order::release) &&
         (systemScope || contains(scopes, sycl::memory_scope::system));
}

// First pair with peer access and peer atomics in both directions.
bool findPair(std::vector<sycl::device>& pair) {
  using sycl::ext::oneapi::peer_access;
  auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  for (size_t i = 0; i < devs.size(); ++i)
    for (size_t j = i + 1; j < devs.size(); ++j) {
      auto &a = devs[i], &b = devs[j];
      if (a.get_platform() != b.get_platform()) continue;
      if (!suitable(a) || !suitable(b)) continue;
      if (a.ext_oneapi_can_access_peer(b, peer_access::access_supported) &&
          b.ext_oneapi_can_access_peer(a, peer_access::access_supported) &&
          a.ext_oneapi_can_access_peer(b, peer_access::atomics_supported) &&
          b.ext_oneapi_can_access_peer(a, peer_access::atomics_supported)) {
        pair = {a, b};
        return true;
      }
    }
  return false;
}

int run(int argc, char** argv) {
  int const rounds = argc > 1 ? std::atoi(argv[1]) : 131072;
  if (argc > 2 || rounds < 1 || rounds > maxRounds) {
    std::fprintf(stderr, "Usage: %s [rounds, 1 to %d]\n", argv[0], maxRounds);
    return 1;
  }
  std::vector<sycl::device> gpu;
  if (!findPair(gpu)) {
    std::printf("Two or more GPUs with Peer-to-Peer access, native peer atomics "
                "and system-scope atomics are required for %s.\n"
                "Waiving test.\n", argv[0]);
    return 0;
  }
  gpu[0].ext_oneapi_enable_peer_access(gpu[1]);
  gpu[1].ext_oneapi_enable_peer_access(gpu[0]);

  // Peer access requires both allocations to be in the same context
  sycl::context context(gpu);
  sycl::property_list properties{sycl::property::queue::in_order()};
  sycl::queue q[2] = {{context, gpu[0], properties},
                      {context, gpu[1], properties}};
  Inbox* inbox[2] = {nullptr, nullptr};
  unsigned* badLanes[2] = {nullptr, nullptr};
  bool allocated = true, failed = false;
  for (int rank : {0, 1}) {
    inbox[rank] = allocInbox(q[rank]);
    badLanes[rank] = sycl::malloc_device<unsigned>(1, q[rank]);
    if (!inbox[rank] || !badLanes[rank]) {
      std::fprintf(stderr, "Device memory allocation failed\n");
      allocated = false;
      goto cleanup;
    }
  }
  {
    char const* names[] = {"Counter", "LL8", "LL128", "LL128-fenced",
                             "Sentinel"};
    auto const kernels = std::array{exchange<Counter>, exchange<LL8>,
                                    exchange<LL128>, exchange<LL128Fenced>,
                                    exchange<Sentinel>};
    std::array<double, trials> times[modes];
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
          for (int rank : {0, 1})
            q[rank].memset(inbox[rank], 0, sizeof(Inbox)).wait();
          auto const start = std::chrono::steady_clock::now();
          // Launch responder (rank 1) before initiator (rank 0); submit both
          // before waiting since the two kernels synchronize with each other
          sycl::event event[2];
          for (int rank : {1, 0})
            event[rank] = kernels[mode](q[rank], inbox[rank], inbox[1 - rank],
                                        badLanes[rank], rank,
                                        timed ? warmup + timedRounds : warmup);
          // Wait for both kernels to complete
          for (int rank : {0, 1}) event[rank].wait_and_throw();
          elapsed[timed] = std::chrono::duration<double, std::micro>(
                               std::chrono::steady_clock::now() - start)
                               .count();
          // Fetch results and verify payload integrity on both ranks
          for (int rank : {0, 1}) {
            unsigned bad;
            q[rank].memcpy(&bad, badLanes[rank], sizeof(bad)).wait();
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
  }
cleanup:
  if (allocated) std::puts(failed ? "FAIL" : "PASS");
  for (int rank : {0, 1}) {
    if (inbox[rank]) freeInbox(inbox[rank], q[rank]);
    if (badLanes[rank]) sycl::free(badLanes[rank], q[rank]);
  }
  gpu[0].ext_oneapi_disable_peer_access(gpu[1]);
  gpu[1].ext_oneapi_disable_peer_access(gpu[0]);
  return failed || !allocated ? 1 : 0;
}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (sycl::exception const& e) {
    std::fprintf(stderr, "SYCL exception: %s\n", e.what());
    return 1;
  }
}
