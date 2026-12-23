#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdio.h>
#include <type_traits>
#include <sycl/sycl.hpp>

// reference
// https://stackoverflow.com/questions/59879285/whats-the-alternative-for-match-any-sync-on-compute-capability-6

// one bit per work-item of a sub-group
template <int SG>
using lane_mask = std::conditional_t<(SG > 32), uint64_t, uint32_t>;

// Return the mask of work-items for which the predicate is true.
template <int SG>
inline lane_mask<SG> ballot(sycl::sub_group sg, bool predicate) {
#ifdef SYCL_EXT_ONEAPI_SUB_GROUP_MASK
  if constexpr (SG == 32) {
    uint32_t bits = 0;
    sycl::ext::oneapi::group_ballot(sg, predicate).extract_bits(bits);
    return bits;
  }
  if constexpr (SG == 64) {
    // Only the lower 32 bits of a ballot are used, as the upper 32 bits were
    // observed to be wrong on AMD GPUs. The upper half of the mask comes from
    // a second ballot with the two halves of the sub-group swapped.
    const int swapped = sycl::select_from_group(
        sg, (int)predicate, sg.get_local_linear_id() ^ 32);
    uint32_t lo = 0, hi = 0;
    sycl::ext::oneapi::group_ballot(sg, predicate).extract_bits(lo);
    sycl::ext::oneapi::group_ballot(sg, swapped != 0).extract_bits(hi);
    return (uint64_t(hi) << 32) | lo;
  }
#endif
  const lane_mask<SG> bit = lane_mask<SG>(1) << sg.get_local_linear_id();
  return sycl::reduce_over_group(sg, predicate ? bit : lane_mask<SG>(0),
                                 sycl::bit_or<lane_mask<SG>>());
}

// Return the mask of work-items that hold the same value as the caller.
// The loop runs once per distinct value and every work-item takes the same
// number of iterations.
template <int SG, typename T>
inline lane_mask<SG> match_any(sycl::sub_group sg, T value) {
  lane_mask<SG> mask = 0;
  lane_mask<SG> remaining = ballot<SG>(sg, true);
  while (remaining) {
    const bool same = sycl::select_from_group(sg, value, sycl::ctz(remaining)) == value;
    const lane_mask<SG> matched = ballot<SG>(sg, same);
    if (same) mask = matched;
    remaining &= ~matched;
  }
  return mask;
}

// increment the value at ptr by 1 and return the old value
template <int SG>
int atomicAggInc(int* ptr, sycl::nd_item<1> &item) {
  auto sg = item.get_sub_group();
  const lane_mask<SG> mask = match_any<SG>(sg, reinterpret_cast<uintptr_t>(ptr));
  const lane_mask<SG> bit = lane_mask<SG>(1) << sg.get_local_linear_id();
  // number of work-items in the mask below the caller
  const int rank = sycl::popcount(mask & (bit - 1));
  int res = 0;
  if (rank == 0) {                         // leader does the update
    sycl::atomic_ref<int, 
       sycl::memory_order::relaxed,
       sycl::memory_scope::device,
       sycl::access::address_space::global_space> ao (*ptr);
    res = ao.fetch_add(sycl::popcount(mask));
  }
  res = sycl::select_from_group(sg, res, sycl::ctz(mask)); // get leader's old value
  return res + rank;                       // compute old value
}

template <int SG>
void k(sycl::queue &q, sycl::nd_range<1> range, int *d, int s) {
  q.parallel_for(range, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
    int *ptr = d + item.get_local_id(0) % s;
    atomicAggInc<SG>(ptr, item);
  });
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  const int nBlocks = 65536;
  const int blockSize = 256;

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  // use the largest supported sub-group size, 32 or 64
  const auto sg_sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
  auto supported = [&](size_t n) {
    return std::find(sg_sizes.begin(), sg_sizes.end(), n) != sg_sizes.end();
  };
  const int sg_size = supported(64) ? 64 : supported(32) ? 32 : 0;
  if (sg_size == 0) {
    printf("The device supports neither sub-group size 32 nor 64\n");
    return 1;
  }

  for (int ds = 32; ds >= 1; ds = ds / 2) {

    int *d_d, *h_d;
    h_d = new int[ds];

    d_d = (int *)sycl::malloc_device(ds * sizeof(d_d[0]), q);
    q.memset(d_d, 0, ds * sizeof(d_d[0]));

    q.wait();

    sycl::range<1> gws (blockSize * nBlocks);
    sycl::range<1> lws (blockSize);

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      if (sg_size == 64)
        k<64>(q, sycl::nd_range<1>(gws, lws), d_d, ds);
      else
        k<32>(q, sycl::nd_range<1>(gws, lws), d_d, ds);
    }

    q.wait();

    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<float> time = end - start;
    printf("Total kernel time (%d locations): %f (s)\n", ds, time.count());

    q.memcpy(h_d, d_d, ds * sizeof(d_d[0])).wait();

    bool ok = true;
    for (int i = 0; i < ds; i++) {
      if (h_d[i] != blockSize / ds * nBlocks * repeat) {
        ok = false;
        break;
      }
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    sycl::free(d_d, q);
    delete [] h_d;
  }
  return 0;
}
