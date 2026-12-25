// Definitions shared by the CUDA, HIP and SYCL versions. Include this after the
// programming model's header, which provides uint4.
#ifndef P2P_SYNC_COMMON_H
#define P2P_SYNC_COMMON_H

using u64 = unsigned long long;
enum Mode { Counter, LL8, LL128, LL128Fenced, Sentinel };
constexpr int modes = 5;
constexpr unsigned words = 30;  // 120 payload bytes = one LL128 line
constexpr int warmup = 256, trials = 11;
// Rounds in the unrecorded first trial, which lets the GPU clocks ramp up
constexpr int rampRounds = 1 << 15;
// value() must stay below 2^32, or Sentinel could send its reserved zero
constexpr int maxRounds = (1 << 26) - 1 - warmup;
struct alignas(128) Inbox {
#ifdef SYCL_LANGUAGE_VERSION
  using uint4 = sycl::uint4;
#endif
  unsigned data[words];
  alignas(128) u64 epoch;
  alignas(128) u64 packets[words];
  alignas(128)
      uint4 line[8];  // eight contiguous 16-byte operations from lanes 0..7
};

#endif
