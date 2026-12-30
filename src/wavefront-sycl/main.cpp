// SYCL port of the handbook wavefront kernels.
//
// The kernels use only portable SYCL sub-group operations: shift_group_left,
// shift_group_right, and permute_group_by_xor for the uniform-delta shuffles,
// select_from_group with a uniform lane for broadcasts, reduce_over_group for
// the whole-wave sum, and exclusive_scan_over_group for stream compaction. The sub-group size
// is the largest one the device reports, as in the other SYCL benchmarks, and
// each kernel requests it with reqd_sub_group_size.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int kBlock = 256;

static int g_fail = 0;

template <typename T>
static T from_lane(const sycl::sub_group &sg, T val, int src) {
  return sycl::select_from_group(sg, val, src);
}

// Lane 0 holds the sum. Lanes past the end read unspecified values.
template <int Warp>
static float shfl_down_reduce(const sycl::sub_group &sg, float val) {
  for (int offset = Warp / 2; offset > 0; offset >>= 1)
    val += sycl::shift_group_left(sg, val, offset);
  return val;
}

template <typename T>
static void report(const char *name, double us, const T *got, const T *ref, int n) {
  int mismatch = 0;
  for (int i = 0; i < n; ++i)
    mismatch += got[i] != ref[i];
  if (mismatch == 0) {
    std::printf("PASS %-18s average kernel execution time %.3f (us)\n", name, us);
    return;
  }
  g_fail++;
  std::printf("FAIL %-18s mismatch=%d/%d average kernel execution time %.3f (us)", name, mismatch, n, us);
  int shown = 0;
  for (int i = 0; i < n && shown < 4; ++i) {
    if (got[i] != ref[i]) {
      std::printf(" [%d got=%.9g ref=%.9g]", i, static_cast<double>(got[i]), static_cast<double>(ref[i]));
      ++shown;
    }
  }
  std::printf("\n");
}

template <typename F>
static double time_launches(sycl::queue &q, int repeat, F &&launch) {
  launch();
  q.wait();
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i)
    launch();
  q.wait();
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(end - start).count() / repeat;
}

// One step less than the wave size. After a full turn the output would equal the
// input, and a rotation in the wrong direction or no rotation would pass.
static void ref_rotate(const std::vector<int> &in, std::vector<int> &out, int kWarp) {
  out = in;
  std::vector<int> nxt(in.size());
  int nwarps = static_cast<int>(in.size()) / kWarp;
  for (int s = 0; s < kWarp - 1; ++s) {
    for (int w = 0; w < nwarps; ++w) {
      for (int lane = 0; lane < kWarp; ++lane) {
        int src = w * kWarp + (lane - 1 + kWarp) % kWarp;
        nxt[w * kWarp + lane] = out[src] ^ s;
      }
    }
    out.swap(nxt);
  }
}

static void ref_swizzle(const std::vector<int> &in, std::vector<int> &out, int kWarp) {
  out.resize(in.size());
  for (int i = 0; i < static_cast<int>(in.size()); ++i) {
    int lane = i % kWarp;
    out[i] = in[i - lane + (lane ^ 4)];
  }
}

static void ref_max(const std::vector<int> &in, std::vector<int> &out, int kWarp) {
  out.resize(in.size());
  int nwarps = static_cast<int>(in.size()) / kWarp;
  for (int w = 0; w < nwarps; ++w) {
    int mx = in[w * kWarp];
    for (int lane = 1; lane < kWarp; ++lane)
      mx = std::max(mx, in[w * kWarp + lane]);
    for (int lane = 0; lane < kWarp; ++lane)
      out[w * kWarp + lane] = mx;
  }
}

static void ref_sum_f(const std::vector<float> &in, std::vector<float> &out) {
  int nblocks = static_cast<int>(in.size()) / kBlock;
  out.assign(nblocks, 0.f);
  for (int b = 0; b < nblocks; ++b) {
    float s = 0.f;
    for (int i = 0; i < kBlock; ++i)
      s += in[b * kBlock + i];
    out[b] = s;
  }
}

static void ref_sum_u(const std::vector<unsigned> &in, std::vector<unsigned> &out) {
  int nblocks = static_cast<int>(in.size()) / kBlock;
  out.assign(nblocks, 0u);
  for (int b = 0; b < nblocks; ++b) {
    unsigned s = 0u;
    for (int i = 0; i < kBlock; ++i)
      s += in[b * kBlock + i];
    out[b] = s;
  }
}

static void ref_compact(const std::vector<int> &in, std::vector<int> &out, int kWarp) {
  out.assign(in.size(), 0);
  int nblocks = static_cast<int>(in.size()) / kBlock;
  int warps = kBlock / kWarp;
  for (int b = 0; b < nblocks; ++b) {
    int warp_base = 0;
    for (int w = 0; w < warps; ++w) {
      int index = 0;
      for (int lane = 0; lane < kWarp; ++lane) {
        int gid = b * kBlock + w * kWarp + lane;
        if (in[gid] > 0) {
          out[b * kBlock + warp_base + index] = in[gid];
          ++index;
        }
      }
      warp_base += index;
    }
  }
}

template <int Warp>
static int run(sycl::queue &q, int n, int repeat) {
  static_assert(Warp >= 16, "the second reduction stage needs kBlock / Warp <= Warp");
  constexpr int kNumWarps = kBlock / Warp;

  std::vector<int> hin(n), href(n), got(n);
  std::vector<float> hfin(n), hfref;
  std::vector<unsigned> huin(n), huref;
  for (int i = 0; i < n; ++i) {
    hin[i] = ((i * 17 + 3) % 31) - 10;
    hfin[i] = static_cast<float>((i % 13) + 1);
    huin[i] = static_cast<unsigned>((i % 13) + 1);
  }

  int nblocks = n / kBlock;
  int *d_in = sycl::malloc_device<int>(n, q);
  int *d_out = sycl::malloc_device<int>(n, q);
  float *d_fin = sycl::malloc_device<float>(n, q);
  float *d_fout = sycl::malloc_device<float>(nblocks, q);
  unsigned *d_uin = sycl::malloc_device<unsigned>(n, q);
  unsigned *d_uout = sycl::malloc_device<unsigned>(nblocks, q);
  q.memcpy(d_in, hin.data(), n * sizeof(int));
  q.memcpy(d_fin, hfin.data(), n * sizeof(float));
  q.memcpy(d_uin, huin.data(), n * sizeof(unsigned)).wait();

  sycl::nd_range<1> ndr{sycl::range<1>(n), sycl::range<1>(kBlock)};

  auto run_i = [&](const char *name, auto submit, auto ref) {
    ref(hin, href, Warp);
    double us = time_launches(q, repeat, submit);
    q.memcpy(got.data(), d_out, n * sizeof(int)).wait();
    report(name, us, got.data(), href.data(), n);
  };

  run_i(
      "readlane",
      [&] {
        q.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Warp)]] {
          auto sg = it.get_sub_group();
          int gid = static_cast<int>(it.get_global_id(0));
          int val = d_in[gid];
          int max_val = val;
          for (int offset = Warp / 2; offset > 0; offset >>= 1)
            max_val = std::max(max_val, sycl::shift_group_left(sg, max_val, offset));
          int broadcast = from_lane(sg, max_val, 0);
          d_out[gid] = broadcast;
        });
      },
      ref_max);

  run_i(
      "rotate-shfl",
      [&] {
        q.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Warp)]] {
          auto sg = it.get_sub_group();
          int lane = static_cast<int>(sg.get_local_linear_id());
          int gid = static_cast<int>(it.get_global_id(0));
          int val = d_in[gid];
          for (int i = 0; i < Warp - 1; ++i) {
            int prev = sycl::shift_group_right(sg, val, 1);
            int last = from_lane(sg, val, Warp - 1);
            val = (lane == 0) ? last : prev;
            val ^= i;
          }
          d_out[gid] = val;
        });
      },
      ref_rotate);

  run_i(
      "swizzle",
      [&] {
        q.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Warp)]] {
          auto sg = it.get_sub_group();
          int gid = static_cast<int>(it.get_global_id(0));
          int val = d_in[gid];
          int swapped = sycl::permute_group_by_xor(sg, val, 4);
          d_out[gid] = swapped;
        });
      },
      ref_swizzle);

  std::vector<float> fgot(nblocks);
  ref_sum_f(hfin, hfref);
  double us = time_launches(q, repeat, [&] {
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> sdata(sycl::range<1>(kNumWarps), h);
      h.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Warp)]] {
        auto sg = it.get_sub_group();
        int lane = static_cast<int>(sg.get_local_linear_id());
        int warpid = static_cast<int>(it.get_local_id(0)) / Warp;
        int gid = static_cast<int>(it.get_global_id(0));
        float val = d_fin[gid];
        val = shfl_down_reduce<Warp>(sg, val);
        if (lane == 0)
          sdata[warpid] = val;
        it.barrier(sycl::access::fence_space::local_space);
        if (warpid == 0) {
          val = (lane < kNumWarps) ? sdata[lane] : 0.f;
          val = shfl_down_reduce<Warp>(sg, val);
        }
        if (it.get_local_id(0) == 0)
          d_fout[it.get_group(0)] = val;
      });
    });
  });
  q.memcpy(fgot.data(), d_fout, nblocks * sizeof(float)).wait();
  report("reduce-shfl", us, fgot.data(), hfref.data(), nblocks);

  std::vector<unsigned> ugot(nblocks);
  ref_sum_u(huin, huref);
  us = time_launches(q, repeat, [&] {
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<unsigned, 1> sdata(sycl::range<1>(kNumWarps), h);
      h.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Warp)]] {
        auto sg = it.get_sub_group();
        int lane = static_cast<int>(sg.get_local_linear_id());
        int warpid = static_cast<int>(it.get_local_id(0)) / Warp;
        int gid = static_cast<int>(it.get_global_id(0));
        unsigned val = d_uin[gid];
        unsigned sum = sycl::reduce_over_group(sg, val, sycl::plus<unsigned>());
        if (lane == 0)
          sdata[warpid] = sum;
        it.barrier(sycl::access::fence_space::local_space);
        if (warpid == 0) {
          sum = (lane < kNumWarps) ? sdata[lane] : 0u;
          sum = sycl::reduce_over_group(sg, sum, sycl::plus<unsigned>());
        }
        if (it.get_local_id(0) == 0)
          d_uout[it.get_group(0)] = sum;
      });
    });
  });
  q.memcpy(ugot.data(), d_uout, nblocks * sizeof(unsigned)).wait();
  report("reduce-wave", us, ugot.data(), huref.data(), nblocks);

  // Packs the kept elements (value > 0) of each block to the front of that
  // block's kBlock-sized slice, ordered by wave and then lane. It is not a
  // compaction across the whole array.
  ref_compact(hin, href, Warp);
  q.memset(d_out, 0, n * sizeof(int)).wait();
  us = time_launches(q, repeat, [&] {
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<int, 1> sdata(sycl::range<1>(kNumWarps), h);
      h.parallel_for(ndr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Warp)]] {
        auto sg = it.get_sub_group();
        int lane = static_cast<int>(sg.get_local_linear_id());
        int warpid = static_cast<int>(it.get_local_id(0)) / Warp;
        int gid = static_cast<int>(it.get_global_id(0));
        int val = d_in[gid];
        bool keep = val > 0;
        int pred = keep ? 1 : 0;
        int index = sycl::exclusive_scan_over_group(sg, pred, sycl::plus<int>());
        int warp_count = from_lane(sg, index + pred, Warp - 1);
        if (lane == 0)
          sdata[warpid] = warp_count;
        it.barrier(sycl::access::fence_space::local_space);
        int warp_base = 0;
        for (int w = 0; w < warpid; ++w)
          warp_base += sdata[w];
        if (keep)
          d_out[it.get_group(0) * kBlock + warp_base + index] = val;
      });
    });
  });
  q.memcpy(got.data(), d_out, n * sizeof(int)).wait();
  report("compact", us, got.data(), href.data(), n);

  sycl::free(d_in, q);
  sycl::free(d_out, q);
  sycl::free(d_fin, q);
  sycl::free(d_fout, q);
  sycl::free(d_uin, q);
  sycl::free(d_uout, q);

  if (g_fail) {
    std::printf("FAIL kernels=%d\n", g_fail);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::printf("Usage: %s <n> <repeat>\n", argv[0]);
    return 1;
  }
  int n = std::atoi(argv[1]);
  int repeat = std::atoi(argv[2]);
  if (n <= 0 || repeat <= 0) {
    std::printf("FAIL n and repeat must be positive\n");
    return 1;
  }
  // n is a multiple of kBlock, so the kernels need no bounds checks.
  n = (n + kBlock - 1) / kBlock * kBlock;

  try {
#ifdef USE_GPU
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
    sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif
    auto dev_name = q.get_device().get_info<sycl::info::device::name>();
    auto sg_sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
    auto r = std::max_element(sg_sizes.begin(), sg_sizes.end());
    int warp = *r;
    std::printf("INFO device=%s warpSize=%d n=%d\n", dev_name.c_str(), warp, n);

    switch (warp) {
      case 16: return run<16>(q, n, repeat);
      case 32: return run<32>(q, n, repeat);
      case 64: return run<64>(q, n, repeat);
      default:
        std::printf("FAIL unsupported sub-group size %d\n", warp);
        return 1;
    }
  } catch (const sycl::exception &e) {
    std::printf("FAIL sycl %s\n", e.what());
    return 1;
  }
}
