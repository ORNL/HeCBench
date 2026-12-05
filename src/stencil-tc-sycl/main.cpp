// Stencil computation on Matrix Engines
//
// On NVIDIA, each work-group computes a 64x64 output tile of one plane with 4
// sub-groups; each sub-group owns a 32x32 sub-tile (2x2 joint_matrix fragments
// of 16x16). Intel uses the same layout with 16-wide sub-groups, as XMX
// joint_matrix requires, and AMD uses 64-wide sub-groups. An AMD build needs a
// DPC++ that includes intel/llvm#22682 (see the comment above kTcALayout).
// A 2D/3D stencil of radius r is decomposed into banded 16x16 matrices (one per
// plane offset dz, row offset dy and 16-column window), so every term becomes an
// fp16 MMA (16x16x16) with fp32 accumulation. Baseline: a local-memory tiled
// kernel that uses the same arithmetic. Optionally (-DUSE_ONEDNN, make ONEDNN=yes)
// the stencil is also run as a single-channel oneDNN convolution (cross-
// correlation with the dense weight cube, fp16 in/out) for comparison. It needs
// a oneDNN GPU engine; if none is available that part is skipped.
//
// If the device does not advertise the fp16/fp32 16x16x16 joint_matrix
// combination, the program prints a message and exits without running.
//
// Usage: ./main <shape 0=box|1=star> <radius 1|3|7> <dims 2|3> <size> <repeat> <verify 0|1>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sycl/sycl.hpp>
#include <vector>
#ifdef USE_ONEDNN
#include <cstring>
#include <dnnl.hpp>
#include <unordered_map>
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_SYCL
#include <dnnl_sycl.hpp>
#endif
#endif

typedef sycl::half fp16;

#include "reference.h"

using namespace sycl::ext::oneapi::experimental::matrix;

// Host-side query of whether the device advertises the joint_matrix combination
// used by the tensor-core path: A: fp16, B: fp16, C/D: fp32, 16x16x16 tiles.
static bool device_supports_tc(const sycl::device &dev) {
  const auto combos =
      dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
  if (combos.empty())
    return dev.is_gpu(); // query unsupported on this backend; assume ok on GPUs

  using sycl::ext::oneapi::experimental::matrix::matrix_type;
  for (const auto &c : combos) {
    if (c.atype != matrix_type::fp16 || c.btype != matrix_type::fp16 ||
        c.ctype != matrix_type::fp32 || c.dtype != matrix_type::fp32)
      continue;
    const bool m_ok = (c.msize == TC_TILE) || (c.msize == 0 && TC_TILE <= c.max_msize);
    const bool n_ok = (c.nsize == TC_TILE) || (c.nsize == 0 && TC_TILE <= c.max_nsize);
    const bool k_ok = (c.ksize == TC_TILE) || (c.ksize == 0 && TC_TILE <= c.max_ksize);
    if (m_ok && n_ok && k_ok)
      return true;
  }
  return false;
}

// The problem size must be a multiple of this tile edge.
constexpr int TC_BLOCK = 64;
// 4 sub-groups cooperate on a 64x64 tile; each owns a 32x32 sub-tile.
constexpr int TC_SG = 4;
constexpr int TC_OUT = TC_BLOCK;
// Sub-group width of the tensor-core kernel: Intel XMX joint_matrix needs 16
// (32 fails to build on PVC), NVIDIA 32 and AMD 64. The attribute follows the
// device compilation target; the host derives the same width from the backend
// (tc_sub_group_size) to size the work-group.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
#define TC_SG_ATTR [[sycl::reqd_sub_group_size(16)]]
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
#define TC_SG_ATTR [[sycl::reqd_sub_group_size(32)]]
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
#define TC_SG_ATTR [[sycl::reqd_sub_group_size(64)]]
#else
#define TC_SG_ATTR
#endif
// AMD builds require a DPC++ that includes intel/llvm#22682 (merged
// 2026-11-10, in matrix-hip.hpp). Before that change the HIP joint_matrix
// indexed a fragment as get_group_linear_id() * 64 + lane, so a work-group
// with more than one sub-group loaded and stored the wrong rows, and the
// row-major A load used the transposed address pattern. Both are correct
// there: the lane index is the id within the sub-group, and row-major A
// (element (m, k) at m * ld + k) uses the strided free dimension. gfx94x
// joint_matrix support arrives in the same change. NVIDIA and Intel
// backends do not use matrix-hip.hpp.
constexpr auto kTcALayout = layout::row_major;
constexpr int TILE_ROWS_MAX = TC_OUT + 2 * MAX_R;
constexpr int TILE_COLS = TC_OUT + 2 * TC_TILE;

// Baseline block: 32x8 work-items, each producing 4 outputs of a 32x32 tile.
constexpr int BASE_TILE = 32;
constexpr int BASE_TX = 32;
constexpr int BASE_TY = 8;
constexpr int BASE_ROWS = BASE_TILE / BASE_TY;
constexpr int MAX_DENSE_TAPS =
    (2 * MAX_R + 1) * (2 * MAX_R + 1) * (2 * MAX_R + 1); // 3D: (2rz+1)(2r+1)^2

// Named kernels (rather than unnamed lambdas) keep the device-image lookup stable.
class stencil_tc_kernel_name;
class stencil_base_kernel_name;

// Host-side counterpart of TC_SG_ATTR. Returns 0 if the device does not
// support that sub-group size.
static int tc_sub_group_size(const sycl::device &dev) {
  int sg;
  switch (dev.get_backend()) {
  case sycl::backend::ext_oneapi_cuda:
    sg = 32;
    break;
  case sycl::backend::ext_oneapi_hip:
    sg = 64;
    break;
  default:
    sg = 16;
  }
  const auto sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
  return std::find(sizes.begin(), sizes.end(), (size_t)sg) != sizes.end() ? sg : 0;
}

template <typename F, typename S>
double time_ms_per_iter(F launch, S sync, int repeat) {
  for (int i = 0; i < 100; ++i) // warmup
    launch();
  sync();
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i)
    launch();
  sync();
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(end - start).count() / repeat;
}

template <typename F>
double time_ms_per_iter(sycl::queue &q, F launch, int repeat) {
  return time_ms_per_iter(launch, [&]() { q.wait(); }, repeat);
}

#ifdef USE_ONEDNN
// The stencil expressed as a convolution: N = C = K = 1, cross-correlation,
// "same" zero padding (pad = r in every spatial dim), stride 1. The filter is
// the dense (2rz+1) x (2r+1) x (2r+1) weight cube, so a star stencil still pays
// for all taps. The output is fp16 (a single rounding at the end). Layouts are
// chosen by the library (format_tag::any); the reorders of input, weights and
// output are outside the timed region.
class OnednnStencil {
public:
  OnednnStencil(sycl::queue &q, int dims, int D, int H, int W, int r, int rz,
                const std::vector<fp16> &hin, const std::vector<fp16> &hw16) {
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    try {
#if DNNL_GPU_RUNTIME == DNNL_RUNTIME_SYCL
      eng_ = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
      strm_ = dnnl::sycl_interop::make_stream(eng_, q);
#else
      (void)q;
      if (dnnl::engine::get_count(dnnl::engine::kind::gpu) == 0) {
        std::cout << "oneDNN: no GPU engine available; skipping.\n";
        return;
      }
      eng_ = dnnl::engine(dnnl::engine::kind::gpu, 0);
      strm_ = dnnl::stream(eng_);
#endif
      dnnl::memory::dims src_dims, wei_dims, strides, pad;
      tag data_tag, wei_tag;
      if (dims == 3) {
        src_dims = {1, 1, D, H, W};
        wei_dims = {1, 1, 2 * rz + 1, 2 * r + 1, 2 * r + 1};
        strides = {1, 1, 1};
        pad = {rz, r, r};
        data_tag = tag::ncdhw;
        wei_tag = tag::oidhw;
      } else {
        src_dims = {1, 1, H, W};
        wei_dims = {1, 1, 2 * r + 1, 2 * r + 1};
        strides = {1, 1};
        pad = {r, r};
        data_tag = tag::nchw;
        wei_tag = tag::oihw;
      }
      user_src_md_ = dnnl::memory::desc(src_dims, dt::f16, data_tag);
      user_dst_md_ = dnnl::memory::desc(src_dims, dt::f16, data_tag);
      const dnnl::memory::desc user_wei_md(wei_dims, dt::f16, wei_tag);

      auto pd = dnnl::convolution_forward::primitive_desc(
          eng_, dnnl::prop_kind::forward_inference,
          dnnl::algorithm::convolution_direct,
          dnnl::memory::desc(src_dims, dt::f16, tag::any),
          dnnl::memory::desc(wei_dims, dt::f16, tag::any),
          dnnl::memory::desc(src_dims, dt::f16, tag::any), strides, pad, pad);

      dnnl::memory user_src(user_src_md_, eng_);
      dnnl::memory user_wei(user_wei_md, eng_);
      write(user_src, hin);
      write(user_wei, hw16);

      src_ = dnnl::memory(pd.src_desc(), eng_);
      wei_ = dnnl::memory(pd.weights_desc(), eng_);
      dst_ = dnnl::memory(pd.dst_desc(), eng_);
      dnnl::reorder(user_src, src_).execute(strm_, user_src, src_);
      dnnl::reorder(user_wei, wei_).execute(strm_, user_wei, wei_);
      strm_.wait();

      prim_ = dnnl::convolution_forward(pd);
      args_ = {{DNNL_ARG_SRC, src_}, {DNNL_ARG_WEIGHTS, wei_}, {DNNL_ARG_DST, dst_}};
      ok_ = true;
    } catch (const dnnl::error &e) {
      std::cout << "oneDNN: " << e.what() << "; skipping.\n";
    }
  }

  bool ok() const { return ok_; }
  void run() { prim_.execute(strm_, args_); }
  void wait() { strm_.wait(); }

  // Convolution output converted back to the plain layout.
  std::vector<fp16> read_dst() {
    dnnl::memory user_dst(user_dst_md_, eng_);
    dnnl::reorder(dst_, user_dst).execute(strm_, dst_, user_dst);
    strm_.wait();
    const size_t n = user_dst_md_.get_size() / sizeof(fp16);
    std::vector<fp16> out(n);
    void *p = user_dst.map_data();
    std::memcpy(out.data(), p, n * sizeof(fp16));
    user_dst.unmap_data(p);
    return out;
  }

private:
  static void write(dnnl::memory &m, const std::vector<fp16> &h) {
    void *p = m.map_data();
    std::memcpy(p, h.data(), h.size() * sizeof(fp16));
    m.unmap_data(p);
  }

  bool ok_ = false;
  dnnl::engine eng_;
  dnnl::stream strm_;
  dnnl::memory::desc user_src_md_, user_dst_md_;
  dnnl::memory src_, wei_, dst_;
  dnnl::convolution_forward prim_;
  std::unordered_map<int, dnnl::memory> args_;
};
#endif

// Tensor-core launch: work-group = TC_SG sub-groups of sg_size work-items, where
// sg_size matches TC_SG_ATTR. Work-groups are (z, y-tile, x-tile).
void submit_stencil_tc(sycl::queue &q, int sg_size, const fp16 *din, float *dout_tc,
                       fp16 *dbmat, const int *dactive, int D, int H,
                       int W, int r, int rz) {
  const sycl::range<3> tc_global(D, H / TC_OUT, (W / TC_OUT) * (TC_SG * sg_size));
  const sycl::range<3> tc_local(1, 1, TC_SG * sg_size);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<fp16, 1> tile(sycl::range<1>(TILE_ROWS_MAX * TILE_COLS), h);
    h.parallel_for<stencil_tc_kernel_name>(
        sycl::nd_range<3>(tc_global, tc_local), [=](sycl::nd_item<3> it) TC_SG_ATTR {
        sycl::sub_group sg = it.get_sub_group();
        // The sub-group index and work-group size come from the captured
        // sg_size rather than get_group_linear_id() / get_local_range(): on the
        // HIP backend those read the AQL dispatch packet, which on MI300A adds
        // a 10-30 us per-launch stall to work-group starts.
        const int tid = it.get_local_id(2);
        const int warp = tid / sg_size;
        const int wy = warp / 2;
        const int wx = warp % 2;
        const int nthr = TC_SG * sg_size;
        const int x0 = it.get_group(2) * TC_OUT;
        const int y0 = it.get_group(1) * TC_OUT;
        const int z = it.get_group(0);
        const int ny = 2 * r + 1;
        const int rows = TC_OUT + 2 * r;
        auto tile_mp = tile.get_multi_ptr<sycl::access::decorated::no>();

        joint_matrix<sycl::sub_group, float, use::accumulator, TC_TILE, TC_TILE> acc[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            joint_matrix_fill(sg, acc[i][j], 0.0f);

        for (int dzi = 0; dzi < 2 * rz + 1; ++dzi) {
          const int zz = z + dzi - rz;

          for (int idx = tid; idx < rows * TILE_COLS; idx += nthr) {
            const int sr = idx / TILE_COLS;
            const int sc = idx % TILE_COLS;
            const int gy = y0 - r + sr;
            const int gx = x0 - TC_TILE + sc;
            fp16 v = static_cast<fp16>(0.0f);
            if (zz >= 0 && zz < D && gy >= 0 && gy < H && gx >= 0 && gx < W)
              v = din[((size_t)zz * H + gy) * W + gx];
            tile[idx] = v;
          }
          sycl::group_barrier(it.get_group());

          for (int dyi = 0; dyi < ny; ++dyi) {
            for (int bi = 0; bi < 3; ++bi) {
              const int t = (dzi * ny + dyi) * 3 + bi;
              if (!dactive[t])
                continue;

              joint_matrix<sycl::sub_group, fp16, use::b, TC_TILE, TC_TILE, layout::row_major> fb;
              joint_matrix_load(sg, fb,
                                sycl::global_ptr<fp16>(dbmat + (ptrdiff_t)t * TC_TILE * TC_TILE),
                                TC_TILE);

#pragma unroll
              for (int wr = 0; wr < 2; ++wr) {
#pragma unroll
                for (int wc = 0; wc < 2; ++wc) {
                  joint_matrix<sycl::sub_group, fp16, use::a, TC_TILE, TC_TILE, kTcALayout> fa;
                  joint_matrix_load(sg, fa,
                                    tile_mp + (wy * 2 * TC_TILE + wr * TC_TILE + dyi) * TILE_COLS +
                                        (wx * 2 + wc) * TC_TILE + TC_TILE * bi,
                                    TILE_COLS);
                  joint_matrix_mad(sg, acc[wr][wc], fa, fb, acc[wr][wc]);
                }
              }
            }
          }
          sycl::group_barrier(it.get_group());
        }

#pragma unroll
        for (int wr = 0; wr < 2; ++wr)
#pragma unroll
          for (int wc = 0; wc < 2; ++wc)
            joint_matrix_store(
                sg, acc[wr][wc],
                sycl::global_ptr<float>(dout_tc +
                                        ((ptrdiff_t)z * H + y0 + wy * 2 * TC_TILE + wr * TC_TILE) * W +
                                        x0 + wx * 2 * TC_TILE + wc * TC_TILE),
                W, layout::row_major);
    });
  });
}

int main(int argc, char *argv[]) {
  if (argc != 7) {
    printf("Usage: %s <shape 0=box|1=star> <radius 1|3|7> <dims 2|3> <size> "
           "<repeat> <verify 0|1>\n",
           argv[0]);
    return 1;
  }
  const int shape = atoi(argv[1]);
  const int r = atoi(argv[2]);
  const int dims = atoi(argv[3]);
  const int N = atoi(argv[4]);
  const int repeat = atoi(argv[5]);
  const bool verify = atoi(argv[6]) != 0;

  if (shape != SHAPE_BOX && shape != SHAPE_STAR) {
    printf("shape must be 0 (box) or 1 (star)\n");
    return 1;
  }
  if (r != 1 && r != 3 && r != 7) {
    printf("radius must be 1, 3 or 7\n");
    return 1;
  }
  if (dims != 2 && dims != 3) {
    printf("dims must be 2 or 3\n");
    return 1;
  }
  if (repeat <= 0) {
    printf("repeat must be positive\n");
    return 1;
  }
  if (N <= 0 || N % TC_BLOCK != 0) {
    printf("size must be a positive multiple of %d\n", TC_BLOCK);
    return 1;
  }

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  // The benchmark compares the matrix-engine path against a baseline, so there
  // is nothing meaningful to report without joint_matrix support.
  if (!device_supports_tc(q.get_device())) {
    std::cout << "The device does not support the joint_matrix combination "
              << "fp16(A) x fp16(B) -> fp32(C/D) with shape 16x16x16; skipping.\n";
    return 0;
  }

  const int sg_size = tc_sub_group_size(q.get_device());
  if (sg_size == 0) {
    std::cout << "the device does not support the sub-group size the "
              << "tensor-core kernel needs; skipping.\n";
    return 0;
  }

  const int H = N;
  const int W = N;
  const int D = (dims == 3) ? N : 1;
  const int rz = (dims == 3) ? r : 0;
  const size_t npts = (size_t)D * H * W;

  std::vector<fp16> hin(npts);
  for (int z = 0; z < D; ++z)
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        hin[((size_t)z * H + y) * W + x] = static_cast<fp16>(input_value(z, y, x));

  std::vector<fp16> hbmat;
  std::vector<int> hactive;
  build_band_matrices<fp16>(shape, r, rz, hbmat, hactive);
  const std::vector<float> hw = dense_weights(shape, r, rz);

  fp16 *din = sycl::malloc_device<fp16>(npts, q);
  float *dout_tc = sycl::malloc_device<float>(npts, q);
  float *dout_base = sycl::malloc_device<float>(npts, q);
  fp16 *dbmat = sycl::malloc_device<fp16>(hbmat.size(), q);
  int *dactive = sycl::malloc_device<int>(hactive.size(), q);
  float *dw = sycl::malloc_device<float>(hw.size(), q);

  q.memcpy(din, hin.data(), npts * sizeof(fp16));
  q.memcpy(dbmat, hbmat.data(), hbmat.size() * sizeof(fp16));
  q.memcpy(dactive, hactive.data(), hactive.size() * sizeof(int));
  q.memcpy(dw, hw.data(), hw.size() * sizeof(float));
  q.wait();

  // Baseline launch: work-group = BASE_TY x BASE_TX work-items.
  const sycl::range<3> base_global(D, (H / BASE_TILE) * BASE_TY, (W / BASE_TILE) * BASE_TX);
  const sycl::range<3> base_local(1, BASE_TY, BASE_TX);

  auto run_tc = [&]() {
    submit_stencil_tc(q, sg_size, din, dout_tc, dbmat, dactive, D, H, W, r, rz);
  };

  auto run_base = [&]() {
    q.submit([&](sycl::handler &h) {
      constexpr int MAX_T = BASE_TILE + 2 * MAX_R;
      sycl::local_accessor<float, 1> tile(sycl::range<1>(MAX_T * MAX_T), h);
      sycl::local_accessor<float, 1> sw(sycl::range<1>(MAX_DENSE_TAPS), h);
      h.parallel_for<stencil_base_kernel_name>(sycl::nd_range<3>(base_global, base_local), [=](sycl::nd_item<3> it) {
        const int tx = it.get_local_id(2);
        const int ty = it.get_local_id(1);
        const int tid = ty * BASE_TX + tx;
        const int nthreads = BASE_TX * BASE_TY;
        const int x0 = it.get_group(2) * BASE_TILE;
        const int y0 = it.get_group(1) * BASE_TILE;
        const int z = it.get_group(0);
        const int ny = 2 * r + 1;
        const int T = BASE_TILE + 2 * r;
        const int nw = (2 * rz + 1) * ny * ny;

        for (int i = tid; i < nw; i += nthreads)
          sw[i] = dw[i];

        float acc[BASE_ROWS] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int dzi = 0; dzi < 2 * rz + 1; ++dzi) {
          const int zz = z + dzi - rz;
          sycl::group_barrier(it.get_group()); // previous plane's reads are done; weights are visible

          for (int idx = tid; idx < T * T; idx += nthreads) {
            const int sr = idx / T;
            const int sc = idx % T;
            const int gy = y0 - r + sr;
            const int gx = x0 - r + sc;
            float v = 0.0f;
            if (zz >= 0 && zz < D && gy >= 0 && gy < H && gx >= 0 && gx < W)
              v = static_cast<float>(din[((size_t)zz * H + gy) * W + gx]);
            tile[idx] = v;
          }
          sycl::group_barrier(it.get_group());

          for (int dyi = 0; dyi < ny; ++dyi)
            for (int dxi = 0; dxi < ny; ++dxi) {
              const float w = sw[(dzi * ny + dyi) * ny + dxi];
              if (w == 0.0f)
                continue;
#pragma unroll
              for (int q2 = 0; q2 < BASE_ROWS; ++q2)
                acc[q2] += w * tile[(ty + q2 * BASE_TY + dyi) * T + tx + dxi];
            }
        }

#pragma unroll
        for (int q2 = 0; q2 < BASE_ROWS; ++q2)
          dout_base[((size_t)z * H + y0 + ty + q2 * BASE_TY) * W + x0 + tx] = acc[q2];
      });
    });
  };

  const double t_tc_ms = time_ms_per_iter(q, run_tc, repeat);
  const double t_base_ms = time_ms_per_iter(q, run_base, repeat);
#ifdef USE_ONEDNN
  std::vector<fp16> hw16(hw.size());
  for (size_t i = 0; i < hw.size(); ++i)
    hw16[i] = static_cast<fp16>(hw[i]);
  OnednnStencil dnn(q, dims, D, H, W, r, rz, hin, hw16);
  double t_dnn_ms = 0.0;
  if (dnn.ok())
    t_dnn_ms = time_ms_per_iter([&]() { dnn.run(); }, [&]() { dnn.wait(); }, repeat);
#endif

  const double points = static_cast<double>(npts);
  std::cout << "shape, radius, dims, size, nonzero taps: "
            << (shape == SHAPE_BOX ? "box" : "star") << ", " << r << ", " << dims
            << ", " << N << ", " << count_nonzero_taps(hw) << std::endl;
  std::cout << "tensor-core  time(ms/iter): " << t_tc_ms
            << "  GStencil/s: " << points / t_tc_ms * 1e-6 << std::endl;
  std::cout << "baseline     time(ms/iter): " << t_base_ms
            << "  GStencil/s: " << points / t_base_ms * 1e-6 << std::endl;
  std::cout << "speedup (baseline time / tensor-core time): "
            << t_base_ms / t_tc_ms << "x" << std::endl;
#ifdef USE_ONEDNN
  if (dnn.ok()) {
    std::cout << "oneDNN       time(ms/iter): " << t_dnn_ms
              << "  GStencil/s: " << points / t_dnn_ms * 1e-6 << std::endl;
    std::cout << "speedup (oneDNN time / tensor-core time): "
              << t_dnn_ms / t_tc_ms << "x" << std::endl;
  }
#endif

  bool verified = true;
  if (verify) {
    std::vector<float> ref;
    stencil_reference(shape, r, rz, D, H, W, ref);
    std::vector<float> htc(npts);
    q.memcpy(htc.data(), dout_tc, npts * sizeof(float)).wait();
    std::cout << "Tensor-core result:" << std::endl;
    bool ok = compare_exact(htc.data(), ref);
    std::vector<float> hbase(npts);
    q.memcpy(hbase.data(), dout_base, npts * sizeof(float)).wait();
    std::cout << "Baseline result:" << std::endl;
    ok = compare_exact(hbase.data(), ref) && ok;
#ifdef USE_ONEDNN
    if (dnn.ok()) {
      // oneDNN writes fp16; the reference values are integers accumulated
      // exactly, so the expected output is the reference rounded once to fp16.
      const std::vector<fp16> hdnn16 = dnn.read_dst();
      std::vector<float> hdnn(npts);
      std::vector<float> ref16(npts);
      for (size_t i = 0; i < npts; ++i) {
        hdnn[i] = static_cast<float>(hdnn16[i]);
        ref16[i] = static_cast<float>(static_cast<fp16>(ref[i]));
      }
      std::cout << "oneDNN result:" << std::endl;
      ok = compare_exact(hdnn.data(), ref16) && ok;
    }
#endif
    verified = ok;
    std::cout << (verified ? "PASSED" : "FAILED") << std::endl;
  } else {
    std::cout << "Skip validating result with reference" << std::endl;
  }

  sycl::free(din, q);
  sycl::free(dout_tc, q);
  sycl::free(dout_base, q);
  sycl::free(dbmat, q);
  sycl::free(dactive, q);
  sycl::free(dw, q);
  return verified ? 0 : 1;
}
