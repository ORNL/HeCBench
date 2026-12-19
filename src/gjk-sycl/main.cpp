// Batched Convex Collision Detection (GJK + EPA + Multicontact)
//
// Three-phase GPU pipeline with active-pair compaction:
//   1. gjk_kernel: GJK (+ sphere/capsule margin inflation) on all pairs; writes
//      initial simplex into packed EpaVert scratch and appends penetrating pair
//      IDs to active_epa[].
//   2. epa_kernel: dense sub-groups over active_epa[]; builds initial polytope
//      and runs EPA with swap-delete face compaction, packed EpaVert/EpaFace
//      scratch, and thread-local horizon[]; appends box/mesh contacts to
//      active_mc[].
//   3. multicontact_kernel: dense sub-groups over active_mc[]; runs feature
//      normal alignment, Sutherland-Hodgman polygon clipping, and quad pruning
//      using thread-local scratch.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <sycl/sycl.hpp>

#include "math_types.h"
#include "gjk_epa.h"
#include "scene.h"

template <typename T>
static T *device_copy(sycl::queue &q, const std::vector<T> &h) {
  if (h.empty()) return nullptr;
  T *d = sycl::malloc_device<T>(h.size(), q);
  if (!d) {
    fprintf(stderr, "SYCL device allocation failed for %zu bytes\n",
            h.size() * sizeof(T));
    exit(1);
  }
  q.memcpy(d, h.data(), h.size() * sizeof(T)).wait();
  return d;
}

template <typename T>
static T *device_alloc(sycl::queue &q, size_t count) {
  if (count == 0) return nullptr;
  T *d = sycl::malloc_device<T>(count, q);
  if (!d) {
    fprintf(stderr, "SYCL device allocation failed for %zu bytes\n",
            count * sizeof(T));
    exit(1);
  }
  return d;
}

struct EpaScratch {
  gjk_epa::EpaVert *vert;
  gjk_epa::EpaFace *face;
  int n_vert;
  int n_face;
};

static constexpr int MAX_LOCAL_POLY = 12;
static constexpr int MAX_LOCAL_DEG  = 12;

static inline void gjk_kernel_body(
    int tid,
    int num_pairs,
    int gjk_iters,
    float tolerance,
    float cutoff,
    const gjk_epa::Geom *__restrict geom1_in,
    const gjk_epa::Geom *__restrict geom2_in,
    const int *__restrict type1_in,
    const int *__restrict type2_in,
    gjk_epa::MeshData mesh,
    EpaScratch sc,
    int *__restrict epa_dim_out,
    int *__restrict active_epa_out,
    int *__restrict n_active_epa,
    float *__restrict dist_out,
    int *__restrict ncon_out,
    vec3 *__restrict witness1_out,
    vec3 *__restrict witness2_out) {
  if (tid >= num_pairs) return;

  using namespace gjk_epa;

  Geom g1 = geom1_in[tid];
  Geom g2 = geom2_in[tid];
  int t1 = type1_in[tid];
  int t2 = type2_in[tid];

  GJKResult res;
  bool needs_epa = ccd_gjk_phase(tolerance, cutoff, gjk_iters, g1, g2, t1, t2,
                                 g1.pos, g2.pos, mesh, res);

  dist_out[tid] = res.dist;
  ncon_out[tid] = 1;
  witness1_out[tid * 4 + 0] = res.x1;
  witness2_out[tid * 4 + 0] = res.x2;
  for (int i = 1; i < 4; ++i) {
    witness1_out[tid * 4 + i] = vec3(0.0f);
    witness2_out[tid * 4 + i] = vec3(0.0f);
  }

  if (needs_epa) {
    size_t v_off = static_cast<size_t>(tid) * sc.n_vert;
    for (int i = 0; i < res.dim; ++i) {
      sc.vert[v_off + i] = {res.simplex1[i], res.simplex_index1[i],
                            res.simplex2[i], res.simplex_index2[i]};
    }
    epa_dim_out[tid] = res.dim;

    sycl::atomic_ref<int, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        cnt(*n_active_epa);
    int slot = cnt.fetch_add(1);
    active_epa_out[slot] = tid;
  }
}

static inline void epa_kernel_body(
    int idx,
    int epa_iters,
    float tolerance,
    const gjk_epa::Geom *__restrict geom1_in,
    const gjk_epa::Geom *__restrict geom2_in,
    const int *__restrict type1_in,
    const int *__restrict type2_in,
    gjk_epa::MeshData mesh,
    EpaScratch sc,
    const int *__restrict epa_dim_in,
    const int *__restrict active_epa_in,
    const int *__restrict n_active_epa,
    int *__restrict mc_face_out,
    int *__restrict active_mc_out,
    int *__restrict n_active_mc,
    float *__restrict dist_io,
    int *__restrict ncon_io,
    vec3 *__restrict witness1_io,
    vec3 *__restrict witness2_io) {
  if (idx >= *n_active_epa) return;

  using namespace gjk_epa;

  int tid = active_epa_in[idx];
  Geom g1 = geom1_in[tid];
  Geom g2 = geom2_in[tid];
  int t1 = type1_in[tid];
  int t2 = type2_in[tid];

  size_t v_off = static_cast<size_t>(tid) * sc.n_vert;
  size_t f_off = static_cast<size_t>(idx) * sc.n_face;

  GJKResult res;
  res.dist = dist_io[tid];
  res.x1 = witness1_io[tid * 4 + 0];
  res.x2 = witness2_io[tid * 4 + 0];
  res.dim = epa_dim_in[tid];
  for (int i = 0; i < res.dim; ++i) {
    EpaVert ev = sc.vert[v_off + i];
    res.simplex1[i] = ev.p1;
    res.simplex2[i] = ev.p2;
    res.simplex[i] = ev.p1 - ev.p2;
    res.simplex_index1[i] = ev.idx1;
    res.simplex_index2[i] = ev.idx2;
  }

  int local_horizon[MJ_MAX_EPAHORIZON];
  CCDResult ccd_res = ccd_epa_phase(
      tolerance, epa_iters, g1, g2, t1, t2, res,
      sc.vert + v_off, sc.face + f_off, sc.n_face,
      local_horizon, MJ_MAX_EPAHORIZON, mesh);

  dist_io[tid] = ccd_res.dist;
  ncon_io[tid] = ccd_res.ncontact;
  witness1_io[tid * 4 + 0] = (ccd_res.ncontact > 0) ? ccd_res.x1 : vec3(0.0f);
  witness2_io[tid * 4 + 0] = (ccd_res.ncontact > 0) ? ccd_res.x2 : vec3(0.0f);

  if (ccd_res.epa_face_idx > -1) {
    mc_face_out[tid] = sc.face[f_off + ccd_res.epa_face_idx].verts;
    sycl::atomic_ref<int, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        cnt(*n_active_mc);
    int slot = cnt.fetch_add(1);
    active_mc_out[slot] = tid;
  }
}

static inline void multicontact_kernel_body(
    int idx,
    const gjk_epa::Geom *__restrict geom1_in,
    const gjk_epa::Geom *__restrict geom2_in,
    const int *__restrict type1_in,
    const int *__restrict type2_in,
    gjk_epa::MeshData mesh,
    EpaScratch sc,
    const int *__restrict mc_face_in,
    const int *__restrict active_mc_in,
    const int *__restrict n_active_mc,
    int *__restrict ncon_out,
    vec3 *__restrict witness1_io,
    vec3 *__restrict witness2_io) {
  if (idx >= *n_active_mc) return;

  using namespace gjk_epa;

  int tid = active_mc_in[idx];
  int epa_face = mc_face_in[tid];

  Geom g1 = geom1_in[tid];
  Geom g2 = geom2_in[tid];
  int t1 = type1_in[tid];
  int t2 = type2_in[tid];

  vec3 polygon[2 * MAX_LOCAL_POLY];
  vec3 clipped[2 * MAX_LOCAL_POLY];
  vec3 pnormal[MAX_LOCAL_POLY];
  float pdist[MAX_LOCAL_POLY];
  int idx1[MAX_LOCAL_DEG];
  int idx2[MAX_LOCAL_DEG];
  vec3 n1[MAX_LOCAL_DEG];
  vec3 n2[MAX_LOCAL_DEG];
  vec3 endvert[MAX_LOCAL_DEG];
  vec3 face1[MAX_LOCAL_POLY];
  vec3 face2[MAX_LOCAL_POLY];

  size_t v_off = static_cast<size_t>(tid) * sc.n_vert;
  vec3 w1_0 = witness1_io[tid * 4 + 0];
  vec3 w2_0 = witness2_io[tid * 4 + 0];

  MultiContactResult mc = multicontact(
      polygon, clipped, 2 * MAX_LOCAL_POLY, pnormal, pdist,
      idx1, idx2, n1, n2, endvert, face1, face2,
      sc.vert + v_off, epa_face, w1_0, w2_0, g1, g2, t1, t2, mesh);

  ncon_out[tid] = mc.ncontact;
  for (int i = 0; i < 4; ++i) {
    witness1_io[tid * 4 + i] = (i < mc.ncontact) ? mc.witness1[i] : vec3(0.0f);
    witness2_io[tid * 4 + i] = (i < mc.ncontact) ? mc.witness2[i] : vec3(0.0f);
  }
}

int main(int argc, char *argv[]) {
  if (argc != 5) {
    printf("Usage: %s <num_pairs> <gjk_iterations> <epa_iterations> <repeat>\n",
           argv[0]);
    return 1;
  }

  const int num_pairs = atoi(argv[1]);
  const int gjk_iters = atoi(argv[2]);
  const int epa_iters = atoi(argv[3]);
  const int repeat    = atoi(argv[4]);
  if (num_pairs < 1 || gjk_iters < 1 || epa_iters < 1 || epa_iters > 1000 || repeat < 1) {
    printf("Error: invalid arguments (require num_pairs>=1, gjk_iters>=1, 1<=epa_iters<=1000, repeat>=1)\n");
    return 1;
  }

  HostScene scene = generate_scene(num_pairs);
  if (scene.nmaxpolygon > MAX_LOCAL_POLY || scene.nmaxmeshdeg > MAX_LOCAL_DEG) {
    fprintf(stderr, "Error: scene polygon/degree (%d/%d) exceeds local scratch (%d/%d)\n",
            scene.nmaxpolygon, scene.nmaxmeshdeg, MAX_LOCAL_POLY, MAX_LOCAL_DEG);
    return 1;
  }

#ifdef USE_GPU
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif

  auto *d_mesh_vert        = device_copy(q, scene.mesh_store.vert);
  auto *d_mesh_graph       = device_copy(q, scene.mesh_store.graph);
  auto *d_mesh_polynormal  = device_copy(q, scene.mesh_store.polynormal);
  auto *d_mesh_polyvertadr = device_copy(q, scene.mesh_store.polyvertadr);
  auto *d_mesh_polyvertnum = device_copy(q, scene.mesh_store.polyvertnum);
  auto *d_mesh_polyvert    = device_copy(q, scene.mesh_store.polyvert);
  auto *d_mesh_polymapadr  = device_copy(q, scene.mesh_store.polymapadr);
  auto *d_mesh_polymapnum  = device_copy(q, scene.mesh_store.polymapnum);
  auto *d_mesh_polymap     = device_copy(q, scene.mesh_store.polymap);

  gjk_epa::MeshData d_mesh{
      d_mesh_vert, d_mesh_graph, d_mesh_polynormal,
      d_mesh_polyvertadr, d_mesh_polyvertnum, d_mesh_polyvert,
      d_mesh_polymapadr, d_mesh_polymapnum, d_mesh_polymap
  };

  auto *d_geom1 = device_copy(q, scene.geom1);
  auto *d_geom2 = device_copy(q, scene.geom2);
  auto *d_type1 = device_copy(q, scene.type1);
  auto *d_type2 = device_copy(q, scene.type2);

  EpaScratch sc{};
  sc.n_vert = 5 + epa_iters;
  sc.n_face = 6 + 2 * epa_iters + gjk_epa::MJ_MAX_EPAHORIZON;

  size_t N = static_cast<size_t>(num_pairs);
  sc.vert = device_alloc<gjk_epa::EpaVert>(q, N * sc.n_vert);
  sc.face = device_alloc<gjk_epa::EpaFace>(q, N * sc.n_face);

  auto *d_epa_dim    = device_alloc<int>(q, N);
  auto *d_active_epa = device_alloc<int>(q, N);
  auto *d_mc_face    = device_alloc<int>(q, N);
  auto *d_active_mc  = device_alloc<int>(q, N);
  auto *d_counts     = device_alloc<int>(q, 2);
  auto *d_dist       = device_alloc<float>(q, N);
  auto *d_ncon       = device_alloc<int>(q, N);
  auto *d_w1         = device_alloc<vec3>(q, N * 4);
  auto *d_w2         = device_alloc<vec3>(q, N * 4);

  const size_t block = 128;
  const size_t global = ((N + block - 1) / block) * block;
  const float tol = scene.tolerance;
  const float cutoff = scene.cutoff;

  auto launch_gjk = [&]() {
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(global, block),
                     [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(128)]] {
        gjk_kernel_body(
            static_cast<int>(item.get_global_id(0)),
            num_pairs, gjk_iters, tol, cutoff,
            d_geom1, d_geom2, d_type1, d_type2, d_mesh, sc,
            d_epa_dim, d_active_epa, d_counts,
            d_dist, d_ncon, d_w1, d_w2);
      });
    });
  };

  auto launch_epa = [&]() {
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(global, block),
                     [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(128)]] {
        epa_kernel_body(
            static_cast<int>(item.get_global_id(0)),
            epa_iters, tol,
            d_geom1, d_geom2, d_type1, d_type2, d_mesh, sc,
            d_epa_dim, d_active_epa, d_counts,
            d_mc_face, d_active_mc, d_counts + 1,
            d_dist, d_ncon, d_w1, d_w2);
      });
    });
  };

  auto launch_mc = [&]() {
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(global, block),
                     [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(128)]] {
        multicontact_kernel_body(
            static_cast<int>(item.get_global_id(0)),
            d_geom1, d_geom2, d_type1, d_type2, d_mesh, sc,
            d_mc_face, d_active_mc, d_counts + 1,
            d_ncon, d_w1, d_w2);
      });
    });
  };

  auto launch = [&]() {
    q.memset(d_counts, 0, 2 * sizeof(int));
    launch_gjk();
    launch_epa();
    launch_mc();
  };

  // Warmup and verify before timing
  launch();
  q.wait();

  std::vector<float> h_dist(num_pairs);
  std::vector<int> h_ncon(num_pairs);
  std::vector<vec3> h_w1(num_pairs * 4), h_w2(num_pairs * 4);
  q.memcpy(h_dist.data(), d_dist, N * sizeof(float));
  q.memcpy(h_ncon.data(), d_ncon, N * sizeof(int));
  q.memcpy(h_w1.data(), d_w1, N * 4 * sizeof(vec3));
  q.memcpy(h_w2.data(), d_w2, N * 4 * sizeof(vec3));
  q.wait();

  bool ok = verify_results(scene, gjk_iters, epa_iters, h_dist, h_ncon, h_w1, h_w2);

  if (ok) {
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
      launch();
    }
    q.wait();
    auto t1 = std::chrono::steady_clock::now();

    double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / repeat;
    printf("Pairs: %d | GJK/EPA iters: %d/%d | Average kernel time: %.4f ms (%.2f Mpairs/s)\n",
           num_pairs, gjk_iters, epa_iters, avg_ms, (num_pairs / (avg_ms * 1e-3)) * 1e-6);

    print_contact_stats(num_pairs, h_dist, h_ncon);
  }

  sycl::free(d_mesh_vert, q);
  sycl::free(d_mesh_graph, q);
  sycl::free(d_mesh_polynormal, q);
  sycl::free(d_mesh_polyvertadr, q);
  sycl::free(d_mesh_polyvertnum, q);
  sycl::free(d_mesh_polyvert, q);
  sycl::free(d_mesh_polymapadr, q);
  sycl::free(d_mesh_polymapnum, q);
  sycl::free(d_mesh_polymap, q);
  sycl::free(d_geom1, q);
  sycl::free(d_geom2, q);
  sycl::free(d_type1, q);
  sycl::free(d_type2, q);
  sycl::free(sc.vert, q);
  sycl::free(sc.face, q);
  sycl::free(d_epa_dim, q);
  sycl::free(d_active_epa, q);
  sycl::free(d_mc_face, q);
  sycl::free(d_active_mc, q);
  sycl::free(d_counts, q);
  sycl::free(d_dist, q);
  sycl::free(d_ncon, q);
  sycl::free(d_w1, q);
  sycl::free(d_w2, q);

  return ok ? 0 : 1;
}
