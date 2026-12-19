// Batched Convex Collision Detection (GJK + EPA + Multicontact)
//
// Three-phase GPU pipeline with active-pair compaction:
//   1. gjk_kernel: GJK (+ sphere/capsule margin inflation) on all pairs; writes
//      initial simplex into packed EpaVert scratch and appends penetrating pair
//      IDs to active_epa[].
//   2. epa_kernel: dense teams over active_epa[]; builds initial polytope and
//      runs EPA with swap-delete face compaction, packed EpaVert/EpaFace
//      scratch, and thread-local horizon[]; appends box/mesh contacts to
//      active_mc[].
//   3. multicontact_kernel: dense teams over active_mc[]; runs feature normal
//      alignment, Sutherland-Hodgman polygon clipping, and quad pruning using
//      thread-local scratch.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>

#include "math_types.h"
#include "gjk_epa.h"
#include "scene.h"

template <typename T>
static T *device_copy(const std::vector<T> &h, int dev, int host) {
  if (h.empty()) return nullptr;
  size_t bytes = h.size() * sizeof(T);
  T *d = static_cast<T *>(omp_target_alloc(bytes, dev));
  if (!d) {
    fprintf(stderr, "device allocation failed for %zu bytes\n", bytes);
    exit(1);
  }
  if (omp_target_memcpy(d, h.data(), bytes, 0, 0, dev, host) != 0) {
    fprintf(stderr, "omp_target_memcpy H2D failed for %zu bytes\n", bytes);
    exit(1);
  }
  return d;
}

template <typename T>
static T *device_alloc(size_t count, int dev) {
  if (count == 0) return nullptr;
  size_t bytes = count * sizeof(T);
  T *d = static_cast<T *>(omp_target_alloc(bytes, dev));
  if (!d) {
    fprintf(stderr, "device allocation failed for %zu bytes\n", bytes);
    exit(1);
  }
  return d;
}

static inline void device_to_host(void *dst, const void *src, size_t bytes,
                                  int host, int dev) {
  if (omp_target_memcpy(dst, src, bytes, 0, 0, host, dev) != 0) {
    fprintf(stderr, "omp_target_memcpy D2H failed for %zu bytes\n", bytes);
    exit(1);
  }
}

static inline void device_free(void *ptr, int dev) {
  if (!ptr) return;
  omp_target_free(ptr, dev);
}

struct EpaScratch {
  gjk_epa::EpaVert *vert;
  gjk_epa::EpaFace *face;
  int n_vert;
  int n_face;
};

static constexpr int MAX_LOCAL_POLY = 12;
static constexpr int MAX_LOCAL_DEG  = 12;

// Target regions live in functions, not lambdas. icpx drops every runtime
// value captured by a lambda, so the loop bound becomes 0 and the region
// writes nothing. Function arguments are mapped normally. Pointers are
// listed in is_device_ptr: nvc++ drops pointer members of a firstprivate
// struct. Scratch sizes are computed in the region from epa_iters, because
// nvc++ reads a captured const int back as garbage.
static void zero_counts(int *d_counts) {
  #pragma omp target is_device_ptr(d_counts)
  {
    d_counts[0] = 0;
    d_counts[1] = 0;
  }
}

static void launch_gjk(
    int num_pairs, int gjk_iters, int epa_iters, float tol, float cutoff,
    const vec3 *m_vert, const int *m_graph, const vec3 *m_pn, const int *m_pva,
    const int *m_pvn, const int *m_pv, const int *m_pma, const int *m_pmn,
    const int *m_pm, gjk_epa::Geom *d_geom1, gjk_epa::Geom *d_geom2,
    int *d_type1, int *d_type2, int *d_epa_dim, int *d_active_epa, int *d_counts,
    float *d_dist, int *d_ncon, vec3 *d_w1, vec3 *d_w2, gjk_epa::EpaVert *s_vert) {
  #pragma omp target teams distribute parallel for thread_limit(128) \
      is_device_ptr(s_vert, m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm, \
                    d_geom1, d_geom2, d_type1, d_type2, \
                    d_epa_dim, d_active_epa, d_counts, \
                    d_dist, d_ncon, d_w1, d_w2)
  for (int tid = 0; tid < num_pairs; ++tid) {
    const int s_n_vert = 5 + epa_iters;
    gjk_epa::MeshData mesh{m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm};
    using namespace gjk_epa;

    Geom g1 = d_geom1[tid];
    Geom g2 = d_geom2[tid];
    int t1 = d_type1[tid];
    int t2 = d_type2[tid];

    GJKResult res;
    bool needs_epa = ccd_gjk_phase(tol, cutoff, gjk_iters, g1, g2, t1, t2,
                                   g1.pos, g2.pos, mesh, res);

    d_dist[tid] = res.dist;
    d_ncon[tid] = 1;
    d_w1[tid * 4 + 0] = res.x1;
    d_w2[tid * 4 + 0] = res.x2;
    for (int i = 1; i < 4; ++i) {
      d_w1[tid * 4 + i] = vec3(0.0f);
      d_w2[tid * 4 + i] = vec3(0.0f);
    }

    if (needs_epa) {
      size_t v_off = static_cast<size_t>(tid) * s_n_vert;
      for (int i = 0; i < res.dim; ++i) {
        s_vert[v_off + i] = {res.simplex1[i], res.simplex_index1[i],
                             res.simplex2[i], res.simplex_index2[i]};
      }
      d_epa_dim[tid] = res.dim;
      int slot;
      #pragma omp atomic capture
      slot = d_counts[0]++;
      d_active_epa[slot] = tid;
    }
  }
}

static void launch_epa(
    int num_pairs, int epa_iters, float tol,
    const vec3 *m_vert, const int *m_graph, const vec3 *m_pn, const int *m_pva,
    const int *m_pvn, const int *m_pv, const int *m_pma, const int *m_pmn,
    const int *m_pm, gjk_epa::Geom *d_geom1, gjk_epa::Geom *d_geom2,
    int *d_type1, int *d_type2, int *d_epa_dim, int *d_active_epa, int *d_counts,
    int *d_mc_face, int *d_active_mc, float *d_dist, int *d_ncon, vec3 *d_w1,
    vec3 *d_w2, gjk_epa::EpaVert *s_vert, gjk_epa::EpaFace *s_face) {
  #pragma omp target teams distribute parallel for thread_limit(128) \
      is_device_ptr(s_vert, s_face, m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm, \
                    d_geom1, d_geom2, d_type1, d_type2, \
                    d_epa_dim, d_active_epa, d_counts, \
                    d_mc_face, d_active_mc, \
                    d_dist, d_ncon, d_w1, d_w2)
  for (int idx = 0; idx < num_pairs; ++idx) {
    const int s_n_vert = 5 + epa_iters;
    const int s_n_face = 6 + 2 * epa_iters + gjk_epa::MJ_MAX_EPAHORIZON;
    gjk_epa::MeshData mesh{m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm};
    if (idx >= d_counts[0]) continue;

    using namespace gjk_epa;

    int tid = d_active_epa[idx];
    Geom g1 = d_geom1[tid];
    Geom g2 = d_geom2[tid];
    int t1 = d_type1[tid];
    int t2 = d_type2[tid];

    size_t v_off = static_cast<size_t>(tid) * s_n_vert;
    size_t f_off = static_cast<size_t>(idx) * s_n_face;

    GJKResult res;
    res.dist = d_dist[tid];
    res.x1 = d_w1[tid * 4 + 0];
    res.x2 = d_w2[tid * 4 + 0];
    res.dim = d_epa_dim[tid];
    for (int i = 0; i < res.dim; ++i) {
      EpaVert ev = s_vert[v_off + i];
      res.simplex1[i] = ev.p1;
      res.simplex2[i] = ev.p2;
      res.simplex[i] = ev.p1 - ev.p2;
      res.simplex_index1[i] = ev.idx1;
      res.simplex_index2[i] = ev.idx2;
    }

    int local_horizon[MJ_MAX_EPAHORIZON];
    CCDResult ccd_res = ccd_epa_phase(
        tol, epa_iters, g1, g2, t1, t2, res,
        s_vert + v_off, s_face + f_off, s_n_face,
        local_horizon, MJ_MAX_EPAHORIZON, mesh);

    d_dist[tid] = ccd_res.dist;
    d_ncon[tid] = ccd_res.ncontact;
    d_w1[tid * 4 + 0] = (ccd_res.ncontact > 0) ? ccd_res.x1 : vec3(0.0f);
    d_w2[tid * 4 + 0] = (ccd_res.ncontact > 0) ? ccd_res.x2 : vec3(0.0f);

    if (ccd_res.epa_face_idx > -1) {
      d_mc_face[tid] = s_face[f_off + ccd_res.epa_face_idx].verts;
      int slot;
      #pragma omp atomic capture
      slot = d_counts[1]++;
      d_active_mc[slot] = tid;
    }
  }
}

static void launch_mc(
    int num_pairs, int epa_iters,
    const vec3 *m_vert, const int *m_graph, const vec3 *m_pn, const int *m_pva,
    const int *m_pvn, const int *m_pv, const int *m_pma, const int *m_pmn,
    const int *m_pm, gjk_epa::Geom *d_geom1, gjk_epa::Geom *d_geom2,
    int *d_type1, int *d_type2, int *d_mc_face, int *d_active_mc, int *d_counts,
    int *d_ncon, vec3 *d_w1, vec3 *d_w2, gjk_epa::EpaVert *s_vert) {
  #pragma omp target teams distribute parallel for thread_limit(128) \
      is_device_ptr(s_vert, m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm, \
                    d_geom1, d_geom2, d_type1, d_type2, \
                    d_mc_face, d_active_mc, d_counts, \
                    d_ncon, d_w1, d_w2)
  for (int idx = 0; idx < num_pairs; ++idx) {
    const int s_n_vert = 5 + epa_iters;
    gjk_epa::MeshData mesh{m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm};
    if (idx >= d_counts[1]) continue;

    using namespace gjk_epa;

    int tid = d_active_mc[idx];
    int epa_face = d_mc_face[tid];

    Geom g1 = d_geom1[tid];
    Geom g2 = d_geom2[tid];
    int t1 = d_type1[tid];
    int t2 = d_type2[tid];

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

    size_t v_off = static_cast<size_t>(tid) * s_n_vert;
    vec3 w1_0 = d_w1[tid * 4 + 0];
    vec3 w2_0 = d_w2[tid * 4 + 0];

    MultiContactResult mc = multicontact(
        polygon, clipped, 2 * MAX_LOCAL_POLY, pnormal, pdist,
        idx1, idx2, n1, n2, endvert, face1, face2,
        s_vert + v_off, epa_face, w1_0, w2_0, g1, g2, t1, t2, mesh);

    d_ncon[tid] = mc.ncontact;
    for (int i = 0; i < 4; ++i) {
      d_w1[tid * 4 + i] = (i < mc.ncontact) ? mc.witness1[i] : vec3(0.0f);
      d_w2[tid * 4 + i] = (i < mc.ncontact) ? mc.witness2[i] : vec3(0.0f);
    }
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

  const int dev  = omp_get_default_device();
  const int host = omp_get_initial_device();

  auto *m_vert  = device_copy(scene.mesh_store.vert, dev, host);
  auto *m_graph = device_copy(scene.mesh_store.graph, dev, host);
  auto *m_pn    = device_copy(scene.mesh_store.polynormal, dev, host);
  auto *m_pva   = device_copy(scene.mesh_store.polyvertadr, dev, host);
  auto *m_pvn   = device_copy(scene.mesh_store.polyvertnum, dev, host);
  auto *m_pv    = device_copy(scene.mesh_store.polyvert, dev, host);
  auto *m_pma   = device_copy(scene.mesh_store.polymapadr, dev, host);
  auto *m_pmn   = device_copy(scene.mesh_store.polymapnum, dev, host);
  auto *m_pm    = device_copy(scene.mesh_store.polymap, dev, host);

  auto *d_geom1 = device_copy(scene.geom1, dev, host);
  auto *d_geom2 = device_copy(scene.geom2, dev, host);
  auto *d_type1 = device_copy(scene.type1, dev, host);
  auto *d_type2 = device_copy(scene.type2, dev, host);

  EpaScratch sc{};
  sc.n_vert = 5 + epa_iters;
  sc.n_face = 6 + 2 * epa_iters + gjk_epa::MJ_MAX_EPAHORIZON;

  size_t N = static_cast<size_t>(num_pairs);
  sc.vert = device_alloc<gjk_epa::EpaVert>(N * sc.n_vert, dev);
  sc.face = device_alloc<gjk_epa::EpaFace>(N * sc.n_face, dev);

  auto *d_epa_dim    = device_alloc<int>(N, dev);
  auto *d_active_epa = device_alloc<int>(N, dev);
  auto *d_mc_face    = device_alloc<int>(N, dev);
  auto *d_active_mc  = device_alloc<int>(N, dev);
  auto *d_counts     = device_alloc<int>(2, dev);
  auto *d_dist       = device_alloc<float>(N, dev);
  auto *d_ncon       = device_alloc<int>(N, dev);
  auto *d_w1         = device_alloc<vec3>(N * 4, dev);
  auto *d_w2         = device_alloc<vec3>(N * 4, dev);

  const float tol    = scene.tolerance;
  const float cutoff = scene.cutoff;

  gjk_epa::EpaVert *s_vert = sc.vert;
  gjk_epa::EpaFace *s_face = sc.face;

  // Host wrappers only. The target regions themselves are in the functions
  // above; a lambda must not contain the pragma (icpx drops its captures).
  auto run_zero = [&]() { zero_counts(d_counts); };
  auto run_gjk = [&]() {
    launch_gjk(num_pairs, gjk_iters, epa_iters, tol, cutoff,
               m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm,
               d_geom1, d_geom2, d_type1, d_type2, d_epa_dim, d_active_epa,
               d_counts, d_dist, d_ncon, d_w1, d_w2, s_vert);
  };
  auto run_epa = [&]() {
    launch_epa(num_pairs, epa_iters, tol,
               m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm,
               d_geom1, d_geom2, d_type1, d_type2, d_epa_dim, d_active_epa,
               d_counts, d_mc_face, d_active_mc, d_dist, d_ncon, d_w1, d_w2,
               s_vert, s_face);
  };
  auto run_mc = [&]() {
    launch_mc(num_pairs, epa_iters,
              m_vert, m_graph, m_pn, m_pva, m_pvn, m_pv, m_pma, m_pmn, m_pm,
              d_geom1, d_geom2, d_type1, d_type2, d_mc_face, d_active_mc,
              d_counts, d_ncon, d_w1, d_w2, s_vert);
  };
  auto launch = [&]() {
    run_zero();
    run_gjk();
    run_epa();
    run_mc();
  };

  // Warmup and verify before timing
  launch();

  std::vector<float> h_dist(num_pairs);
  std::vector<int> h_ncon(num_pairs);
  std::vector<vec3> h_w1(num_pairs * 4), h_w2(num_pairs * 4);
  device_to_host(h_dist.data(), d_dist, N * sizeof(float), host, dev);
  device_to_host(h_ncon.data(), d_ncon, N * sizeof(int), host, dev);
  device_to_host(h_w1.data(), d_w1, N * 4 * sizeof(vec3), host, dev);
  device_to_host(h_w2.data(), d_w2, N * 4 * sizeof(vec3), host, dev);

  bool ok = verify_results(scene, gjk_iters, epa_iters, h_dist, h_ncon, h_w1, h_w2);

  if (ok) {
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) {
      launch();
    }
    auto t1 = std::chrono::steady_clock::now();

    double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / repeat;
    printf("Pairs: %d | GJK/EPA iters: %d/%d | Average kernel time: %.4f ms (%.2f Mpairs/s)\n",
           num_pairs, gjk_iters, epa_iters, avg_ms, (num_pairs / (avg_ms * 1e-3)) * 1e-6);

    print_contact_stats(num_pairs, h_dist, h_ncon);
  }

  device_free(m_vert, dev);
  device_free(m_graph, dev);
  device_free(m_pn, dev);
  device_free(m_pva, dev);
  device_free(m_pvn, dev);
  device_free(m_pv, dev);
  device_free(m_pma, dev);
  device_free(m_pmn, dev);
  device_free(m_pm, dev);
  device_free(d_geom1, dev);
  device_free(d_geom2, dev);
  device_free(d_type1, dev);
  device_free(d_type2, dev);
  device_free(sc.vert, dev);
  device_free(sc.face, dev);
  device_free(d_epa_dim, dev);
  device_free(d_active_epa, dev);
  device_free(d_mc_face, dev);
  device_free(d_active_mc, dev);
  device_free(d_counts, dev);
  device_free(d_dist, dev);
  device_free(d_ncon, dev);
  device_free(d_w1, dev);
  device_free(d_w2, dev);

  return ok ? 0 : 1;
}
