#ifndef GJK_SCENE_H
#define GJK_SCENE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "gjk_epa.h"

struct HostMeshStore {
  std::vector<vec3> vert;
  std::vector<int> graph;
  std::vector<vec3> polynormal;
  std::vector<int> polyvertadr;
  std::vector<int> polyvertnum;
  std::vector<int> polyvert;
  std::vector<int> polymapadr;
  std::vector<int> polymapnum;
  std::vector<int> polymap;

  struct MeshDesc {
    int vertadr;
    int vertnum;
    int graphadr;
    int polyadr;
    int polynum;
    int max_poly_verts;
    int max_vert_deg;
  };
  std::vector<MeshDesc> meshes;
};

struct HostScene {
  HostMeshStore mesh_store;
  int num_pairs;
  int nmaxpolygon;
  int nmaxmeshdeg;
  float tolerance;
  float cutoff;

  std::vector<gjk_epa::Geom> geom1;
  std::vector<gjk_epa::Geom> geom2;
  std::vector<int> type1;
  std::vector<int> type2;
};

namespace scene_detail {

struct Rng {
  uint64_t state;
  explicit Rng(uint64_t seed) : state(seed) {}
  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  float uniform(float lo, float hi) {
    float u = static_cast<float>((next_u64() >> 40) & 0xFFFFFFu) / 16777216.0f;
    return lo + u * (hi - lo);
  }
  int randint(int lo, int hi) {
    return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi - lo + 1));
  }
};

inline mat33 quat_to_mat33(float w, float x, float y, float z) {
  float n = sqrtf(w * w + x * x + y * y + z * z);
  w /= n; x /= n; y /= n; z /= n;
  return mat33(
      1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - z * w),        2.0f * (x * z + y * w),
      2.0f * (x * y + z * w),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - x * w),
      2.0f * (x * z - y * w),        2.0f * (y * z + x * w),        1.0f - 2.0f * (x * x + y * y));
}

inline mat33 random_rotation(Rng &rng) {
  // Shoemake uniform random quaternion
  float u1 = rng.uniform(0.0f, 1.0f);
  float u2 = rng.uniform(0.0f, 6.28318530718f);
  float u3 = rng.uniform(0.0f, 6.28318530718f);
  float s1 = sqrtf(1.0f - u1);
  float s2 = sqrtf(u1);
  return quat_to_mat33(s2 * cosf(u3), s1 * sinf(u2), s1 * cosf(u2), s2 * sinf(u3));
}

inline mat33 axis_angle_mat33(vec3 axis, float angle) {
  axis = wp_normalize(axis);
  float c = cosf(angle * 0.5f);
  float s = sinf(angle * 0.5f);
  return quat_to_mat33(c, axis[0] * s, axis[1] * s, axis[2] * s);
}

inline mat33 mat33_mul_mat(const mat33 &a, const mat33 &b) {
  mat33 out;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      out(i, j) = a(i, 0) * b(0, j) + a(i, 1) * b(1, j) + a(i, 2) * b(2, j);
  return out;
}

inline void add_convex_mesh(HostMeshStore &store,
                            const std::vector<vec3> &verts,
                            const std::vector<std::vector<int>> &raw_faces,
                            bool build_graph) {
  HostMeshStore::MeshDesc desc{};
  desc.vertadr = static_cast<int>(store.vert.size());
  desc.vertnum = static_cast<int>(verts.size());
  desc.polyadr = static_cast<int>(store.polynormal.size());
  desc.polynum = static_cast<int>(raw_faces.size());
  desc.max_poly_verts = 0;
  desc.max_vert_deg = 0;

  for (const auto &v : verts) store.vert.push_back(v);

  std::vector<std::vector<int>> faces(raw_faces.size());
  std::vector<std::vector<int>> vert_faces(verts.size());
  std::vector<std::set<int>> adj(verts.size());

  for (size_t f = 0; f < raw_faces.size(); ++f) {
    // Compute face centroid and outward normal (all meshes are convex around origin)
    vec3 centroid(0.0f);
    for (int vi : raw_faces[f]) centroid += verts[vi];
    centroid = centroid / static_cast<float>(raw_faces[f].size());

    // Build orthonormal basis (u, v) on face plane around outward normal n
    vec3 n = wp_normalize(centroid);
    vec3 ref = (fabsf(n[0]) < 0.9f) ? vec3(1.0f, 0.0f, 0.0f) : vec3(0.0f, 1.0f, 0.0f);
    vec3 u = wp_normalize(cross(n, ref));
    vec3 w = cross(n, u);

    // Sort face vertices CCW around outward normal n
    std::vector<std::pair<float, int>> ang_v;
    ang_v.reserve(raw_faces[f].size());
    for (int vi : raw_faces[f]) {
      vec3 d = verts[vi] - centroid;
      float ang = atan2f(dot(d, w), dot(d, u));
      ang_v.push_back({ang, vi});
    }
    std::sort(ang_v.begin(), ang_v.end());

    faces[f].reserve(ang_v.size());
    for (const auto &p : ang_v) faces[f].push_back(p.second);

    // Exact outward unit normal from CCW triangle (v0, v1, v2)
    vec3 e1 = verts[faces[f][1]] - verts[faces[f][0]];
    vec3 e2 = verts[faces[f][2]] - verts[faces[f][0]];
    vec3 fn = wp_normalize(cross(e1, e2));
    if (dot(fn, centroid) < 0.0f) {
      std::reverse(faces[f].begin(), faces[f].end());
      fn = -fn;
    }

    store.polynormal.push_back(fn);
    store.polyvertadr.push_back(static_cast<int>(store.polyvert.size()));
    store.polyvertnum.push_back(static_cast<int>(faces[f].size()));
    desc.max_poly_verts = std::max(desc.max_poly_verts, static_cast<int>(faces[f].size()));

    int m = static_cast<int>(faces[f].size());
    for (int i = 0; i < m; ++i) {
      int a = faces[f][i];
      int b = faces[f][(i + 1) % m];
      store.polyvert.push_back(a);
      vert_faces[a].push_back(static_cast<int>(f));
      adj[a].insert(b);
      adj[b].insert(a);
    }
  }

  for (size_t v = 0; v < verts.size(); ++v) {
    store.polymapadr.push_back(static_cast<int>(store.polymap.size()));
    store.polymapnum.push_back(static_cast<int>(vert_faces[v].size()));
    desc.max_vert_deg = std::max(desc.max_vert_deg, static_cast<int>(vert_faces[v].size()));
    for (int f : vert_faces[v]) store.polymap.push_back(f);
  }

  // Build MuJoCo hill-climb adjacency graph:
  // [numvert, numface, vert_edgeadr[0..V-1], vert_globalid[0..V-1], edge_localid...]
  if (build_graph && desc.vertnum >= 10) {
    desc.graphadr = static_cast<int>(store.graph.size());
    int V = desc.vertnum;
    int F = desc.polynum;
    store.graph.push_back(V);
    store.graph.push_back(F);
    std::vector<int> edge_adr(V);
    std::vector<int> edge_list;
    for (int v = 0; v < V; ++v) {
      edge_adr[v] = static_cast<int>(edge_list.size());
      for (int nb : adj[v]) edge_list.push_back(nb);
      edge_list.push_back(-1);
    }
    for (int v = 0; v < V; ++v) store.graph.push_back(edge_adr[v]);
    for (int v = 0; v < V; ++v) store.graph.push_back(v);
    for (int x : edge_list) store.graph.push_back(x);
  } else {
    desc.graphadr = -1;
  }

  store.meshes.push_back(desc);
}

inline void build_standard_meshes(HostMeshStore &store) {
  const float r = 0.25f;

  // Mesh 0: Regular icosahedron (12 verts, 20 triangular faces)
  const float phi = 0.5f * (1.0f + sqrtf(5.0f));
  std::vector<vec3> ico_v = {
      vec3(-1,  phi, 0), vec3( 1,  phi, 0), vec3(-1, -phi, 0), vec3( 1, -phi, 0),
      vec3(0, -1,  phi), vec3(0,  1,  phi), vec3(0, -1, -phi), vec3(0,  1, -phi),
      vec3( phi, 0, -1), vec3( phi, 0,  1), vec3(-phi, 0, -1), vec3(-phi, 0,  1)
  };
  for (auto &v : ico_v) v = wp_normalize(v) * r;
  const std::vector<std::vector<int>> ico_f = {
      {0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
      {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
      {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
      {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}
  };
  add_convex_mesh(store, ico_v, ico_f, true);

  // Mesh 1: Regular dodecahedron (20 verts, 12 pentagonal faces) — dual of icosahedron
  std::vector<vec3> dod_v(20);
  for (int f = 0; f < 20; ++f) {
    vec3 c = ico_v[ico_f[f][0]] + ico_v[ico_f[f][1]] + ico_v[ico_f[f][2]];
    dod_v[f] = wp_normalize(c) * r;
  }
  std::vector<std::vector<int>> dod_f(12);
  for (int f = 0; f < 20; ++f) {
    for (int vi : ico_f[f]) dod_f[vi].push_back(f);
  }
  add_convex_mesh(store, dod_v, dod_f, true);

  // Mesh 2: Subdivided icosahedron / geodesic sphere (42 verts, 80 tri faces)
  std::vector<vec3> geo_v = ico_v;
  std::map<std::pair<int, int>, int> midpoint_cache;
  auto get_mid = [&](int a, int b) -> int {
    auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
    auto it = midpoint_cache.find(key);
    if (it != midpoint_cache.end()) return it->second;
    int idx = static_cast<int>(geo_v.size());
    geo_v.push_back(wp_normalize(geo_v[a] + geo_v[b]) * r);
    midpoint_cache[key] = idx;
    return idx;
  };
  std::vector<std::vector<int>> geo_f;
  geo_f.reserve(80);
  for (const auto &tri : ico_f) {
    int a = tri[0], b = tri[1], c = tri[2];
    int ab = get_mid(a, b), bc = get_mid(b, c), ca = get_mid(c, a);
    geo_f.push_back({a, ab, ca});
    geo_f.push_back({b, bc, ab});
    geo_f.push_back({c, ca, bc});
    geo_f.push_back({ab, bc, ca});
  }
  add_convex_mesh(store, geo_v, geo_f, true);

  // Mesh 3: Regular octahedron (6 verts, 8 tri faces) — exercises exhaustive vertnum < 10 path
  std::vector<vec3> oct_v = {
      vec3( r, 0, 0), vec3(-r, 0, 0),
      vec3(0,  r, 0), vec3(0, -r, 0),
      vec3(0, 0,  r), vec3(0, 0, -r)
  };
  std::vector<std::vector<int>> oct_f = {
      {0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4},
      {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}
  };
  add_convex_mesh(store, oct_v, oct_f, false);
}

inline gjk_epa::Geom make_geom(int type, int mesh_id, const HostMeshStore &store,
                               const vec3 &pos, const mat33 &rot, const vec3 &size,
                               float margin) {
  gjk_epa::Geom g{};
  g.pos = pos;
  g.rot = rot;
  g.size = size;
  g.margin = margin;
  g.hfprism = nullptr;
  g.vertadr = -1;
  g.vertnum = -1;
  g.graphadr = -1;
  g.mesh_polynum = -1;
  g.mesh_polyadr = -1;
  g.index = -1;
  if (type == gjk_epa::GEOM_MESH) {
    const auto &m = store.meshes[mesh_id];
    g.vertadr = m.vertadr;
    g.vertnum = m.vertnum;
    g.graphadr = m.graphadr;
    g.mesh_polyadr = m.polyadr;
    g.mesh_polynum = m.polynum;
  }
  return g;
}

// Rotation matrix that maps unit vector `from` to unit vector `to`.
inline mat33 align_axis_mat33(const vec3 &from, const vec3 &to) {
  float c = dot(from, to);
  if (c > 0.999999f) return mat33(1, 0, 0, 0, 1, 0, 0, 0, 1);
  if (c < -0.999999f) {
    vec3 ortho = (fabsf(from[0]) < 0.9f) ? vec3(1.0f, 0.0f, 0.0f) : vec3(0.0f, 1.0f, 0.0f);
    return axis_angle_mat33(wp_normalize(cross(from, ortho)), 3.14159265f);
  }
  vec3 axis = wp_normalize(cross(from, to));
  return axis_angle_mat33(axis, acosf(wp_clamp(c, -1.0f, 1.0f)));
}

}  // namespace scene_detail

inline HostScene generate_scene(int num_pairs, uint64_t seed = 42) {
  using namespace gjk_epa;
  using namespace scene_detail;

  HostScene s;
  s.num_pairs = num_pairs;
  s.tolerance = 1e-6f;
  s.cutoff = 0.05f;

  build_standard_meshes(s.mesh_store);
  s.nmaxpolygon = 8;
  s.nmaxmeshdeg = 8;
  for (const auto &m : s.mesh_store.meshes) {
    s.nmaxpolygon = std::max(s.nmaxpolygon, m.max_poly_verts);
    s.nmaxmeshdeg = std::max(s.nmaxmeshdeg, m.max_vert_deg);
  }

  s.geom1.resize(num_pairs);
  s.geom2.resize(num_pairs);
  s.type1.resize(num_pairs);
  s.type2.resize(num_pairs);

  Rng rng(seed);

  for (int k = 0; k < num_pairs; ++k) {
    int cat = k % 8;
    int t1 = GEOM_BOX, t2 = GEOM_BOX;
    int m1 = 0, m2 = 0;
    vec3 sz1(0.20f, 0.18f, 0.16f);
    vec3 sz2(0.19f, 0.17f, 0.15f);

    switch (cat) {
      case 0: // High-vertex convex mesh vs mesh (hill-climb + deep EPA)
        t1 = GEOM_MESH; m1 = 2; t2 = GEOM_MESH; m2 = 2;
        break;
      case 1: // Dodecahedron vs dodecahedron (pentagonal faces -> _polygon_quad)
        t1 = GEOM_MESH; m1 = 1; t2 = GEOM_MESH; m2 = 1;
        break;
      case 2: // Box vs Box (multicontact face-face / edge-face)
        t1 = GEOM_BOX; t2 = GEOM_BOX;
        sz1 = vec3(rng.uniform(0.15f, 0.30f), rng.uniform(0.15f, 0.30f), rng.uniform(0.15f, 0.30f));
        sz2 = vec3(rng.uniform(0.15f, 0.30f), rng.uniform(0.15f, 0.30f), rng.uniform(0.15f, 0.30f));
        break;
      case 3: // Icosahedron vs Box (mixed discrete multicontact)
        t1 = GEOM_MESH; m1 = 0; t2 = GEOM_BOX;
        sz2 = vec3(rng.uniform(0.16f, 0.28f), rng.uniform(0.16f, 0.28f), rng.uniform(0.16f, 0.28f));
        break;
      case 4: // Octahedron (<10 verts, exhaustive) vs Icosahedron (hill-climb)
        t1 = GEOM_MESH; m1 = 3; t2 = GEOM_MESH; m2 = 0;
        break;
      case 5: // Cylinder vs Ellipsoid (smooth curved shapes -> many EPA iters)
        t1 = GEOM_CYLINDER; t2 = GEOM_ELLIPSOID;
        sz1 = vec3(rng.uniform(0.14f, 0.24f), rng.uniform(0.15f, 0.28f), 0.0f);
        sz2 = vec3(rng.uniform(0.14f, 0.26f), rng.uniform(0.12f, 0.24f), rng.uniform(0.15f, 0.28f));
        break;
      case 6: // Capsule vs Geodesic Mesh (shrink + inflate shallow & deep EPA fallback)
        t1 = GEOM_CAPSULE; t2 = GEOM_MESH; m2 = 2;
        sz1 = vec3(rng.uniform(0.10f, 0.20f), rng.uniform(0.15f, 0.28f), 0.0f);
        break;
      case 7: // Sphere vs Box (shrink + inflate shallow & deep EPA fallback)
        t1 = GEOM_SPHERE; t2 = GEOM_BOX;
        sz1 = vec3(rng.uniform(0.12f, 0.24f), 0.0f, 0.0f);
        sz2 = vec3(rng.uniform(0.15f, 0.28f), rng.uniform(0.15f, 0.28f), rng.uniform(0.15f, 0.28f));
        break;
    }

    vec3 p1(rng.uniform(-2.0f, 2.0f), rng.uniform(-2.0f, 2.0f), rng.uniform(-2.0f, 2.0f));
    mat33 r1 = random_rotation(rng);
    mat33 r2 = random_rotation(rng);

    // Choose separation regime:
    //   0,1: separated beyond cutoff (20%)
    //   2,3: shallow / near-contact within cutoff (20%)
    //   4..7: oblique deep penetration (40%)
    //   8,9: face-aligned penetration for multicontact clipping (20%)
    int regime = (k / 8) % 10;
    vec3 sep_dir = wp_normalize(vec3(rng.uniform(-1.0f, 1.0f),
                                     rng.uniform(-1.0f, 1.0f),
                                     rng.uniform(-1.0f, 1.0f)));
    if (norm_l2(sep_dir) < 0.1f) sep_dir = vec3(0.0f, 0.0f, 1.0f);

    float dist_center = 0.25f;
    if (regime < 2) {
      dist_center = rng.uniform(0.65f, 1.10f);
    } else if (regime < 4) {
      dist_center = rng.uniform(0.36f, 0.48f);
    } else if (regime < 8) {
      dist_center = rng.uniform(0.08f, 0.30f);
    } else {
      // Face-aligned rotation so BOX-BOX and MESH-MESH hit full polygon_clip
      float twist = rng.uniform(0.0f, 6.2831853f);
      r2 = mat33_mul_mat(r1, axis_angle_mat33(vec3(0.0f, 0.0f, 1.0f), twist));
      // Separate slightly along shared local Z axis with small lateral offset
      vec3 z_axis(r1(0, 2), r1(1, 2), r1(2, 2));
      vec3 x_axis(r1(0, 0), r1(1, 0), r1(2, 0));
      vec3 y_axis(r1(0, 1), r1(1, 1), r1(2, 1));
      float lat_x = rng.uniform(-0.08f, 0.08f);
      float lat_y = rng.uniform(-0.08f, 0.08f);
      float dz = rng.uniform(0.18f, 0.28f);
      vec3 p2 = p1 + z_axis * dz + x_axis * lat_x + y_axis * lat_y;
      // Align a real face normal of each mesh with +/-z_axis (boxes already have +/-Z faces).
      if (t1 == GEOM_MESH) {
        vec3 fn1 = s.mesh_store.polynormal[s.mesh_store.meshes[m1].polyadr];
        r1 = mat33_mul_mat(r1, align_axis_mat33(fn1, vec3(0.0f, 0.0f, 1.0f)));
      }
      if (t2 == GEOM_MESH) {
        vec3 fn2 = s.mesh_store.polynormal[s.mesh_store.meshes[m2].polyadr];
        r2 = mat33_mul_mat(r2, align_axis_mat33(fn2, vec3(0.0f, 0.0f, -1.0f)));
      }

      float margin = 0.0f;
      s.geom1[k] = make_geom(t1, m1, s.mesh_store, p1, r1, sz1, margin);
      s.geom2[k] = make_geom(t2, m2, s.mesh_store, p2, r2, sz2, margin);
      s.type1[k] = t1;
      s.type2[k] = t2;
      continue;
    }

    vec3 p2 = p1 + sep_dir * dist_center;
    float margin = (cat >= 5 && (regime % 2 == 1)) ? 0.01f : 0.0f;

    s.geom1[k] = make_geom(t1, m1, s.mesh_store, p1, r1, sz1, margin);
    s.geom2[k] = make_geom(t2, m2, s.mesh_store, p2, r2, sz2, margin);
    s.type1[k] = t1;
    s.type2[k] = t2;
  }

  return s;
}

inline void run_host_reference(const HostScene &s, int gjk_iters, int epa_iters,
                               std::vector<float> &dist_ref,
                               std::vector<int> &ncon_ref,
                               std::vector<vec3> &w1_ref,
                               std::vector<vec3> &w2_ref) {
  using namespace gjk_epa;
  const int n_vert = 5 + epa_iters;
  const int n_face = 6 + 2 * epa_iters + MJ_MAX_EPAHORIZON;
  const int n_horizon = MJ_MAX_EPAHORIZON;
  const int poly_cap = 2 * s.nmaxpolygon;

  std::vector<EpaVert> epa_vert(n_vert);
  std::vector<EpaFace> epa_face(n_face);
  std::vector<int> epa_horizon(n_horizon);

  std::vector<vec3> mc_polygon(poly_cap), mc_clipped(poly_cap);
  std::vector<vec3> mc_pnormal(s.nmaxpolygon);
  std::vector<float> mc_pdist(s.nmaxpolygon);
  std::vector<int> mc_idx1(s.nmaxmeshdeg), mc_idx2(s.nmaxmeshdeg);
  std::vector<vec3> mc_n1(s.nmaxmeshdeg), mc_n2(s.nmaxmeshdeg), mc_endvert(s.nmaxmeshdeg);
  std::vector<vec3> mc_face1(s.nmaxpolygon), mc_face2(s.nmaxpolygon);

  MeshData mesh{
      s.mesh_store.vert.data(),
      s.mesh_store.graph.data(),
      s.mesh_store.polynormal.data(),
      s.mesh_store.polyvertadr.data(),
      s.mesh_store.polyvertnum.data(),
      s.mesh_store.polyvert.data(),
      s.mesh_store.polymapadr.data(),
      s.mesh_store.polymapnum.data(),
      s.mesh_store.polymap.data()
  };

  dist_ref.resize(s.num_pairs);
  ncon_ref.resize(s.num_pairs);
  w1_ref.assign(s.num_pairs * 4, vec3(0.0f));
  w2_ref.assign(s.num_pairs * 4, vec3(0.0f));

  for (int tid = 0; tid < s.num_pairs; ++tid) {
    Geom g1 = s.geom1[tid];
    Geom g2 = s.geom2[tid];
    int t1 = s.type1[tid];
    int t2 = s.type2[tid];

    CCDResult res = ccd(s.tolerance, s.cutoff, gjk_iters, epa_iters,
                        g1, g2, t1, t2, g1.pos, g2.pos,
                        epa_vert.data(), epa_face.data(), n_face,
                        epa_horizon.data(), n_horizon, mesh);

    int ncon = res.ncontact;
    w1_ref[tid * 4] = res.x1;
    w2_ref[tid * 4] = res.x2;

    if (res.epa_face_idx > -1) {
      MultiContactResult mc = multicontact(
          mc_polygon.data(), mc_clipped.data(), poly_cap,
          mc_pnormal.data(), mc_pdist.data(),
          mc_idx1.data(), mc_idx2.data(), mc_n1.data(), mc_n2.data(),
          mc_endvert.data(), mc_face1.data(), mc_face2.data(),
          epa_vert.data(), epa_face[res.epa_face_idx].verts,
          res.x1, res.x2, g1, g2, t1, t2, mesh);
      ncon = mc.ncontact;
      for (int c = 0; c < ncon; ++c) {
        w1_ref[tid * 4 + c] = mc.witness1[c];
        w2_ref[tid * 4 + c] = mc.witness2[c];
      }
    }

    dist_ref[tid] = res.dist;
    ncon_ref[tid] = ncon;
  }
}

// Signed distance from a point to the surface of a geom, negative inside.
// It is computed from the shape alone, independently of GJK and EPA.
inline float surface_distance(const HostScene &s, const gjk_epa::Geom &g,
                              int type, const vec3 &p) {
  using namespace gjk_epa;
  vec3 q = mat33_tmul(g.rot, p - g.pos);
  float dist = 0.0f;
  if (type == GEOM_SPHERE) {
    dist = norm_l2(q) - g.size[0];
  } else if (type == GEOM_CAPSULE) {
    q[2] -= wp_clamp(q[2], -g.size[1], g.size[1]);
    dist = norm_l2(q) - g.size[0];
  } else if (type == GEOM_CYLINDER) {
    float a = hypotf(q[0], q[1]) - g.size[0];
    float b = fabsf(q[2]) - g.size[1];
    dist = std::min(std::max(a, b), 0.0f) + hypotf(std::max(a, 0.0f), std::max(b, 0.0f));
  } else if (type == GEOM_ELLIPSOID) {
    // first-order approximation, accurate near the surface
    vec3 a(q[0] / g.size[0], q[1] / g.size[1], q[2] / g.size[2]);
    vec3 b(a[0] / g.size[0], a[1] / g.size[1], a[2] / g.size[2]);
    dist = norm_l2(a) * (norm_l2(a) - 1.0f) / norm_l2(b);
  } else if (type == GEOM_BOX) {
    vec3 a(fabsf(q[0]) - g.size[0], fabsf(q[1]) - g.size[1], fabsf(q[2]) - g.size[2]);
    vec3 b(std::max(a[0], 0.0f), std::max(a[1], 0.0f), std::max(a[2], 0.0f));
    dist = std::min(std::max(a[0], std::max(a[1], a[2])), 0.0f) + norm_l2(b);
  } else if (type == GEOM_MESH) {
    dist = -1e30f;
    for (int i = g.mesh_polyadr; i < g.mesh_polyadr + g.mesh_polynum; ++i) {
      int v = s.mesh_store.polyvert[s.mesh_store.polyvertadr[i]];
      dist = std::max(dist, dot(s.mesh_store.polynormal[i],
                                q - s.mesh_store.vert[g.vertadr + v]));
    }
  }
  return dist - 0.5f * g.margin;
}

// Test the exponent as a compiler may assume that there is no NaN.
inline bool is_finite(float x) {
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// Largest distance from a contact in the first set to the closest contact in
// the second set.
inline float contact_distance(const vec3 *a1, const vec3 *a2,
                              const vec3 *b1, const vec3 *b2, int n) {
  float largest = 0.0f;
  for (int i = 0; i < n; ++i) {
    float closest = 1e30f;
    for (int j = 0; j < n; ++j)
      closest = std::min(closest, std::max(norm_l2(a1[i] - b1[j]), norm_l2(a2[i] - b2[j])));
    largest = std::max(largest, closest);
  }
  return largest;
}

inline bool verify_results(const HostScene &scene, int gjk_iters, int epa_iters,
                           const std::vector<float> &h_dist,
                           const std::vector<int> &h_ncon,
                           const std::vector<vec3> &h_w1,
                           const std::vector<vec3> &h_w2) {
  std::vector<float> ref_dist;
  std::vector<int> ref_ncon;
  std::vector<vec3> ref_w1, ref_w2;
  run_host_reference(scene, gjk_iters, epa_iters, ref_dist, ref_ncon, ref_w1, ref_w2);

  int num_pairs = scene.num_pairs;
  int dist_mismatch = 0;
  int ncon_mismatch = 0;
  int witness_mismatch = 0;
  int position_mismatch = 0;
  int surface_mismatch = 0;
  float max_dist_err = 0.0f;
  float max_witness_err = 0.0f;
  for (int i = 0; i < num_pairs; ++i) {
    if (!is_finite(h_dist[i])) {
      dist_mismatch++;
      continue;
    }
    bool gpu_inf = (h_dist[i] >= 1e29f);
    bool cpu_inf = (ref_dist[i] >= 1e29f);
    if (gpu_inf != cpu_inf) {
      dist_mismatch++;
      continue;
    }
    if (!gpu_inf) {
      float err = fabsf(h_dist[i] - ref_dist[i]);
      if (err > max_dist_err) max_dist_err = err;
      if (err > 1e-3f) dist_mismatch++;
    }
    if (h_ncon[i] != ref_ncon[i]) {
      ncon_mismatch++;
    } else if (!gpu_inf && h_ncon[i] > 0) {
      const int n = h_ncon[i];
      const vec3 *w1 = &h_w1[i * 4], *w2 = &h_w2[i * 4];
      bool finite = true;
      for (int c = 0; c < n; ++c)
        for (int k = 0; k < 3; ++k)
          finite = finite && is_finite(w1[c][k]) && is_finite(w2[c][k]);
      if (!finite) {
        witness_mismatch++;
        position_mismatch++;
        surface_mismatch++;
        continue;
      }
      float werr = 0.0f, serr = 0.0f;
      for (int c = 0; c < n; ++c) {
        // the witnesses are separated by the distance
        werr = std::max(werr, fabsf(norm_l2(w1[c] - w2[c]) - fabsf(h_dist[i])));
        // Each clipped contact has a witness on either geom. A single contact is
        // not tested as it is approximate when EPA runs out of iterations.
        if (n > 1) {
          serr = std::max(serr, fabsf(surface_distance(scene, scene.geom1[i], scene.type1[i], w1[c])));
          serr = std::max(serr, fabsf(surface_distance(scene, scene.geom2[i], scene.type2[i], w2[c])));
        }
      }
      max_witness_err = std::max(max_witness_err, werr);
      if (werr > 1e-3f) witness_mismatch++;
      if (serr > 1e-3f) surface_mismatch++;
      // the contacts may be in a different order
      const vec3 *r1 = &ref_w1[i * 4], *r2 = &ref_w2[i * 4];
      float perr = std::max(contact_distance(w1, w2, r1, r2, n),
                            contact_distance(r1, r2, w1, w2, n));
      if (perr > 1e-2f) position_mismatch++;
    }
  }

  // Rounding may select another feature of nearly parallel or curved surfaces,
  // so a few pairs are allowed to differ from the reference.
  bool ok = (dist_mismatch <= num_pairs / 500) &&
            (ncon_mismatch <= num_pairs / 200) &&
            (witness_mismatch <= num_pairs / 200) &&
            (position_mismatch <= num_pairs / 200) &&
            (surface_mismatch <= num_pairs / 1000);
  printf("Verification: max_dist_err=%.6e, dist_mismatch=%d, ncon_mismatch=%d, "
         "max_witness_err=%.6e, witness_mismatch=%d, position_mismatch=%d, "
         "surface_mismatch=%d -> %s\n",
         max_dist_err, dist_mismatch, ncon_mismatch,
         max_witness_err, witness_mismatch, position_mismatch,
         surface_mismatch, ok ? "PASS" : "FAIL");
  return ok;
}

inline void print_contact_stats(int num_pairs,
                                const std::vector<float> &h_dist,
                                const std::vector<int> &h_ncon) {
  int n_early = 0, n_sep = 0, n_pen = 0, n_multi = 0, n_quad = 0;
  for (int i = 0; i < num_pairs; ++i) {
    if (h_dist[i] >= 1e29f) n_early++;
    else if (h_dist[i] > 0.0f) n_sep++;
    else n_pen++;
    if (h_ncon[i] > 1) n_multi++;
    if (h_ncon[i] == 4) n_quad++;
  }
  printf("Contacts: early-out=%d, separated=%d, penetrating=%d, multicontact(>1)=%d, 4-pt=%d\n",
         n_early, n_sep, n_pen, n_multi, n_quad);
}

#endif // GJK_SCENE_H
