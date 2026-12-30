// Ported from MuJoCo Warp (mujoco_warp/_src/collision_gjk.py)
// Original copyright 2025 The Newton Developers, Apache License 2.0.
//
// Complete convex collision detection pipeline:
//   - support() for SPHERE, CAPSULE, ELLIPSOID, CYLINDER, BOX, MESH (exhaustive
//     and hill-climb adjacency graph), and HFIELD prism
//   - gjk() with Johnson/signed-volume distance subalgorithm (S1D, S2D, S3D)
//   - polytope2 / polytope3 / polytope4 initial EPA polytope construction
//   - epa() Expanding Polytope Algorithm with 10-bit packed faces and horizon
//   - inflate() sphere/capsule margin inflation
//   - multicontact() feature extraction, normal alignment, Sutherland-Hodgman
//     polygon clipping, and maximum-area quad pruning (polygon_quad)
//   - Split ccd_gjk_phase() / ccd_epa_phase() / multicontact() for low register
//     pressure and warp compaction, plus combined ccd() for host reference.

#ifndef GJK_EPA_H
#define GJK_EPA_H

#include "math_types.h"

#ifdef _OPENMP
#pragma omp declare target
#endif

namespace gjk_epa {

enum GeomType : int {
  GEOM_PLANE = 0,
  GEOM_HFIELD = 1,
  GEOM_SPHERE = 2,
  GEOM_CAPSULE = 3,
  GEOM_ELLIPSOID = 4,
  GEOM_CYLINDER = 5,
  GEOM_BOX = 6,
  GEOM_MESH = 7,
  GEOM_SDF = 8,
  GEOM_FLEX = 9
};

static constexpr int MJ_MAX_EPAHORIZON = 24;

static constexpr float FLOAT_MIN = -1e30f;
static constexpr float FLOAT_MAX = 1e30f;
static constexpr float MINVAL = 1e-15f;
static constexpr float MIN_DIST = 1e-10f;

// math.cos(0.0016), math.sin(0.0016)
static constexpr float FACE_TOL = 0.9999987200002731f;
static constexpr float EDGE_TOL = 0.0015999993173334207f;
static constexpr float EPA_WITNESS_TOL = 1e-3f;
static constexpr float INTERSECT_TOL = 0.0000003f;

static constexpr uint32_t FACE_INVALID_BIT = 0x40000000u;

struct MeshData {
  const vec3 *__restrict__ vert;
  const int *__restrict__ graph;
  const vec3 *__restrict__ polynormal;
  const int *__restrict__ polyvertadr;
  const int *__restrict__ polyvertnum;
  const int *__restrict__ polyvert;
  const int *__restrict__ polymapadr;
  const int *__restrict__ polymapnum;
  const int *__restrict__ polymap;
};

struct Geom {
  vec3 pos;
  mat33 rot;
  vec3 size;
  float margin;
  const mat63 *hfprism;
  int vertadr;
  int vertnum;
  int graphadr;
  int mesh_polynum;
  int mesh_polyadr;
  int index;
};

// Packed EPA vertex pair (32 bytes, 16-byte aligned).
struct alignas(16) EpaVert {
  vec3 p1;
  int idx1;
  vec3 p2;
  int idx2;
};

// Packed EPA face (20 bytes): puts pr, norm2, and packed vertex indices
// in the same cache line for linear EPA face scans.
struct EpaFace {
  vec3 pr;
  float norm2;
  int verts;
};

struct GJKResult {
  float dist;
  vec3 x1;
  vec3 x2;
  int dim;
  mat43 simplex;
  mat43 simplex1;
  mat43 simplex2;
  vec4i simplex_index1;
  vec4i simplex_index2;

  HD GJKResult() : dist(0.0f), dim(0) {}
};

struct Polytope {
  int status;
  EpaVert *vert;
  int nvert;

  EpaFace *face;
  int nface;
  int face_cap;

  int *horizon;
  int nhorizon;
  int horizon_cap;

  HD Polytope() : status(0), vert(nullptr), nvert(0),
                  face(nullptr), nface(0), face_cap(0),
                  horizon(nullptr), nhorizon(0), horizon_cap(0) {}
};

struct SupportPoint {
  vec3 point;
  int cached_index;
  int vertex_index;

  HD SupportPoint() : point(0.0f), cached_index(-1), vertex_index(-1) {}
};

struct CCDResult {
  float dist;
  int ncontact;
  vec3 x1;
  vec3 x2;
  int epa_face_idx;
};

struct MultiContactResult {
  int ncontact;
  mat43 witness1;
  mat43 witness2;
};

HD bool discrete_geoms(int g1, int g2) {
  return (g1 == GEOM_MESH || g1 == GEOM_BOX || g1 == GEOM_HFIELD) &&
         (g2 == GEOM_MESH || g2 == GEOM_BOX || g2 == GEOM_HFIELD);
}

HD SupportPoint support(const Geom &geom, int geomtype, const vec3 &dir, const MeshData &mesh) {
  SupportPoint sp;
  if (geomtype == GEOM_SPHERE) {
    sp.point = geom.pos + (geom.size[0] + 0.5f * geom.margin) * dir;
    return sp;
  }

  vec3 local_dir = mat33_tmul(geom.rot, dir);
  if (geomtype == GEOM_BOX) {
    vec3 tmp = wp_sign(local_dir);
    vec3 res = cw_mul(tmp, geom.size);
    sp.point = mat33_mul(geom.rot, res) + geom.pos;
    sp.vertex_index = (tmp[0] > 0.0f ? 1 : 0) +
                      (tmp[1] > 0.0f ? 2 : 0) +
                      (tmp[2] > 0.0f ? 4 : 0);
  } else if (geomtype == GEOM_CAPSULE) {
    vec3 res = local_dir * geom.size[0];
    res[2] += wp_sign(local_dir[2]) * geom.size[1];
    sp.point = mat33_mul(geom.rot, res) + geom.pos;
  } else if (geomtype == GEOM_ELLIPSOID) {
    vec3 res = cw_mul(local_dir, geom.size);
    res = wp_normalize(res);
    res = cw_mul(res, geom.size);
    sp.point = mat33_mul(geom.rot, res) + geom.pos;
  } else if (geomtype == GEOM_CYLINDER) {
    vec3 res(0.0f, 0.0f, 0.0f);
    float d = sqrtf(local_dir[0] * local_dir[0] + local_dir[1] * local_dir[1]);
    if (d > MINVAL) {
      float scl = geom.size[0] / d;
      res[0] = local_dir[0] * scl;
      res[1] = local_dir[1] * scl;
    }
    res[2] = wp_sign(local_dir[2]) * geom.size[1];
    sp.point = mat33_mul(geom.rot, res) + geom.pos;
  } else if (geomtype == GEOM_MESH) {
    float max_dist = FLOAT_MIN;
    if (geom.graphadr == -1 || geom.vertnum < 10) {
      if (geom.index > -1) {
        sp.cached_index = geom.index;
        max_dist = dot(mesh.vert[geom.index], local_dir);
        sp.point = mesh.vert[geom.index];
      }
      for (int i = 0; i < geom.vertnum; ++i) {
        vec3 vert = mesh.vert[geom.vertadr + i];
        float dist = dot(vert, local_dir);
        if (dist > max_dist) {
          max_dist = dist;
          sp.point = vert;
          sp.cached_index = geom.vertadr + i;
        }
      }
      sp.vertex_index = sp.cached_index - geom.vertadr;
    } else {
      int numvert = mesh.graph[geom.graphadr];
      int vert_edgeadr = geom.graphadr + 2;
      int vert_globalid = geom.graphadr + 2 + numvert;
      int edge_localid = geom.graphadr + 2 + 2 * numvert;
      int prev = -1;
      int imax = (geom.index > -1) ? geom.index : 0;

      while (imax != prev) {
        prev = imax;
        int i = mesh.graph[vert_edgeadr + imax];
        int subidx = mesh.graph[edge_localid + i];
        while (subidx >= 0) {
          int idx = mesh.graph[vert_globalid + subidx];
          float dist = dot(local_dir, mesh.vert[geom.vertadr + idx]);
          if (dist > max_dist) {
            imax = subidx;
            max_dist = dist;
          }
          i += 1;
          subidx = mesh.graph[edge_localid + i];
        }
      }

      sp.cached_index = imax;
      sp.vertex_index = mesh.graph[vert_globalid + imax];
      sp.point = mesh.vert[geom.vertadr + sp.vertex_index];
    }
    sp.point = mat33_mul(geom.rot, sp.point) + geom.pos;
  } else if (geomtype == GEOM_HFIELD && geom.hfprism != nullptr) {
    float max_dist = FLOAT_MIN;
    sp.vertex_index = (dir[2] < 0.0f) ? -2 : -3;
    const mat63 &prism = *geom.hfprism;
    for (int i = 0; i < 6; ++i) {
      vec3 vert = prism[i];
      float dist = dot(vert, dir);
      if (dist > max_dist) {
        max_dist = dist;
        sp.point = vert;
      }
    }
  }

  if (geom.margin > 0.0f) {
    sp.point += dir * (0.5f * geom.margin);
  }
  return sp;
}

HD float det3(const vec3 &v1, const vec3 &v2, const vec3 &v3) {
  return dot(v1, cross(v2, v3));
}

HD int same_sign(float a, float b) {
  if (a > 0.0f && b > 0.0f) return 1;
  if (a < 0.0f && b < 0.0f) return -1;
  return 0;
}

HD vec3 project_origin_line(const vec3 &v1, const vec3 &v2) {
  vec3 diff = v2 - v1;
  float scl = -(dot(v2, diff) / dot(diff, diff));
  return v2 + scl * diff;
}

HD int project_origin_plane(const vec3 &v1, const vec3 &v2, const vec3 &v3, vec3 &out) {
  vec3 diff21 = v2 - v1;
  vec3 diff31 = v3 - v1;
  vec3 diff32 = v3 - v2;

  vec3 n = cross(diff32, diff21);
  float nv = dot(n, v2);
  float nn = dot(n, n);
  if (nn == 0.0f) {
    out = vec3(0.0f);
    return 1;
  }
  if (nv != 0.0f && nn > MINVAL) {
    out = (nv / nn) * n;
    return 0;
  }

  n = cross(diff21, diff31);
  nv = dot(n, v1);
  nn = dot(n, n);
  if (nn == 0.0f) {
    out = vec3(0.0f);
    return 1;
  }
  if (nv != 0.0f && nn > MINVAL) {
    out = (nv / nn) * n;
    return 0;
  }

  n = cross(diff31, diff32);
  nv = dot(n, v3);
  nn = dot(n, n);
  if (nn == 0.0f) {
    out = vec3(0.0f);
    return 1;
  }
  out = (nv / nn) * n;
  return 0;
}

HD float attach_face_pts(Polytope &pt, int idx, int v1, int v2, int v3,
                         const vec3 &p1, const vec3 &p2, const vec3 &p3) {
  if (pt.nface == pt.face_cap) {
    return 0.0f;
  }

  vec3 r;
  int ret = project_origin_plane(p3, p2, p1, r);
  if (ret) {
    return 0.0f;
  }

  float n2 = dot(r, r);
  EpaFace f;
  f.pr = r;
  f.norm2 = n2;
  f.verts = v1 + (v2 << 10) + (v3 << 20);
  pt.face[idx] = f;
  return n2;
}

HD float attach_face(Polytope &pt, int idx, int v1, int v2, int v3) {
  vec3 p1 = pt.vert[v1].p1 - pt.vert[v1].p2;
  vec3 p2 = pt.vert[v2].p1 - pt.vert[v2].p2;
  vec3 p3 = pt.vert[v3].p1 - pt.vert[v3].p2;
  return attach_face_pts(pt, idx, v1, v2, v3, p1, p2, p3);
}

HD void epa_support(Polytope &pt, int idx, const Geom &geom1, const Geom &geom2,
                    int geom1_type, int geom2_type, const vec3 &dir,
                    const MeshData &mesh, int &index1, int &index2) {
  SupportPoint sp1 = support(geom1, geom1_type, dir, mesh);
  SupportPoint sp2 = support(geom2, geom2_type, -dir, mesh);
  EpaVert ev;
  ev.p1 = sp1.point;
  ev.idx1 = sp1.vertex_index;
  ev.p2 = sp2.point;
  ev.idx2 = sp2.vertex_index;
  pt.vert[idx] = ev;
  index1 = sp1.cached_index;
  index2 = sp2.cached_index;
}

HD vec3 linear_combine(int n, const vec4 &coefs, const mat43 &mat) {
  if (n == 1) return coefs[0] * mat[0];
  if (n == 2) return coefs[0] * mat[0] + coefs[1] * mat[1];
  if (n == 3) return coefs[0] * mat[0] + coefs[1] * mat[1] + coefs[2] * mat[2];
  return coefs[0] * mat[0] + coefs[1] * mat[1] + coefs[2] * mat[2] + coefs[3] * mat[3];
}

HD bool almost_equal(const vec3 &v1, const vec3 &v2) {
  return fabsf(v1[0] - v2[0]) < MINVAL &&
         fabsf(v1[1] - v2[1]) < MINVAL &&
         fabsf(v1[2] - v2[2]) < MINVAL;
}

HD vec2 S1D(const vec3 &s1, const vec3 &s2) {
  vec3 p_o = project_origin_line(s1, s2);
  float mu_max = 0.0f;
  int index = 0;
  for (int i = 0; i < 3; ++i) {
    float mu = s1[i] - s2[i];
    if (fabsf(mu) >= fabsf(mu_max)) {
      mu_max = mu;
      index = i;
    }
  }

  float C1 = p_o[index] - s2[index];
  float C2 = s1[index] - p_o[index];
  if (same_sign(mu_max, C1) && same_sign(mu_max, C2)) {
    return vec2(C1 / mu_max, C2 / mu_max);
  }
  return vec2(0.0f, 1.0f);
}

HD vec3 S2D(const vec3 &s1, const vec3 &s2, const vec3 &s3) {
  vec3 p_o;
  int ret = project_origin_plane(s1, s2, s3, p_o);
  if (ret) {
    vec2 v = S1D(s1, s2);
    return vec3(v[0], v[1], 0.0f);
  }

  float M_14 = s2[1] * s3[2] - s2[2] * s3[1] - s1[1] * s3[2] + s1[2] * s3[1] + s1[1] * s2[2] - s1[2] * s2[1];
  float M_24 = s2[0] * s3[2] - s2[2] * s3[0] - s1[0] * s3[2] + s1[2] * s3[0] + s1[0] * s2[2] - s1[2] * s2[0];
  float M_34 = s2[0] * s3[1] - s2[1] * s3[0] - s1[0] * s3[1] + s1[1] * s3[0] + s1[0] * s2[1] - s1[1] * s2[0];

  float M_max = 0.0f;
  vec2 s1_2D(0.0f), s2_2D(0.0f), s3_2D(0.0f), p_o_2D(0.0f);

  float mu1 = fabsf(M_14);
  float mu2 = fabsf(M_24);
  float mu3 = fabsf(M_34);

  if (mu1 >= mu2 && mu1 >= mu3) {
    M_max = M_14;
    s1_2D = vec2(s1[1], s1[2]);
    s2_2D = vec2(s2[1], s2[2]);
    s3_2D = vec2(s3[1], s3[2]);
    p_o_2D = vec2(p_o[1], p_o[2]);
  } else if (mu2 >= mu3) {
    M_max = M_24;
    s1_2D = vec2(s1[0], s1[2]);
    s2_2D = vec2(s2[0], s2[2]);
    s3_2D = vec2(s3[0], s3[2]);
    p_o_2D = vec2(p_o[0], p_o[2]);
  } else {
    M_max = M_34;
    s1_2D = vec2(s1[0], s1[1]);
    s2_2D = vec2(s2[0], s2[1]);
    s3_2D = vec2(s3[0], s3[1]);
    p_o_2D = vec2(p_o[0], p_o[1]);
  }

  float C31 = p_o_2D[0] * s2_2D[1] + p_o_2D[1] * s3_2D[0] + s2_2D[0] * s3_2D[1]
            - p_o_2D[0] * s3_2D[1] - p_o_2D[1] * s2_2D[0] - s3_2D[0] * s2_2D[1];

  float C32 = p_o_2D[0] * s3_2D[1] + p_o_2D[1] * s1_2D[0] + s3_2D[0] * s1_2D[1]
            - p_o_2D[0] * s1_2D[1] - p_o_2D[1] * s3_2D[0] - s1_2D[0] * s3_2D[1];

  float C33 = p_o_2D[0] * s1_2D[1] + p_o_2D[1] * s2_2D[0] + s1_2D[0] * s2_2D[1]
            - p_o_2D[0] * s2_2D[1] - p_o_2D[1] * s1_2D[0] - s2_2D[0] * s1_2D[1];

  int comp1 = same_sign(M_max, C31);
  int comp2 = same_sign(M_max, C32);
  int comp3 = same_sign(M_max, C33);

  if (comp1 && comp2 && comp3) {
    return vec3(C31 / M_max, C32 / M_max, C33 / M_max);
  }

  float dmin = FLOAT_MAX;
  vec3 coordinates(0.0f, 0.0f, 0.0f);

  if (!comp1) {
    vec2 subcoord = S1D(s2, s3);
    vec3 x = subcoord[0] * s2 + subcoord[1] * s3;
    float d = dot(x, x);
    coordinates = vec3(0.0f, subcoord[0], subcoord[1]);
    dmin = d;
  }

  if (!comp2) {
    vec2 subcoord = S1D(s1, s3);
    vec3 x = subcoord[0] * s1 + subcoord[1] * s3;
    float d = dot(x, x);
    if (d < dmin) {
      coordinates = vec3(subcoord[0], 0.0f, subcoord[1]);
      dmin = d;
    }
  }

  if (!comp3) {
    vec2 subcoord = S1D(s1, s2);
    vec3 x = subcoord[0] * s1 + subcoord[1] * s2;
    float d = dot(x, x);
    if (d < dmin) {
      coordinates = vec3(subcoord[0], subcoord[1], 0.0f);
    }
  }
  return coordinates;
}

HD vec4 S3D(const vec3 &s1, const vec3 &s2, const vec3 &s3, const vec3 &s4) {
  float C41 = -det3(s2, s3, s4);
  float C42 = det3(s1, s3, s4);
  float C43 = -det3(s1, s2, s4);
  float C44 = det3(s1, s2, s3);

  float m_det = C41 + C42 + C43 + C44;

  int comp1 = same_sign(m_det, C41);
  int comp2 = same_sign(m_det, C42);
  int comp3 = same_sign(m_det, C43);
  int comp4 = same_sign(m_det, C44);

  if (comp1 && comp2 && comp3 && comp4) {
    return vec4(C41 / m_det, C42 / m_det, C43 / m_det, C44 / m_det);
  }

  vec4 coordinates(0.0f, 0.0f, 0.0f, 0.0f);
  float dmin = FLOAT_MAX;

  if (!comp1) {
    vec3 subcoord = S2D(s2, s3, s4);
    vec3 x = subcoord[0] * s2 + subcoord[1] * s3 + subcoord[2] * s4;
    float d = dot(x, x);
    coordinates = vec4(0.0f, subcoord[0], subcoord[1], subcoord[2]);
    dmin = d;
  }

  if (!comp2) {
    vec3 subcoord = S2D(s1, s3, s4);
    vec3 x = subcoord[0] * s1 + subcoord[1] * s3 + subcoord[2] * s4;
    float d = dot(x, x);
    if (d < dmin) {
      coordinates = vec4(subcoord[0], 0.0f, subcoord[1], subcoord[2]);
      dmin = d;
    }
  }

  if (!comp3) {
    vec3 subcoord = S2D(s1, s2, s4);
    vec3 x = subcoord[0] * s1 + subcoord[1] * s2 + subcoord[2] * s4;
    float d = dot(x, x);
    if (d < dmin) {
      coordinates = vec4(subcoord[0], subcoord[1], 0.0f, subcoord[2]);
      dmin = d;
    }
  }

  if (!comp4) {
    vec3 subcoord = S2D(s1, s2, s3);
    vec3 x = subcoord[0] * s1 + subcoord[1] * s2 + subcoord[2] * s3;
    float d = dot(x, x);
    if (d < dmin) {
      coordinates = vec4(subcoord[0], subcoord[1], subcoord[2], 0.0f);
    }
  }
  return coordinates;
}

HD vec4 subdistance(int n, const mat43 &simplex) {
  if (n == 4) return S3D(simplex[0], simplex[1], simplex[2], simplex[3]);
  if (n == 3) {
    vec3 c = S2D(simplex[0], simplex[1], simplex[2]);
    return vec4(c[0], c[1], c[2], 0.0f);
  }
  if (n == 2) {
    vec2 c = S1D(simplex[0], simplex[1]);
    return vec4(c[0], c[1], 0.0f, 0.0f);
  }
  return vec4(1.0f, 0.0f, 0.0f, 0.0f);
}

HD GJKResult gjk(float tolerance, int gjk_iterations, Geom geom1, Geom geom2,
                 const vec3 &x1_0, const vec3 &x2_0,
                 int geomtype1, int geomtype2,
                 float cutoff, bool is_discrete, const MeshData &mesh) {
  float cutoff2 = cutoff * cutoff;
  mat43 simplex;
  mat43 simplex1;
  mat43 simplex2;
  vec4i simplex_index1;
  vec4i simplex_index2;
  int n = 0;
  vec4 coordinates;
  float tol2 = tolerance * tolerance;
  float epsilon = is_discrete ? 0.0f : 0.5f * tol2;

  vec3 x_k = x1_0 - x2_0;
  float xnorm_old = FLOAT_MAX;

  for (int iter = 0; iter < gjk_iterations; ++iter) {
    float xnorm = dot(x_k, x_k);
    if (xnorm < tol2 || fabsf(xnorm_old - xnorm) < tol2) {
      break;
    }
    xnorm_old = xnorm;
    vec3 dir_neg = x_k / sqrtf(xnorm);

    SupportPoint sp = support(geom1, geomtype1, -dir_neg, mesh);
    simplex1[n] = sp.point;
    geom1.index = sp.cached_index;
    simplex_index1[n] = sp.vertex_index;

    sp = support(geom2, geomtype2, dir_neg, mesh);
    simplex2[n] = sp.point;
    geom2.index = sp.cached_index;
    simplex_index2[n] = sp.vertex_index;

    simplex[n] = simplex1[n] - simplex2[n];

    if (cutoff == 0.0f) {
      if (dot(x_k, simplex[n]) > 0.0f) {
        GJKResult result;
        result.dim = 0;
        result.dist = FLOAT_MAX;
        return result;
      }
    } else if (cutoff < FLOAT_MAX) {
      float vs = dot(x_k, simplex[n]);
      if (vs > 0.0f && (vs * vs / xnorm) >= cutoff2) {
        GJKResult result;
        result.dim = 0;
        result.dist = FLOAT_MAX;
        return result;
      }
    }

    if (dot(x_k, x_k - simplex[n]) < epsilon) {
      break;
    }

    coordinates = subdistance(n + 1, simplex);

    n = 0;
    for (int i = 0; i < 4; ++i) {
      if (coordinates[i] == 0.0f) continue;
      simplex[n] = simplex[i];
      simplex1[n] = simplex1[i];
      simplex2[n] = simplex2[i];
      simplex_index1[n] = simplex_index1[i];
      simplex_index2[n] = simplex_index2[i];
      coordinates[n] = coordinates[i];
      n += 1;
    }

    if (n < 1) {
      break;
    }

    vec3 x_next = linear_combine(n, coordinates, simplex);
    if (almost_equal(x_next, x_k)) {
      break;
    }
    x_k = x_next;

    if (n == 4) {
      break;
    }
  }

  GJKResult result;
  result.x1 = (n == 0) ? x1_0 : linear_combine(n, coordinates, simplex1);
  result.x2 = (n == 0) ? x2_0 : linear_combine(n, coordinates, simplex2);
  result.dist = norm_l2(x_k);
  result.dim = n;
  result.simplex1 = simplex1;
  result.simplex2 = simplex2;
  result.simplex_index1 = simplex_index1;
  result.simplex_index2 = simplex_index2;
  result.simplex = simplex;
  return result;
}

HD bool same_side(const vec3 &p0, const vec3 &p1, const vec3 &p2, const vec3 &p3) {
  vec3 n = cross(p1 - p0, p2 - p0);
  float dot1 = dot(n, p3 - p0);
  float dot2 = dot(n, -p0);
  return (dot1 > 0.0f && dot2 > 0.0f) || (dot1 < 0.0f && dot2 < 0.0f);
}

HD bool test_tetra(const vec3 &p0, const vec3 &p1, const vec3 &p2, const vec3 &p3) {
  return same_side(p0, p1, p2, p3) &&
         same_side(p1, p2, p3, p0) &&
         same_side(p2, p3, p0, p1) &&
         same_side(p3, p0, p1, p2);
}

HD vec3 tri_affine_coord(const vec3 &v1, const vec3 &v2, const vec3 &v3, const vec3 &p) {
  float M_14 = v2[1] * v3[2] - v2[2] * v3[1] - v1[1] * v3[2] + v1[2] * v3[1] + v1[1] * v2[2] - v1[2] * v2[1];
  float M_24 = v2[0] * v3[2] - v2[2] * v3[0] - v1[0] * v3[2] + v1[2] * v3[0] + v1[0] * v2[2] - v1[2] * v2[0];
  float M_34 = v2[0] * v3[1] - v2[1] * v3[0] - v1[0] * v3[1] + v1[1] * v3[0] + v1[0] * v2[1] - v1[1] * v2[0];

  float M_max = 0.0f;
  int x = 0, y = 0;

  float mu1 = fabsf(M_14);
  float mu2 = fabsf(M_24);
  float mu3 = fabsf(M_34);

  if (mu1 >= mu2 && mu1 >= mu3) {
    M_max = M_14;
    x = 1;
    y = 2;
  } else if (mu2 >= mu3) {
    M_max = M_24;
    x = 0;
    y = 2;
  } else {
    M_max = M_34;
    x = 0;
    y = 1;
  }

  if (fabsf(M_max) < MINVAL) {
    return vec3(1.0f, 0.0f, 0.0f);
  }

  float C31 = p[x] * v2[y] + p[y] * v3[x] + v2[x] * v3[y] - p[x] * v3[y] - p[y] * v2[x] - v3[x] * v2[y];
  float C32 = p[x] * v3[y] + p[y] * v1[x] + v3[x] * v1[y] - p[x] * v1[y] - p[y] * v3[x] - v1[x] * v3[y];
  float C33 = p[x] * v1[y] + p[y] * v2[x] + v1[x] * v2[y] - p[x] * v2[y] - p[y] * v1[x] - v2[x] * v1[y];

  return vec3(C31 / M_max, C32 / M_max, C33 / M_max);
}

HD bool tri_point_intersect(const vec3 &v1, const vec3 &v2, const vec3 &v3, const vec3 &p) {
  vec3 c = tri_affine_coord(v1, v2, v3, p);
  float l1 = c[0], l2 = c[1], l3 = c[2];
  if (l1 < 0.0f || l2 < 0.0f || l3 < 0.0f) return false;
  vec3 pr(v1[0] * l1 + v2[0] * l2 + v3[0] * l3,
          v1[1] * l1 + v2[1] * l2 + v3[1] * l3,
          v1[2] * l1 + v2[2] * l2 + v3[2] * l3);
  return norm_l2(pr - p) < MINVAL;
}

HD GJKResult replace_simplex3(const Polytope &pt, int v1, int v2, int v3) {
  GJKResult result;
  result.simplex1[0] = pt.vert[v1].p1;
  result.simplex1[1] = pt.vert[v2].p1;
  result.simplex1[2] = pt.vert[v3].p1;

  result.simplex2[0] = pt.vert[v1].p2;
  result.simplex2[1] = pt.vert[v2].p2;
  result.simplex2[2] = pt.vert[v3].p2;

  result.simplex[0] = result.simplex1[0] - result.simplex2[0];
  result.simplex[1] = result.simplex1[1] - result.simplex2[1];
  result.simplex[2] = result.simplex1[2] - result.simplex2[2];

  result.simplex_index1[0] = pt.vert[v1].idx1;
  result.simplex_index1[1] = pt.vert[v2].idx1;
  result.simplex_index1[2] = pt.vert[v3].idx1;

  result.simplex_index2[0] = pt.vert[v1].idx2;
  result.simplex_index2[1] = pt.vert[v2].idx2;
  result.simplex_index2[2] = pt.vert[v3].idx2;
  return result;
}

HD mat33 rotmat_120(const vec3 &axis) {
  float n = norm_l2(axis);
  if (n < MINVAL) {
    return mat33(1.0f, 0.0f, 0.0f,
                 0.0f, 1.0f, 0.0f,
                 0.0f, 0.0f, 1.0f);
  }
  float u1 = axis[0] / n;
  float u2 = axis[1] / n;
  float u3 = axis[2] / n;

  const float s = 0.86602540378f;
  const float c = -0.5f;
  const float omc = 1.0f - c;
  return mat33(
      c + u1 * u1 * omc,      u1 * u2 * omc - u3 * s, u1 * u3 * omc + u2 * s,
      u2 * u1 * omc + u3 * s, c + u2 * u2 * omc,      u2 * u3 * omc - u1 * s,
      u1 * u3 * omc - u2 * s, u2 * u3 * omc + u1 * s, c + u3 * u3 * omc);
}

HD int ray_triangle(const vec3 &v1, const vec3 &v2, const vec3 &v3, const vec3 &v4, const vec3 &v5) {
  float vol1 = det3(v3 - v1, v4 - v1, v2 - v1);
  float vol2 = det3(v4 - v1, v5 - v1, v2 - v1);
  float vol3 = det3(v5 - v1, v3 - v1, v2 - v1);

  if (vol1 >= 0.0f && vol2 >= 0.0f && vol3 >= 0.0f) return 1;
  if (vol1 <= 0.0f && vol2 <= 0.0f && vol3 <= 0.0f) return -1;
  return 0;
}

HD vec2i get_edge(int edge) {
  return vec2i(edge & 0x3FF, (edge >> 10) & 0x3FF);
}

HD int add_edge(Polytope &pt, int e1, int e2) {
  int n = pt.nhorizon;
  if (n < 0) return -1;

  int edge = (wp_min(e1, e2) << 10) | wp_max(e1, e2);
  for (int i = 0; i < n; ++i) {
    if (edge == pt.horizon[i]) {
      pt.horizon[i] = pt.horizon[n - 1];
      return n - 1;
    }
  }

  if (n == pt.horizon_cap) return -1;
  pt.horizon[n] = edge;
  return n + 1;
}

HD vec3i get_face_verts(int face) {
  return vec3i(face & 0x3FF, (face >> 10) & 0x3FF, (face >> 20) & 0x3FF);
}

HD int invalidate_face(int face) {
  return static_cast<int>(static_cast<uint32_t>(face) | FACE_INVALID_BIT);
}

HD bool is_invalid_face(int face) {
  return (static_cast<uint32_t>(face) & FACE_INVALID_BIT) != 0u;
}

HD void epa_witness(const Polytope &pt, const Geom &geom1, Geom geom2,
                    int geomtype1, int geomtype2, const EpaFace &ef,
                    const MeshData &mesh, vec3 &x1, vec3 &x2, float &dist) {
  vec3i face = get_face_verts(ef.verts);
  EpaVert ev0 = pt.vert[face[0]];
  EpaVert ev1 = pt.vert[face[1]];
  EpaVert ev2 = pt.vert[face[2]];

  vec3 coordinates = tri_affine_coord(ev0.p1 - ev0.p2, ev1.p1 - ev1.p2, ev2.p1 - ev2.p2, ef.pr);

  // Coplanar faces tie for the closest one, so the selected face may not contain
  // the projection of the origin. Extrapolation outside the face is inaccurate:
  // use the face that the ray along the normal exits.
  if (wp_min(coordinates[0], wp_min(coordinates[1], coordinates[2])) < -EPA_WITNESS_TOL) {
    for (int i = 0; i < pt.nface; ++i) {
      vec3i face_i = get_face_verts(pt.face[i].verts);
      vec3 u1 = pt.vert[face_i[0]].p1 - pt.vert[face_i[0]].p2;
      vec3 u2 = pt.vert[face_i[1]].p1 - pt.vert[face_i[1]].p2;
      vec3 u3 = pt.vert[face_i[2]].p1 - pt.vert[face_i[2]].p2;
      vec3 u23 = cross(u2, u3);
      vec3 c(dot(u23, ef.pr), dot(cross(u3, u1), ef.pr), dot(cross(u1, u2), ef.pr));
      float sum = c[0] + c[1] + c[2];
      // skip the faces that are parallel to the ray or behind the origin
      if (!same_sign(dot(u1, u23), sum)) continue;
      c = c * (1.0f / sum);
      if (wp_min(c[0], wp_min(c[1], c[2])) >= -EPA_WITNESS_TOL) {
        ev0 = pt.vert[face_i[0]];
        ev1 = pt.vert[face_i[1]];
        ev2 = pt.vert[face_i[2]];
        coordinates = c;
        break;
      }
    }
  }
  float l1 = coordinates[0], l2 = coordinates[1], l3 = coordinates[2];

  x2 = vec3(ev0.p2[0] * l1 + ev1.p2[0] * l2 + ev2.p2[0] * l3,
            ev0.p2[1] * l1 + ev1.p2[1] * l2 + ev2.p2[1] * l3,
            ev0.p2[2] * l1 + ev1.p2[2] * l2 + ev2.p2[2] * l3);

  if (geomtype1 == GEOM_HFIELD && geom1.hfprism != nullptr &&
      (ev0.idx1 != ev1.idx1 || ev0.idx1 != ev2.idx1)) {
    vec3 n(0.0f, 0.0f, 1.0f);
    const mat63 &prism = *geom1.hfprism;
    vec3 a = prism[3], b = prism[4], c = prism[5];

    if (geomtype2 == GEOM_CAPSULE || geomtype2 == GEOM_SPHERE) {
      float radius = geom2.size[0];
      float margin = geom2.margin;
      geom2.margin = 0.0f;
      geom2.size = vec3(0.0f, geom2.size[1], geom2.size[2]);
      SupportPoint sp = support(geom2, geomtype2, x2, mesh);
      x2 = sp.point - (0.5f * margin + radius) * n;
      geom2.size[0] = radius;
      geom2.margin = margin;
    } else {
      x2 = wp_normalize(x2);
      SupportPoint sp = support(geom2, geomtype2, x2, mesh);
      x2 = sp.point;
    }

    vec3 coordinates2 = tri_affine_coord(a, b, c, x2);
    if (coordinates2[0] > 0.0f && coordinates2[1] > 0.0f && coordinates2[2] > 0.0f) {
      x1 = coordinates2[0] * a + coordinates2[1] * b + coordinates2[2] * c;
    } else {
      vec3 p = c;
      if (coordinates2[1] > 0.0f) p = b;
      if (coordinates2[0] > 0.0f) p = a;
      x1 = x2 - dot(x2 - p, n) * n;
    }
    dist = -norm_l2(x1 - x2);
    return;
  }

  x1 = vec3(ev0.p1[0] * l1 + ev1.p1[0] * l2 + ev2.p1[0] * l3,
            ev0.p1[1] * l1 + ev1.p1[1] * l2 + ev2.p1[1] * l3,
            ev0.p1[2] * l1 + ev1.p1[2] * l2 + ev2.p1[2] * l3);

  dist = -sqrtf(ef.norm2);
}

HD GJKResult polytope2(Polytope &pt, const mat43 &simplex, const mat43 &simplex1,
                       const mat43 &simplex2, const vec4i &simplex_index1,
                       const vec4i &simplex_index2, const Geom &geom1, const Geom &geom2,
                       int geomtype1, int geomtype2, const MeshData &mesh) {
  vec3 diff = simplex[1] - simplex[0];
  if (norm_l2(diff) < MINVAL) {
    pt.status = 1;
    return GJKResult();
  }
  float value = FLOAT_MAX;
  int index = 0;
  for (int i = 0; i < 3; ++i) {
    if (fabsf(diff[i]) < value) {
      value = fabsf(diff[i]);
      index = i;
    }
  }

  vec3 e(0.0f, 0.0f, 0.0f);
  e[index] = 1.0f;
  vec3 d1 = cross(e, diff);
  mat33 R = rotmat_120(diff);
  vec3 d2 = mat33_mul(R, d1);
  vec3 d3 = mat33_mul(R, d2);

  pt.vert[0] = {simplex1[0], simplex_index1[0], simplex2[0], simplex_index2[0]};
  pt.vert[1] = {simplex1[1], simplex_index1[1], simplex2[1], simplex_index2[1]};

  int dummy1, dummy2;
  epa_support(pt, 2, geom1, geom2, geomtype1, geomtype2, wp_normalize(d1), mesh, dummy1, dummy2);
  epa_support(pt, 3, geom1, geom2, geomtype1, geomtype2, wp_normalize(d2), mesh, dummy1, dummy2);
  epa_support(pt, 4, geom1, geom2, geomtype1, geomtype2, wp_normalize(d3), mesh, dummy1, dummy2);

  if (attach_face(pt, 0, 0, 2, 3) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 0, 2, 3); }
  if (attach_face(pt, 1, 0, 4, 2) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 0, 4, 2); }
  if (attach_face(pt, 2, 0, 3, 4) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 0, 3, 4); }
  if (attach_face(pt, 3, 1, 3, 2) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 1, 3, 2); }
  if (attach_face(pt, 4, 1, 2, 4) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 1, 2, 4); }
  if (attach_face(pt, 5, 1, 4, 3) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 1, 4, 3); }

  vec3 v2 = pt.vert[2].p1 - pt.vert[2].p2;
  vec3 v3 = pt.vert[3].p1 - pt.vert[3].p2;
  vec3 v4 = pt.vert[4].p1 - pt.vert[4].p2;
  if (!ray_triangle(simplex[0], simplex[1], v2, v3, v4)) {
    pt.status = 1;
    return GJKResult();
  }

  pt.nvert = 5;
  pt.nface = 6;
  pt.status = 0;
  return GJKResult();
}

HD void polytope3(Polytope &pt, float dist, const mat43 &simplex, const mat43 &simplex1,
                  const mat43 &simplex2, const vec4i &simplex_index1,
                  const vec4i &simplex_index2, const Geom &geom1, const Geom &geom2,
                  int geomtype1, int geomtype2, const MeshData &mesh) {
  vec3 n = cross(simplex[1] - simplex[0], simplex[2] - simplex[0]);
  float n_len = norm_l2(n);
  if (n_len < MINVAL) {
    pt.status = 2;
    return;
  }
  n = n * (1.0f / n_len);  // support() needs a unit vector

  pt.vert[0] = {simplex1[0], simplex_index1[0], simplex2[0], simplex_index2[0]};
  pt.vert[1] = {simplex1[1], simplex_index1[1], simplex2[1], simplex_index2[1]};
  pt.vert[2] = {simplex1[2], simplex_index1[2], simplex2[2], simplex_index2[2]};

  int dummy1, dummy2;
  epa_support(pt, 3, geom1, geom2, geomtype1, geomtype2, -n, mesh, dummy1, dummy2);
  epa_support(pt, 4, geom1, geom2, geomtype1, geomtype2, n, mesh, dummy1, dummy2);

  vec3 v1 = simplex[0];
  vec3 v2 = simplex[1];
  vec3 v3 = simplex[2];
  vec3 v4 = pt.vert[3].p1 - pt.vert[3].p2;
  vec3 v5 = pt.vert[4].p1 - pt.vert[4].p2;

  if (tri_point_intersect(v1, v2, v3, v4)) { pt.status = 3; return; }
  if (tri_point_intersect(v1, v2, v3, v5)) { pt.status = 4; return; }

  if (dist > 1e-5f && !test_tetra(v1, v2, v3, v4) && !test_tetra(v1, v2, v3, v5)) {
    pt.status = 5;
    return;
  }

  if (attach_face(pt, 0, 4, 0, 1) < MIN_DIST) { pt.status = 6; return; }
  if (attach_face(pt, 1, 4, 2, 0) < MIN_DIST) { pt.status = 7; return; }
  if (attach_face(pt, 2, 4, 1, 2) < MIN_DIST) { pt.status = 8; return; }
  if (attach_face(pt, 3, 3, 1, 0) < MIN_DIST) { pt.status = 9; return; }
  if (attach_face(pt, 4, 3, 0, 2) < MIN_DIST) { pt.status = 10; return; }
  if (attach_face(pt, 5, 3, 2, 1) < MIN_DIST) { pt.status = 11; return; }

  pt.nvert = 5;
  pt.nface = 6;
  pt.status = 0;
}

HD GJKResult polytope4(Polytope &pt, const mat43 &simplex, const mat43 &simplex1,
                       const mat43 &simplex2, const vec4i &simplex_index1,
                       const vec4i &simplex_index2) {
  pt.vert[0] = {simplex1[0], simplex_index1[0], simplex2[0], simplex_index2[0]};
  pt.vert[1] = {simplex1[1], simplex_index1[1], simplex2[1], simplex_index2[1]};
  pt.vert[2] = {simplex1[2], simplex_index1[2], simplex2[2], simplex_index2[2]};
  pt.vert[3] = {simplex1[3], simplex_index1[3], simplex2[3], simplex_index2[3]};

  if (attach_face(pt, 0, 0, 1, 2) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 0, 1, 2); }
  if (attach_face(pt, 1, 0, 3, 1) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 0, 3, 1); }
  if (attach_face(pt, 2, 0, 2, 3) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 0, 2, 3); }
  if (attach_face(pt, 3, 3, 2, 1) < MIN_DIST) { pt.status = -1; return replace_simplex3(pt, 3, 2, 1); }

  if (!test_tetra(simplex[0], simplex[1], simplex[2], simplex[3])) {
    pt.status = 12;
    return GJKResult();
  }

  pt.nvert = 4;
  pt.nface = 4;
  pt.status = 0;
  return GJKResult();
}

HD int epa(float tolerance, int epa_iterations, Polytope &pt,
           Geom geom1, Geom geom2, int geomtype1, int geomtype2,
           bool is_discrete, const MeshData &mesh,
           float &out_dist, vec3 &out_x1, vec3 &out_x2) {
  float upper = FLOAT_MAX;
  float upper2 = FLOAT_MAX;
  int idx = -1;
  float lower2 = FLOAT_MAX;
  EpaFace best_face{};
  bool has_best = false;
  float epsilon = is_discrete ? 1e-15f : tolerance;
  int nvalid = pt.nface;

  // Initial closest face scan (only needed before iteration 0; subsequent
  // iterations track the next closest face while scanning surviving + new faces).
  for (int i = 0; i < pt.nface; ++i) {
    const EpaFace &ef = pt.face[i];
    if (!is_invalid_face(ef.verts) && ef.norm2 < lower2) {
      idx = i;
      lower2 = ef.norm2;
    }
  }

  epa_iterations = wp_min(epa_iterations, 1000);
  for (int iter = 0; iter < epa_iterations; ++iter) {
    if (lower2 > upper2 || idx < 0) {
      break;
    }

    best_face = pt.face[idx];
    has_best = true;

    if (lower2 <= 0.0f) {
      break;
    }

    float lower = sqrtf(lower2);
    int wi = pt.nvert;
    vec3 face_pr_normalized = best_face.pr / lower;
    int i1, i2;
    epa_support(pt, wi, geom1, geom2, geomtype1, geomtype2, face_pr_normalized, mesh, i1, i2);
    EpaVert wv = pt.vert[wi];
    vec3 w = wv.p1 - wv.p2;
    geom1.index = i1;
    geom2.index = i2;
    pt.nvert += 1;

    float upper_k = dot(face_pr_normalized, w);
    if (upper_k < upper) {
      upper = upper_k;
      upper2 = upper * upper;
    }

    if (upper - lower < epsilon) {
      break;
    }

    if (is_discrete) {
      bool found_repeated = false;
      for (int i = 0; i < wi; ++i) {
        if (pt.vert[i].idx1 == wv.idx1 && pt.vert[i].idx2 == wv.idx2) {
          found_repeated = true;
          break;
        }
      }
      if (found_repeated) {
        break;
      }
    }

    // Swap-delete closest face and seed horizon with its 3 edges
    nvalid -= 1;
    vec3i face = get_face_verts(best_face.verts);
    pt.face[idx] = pt.face[--pt.nface];
    pt.nhorizon = add_edge(pt, face[0], face[1]);
    pt.nhorizon = add_edge(pt, face[1], face[2]);
    pt.nhorizon = add_edge(pt, face[2], face[0]);
    if (pt.nhorizon == -1) {
      has_best = false;
      break;
    }

    // Swap-delete all remaining faces visible from w while tracking the next
    // closest valid face among surviving faces (eliminates separate min-scan).
    int next_idx = -1;
    float next_lower2 = FLOAT_MAX;
    int i = 0;
    while (i < pt.nface) {
      EpaFace ef = pt.face[i];
      if (dot(ef.pr, w) - ef.norm2 > 1e-10f) {
        nvalid = is_invalid_face(ef.verts) ? nvalid : (nvalid - 1);
        pt.face[i] = pt.face[--pt.nface];
        vec3i f = get_face_verts(ef.verts);
        pt.nhorizon = add_edge(pt, f[0], f[1]);
        pt.nhorizon = add_edge(pt, f[1], f[2]);
        pt.nhorizon = add_edge(pt, f[2], f[0]);
        if (pt.nhorizon == -1) {
          has_best = false;
          break;
        }
      } else {
        if (!is_invalid_face(ef.verts) && ef.norm2 < next_lower2) {
          next_idx = i;
          next_lower2 = ef.norm2;
        }
        ++i;
      }
    }

    for (int h = 0; h < pt.nhorizon; ++h) {
      vec2i edge = get_edge(pt.horizon[h]);
      vec3 p2 = pt.vert[edge[0]].p1 - pt.vert[edge[0]].p2;
      vec3 p3 = pt.vert[edge[1]].p1 - pt.vert[edge[1]].p2;
      int f_idx = pt.nface;
      float dist2 = attach_face_pts(pt, f_idx, wi, edge[0], edge[1], w, p2, p3);
      if (dist2 == 0.0f) {
        has_best = false;
        break;
      }
      pt.nface = f_idx + 1;

      if (dist2 >= lower2 && dist2 <= upper2) {
        nvalid += 1;
        if (dist2 < next_lower2) {
          next_idx = f_idx;
          next_lower2 = dist2;
        }
      } else {
        pt.face[f_idx].verts = invalidate_face(pt.face[f_idx].verts);
      }
    }

    if (nvalid == 0 || !has_best) {
      break;
    }

    idx = next_idx;
    lower2 = next_lower2;
    pt.nhorizon = 0;
  }

  if (has_best) {
    epa_witness(pt, geom1, geom2, geomtype1, geomtype2, best_face, mesh, out_x1, out_x2, out_dist);
    // Store winning face at slot 0 so caller can retrieve its packed verts
    pt.face[0] = best_face;
    return 0;
  }
  out_dist = 0.0f;
  out_x1 = vec3(0.0f);
  out_x2 = vec3(0.0f);
  return -1;
}

HD float area4(const vec3 &a, const vec3 &b, const vec3 &c, const vec3 &d) {
  return 0.5f * norm_l2(cross(a - c, b - d));
}

// Indices of a large quadrilateral in a convex polygon with more than four
// vertices. a, b, c, and d stay distinct and in cyclic order.
HD vec4i polygon_quad(const vec3 *polygon, int npolygon) {
  int b = 1, c = 2, d = 3;
  vec4i res(0, b, c, d);
  float m = area4(polygon[0], polygon[b], polygon[c], polygon[d]);
  for (int a = 0; a < npolygon; ++a) {
    if (b == a) {
      b = (b + 1) % npolygon;
      if (c == b) {
        c = (c + 1) % npolygon;
        if (d == c) {
          d = (d + 1) % npolygon;
        }
      }
    }
    while (true) {
      int d_next = (d + 1) % npolygon;
      if (d_next == a) break;
      float m_next = area4(polygon[a], polygon[b], polygon[c], polygon[d_next]);
      if (m_next <= m) break;
      m = m_next;
      d = d_next;
      res = vec4i(a, b, c, d);
      while (true) {
        int c_next = (c + 1) % npolygon;
        if (c_next == d) break;
        float m_next2 = area4(polygon[a], polygon[b], polygon[c_next], polygon[d]);
        if (m_next2 <= m) break;
        m = m_next2;
        c = c_next;
        res = vec4i(a, b, c, d);
      }
      while (true) {
        int b_next = (b + 1) % npolygon;
        if (b_next == c) break;
        float m_next3 = area4(polygon[a], polygon[b_next], polygon[c], polygon[d]);
        if (m_next3 <= m) break;
        m = m_next3;
        b = b_next;
        res = vec4i(a, b, c, d);
      }
    }
  }
  return res;
}

HD int feature_dim(const vec3i &face, const EpaVert *vert, int which,
                   vec3i &feature_index, mat33 &feature_vert) {
  int v1i = (which == 0) ? vert[face[0]].idx1 : vert[face[0]].idx2;
  int v2i = (which == 0) ? vert[face[1]].idx1 : vert[face[1]].idx2;
  int v3i = (which == 0) ? vert[face[2]].idx1 : vert[face[2]].idx2;

  feature_index = vec3i(v1i, v2i, v3i);
  feature_vert[0] = (which == 0) ? vert[face[0]].p1 : vert[face[0]].p2;
  feature_vert[1] = (which == 0) ? vert[face[1]].p1 : vert[face[1]].p2;
  feature_vert[2] = (which == 0) ? vert[face[2]].p1 : vert[face[2]].p2;

  if (v1i != v2i) {
    return (v3i == v1i || v3i == v2i) ? 2 : 3;
  }

  feature_index[1] = v3i;
  feature_vert[1] = feature_vert[2];
  return (v1i != v3i) ? 2 : 1;
}

HD int aligned_faces(const vec3 *vert1, int len1, const vec3 *vert2, int len2, vec2i &res) {
  res = vec2i(0, 0);
  for (int i = 0; i < len1; ++i) {
    for (int j = 0; j < len2; ++j) {
      if (dot(vert1[i], vert2[j]) < -FACE_TOL) {
        res[0] = i;
        res[1] = j;
        return 1;
      }
    }
  }
  return 0;
}

HD int aligned_face_edge(const vec3 *edge, int nedge, const vec3 *face, int nface, vec2i &res) {
  res = vec2i(0, 0);
  for (int i = 0; i < nface; ++i) {
    for (int j = 0; j < nedge; ++j) {
      if (fabsf(dot(edge[j], face[i])) < EDGE_TOL) {
        res[0] = j;
        res[1] = i;
        return 1;
      }
    }
  }
  return 0;
}

HD int intersect1(const int *a1, const int *a2, int start1, int start2,
                  int len1, int len2, vec2i &res) {
  int count = 0;
  res = vec2i(0, 0);
  for (int i = start1; i < start1 + len1; ++i) {
    for (int j = start2; j < start2 + len2; ++j) {
      if (a1[i] == a2[j]) {
        res[count] = a1[i];
        count += 1;
        if (count == 2) return 2;
      }
    }
  }
  return count;
}

HD int intersect2(const vec2i &a1, const int *a2, int start2,
                  int len1, int len2, vec2i &res) {
  int count = 0;
  res = vec2i(0, 0);
  for (int i = 0; i < len1; ++i) {
    for (int j = start2; j < start2 + len2; ++j) {
      if (a1[i] == a2[j]) {
        res[count] = a1[i];
        count += 1;
        if (count == 2) return 2;
      }
    }
  }
  return count;
}

HD int mesh_normals(int fdim, const vec3i &findex, const mat33 &mat,
                    int vertadr, int polyadr, const MeshData &mesh,
                    vec3 *normals_out, int *indices_out) {
  int v1 = findex[0], v2 = findex[1], v3 = findex[2];
  if (fdim == 3) {
    int v1_adr = mesh.polymapadr[vertadr + v1], v1_num = mesh.polymapnum[vertadr + v1];
    int v2_adr = mesh.polymapadr[vertadr + v2], v2_num = mesh.polymapnum[vertadr + v2];
    int v3_adr = mesh.polymapadr[vertadr + v3], v3_num = mesh.polymapnum[vertadr + v3];

    vec2i edgeset, faceset;
    int n = intersect1(mesh.polymap, mesh.polymap, v1_adr, v2_adr, v1_num, v2_num, edgeset);
    if (n == 0) return 0;
    n = intersect2(edgeset, mesh.polymap, v3_adr, n, v3_num, faceset);
    if (n == 0) return 0;

    normals_out[0] = mat33_mul(mat, mesh.polynormal[polyadr + faceset[0]]);
    indices_out[0] = faceset[0];
    return 1;
  }

  if (fdim == 2) {
    int v1_adr = mesh.polymapadr[vertadr + v1], v1_num = mesh.polymapnum[vertadr + v1];
    int v2_adr = mesh.polymapadr[vertadr + v2], v2_num = mesh.polymapnum[vertadr + v2];

    vec2i edgeset;
    int n = intersect1(mesh.polymap, mesh.polymap, v1_adr, v2_adr, v1_num, v2_num, edgeset);
    if (n == 0) return 0;
    for (int i = 0; i < n; ++i) {
      normals_out[i] = mat33_mul(mat, mesh.polynormal[polyadr + edgeset[i]]);
      indices_out[i] = edgeset[i];
    }
    return n;
  }

  if (fdim == 1) {
    int v1_adr = mesh.polymapadr[vertadr + v1], v1_num = mesh.polymapnum[vertadr + v1];
    for (int i = 0; i < v1_num; ++i) {
      int index = mesh.polymap[v1_adr + i];
      normals_out[i] = mat33_mul(mat, mesh.polynormal[polyadr + index]);
      indices_out[i] = index;
    }
    return v1_num;
  }
  return 0;
}

HD int mesh_edge_normals(int dim, const mat33 &mat, const vec3 &pos,
                         int vertadr, int polyadr, const MeshData &mesh,
                         const vec3 &v1, const vec3 &v2, int v1i,
                         vec3 *normals_out, vec3 *endverts_out) {
  if (dim == 2) {
    endverts_out[0] = v2;
    normals_out[0] = wp_normalize(v2 - v1);
    return 1;
  }

  if (dim == 1) {
    int v1_adr = mesh.polymapadr[vertadr + v1i];
    int v1_num = mesh.polymapnum[vertadr + v1i];
    for (int i = 0; i < v1_num; ++i) {
      int idx = mesh.polymap[v1_adr + i];
      int adr = mesh.polyvertadr[polyadr + idx];
      int nvert = mesh.polyvertnum[polyadr + idx];
      for (int j = 0; j < nvert; ++j) {
        if (mesh.polyvert[adr + j] == v1i) {
          int k = (j == 0) ? (nvert - 1) : (j - 1);
          endverts_out[i] = mat33_mul(mat, mesh.vert[vertadr + mesh.polyvert[adr + k]]) + pos;
          normals_out[i] = wp_normalize(endverts_out[i] - v1);
        }
      }
    }
    return v1_num;
  }
  return 0;
}

HD int box_normals2(const mat33 &mat, const vec3 &n, vec3 *normal_out, int *index_out) {
  mat63 face_normals(
      1.0f, 0.0f, 0.0f,  -1.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f,   0.0f, -1.0f, 0.0f,
      0.0f, 0.0f, 1.0f,   0.0f, 0.0f, -1.0f);

  vec3 local_n = wp_normalize(mat33_tmul(mat, n));
  for (int i = 0; i < 6; ++i) {
    if (dot(local_n, face_normals[i]) > FACE_TOL) {
      normal_out[0] = mat33_mul(mat, face_normals[i]);
      index_out[0] = i;
      return 1;
    }
  }
  return 0;
}

HD int box_normals(int fdim, const vec3i &findex, const mat33 &mat, const vec3 &dir,
                   vec3 *normal_out, int *index_out) {
  int v1 = findex[0], v2 = findex[1], v3 = findex[2];

  if (fdim == 3) {
    int c = 0;
    float x = static_cast<float>((v1 & 1) && (v2 & 1) && (v3 & 1))
            - static_cast<float>(!(v1 & 1) && !(v2 & 1) && !(v3 & 1));
    float y = static_cast<float>((v1 & 2) && (v2 & 2) && (v3 & 2))
            - static_cast<float>(!(v1 & 2) && !(v2 & 2) && !(v3 & 2));
    float z = static_cast<float>((v1 & 4) && (v2 & 4) && (v3 & 4))
            - static_cast<float>(!(v1 & 4) && !(v2 & 4) && !(v3 & 4));
    normal_out[0] = mat33_mul(mat, vec3(x, y, z));
    float sgn = x + y + z;
    if (x != 0.0f) { index_out[c] = 0; c += 1; }
    if (y != 0.0f) { index_out[c] = 2; c += 1; }
    if (z != 0.0f) { index_out[c] = 4; c += 1; }
    if (sgn == -1.0f) {
      index_out[0] = index_out[0] + 1;
    }
    if (c == 1) return 1;
    return box_normals2(mat, dir, normal_out, index_out);
  }

  if (fdim == 2) {
    int c = 0;
    float x = static_cast<float>((v1 & 1) && (v2 & 1))
            - static_cast<float>(!(v1 & 1) && !(v2 & 1));
    float y = static_cast<float>((v1 & 2) && (v2 & 2))
            - static_cast<float>(!(v1 & 2) && !(v2 & 2));
    float z = static_cast<float>((v1 & 4) && (v2 & 4))
            - static_cast<float>(!(v1 & 4) && !(v2 & 4));
    if (x != 0.0f) {
      normal_out[c] = mat33_mul(mat, vec3(x, 0.0f, 0.0f));
      index_out[c] = (x > 0.0f) ? 0 : 1;
      c += 1;
    }
    if (y != 0.0f) {
      normal_out[c] = mat33_mul(mat, vec3(0.0f, y, 0.0f));
      index_out[c] = (y > 0.0f) ? 2 : 3;
      c += 1;
    }
    if (z != 0.0f) {
      normal_out[c] = mat33_mul(mat, vec3(0.0f, 0.0f, z));
      index_out[c] = (z > 0.0f) ? 4 : 5;
      c += 1;
    }
    if (c == 1 || c == 2) return c;
    return box_normals2(mat, dir, normal_out, index_out);
  }

  if (fdim == 1) {
    float x = (v1 & 1) ? 1.0f : -1.0f;
    float y = (v1 & 2) ? 1.0f : -1.0f;
    float z = (v1 & 4) ? 1.0f : -1.0f;
    normal_out[0] = mat33_mul(mat, vec3(x, 0.0f, 0.0f));
    normal_out[1] = mat33_mul(mat, vec3(0.0f, y, 0.0f));
    normal_out[2] = mat33_mul(mat, vec3(0.0f, 0.0f, z));
    index_out[0] = (x > 0.0f) ? 0 : 1;
    index_out[1] = (y > 0.0f) ? 2 : 3;
    index_out[2] = (z > 0.0f) ? 4 : 5;
    return 3;
  }
  return 0;
}

HD int box_edge_normals(int dim, const mat33 &mat, const vec3 &pos, const vec3 &size,
                        const vec3 &v1, const vec3 &v2, int v1i,
                        vec3 *normal_out, vec3 *endvert_out) {
  if (dim == 2) {
    endvert_out[0] = v2;
    normal_out[0] = wp_normalize(v2 - v1);
    return 1;
  }

  if (dim == 1) {
    float x = (v1i & 1) ? size[0] : -size[0];
    float y = (v1i & 2) ? size[1] : -size[1];
    float z = (v1i & 4) ? size[2] : -size[2];

    endvert_out[0] = mat33_mul(mat, vec3(-x, y, z)) + pos;
    normal_out[0] = wp_normalize(endvert_out[0] - v1);

    endvert_out[1] = mat33_mul(mat, vec3(x, -y, z)) + pos;
    normal_out[1] = wp_normalize(endvert_out[1] - v1);

    endvert_out[2] = mat33_mul(mat, vec3(x, y, -z)) + pos;
    normal_out[2] = wp_normalize(endvert_out[2] - v1);
    return 3;
  }
  return 0;
}

HD int box_face(const mat33 &mat, const vec3 &pos, const vec3 &size, int idx, vec3 *face_out) {
  if (idx == 0) {
    face_out[0] = mat33_mul(mat, vec3(size[0], size[1], size[2])) + pos;
    face_out[1] = mat33_mul(mat, vec3(size[0], size[1], -size[2])) + pos;
    face_out[2] = mat33_mul(mat, vec3(size[0], -size[1], -size[2])) + pos;
    face_out[3] = mat33_mul(mat, vec3(size[0], -size[1], size[2])) + pos;
    return 4;
  }
  if (idx == 1) {
    face_out[0] = mat33_mul(mat, vec3(-size[0], size[1], -size[2])) + pos;
    face_out[1] = mat33_mul(mat, vec3(-size[0], size[1], size[2])) + pos;
    face_out[2] = mat33_mul(mat, vec3(-size[0], -size[1], size[2])) + pos;
    face_out[3] = mat33_mul(mat, vec3(-size[0], -size[1], -size[2])) + pos;
    return 4;
  }
  if (idx == 2) {
    face_out[0] = mat33_mul(mat, vec3(-size[0], size[1], -size[2])) + pos;
    face_out[1] = mat33_mul(mat, vec3(size[0], size[1], -size[2])) + pos;
    face_out[2] = mat33_mul(mat, vec3(size[0], size[1], size[2])) + pos;
    face_out[3] = mat33_mul(mat, vec3(-size[0], size[1], size[2])) + pos;
    return 4;
  }
  if (idx == 3) {
    face_out[0] = mat33_mul(mat, vec3(-size[0], -size[1], size[2])) + pos;
    face_out[1] = mat33_mul(mat, vec3(size[0], -size[1], size[2])) + pos;
    face_out[2] = mat33_mul(mat, vec3(size[0], -size[1], -size[2])) + pos;
    face_out[3] = mat33_mul(mat, vec3(-size[0], -size[1], -size[2])) + pos;
    return 4;
  }
  if (idx == 4) {
    face_out[0] = mat33_mul(mat, vec3(-size[0], size[1], size[2])) + pos;
    face_out[1] = mat33_mul(mat, vec3(size[0], size[1], size[2])) + pos;
    face_out[2] = mat33_mul(mat, vec3(size[0], -size[1], size[2])) + pos;
    face_out[3] = mat33_mul(mat, vec3(-size[0], -size[1], size[2])) + pos;
    return 4;
  }
  if (idx == 5) {
    face_out[0] = mat33_mul(mat, vec3(size[0], size[1], -size[2])) + pos;
    face_out[1] = mat33_mul(mat, vec3(-size[0], size[1], -size[2])) + pos;
    face_out[2] = mat33_mul(mat, vec3(-size[0], -size[1], -size[2])) + pos;
    face_out[3] = mat33_mul(mat, vec3(size[0], -size[1], -size[2])) + pos;
    return 4;
  }
  return 0;
}

HD int mesh_face(const mat33 &mat, const vec3 &pos, int vertadr, int polyadr,
                 const MeshData &mesh, int idx, vec3 *face_out) {
  int adr = mesh.polyvertadr[polyadr + idx];
  int j = 0;
  int nvert = mesh.polyvertnum[polyadr + idx];
  for (int i = nvert - 1; i >= 0; --i) {
    vec3 v = mesh.vert[vertadr + mesh.polyvert[adr + i]];
    face_out[j] = mat33_mul(mat, v) + pos;
    j += 1;
  }
  return nvert;
}

HD void plane_normal(const vec3 &v1, const vec3 &v2, const vec3 &n,
                     float &dist_out, vec3 &normal_out) {
  vec3 v3 = v1 + n;
  vec3 res = cross(v2 - v1, v3 - v1);
  dist_out = dot(res, v1);
  normal_out = res;
}

HD bool halfspace(const vec3 &a, const vec3 &n, const vec3 &p) {
  return dot(p - a, n) > -1e-10f;
}

HD float plane_intersect(const vec3 &pn, float pd, const vec3 &a, const vec3 &b) {
  float d = dot(pn, b - a);
  if (fabsf(d) < 1e-10f) return FLOAT_MAX;
  return (pd - dot(pn, a)) / d;
}

// Clip an edge against a convex polygon. polygon_clip would visit the edge in
// both directions and return repeated contacts.
HD MultiContactResult edge_clip(const vec3 *face1, int nface1, const vec3 *edge,
                                const vec3 &n, const vec3 &dir) {
  MultiContactResult out;
  out.ncontact = 0;

  if (nface1 < 3) return out;

  vec3 p0 = edge[0];
  vec3 p1 = edge[1];
  for (int e = 0; e < nface1; ++e) {
    float pd;
    vec3 pn;
    plane_normal(face1[e], face1[(e + 1) % nface1], n, pd, pn);

    bool inside1 = halfspace(face1[e], pn, p0);
    bool inside2 = halfspace(face1[e], pn, p1);
    if (!inside1 && !inside2) return out;
    if (inside1 && inside2) continue;

    // replace the outside endpoint with the intersection
    float dist0 = dot(p0 - face1[e], pn);
    float dist1 = dot(p1 - face1[e], pn);
    float denom = dist0 - dist1;
    if (denom != 0.0f) {
      vec3 p = p0 + wp_clamp(dist0 / denom, 0.0f, 1.0f) * (p1 - p0);
      if (inside1) p1 = p;
      else p0 = p;
    }
  }

  out.witness2[0] = p0;
  out.witness1[0] = p0 - dir;
  out.ncontact = 1;

  // coincident endpoints are one contact
  vec3 span = edge[1] - edge[0];
  vec3 sep = p1 - p0;
  float scale2 = wp_max(dot(span, span), wp_max(dot(p0, p0), dot(p1, p1)));
  if (dot(sep, sep) > 1e-12f * scale2) {
    out.witness2[1] = p1;
    out.witness1[1] = p1 - dir;
    out.ncontact = 2;
  }
  return out;
}

HD MultiContactResult polygon_clip(vec3 *pn, float *pd,
                                   const vec3 *face1, int nface1,
                                   const vec3 *face2, int nface2,
                                   const vec3 &n, const vec3 &dir,
                                   vec3 *polygon_out, vec3 *clipped_out,
                                   int poly_cap) {
  if (nface2 == 2) return edge_clip(face1, nface1, face2, n, dir);

  MultiContactResult out;
  out.ncontact = 0;

  if (nface1 < 3 || nface2 > poly_cap) return out;

  for (int i = 0; i < nface1 - 1; ++i) {
    plane_normal(face1[i], face1[i + 1], n, pd[i], pn[i]);
  }
  plane_normal(face1[nface1 - 1], face1[0], n, pd[nface1 - 1], pn[nface1 - 1]);

  int npolygon = nface2;
  int nclipped = 0;
  for (int i = 0; i < nface2; ++i) {
    polygon_out[i] = face2[i];
  }

  for (int e = 0; e < nface1 && npolygon > 0; ++e) {
    for (int i = 0; i < npolygon; ++i) {
      vec3 P = polygon_out[i];
      vec3 Q = polygon_out[(i + 1) % npolygon];

      bool inside1 = halfspace(face1[e], pn[e], P);
      bool inside2 = halfspace(face1[e], pn[e], Q);

      if (!inside1 && !inside2) continue;

      if (inside1 && inside2) {
        if (nclipped < poly_cap) clipped_out[nclipped++] = Q;
        continue;
      }

      float t = plane_intersect(pn[e], pd[e], P, Q);
      if (t > -INTERSECT_TOL && t < 1.0f + INTERSECT_TOL) {
        t = wp_clamp(t, 0.0f, 1.0f);
        if (nclipped < poly_cap) clipped_out[nclipped++] = P + t * (Q - P);
      }

      if (inside2) {
        if (nclipped < poly_cap) clipped_out[nclipped++] = Q;
      }
    }

    vec3 *tmp = polygon_out;
    polygon_out = clipped_out;
    clipped_out = tmp;
    npolygon = nclipped;
    nclipped = 0;
  }

  if (npolygon < 1) return out;

  if (npolygon > 4) {
    vec4i quad = polygon_quad(polygon_out, npolygon);
    for (int i = 0; i < 4; ++i) {
      out.witness2[i] = polygon_out[quad[i]];
      out.witness1[i] = out.witness2[i] - dir;
    }
    out.ncontact = 4;
    return out;
  }

  for (int i = 0; i < npolygon; ++i) {
    out.witness2[i] = polygon_out[i];
    out.witness1[i] = out.witness2[i] - dir;
  }
  out.ncontact = npolygon;
  return out;
}

HD int set_edge(const EpaVert *vert, const vec3 *vert2,
                int start, int end, int which, vec3 *face_out) {
  face_out[0] = (which == 0) ? vert[start].p1 : vert[start].p2;
  face_out[1] = vert2[end];
  return 2;
}

HD MultiContactResult multicontact(
    vec3 *polygon, vec3 *clipped, int poly_cap,
    vec3 *plane_n, float *plane_d,
    int *idx1, int *idx2, vec3 *n1, vec3 *n2,
    vec3 *endvert, vec3 *face1, vec3 *face2,
    const EpaVert *epa_vert, int epa_face,
    const vec3 &x1, const vec3 &x2,
    const Geom &geom1, const Geom &geom2,
    int geomtype1, int geomtype2, const MeshData &mesh) {
  MultiContactResult fallback;
  fallback.ncontact = 1;
  fallback.witness1[0] = x1;
  fallback.witness2[0] = x2;

  vec3i face = get_face_verts(epa_face);

  vec3i feature_index1, feature_index2;
  mat33 feature_vertex1, feature_vertex2;
  int nface1 = feature_dim(face, epa_vert, 0, feature_index1, feature_vertex1);
  int nface2 = feature_dim(face, epa_vert, 1, feature_index2, feature_vertex2);

  vec3 dir = x2 - x1;
  vec3 dir_neg = -dir;

  int nnorms1 = 0;
  if (geomtype1 == GEOM_BOX) {
    nnorms1 = box_normals(nface1, feature_index1, geom1.rot, dir_neg, n1, idx1);
  } else if (geomtype1 == GEOM_MESH) {
    nnorms1 = mesh_normals(nface1, feature_index1, geom1.rot,
                           geom1.vertadr, geom1.mesh_polyadr, mesh, n1, idx1);
  }

  int nnorms2 = 0;
  if (geomtype2 == GEOM_BOX) {
    nnorms2 = box_normals(nface2, feature_index2, geom2.rot, dir, n2, idx2);
  } else if (geomtype2 == GEOM_MESH) {
    nnorms2 = mesh_normals(nface2, feature_index2, geom2.rot,
                           geom2.vertadr, geom2.mesh_polyadr, mesh, n2, idx2);
  }

  int is_edge_contact_geom1 = 0;
  int is_edge_contact_geom2 = 0;
  vec2i res;
  int nres = aligned_faces(n1, nnorms1, n2, nnorms2, res);
  if (!nres) {
    if (nface1 < 3 && nface1 <= nface2) {
      nnorms1 = 0;
      if (geomtype1 == GEOM_BOX) {
        nnorms1 = box_edge_normals(nface1, geom1.rot, geom1.pos, geom1.size,
                                   feature_vertex1[0], feature_vertex1[1],
                                   feature_index1[0], n1, endvert);
      } else if (geomtype1 == GEOM_MESH) {
        nnorms1 = mesh_edge_normals(nface1, geom1.rot, geom1.pos,
                                    geom1.vertadr, geom1.mesh_polyadr, mesh,
                                    feature_vertex1[0], feature_vertex1[1],
                                    feature_index1[0], n1, endvert);
      }
      nres = aligned_face_edge(n1, nnorms1, n2, nnorms2, res);
      if (!nres) return fallback;
      is_edge_contact_geom1 = 1;
    } else if (nface2 < 3) {
      nnorms2 = 0;
      if (geomtype2 == GEOM_BOX) {
        nnorms2 = box_edge_normals(nface2, geom2.rot, geom2.pos, geom2.size,
                                   feature_vertex2[0], feature_vertex2[1],
                                   feature_index2[0], n2, endvert);
      } else if (geomtype2 == GEOM_MESH) {
        nnorms2 = mesh_edge_normals(nface2, geom2.rot, geom2.pos,
                                    geom2.vertadr, geom2.mesh_polyadr, mesh,
                                    feature_vertex2[0], feature_vertex2[1],
                                    feature_index2[0], n2, endvert);
      }
      nres = aligned_face_edge(n2, nnorms2, n1, nnorms1, res);
      if (!nres) return fallback;
      is_edge_contact_geom2 = 1;
    } else {
      return fallback;
    }
  }

  int i = res[0];
  int j = res[1];

  if (is_edge_contact_geom1) {
    nface1 = set_edge(epa_vert, endvert, face[0], i, 0, face1);
  } else {
    int ind = is_edge_contact_geom2 ? idx1[j] : idx1[i];
    if (geomtype1 == GEOM_BOX) {
      nface1 = box_face(geom1.rot, geom1.pos, geom1.size, ind, face1);
    } else if (geomtype1 == GEOM_MESH) {
      nface1 = mesh_face(geom1.rot, geom1.pos, geom1.vertadr, geom1.mesh_polyadr,
                         mesh, ind, face1);
    }
  }

  if (is_edge_contact_geom2) {
    nface2 = set_edge(epa_vert, endvert, face[0], i, 1, face2);
  } else {
    if (geomtype2 == GEOM_BOX) {
      nface2 = box_face(geom2.rot, geom2.pos, geom2.size, idx2[j], face2);
    } else if (geomtype2 == GEOM_MESH) {
      nface2 = mesh_face(geom2.rot, geom2.pos, geom2.vertadr, geom2.mesh_polyadr,
                         mesh, idx2[j], face2);
    }
  }

  if (is_edge_contact_geom1) {
    // The clipped points lie on geom1, but polygon_clip returns them as the
    // witnesses on geom2: negate the direction and swap the witnesses.
    vec3 approx_dir = -norm_l2(dir) * n2[j];
    MultiContactResult clip =
        polygon_clip(plane_n, plane_d, face2, nface2, face1, nface1,
                     n2[j], approx_dir, polygon, clipped, poly_cap);
    for (int k = 0; k < clip.ncontact; ++k) {
      vec3 w = clip.witness1[k];
      clip.witness1[k] = clip.witness2[k];
      clip.witness2[k] = w;
    }
    return clip;
  }

  if (is_edge_contact_geom2) {
    vec3 approx_dir = -norm_l2(dir) * n1[j];
    return polygon_clip(plane_n, plane_d, face1, nface1, face2, nface2,
                        n1[j], approx_dir, polygon, clipped, poly_cap);
  }

  vec3 approx_dir = norm_l2(dir) * n2[j];
  return polygon_clip(plane_n, plane_d, face1, nface1, face2, nface2,
                      n1[i], approx_dir, polygon, clipped, poly_cap);
}

HD void inflate(const GJKResult &result, const Geom &geom1, const Geom &geom2,
                int geomtype1, int geomtype2, float margin1, float margin2,
                const MeshData &mesh, float &dist, vec3 &x1, vec3 &x2) {
  dist = result.dist;
  x1 = result.x1;
  x2 = result.x2;

  if (geomtype1 == GEOM_HFIELD && geom1.hfprism != nullptr) {
    int v = result.simplex_index1[0];
    bool is_side = false;
    for (int i = 0; i < result.dim; ++i) {
      if (result.simplex_index1[i] != v) {
        is_side = true;
        break;
      }
    }
    if (is_side) {
      vec3 n(0.0f, 0.0f, 1.0f);
      SupportPoint sp = support(geom2, geomtype2, x2, mesh);
      x2 = sp.point - margin2 * n;

      const mat63 &prism = *geom1.hfprism;
      vec3 a = prism[3], b = prism[4], c = prism[5];
      vec3 coords = tri_affine_coord(a, b, c, x2);
      if (coords[0] > 0.0f && coords[1] > 0.0f && coords[2] > 0.0f) {
        x1 = coords[0] * a + coords[1] * b + coords[2] * c;
      } else {
        vec3 p = c;
        if (coords[1] > 0.0f) p = b;
        if (coords[0] > 0.0f) p = a;
        x1 = x2 - dot(x2 - p, n) * n;
      }
      dist = -norm_l2(x1 - x2);
      return;
    }
  }

  vec3 n = wp_normalize(x2 - x1);
  if (margin1 > 0.0f) x1 += margin1 * n;
  if (margin2 > 0.0f) x2 -= margin2 * n;
  dist -= (margin1 + margin2);
}

// Phase 1 of CCD: GJK with single inlined call site (handles sphere/capsule
// shrink + inflate and deep-penetration fallback). Returns true if EPA is needed.
HD bool ccd_gjk_phase(float tolerance, float cutoff, int gjk_iterations,
                      Geom geom1, Geom geom2, int geomtype1, int geomtype2,
                      const vec3 &x_1, const vec3 &x_2, const MeshData &mesh,
                      GJKResult &result) {
  float full_margin1 = 0.0f, full_margin2 = 0.0f;
  float orig_size1 = geom1.size[0], orig_size2 = geom2.size[0];
  float orig_margin1 = geom1.margin, orig_margin2 = geom2.margin;
  bool shrunk1 = false, shrunk2 = false;

  bool is_discrete = discrete_geoms(geomtype1, geomtype2) &&
                     (geom1.margin == 0.0f && geom2.margin == 0.0f);

  if (geomtype1 == GEOM_SPHERE || geomtype1 == GEOM_CAPSULE) {
    shrunk1 = true;
    full_margin1 = orig_size1 + 0.5f * orig_margin1;
    geom1.margin = 0.0f;
    geom1.size[0] = 0.0f;
  }

  if (geomtype2 == GEOM_SPHERE || geomtype2 == GEOM_CAPSULE) {
    shrunk2 = true;
    full_margin2 = orig_size2 + 0.5f * orig_margin2;
    geom2.margin = 0.0f;
    geom2.size[0] = 0.0f;
  }

  bool has_shrink = (shrunk1 || shrunk2);
  if (has_shrink) {
    cutoff += full_margin1 + full_margin2;
  }

  // Single gjk() call site: executes 1 pass for general shapes, or up to 2 passes
  // when sphere/capsule shrink hits deep penetration.
  for (int pass = 0; pass < 2; ++pass) {
    result = gjk(tolerance, gjk_iterations, geom1, geom2, x_1, x_2,
                 geomtype1, geomtype2, cutoff, is_discrete, mesh);

    if (has_shrink && pass == 0) {
      if (result.dist > tolerance) {
        if (result.dist != FLOAT_MAX) {
          float dist;
          vec3 x1, x2;
          inflate(result, geom1, geom2, geomtype1, geomtype2,
                  full_margin1, full_margin2, mesh, dist, x1, x2);
          result.dist = dist;
          result.x1 = x1;
          result.x2 = x2;
        }
        return false;
      }
      // Deep penetration: restore shrunk geometry and rerun GJK for EPA simplex
      if (shrunk1) {
        geom1.margin = orig_margin1;
        geom1.size[0] = orig_size1;
      }
      if (shrunk2) {
        geom2.margin = orig_margin2;
        geom2.size[0] = orig_size2;
      }
      cutoff -= full_margin1 + full_margin2;
      continue;
    }
    break;
  }

  return (result.dist <= tolerance && result.dim >= 2);
}

// Phase 2 of CCD: initial polytope construction + EPA expansion.
HD CCDResult ccd_epa_phase(float tolerance, int epa_iterations,
                           Geom geom1, Geom geom2, int geomtype1, int geomtype2,
                           GJKResult result,
                           EpaVert *vert, EpaFace *face, int face_cap,
                           int *horizon, int horizon_cap,
                           const MeshData &mesh) {
  bool is_discrete = discrete_geoms(geomtype1, geomtype2) &&
                     (geom1.margin == 0.0f && geom2.margin == 0.0f);

  Polytope pt;
  pt.vert = vert;
  pt.face = face;
  pt.face_cap = face_cap;
  pt.horizon = horizon;
  pt.horizon_cap = horizon_cap;

  if (result.dim == 2) {
    GJKResult new_result = polytope2(pt, result.simplex, result.simplex1, result.simplex2,
                                     result.simplex_index1, result.simplex_index2,
                                     geom1, geom2, geomtype1, geomtype2, mesh);
    if (pt.status == -1) {
      result.simplex = new_result.simplex;
      result.simplex1 = new_result.simplex1;
      result.simplex2 = new_result.simplex2;
      result.simplex_index1 = new_result.simplex_index1;
      result.simplex_index2 = new_result.simplex_index2;
      result.dim = 3;
    }
  } else if (result.dim == 4) {
    GJKResult new_result = polytope4(pt, result.simplex, result.simplex1, result.simplex2,
                                     result.simplex_index1, result.simplex_index2);
    if (pt.status == -1) {
      result.simplex = new_result.simplex;
      result.simplex1 = new_result.simplex1;
      result.simplex2 = new_result.simplex2;
      result.simplex_index1 = new_result.simplex_index1;
      result.simplex_index2 = new_result.simplex_index2;
      result.dim = 3;
    }
  }

  if (result.dim == 3) {
    polytope3(pt, result.dist, result.simplex, result.simplex1, result.simplex2,
              result.simplex_index1, result.simplex_index2,
              geom1, geom2, geomtype1, geomtype2, mesh);
  }

  if (pt.status) {
    return {result.dist, 1, result.x1, result.x2, -1};
  }

  float dist;
  vec3 x1, x2;
  int idx = epa(tolerance, epa_iterations, pt, geom1, geom2,
                geomtype1, geomtype2, is_discrete, mesh, dist, x1, x2);
  if (idx == -1) {
    return {FLOAT_MAX, 0, vec3(0.0f), vec3(0.0f), -1};
  }

  if (geom1.margin != 0.0f || geom2.margin != 0.0f) {
    idx = -1;
  }

  if ((geomtype1 != GEOM_BOX && geomtype1 != GEOM_MESH) ||
      (geomtype2 != GEOM_BOX && geomtype2 != GEOM_MESH)) {
    idx = -1;
  }

  return {dist, 1, x1, x2, idx};
}

HD CCDResult ccd(float tolerance, float cutoff, int gjk_iterations, int epa_iterations,
                 Geom geom1, Geom geom2, int geomtype1, int geomtype2,
                 const vec3 &x_1, const vec3 &x_2,
                 EpaVert *vert, EpaFace *face, int face_cap,
                 int *horizon, int horizon_cap,
                 const MeshData &mesh) {
  GJKResult res;
  if (!ccd_gjk_phase(tolerance, cutoff, gjk_iterations, geom1, geom2,
                     geomtype1, geomtype2, x_1, x_2, mesh, res)) {
    return {res.dist, 1, res.x1, res.x2, -1};
  }
  return ccd_epa_phase(tolerance, epa_iterations, geom1, geom2,
                       geomtype1, geomtype2, res,
                       vert, face, face_cap, horizon, horizon_cap, mesh);
}

}  // namespace gjk_epa

#ifdef _OPENMP
#pragma omp end declare target
#endif

#endif // GJK_EPA_H
