#ifndef BH_REFERENCE_H
#define BH_REFERENCE_H

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Look at the exponent bits in memory because fast-math drops NaN tests
static inline bool is_finite(const float *x)
{
  unsigned int bits;
  memcpy(&bits, x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

static inline bool bh_verify(
    int nbodies,
    int nsteps,
    float dtime,
    float dthf,
    float epssq,
    float itolsq,
    const float* init_posMass,
    const float* init_vel,
    const float* init_accVel,
    const float* dev_posMass,
    const float* dev_vel,
    const float* dev_accVel)
{
  if (nbodies <= 0 || nsteps <= 0) return true;

  std::vector<float> posMass(init_posMass, init_posMass + (size_t)nbodies * 4);
  std::vector<float> vel(init_vel, init_vel + (size_t)nbodies * 2);
  std::vector<float> accVel(init_accVel, init_accVel + (size_t)nbodies * 4);

  // Octree storage: indices [0, nbodies) are bodies, [nbodies, num_nodes) are internal cells
  std::vector<int> child;
  std::vector<float> node_pos; // 4 floats per internal node (x, y, z, mass)
  child.reserve((size_t)nbodies * 2 * 8);
  node_pos.reserve((size_t)nbodies * 2 * 4);

  for (int step = 0; step < nsteps; step++) {
    // 1. Bounding box
    float minx = posMass[0], maxx = posMass[0];
    float miny = posMass[1], maxy = posMass[1];
    float minz = posMass[2], maxz = posMass[2];
    for (int i = 1; i < nbodies; i++) {
      float px = posMass[i * 4 + 0];
      float py = posMass[i * 4 + 1];
      float pz = posMass[i * 4 + 2];
      if (px < minx) minx = px;
      if (px > maxx) maxx = px;
      if (py < miny) miny = py;
      if (py > maxy) maxy = py;
      if (pz < minz) minz = pz;
      if (pz > maxz) maxz = pz;
    }

    float val = (maxx - minx > maxy - miny) ? (maxx - minx) : (maxy - miny);
    float radius = ((val > maxz - minz) ? val : (maxz - minz)) * 0.5f;
    float rootx = (minx + maxx) * 0.5f;
    float rooty = (miny + maxy) * 0.5f;
    float rootz = (minz + maxz) * 0.5f;

    // 2. Build octree
    int num_cells = 1;
    child.assign(8, -1);
    node_pos.assign(4, 0.0f);

    for (int i = 0; i < nbodies; i++) {
      float px = posMass[i * 4 + 0];
      float py = posMass[i * 4 + 1];
      float pz = posMass[i * 4 + 2];

      int n = 0; // cell index (0 = root, corresponding to node index nbodies)
      float r = radius * 0.5f;
      float x = rootx, y = rooty, z = rootz;
      int j = 0;
      float dx = -r, dy = -r, dz = -r;
      if (x < px) { j = 1; dx = r; }
      if (y < py) { j |= 2; dy = r; }
      if (z < pz) { j |= 4; dz = r; }
      x += dx; y += dy; z += dz;

      int ch = child[n * 8 + j];
      while (ch >= nbodies) {
        n = ch - nbodies;
        r *= 0.5f;
        dx = dy = dz = -r;
        j = 0;
        if (x < px) { j = 1; dx = r; }
        if (y < py) { j |= 2; dy = r; }
        if (z < pz) { j |= 4; dz = r; }
        x += dx; y += dy; z += dz;
        ch = child[n * 8 + j];
      }

      if (ch == -1) {
        child[n * 8 + j] = i;
      } else {
        // Subdivide until ch and i fall into different octants
        float chx = posMass[ch * 4 + 0];
        float chy = posMass[ch * 4 + 1];
        float chz = posMass[ch * 4 + 2];
        int depth = 0;
        do {
          int cell = num_cells++;
          child.resize((size_t)num_cells * 8, -1);
          child[n * 8 + j] = nbodies + cell;

          int cj = 0;
          if (x < chx) cj = 1;
          if (y < chy) cj |= 2;
          if (z < chz) cj |= 4;
          child[cell * 8 + cj] = ch;

          n = cell;
          r *= 0.5f;
          dx = dy = dz = -r;
          j = 0;
          if (x < px) { j = 1; dx = r; }
          if (y < py) { j |= 2; dy = r; }
          if (z < pz) { j |= 4; dz = r; }
          x += dx; y += dy; z += dz;

          ch = child[n * 8 + j];
          depth++;
        } while (ch >= 0 && depth < 60);
        child[n * 8 + j] = i;
      }
    }

    // 3. Summarize center of mass bottom-up
    node_pos.resize((size_t)num_cells * 4);
    for (int c = num_cells - 1; c >= 0; c--) {
      float cm = 0.0f, px = 0.0f, py = 0.0f, pz = 0.0f;
      for (int oct = 0; oct < 8; oct++) {
        int ch = child[c * 8 + oct];
        if (ch >= 0) {
          float chx, chy, chz, m;
          if (ch >= nbodies) {
            int cc = ch - nbodies;
            chx = node_pos[cc * 4 + 0];
            chy = node_pos[cc * 4 + 1];
            chz = node_pos[cc * 4 + 2];
            m   = node_pos[cc * 4 + 3];
          } else {
            chx = posMass[ch * 4 + 0];
            chy = posMass[ch * 4 + 1];
            chz = posMass[ch * 4 + 2];
            m   = posMass[ch * 4 + 3];
          }
          cm += m;
          px += chx * m;
          py += chy * m;
          pz += chz * m;
        }
      }
      float inv_cm = 1.0f / cm;
      node_pos[c * 4 + 0] = px * inv_cm;
      node_pos[c * 4 + 1] = py * inv_cm;
      node_pos[c * 4 + 2] = pz * inv_cm;
      node_pos[c * 4 + 3] = cm;
    }

    // 4. Force calculation
    float dq[64];
    float tmp0 = radius * 2.0f;
    dq[0] = tmp0 * tmp0 * itolsq;
    for (int d = 1; d < 64; d++) {
      dq[d] = dq[d - 1] * 0.25f;
      dq[d - 1] += epssq;
    }
    dq[63] += epssq;

    int stack_node[64];
    int stack_pos[64];

    for (int i = 0; i < nbodies; i++) {
      float pix = posMass[i * 4 + 0];
      float piy = posMass[i * 4 + 1];
      float piz = posMass[i * 4 + 2];

      float ax = 0.0f, ay = 0.0f, az = 0.0f;
      int depth = 0;
      stack_node[0] = 0;
      stack_pos[0] = 0;

      while (depth >= 0) {
        int nd = stack_node[depth];
        int pd = stack_pos[depth];
        while (pd < 8) {
          int n = child[nd * 8 + pd];
          pd++;
          if (n >= 0) {
            float pnx, pny, pnz, pnw;
            if (n >= nbodies) {
              int cc = n - nbodies;
              pnx = node_pos[cc * 4 + 0];
              pny = node_pos[cc * 4 + 1];
              pnz = node_pos[cc * 4 + 2];
              pnw = node_pos[cc * 4 + 3];
            } else {
              pnx = posMass[n * 4 + 0];
              pny = posMass[n * 4 + 1];
              pnz = posMass[n * 4 + 2];
              pnw = posMass[n * 4 + 3];
            }
            float dx = pnx - pix;
            float dy = pny - piy;
            float dz = pnz - piz;
            float dist2 = dx * dx + (dy * dy + (dz * dz + epssq));
            if (n < nbodies || dist2 >= dq[depth]) {
              float inv_r = 1.0f / std::sqrt(dist2);
              float f = pnw * inv_r * inv_r * inv_r;
              ax += dx * f;
              ay += dy * f;
              az += dz * f;
            } else {
              stack_pos[depth] = pd;
              depth++;
              nd = n - nbodies;
              pd = 0;
              stack_node[depth] = nd;
            }
          }
        }
        depth--;
      }

      if (step > 0) {
        vel[i * 2 + 0]    += (ax - accVel[i * 4 + 0]) * dthf;
        vel[i * 2 + 1]    += (ay - accVel[i * 4 + 1]) * dthf;
        accVel[i * 4 + 3] += (az - accVel[i * 4 + 2]) * dthf;
      }
      accVel[i * 4 + 0] = ax;
      accVel[i * 4 + 1] = ay;
      accVel[i * 4 + 2] = az;
    }

    // 5. Integration
    for (int i = 0; i < nbodies; i++) {
      float dvelx = accVel[i * 4 + 0] * dthf;
      float dvely = accVel[i * 4 + 1] * dthf;
      float dvelz = accVel[i * 4 + 2] * dthf;

      float velhx = vel[i * 2 + 0] + dvelx;
      float velhy = vel[i * 2 + 1] + dvely;
      float velhz = accVel[i * 4 + 3] + dvelz;

      posMass[i * 4 + 0] += velhx * dtime;
      posMass[i * 4 + 1] += velhy * dtime;
      posMass[i * 4 + 2] += velhz * dtime;

      vel[i * 2 + 0]    = velhx + dvelx;
      vel[i * 2 + 1]    = velhy + dvely;
      accVel[i * 4 + 3] = velhz + dvelz;
    }
  }

  // Compare device results against CPU reference
  double pos_diff_sq = 0.0, pos_ref_sq = 0.0;
  double vel_diff_sq = 0.0, vel_ref_sq = 0.0;
  double acc_diff_sq = 0.0, acc_ref_sq = 0.0;

  for (int i = 0; i < nbodies; i++) {
    for (int c = 0; c < 3; c++) {
      float d = dev_posMass[i * 4 + c];
      float r = posMass[i * 4 + c];
      if (!is_finite(&d) || !is_finite(&r)) return false;
      double diff = (double)d - (double)r;
      pos_diff_sq += diff * diff;
      pos_ref_sq += (double)r * (double)r;
    }
    for (int c = 0; c < 2; c++) {
      float d = dev_vel[i * 2 + c];
      float r = vel[i * 2 + c];
      if (!is_finite(&d) || !is_finite(&r)) return false;
      double diff = (double)d - (double)r;
      vel_diff_sq += diff * diff;
      vel_ref_sq += (double)r * (double)r;
    }
    {
      float d = dev_accVel[i * 4 + 3];
      float r = accVel[i * 4 + 3];
      if (!is_finite(&d) || !is_finite(&r)) return false;
      double diff = (double)d - (double)r;
      vel_diff_sq += diff * diff;
      vel_ref_sq += (double)r * (double)r;
    }
    for (int c = 0; c < 3; c++) {
      float d = dev_accVel[i * 4 + c];
      float r = accVel[i * 4 + c];
      if (!is_finite(&d) || !is_finite(&r)) return false;
      double diff = (double)d - (double)r;
      acc_diff_sq += diff * diff;
      acc_ref_sq += (double)r * (double)r;
    }
  }

  if (!(pos_ref_sq > 0.0) || !(vel_ref_sq > 0.0) || !(acc_ref_sq > 0.0)) {
    return false;
  }

  double pos_rel = std::sqrt(pos_diff_sq / pos_ref_sq);
  double vel_rel = std::sqrt(vel_diff_sq / vel_ref_sq);
  double acc_rel = std::sqrt(acc_diff_sq / acc_ref_sq);

  // Barnes-Hut warp-synchronous cell opening opens slightly more cells than
  // per-body opening, so small relative differences (~1e-4 in acc) are expected.
  const double pos_tol = 2e-6;
  const double vel_tol = 1e-4;
  const double acc_tol = 2e-3;

  if (!(pos_rel <= pos_tol) || !(vel_rel <= vel_tol) || !(acc_rel <= acc_tol)) {
    fprintf(stderr, "Verification failed: pos_rel=%.3e (tol=%.1e) vel_rel=%.3e (tol=%.1e) acc_rel=%.3e (tol=%.1e)\n",
            pos_rel, pos_tol, vel_rel, vel_tol, acc_rel, acc_tol);
    return false;
  }
  return true;
}

#endif
