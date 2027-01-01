// CPU reference verification for 3D particle collision simulation
#ifndef PARTICLES_REFERENCE_H
#define PARTICLES_REFERENCE_H

#include <algorithm>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>

namespace particles_ref {

inline bool is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

#ifdef SYCL_LANGUAGE_VERSION
template <typename T> inline auto vx(const T &v) { return v.x(); }
template <typename T> inline auto vy(const T &v) { return v.y(); }
template <typename T> inline auto vz(const T &v) { return v.z(); }
#else
template <typename T> inline auto vx(const T &v) { return v.x; }
template <typename T> inline auto vy(const T &v) { return v.y; }
template <typename T> inline auto vz(const T &v) { return v.z; }
#endif

inline void collide_spheres(
    float ax, float ay, float az,
    float bx, float by, float bz,
    float vax, float vay, float vaz,
    float vbx, float vby, float vbz,
    float rA, float rB,
    float spring, float damping, float shear, float attraction,
    float &fx, float &fy, float &fz)
{
  float rx = bx - ax, ry = by - ay, rz = bz - az;
  float dist = sqrtf(rx * rx + ry * ry + rz * rz);
  float collideDist = rA + rB;
  if (dist < collideDist) {
    float nx = rx / dist, ny = ry / dist, nz = rz / dist;
    float rvx = vbx - vax, rvy = vby - vay, rvz = vbz - vaz;
    float dot = rvx * nx + rvy * ny + rvz * nz;
    float tx = rvx - dot * nx, ty = rvy - dot * ny, tz = rvz - dot * nz;
    float sf = -spring * (collideDist - dist);
    fx += sf * nx + damping * rvx + shear * tx + attraction * rx;
    fy += sf * ny + damping * rvy + shear * ty + attraction * ry;
    fz += sf * nz + damping * rvz + shear * tz + attraction * rz;
  }
}

} // namespace particles_ref

// Check finiteness, box bounds, and non-trivial motion after any number of iterations
inline bool check_state(const float *gpu_pos, const float *gpu_vel, const float *init_pos,
                        unsigned int numParticles, int iterations)
{
  bool moved = false;
  for (unsigned int i = 0; i < numParticles; i++) {
    for (int c = 0; c < 3; c++) {
      float p = gpu_pos[4 * i + c];
      float v = gpu_vel[4 * i + c];
      if (!particles_ref::is_finite(p) || !particles_ref::is_finite(v)) {
        printf("Non-finite state at particle %u\n", i);
        return false;
      }
      if (p < -1.01f || p > 1.01f) {
        printf("Out-of-bounds position at particle %u: %f\n", i, p);
        return false;
      }
      if (fabsf(p - init_pos[4 * i + c]) > 1e-6f) moved = true;
    }
  }
  if (iterations > 0 && !moved) {
    printf("Particles did not move after %d iterations\n", iterations);
    return false;
  }

  return true;
}

// Rounding differences grow with every collision, so the simulation is compared
// with the CPU reference over a limited number of iterations.
const int max_verify_iters = 50;

template <typename SimParams>
inline bool verify(const float *gpu_pos, const float *gpu_vel,
                   const float *init_pos, const float *init_vel,
                   const SimParams &params, float dt,
                   unsigned int numParticles, int iterations)
{
  const float gx = particles_ref::vx(params.gravity);
  const float gy = particles_ref::vy(params.gravity);
  const float gz = particles_ref::vz(params.gravity);
  const float wox = particles_ref::vx(params.worldOrigin);
  const float woy = particles_ref::vy(params.worldOrigin);
  const float woz = particles_ref::vz(params.worldOrigin);
  const float csx = particles_ref::vx(params.cellSize);
  const float csy = particles_ref::vy(params.cellSize);
  const float csz = particles_ref::vz(params.cellSize);
  const unsigned int gsx = particles_ref::vx(params.gridSize);
  const unsigned int gsy = particles_ref::vy(params.gridSize);
  const unsigned int gsz = particles_ref::vz(params.gridSize);
  const float cpx = particles_ref::vx(params.colliderPos);
  const float cpy = particles_ref::vy(params.colliderPos);
  const float cpz = particles_ref::vz(params.colliderPos);
  const unsigned int numCells = params.numCells;

  std::vector<float> pos(init_pos, init_pos + 4 * numParticles);
  std::vector<float> vel(init_vel, init_vel + 4 * numParticles);
  std::vector<float> new_vel(4 * numParticles);
  std::vector<std::pair<unsigned int, unsigned int>> order(numParticles);
  std::vector<unsigned int> cellStart(numCells), cellEnd(numCells);

  for (int iter = 0; iter < iterations; iter++) {
    // 1. integrateSystem
    for (unsigned int i = 0; i < numParticles; i++) {
      float px = pos[4 * i], py = pos[4 * i + 1], pz = pos[4 * i + 2];
      float vx = (vel[4 * i]     + gx * dt) * params.globalDamping;
      float vy = (vel[4 * i + 1] + gy * dt) * params.globalDamping;
      float vz = (vel[4 * i + 2] + gz * dt) * params.globalDamping;
      px += vx * dt;
      py += vy * dt;
      pz += vz * dt;
      float r = params.particleRadius;
      if (px < -1.0f + r) { px = -1.0f + r; vx *= params.boundaryDamping; }
      if (px >  1.0f - r) { px =  1.0f - r; vx *= params.boundaryDamping; }
      if (py < -1.0f + r) { py = -1.0f + r; vy *= params.boundaryDamping; }
      if (py >  1.0f - r) { py =  1.0f - r; vy *= params.boundaryDamping; }
      if (pz < -1.0f + r) { pz = -1.0f + r; vz *= params.boundaryDamping; }
      if (pz >  1.0f - r) { pz =  1.0f - r; vz *= params.boundaryDamping; }
      pos[4 * i] = px; pos[4 * i + 1] = py; pos[4 * i + 2] = pz; pos[4 * i + 3] = 1.0f;
      vel[4 * i] = vx; vel[4 * i + 1] = vy; vel[4 * i + 2] = vz; vel[4 * i + 3] = 0.0f;

      int ix = (int)floorf((px - wox) / csx) & (int)(gsx - 1);
      int iy = (int)floorf((py - woy) / csy) & (int)(gsy - 1);
      int iz = (int)floorf((pz - woz) / csz) & (int)(gsz - 1);
      unsigned int h = ((unsigned int)iz * gsy + (unsigned int)iy) * gsx + (unsigned int)ix;
      order[i] = {h, i};
    }

    // 2. sort by hash and find cell bounds
    std::sort(order.begin(), order.end());
    std::fill(cellStart.begin(), cellStart.end(), 0xFFFFFFFFU);
    for (unsigned int i = 0; i < numParticles; i++) {
      unsigned int h = order[i].first;
      if (i == 0 || h != order[i - 1].first) cellStart[h] = i;
      if (i + 1 == numParticles || h != order[i + 1].first) cellEnd[h] = i + 1;
    }

    // 3. collide
    for (unsigned int idx = 0; idx < numParticles; idx++) {
      unsigned int p = order[idx].second;
      float px = pos[4 * p], py = pos[4 * p + 1], pz = pos[4 * p + 2];
      float vx = vel[4 * p], vy = vel[4 * p + 1], vz = vel[4 * p + 2];
      float fx = 0.0f, fy = 0.0f, fz = 0.0f;

      int gpx = (int)floorf((px - wox) / csx);
      int gpy = (int)floorf((py - woy) / csy);
      int gpz = (int)floorf((pz - woz) / csz);

      for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            unsigned int nx = (unsigned int)(gpx + dx) & (gsx - 1);
            unsigned int ny = (unsigned int)(gpy + dy) & (gsy - 1);
            unsigned int nz = (unsigned int)(gpz + dz) & (gsz - 1);
            unsigned int h = (nz * gsy + ny) * gsx + nx;
            unsigned int s = cellStart[h];
            if (s == 0xFFFFFFFFU) continue;
            unsigned int e = cellEnd[h];
            for (unsigned int j = s; j < e; j++) {
              if (j == idx) continue;
              unsigned int q = order[j].second;
              particles_ref::collide_spheres(
                  px, py, pz, pos[4 * q], pos[4 * q + 1], pos[4 * q + 2],
                  vx, vy, vz, vel[4 * q], vel[4 * q + 1], vel[4 * q + 2],
                  params.particleRadius, params.particleRadius,
                  params.spring, params.damping, params.shear, params.attraction,
                  fx, fy, fz);
            }
          }
        }
      }

      particles_ref::collide_spheres(
          px, py, pz, cpx, cpy, cpz,
          vx, vy, vz, 0.0f, 0.0f, 0.0f,
          params.particleRadius, params.colliderRadius,
          params.spring, params.damping, params.shear, params.attraction,
          fx, fy, fz);

      new_vel[4 * p]     = vx + fx;
      new_vel[4 * p + 1] = vy + fy;
      new_vel[4 * p + 2] = vz + fz;
      new_vel[4 * p + 3] = 0.0f;
    }
    vel.swap(new_vel);
  }

  float max_err = 0.0f;
  for (unsigned int i = 0; i < numParticles; i++) {
    for (int c = 0; c < 3; c++) {
      float ep = fabsf(gpu_pos[4 * i + c] - pos[4 * i + c]);
      float ev = fabsf(gpu_vel[4 * i + c] - vel[4 * i + c]);
      if (!particles_ref::is_finite(ep) || !particles_ref::is_finite(ev)) {
        printf("Non-finite state at particle %u\n", i);
        return false;
      }
      if (ep > max_err) max_err = ep;
      if (ev > max_err) max_err = ev;
    }
  }

  const float tol = 2e-3f;
  printf("Maximum position/velocity error over %u particles after %d iterations: %e (tolerance %e)\n",
         numParticles, iterations, max_err, tol);
  return max_err <= tol;
}

#endif
