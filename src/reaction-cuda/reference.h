// CPU reference verification for 3D Gray-Scott reaction-diffusion
#ifndef REACTION_REFERENCE_H
#define REACTION_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

inline bool reaction_is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// Check finiteness, physical bounds, and non-trivial evolution after any number of timesteps
inline bool check_state(const float *gpu_a, const float *gpu_b,
                        const float *init_a, const float *init_b,
                        unsigned int ncells, unsigned int timesteps)
{
  bool changed = false;
  for (unsigned int i = 0; i < ncells; i++) {
    if (!reaction_is_finite(gpu_a[i]) || !reaction_is_finite(gpu_b[i])) {
      printf("Non-finite concentration at cell %u\n", i);
      return false;
    }
    if (gpu_a[i] < -1e-3f || gpu_a[i] > 1.2f || gpu_b[i] < -1e-3f || gpu_b[i] > 1.2f) {
      printf("Out-of-bounds concentration at cell %u: a=%f b=%f\n", i, gpu_a[i], gpu_b[i]);
      return false;
    }
    if (fabsf(gpu_a[i] - init_a[i]) > 1e-6f || fabsf(gpu_b[i] - init_b[i]) > 1e-6f)
      changed = true;
  }
  if (timesteps > 0 && !changed) {
    printf("Concentrations did not change after %u timesteps\n", timesteps);
    return false;
  }

  return true;
}

// The CPU reference takes much longer than the device, so the simulation is
// compared with it over a limited number of timesteps.
const unsigned int max_verify_steps = 200;

inline bool verify(const float *gpu_a, const float *gpu_b,
                   const float *init_a, const float *init_b,
                   unsigned int mx, unsigned int my, unsigned int mz,
                   unsigned int timesteps, bool zeroflux,
                   float diffcon_a, float diffcon_b,
                   float c1, float c2, float dt)
{
  const unsigned int ncells = mx * my * mz;

  float *ra = new float[ncells];
  float *rb = new float[ncells];
  float *na = new float[ncells];
  float *nb = new float[ncells];
  memcpy(ra, init_a, ncells * sizeof(float));
  memcpy(rb, init_b, ncells * sizeof(float));

  const unsigned int xy = mx * my;
  for (unsigned int t = 0; t < timesteps; t++) {
    for (unsigned int z = 0; z < mz; z++) {
      const unsigned int zm = (z == 0) ? (zeroflux ? 0 : mz - 1) : z - 1;
      const unsigned int zp = (z == mz - 1) ? (zeroflux ? mz - 1 : 0) : z + 1;
      for (unsigned int y = 0; y < my; y++) {
        const unsigned int ym = (y == 0) ? (zeroflux ? 0 : my - 1) : y - 1;
        const unsigned int yp = (y == my - 1) ? (zeroflux ? my - 1 : 0) : y + 1;
        const unsigned int row = z * xy + y * mx;
        for (unsigned int x = 0; x < mx; x++) {
          const unsigned int xm = (x == 0) ? (zeroflux ? 0 : mx - 1) : x - 1;
          const unsigned int xp = (x == mx - 1) ? (zeroflux ? mx - 1 : 0) : x + 1;
          const unsigned int c = row + x;

          const float a0 = ra[c];
          const float b0 = rb[c];
          const float lap_a = (ra[row + xm] + ra[row + xp] - 2.f * a0)
                            + (ra[z * xy + ym * mx + x] + ra[z * xy + yp * mx + x] - 2.f * a0)
                            + (ra[zm * xy + y * mx + x] + ra[zp * xy + y * mx + x] - 2.f * a0);
          const float lap_b = (rb[row + xm] + rb[row + xp] - 2.f * b0)
                            + (rb[z * xy + ym * mx + x] + rb[z * xy + yp * mx + x] - 2.f * b0)
                            + (rb[zm * xy + y * mx + x] + rb[zp * xy + y * mx + x] - 2.f * b0);

          const float r = a0 * b0 * b0;
          const float react_a = -r + c1 * (1.f - a0);
          const float react_b = r - (c1 + c2) * b0;

          na[c] = a0 + (diffcon_a * lap_a + react_a) * dt;
          nb[c] = b0 + (diffcon_b * lap_b + react_b) * dt;
        }
      }
    }
    float *tmp = ra; ra = na; na = tmp;
    tmp = rb; rb = nb; nb = tmp;
  }

  float max_err = 0.f;
  bool finite = true;
  for (unsigned int i = 0; i < ncells; i++) {
    float ea = fabsf(gpu_a[i] - ra[i]);
    float eb = fabsf(gpu_b[i] - rb[i]);
    if (!reaction_is_finite(ea) || !reaction_is_finite(eb)) finite = false;
    if (ea > max_err) max_err = ea;
    if (eb > max_err) max_err = eb;
  }

  delete[] ra;
  delete[] rb;
  delete[] na;
  delete[] nb;

  const float tol = 1e-4f;
  printf("Maximum concentration error over %u cells after %u timesteps: %e (tolerance %e)\n",
         ncells, timesteps, max_err, tol);
  return finite && max_err <= tol;
}

#endif
