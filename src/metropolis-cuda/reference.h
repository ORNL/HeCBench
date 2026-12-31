#ifndef REFERENCE_H
#define REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>

// Recompute the energy of a lattice from its spins and compare it with the
// result of the device reduction, which is a single-precision sum.
inline bool verify_energy(const int *s, const int *H, int L, float h, float energy)
{
  double E = 0;
  for (int z = 0; z < L; z++)
    for (int y = 0; y < L; y++)
      for (int x = 0; x < L; x++) {
        int id = (z*L + y)*L + x;
        if ((s[id] != 1 && s[id] != -1) || (H[id] != 1 && H[id] != -1)) {
          printf("Error: spin or field at (%d %d %d) is not +1 or -1\n", x, y, z);
          return false;
        }
        int right = s[(z*L + y)*L + (x+1) % L];
        int down  = s[(z*L + (y+1) % L)*L + x];
        int back  = s[((z+1) % L * L + y)*L + x];
        E -= s[id] * (right + down + back + (double)h * H[id]);
      }

  // relative to the largest possible magnitude of the energy
  double err = fabs(energy - E) / ((double)L*L*L * (3 + fabs(h)));

  // NaN and infinity have all the exponent bits set
  union { float f; uint32_t u; } v;
  v.f = energy;
  if (((v.u >> 23) & 0xff) == 0xff || err > 1e-5) {
    printf("Error: energy %f, expected %f\n", energy, E);
    return false;
  }
  return true;
}

// Replay one call of kernel_metropolis on the host. The lattice s0 and random
// number states r0 before the call are updated in place, and compared with the
// lattice s1 and the states r1 after the call.
//
// The call updates every other BX x BY x BZ block, in a checkerboard pattern,
// first the sites with even x+y+z and then the sites with odd x+y+z. The two
// sites in a pair of rows share one random number stream. The spins of a block
// only depend on the blocks that are not updated, so the result does not depend
// on the order of the updates.
//
// A random number that is within rounding error of the acceptance probability
// may be decided either way, in which case the decision of the device is taken.
inline bool verify_metropolis(int *s0, const int *s1, const int *H,
                              uint64_t *r0, const uint64_t *r1, const uint64_t *inc,
                              int L, float h, float B, int alt)
{
  for (int color = 0; color < 2; color++)
    for (int z = 0; z < L; z++)
      for (int y = 0; y < L; y++)
        for (int x = 0; x < L; x++) {
          if ((x/BX + y/BY + z/BZ + alt) % 2 != 0 || (x + y + z) % 2 != color) continue;

          // PCG32
          uint64_t &state = r0[z*(L*L/4) + (y/BY/2*(BY/2) + y%BY/2)*L + x];
          uint64_t old = state;
          state = old * 6364136223846793005ULL + inc[&state - r0];
          uint32_t xorshifted = ((old >> 18) ^ old) >> 27;
          uint32_t rot = old >> 59;
          uint32_t r = (xorshifted >> rot) | (xorshifted << ((32 - rot) & 31));
          double u = r / 4294967296.0;

          int id = (z*L + y)*L + x;
          int sum = s0[(z*L + y)*L + (x+1) % L] + s0[(z*L + y)*L + (x+L-1) % L] +
                    s0[(z*L + (y+1) % L)*L + x] + s0[(z*L + (y+L-1) % L)*L + x] +
                    s0[((z+1) % L * L + y)*L + x] + s0[((z+L-1) % L * L + y)*L + x];
          double dh = s0[id] * (sum + (double)h * H[id]);
          double p = exp(dh * B);

          if (fabs(u - p) < 1e-6) s0[id] = s1[id];
          else if (u < p) s0[id] = -s0[id];
        }

  int spins = 0, states = 0;
  for (int i = 0; i < L*L*L; i++) spins += s0[i] != s1[i];
  for (int i = 0; i < L*L*L/4; i++) states += r0[i] != r1[i];
  if (spins || states) {
    printf("Error: %d spins and %d random number states differ\n", spins, states);
    return false;
  }
  return true;
}

#endif
