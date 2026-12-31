#ifndef REFERENCE_H
#define REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>

// Repeat the insertions on the host and compare the Boltzmann factor of every
// insertion and the Henry coefficient. The random position of an insertion only
// depends on its index, so all cycles sample the same positions and one cycle
// is enough. The nearest image is found with rounding and the Lennard-Jones
// potential is computed from the squared distance.
inline bool verify(const double *boltzmannFactors, int n,
                   const StructureAtom *atoms, int natoms,
                   double L, double RT, double KH)
{
  double sum = 0.0, maxerr = 0.0;
  bool ok = true;

  for (int id = 0; id < n; id++) {
    // linear congruential generator modulo 2^63
    uint64_t seed = id;
    double p[3];
    for (int k = 0; k < 3; k++) {
      seed = (2806196910506780709ULL * seed + 1) & 0x7fffffffffffffffULL;
      p[k] = L * ((double)seed / 9223372036854775808.0);
    }

    double E = 0.0;
    for (int i = 0; i < natoms; i++) {
      double dx = p[0] - atoms[i].x;
      double dy = p[1] - atoms[i].y;
      double dz = p[2] - atoms[i].z;
      dx -= L * floor(dx / L + 0.5);
      dy -= L * floor(dy / L + 0.5);
      dz -= L * floor(dz / L + 0.5);
      double s2 = atoms[i].sigma * atoms[i].sigma / (dx*dx + dy*dy + dz*dz);
      double s6 = s2 * s2 * s2;
      E += 4.0 * atoms[i].epsilon * s6 * (s6 - 1.0);
    }
    double ref = exp(-E / RT);
    sum += ref;

    // factors near zero are compared with an absolute error
    double err = fabs(boltzmannFactors[id] - ref) / (ref > 1e-30 ? ref : 1e-30);

    // NaN and infinity have all the exponent bits set
    volatile union { double d; uint64_t u; } x;
    x.d = err;
    if (((x.u >> 52) & 0x7ff) == 0x7ff) ok = false;
    else if (err > maxerr) maxerr = err;
  }

  double KHref = sum / n / RT;
  double KHerr = fabs(KH - KHref) / KHref;
  volatile union { double d; uint64_t u; } x;
  x.d = KHerr;
  if (((x.u >> 52) & 0x7ff) == 0x7ff) ok = false;

  printf("Maximum relative error of the Boltzmann factors: %e\n", maxerr);
  printf("Relative error of the Henry constant: %e\n", KHerr);
  return ok && maxerr <= 1e-9 && KHerr <= 1e-9;
}

#endif
