#ifndef EIKONAL_REFERENCE_H
#define EIKONAL_REFERENCE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

typedef std::vector<std::vector<std::vector<double> > > volume_t;

// The solution of the discrete problem is unique: it is zero at the seeds, and
// every other voxel satisfies the Godunov upwind equation
//   sum over x,y,z of max(0, t - min(two neighbors))^2 = (1/speed)^2
// Check this equation in every voxel instead of repeating the iterations.
inline bool verify_eikonal(const volume_t &t, const volume_t &speed,
                           const std::vector<std::array<size_t, 3> > &seeds)
{
  const double tol = 1e-6;  // relative to 1/speed
  const size_t nx = t.size(), ny = t[0].size(), nz = t[0][0].size();
  double max_err = 0;
  size_t mismatches = 0;

  for (size_t i = 0; i < nx; i++) {
    for (size_t j = 0; j < ny; j++) {
      for (size_t k = 0; k < nz; k++) {
        const double c = t[i][j][k];
        if (std::find(seeds.begin(), seeds.end(),
                      std::array<size_t, 3>{{i, j, k}}) != seeds.end()) {
          if (c != 0) mismatches++;
          continue;
        }
        // a missing neighbor has no effect
        const double a = std::min(i > 0 ? t[i-1][j][k] : c, i+1 < nx ? t[i+1][j][k] : c);
        const double b = std::min(j > 0 ? t[i][j-1][k] : c, j+1 < ny ? t[i][j+1][k] : c);
        const double d = std::min(k > 0 ? t[i][j][k-1] : c, k+1 < nz ? t[i][j][k+1] : c);
        const double dx = std::max(c - a, 0.0);
        const double dy = std::max(c - b, 0.0);
        const double dz = std::max(c - d, 0.0);
        const double err = std::fabs(std::sqrt(dx*dx + dy*dy + dz*dz) * speed[i][j][k] - 1.0);
        max_err = std::max(max_err, err);
        if (!(err <= tol)) mismatches++; // also catches NaN
      }
    }
  }

  printf("Maximum relative residual of the eikonal equation = %e\n", max_err);
  printf("%s\n", mismatches == 0 ? "PASS" : "FAIL");
  return mismatches == 0;
}

#endif
