#ifndef DDBP_REFERENCE_H
#define DDBP_REFERENCE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Branchless distance-driven backprojection of all projections on the host. The voxels
// are independent of each other once the projections are integrated, so evenly spaced
// voxels are computed and compared with the device results.
inline bool verify_ddbp(const double *volume, const double *proj,
                        const double *tube_angle, const double *det_angle,
                        const int nProj, const int nPixX, const int nPixY, const int nSlices,
                        const int nDetX, const int nDetY,
                        const double dx, const double dy, const double dz,
                        const double du, const double dv,
                        const double DSD, const double DDR, const double DAG)
{
  const size_t voxels = (size_t)nPixX * nPixY * nSlices;
  const size_t stride = 383; // a prime number, to reach all rows, columns and slices
  const size_t checks = (voxels + stride - 1) / stride;
  const size_t row = nDetY + 1;
  std::vector<double> integral((nDetX + 1) * row), result(checks, 0.0);

  for (int p = 0; p < nProj; p++) {
    // integral image of the projection; the first row and column are zero
    const double *img = proj + (size_t)p * nDetX * nDetY;
    for (int x = 1; x <= nDetX; x++) {
      double sum = 0.0;
      for (int y = 1; y <= nDetY; y++) {
        sum += img[(size_t)(x-1) * nDetY + y-1];
        integral[x*row + y] = integral[(x-1)*row + y] + sum;
      }
    }

    const double theta = tube_angle[p] * M_PI / 180.0;
    const double phi = det_angle[p] * M_PI / 180.0;
    const double tubeY = -(DSD - DDR) * std::sin(theta);
    const double tubeZ = (DSD - DDR) * std::cos(theta) + DDR;
    // the first detector boundary in Y after the rotation of the detector
    const double detY = -nDetY / 2.0 * dv * std::cos(phi) + DDR * std::sin(phi);
    const double detZ = -nDetY / 2.0 * dv * std::sin(phi) - DDR * std::cos(phi) + DDR;

    for (size_t c = 0; c < checks; c++) {
      const size_t pos = c * stride;
      const int py = pos % nPixY;
      const int px = pos / nPixY % nPixX;
      const double z = DAG + dz / 2.0 + pos / ((size_t)nPixX * nPixY) * dz;

      // size of a detector element and the first boundary, projected on the slice
      const double scale = (z - tubeZ) / (detZ - tubeZ);
      const double pitch = du * scale;
      const double origin = (detY - tubeY) * scale + tubeY;

      // bilinear interpolation of the integral at a voxel boundary
      auto interpolate = [&] (int ix, int iy) {
        const double x = nDetX - (nPixX - ix) * dx / pitch;
        const double y = ((iy - nPixY / 2.0) * dy - origin) / pitch;
        const int x0 = std::floor(x), y0 = std::floor(y);
        const bool in_x0 = x >= 0 && x <= nDetX, in_x1 = x0 >= 0 && x0 < nDetX;
        const bool in_y0 = y >= 0 && y <= nDetY, in_y1 = y0 >= 0 && y0 < nDetY;
        const double d00 = in_x0 && in_y0 ? integral[x0*row + y0] : 0.0;
        const double d10 = in_x1 && in_y0 ? integral[(x0+1)*row + y0] : 0.0;
        const double d01 = in_x0 && in_y1 ? integral[x0*row + y0+1] : 0.0;
        const double d11 = in_x1 && in_y1 ? integral[(x0+1)*row + y0+1] : 0.0;
        const double a = x - x0, b = y - y0;
        return (1.0 - b) * ((1.0 - a) * d00 + a * d10) + b * ((1.0 - a) * d01 + a * d11);
      };
      const double A = interpolate(px, py), B = interpolate(px + 1, py);
      double C = interpolate(px, py + 1), D = interpolate(px + 1, py + 1);
      if (C == 0.0 && D == 0.0) { // border of the detector
        C = A;
        D = B;
      }

      // 1/cos of the ray angles
      const double tx = ((px - nPixX) * -dx + dx / 2.0) / (tubeZ - z);
      const double ty = ((py - nPixY / 2.0) * dy + dy / 2.0 - tubeY) / (tubeZ - z);
      result[c] += (D - C - B + A) * du * dv * dz / (dx * dy) *
                   std::sqrt(1.0 + tx * tx) * std::sqrt(1.0 + ty * ty) / nProj;
    }
  }

  const double tol = 1e-8; // relative to the largest value
  double max_val = 0.0, max_err = 0.0;
  size_t mismatches = 0;
  for (size_t c = 0; c < checks; c++) max_val = std::fmax(max_val, std::fabs(result[c]));
  for (size_t c = 0; c < checks; c++) {
    const double err = std::fabs(volume[c * stride] - result[c]) / max_val;
    max_err = std::fmax(max_err, err);
    if (!(err <= tol)) mismatches++; // also catches NaN
  }

  printf("Checked %zu of %zu voxels: maximum relative error = %e\n", checks, voxels, max_err);
  printf("%s\n", mismatches == 0 ? "PASS" : "FAIL");
  return mismatches == 0;
}

#endif
