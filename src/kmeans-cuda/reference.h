// Check the final clustering against a CPU reference in double precision
#ifndef KMEANS_REFERENCE_H
#define KMEANS_REFERENCE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

inline bool ref_is_finite(const float x)
{
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// squared Euclidean distance
inline double ref_distance(const float *a, const float *b, const int n)
{
  double sum = 0;
  for (int i = 0; i < n; i++) {
    const double d = (double)a[i] - (double)b[i];
    sum += d * d;
  }
  return sum;
}

// membership: cluster of each point, found on the GPU with 'centers'
// Each point must belong to its nearest center.
inline bool verify_membership(float **features, const int npoints, const int nfeatures,
                              const float *centers, const int nclusters,
                              const int *membership)
{
  for (int i = 0; i < nclusters * nfeatures; i++) {
    if (!ref_is_finite(centers[i])) {
      printf("Non-finite cluster center\n");
      return false;
    }
  }

  // A distance is a sum of nfeatures non-negative terms, so its relative error
  // in single precision is below (nfeatures + 3) * 2^-24. The chosen center may
  // be farther than the nearest one by the errors of the two distances.
  const double tol = 2.1 * (nfeatures + 3) * ldexp(1.0, -24);

  int errors = 0;
  for (int i = 0; i < npoints; i++) {
    const int m = membership[i];
    if (m < 0 || m >= nclusters) {
      errors++;
      continue;
    }
    double nearest = ref_distance(features[i], centers, nfeatures);
    for (int c = 1; c < nclusters; c++) {
      const double d = ref_distance(features[i], centers + c * nfeatures, nfeatures);
      if (d < nearest) nearest = d;
    }
    if (ref_distance(features[i], centers + m * nfeatures, nfeatures) > nearest * (1 + tol))
      errors++;
  }
  printf("Points not assigned to the nearest of %d centers: %d of %d\n",
         nclusters, errors, npoints);
  return errors == 0;
}

// rmse: root mean squared error of the final centers from rms_err()
// min_rmse: smallest error of all clusterings, which include the final one
inline bool verify_rmse(float **features, const int npoints, const int nfeatures,
                        float **centers, const int nclusters,
                        const float rmse, const float min_rmse)
{
  double sum = 0;
  for (int i = 0; i < npoints; i++) {
    double nearest = ref_distance(features[i], centers[0], nfeatures);
    for (int c = 1; c < nclusters; c++) {
      const double d = ref_distance(features[i], centers[c], nfeatures);
      if (d < nearest) nearest = d;
    }
    sum += nearest;
  }
  const double ref = sqrt(sum / npoints);

  // rms_err() adds the non-negative distances of all points in single precision.
  // The relative error of the sum is below (npoints + nfeatures + 3) * 2^-24,
  // and the square root halves it.
  const double tol = 0.55 * ((double)npoints + nfeatures + 3) * ldexp(1.0, -24);

  printf("RMSE of the final %d centers: %f, reference: %f (relative tolerance %e)\n",
         nclusters, rmse, ref, tol);
  return ref_is_finite(rmse) && ref_is_finite(min_rmse) &&
         fabs(rmse - ref) <= tol * ref && min_rmse <= rmse * (1 + tol);
}

#endif
