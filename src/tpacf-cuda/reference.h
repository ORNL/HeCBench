// CPU reference verification for Two-Point Angular Correlation Function (TPACF)
#ifndef TPACF_REFERENCE_H
#define TPACF_REFERENCE_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

inline bool verify(long long **DD, const double *binb,
                   const char *data_name, int ndpoints, int nbins, int zeroBin)
{
  const long long max_pairs = (long long)ndpoints * (ndpoints - 1) / 2;
  const int binoffset = 30 - nbins;

  long long sum_gpu = 0;
  for (int k = 1; k <= nbins; k++) {
    int idx = k + binoffset;
    if (binb[idx - 1] >= 0.0 && binb[idx] < 0.0) continue;
    long long v = DD[0][idx];
    if (v < 0) {
      printf("Negative DD count at bin %d: %lld\n", k, v);
      return false;
    }
    sum_gpu += v;
  }
  if (sum_gpu > max_pairs) {
    printf("Total DD count %lld exceeds maximum pairs %lld\n", sum_gpu, max_pairs);
    return false;
  }

  // Exact CPU histogram for modest point counts
  const int max_cpu_points = 4096;
  if (ndpoints > max_cpu_points) {
    printf("Count bounds check passed (exact CPU DD runs for ndpoints <= %d)\n",
           max_cpu_points);
    return true;
  }

  FILE *fp = fopen(data_name, "r");
  if (!fp) {
    printf("Unable to open %s for verification\n", data_name);
    return false;
  }
  std::vector<float> x(ndpoints), y(ndpoints), z(ndpoints);
  char buf[256];
  int count = 0;
  const double deg2rad = M_PI / 180.0;
  for (; count < ndpoints; count++) {
    if (!fgets(buf, sizeof(buf), fp)) break;
    float ra = 0.0f, dec = 0.0f;
    if (sscanf(buf, "%f %f", &ra, &dec) != 2) break;
    double rarad = ra * deg2rad;
    double decrad = dec * deg2rad;
    double cd = cos(decrad);
    x[count] = (float)(cos(rarad) * cd);
    y[count] = (float)(sin(rarad) * cd);
    z[count] = (float)sin(decrad);
  }
  fclose(fp);

  std::vector<long long> ref_dd(31, 0);
  for (int i = 0; i < count; i++) {
    for (int j = i + 1; j < count; j++) {
      float dot = x[i] * x[j] + y[i] * y[j] + z[i] * z[j];
      for (int k = 1; k <= nbins; k++) {
        int idx = k + binoffset;
        if (dot <= binb[idx - 1] && dot > binb[idx]) {
          ref_dd[idx]++;
          break;
        }
      }
    }
  }

  long long max_diff = 0;
  for (int k = 1; k <= nbins; k++) {
    int idx = k + binoffset;
    if (binb[idx - 1] >= 0.0 && binb[idx] < 0.0) continue;
    long long d = llabs(DD[0][idx] - ref_dd[idx]);
    if (d > max_diff) max_diff = d;
  }

  const long long tol = max_pairs / 1000 + 2;
  printf("Maximum DD bin difference over %d bins: %lld (tolerance %lld)\n",
         nbins, max_diff, tol);
  return max_diff <= tol;
}

#endif
