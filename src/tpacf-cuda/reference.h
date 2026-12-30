// CPU reference verification for the Two-Point Angular Correlation Function (TPACF)
#ifndef TPACF_REFERENCE_H
#define TPACF_REFERENCE_H

#include <math.h>
#include <stdio.h>
#include <vector>

// Read the points in the same way as readdatafile()
inline bool read_points(const char *fname, int npoints, std::vector<double> &x,
                        std::vector<double> &y, std::vector<double> &z)
{
  FILE *fp = fopen(fname, "r");
  if (!fp) {
    printf("Unable to open %s for verification\n", fname);
    return false;
  }
  char buf[256];
  while ((int)x.size() < npoints && fgets(buf, sizeof(buf), fp)) {
    if (buf[0] == '#') continue;
    float ra = 0.f, dec = 0.f;
    double px, py, pz;
    if (sscanf(buf, "%f %f %lf %lf %lf", &ra, &dec, &px, &py, &pz) != 5) {
      const double rarad = M_PI / 180.0 * ra;
      const double decrad = M_PI / 180.0 * dec;
      const double cd = cos(decrad);
      px = cos(rarad) * cd;
      py = sin(rarad) * cd;
      pz = sin(decrad);
    }
    x.push_back(px);
    y.push_back(py);
    z.push_back(pz);
  }
  fclose(fp);
  if ((int)x.size() != npoints) {
    printf("%s has %zu points, expected %d\n", fname, x.size(), npoints);
    return false;
  }
  return true;
}

// Bin k holds the pairs with binb[k] <= dot < binb[k-1]. The first bin, binoffset,
// holds the closest pairs and the last one, 30, all remaining pairs.
inline void reference_dd(const std::vector<double> &x, const std::vector<double> &y,
                         const std::vector<double> &z, const double *binb,
                         int binoffset, long long *hist)
{
  const int n = (int)x.size();
  const int block = 1024;
  double dot[block];
  long long below[31] = {0}; // number of pairs with dot < binb[k]

  for (int i = 0; i < n; i++) {
    const double xi = x[i], yi = y[i], zi = z[i];
    for (int s = i + 1; s < n; s += block) {
      const int m = n - s < block ? n - s : block;
      const double *px = &x[s], *py = &y[s], *pz = &z[s];
      for (int j = 0; j < m; j++)
        dot[j] = xi * px[j] + yi * py[j] + zi * pz[j];
      for (int k = binoffset; k < 30; k++) {
        const double b = binb[k];
        int c = 0;
        for (int j = 0; j < m; j++) c += dot[j] < b;
        below[k] += c;
      }
    }
  }

  const long long pairs = (long long)n * (n - 1) / 2;
  hist[binoffset] = pairs - below[binoffset];
  for (int k = binoffset + 1; k <= 30; k++) hist[k] = below[k - 1] - below[k];
}

// Compare the DD histogram with a CPU reference. DR and RR come from the same
// kernels, so only their total numbers of pairs are checked.
inline bool verify(long long **DD, long long **DR, long long **RR, const double *binb,
                   const char *data_name, int ndpoints, int nrpoints, int random_count,
                   int nbins)
{
  const int binoffset = 30 - nbins;

  std::vector<double> x, y, z;
  if (!read_points(data_name, ndpoints, x, y, z)) return false;

  long long ref[31] = {0};
  reference_dd(x, y, z, binb, binoffset, ref);

  // The closest pairs are counted in bin 0 when there are unused bins
  if (binoffset > 0) {
    ref[0] = ref[binoffset];
    ref[binoffset] = 0;
  }

  bool ok = true;
  long long dr = 0, rr = 0;
  for (int k = 0; k <= 30; k++) {
    if (DD[0][k] != ref[k]) {
      printf("DD bin %d: %lld, expected %lld\n", k, DD[0][k], ref[k]);
      ok = false;
    }
    dr += DR[0][k];
    rr += RR[0][k];
  }

  const long long dr_pairs = (long long)random_count * ndpoints * nrpoints;
  const long long rr_pairs = (long long)random_count * nrpoints * (nrpoints - 1) / 2;
  if (dr != dr_pairs) {
    printf("DR has %lld pairs, expected %lld\n", dr, dr_pairs);
    ok = false;
  }
  if (rr != rr_pairs) {
    printf("RR has %lld pairs, expected %lld\n", rr, rr_pairs);
    ok = false;
  }
  return ok;
}

#endif
