#ifndef SPM_REFERENCE_H
#define SPM_REFERENCE_H

#include <stdio.h>
#include <stdlib.h>

// Compare the device volumes with the host volumes voxel by voxel
inline bool verify(const unsigned char *f, const unsigned char *g, const bool *mask,
                   const unsigned char *f_ref, const unsigned char *g_ref,
                   const bool *mask_ref, const int n)
{
  int mask_errors = 0, rounded = 0, max_diff = 0;
  for (int i = 0; i < n; i++) {
    if (mask[i] != mask_ref[i]) { mask_errors++; continue; }
    const int df = abs((int)f[i] - (int)f_ref[i]);
    const int dg = abs((int)g[i] - (int)g_ref[i]);
    const int d = df > dg ? df : dg;
    if (d > 0) rounded++;
    if (d > max_diff) max_diff = d;
  }
  printf("Voxels: %d, threshold mismatches: %d, different intensities: %d (maximum %d)\n",
         n, mask_errors, rounded, max_diff);
  return mask_errors == 0 && max_diff <= 1 && rounded <= n / 1000;
}

#endif
