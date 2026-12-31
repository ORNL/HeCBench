#ifndef PERMUTE_REFERENCE_H
#define PERMUTE_REFERENCE_H

#include <stdio.h>
#include <stddef.h>
#include <string.h>

// The kernel only moves data, so the results must match the reference bit by bit
inline bool verify(const float *out, const float *ref, const char *name, const size_t n)
{
  size_t errors = 0;
  for (size_t i = 0; i < n; i++) {
    if (memcmp(out + i, ref + i, sizeof(float)) != 0) {
      if (errors < 5)
        printf("Mismatch of %s at %zu: reference %f vs device %f\n", name, i, ref[i], out[i]);
      errors++;
    }
  }
  if (errors > 0) printf("%zu mismatches of %s\n", errors, name);
  return errors == 0;
}

#endif
