// Verify Feynman-Kac RMS absolute error against exact analytic solution
#ifndef FEYNMAN_KAC_REFERENCE_H
#define FEYNMAN_KAC_REFERENCE_H

#include <stdint.h>
#include <string.h>

inline bool verify(const double err)
{
  uint64_t bits;
  memcpy(&bits, &err, sizeof(bits));
  if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) return false;
  return err <= 5e-2;
}

#endif
