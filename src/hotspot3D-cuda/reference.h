// Decide if the device results match the CPU results (computeTempCPU)
#ifndef HOTSPOT3D_REFERENCE_H
#define HOTSPOT3D_REFERENCE_H

#include <stdint.h>
#include <string.h>

// rmse: root-mean-square error of the temperatures (about 330 K)
inline bool verify(const float rmse)
{
  // Test the exponent bits, as compilers may assume that there are no NaNs or
  // infinities and remove floating-point tests for them
  uint32_t bits;
  memcpy(&bits, &rmse, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u) return false;

  return rmse <= 1e-2f;
}

#endif
