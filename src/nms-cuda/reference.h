#ifndef NMS_REFERENCE_H
#define NMS_REFERENCE_H

#include <stddef.h>
#include <algorithm>

// A detection is kept unless it is overlapped by a detection with a higher
// score, i.e. unless the intersection covers at least 30% of the area of the
// latter. The coordinates and widths are integers, so the ratio is compared
// with 3/10 exactly.
// Each detection consists of four floats: x, y, width, and score.
// nmsbitmap[i * stride + j] is zero when detection j suppresses detection i.
// Most detections are suppressed by many others, so a wrong overlap may not
// change the final bitmap, and the overlap of every pair is compared as well.
// Return the number of detections with a wrong overlap or a wrong final state.
int nms_mismatches(const float* dets, const unsigned char* nmsbitmap, const int stride,
                   const unsigned char* bitmap, const int ndetections)
{
  int errors = 0;
  for (int i = 0; i < ndetections; i++)
  {
    const float* a = dets + 4 * i;
    const long ax = (long) a[0], ay = (long) a[1], aw = (long) a[2];
    bool keep = true, ok = true;
    for (int j = 0; j < ndetections; j++)
    {
      const float* b = dets + 4 * j;
      const bool pair = nmsbitmap[(size_t)i * stride + j] != 0;
      if (a[3] >= b[3])
      {
        if (!pair) ok = false;
        continue;
      }
      const long bx = (long) b[0], by = (long) b[1], bw = (long) b[2];
      const long w = std::max(0L, std::min(ax + aw, bx + bw) - std::max(ax, bx) + 1);
      const long h = std::max(0L, std::min(ay + aw, by + bw) - std::max(ay, by) + 1);
      const bool ref = (bw != 0) && (10 * w * h < 3 * (bw + 1) * (bw + 1));
      if (pair != ref) ok = false;
      if (!ref) keep = false;
    }
    if (!ok || keep != (bitmap[i] != 0)) errors++;
  }
  return errors;
}

#endif
