#ifndef NMS_REFERENCE_H
#define NMS_REFERENCE_H

#include <algorithm>

// A detection is kept unless it is overlapped by a detection with a higher
// score, i.e. unless the intersection covers at least 30% of the area of the
// latter. The coordinates and widths are integers, so the ratio is compared
// with 3/10 exactly.
// Each detection consists of four floats: x, y, width, and score.
// Return the number of detections for which the bitmap is wrong.
int nms_mismatches(const float* dets, const unsigned char* bitmap, const int ndetections)
{
  int errors = 0;
  for (int i = 0; i < ndetections; i++)
  {
    const float* a = dets + 4 * i;
    const long ax = (long) a[0], ay = (long) a[1], aw = (long) a[2];
    bool keep = true;
    for (int j = 0; j < ndetections && keep; j++)
    {
      const float* b = dets + 4 * j;
      if (a[3] >= b[3]) continue;
      const long bx = (long) b[0], by = (long) b[1], bw = (long) b[2];
      const long w = std::max(0L, std::min(ax + aw, bx + bw) - std::max(ax, bx) + 1);
      const long h = std::max(0L, std::min(ay + aw, by + bw) - std::max(ay, by) + 1);
      keep = (bw != 0) && (10 * w * h < 3 * (bw + 1) * (bw + 1));
    }
    if (keep != (bitmap[i] != 0)) errors++;
  }
  return errors;
}

#endif
