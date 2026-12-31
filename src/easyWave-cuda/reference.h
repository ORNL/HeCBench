#ifndef EASYWAVE_REFERENCE_H
#define EASYWAVE_REFERENCE_H

#include <cmath>
#include <cstdio>
#include "easywave.h"

static bool easywave_verify(
    const float* node_dev,
    float* node,
    const float* R6,
    const float* C1,
    const float* C2,
    const float* C3,
    const float* C4,
    int Imin, int Jmin, int Imax, int Jmax,
    int Imin_dev, int Jmin_dev, int Imax_dev, int Jmax_dev,
    int NLat, int NLon,
    int dt, int timeMax,
    float sshZeroThreshold,
    float sshArrivalThreshold,
    float sshClipThreshold)
{
  for (int t = 0; t <= timeMax; t += dt) {
    // sea floor topography (mass conservation)
    for (int i = Imin; i <= Imax; i++) {
      for (int j = Jmin; j <= Jmax; j++) {
        int m = idx(j, i);
        if (Node(m, iD) == 0) continue;
        Node(m, iH) = Node(m, iH) - Node(m, iR1) * (
            Node(m, iM) - Node(m - NLat, iM) +
            Node(m, iN) * R6[j] - Node(m - 1, iN) * R6[j - 1]);

        float absH = std::fabs(Node(m, iH));
        if (absH < sshZeroThreshold) Node(m, iH) = 0.0f;
        if (Node(m, iH) > Node(m, iHmax)) Node(m, iHmax) = Node(m, iH);
        if (sshArrivalThreshold && Node(m, iTime) < 0 && absH > sshArrivalThreshold)
          Node(m, iTime) = (float)t;
      }
    }

    // open boundary conditions (height)
    if (Jmin <= 2) {
      for (int i = 2; i <= (NLon - 1); i++) {
        int m = idx(1, i);
        Node(m, iH) = std::sqrt(Node(m, iN) * Node(m, iN) +
            0.25f * (Node(m, iM) + Node(m - NLat, iM)) * (Node(m, iM) + Node(m - NLat, iM))) * C1[i];
        if (Node(m, iN) > 0) Node(m, iH) = -Node(m, iH);
      }
    }
    if (Imin <= 2) {
      for (int j = 2; j <= (NLat - 1); j++) {
        int m = idx(j, 1);
        Node(m, iH) = std::sqrt(Node(m, iM) * Node(m, iM) +
            0.25f * (Node(m, iN) + Node(m - 1, iN)) * (Node(m, iN) + Node(m - 1, iN))) * C2[j];
        if (Node(m, iM) > 0) Node(m, iH) = -Node(m, iH);
      }
    }
    if (Jmax >= (NLat - 1)) {
      for (int i = 2; i <= (NLon - 1); i++) {
        int m = idx(NLat, i);
        Node(m, iH) = std::sqrt(Node(m - 1, iN) * Node(m - 1, iN) +
            0.25f * (Node(m, iM) + Node(m - 1, iM)) * (Node(m, iM) + Node(m - 1, iM))) * C3[i];
        if (Node(m - 1, iN) < 0) Node(m, iH) = -Node(m, iH);
      }
    }
    if (Imax >= (NLon - 1)) {
      for (int j = 2; j <= (NLat - 1); j++) {
        int m = idx(j, NLon);
        Node(m, iH) = std::sqrt(Node(m - NLat, iM) * Node(m - NLat, iM) +
            0.25f * (Node(m, iN) + Node(m - 1, iN)) * (Node(m, iN) + Node(m - 1, iN))) * C4[j];
        if (Node(m - NLat, iM) < 0) Node(m, iH) = -Node(m, iH);
      }
    }
    if (Jmin <= 2) {
      int m = idx(1, 1);
      Node(m, iH) = std::sqrt(Node(m, iM) * Node(m, iM) + Node(m, iN) * Node(m, iN)) * C1[1];
      if (Node(m, iN) > 0) Node(m, iH) = -Node(m, iH);
      m = idx(1, NLon);
      Node(m, iH) = std::sqrt(Node(m - NLat, iM) * Node(m - NLat, iM) + Node(m, iN) * Node(m, iN)) * C1[NLon];
      if (Node(m, iN) > 0) Node(m, iH) = -Node(m, iH);
    }
    if (Jmin >= (NLat - 1)) {
      int m = idx(NLat, 1);
      Node(m, iH) = std::sqrt(Node(m, iM) * Node(m, iM) + Node(m - 1, iN) * Node(m - 1, iN)) * C3[1];
      if (Node(m - 1, iN) < 0) Node(m, iH) = -Node(m, iH);
      m = idx(NLat, NLon);
      Node(m, iH) = std::sqrt(Node(m - NLat, iM) * Node(m - NLat, iM) + Node(m - 1, iN) * Node(m - 1, iN)) * C3[NLon];
      if (Node(m - 1, iN) < 0) Node(m, iH) = -Node(m, iH);
    }

    // moment conservation
    for (int i = Imin; i <= Imax; i++) {
      for (int j = Jmin; j <= Jmax; j++) {
        int m = idx(j, i);
        if ((Node(m, iD) * Node(m + NLat, iD)) != 0)
          Node(m, iM) = Node(m, iM) - Node(m, iR2) * (Node(m + NLat, iH) - Node(m, iH));
        if ((Node(m, iD) * Node(m + 1, iD)) != 0)
          Node(m, iN) = Node(m, iN) - Node(m, iR4) * (Node(m + 1, iH) - Node(m, iH));
      }
    }

    // open boundaries (flux)
    if (Jmin <= 2) {
      for (int i = 1; i <= (NLon - 1); i++) {
        int m = idx(1, i);
        Node(m, iM) = Node(m, iM) - Node(m, iR2) * (Node(m + NLat, iH) - Node(m, iH));
      }
    }
    if (Imin <= 2) {
      for (int j = 1; j <= NLat; j++) {
        int m = idx(j, 1);
        Node(m, iM) = Node(m, iM) - Node(m, iR2) * (Node(m + NLat, iH) - Node(m, iH));
      }
    }
    if (Jmax >= (NLat - 1)) {
      for (int i = 1; i <= (NLon - 1); i++) {
        int m = idx(NLat, i);
        Node(m, iM) = Node(m, iM) - Node(m, iR2) * (Node(m + NLat, iH) - Node(m, iH));
      }
    }
    if (Imin <= 2) {
      for (int j = 1; j <= (NLat - 1); j++) {
        int m = idx(j, 1);
        Node(m, iN) = Node(m, iN) - Node(m, iR4) * (Node(m + 1, iH) - Node(m, iH));
      }
    }
    if (Jmin <= 2) {
      for (int i = 1; i <= NLon; i++) {
        int m = idx(1, i);
        Node(m, iN) = Node(m, iN) - Node(m, iR4) * (Node(m + 1, iH) - Node(m, iH));
      }
    }
    if (Imax >= (NLon - 1)) {
      for (int j = 1; j <= (NLat - 1); j++) {
        int m = idx(j, NLon);
        Node(m, iN) = Node(m, iN) - Node(m, iR4) * (Node(m + 1, iH) - Node(m, iH));
      }
    }

    // calculation area for the next step
    if (Imin > 2) {
      int enlarge = 0;
      for (int j = Jmin; j <= Jmax; j++) {
        if (std::fabs(Node(idx(j, Imin + 2), iH)) > sshClipThreshold) { enlarge = 1; break; }
      }
      if (enlarge) { Imin--; if (Imin < 2) Imin = 2; }
    }
    if (Imax < (NLon - 1)) {
      int enlarge = 0;
      for (int j = Jmin; j <= Jmax; j++) {
        if (std::fabs(Node(idx(j, Imax - 2), iH)) > sshClipThreshold) { enlarge = 1; break; }
      }
      if (enlarge) { Imax++; if (Imax > (NLon - 1)) Imax = NLon - 1; }
    }
    if (Jmin > 2) {
      int enlarge = 0;
      for (int i = Imin; i <= Imax; i++) {
        if (std::fabs(Node(idx(Jmin + 2, i), iH)) > sshClipThreshold) { enlarge = 1; break; }
      }
      if (enlarge) { Jmin--; if (Jmin < 2) Jmin = 2; }
    }
    if (Jmax < (NLat - 1)) {
      int enlarge = 0;
      for (int i = Imin; i <= Imax; i++) {
        if (std::fabs(Node(idx(Jmax - 2, i), iH)) > sshClipThreshold) { enlarge = 1; break; }
      }
      if (enlarge) { Jmax++; if (Jmax > (NLat - 1)) Jmax = NLat - 1; }
    }
  }

  float max_err_h = 0.0f;
  float max_err_hmax = 0.0f;
  float max_ref_hmax = 0.0f;
  bool ok = true;
  // about 10 times the errors measured for the default run (6.5e-6 and 2.4e-6)
  const float tol_h = 7e-5f;
  const float tol_hmax = 2.5e-5f;

  size_t total = (size_t)NLat * NLon;
  for (size_t m = 0; m < total; m++) {
    float ref_h = node[m * MAX_VARS_PER_NODE + iH];
    float dev_h = node_dev[m * MAX_VARS_PER_NODE + iH];
    float err_h = std::fabs(dev_h - ref_h);
    if (!(err_h <= tol_h)) ok = false;
    if (err_h > max_err_h) max_err_h = err_h;

    float ref_hm = node[m * MAX_VARS_PER_NODE + iHmax];
    float dev_hm = node_dev[m * MAX_VARS_PER_NODE + iHmax];
    float err_hm = std::fabs(dev_hm - ref_hm);
    if (!(err_hm <= tol_hmax)) ok = false;
    if (err_hm > max_err_hmax) max_err_hmax = err_hm;
    if (std::fabs(ref_hm) > max_ref_hmax) max_ref_hmax = std::fabs(ref_hm);
  }

  if (!(max_ref_hmax > 0.0f)) ok = false;
  if (Imin_dev != Imin || Imax_dev != Imax || Jmin_dev != Jmin || Jmax_dev != Jmax)
    ok = false;

  if (!ok) {
    printf("Verification failed: max_err_H=%e max_err_Hmax=%e bounds=(%d,%d,%d,%d) ref=(%d,%d,%d,%d)\n",
           max_err_h, max_err_hmax,
           Imin_dev, Imax_dev, Jmin_dev, Jmax_dev, Imin, Imax, Jmin, Jmax);
  }
  return ok;
}

#endif
