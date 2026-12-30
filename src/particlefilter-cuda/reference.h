#ifndef REFERENCE_H
#define REFERENCE_H

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <vector>

// Final state of the filter: particle positions, likelihoods, normalized weights
struct Particles
{
  std::vector<float> x, y, l, w;
};

// Next value of the generator of the kernels. The multiplication wraps around.
static float reference_randu(int &seed)
{
  seed = (int)(1103515245u * (unsigned)seed + 12345u) % INT_MAX;
  return std::fabs(seed / (float)INT_MAX);
}

static float reference_randn(int &seed)
{
  const float u = reference_randu(seed);
  const float v = reference_randu(seed);
  return std::sqrt(-2.0f * std::log(u)) * std::cos(2.0f * 3.1415926535897932f * v);
}

// Serial version of the kernels. Single precision is kept because the rounding
// of the CDF decides which particles are resampled.
static Particles reference(const unsigned char* I, int IszX, int IszY, int Nfr,
                           std::vector<int> seed, int Nparticles)
{
  // offsets of the pixels of a disk with radius 5
  std::vector<int> dx, dy;
  for (int i = -4; i <= 4; i++)
    for (int j = -4; j <= 4; j++)
      if (i * i + j * j < 25) { dx.push_back(i); dy.push_back(j); }
  const int ones = dx.size();
  const int max_size = IszX * IszY * Nfr;

  Particles p;
  p.x.resize(Nparticles);
  p.y.resize(Nparticles);
  p.l.resize(Nparticles);
  p.w.resize(Nparticles);
  std::vector<float> xj(Nparticles, IszY / 2), yj(Nparticles, IszX / 2);
  std::vector<float> cdf(Nparticles);

  for (int k = 1; k < Nfr; k++)
  {
    float max_l = -INFINITY;
    for (int i = 0; i < Nparticles; i++)
    {
      p.x[i] = xj[i] + (1.0f + 5.0f * reference_randn(seed[i]));
      p.y[i] = yj[i] + (-2.0f + 2.0f * reference_randn(seed[i]));
      const int cx = p.x[i], cy = p.y[i]; // the kernels truncate
      float sum = 0;
      for (int n = 0; n < ones; n++)
      {
        int ind = std::abs(((cx + dx[n]) * IszY + cy + dy[n]) * Nfr + k);
        if (ind >= max_size) ind = 0;
        const int v = I[ind];
        sum += ((v - 100) * (v - 100) - (v - 228) * (v - 228)) / 50.0f;
      }
      p.l[i] = sum / ones - 300.0f;
      max_l = std::max(max_l, p.l[i]);
    }

    double sum = 0;
    for (int i = 0; i < Nparticles; i++) sum += std::exp(p.l[i] - max_l);
    for (int i = 0; i < Nparticles; i++)
    {
      p.w[i] = std::exp(p.l[i] - max_l) / (float)sum;
      cdf[i] = i == 0 ? p.w[0] : p.w[i] + cdf[i - 1];
    }

    const float u0 = 1.0f / Nparticles * reference_randn(seed[0]);
    for (int i = 0; i < Nparticles; i++)
    {
      // first particle whose CDF is not below u
      const float u = i == 0 ? u0 : u0 + i / (float)Nparticles;
      const int j = std::min<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin(),
                                  Nparticles - 1);
      xj[i] = p.x[j];
      yj[i] = p.y[j];
    }
  }
  return p;
}

// Compare the final particles of the device with the serial version. The
// generator uses integers, so both follow the same particles. Rounding can
// change the pixel or the resampled index of a few particles.
static bool verify(const Particles &result, const unsigned char* I, int IszX, int IszY,
                   int Nfr, const std::vector<int> &seed, int Nparticles)
{
  const Particles ref = reference(I, IszX, IszY, Nfr, seed, Nparticles);
  int different = 0;
  double sum = 0, err_xy = 0, err_l = 0, err_w = 0; // errors of the particles that agree
  for (int i = 0; i < Nparticles; i++)
  {
    const double dx = std::fabs(result.x[i] - ref.x[i]);
    const double dy = std::fabs(result.y[i] - ref.y[i]);
    // One pixel can hold almost all of the weight, so an error in the likelihood
    // does not have to show in the weights
    const double dl = std::fabs(result.l[i] - ref.l[i]);
    // relative error; weights below 1e-30 may be flushed to zero
    const double dw = std::fabs(result.w[i] - ref.w[i]) / std::max(ref.w[i], 1e-30f);
    sum += ref.w[i];
    // the comparisons are false for NaN
    if (dx <= 1e-3 && dy <= 1e-3 && dl <= 1e-3 && dw <= 1e-3)
    {
      err_xy = std::max(err_xy, std::max(dx, dy));
      err_l = std::max(err_l, dl);
      err_w = std::max(err_w, dw);
    }
    else
      different++;
  }
  const bool ok = std::fabs(sum - 1) < 1e-3 && different <= 1 + Nparticles / 1000;
  printf("Particles that differ from the reference: %d of %d\n", different, Nparticles);
  printf("Largest error of the others: position %.3g, likelihood %.3g, weight (relative) %.3g\n",
         err_xy, err_l, err_w);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok;
}
#endif
