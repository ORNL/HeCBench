#ifndef REFERENCE_H
#define REFERENCE_H

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <vector>

// Sequential replay of one trajectory. The generator is seeded in the same way
// as on the device, so the same transitions are selected in each step.
// A batch of transitions fires simultaneously: the enabled ones are found from
// the marks before the batch, and of two transitions competing for the same
// place, the one whose row has the parity of the step is kept.
class PetriReference {
  int N, rows, size;
  std::vector<int> marks;
  std::vector<char> enabled;
  std::vector<int> fired;
  unsigned int state[624];

  int place(int r, int c) const {
    return ((r + rows) % rows) * N + (c + N) % N;
  }
  // the places of transition (r,c); rows are shifted by one column alternately
  int above(int r, int c) const { return place(r-1, c + (r & 1)); }
  int left (int r, int c) const { return place(r, c); }
  int below(int r, int c) const { return place(r+1, c + (r & 1)); }
  int right(int r, int c) const { return place(r, c+1); }

  // MT19937 without tempering
  void next_state() {
    for (int i = 0; i < 624; i++) {
      unsigned int y = (state[i] & 0x80000000u) | (state[(i+1) % 624] & 0x7fffffffu);
      state[i] = state[(i+397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908B0DFu : 0u);
    }
  }

  void fire(const unsigned int *draws, int count, int step) {
    for (int k = 0; k < count; k++) {
      int t = draws[k] % (unsigned int)size;
      enabled[t] = marks[above(t/N, t%N)] > 0 && marks[left(t/N, t%N)] > 0;
    }
    fired.clear();
    for (int k = 0; k < count; k++) {
      int t = draws[k] % (unsigned int)size;
      if (enabled[t] != 1) continue;
      int r = t / N, c = t % N;
      // the transitions that take a token from the same places
      int t1 = above(r, c);
      int t2 = place(r+1, c - 1 + (r & 1));
      if ((step & 1) == (r & 1) || (!enabled[t1] && !enabled[t2])) {
        fired.push_back(t);
        enabled[t] = 2; // fires once
      }
    }
    for (int t : fired) {
      int r = t / N, c = t % N;
      marks[above(r, c)]--;
      marks[left(r, c)]--;
      marks[below(r, c)]++;
      marks[right(r, c)]++;
    }
    for (int k = 0; k < count; k++) {
      int t = draws[k] % (unsigned int)size;
      enabled[t] = 0;
    }
  }

public:
  PetriReference(int n) : N(n), rows(2*n), size(2*n*n), marks(size), enabled(size) {}

  void run(unsigned int seed, int max_steps, float &var, int &max) {
    marks.assign(size, 1);
    enabled.assign(size, 0);
    state[0] = seed;
    for (int i = 1; i < 624; i++)
      state[i] = 1812433253u * (state[i-1] ^ (state[i-1] >> 30)) + i;

    for (int step = 0; step < max_steps; step += 312) {
      next_state();
      fire(state, 256, step+7);
      fire(state+256, 256, step+11);
      fire(state+512, 112, step+13);
    }

    double sum = 0;
    max = 0;
    for (int m : marks) {
      sum += (double)m * m;
      if (m > max) max = m;
    }
    var = (float)(sum / size - 1);
  }
};

// Bounds are checked for all the trajectories, and up to 1000 of them,
// evenly spaced from the first to the last one, are compared with the reference.
// block_num: the number of trajectories simulated by a kernel launch
inline bool verify(const float *vars, const int *maxs, int N, int S, int T, int block_num)
{
  // The number of tokens is constant, so the mean mark is one, and
  // 0 <= E(X^2)-1 <= max-1. The device rounds the division and the subtraction.
  const float eps = 4 * FLT_EPSILON;
  int bad_bounds = 0;
  for (int j = 0; j < T; j++) {
    // written such that a NaN is out of bounds
    unsigned int bits;
    memcpy(&bits, &vars[j], sizeof(bits));
    bool finite = (bits & 0x7f800000u) != 0x7f800000u;
    if (!finite || maxs[j] < 1 || vars[j] < -eps || vars[j] > maxs[j]-1 + eps*maxs[j])
      bad_bounds++;
  }

  const int samples = T < 1000 ? T : 1000;
  PetriReference ref(N);
  int bad_vars = 0, bad_maxs = 0;
  for (int k = 0; k < samples; k++) {
    int j = samples == 1 ? 0 : (int)((long long)k * (T-1) / (samples-1));
    int first = j / block_num * block_num; // first trajectory of the launch
    float var;
    int max;
    ref.run(5489u*(first+1) + (j-first), S, var, max);
    if (!(fabsf(vars[j] - var) <= eps * (var+1))) bad_vars++;
    if (maxs[j] != max) bad_maxs++;
  }

  printf("Trajectories out of bounds: %d of %d\n", bad_bounds, T);
  printf("Trajectories different from the reference: vars %d, maxs %d of %d\n",
         bad_vars, bad_maxs, samples);
  return bad_bounds == 0 && bad_vars == 0 && bad_maxs == 0;
}

#endif
