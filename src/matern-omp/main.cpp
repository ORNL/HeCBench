#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <omp.h>
#include "reference.h"

//
// Assumption
// There are many more evaluation (target) points than sources for the subsequent code.
//
// matern_kernel:  one team per target; the sources are reduced by the threads
//                 of the team. Not used by main(), kept for reference.
// matern_kernel2: mirrors the CUDA, HIP and SYCL kernels. Each team evaluates a
//                 small chunk of SX target points and all source points, staging
//                 the data in team-local arrays.
// matern_kernel3: one thread per target point. Each thread loops over all the
//                 sources, so no team-local arrays or barriers are needed.
//
// The kernels do not copy the results back; the caller does.
//
void matern_kernel (
  const int ntargets,
  const float l,
  const float *__restrict sources,
  const float *__restrict targets,
  const float *__restrict weights,
        float *__restrict result)

{
  #pragma omp target teams distribute thread_limit(SX*64)
  for (int t = 0; t < ntargets; t++) {
    float sum = 0.f;
    #pragma omp parallel for reduction(+:sum)
    for (int s = 0; s < nsources; s++) {
      float squared_diff = 0.f;
      for (int i = 0; i < 3; i++) {
        squared_diff += (sources[s*3+i] - targets[t*3+i]) *
                        (sources[s*3+i] - targets[t*3+i]);
      }
      float diff = sqrtf(squared_diff);
      sum += (1.f + sqrtf(5.f) * diff / l + 5.f * squared_diff / (3.f * l * l)) *  
             expf(-sqrtf(5.f) * diff  / l) * weights[s];
    }
    result[t] = sum;
  }
}

void matern_kernel2 (
  const int ntargets,
  const float l,
  const float *__restrict sources,
  const float *__restrict targets,
  const float *__restrict weights,
        float *__restrict result)

{
  const int teams = (ntargets + SX - 1) / SX;

  // SY is a known value less than 64
  #pragma omp target teams num_teams(teams) thread_limit(SX*64)
  {
    float local_result[SX * SY];
    float local_targets[SX * 3];
    float local_sources[SY * 3];
    float local_weights[SY];

    #pragma omp parallel
    {
      // The implementation may run fewer than thread_limit threads (nvc++ runs
      // fewer than SX*SY threads here), so every phase strides over its range
      // rather than assuming one thread per (target, source) pair.
      const int tid = omp_get_thread_num();
      const int nthreads = omp_get_num_threads();
      const int tbase = omp_get_team_num() * SX; // first target of this team

      for (int i = tid; i < SX * 3; i += nthreads) {
        int px = tbase + i / 3; // range [0:ntargets)
        if (px < ntargets)
          local_targets[i] = targets[px * 3 + i % 3];
      }

      for (int i = tid; i < SY * 3; i += nthreads)
        local_sources[i] = sources[i];

      for (int i = tid; i < SY; i += nthreads)
        local_weights[i] = weights[i];

      #pragma omp barrier

      for (int i = tid; i < SX * SY; i += nthreads) {
        int tx = i % SX;
        int ty = i / SX;
        int px = tbase + tx; // range [0:ntargets)

        if (px < ntargets) {
          float squared_diff = 0.f;

          for (int k = 0; k < 3; k++) {
            squared_diff += (local_targets[tx * 3 + k] - local_sources[ty * 3 + k]) *
                            (local_targets[tx * 3 + k] - local_sources[ty * 3 + k]);
          }
          float diff = sqrtf(squared_diff);

          local_result[tx * SY + ty] =
            (1.f + sqrtf(5.f) * diff / l + 5.f * squared_diff / (3.f * l * l)) *
            expf(-sqrtf(5.f) * diff / l) * local_weights[ty];
        }
      }

      #pragma omp barrier

      for (int tx = tid; tx < SX; tx += nthreads) {
        int px = tbase + tx;
        if (px < ntargets) {
          float res = 0.f;
          for (int k = 0; k < SY; k++)
            res += local_result[tx * SY + k];
          result[px] = res;
        }
      }
    }
  }
}

void matern_kernel3 (
  const int ntargets,
  const float l,
  const float *__restrict sources,
  const float *__restrict targets,
  const float *__restrict weights,
        float *__restrict result)

{
  // All threads read the same small set of sources and weights. The result
  // does not depend on the number of threads the implementation provides.
  #pragma omp target teams distribute parallel for thread_limit(256)
  for (int t = 0; t < ntargets; t++) {
    const float tx = targets[t * 3];
    const float ty = targets[t * 3 + 1];
    const float tz = targets[t * 3 + 2];
    float sum = 0.f;
    for (int s = 0; s < nsources; s++) {
      const float dx = sources[s * 3] - tx;
      const float dy = sources[s * 3 + 1] - ty;
      const float dz = sources[s * 3 + 2] - tz;
      float squared_diff = 0.f;
      squared_diff += dx * dx;
      squared_diff += dy * dy;
      squared_diff += dz * dz;
      float diff = sqrtf(squared_diff);
      sum += (1.f + sqrtf(5.f) * diff / l + 5.f * squared_diff / (3.f * l * l)) *
             expf(-sqrtf(5.f) * diff / l) * weights[s];
    }
    result[t] = sum;
  }
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <number of points> <repeat>\n", argv[0]);
    return 1;
  }
  const int npoints = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  const int source_size = nsources * 3;  // (x,y,z) coordinates in a 3D grid
  const int source_size_byte = source_size * sizeof(float);

  const int weight_size = nsources;
  const int weight_size_byte = weight_size * sizeof(float);

  const int ntargets = npoints * npoints * npoints;
  const int target_size = ntargets * 3;
  const int target_size_byte = target_size * sizeof(float);

  const int result_size = ntargets;
  const int result_size_byte = ntargets * sizeof(float);

  float *sources = (float*) malloc (source_size_byte);
  float *targets = (float*) malloc (target_size_byte);
  float *weights = (float*) malloc (weight_size_byte);
  float *result = (float*) malloc (result_size_byte);
  float *result_ref = (float*) malloc (result_size_byte);

  srand(123);
  for (int i = 0; i < source_size; i++)
    sources[i] = rand() / (float)RAND_MAX;

  for (int i = 0; i < weight_size; i++)
    weights[i] = rand() / (float)RAND_MAX;

  for (int i = 0; i < target_size; i++) 
    targets[i] = rand() / (float)RAND_MAX;

  #pragma omp target data map(to: sources[0:source_size],\
                                  weights[0:weight_size],\
                                  targets[0:target_size]) \
                          map(alloc: result[0:result_size])
  {
    float l = 0.1f; // length scale lower bound

    // quickly verify the results using a small problem size
    const int ntargets_small = std::min(ntargets, 16*16*16);
    printf("------------------------------------------------------------\n");
    printf("Verifying the kernel results for %d targets\n", ntargets_small);
    printf("------------------------------------------------------------\n");

    while (l <= 1e5f) {
      matern_kernel_reference(nsources, ntargets_small, l, sources, targets, weights, result_ref);

      for (int k = 2; k <= 3; k++) {
        if (k == 2)
          matern_kernel2(ntargets_small, l, sources, targets, weights, result);
        else
          matern_kernel3(ntargets_small, l, sources, targets, weights, result);

        #pragma omp target update from(result[0:ntargets_small])

        bool ok = true;
        for (int i = 0; i < ntargets_small; i++) {
          if (!(fabsf(result[i] - result_ref[i]) <= 1e-3f)) {
            printf("@%d actual=%f expected=%f\n", i, result[i] , result_ref[i]);
            ok = false;
            break;
          }
        }
        printf("Length scale = %.1e kernel%d check = %s\n", l, k, ok ? "PASS" : "FAIL");
      }
      l = l * 10.f;
    }

    printf("--------------------------------------------------------------------\n");
    printf("Timing the kernel execution with the problem size (%d cube)\n", npoints);
    printf("--------------------------------------------------------------------\n");

    // The results are not copied back to the host inside the timed regions.
    l = 0.1f;
    while (l <= 1e5f) {
      printf("Warmup..\n");
      for (int i = 0; i < repeat; i++) {
        matern_kernel2(ntargets, l, sources, targets, weights, result);
        matern_kernel3(ntargets, l, sources, targets, weights, result);
      }

      auto start = std::chrono::steady_clock::now();

      for (int i = 0; i < repeat; i++) {
        matern_kernel2(ntargets, l, sources, targets, weights, result);
      }

      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Length scale = %.1e ", l);
      printf("Average kernel2 execution time: %f (us)\n", (time * 1e-3f) / repeat);

      start = std::chrono::steady_clock::now();

      for (int i = 0; i < repeat; i++) {
        matern_kernel3(ntargets, l, sources, targets, weights, result);
      }

      end = std::chrono::steady_clock::now();
      time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Length scale = %.1e ", l);
      printf("Average kernel3 execution time: %f (us)\n", (time * 1e-3f) / repeat);

      l = l * 10.f;
    }
  }

  free(sources);
  free(weights);
  free(targets);
  free(result);
  free(result_ref);
  return 0;
}
