// OpenACC (no acc barrier) version of the uploaded OpenMP sosfilt code
// Strategy:
//   - 1 gang  <=> 1 OpenMP team (signal)
//   - 1 vector lane <=> 1 OpenMP thread (section)
//   - Remove barriers by double-buffering s_out (prev/next) and swapping each step
//
// This keeps parallelism (gang/vector) and avoids acc barrier (unsupported by nvc++).

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>

#include <openacc.h>
#include "reference.h"

///////////////////////////////////////////////////////////////////////////////
//                                SOSFILT                                    //
///////////////////////////////////////////////////////////////////////////////
#define MAX_THREADS 256
#define THREADS 64

template<typename T, int shared_mem_size>
void sosfilt(
    const int n_signals,
    const int n_samples,
    const int n_sections,
    const int zi_width,
    const T *__restrict__ sos,
    const T *__restrict__ zi,
          T *__restrict__ x_in)
{
  // teams/threads <=> gangs/vectors
#pragma acc parallel num_gangs(n_signals) vector_length(THREADS) default(present)
  {
#pragma acc loop gang
    for (int ty = 0; ty < n_signals; ty++) {

      // gang-local scratch (acts like team shared memory)
      T smem[shared_mem_size];

      // Double-buffer s_out
      T *s_out0 = smem;                 // [0 .. n_sections-1]
      T *s_out1 = &s_out0[n_sections];  // [n_sections .. 2*n_sections-1]
      T *s_zi   = &s_out1[n_sections];  // matches OpenMP layout after expanding
      T *s_sos  = &s_zi[n_sections * zi_width];

      // Reset both s_out buffers, load zi, load sos
#pragma acc loop vector
      for (int tx = 0; tx < THREADS; tx++) {
        if (tx < n_sections) {
          s_out0[tx] = (T)0;
          s_out1[tx] = (T)0;

          for (int i = 0; i < zi_width; i++) {
            s_zi[tx * zi_width + i] =
              zi[ty * n_sections * zi_width + tx * zi_width + i];
          }

#pragma acc loop seq
          for (int i = 0; i < sos_width; i++) {
            s_sos[tx * sos_width + i] = sos[tx * sos_width + i];
          }
        }
      }
      // No barrier needed here: end of the vector loop is a convergence point.

      const int load_size   = n_sections - 1;
      const int unload_size = n_samples - load_size;

      // step counter for selecting prev/next buffers consistently across phases
      int step = 0;

      // -----------------------------
      // Loading phase
      // -----------------------------
      for (int n = 0; n < load_size; n++, step++) {
        T *prev = (step & 1) ? s_out1 : s_out0;
        T *next = (step & 1) ? s_out0 : s_out1;

#pragma acc loop vector
        for (int tx = 0; tx < THREADS; tx++) {
          if (tx < n_sections) {

            T x_n = (tx == 0) ? x_in[ty * n_samples + n] : prev[tx - 1];

            T temp = s_sos[tx * sos_width + 0] * x_n + s_zi[tx * zi_width + 0];

            s_zi[tx * zi_width + 0] =
              s_sos[tx * sos_width + 1] * x_n
              - s_sos[tx * sos_width + 4] * temp
              + s_zi[tx * zi_width + 1];

            s_zi[tx * zi_width + 1] =
              s_sos[tx * sos_width + 2] * x_n
              - s_sos[tx * sos_width + 5] * temp;

            // Loading updates s_out for all tx (OpenMP: s_out[tx] = temp)
            next[tx] = temp;
          }
        }
        // No barrier: all reads are from prev, all writes go to next.
      }

      // -----------------------------
      // Processing phase
      // -----------------------------
      for (int n = load_size; n < n_samples; n++, step++) {
        T *prev = (step & 1) ? s_out1 : s_out0;
        T *next = (step & 1) ? s_out0 : s_out1;

#pragma acc loop vector
        for (int tx = 0; tx < THREADS; tx++) {
          if (tx < n_sections) {

            T x_n = (tx == 0) ? x_in[ty * n_samples + n] : prev[tx - 1];

            T temp = s_sos[tx * sos_width + 0] * x_n + s_zi[tx * zi_width + 0];

            s_zi[tx * zi_width + 0] =
              s_sos[tx * sos_width + 1] * x_n
              - s_sos[tx * sos_width + 4] * temp
              + s_zi[tx * zi_width + 1];

            s_zi[tx * zi_width + 1] =
              s_sos[tx * sos_width + 2] * x_n
              - s_sos[tx * sos_width + 5] * temp;

            if (tx < load_size) {
              // OpenMP: s_out[tx] = temp
              next[tx] = temp;
            } else {
              // OpenMP: s_out[tx] NOT written -> keep previous value
              next[tx] = prev[tx];
              x_in[ty * n_samples + (n - load_size)] = temp;
            }
          }
        }
      }

      // -----------------------------
      // Unloading phase
      // -----------------------------
      for (int n = 0; n < n_sections; n++, step++) {
        T *prev = (step & 1) ? s_out1 : s_out0;
        T *next = (step & 1) ? s_out0 : s_out1;

#pragma acc loop vector
        for (int tx = 0; tx < THREADS; tx++) {
          if (tx < n_sections) {

            if (tx > n) {
              T x_n = prev[tx - 1];

              T temp = s_sos[tx * sos_width + 0] * x_n + s_zi[tx * zi_width + 0];

              s_zi[tx * zi_width + 0] =
                s_sos[tx * sos_width + 1] * x_n
                - s_sos[tx * sos_width + 4] * temp
                + s_zi[tx * zi_width + 1];

              s_zi[tx * zi_width + 1] =
                s_sos[tx * sos_width + 2] * x_n
                - s_sos[tx * sos_width + 5] * temp;

              if (tx < load_size) {
                next[tx] = temp;
              } else {
                next[tx] = prev[tx];
                x_in[ty * n_samples + (n + unload_size)] = temp;
              }
            } else {
              // OpenMP: if(tx>n) else does nothing -> keep value
              next[tx] = prev[tx];
            }
          }
        }
      }

    } // ty
  }   // acc parallel
}

template <typename T>
void filtering (const int repeat, const int n_signals, const int n_samples,
                const int n_sections, const int zi_width)
{
  // the number of second-order sections must be less than max threads per block
  assert(MAX_THREADS >= n_sections);

  // The number of samples must be greater than or equal to the number of sections
  assert(n_samples >= n_sections);

  // randomize input data
  srand(2);

  const int blocks = n_signals;

  // Second-order section digital filter
  const int sos_size = n_sections * sos_width ;

  T* sos = (T*) malloc (sizeof(T) * sos_size);
  for (int i = 0; i < n_sections; i++)
    for (int j = 0; j < sos_width; j++)
      sos[i*sos_width+j] = (T)1 ; // for test

  // initial  conditions
  const int z_size = n_sections * blocks * zi_width;
  T* zi = (T*) malloc (sizeof(T) * z_size);
  for (int i = 0; i < z_size; i++) zi[i] = (T)1; // for test

  // input signals
  const int x_size = n_signals * n_samples;
  T* x_in = (T*) malloc (sizeof(T) * x_size);
  T* x_ref = (T*) malloc (sizeof(T) * x_size);
  for (int i = 0; i < n_signals; i++)
    for (int j = 0; j < n_samples; j++)
      x_ref[i*n_samples+j] = x_in[i*n_samples+j] = (T)std::sin(2*3.14*(i+1+j));


  // s_out is double-buffered, so it takes 2*THREADS elements
#ifdef DEBUG
  const int shared_mem_size = 2*THREADS + THREADS*2*2 + THREADS*sos_width;
#else
  const int shared_mem_size = 2*THREADS + THREADS*8*2 + THREADS*sos_width;
#endif

  #pragma acc data copyin(sos[0:sos_size], zi[0:z_size], x_in[0:x_size])
  {
    // warmup and validate
    for (int n = 0; n < 30; n++) {
      sosfilt<T, shared_mem_size>(
        n_signals,
        n_samples,
        n_sections,
        zi_width,
        sos,
        zi,
        x_in);

      reference<T>(
        n_signals,
        n_samples,
        n_sections,
        zi_width,
        sos,
        zi,
        x_ref);
    }

    #pragma acc update host (x_in[0:x_size])
    bool ok = compare_results<T>(x_ref, x_in, n_signals * n_samples, 1e-4, 1e-4);

    printf("%s\n", ok ? "PASS" : "FAIL");

    auto start = std::chrono::steady_clock::now();

    for (int n = 0; n < repeat; n++) {
      sosfilt<T, shared_mem_size>(
        n_signals,
        n_samples,
        n_sections,
        zi_width,
        sos,
        zi,
        x_in);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %lf (s)\n", time * 1e-9 / repeat);
  }

  free(x_in);
  free(x_ref);
  free(sos);
  free(zi);
}

int main(int argc, char** argv)
{
  if (argc != 2)
  {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);
  const int numSections = THREADS;

#ifdef DEBUG
  const int numSignals = 2;
  const int numSamples = THREADS+1;
#else
  // shared memory size depends on numSignals, so it may cause kernel launch failure
  const int numSignals = 8;
  const int numSamples = 1000000;
#endif

  const int zi_width = 2;

  printf("Single-precision second-order-section filtering of digital signals\n");
  filtering<float>(repeat, numSignals, numSamples, numSections, zi_width);

  printf("Double-precision second-order-section filtering of digital signals\n");
  filtering<double>(repeat, numSignals, numSamples, numSections, zi_width);
  return 0;
}
