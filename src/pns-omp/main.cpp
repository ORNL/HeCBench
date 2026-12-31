/***************************************************************************
 *
 *            (C) Copyright 2007 The Board of Trustees of the
 *                        University of Illinois
 *                         All Rights Reserved
 *
 ***************************************************************************/
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <omp.h>


/*
// Place and Transition are implicitly included in the code
// as the grid is a fixed one
typedef struct {
        float mark;
} Place;

typedef struct {
        int from1, from2;
        int to1, to2;
} Transition;

// this starts from row 0 and col 0
P(r,c)    -> T(r,c)   -> P(r,c+1)  ->
  |            |            |
 \/           \/           \/
T(r+1,c-1)-> P(r+1,c) -> T(r+1,c)  ->
  |            |            |
 \/           \/           \/
P(r+2,c)  -> T(r+2,c) -> P(r+2,c+1)->
  |            |            |
 \/           \/           \/
T(r+3,c-1)-> P(r+3,c) -> T(r+3,c)->
  |            |            |
 \/           \/           \/

*/

#include "rand_gen.cpp"
#include "petri_kernel.cpp"
#include "../pns-cuda/reference.h"

static int N, S, T, NSQUARE2;
uint32 host_mt[MERS_N];

void PetrinetOnDevice(long long &ktime);
void compute_statistics();

float results[4];
float* h_vars;
int* h_maxs;

int main(int argc, char** argv) 
{
  if (argc<4) 
    {
      printf("Usage: %s N S T\n", argv[0]);
      printf("N: the place-transition grid is 2nX2n\n"
             "S: the maximum steps in a trajectory\n"
             "T: number of trajectories\n");
      return -1;
    }

  N = atoi(argv[1]);
  if (N<1)
    return -1;
  S = atoi(argv[2]);
  if (S<1)
    return -1;

  T = atoi(argv[3]);
  if (T<1)
    return -1;

  NSQUARE2 = N*(N+N);

  // T >= block_num
  h_vars = (float*)malloc(T*sizeof(float));
  h_maxs = (int*)malloc(T*sizeof(int));
  
  // compute the simulation on the GPU
  long long ktime = 0;

  auto start = std::chrono::steady_clock::now();

  PetrinetOnDevice(ktime);

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  printf("Total kernel execution time: %.2f s\n", ktime * 1e-9);
  printf("Total device execution time: %.2f s\n", time * 1e-9);

  compute_statistics();

  printf("petri N=%d S=%d T=%d\n", N, S, T);
  printf("mean_vars: %f    var_vars: %f\n", results[0], results[1]);
  printf("mean_maxs: %f    var_maxs: %f\n", results[2], results[3]);

  const int unit_size = NSQUARE2*(sizeof(int)+sizeof(char))+
    sizeof(float)+sizeof(int);
  bool ok = verify(h_vars, h_maxs, N, S, T, MAX_DEVICE_MEM/unit_size);
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(h_vars);
  free(h_maxs);

  return ok ? 0 : 1;
}

void compute_statistics() 
{
  float sum = 0;
  float sum_vars = 0;
  float sum_max = 0;
  float sum_max_vars = 0;
  int i;
  for (i=0; i<T; i++) 
    {
      sum += h_vars[i];
      sum_vars += h_vars[i]*h_vars[i];
      sum_max += h_maxs[i];
      sum_max_vars += h_maxs[i]*h_maxs[i];
    }
  results[0] = sum/T;
  results[1] = sum_vars/T - results[0]*results[0];
  results[2] = sum_max/T;
  results[3] = sum_max_vars/T - results[2]*results[2];
}

void PetrinetOnDevice(long long &time)
{
  // Allocate memory
  int i;
  int unit_size = NSQUARE2*(sizeof(int)+sizeof(char))+sizeof(float)+sizeof(int);
  int block_num = MAX_DEVICE_MEM/unit_size;

  printf("Number of thread blocks: %d\n", block_num);

  const int places_size_byte = (unit_size - sizeof(float) - sizeof(int))*block_num;
  const int places_size_word =  places_size_byte / sizeof(int);
  int* g_places = (int*) malloc (places_size_byte);
  float* g_vars = (float*) malloc (block_num*sizeof(float));
  int* g_maxs = (int*) malloc (block_num*sizeof(int));

  int *p_hmaxs = h_maxs;
  float *p_hvars = h_vars;
  
  #pragma omp target data map (alloc: g_vars[0:block_num], \
                                      g_maxs[0:block_num], \
                                      g_places[0:places_size_word])
  {
    // Launch the device computation threads!
    for (i = 0; i<T-block_num; i+=block_num) {
      auto start = std::chrono::steady_clock::now();

      #pragma omp target teams num_teams(block_num)
      {
        uint32 mt [MERS_N];
        #pragma omp parallel num_threads(256)
        {
          PetrinetKernel(mt, g_places, g_vars, g_maxs, N, S, 5489*(i+1));
        }
      }

      auto end = std::chrono::steady_clock::now();
      time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

      #pragma omp target update from (g_maxs[0:block_num])
      #pragma omp target update from (g_vars[0:block_num])
      memcpy(p_hmaxs, g_maxs, block_num*sizeof(int));
      memcpy(p_hvars, g_vars, block_num*sizeof(float));

      p_hmaxs += block_num;
      p_hvars += block_num;
    }
          
    auto start = std::chrono::steady_clock::now();

    #pragma omp target teams num_teams(T-i)
    {
      uint32 mt [MERS_N];
      #pragma omp parallel num_threads(256)
      {
        PetrinetKernel(mt, g_places, g_vars, g_maxs, N, S, 5489*(i+1));
      }
    }

    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    #pragma omp target update from (g_maxs[0:T-i])
    #pragma omp target update from (g_vars[0:T-i])
    memcpy(p_hmaxs, g_maxs, (T-i)*sizeof(int));
    memcpy(p_hvars, g_vars, (T-i)*sizeof(float));
  }

  free(g_places);
  free(g_vars);
  free(g_maxs);
}
