#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <omp.h>

#include "../fhd-cuda/reference.h"

#define CHUNK_S 4096

int main(int argc, char* argv[]) {
  if (argc != 4) {
    printf("Usage: %s <#samples> <#voxels> <verify>\n", argv[0]);
    exit(1);
  }
  const int samples = atoi(argv[1]); // in the order of 100000
  const int voxels = atoi(argv[2]);  // cube(128)/2097152
  const int verify = atoi(argv[3]);
  const int sampleSize = samples * sizeof(float);
  const int voxelSize = voxels * sizeof(float);

  float *h_rmu = (float*) malloc (voxelSize);
  float *h_imu = (float*) malloc (voxelSize);
  float *h_kx = (float*) malloc (voxelSize);
  float *h_ky = (float*) malloc (voxelSize);
  float *h_kz = (float*) malloc (voxelSize);

  float *h_rfhd = (float*) malloc (sampleSize);
  float *h_ifhd = (float*) malloc (sampleSize);
  float *h_x = (float*) malloc (sampleSize);
  float *h_y = (float*) malloc (sampleSize);
  float *h_z = (float*) malloc (sampleSize);

  // For device results
  float *rfhd = (float*) malloc (sampleSize);
  float *ifhd = (float*) malloc (sampleSize);

  srand(2);
  for (int i = 0; i < samples; i++) {
    rfhd[i] = h_rfhd[i] = (float)i/samples;
    ifhd[i] = h_ifhd[i] = (float)i/samples;
    h_x[i] = 0.3f + (rand()%2 ? 0.1 : -0.1);
    h_y[i] = 0.2f + (rand()%2 ? 0.1 : -0.1);
    h_z[i] = 0.1f + (rand()%2 ? 0.1 : -0.1);
  }

  for (int i = 0; i < voxels; i++) {
    h_rmu[i] = (float)i/voxels;
    h_imu[i] = (float)i/voxels;
    h_kx[i] = 0.1f + (rand()%2 ? 0.1 : -0.1);
    h_ky[i] = 0.2f + (rand()%2 ? 0.1 : -0.1);
    h_kz[i] = 0.3f + (rand()%2 ? 0.1 : -0.1);
  }

  printf("Run FHd on a device\n");

  #pragma omp target data map(to: h_rmu[0:voxels],\
                                  h_imu[0:voxels],\
                                  h_kx[0:voxels],\
                                  h_ky[0:voxels],\
                                  h_kz[0:voxels],\
                                  h_x[0:samples],\
                                  h_y[0:samples],\
                                  h_z[0:samples]) \
                          map(tofrom: rfhd[0:samples],\
                                      ifhd[0:samples])
  {
    auto start = std::chrono::steady_clock::now();

    #pragma omp target teams distribute parallel for
    for (int n = 0; n < samples; n++) {
      float r = rfhd[n];
      float i = ifhd[n];
      float xn = h_x[n];
      float yn = h_y[n];
      float zn = h_z[n];
      // Use simd instead of nested parallel for simd inside target teams distribute parallel for:
      // nested parallel for simd causes nvc++ to hang at compile time and AMD clang to produce
      // intermittent wrong results or GPU memory access faults.
      #pragma omp simd reduction(+:r,i)
      for (int m = 0; m < voxels; m++) {
        float e = 2.f * (float)M_PI * 
                  (h_kx[m] * xn + h_ky[m] * yn + h_kz[m] * zn);
        float c = cosf(e);
        float s = sinf(e);
        r += h_rmu[m] * c - h_imu[m] * s;
        i += h_imu[m] * c + h_rmu[m] * s;
      }
      rfhd[n] = r;
      ifhd[n] = i;   
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Device execution time %f (s)\n", time * 1e-9f);
  }
  
  bool ok = true;
  if (verify) {
    ok = verify_fhd(samples, voxels, h_rmu, h_imu, h_kx, h_ky, h_kz,
                    h_x, h_y, h_z, rfhd, ifhd);
  }
 
  free(h_rmu);
  free(h_imu);
  free(h_kx);
  free(h_ky);
  free(h_kz);
  free(h_rfhd);
  free(h_ifhd);
  free(rfhd);
  free(ifhd);
  free(h_x);
  free(h_y);
  free(h_z);

  return ok ? 0 : 1;
}
