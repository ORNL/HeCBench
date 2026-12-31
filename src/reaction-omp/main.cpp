#include <chrono>
#include <random>
#include <new>
#include <omp.h>
#include "util.h"
#include "../reaction-cuda/reference.h"
#include "kernels.cpp"

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <timesteps>\n", argv[0]);
    return 1;
  }
  unsigned int timesteps = atoi(argv[1]);

  unsigned int mx = 128;
  unsigned int my = 128;
  unsigned int mz = 128;
  unsigned int ncells = mx * my * mz;
  unsigned int pencils = 2;
  bool zeroflux = true;

  // reaction settings of kinetic system
  float Da = 0.16;            // diffusion constant of A
  float Db = 0.08;            // diffusion constant of B
  float dt = 0.25;            // temporal discretization
  float dx = 0.5;             // spatial discretization

  // generalized kinetic parameters
  float c1 = 0.0392;
  float c2 = 0.0649;

  printf("Starting time-integration\n");
  // build initial concentrations
  printf("Constructing initial concentrations...\n");
  // concentration of components A and B
  float* a = new float[ncells];
  float* b = new float[ncells];
  float* dx2 = (float*) calloc (ncells, sizeof(float));
  float* dy2 = (float*) calloc (ncells, sizeof(float));
  float* dz2 = (float*) calloc (ncells, sizeof(float));
  float* ra = (float*) calloc (ncells, sizeof(float));
  float* rb = (float*) calloc (ncells, sizeof(float));
  float* da = (float*) calloc (ncells, sizeof(float));
  float* db = (float*) calloc (ncells, sizeof(float));

  build_input_central_cube(ncells, mx, my, mz, a, b, 1.0f, 0.0f, 0.5f, 0.25f, 0.05f);
  float* init_a = new float[ncells];
  float* init_b = new float[ncells];
  memcpy(init_a, a, ncells * sizeof(float));
  memcpy(init_b, b, ncells * sizeof(float));
  bool ok = true;

#pragma omp target data map (to: a[0:ncells], b[0:ncells]) \
                        map (to: dx2[0:ncells], dy2[0:ncells], dz2[0:ncells], \
                                 ra[0:ncells], rb[0:ncells], da[0:ncells], db[0:ncells])
{
  // set constants
  float diffcon_a = Da / (dx * dx);
  float diffcon_b = Db / (dx * dx);

  auto simulate = [&] (unsigned int steps) {
    for(unsigned int t=0; t<steps; t++) {

      // calculate laplacian for A
      if(zeroflux) {
        // x2 derivative
        derivative_x2_zeroflux(a, dx2, mx, my, mz, pencils);

        // y2 derivative
        derivative_y2_zeroflux(a, dy2, mx, my, mz, pencils);

        // z2 derivative
        derivative_z2_zeroflux(a, dz2, mx, my, mz, pencils);
      } else {
        // x2 derivative
        derivative_x2_pbc(a, dx2, mx, my, mz, pencils);

        // y2 derivative
        derivative_y2_pbc(a, dy2, mx, my, mz, pencils);

        // z2 derivative
        derivative_z2_pbc(a, dz2, mx, my, mz, pencils);
      }

      // sum all three derivative components
      construct_laplacian(da, dx2, dy2, dz2, ncells, diffcon_a);

      // calculate laplacian for B
      if(zeroflux) {
        // x2 derivative
        derivative_x2_zeroflux(b, dx2, mx, my, mz, pencils);

        // y2 derivative
        derivative_y2_zeroflux(b, dy2, mx, my, mz, pencils);

        // z2 derivative
        derivative_z2_zeroflux(b, dz2, mx, my, mz, pencils);
      } else {
        // x2 derivative
        derivative_x2_pbc(b, dx2, mx, my, mz, pencils);

        // y2 derivative
        derivative_y2_pbc(b, dy2, mx, my, mz, pencils);

        // z2 derivative
        derivative_z2_pbc(b, dz2, mx, my, mz, pencils);
      }

      // sum all three derivative components
      construct_laplacian(db, dx2, dy2, dz2, ncells, diffcon_b);

      // calculate reaction
      reaction_gray_scott(a, b, ra, rb, ncells, c1, c2);

      // update
      update(a, b, da, db, ra, rb, ncells, dt);
    }
  };

  // keep track of time
  auto start = std::chrono::system_clock::now();

  simulate(timesteps);

  auto end = std::chrono::system_clock::now();
  std::chrono::duration<double> elapsed_seconds = end-start;
  printf("timesteps: %d\n", timesteps);
  printf("Total kernel execution time:     %12.3f s\n\n", elapsed_seconds.count());

  #pragma omp target update from (a[0:ncells], b[0:ncells])

  // output lowest and highest values
  stats(a, b, ncells);
  ok = check_state(a, b, init_a, init_b, ncells, timesteps);

  // compare the simulation with a CPU reference over a limited number of timesteps
  const unsigned int verify_steps = timesteps < max_verify_steps ? timesteps : max_verify_steps;
  if (verify_steps < timesteps) {
    memcpy(a, init_a, ncells * sizeof(float));
    memcpy(b, init_b, ncells * sizeof(float));
    #pragma omp target update to (a[0:ncells], b[0:ncells])
    simulate(verify_steps);
    #pragma omp target update from (a[0:ncells], b[0:ncells])
  }
  ok = ok && verify(a, b, init_a, init_b, mx, my, mz, verify_steps, zeroflux,
                    Da / (dx * dx), Db / (dx * dx), c1, c2, dt);
  printf("%s\n", ok ? "PASS" : "FAIL");
}
  delete [] init_a;
  delete [] init_b;

  delete [] a;
  delete [] b;
  return ok ? 0 : 1;
}
