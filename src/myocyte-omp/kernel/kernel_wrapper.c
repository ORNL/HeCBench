#include <stdio.h>
#include <string.h>
#include <chrono>
#include "../common.h"
#include "solver.c"
#include "kernel_wrapper.h"
#include "../../myocyte-cuda/reference.h"

int kernel_wrapper(
    int xmax,
    int workload,
    fp ***y,
    fp **x,
    fp **params,
    fp *com)
{

  //  VARIABLES

  double timecopyin = 0;
  double timekernel = 0;
  double timecopyout = 0;

  fp *check_initvalu = y[0][0];
  fp *check_params = params[0];
  fp check_finavalu[EQUATIONS];
  fp check_com[3];
  double dummy_copyin = 0, dummy_kernel = 0, dummy_copyout = 0;
  #pragma omp target data map(alloc: check_initvalu[0:EQUATIONS], check_params[0:PARAMETERS], check_finavalu[0:EQUATIONS], check_com[0:3])
  {
    master(0, check_initvalu, check_params, check_finavalu, check_com, &dummy_copyin, &dummy_kernel, &dummy_copyout);
  }
  bool ok = myocyte_verify_master(check_finavalu, check_com, y[0][0], params[0], 0);
  fp y0[EQUATIONS];
  memcpy(y0, y[0][0], sizeof(y0));

  auto offload_start = std::chrono::steady_clock::now();

  int status = 0;
  int i;

  // workload = 1
  for(i=0; ok && i<workload; i++){

    status = solver(
        y[i],
        x[i],
        xmax,
        params[i],
        com,
        &timecopyin,
        &timekernel,
        &timecopyout);

    if(status !=0){
      printf("STATUS: %d\n", status);
    }
  }

  auto offload_end = std::chrono::steady_clock::now();
  auto offload_time = std::chrono::duration_cast<std::chrono::nanoseconds>(offload_end - offload_start).count();

  // all instances have the same initial values; the last one is checked
  if (ok) ok = myocyte_verify_solution(status, y0, y[workload-1], x[workload-1], xmax, params[workload-1]);

  printf("Total kernel execution time %f (s)\n\n", timekernel * 1e-9f);
  printf("Total host to device time %f (s)\n\n", timecopyin * 1e-9f);
  printf("Total device to host time %f (s)\n\n", timecopyout * 1e-9f);
  printf("Device offloading time: %f (s)\n", offload_time * 1e-9);
  printf("%s\n", ok ? "PASS" : "FAIL");

  return ok ? 0 : 1;
}
