#include "mpi.h"
#include "fem.h"

/*
 * Host reference used to validate the results computed on the GPU.
 *
 * This file is shared by miniDGS-cuda, miniDGS-hip, and miniDGS-sycl (the
 * HIP and SYCL Makefiles compile it from ../miniDGS-cuda/src). It re-runs
 * the simulation on the CPU with MaxwellsRHS3d, the CPU implementation of
 * the same discontinuous Galerkin operator, from the same initial fields and
 * compares all six fields with the ones returned by the GPU.
 */

/* largest accepted difference, relative to the largest reference value */
#define VALIDATE_TOL 1e-4

static const char *fieldname[6] = { "Hx", "Hy", "Hz", "Ex", "Ey", "Ez" };

/*
 * q0: initial fields on this process, ordered Hx, Hy, Hz, Ex, Ey, Ez
 * q : fields on this process after the GPU run, in the same order
 *
 * returns 0 if the GPU results match the reference and 1 otherwise (the
 * same value on every process)
 */
int Validate3d(Mesh *mesh, double FinalTime, double *q0[6], double *q[6]){

  const int Ntotal = mesh->K*p_Np;
  int n, f;

  /* The GPU versions pack the nodes to send in the padded layout of the GPU
     arrays (see BuildMaps3d.c). The CPU reference stores the fields
     interleaved and unpadded, so convert the map for its duration. */
  int *gpuParmapOUT = mesh->parmapOUT;
  int *cpuParmapOUT = gpuParmapOUT;

#if defined(CUDA) || defined(HIP) || defined(SYCL)
  cpuParmapOUT = (int*) malloc((mesh->parNtotalout+1)*sizeof(int));
  for(n=0;n<mesh->parNtotalout;++n){
    const int id   = gpuParmapOUT[n];
    const int k    = id/(BSIZE*p_Nfields);
    const int rem  = id%(BSIZE*p_Nfields);
    const int fld  = rem/BSIZE;
    const int node = rem%BSIZE;
    cpuParmapOUT[n] = p_Nfields*(k*p_Np+node)+fld;
  }
#endif

  mesh->parmapOUT = cpuParmapOUT;

  /* reference solution */
  InitCPU3d(mesh, p_Nfields);
  cpu_set_data3d(mesh, q0[0], q0[1], q0[2], q0[3], q0[4], q0[5]);

  /* same time stepping as MaxwellsRun3d */
  double time = 0, dt = 0.001;
  while(time<FinalTime){
    if(time+dt > FinalTime) dt = FinalTime-time;

    for(n=1;n<=5;++n){
      MaxwellsRHS3d(mesh, (float)mesh->rk4a[n-1], (float)mesh->rk4b[n-1], (float)dt);
    }
    time += dt;
  }

  double *r[6];
  for(f=0;f<6;++f) r[f] = (double*) malloc(Ntotal*sizeof(double));
  cpu_get_data3d(mesh, r[0], r[1], r[2], r[3], r[4], r[5]);

  /* compare */
  double maxerr[6], maxref[6];
  int    nonfinite = 0;

  for(f=0;f<6;++f){
    maxerr[f] = 0;
    maxref[f] = 0;
    for(n=0;n<Ntotal;++n){
      const double d = fabs(q[f][n]-r[f][n]);
      if(!isfinite(q[f][n]) || !isfinite(r[f][n])){
	++nonfinite;
      }else{
	if(d>maxerr[f]) maxerr[f] = d;
	if(fabs(r[f][n])>maxref[f]) maxref[f] = fabs(r[f][n]);
      }
    }
  }

  double gmaxerr[6], gmaxref[6];
  int    gnonfinite;
  MPI_Allreduce(maxerr, gmaxerr, 6, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(maxref, gmaxref, 6, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&nonfinite, &gnonfinite, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

  double scale = 0, err = 0;
  for(f=0;f<6;++f){
    if(gmaxref[f]>scale) scale = gmaxref[f];
    if(gmaxerr[f]>err)   err   = gmaxerr[f];
  }

  const int fail = (gnonfinite>0) || (scale==0) || !(err <= VALIDATE_TOL*scale);

  if(mesh->procid==0){
    for(f=0;f<6;++f)
      printf("validate %s: max |GPU-CPU| = %e, max |CPU| = %e\n",
	     fieldname[f], gmaxerr[f], gmaxref[f]);
    if(gnonfinite>0)
      printf("validate: %d non-finite values\n", gnonfinite);
    printf("validate: max |GPU-CPU| / max |CPU| = %e (tolerance %e)\n",
	   scale>0 ? err/scale : err, VALIDATE_TOL);
    printf("%s\n", fail ? "FAIL" : "PASS");
  }

  /* restore the mesh and release the reference storage */
  mesh->parmapOUT = gpuParmapOUT;
  if(cpuParmapOUT!=gpuParmapOUT) free(cpuParmapOUT);

  for(f=0;f<6;++f) free(r[f]);

  free(mesh->f_Q);    mesh->f_Q    = NULL;
  free(mesh->f_rhsQ); mesh->f_rhsQ = NULL;
  free(mesh->f_resQ); mesh->f_resQ = NULL;
  free(mesh->f_LIFT); mesh->f_LIFT = NULL;
  free(mesh->f_Dr);   mesh->f_Dr   = NULL;
  free(mesh->f_Ds);   mesh->f_Ds   = NULL;
  free(mesh->f_Dt);   mesh->f_Dt   = NULL;
  free(mesh->vgeo);     mesh->vgeo     = NULL;
  free(mesh->surfinfo); mesh->surfinfo = NULL;

  return fail;
}
