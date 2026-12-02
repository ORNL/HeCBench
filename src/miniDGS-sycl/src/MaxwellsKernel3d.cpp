/* -*- mode: C; c-basic-offset: 8; c-indent-level: 8; c-continued-statement-offset: 8; c-label-offset: -8; -*- */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <sycl/sycl.hpp>

static float *c_LIFT;
static float *c_DrDsDt;
static float *c_surfinfo;
static float *c_vgeo;
static float *c_Q; 
static float *c_partQ; 
static float *c_rhsQ; 
static float *c_resQ; 
static float *c_tmp;

static sycl::queue *q = nullptr;

static void asyncHandler(sycl::exception_list exceptions)
{
  for (const std::exception_ptr &e : exceptions) {
    try {
      std::rethrow_exception(e);
    } catch (const sycl::exception &ex) {
      fprintf(stderr,"SYCL exception: %s\n", ex.what());
      exit(1);
    }
  }
}

template <typename T>
static void gpuMalloc(T **ptr, size_t bytes)
{
  *ptr = (T*) sycl::malloc_device(bytes, *q);
  if (bytes != 0 && *ptr == nullptr) {
    fprintf(stderr,"Failed to allocate %zu bytes of device memory\n", bytes);
    exit(1);
  }
}

static void gpuMemcpy(void *dst, const void *src, size_t bytes)
{
  q->memcpy(dst, src, bytes).wait();
}

static void gpuFree(void *ptr)
{
  sycl::free(ptr, *q);
}

extern "C"
{

#include "fem.h"

/* assign one device per rank on a node */
void gpu_set_device(int local_rank){
#ifdef USE_GPU
  auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
#else
  auto devices = sycl::device::get_devices(sycl::info::device_type::cpu);
#endif
  if (devices.empty()) {
    fprintf(stderr,"No SYCL device found\n");
    exit(1);
  }
  q = new sycl::queue(devices[local_rank % devices.size()], asyncHandler,
                      sycl::property::queue::in_order());
}

void gpu_synchronize(void){
  q->wait_and_throw();
}

double InitGPU3d(Mesh *mesh, int Nfields){

  /* Q  */
  int sz = mesh->K*(BSIZE)*p_Nfields*sizeof(float); 

  float *f_Q = (float*) calloc(mesh->K*BSIZE*p_Nfields, sizeof(float));
  gpuMalloc(&c_Q, sz);
  gpuMalloc(&c_rhsQ, sz);
  gpuMalloc(&c_resQ, sz);
  gpuMalloc(&c_tmp, sz);
  gpuMemcpy(c_Q, f_Q, sz);
  gpuMemcpy(c_rhsQ, f_Q, sz);
  gpuMemcpy(c_resQ, f_Q, sz);
  gpuMemcpy(c_tmp, f_Q, sz);
  free(f_Q);

  sz = mesh->parNtotalout*sizeof(float);
  gpuMalloc(&c_partQ, sz);

  /*  LIFT  */
   sz = p_Np*(p_Nfp)*p_Nfaces*sizeof(float);
#if 0
   float *f_LIFT = (float*) malloc(sz);
   int skL = 0;
   for(int m=0;m<p_Nfp*p_Nfaces;++m){
     for(int n=0;n<p_Np;++n){
       f_LIFT[skL++] = d_LIFT[n+p_Np*m];
     }
   }
#else
   float *f_LIFT = (float*) malloc(sz);
   int skL = 0;
   for(int m=0;m<p_Nfp;++m){
     for(int n=0;n<p_Np;++n){
       for(int f=0;f<p_Nfaces;++f){
	 f_LIFT[skL++] = mesh->LIFT[0][p_Nfp*p_Nfaces*n+(f+p_Nfaces*m)];
       }
     }
   }
#endif
   gpuMalloc(&c_LIFT, sz);
   gpuMemcpy(c_LIFT, f_LIFT, sz);
   free(f_LIFT);

   /* DrDsDt */
   sz = BSIZE*BSIZE*4*sizeof(float);

   float* h_DrDsDt = (float*) calloc(BSIZE*BSIZE, sizeof(sycl::float4));
   int sk = 0;
   /* note transposed arrays to avoid "bank conflicts" */
   for(int n=0;n<p_Np;++n){
     for(int m=0;m<p_Np;++m){
       h_DrDsDt[4*(m+n*BSIZE)+0] = mesh->Dr[0][n+m*p_Np];
       h_DrDsDt[4*(m+n*BSIZE)+1] = mesh->Ds[0][n+m*p_Np];
       h_DrDsDt[4*(m+n*BSIZE)+2] = mesh->Dt[0][n+m*p_Np];
     }
   }
	   
   gpuMalloc(&c_DrDsDt, sz);
   gpuMemcpy(c_DrDsDt, h_DrDsDt, sz);
   free(h_DrDsDt);

   /* vgeo */
   double drdx, dsdx, dtdx;
   double drdy, dsdy, dtdy;
   double drdz, dsdz, dtdz, J;
   float *vgeo = (float*) calloc(12*mesh->K, sizeof(float));

   for(int k=0;k<mesh->K;++k){
     GeometricFactors3d(mesh, k, 
			&drdx, &dsdx, &dtdx,
			&drdy, &dsdy, &dtdy,
			&drdz, &dsdz, &dtdz, &J);

     vgeo[k*12+0] = drdx; vgeo[k*12+1] = drdy; vgeo[k*12+2] = drdz;
     vgeo[k*12+4] = dsdx; vgeo[k*12+5] = dsdy; vgeo[k*12+6] = dsdz;
     vgeo[k*12+8] = dtdx; vgeo[k*12+9] = dtdy; vgeo[k*12+10] = dtdz;

   }

   sz = mesh->K*12*sizeof(float);
   gpuMalloc(&c_vgeo, sz);
   gpuMemcpy(c_vgeo, vgeo, sz);
   free(vgeo);

   /* surfinfo (vmapM, vmapP, Fscale, Bscale, nx, ny, nz, 0) */
   sz = mesh->K*p_Nfp*p_Nfaces*7*sizeof(float); 
   float* h_surfinfo = (float*) malloc(sz); 
   
   /* local-local info */
   sk = 0;
   double *nxk = BuildVector(mesh->Nfaces);
   double *nyk = BuildVector(mesh->Nfaces);
   double *nzk = BuildVector(mesh->Nfaces);
   double *sJk = BuildVector(mesh->Nfaces);

   double dt = 1e6;

   for(int k=0;k<mesh->K;++k){

     GeometricFactors3d(mesh, k, 
			&drdx, &dsdx, &dtdx,
			&drdy, &dsdy, &dtdy,
			&drdz, &dsdz, &dtdz, &J);

     Normals3d(mesh, k, nxk, nyk, nzk, sJk);
     
     for(int f=0;f<mesh->Nfaces;++f){

	     dt = min(dt, J/sJk[f]);
       
       for(int m=0;m<p_Nfp;++m){
	 int n = m + f*p_Nfp + p_Nfp*p_Nfaces*k;
	 int idM = mesh->vmapM[n];
	 int idP = mesh->vmapP[n];
	 int  nM = idM%p_Np; 
	 int  nP = idP%p_Np; 
	 int  kM = (idM-nM)/p_Np;
	 int  kP = (idP-nP)/p_Np;
	 idM = nM + Nfields*BSIZE*kM;
	 idP = nP + Nfields*BSIZE*kP;
	 
	 /* stub resolve some other way */
	 if(mesh->vmapP[n]<0){
	   idP = mesh->vmapP[n]; /* -ve numbers */
	 }
 
	 sk = 7*p_Nfp*p_Nfaces*k+m+f*p_Nfp;
	 h_surfinfo[sk + 0*p_Nfp*p_Nfaces] = idM;
	 h_surfinfo[sk + 1*p_Nfp*p_Nfaces] = idP;
	 h_surfinfo[sk + 2*p_Nfp*p_Nfaces] = sJk[f]/(2.*J);
	 h_surfinfo[sk + 3*p_Nfp*p_Nfaces] = (idM==idP)?-1.:1.;
	 h_surfinfo[sk + 4*p_Nfp*p_Nfaces] = nxk[f];
	 h_surfinfo[sk + 5*p_Nfp*p_Nfaces] = nyk[f];
	 h_surfinfo[sk + 6*p_Nfp*p_Nfaces] = nzk[f];
       }
     }
   }
	   
   gpuMalloc(&c_surfinfo, sz);
   gpuMemcpy(c_surfinfo, h_surfinfo, sz);
   free(h_surfinfo);

   sz = mesh->parNtotalout*sizeof(int);
   gpuMalloc(&(mesh->c_parmapOUT), sz);
   gpuMemcpy(mesh->c_parmapOUT, mesh->parmapOUT, sz);

   return dt;
}

/* p must be 16-byte aligned */
static inline sycl::float4 ld4(const float *__restrict__ p, int idx) {
  return *reinterpret_cast<const sycl::float4*>(p + 4 * idx);
}

static void MaxwellsGPU_VOL_Kernel3D(      float *__restrict__ g_rhsQ,
                                     const float *__restrict__ g_Q,
                                     const float *__restrict__ g_vgeo,
                                     const float *__restrict__ g_DrDsDt,
                                     sycl::nd_item<1> &item){

  float *s_Q = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[p_Nfields*BSIZE]>(item.get_group());
  float *s_facs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[12]>(item.get_group());

  const int n = item.get_local_id(0);
  const int k = item.get_group(0);
  
  /* "coalesced"  */
  int m = n+k*p_Nfields*BSIZE;
  int id = n;
  s_Q[id] = g_Q[m]; m+=BSIZE; id+=BSIZE;
  s_Q[id] = g_Q[m]; m+=BSIZE; id+=BSIZE;
  s_Q[id] = g_Q[m]; m+=BSIZE; id+=BSIZE;
  s_Q[id] = g_Q[m]; m+=BSIZE; id+=BSIZE;
  s_Q[id] = g_Q[m]; m+=BSIZE; id+=BSIZE;
  s_Q[id] = g_Q[m]; 

  if(p_Np<12 && n==0)
    for(m=0;m<12;++m)
      s_facs[m] = g_vgeo[12*k+m];
  else if(n<12 && p_Np>=12)
    s_facs[n] = g_vgeo[12*k+n];

  sycl::group_barrier(item.get_group());

  float dHxdr=0,dHxds=0,dHxdt=0;
  float dHydr=0,dHyds=0,dHydt=0;
  float dHzdr=0,dHzds=0,dHzdt=0;
  float dExdr=0,dExds=0,dExdt=0;
  float dEydr=0,dEyds=0,dEydt=0;
  float dEzdr=0,dEzds=0,dEzdt=0;
  float Q;

  for(m=0;p_Np-m;){
    sycl::float4 D = ld4(g_DrDsDt, n+m*BSIZE);

    id = m;
    Q = s_Q[id]; dHxdr += D.x()*Q; dHxds += D.y()*Q; dHxdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dHydr += D.x()*Q; dHyds += D.y()*Q; dHydt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dHzdr += D.x()*Q; dHzds += D.y()*Q; dHzdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dExdr += D.x()*Q; dExds += D.y()*Q; dExdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dEydr += D.x()*Q; dEyds += D.y()*Q; dEydt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dEzdr += D.x()*Q; dEzds += D.y()*Q; dEzdt += D.z()*Q; 

    ++m;
#if ( (p_Np) % 2 )==0
    D = ld4(g_DrDsDt, n+m*BSIZE);

    id = m;
    Q = s_Q[id]; dHxdr += D.x()*Q; dHxds += D.y()*Q; dHxdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dHydr += D.x()*Q; dHyds += D.y()*Q; dHydt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dHzdr += D.x()*Q; dHzds += D.y()*Q; dHzdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dExdr += D.x()*Q; dExds += D.y()*Q; dExdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dEydr += D.x()*Q; dEyds += D.y()*Q; dEydt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dEzdr += D.x()*Q; dEzds += D.y()*Q; dEzdt += D.z()*Q; 

    ++m;

#if ( (p_Np)%3 )==0
    D = ld4(g_DrDsDt, n+m*BSIZE);

    id = m;
    Q = s_Q[id]; dHxdr += D.x()*Q; dHxds += D.y()*Q; dHxdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dHydr += D.x()*Q; dHyds += D.y()*Q; dHydt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dHzdr += D.x()*Q; dHzds += D.y()*Q; dHzdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dExdr += D.x()*Q; dExds += D.y()*Q; dExdt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dEydr += D.x()*Q; dEyds += D.y()*Q; dEydt += D.z()*Q; id += BSIZE;
    Q = s_Q[id]; dEzdr += D.x()*Q; dEzds += D.y()*Q; dEzdt += D.z()*Q; 

    ++m;
#endif
#endif
  }
  
  const float drdx= s_facs[0];
  const float drdy= s_facs[1];
  const float drdz= s_facs[2];
  const float dsdx= s_facs[4];
  const float dsdy= s_facs[5];
  const float dsdz= s_facs[6];
  const float dtdx= s_facs[8];
  const float dtdy= s_facs[9];
  const float dtdz= s_facs[10];
  
  m = n+p_Nfields*BSIZE*k;

  g_rhsQ[m] = -(drdy*dEzdr+dsdy*dEzds+dtdy*dEzdt - drdz*dEydr-dsdz*dEyds-dtdz*dEydt); m += BSIZE;
  g_rhsQ[m] = -(drdz*dExdr+dsdz*dExds+dtdz*dExdt - drdx*dEzdr-dsdx*dEzds-dtdx*dEzdt); m += BSIZE;
  g_rhsQ[m] = -(drdx*dEydr+dsdx*dEyds+dtdx*dEydt - drdy*dExdr-dsdy*dExds-dtdy*dExdt); m += BSIZE;
  g_rhsQ[m] =  (drdy*dHzdr+dsdy*dHzds+dtdy*dHzdt - drdz*dHydr-dsdz*dHyds-dtdz*dHydt); m += BSIZE;
  g_rhsQ[m] =  (drdz*dHxdr+dsdz*dHxds+dtdz*dHxdt - drdx*dHzdr-dsdx*dHzds-dtdx*dHzdt); m += BSIZE;
  g_rhsQ[m] =  (drdx*dHydr+dsdx*dHyds+dtdx*dHydt - drdy*dHxdr-dsdy*dHxds-dtdy*dHxdt); 
}

static void MaxwellsGPU_SURF_Kernel3D(      float *__restrict__ g_rhsQ,
                                      const float *__restrict__ g_Q,
                                      const float *__restrict__ g_partQ,
                                      const float *__restrict__ g_surfinfo,
                                      const float *__restrict__ g_LIFT,
                                      sycl::nd_item<1> &item)
{
  /* float4 storage keeps s_fluxQ 16-byte aligned */
  sycl::float4 *s_fluxQ4 = *sycl::ext::oneapi::group_local_memory_for_overwrite<
                             sycl::float4[p_Nfields*p_Nfp*p_Nfaces/4]>(item.get_group());
  float *s_fluxQ = reinterpret_cast<float*>(s_fluxQ4);

  const int n = item.get_local_id(0);
  const int k = item.get_group(0);
  int m;

  /* grab surface nodes and store flux in shared memory */
  if(n< (p_Nfp*p_Nfaces) ){
    /* coalesced reads (maybe) */
    m = 7*(k*p_Nfp*p_Nfaces)+n;
    const  int idM   = g_surfinfo[m]; m += p_Nfp*p_Nfaces;
           int idP   = g_surfinfo[m]; m += p_Nfp*p_Nfaces;
    const  float Fsc = g_surfinfo[m]; m += p_Nfp*p_Nfaces;
    const  float Bsc = g_surfinfo[m]; m += p_Nfp*p_Nfaces;
    const  float nx  = g_surfinfo[m]; m += p_Nfp*p_Nfaces;
    const  float ny  = g_surfinfo[m]; m += p_Nfp*p_Nfaces;
    const  float nz  = g_surfinfo[m];

    /* check if idP<0  */
    double dHx, dHy, dHz, dEx, dEy, dEz;
    if(idP<0){
      idP = p_Nfields*(-1-idP);
      
      dHx = Fsc*(g_partQ[idP+0] - g_Q[idM+0*BSIZE]);
      dHy = Fsc*(g_partQ[idP+1] - g_Q[idM+1*BSIZE]);
      dHz = Fsc*(g_partQ[idP+2] - g_Q[idM+2*BSIZE]);
      
      dEx = Fsc*(g_partQ[idP+3] - g_Q[idM+3*BSIZE]);
      dEy = Fsc*(g_partQ[idP+4] - g_Q[idM+4*BSIZE]);
      dEz = Fsc*(g_partQ[idP+5] - g_Q[idM+5*BSIZE]);
    }
    else{
      dHx = Fsc*(g_Q[idP+0*BSIZE] - g_Q[idM+0*BSIZE]);
      dHy = Fsc*(g_Q[idP+1*BSIZE] - g_Q[idM+1*BSIZE]);
      dHz = Fsc*(g_Q[idP+2*BSIZE] - g_Q[idM+2*BSIZE]);
      
      dEx = Fsc*(Bsc*g_Q[idP+3*BSIZE] - g_Q[idM+3*BSIZE]);
      dEy = Fsc*(Bsc*g_Q[idP+4*BSIZE] - g_Q[idM+4*BSIZE]);
      dEz = Fsc*(Bsc*g_Q[idP+5*BSIZE] - g_Q[idM+5*BSIZE]);
    }

    const double ndotdH = nx*dHx + ny*dHy + nz*dHz;
    const double ndotdE = nx*dEx + ny*dEy + nz*dEz;

    m = n;
    s_fluxQ[m] = -ny*dEz + nz*dEy + dHx - ndotdH*nx; m += p_Nfp*p_Nfaces;
    s_fluxQ[m] = -nz*dEx + nx*dEz + dHy - ndotdH*ny; m += p_Nfp*p_Nfaces;
    s_fluxQ[m] = -nx*dEy + ny*dEx + dHz - ndotdH*nz; m += p_Nfp*p_Nfaces;

    s_fluxQ[m] =  ny*dHz - nz*dHy + dEx - ndotdE*nx; m += p_Nfp*p_Nfaces;
    s_fluxQ[m] =  nz*dHx - nx*dHz + dEy - ndotdE*ny; m += p_Nfp*p_Nfaces;
    s_fluxQ[m] =  nx*dHy - ny*dHx + dEz - ndotdE*nz; 
  }

  /* make sure all element data points are cached */
  sycl::group_barrier(item.get_group());

  if(n< (p_Np))
  {
    float rhsHx = 0, rhsHy = 0, rhsHz = 0;
    float rhsEx = 0, rhsEy = 0, rhsEz = 0;
    
    int sk = n;
    /* can manually unroll to 4 because there are 4 faces */
    /* p_Nfp*p_Nfaces is a multiple of 4 */
    for(m=0;p_Nfaces*p_Nfp-m;m+=4){
      const sycl::float4 L = ld4(g_LIFT, sk); sk+=p_Np;

      /* broadcast */
      int sk1 = m/4;
      sycl::float4 F;
      F = s_fluxQ4[sk1]; sk1 += p_Nfp*p_Nfaces/4;
      rhsHx += L.x()*F.x(); rhsHx += L.y()*F.y(); rhsHx += L.z()*F.z(); rhsHx += L.w()*F.w();
      F = s_fluxQ4[sk1]; sk1 += p_Nfp*p_Nfaces/4;
      rhsHy += L.x()*F.x(); rhsHy += L.y()*F.y(); rhsHy += L.z()*F.z(); rhsHy += L.w()*F.w();
      F = s_fluxQ4[sk1]; sk1 += p_Nfp*p_Nfaces/4;
      rhsHz += L.x()*F.x(); rhsHz += L.y()*F.y(); rhsHz += L.z()*F.z(); rhsHz += L.w()*F.w();
      F = s_fluxQ4[sk1]; sk1 += p_Nfp*p_Nfaces/4;
      rhsEx += L.x()*F.x(); rhsEx += L.y()*F.y(); rhsEx += L.z()*F.z(); rhsEx += L.w()*F.w();
      F = s_fluxQ4[sk1]; sk1 += p_Nfp*p_Nfaces/4;
      rhsEy += L.x()*F.x(); rhsEy += L.y()*F.y(); rhsEy += L.z()*F.z(); rhsEy += L.w()*F.w();
      F = s_fluxQ4[sk1];
      rhsEz += L.x()*F.x(); rhsEz += L.y()*F.y(); rhsEz += L.z()*F.z(); rhsEz += L.w()*F.w();
    }
    
    m = n+p_Nfields*k*BSIZE;
    g_rhsQ[m] += rhsHx; m += BSIZE;
    g_rhsQ[m] += rhsHy; m += BSIZE;
    g_rhsQ[m] += rhsHz; m += BSIZE;
    g_rhsQ[m] += rhsEx; m += BSIZE;
    g_rhsQ[m] += rhsEy; m += BSIZE;
    g_rhsQ[m] += rhsEz; m += BSIZE;

  }
}


static void MaxwellsGPU_RK_Kernel3D(
  int Ntotal,
        float *__restrict__ g_resQ,
  const float *__restrict__ g_rhsQ,
        float *__restrict__ g_Q,
  float fa, float fb, float fdt,
  sycl::nd_item<1> &item){
  
  int n = item.get_global_id(0);
    
  if(n<Ntotal){
    float rhs = g_rhsQ[n];
    float res = g_resQ[n];
    res = fa*res + fdt*rhs;
    
    g_resQ[n] = res;
    g_Q[n]    += fb*res;
  }

} 


/* assumes data resides on device */
void MaxwellsKernel3d(Mesh *mesh, float frka, float frkb, float fdt){

  /* grab data from device and initiate sends */
  MaxwellsMPISend3d(mesh);
   
  int ThreadsPerBlock, BlocksPerGrid;	

  float *rhsQ = c_rhsQ, *resQ = c_resQ, *Q = c_Q;
  const float *partQ = c_partQ, *vgeo = c_vgeo, *DrDsDt = c_DrDsDt;
  const float *surfinfo = c_surfinfo, *LIFT = c_LIFT;

  BlocksPerGrid    = mesh->K; 
  ThreadsPerBlock = p_Np;

  /* evaluate volume derivatives */
  q->parallel_for(sycl::nd_range<1>(BlocksPerGrid*ThreadsPerBlock, ThreadsPerBlock),
                  [=](sycl::nd_item<1> item) {
    MaxwellsGPU_VOL_Kernel3D(rhsQ, Q, vgeo, DrDsDt, item);
  });

  /* finalize sends and recvs, and transfer to device */
  MaxwellsMPIRecv3d(mesh, c_partQ);

  BlocksPerGrid = mesh->K;

  if( ( p_Nfp*p_Nfaces ) > (p_Np) )
    ThreadsPerBlock = p_Nfp*p_Nfaces;
  else
    ThreadsPerBlock = p_Np;

  /* evaluate surface contributions */
  q->parallel_for(sycl::nd_range<1>(BlocksPerGrid*ThreadsPerBlock, ThreadsPerBlock),
                  [=](sycl::nd_item<1> item) {
    MaxwellsGPU_SURF_Kernel3D(rhsQ, Q, partQ, surfinfo, LIFT, item);
  });

  int Ntotal = mesh->K*BSIZE*p_Nfields;
  
  ThreadsPerBlock = 256;
  BlocksPerGrid = (Ntotal+ThreadsPerBlock-1)/ThreadsPerBlock;

  /* update RK Step */
  q->parallel_for(sycl::nd_range<1>(BlocksPerGrid*ThreadsPerBlock, ThreadsPerBlock),
                  [=](sycl::nd_item<1> item) {
    MaxwellsGPU_RK_Kernel3D(Ntotal, resQ, rhsQ, Q, frka, frkb, fdt, item);
  });
}

void gpu_set_data3d(int K,
		  double *d_Hx, double *d_Hy, double *d_Hz,
		  double *d_Ex, double *d_Ey, double *d_Ez)
{
  float *f_Q = (float*) calloc(K*p_Nfields*BSIZE,sizeof(float));
  
  /* also load into usual data matrices */
  
  for(int k=0;k<K;++k){
    int gk = k;
    for(int n=0;n<p_Np;++n)
      f_Q[n        +k*BSIZE*p_Nfields] = d_Hx[n+gk*p_Np];
    for(int n=0;n<p_Np;++n)
      f_Q[n  +BSIZE+k*BSIZE*p_Nfields] = d_Hy[n+gk*p_Np];
    for(int n=0;n<p_Np;++n)
      f_Q[n+2*BSIZE+k*BSIZE*p_Nfields] = d_Hz[n+gk*p_Np];
    for(int n=0;n<p_Np;++n)
      f_Q[n+3*BSIZE+k*BSIZE*p_Nfields] = d_Ex[n+gk*p_Np];
    for(int n=0;n<p_Np;++n)
      f_Q[n+4*BSIZE+k*BSIZE*p_Nfields] = d_Ey[n+gk*p_Np];
    for(int n=0;n<p_Np;++n)
      f_Q[n+5*BSIZE+k*BSIZE*p_Nfields] = d_Ez[n+gk*p_Np];
  }
  
  gpuMemcpy(c_Q, f_Q, BSIZE*K*p_Nfields*sizeof(float));
  
  free(f_Q);
}
  
void gpu_get_data3d(int K,
		  double *d_Hx, double *d_Hy, double *d_Hz,
		  double *d_Ex, double *d_Ey, double *d_Ez){

  float *f_Q = (float*) calloc(K*p_Nfields*BSIZE,sizeof(float));
  
  gpuMemcpy(f_Q, c_Q, K*BSIZE*p_Nfields*sizeof(float));

  /* also load into usual data matrices */
  
  for(int k=0;k<K;++k) {
    int gk = k;
    for(int n=0;n<p_Np;++n)
      d_Hx[n+gk*p_Np] = f_Q[n        +k*BSIZE*p_Nfields];
    for(int n=0;n<p_Np;++n) 
      d_Hy[n+gk*p_Np] = f_Q[n  +BSIZE+k*BSIZE*p_Nfields];
    for(int n=0;n<p_Np;++n)
      d_Hz[n+gk*p_Np] = f_Q[n+2*BSIZE+k*BSIZE*p_Nfields];
    for(int n=0;n<p_Np;++n)
      d_Ex[n+gk*p_Np] = f_Q[n+3*BSIZE+k*BSIZE*p_Nfields];
    for(int n=0;n<p_Np;++n) 
      d_Ey[n+gk*p_Np] = f_Q[n+4*BSIZE+k*BSIZE*p_Nfields];
    for(int n=0;n<p_Np;++n)
      d_Ez[n+gk*p_Np] = f_Q[n+5*BSIZE+k*BSIZE*p_Nfields];
  }

  free(f_Q);
  gpuFree(c_LIFT);
  gpuFree(c_DrDsDt);
  gpuFree(c_surfinfo);
  gpuFree(c_vgeo);
  gpuFree(c_Q);
  gpuFree(c_partQ);
  gpuFree(c_rhsQ);
  gpuFree(c_resQ);
  gpuFree(c_tmp);
}

static void partial_get_kernel3d(int Ntotal,
                                 const int   *__restrict__ g_index,
                                       float *__restrict__ g_partQ,
                                 const float *__restrict__ g_Q,
                                 sycl::nd_item<1> &item){
  
  int n = item.get_global_id(0);
    
  if(n<Ntotal)
    g_partQ[n] = g_Q[g_index[n]];
  
} 

void get_partial_gpu_data3d(int Ntotal, int *g_index, float *h_partQ){

  if(Ntotal==0) return;

  int ThreadsPerBlock = 256;
  int BlocksPerGrid = (Ntotal+ThreadsPerBlock-1)/ThreadsPerBlock;

  float *tmp = c_tmp;
  const float *Q = c_Q;
  q->parallel_for(sycl::nd_range<1>(BlocksPerGrid*ThreadsPerBlock, ThreadsPerBlock),
                  [=](sycl::nd_item<1> item) {
    partial_get_kernel3d(Ntotal, g_index, tmp, Q, item);
  });

  gpuMemcpy(h_partQ, c_tmp, Ntotal*sizeof(float));
}

void set_partial_gpu_data3d(int Ntotal, float *c_partQ, const float *h_partQ){
  if(Ntotal==0) return;
  gpuMemcpy(c_partQ, h_partQ, Ntotal*sizeof(float));
}

}
