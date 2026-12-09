// The weight normalization, the CDF/u[0] computation, and the filling of u are
// separate kernels. The CDF needs every normalized weight, and every u[i]
// needs u[0], but __syncthreads() only orders the threads of one block.
// Kernel boundaries provide the ordering across blocks.

__global__ void
kernel_normalize_weights (
    float* __restrict__ weights,
    const float* __restrict__ likelihood,
    const float* __restrict__ partial_sums,
    const float* __restrict__ partial_max,
    const int Nparticles )
{
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if(i < Nparticles) {
    weights[i] = expf(likelihood[i] - partial_max[0])/partial_sums[0];
  }
}

// Launched with a single thread
__global__ void
kernel_cdf_u0 (
    const float* __restrict__ weights,
    float* __restrict__ CDF,
    float* __restrict__ u,
    int* __restrict__ seed,
    const int Nparticles )
{
  CDF[0] = weights[0];
  for(int x = 1; x < Nparticles; x++){
    CDF[x] = weights[x] + CDF[x-1];
  }

  seed[0] = (A*seed[0] + C) % M;
  float p = fabsf(seed[0]/((float)M));
  seed[0] = (A*seed[0] + C) % M;
  float q = fabsf(seed[0]/((float)M));
  u[0] = (1.0f/((float)(Nparticles))) *
    (sqrtf(-2.0f*log(p))*cosf(2.0f*PI*q));
}

// All threads in all blocks use the same u[0]. u[0] is not written here.
__global__ void
kernel_fill_u (
    float* __restrict__ u,
    const int Nparticles )
{
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if(i > 0 && i < Nparticles)
  {
    u[i] = u[0] + i/((float)(Nparticles));
  }
}
