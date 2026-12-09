// partial_sums[b] is the sum of exp(likelihood - partial_max[b]) over block b.
// On return, partial_max[0] is the maximum likelihood and partial_sums[0] is
// the sum of exp(likelihood - partial_max[0]) over all particles.
// A single thread is enough: there is one entry per block (Nparticles /
// BLOCK_SIZE), so the two passes below (maximum, then rescaled sum) are short.
__global__ void
kernel_sum (float* partial_sums, float* partial_max, const int Nparticles)
{
  int x;
  int num_blocks = (Nparticles + BLOCK_SIZE - 1) / BLOCK_SIZE;
  float max_l = partial_max[0];
  for (x = 1; x < num_blocks; x++) {
    max_l = fmaxf(max_l, partial_max[x]);
  }
  float sum = 0;
  for (x = 0; x < num_blocks; x++) {
    sum += partial_sums[x] * expf(partial_max[x] - max_l);
  }
  partial_sums[0] = sum;
  partial_max[0] = max_l;
}
