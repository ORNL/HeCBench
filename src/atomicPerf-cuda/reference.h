template <typename T>
void BlockRangeAtomicOnGlobalMem_ref(T* data, int n)
{
  for (int i = 0; i < n; i++) {
    data[i % BLOCK_SIZE] += (T)1;
  }
}

template <typename T>
void WarpRangeAtomicOnGlobalMem_ref(T* data, int n)
{
  for (int i = 0; i < n; i++) {
    data[i & 0x1F] += (T)1;
  }
}

template <typename T>
void SingleRangeAtomicOnGlobalMem_ref(T* data, int offset, int n)
{
  for (int i = 0; i < n; i++) {
    data[offset] += (T)1;
  }
}

// The kernels below update the shared memory of each block, and the last block
// stores its results. Every thread adds one once, so the results do not depend
// on the number of kernel launches.
template <typename T>
void BlockRangeAtomicOnSharedMem_ref(T* data)
{
  for (int i = 0; i < BLOCK_SIZE; i++) data[i] = (T)1;
}

template <typename T>
void WarpRangeAtomicOnSharedMem_ref(T* data)
{
  for (int i = 0; i < 32; i++) data[i] = (T)(BLOCK_SIZE / 32);
}

template <typename T>
void SingleRangeAtomicOnSharedMem_ref(T* data, int offset)
{
  data[offset] = (T)BLOCK_SIZE;
}
