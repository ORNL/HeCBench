#define ull unsigned long long
#define MAX (64*1024*1024)
#define WARPSIZE 32

// Warp-level barrier, the SYCL counterpart of __syncwarp() in fpdc-cuda and
// fpdc-hip. It orders the shared memory accesses of the lanes of a warp.
//
// A warp is 32 consecutive work-items (local IDs 32*k .. 32*k+31). Like
// __syncwarp(), the sub-group barrier is only sufficient if the whole warp is
// in the calling work-item's sub-group. SYCL does not specify which work-items
// form a sub-group; this code relies on the mapping of the GPU backends, where
// consecutive local IDs occupy consecutive lanes and the sub-group size is 32
// (reqd_sub_group_size) or a multiple of 32 (e.g. wave64). Compress() rejects
// devices whose sub-group sizes are not compatible.
// Every lane of the sub-group must execute each WARP_SYNC().
#define WARP_SYNC() sycl::group_barrier(sg)

/*
This is the GPU compression kernel, which should be launched using the block count
and warps/block:
  CompressionKernel<<<blocks, WARPSIZE*warpsperblock>>>();

Inputs
------
dimensionalityd: dimensionality of trace (from cmd line)
cbufd: ptr to the uncompressed data
cutd: ptr to array of chunk boundaries

Output
------
The compressed data, in dbufd 
Compressed chunk offsets for offset table, in offd
*/

void CompressionKernel(
  sycl::nd_item<1> item,
  const int dimensionalityd,
  const ull *__restrict cbufd,
  char *__restrict dbufd,
  const int *__restrict cutd,
  int *__restrict offd,
  volatile int *__restrict ibufs)
{
  int offset, code, bcount, tmp, off, beg, end, lane, warp, iindex, lastidx, start, term;
  ull diff, prev;
  code = 0;
   // shared space for prefix sum

  const int lid = item.get_local_id(0);
  const auto sg = item.get_sub_group();

  // index within this warp
  lane = lid & 31;
  // index within shared prefix sum array
  iindex = lid / WARPSIZE * (3 * WARPSIZE / 2) + lane;
  ibufs[iindex] = 0;
  iindex += WARPSIZE / 2;
  lastidx = (lid / WARPSIZE + 1) * (3 * WARPSIZE / 2) - 1;
  // warp id
  warp = item.get_global_id(0) / WARPSIZE;

  // prediction index within previous subchunk
  offset = WARPSIZE - (dimensionalityd - lane % dimensionalityd) - lane;

  // determine start and end of chunk to compress
  start = 0;
  if (warp > 0) start = cutd[warp-1];
  term = cutd[warp];
  off = ((start+1)/2*17);

  prev = 0;
  // All lanes of a sub-group must reach every WARP_SYNC(). A sub-group may hold
  // several warps (e.g. 2 on wave64) whose chunks differ in length, so the loop
  // runs for the largest trip count in the sub-group and a warp that has
  // finished only takes part in the barriers.
  const int niter = (term - start + WARPSIZE - 1) / WARPSIZE;
  const int maxiter = sycl::reduce_over_group(sg, niter, sycl::maximum<int>());
  for (int it = 0; it < maxiter; it++) {
    const bool active = it < niter;
    const int i = start + lane + it * WARPSIZE;

    bcount = 0;
    diff = 0;
    if (active) {
      // calculate delta between value to compress and prediction
      // and negate if negative
      if (cbufd[i] >= prev)
        diff = cbufd[i] - prev;
      else
        diff = prev - cbufd[i];

      // count leading zeros in positive delta
      bcount = 8 - (sycl::clz(diff) >> 3);
      if (bcount == 2) bcount = 3; // encode 6 lead-zero bytes as 5
    }

    // prefix sum to determine start positions of non-zero delta bytes
    WARP_SYNC(); // previous iteration is done with ibufs
    ibufs[iindex] = bcount;
    WARP_SYNC();
    for (int s = 1; s < WARPSIZE; s *= 2) {
      const int v = ibufs[iindex-s];
      WARP_SYNC();
      ibufs[iindex] += v;
      WARP_SYNC();
    }

    // write out non-zero bytes of delta to compressed buffer
    beg = off + (WARPSIZE/2) + ibufs[iindex-1];
    end = beg + bcount;
    for (; beg < end; beg++) {
      dbufd[beg] = diff;
      diff >>= 8;
    }

    if (bcount >= 3) bcount--; // adjust byte count for the dropped encoding
    tmp = ibufs[lastidx];
    code |= bcount;
    WARP_SYNC(); // all lanes have read ibufs[lastidx]
    ibufs[iindex] = code;
    WARP_SYNC();

    if (active) {
      // write out half-bytes of sign and leading-zero-byte count (every other thread
      // writes its half-byte and neighbor's half-byte)
      if ((lane & 1) != 0) {
        dbufd[off + (lane >> 1)] = ibufs[iindex-1] | (code << 4);
      }
      off += tmp + (WARPSIZE/2);

      // save prediction value from this subchunk (based on provided dimensionality)
      // for use in next subchunk
      prev = cbufd[i + offset];
    }
  }

  // save final value of off, which is total bytes of compressed output for this chunk
  if (lane == 31) offd[warp] = off;
}

