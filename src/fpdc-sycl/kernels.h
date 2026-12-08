#define ull unsigned long long
#define MAX (64*1024*1024)
#define WARPSIZE 32

// Orders the shared memory accesses of the lanes of a warp. A warp is 32
// consecutive work-items, so the sub-group must contain the whole warp: it has
// 32 work-items (reqd_sub_group_size) or is a multiple of 32 (e.g. wave64).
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
  for (int i = start + lane; i < term; i += WARPSIZE) {
    // calculate delta between value to compress and prediction
    // and negate if negative
    if (cbufd[i] >= prev)
      diff = cbufd[i] - prev;
    else
      diff = prev - cbufd[i];

    // count leading zeros in positive delta
    bcount = 8 - (sycl::clz(diff) >> 3);
    if (bcount == 2) bcount = 3; // encode 6 lead-zero bytes as 5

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

  // save final value of off, which is total bytes of compressed output for this chunk
  if (lane == 31) offd[warp] = off;
}

