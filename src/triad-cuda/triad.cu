#include <cmath>
#include <math.h>
#include <string.h>
#include <cuda.h>

#include "OptionParser.h"
#include "Timer.h"
#include "Utility.h"

// ****************************************************************************
// Function: addBenchmarkSpecOptions
//
// Purpose:
//   Add benchmark specific options parsing
//
// Arguments:
//   op: the options parser / parameter database
//
// Returns:  nothing
//
// Programmer: Kyle Spafford
// Creation: December 15, 2009
//
// Modifications:
//
// ****************************************************************************
void addBenchmarkSpecOptions(OptionParser &op)
{
  ;
}

// ****************************************************************************
// Function: triad
//
// Purpose:
//   A simple vector addition kernel
//   C = A + s*B
//
// Arguments:
//   A,B - input vectors
//   C - output vectors
//   s - scalar
//
// Returns:  nothing
//
// Programmer: Kyle Spafford
// Creation: December 15, 2009
//
// Modifications:
//
// ****************************************************************************
__global__ void triad(const float*__restrict__ A,
                      const float*__restrict__ B,
                            float*__restrict__ C,
                            float s)
{
  int gid = threadIdx.x + (blockIdx.x * blockDim.x);
  C[gid] = A[gid] + s*B[gid];
}

// ****************************************************************************
// Function: RunBenchmark
//
// Purpose:
//   Implements the Stream Triad benchmark in CUDA.  This benchmark
//   is designed to test CUDA's overall data transfer speed. It executes
//   a vector addition operation with no temporal reuse. Data is read
//   directly from the global memory. This implementation tiles the input
//   array and pipelines the vector addition computation with
//   the data download for the next tile. However, since data transfer from
//   host to device is much more expensive than the simple vector computation,
//   data transfer operations should completely dominate the execution time.
//
// Arguments:
//   resultDB: results from the benchmark are stored in this db
//   op: the options parser (contains input parameters)
//
// Returns:  nothing
//
// Programmer: Kyle Spafford
// Creation: December 15, 2009
//
// Modifications:
//
// ****************************************************************************
void RunBenchmark(OptionParser &op)
{
  const bool verbose = op.getOptionBool("verbose");
  const int n_passes = op.getOptionInt("passes");

  // 256k through 8M bytes
  const int nSizes = 9;
  const int blockSizes[] = { 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384 };
  const int memSize = 16384;
  const int numMaxFloats = 1024 * memSize / sizeof(float);
  const int halfNumFloats = numMaxFloats / 2;

  // Create some host memory pattern
  srand48(8650341L);
  float *h_mem;
  cudaMallocHost((void**)&h_mem, sizeof(float) * numMaxFloats);
  float *h_out;
  cudaMallocHost((void**)&h_out, sizeof(float) * numMaxFloats);

  // Allocate some device memory
  float* d_memA0, *d_memB0, *d_memC0;
  cudaMalloc((void**) &d_memA0, blockSizes[nSizes - 1] * 1024);
  cudaMalloc((void**) &d_memB0, blockSizes[nSizes - 1] * 1024);
  cudaMalloc((void**) &d_memC0, blockSizes[nSizes - 1] * 1024);

  float* d_memA1, *d_memB1, *d_memC1;
  cudaMalloc((void**) &d_memA1, blockSizes[nSizes - 1] * 1024);
  cudaMalloc((void**) &d_memB1, blockSizes[nSizes - 1] * 1024);
  cudaMalloc((void**) &d_memC1, blockSizes[nSizes - 1] * 1024);

  float scalar = 1.75f;

  const int blockSize = 128;

  // Step through sizes forward
  for (int i = 0; i < nSizes; ++i)
  {
    int elemsInBlock = blockSizes[i] * 1024 / sizeof(float);
    for (int j = 0; j < halfNumFloats; ++j)
      h_mem[j] = h_mem[halfNumFloats + j] = (float) (drand48() * 10.0);
    // Zero out the results
    for (int j=0; j<numMaxFloats; ++j) h_out[j] = 0.0f;

    // Copy input memory to the device
    if (verbose) {
      cout << ">> Executing Triad with vectors of length "
        << numMaxFloats << " and block size of "
        << elemsInBlock << " elements." << "\n";
      cout << "Block: " << blockSizes[i] << "KB" << "\n";
    }

    // start submitting blocks of data of size elemsInBlock
    // overlap the computation of one block with the data
    // download for the next block and the results upload for
    // the previous block
    int gridSize = elemsInBlock / blockSize;

    cudaStream_t streams[2];
    cudaStreamCreate(&streams[0]);
    cudaStreamCreate(&streams[1]);

    int TH = Timer::Start();

    // Number of passes. Use a large number for stress testing.
    // A small value is sufficient for computing sustained performance.
    for (int pass = 0; pass < n_passes; ++pass)
    {
      int crtIdx = 0;
      cudaMemcpyAsync(d_memA0, h_mem, blockSizes[i] * 1024,
          cudaMemcpyHostToDevice, streams[0]);
      cudaMemcpyAsync(d_memB0, h_mem, blockSizes[i] * 1024,
          cudaMemcpyHostToDevice, streams[0]);

      triad<<<gridSize, blockSize, 0, streams[0]>>>
        (d_memA0, d_memB0, d_memC0, scalar);

      if (elemsInBlock < numMaxFloats)
      {
        // start downloading data for next block
        cudaMemcpyAsync(d_memA1, h_mem + elemsInBlock, blockSizes[i]
            * 1024, cudaMemcpyHostToDevice, streams[1]);
        cudaMemcpyAsync(d_memB1, h_mem + elemsInBlock, blockSizes[i]
            * 1024, cudaMemcpyHostToDevice, streams[1]);
      }

      int blockIdx = 1;
      unsigned int currStream = 1;
      while (crtIdx < numMaxFloats)
      {
        currStream = blockIdx & 1;
        // Start copying back the answer from the last kernel
        if (currStream)
        {
          cudaMemcpyAsync(h_out + crtIdx, d_memC0, elemsInBlock
              * sizeof(float), cudaMemcpyDeviceToHost, streams[0]);
        }
        else
        {
          cudaMemcpyAsync(h_out + crtIdx, d_memC1, elemsInBlock
              * sizeof(float), cudaMemcpyDeviceToHost, streams[1]);
        }

        crtIdx += elemsInBlock;

        if (crtIdx < numMaxFloats)
        {
          // Execute the kernel
          if (currStream)
          {
            triad<<<gridSize, blockSize, 0, streams[1]>>>
              (d_memA1, d_memB1, d_memC1, scalar);
          }
          else
          {
            triad<<<gridSize, blockSize, 0, streams[0]>>>
              (d_memA0, d_memB0, d_memC0, scalar);
          }
        }

        if (crtIdx+elemsInBlock < numMaxFloats)
        {
          // Download data for next block
          if (currStream)
          {
            cudaMemcpyAsync(d_memA0, h_mem+crtIdx+elemsInBlock,
                blockSizes[i]*1024, cudaMemcpyHostToDevice,
                streams[0]);
            cudaMemcpyAsync(d_memB0, h_mem+crtIdx+elemsInBlock,
                blockSizes[i]*1024, cudaMemcpyHostToDevice,
                streams[0]);
          }
          else
          {
            cudaMemcpyAsync(d_memA1, h_mem+crtIdx+elemsInBlock,
                blockSizes[i]*1024, cudaMemcpyHostToDevice,
                streams[1]);
            cudaMemcpyAsync(d_memB1, h_mem+crtIdx+elemsInBlock,
                blockSizes[i]*1024, cudaMemcpyHostToDevice,
                streams[1]);
          }
        }
        blockIdx += 1;
        currStream = !currStream;
      }
      cudaDeviceSynchronize();

    } // for (int pass = 0; pass < n_passes; ++pass)

    double time = Timer::Stop(TH, "thread synchronize");

    double triad = ((double)numMaxFloats*2.0*n_passes) / (time*1e9);
    if (verbose) std::cout << "Average TriadFlops " << triad << " GFLOPS/s\n";

    double bdwth = ((double)numMaxFloats*sizeof(float)*3.0*n_passes)
                   / (time*1000.*1000.*1000.);
    if (verbose) std::cout << "Average TriadBdwth " << bdwth << " GB/s\n";

    // Checking memory for correctness
    bool ok = true;
    for (int j=0; j<(int)numMaxFloats; ++j)
    {
      const float ref = h_mem[j] + scalar * h_mem[j];
      if (!(std::fabs(h_out[j] - ref) <= 1e-6f * std::fabs(ref)))
      {
        std::cout << "Error; h_out[" << j << "]=" << h_out[j]
                  << " is different from the expected value " << ref
                  << " stopping check\n";
        ok = false;
        break;
      }
    }

    if (ok)
      cout << "PASS\n";
    else
      cout << "FAIL\n";


    cudaStreamDestroy(streams[0]);
    cudaStreamDestroy(streams[1]);
  }

  // Cleanup
  cudaFree(d_memA0);
  cudaFree(d_memB0);
  cudaFree(d_memC0);
  cudaFree(d_memA1);
  cudaFree(d_memB1);
  cudaFree(d_memC1);
  cudaFreeHost(h_mem);
  cudaFreeHost(h_out);
}
