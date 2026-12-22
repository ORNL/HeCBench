#ifndef GPUPORTABILITY_HH
#define GPUPORTABILITY_HH

#if defined HAVE_SYCL
    #define HAVE_UVM
    #define GPU_NATIVE
    #include <sycl/sycl.hpp>
    #include <cstddef>

    sycl::queue& getSyclQueue();
    void destroySyclQueue();

    inline void gpuMallocManaged(void **ptr, size_t size)
    {
        *ptr = sycl::malloc_shared(size, getSyclQueue());
    }

    inline void gpuFree(void *ptr)
    {
        if (ptr != nullptr)
        {
            sycl::free(ptr, getSyclQueue());
        }
    }

    inline void gpuDeviceSynchronize()
    {
        getSyclQueue().wait();
    }

    inline void gpuGetDeviceCount(int *count)
    {
#ifdef USE_GPU
        *count = static_cast<int>(sycl::device::get_devices(sycl::info::device_type::gpu).size());
#else
        *count = static_cast<int>(sycl::device::get_devices(sycl::info::device_type::cpu).size());
#endif
    }

    inline void gpuSetDevice(int)
    {
    }

    inline void gpuPeekAtLastError()
    {
    }

    inline void gpuMemPrefetchToDevice(const void *ptr, size_t size, int)
    {
        if (ptr != nullptr && size > 0)
        {
            getSyclQueue().prefetch(ptr, size);
        }
    }

    inline void gpuMemPrefetchToHost(const void *, size_t)
    {
    }
#elif defined HAVE_OPENMP_TARGET
    // Allocate host/device shared memory explicitly rather than relying on
    // "#pragma omp requires unified_shared_memory", which many GPUs reject.
    #define HAVE_UVM
    #include <omp.h>
    #include <cstddef>
    #include <cstdlib>

    // LLVM-based OpenMP runtimes (AMD, Intel) provide these. They are weak so
    // that they are null with other runtimes (nvc++), where malloc returns
    // managed memory when building with -gpu=mem:managed.
    extern "C" __attribute__((weak)) void *llvm_omp_target_alloc_shared(size_t, int);
    extern "C" __attribute__((weak)) void llvm_omp_target_free_shared(void *, int);

    inline bool useOmpSharedAlloc()
    {
        return llvm_omp_target_alloc_shared && llvm_omp_target_free_shared &&
               omp_get_num_devices() > 0;
    }

    inline void gpuMallocManaged(void **ptr, size_t size)
    {
        *ptr = useOmpSharedAlloc()
             ? llvm_omp_target_alloc_shared(size, omp_get_default_device())
             : malloc(size);
    }

    inline void gpuFree(void *ptr)
    {
        if (ptr == nullptr) return;
        if (useOmpSharedAlloc())
            llvm_omp_target_free_shared(ptr, omp_get_default_device());
        else
            free(ptr);
    }
#else
#if defined __CUDACC__ || defined TARGET_NVIDIA
    #define __DO_CUDA
    #define __PREFIX cuda
    #define HAVE_UVM
    #include <cuda.h>
    #include <cuda_runtime.h>
    #include <cuda_runtime_api.h>
#elif defined __HIPCC__ || defined TARGET_AMD
    #define __DO_HIP
    #define __PREFIX hip
    #define HAVE_UVM
    #if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
        #define __HIP_PLATFORM_AMD__
    #endif
    #include <hip/hip_runtime.h>
#else
    #define __PREFIX invalid
#endif

#if defined HAVE_CUDA || defined HAVE_HIP
    #define GPU_NATIVE
#endif


#ifdef __DO_CUDA
#endif

#ifdef __DO_HIP
#endif

#if defined HAVE_UVM
    #define VAR_MEM MemoryControl::AllocationPolicy::UVM_MEM
#else
    #define VAR_MEM MemoryControl::AllocationPolicy::HOST_MEM
#endif  

#define CONCAT_(A, B) A ## B
#define CONCAT(A1, B1) CONCAT_(A1, B1)

#include <cstdio>
#include <cstdlib>

#define gpuError_t            CONCAT(__PREFIX, Error_t)
#define gpuSuccess            CONCAT(__PREFIX, Success)
#define gpuGetErrorString     CONCAT(__PREFIX, GetErrorString)
#define gpuMallocManaged      CONCAT(__PREFIX, MallocManaged)
#define gpuFree               CONCAT(__PREFIX, Free)
#define gpuDeviceSynchronize  CONCAT(__PREFIX, DeviceSynchronize)
#define gpuGetDeviceCount     CONCAT(__PREFIX, GetDeviceCount)
#define gpuSetDevice          CONCAT(__PREFIX, SetDevice)
#define gpuPeekAtLastError    CONCAT(__PREFIX, PeekAtLastError)
#define gpuMemPrefetchAsync   CONCAT(__PREFIX, MemPrefetchAsync)
#define gpuCpuDeviceId        CONCAT(__PREFIX, CpuDeviceId)

#if defined GPU_NATIVE
inline void gpuCheckError(gpuError_t err, const char *file, int line)
{
    if (err != gpuSuccess)
    {
        fprintf(stderr, "GPU error at %s:%d: %s\n", file, line, gpuGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}
#define GPU_CHECK(call) gpuCheckError((call), __FILE__, __LINE__)
#endif

#if defined HAVE_UVM
inline void gpuMemPrefetchToDevice(const void *ptr, size_t size, int device)
{
    if (ptr != nullptr && size > 0)
    {
#if defined(__DO_CUDA) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        cudaMemLocation loc;
        loc.type = cudaMemLocationTypeDevice;
        loc.id = device;
        (void)cudaMemPrefetchAsync(ptr, size, loc, 0, 0);
#else
        (void)gpuMemPrefetchAsync(ptr, size, device, 0);
#endif
    }
}

inline void gpuMemPrefetchToHost(const void *ptr, size_t size)
{
    if (ptr != nullptr && size > 0)
    {
#if defined(__DO_CUDA) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        cudaMemLocation loc;
        loc.type = cudaMemLocationTypeHost;
        loc.id = 0;
        (void)cudaMemPrefetchAsync(ptr, size, loc, 0, 0);
#else
        (void)gpuMemPrefetchAsync(ptr, size, gpuCpuDeviceId, 0);
#endif
    }
}
#endif


#undef __DO_CUDA
#undef __DO_HIP
#endif // #if defined HAVE_SYCL

#if defined HAVE_UVM
    #ifndef VAR_MEM
        #define VAR_MEM MemoryControl::AllocationPolicy::UVM_MEM
    #endif
#else
    #ifndef VAR_MEM
        #define VAR_MEM MemoryControl::AllocationPolicy::HOST_MEM
    #endif
#endif

#endif // #ifndef GPUPORTABILITY_HH
