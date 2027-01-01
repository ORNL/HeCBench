#include "gpuPortability.hh"
#include "cudaFunctions.hh"
#include "cudaUtils.hh"

#if defined HAVE_SYCL
namespace
{
    sycl::queue* g_sycl_queue = nullptr;
}

sycl::queue& getSyclQueue()
{
    if (g_sycl_queue == nullptr)
    {
#ifdef USE_GPU
        g_sycl_queue = new sycl::queue(sycl::gpu_selector_v, sycl::property::queue::in_order());
#else
        g_sycl_queue = new sycl::queue(sycl::cpu_selector_v, sycl::property::queue::in_order());
#endif
    }
    return *g_sycl_queue;
}

void destroySyclQueue()
{
    if (g_sycl_queue != nullptr)
    {
        delete g_sycl_queue;
        g_sycl_queue = nullptr;
    }
}

void warmup_kernel()
{
    sycl::queue& q = getSyclQueue();
    int* dummy = sycl::malloc_device<int>(1, q);
    q.single_task([=]() { dummy[0] = 0; }).wait();
    sycl::free(dummy, q);
}
#endif
