#ifndef SYCL_ENQUEUE_H
#define SYCL_ENQUEUE_H

// Kernel submission without creating an event for each launch.
//
// When USE_EVENTLESS_ENQUEUE is defined and the compiler supports the extension
// sycl_ext_oneapi_enqueue_functions, the wrappers call the extension. Otherwise,
// they call the SYCL 2020 functions.
//
//   submit(q, [&](sycl::handler &cgh) {
//     nd_launch<class name>(cgh, sycl::nd_range<1>(gws, lws),
//                                     [=](sycl::nd_item<1> item) { ... });
//   });
//
// The kernel name is optional. submit() returns no event, so use it with an
// in-order queue and synchronize with the queue's wait().

#include <sycl/sycl.hpp>

#if defined(USE_EVENTLESS_ENQUEUE) && defined(SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS)
#define SYCL_EVENTLESS_SUBMIT 1
#else
#define SYCL_EVENTLESS_SUBMIT 0
#endif

template <typename F>
inline void submit(sycl::queue &q, F &&f) {
#if SYCL_EVENTLESS_SUBMIT
  sycl::ext::oneapi::experimental::submit(q, f);
#else
  q.submit(f);
#endif
}

template <int Dims, typename K>
inline void nd_launch(sycl::handler &cgh, sycl::nd_range<Dims> range,
                      const K &kernel) {
#if SYCL_EVENTLESS_SUBMIT
  sycl::ext::oneapi::experimental::nd_launch(cgh, range, kernel);
#else
  cgh.parallel_for(range, kernel);
#endif
}

template <typename KernelName, int Dims, typename K>
inline void nd_launch(sycl::handler &cgh, sycl::nd_range<Dims> range,
                      const K &kernel) {
#if SYCL_EVENTLESS_SUBMIT
  sycl::ext::oneapi::experimental::nd_launch<KernelName>(cgh, range, kernel);
#else
  cgh.parallel_for<KernelName>(range, kernel);
#endif
}

#endif
