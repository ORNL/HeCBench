#ifndef MEMORY_CONTROL_HH
#define MEMORY_CONTROL_HH

#include "gpuPortability.hh"
#include "qs_assert.hh"
#include <cstdio>
#include <cstdlib>
#include <new>

namespace MemoryControl
{
   enum AllocationPolicy {HOST_MEM, UVM_MEM, UNDEFINED_POLICY};

   template <typename T>
   T* allocate(const int size, const AllocationPolicy policy)
   {
      if (size == 0) { return NULL;}
      T* tmp = NULL;
      
      switch (policy)
      {
        case AllocationPolicy::HOST_MEM:
         tmp = new T [size];
         break;
#ifdef HAVE_UVM
        case AllocationPolicy::UVM_MEM:
         {
            void *ptr = nullptr;
            gpuMallocManaged(&ptr, static_cast<size_t>(size) * sizeof(T));
            if (ptr == nullptr)
            {
               fprintf(stderr, "MemoryControl::allocate: gpuMallocManaged failed for %zu bytes\n",
                       static_cast<size_t>(size) * sizeof(T));
               exit(EXIT_FAILURE);
            }
            tmp = static_cast<T*>(ptr);
            for (int i = 0; i < size; ++i)
               new (tmp + i) T();
         }
         break;
#endif
      default:
         qs_assert(false);
         break;
      }
      return tmp;
   }

   template <typename T>
   void deallocate(T* data, const int size, const AllocationPolicy policy)
   {
      if (data == NULL) { return; }
      switch (policy)
      {
        case AllocationPolicy::HOST_MEM:
         delete[] data; 
         break;
#ifdef HAVE_UVM
        case AllocationPolicy::UVM_MEM:
         for (int i=0; i < size; ++i)
            data[i].~T();
         gpuFree(data);
         break;
#endif
      default:
         qs_assert(false);
         break;
      }
   }
}


#endif
