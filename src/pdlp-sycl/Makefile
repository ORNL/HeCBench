#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable. oneMKL needs icpx.
# Set CC=clang++ for the open-source DPC++ compiler with CUDA=yes or HIP=yes.
CC        = icpx
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  ?=

GPU       = yes
CUDA      = no
CUDA_ARCH ?= sm_70
HIP       = no
HIP_ARCH  ?= gfx908
# Paths to cuBLAS and cuSPARSE (CUDA=yes), and hipBLAS and hipSPARSE (HIP=yes)
CUDA_PATH ?= /usr/local/cuda
ROCM_PATH ?= /opt/rocm
# Use sycl_ext_oneapi_enqueue_functions (event-less kernel submission)
EVENTLESS_ENQUEUE = yes
#GCC_TOOLCHAIN = "/auto/software/gcc/x86_64/gcc-9.1.0/"

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

source = main.cpp

obj = $(source:.cpp=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-model=precise -fsycl

ifneq ($(strip $(GCC_TOOLCHAIN)),)
  CFLAGS += --gcc-toolchain=$(GCC_TOOLCHAIN)
endif

ifeq ($(VENDOR), AdaptiveCpp)
    CFLAGS_TMP := $(CFLAGS)
    CFLAGS = $(filter-out -fsycl, $(CFLAGS_TMP))
endif

# Linker Flags
LDFLAGS = 

ifeq ($(CUDA), yes)
  CFLAGS += -fsycl-targets=nvptx64-nvidia-cuda \
            -Xsycl-target-backend --cuda-gpu-arch=$(CUDA_ARCH) \
            -DUSE_CUDA_LIBRARIES -isystem $(CUDA_PATH)/include
  LDFLAGS += -L$(CUDA_PATH)/lib64 -lcublas -lcusparse
else ifeq ($(HIP), yes)
  CFLAGS += -fsycl-targets=amdgcn-amd-amdhsa \
            -Xsycl-target-backend=amdgcn-amd-amdhsa --offload-arch=$(HIP_ARCH) \
            -DUSE_HIP_LIBRARIES -D__HIP_PLATFORM_AMD__ -isystem $(ROCM_PATH)/include
  LDFLAGS += -L$(ROCM_PATH)/lib -lhipblas -lhipsparse
else
  CFLAGS += -qmkl=parallel
endif

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS  += -g -DDEBUG
  LDFLAGS += -g
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

ifeq ($(GPU),yes)
  CFLAGS +=-DUSE_GPU
endif

ifeq ($(EVENTLESS_ENQUEUE),yes)
  CFLAGS += -DUSE_EVENTLESS_ENQUEUE
endif

#===============================================================================
# Targets to Build
#===============================================================================

# Compile and link together. Separate compilation drops this DPC++ AMD
# device image before the runtime can find its kernels.
$(program): $(source) pdlp_kernels.h libraries.h support.h ../include/sycl_enqueue.h \
            ../pdlp-cuda/pdlp_functors.h ../pdlp-cuda/pdlp_types.h ../pdlp-cuda/cvar.h \
            ../pdlp-cuda/reference.h Makefile
	$(CC) $(CFLAGS) $(source) -o $@ $(LDFLAGS)

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 392 5000 10
	$(LAUNCHER) ./$(program) 392 10000 10
	$(LAUNCHER) ./$(program) 392 20000 10
