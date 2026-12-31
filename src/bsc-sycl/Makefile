#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = clang++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

GPU       = yes
CUDA      = no
CUDA_ARCH = sm_90
HIP       = no
HIP_ARCH  = gfx908
#GCC_TOOLCHAIN = "/auto/software/gcc/x86_64/gcc-9.1.0/"

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

source = main.cpp ../bsc-cuda/block_sparse_cholesky_analysis.cpp

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -fsycl -I../bsc-cuda

ifneq ($(GCC_TOOLCHAIN),)
  CFLAGS += --gcc-toolchain=$(GCC_TOOLCHAIN)
endif

ifeq ($(VENDOR), AdaptiveCpp)
    CFLAGS_TMP := $(CFLAGS)
    CFLAGS = $(filter-out -fsycl, $(CFLAGS_TMP))
endif

# Linker Flags
LDFLAGS =

ifeq ($(CUDA), yes)
  # Lower the float atomic add to atom.add.f32 instead of a compare-and-swap loop
  CFLAGS += -fsycl-targets=nvptx64-nvidia-cuda \
            -Xsycl-target-backend --cuda-gpu-arch=$(CUDA_ARCH) \
            -mllvm -nvptx-allow-ftz-atomics
endif

ifeq ($(HIP), yes)
  CFLAGS += -fsycl-targets=amdgcn-amd-amdhsa \
	    -Xsycl-target-backend --offload-arch=$(HIP_ARCH)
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
#===============================================================================
# Targets to Build
#===============================================================================

# Compile and link together so DPC++ bundles the AMD device image.
$(program): $(source) kernels.h ../bsc-cuda/reference.h ../bsc-cuda/utils.h \
            ../bsc-cuda/block_sparse_cholesky_analysis.h Makefile
	$(CC) $(CFLAGS) $(source) -o $@ $(LDFLAGS)

clean:
	rm -f $(program)

# Arguments: <grid width> <grid height> <block size> <number of grids> <repeat>.
# The two kernel paths, plus a larger run of the many-graph path:
#   150 150 6 1   one pose graph, wide panels only, CTA kernels
#   4 4 3 512     many independent graphs, every panel small, warp kernels
#   32 32 6 128   many larger graphs, both kernel paths
#   300 300 6 1   largest single graph
run: $(program)
	$(LAUNCHER) ./$(program) 150 150 6 1 100
	$(LAUNCHER) ./$(program) 4 4 3 512 100
	$(LAUNCHER) ./$(program) 32 32 6 128 100
	$(LAUNCHER) ./$(program) 300 300 6 1 100
