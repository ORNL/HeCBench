#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = clang++
# ONEDNN=yes also benchmarks the stencil as a oneDNN convolution
ONEDNN    = no
ONEDNN_HOME ?=
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  ?=

SYCL      = yes
GPU       = yes
CUDA      = no
CUDA_ARCH ?= sm_80
HIP       = no
HIP_ARCH  ?= gfx90a
#GCC_TOOLCHAIN = "/packages/gcc/10.2.0/"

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
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../stencil-tc-cuda \
          -fsycl --gcc-toolchain=$(GCC_TOOLCHAIN)

ifeq ($(VENDOR), AdaptiveCpp)
    CFLAGS_TMP := $(CFLAGS)
    CFLAGS = $(filter-out -fsycl, $(CFLAGS_TMP))
endif

# Linker Flags
LDFLAGS = 

ifeq ($(CUDA), yes)
  CFLAGS += -fsycl-targets=nvptx64-nvidia-cuda \
            -Xsycl-target-backend --cuda-gpu-arch=$(CUDA_ARCH)
endif

# AMD joint_matrix needs a DPC++ that includes intel/llvm#22682 (see main.cpp).
# Without -fno-bundle-offload-arch the separately compiled
# object is tagged unknown-gfx* and the linked device image has no kernels.
ifeq ($(HIP), yes)
  CFLAGS += -fsycl-targets=amdgcn-amd-amdhsa \
	    -Xsycl-target-backend --offload-arch=$(HIP_ARCH) \
	    -fno-bundle-offload-arch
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

# oneDNN comparison (set ONEDNN_HOME if oneDNN is not on the default paths)
ifeq ($(ONEDNN),yes)
  CFLAGS  += -DUSE_ONEDNN
  ifneq ($(ONEDNN_HOME),)
    CFLAGS  += -I$(ONEDNN_HOME)/include
    LDFLAGS += -L$(ONEDNN_HOME)/lib
  endif
  LDFLAGS += -ldnnl
endif
#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp ../stencil-tc-cuda/reference.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

# args: <shape 0=box|1=star> <radius 1|3|7> <dims 2|3> <size> <repeat> <verify>
# Four representative cases: both shapes, radii 1/3/7, 2D and 3D.
run: $(program)
	$(LAUNCHER) ./$(program) 0 1 2 1024 100 1
	$(LAUNCHER) ./$(program) 1 7 2 1024 100 1
	$(LAUNCHER) ./$(program) 0 3 3 128 100 1
	$(LAUNCHER) ./$(program) 1 1 3 128 100 1
