N       = 6
# must be greater than 1 (README)
NP      = 2

# define variables
VPATH   = ./
# the host code (src/*.c and include/) is shared by the CUDA, HIP, and SYCL
# versions and lives in miniDGS-cuda; only the kernels differ
REFDIR ?= ../miniDGS-cuda
HDRDIR  = $(REFDIR)/include
# ParMetis is shared with miniDGS-cuda (src/miniDGS-cuda/3rdParty)
PARMETIS_DIR ?= $(REFDIR)/3rdParty/ParMetis-3.1
# ... and so is the sample mesh
MESH ?= $(REFDIR)/Meshes/FS_K01022.neu

# adjust this for your system
OPENMPI_BINDIR ?= /usr/lib64/openmpi3/bin
MPI_LIB_DIR    ?= $(OPENMPI_BINDIR)/../lib
LAUNCHER  ?=

# SYCL options
SYCLCC    = clang++
GPU       = yes
CUDA      = no
CUDA_ARCH ?= sm_70
HIP       = no
HIP_ARCH  ?= gfx908
#GCC_TOOLCHAIN = "/auto/software/gcc/x86_64/gcc-9.1.0/"

# set options for this machine
# specify which compilers to use for c and linking
CC	= $(OPENMPI_BINDIR)/mpicc
LD	= $(SYCLCC)
#DEBUG   = -g -DDEBUG
FAST    = -O3 -ffast-math

# compiler flags to be used (set to compile with debugging on)
CFLAGS = -Dp_N=$(N) -DNDG3d -I$(HDRDIR) -O3

SYCLFLAGS = -std=c++17 -Wall -fsycl --gcc-toolchain=$(GCC_TOOLCHAIN)

ifeq ($(VENDOR), AdaptiveCpp)
    SYCLFLAGS_TMP := $(SYCLFLAGS)
    SYCLFLAGS = $(filter-out -fsycl, $(SYCLFLAGS_TMP))
endif

ifeq ($(CUDA), yes)
  SYCLFLAGS += -fsycl-targets=nvptx64-nvidia-cuda \
               -Xsycl-target-backend --cuda-gpu-arch=$(CUDA_ARCH)
endif

ifeq ($(HIP), yes)
  SYCLFLAGS += -fsycl-targets=amdgcn-amd-amdhsa \
               -Xsycl-target-backend --offload-arch=$(HIP_ARCH)
endif

ifeq ($(GPU),yes)
  SYCLFLAGS += -DUSE_GPU
endif

# link flags to be used
LDFLAGS	= -I$(HDRDIR) -O3 $(SYCLFLAGS)

# libraries to be linked in
LIBS	= -lm -L$(PARMETIS_DIR)/ -lparmetis -lmetis -L$(MPI_LIB_DIR) -lmpi

# types of files we are going to construct rules for
.SUFFIXES: .c .cpp

# rule for .c files
.c.o:
	$(CC) $(CFLAGS) -o $*.o -c $*.c
.cpp.o:
	$(SYCLCC) $(SYCLFLAGS) $(CFLAGS) $(DEBUG) $(FAST) -o $*.o -c $*.cpp

# objects of the host code, compiled from the shared sources in $(REFDIR)/src
HOST_OBJS = \
	src/Mesh3d.o\
	src/Utils.o\
	src/LoadBalance3d.o\
	src/FacePair3d.o\
	src/ParallelPairs.o\
	src/BuildMaps3d.o\
	src/StartUp3d.o\
	src/MaxwellsRun3d.o\
	src/MaxwellsMPI3d.o\
	src/MaxwellsDriver3d.o\
	src/InitCPU3d.o\
	src/MaxwellsRHS3d.o\
	src/Validate3d.o

# list of objects to be compiled: the kernels are specific to this version
OBJS    = $(HOST_OBJS) src/MaxwellsKernel3d.o

main:$(OBJS)
	$(LD) $(LDFLAGS) -o main $(OBJS) $(LIBS)

# the shared sources are compiled here, next to the objects of this version
$(HOST_OBJS): src/%.o: $(REFDIR)/src/%.c
	$(CC) $(CFLAGS) -o $@ -c $<

# what to do if user types "make clean"
clean :
	rm -rf $(OBJS) main

veryclean :
	make clean
	cd $(PARMETIS_DIR) && make clean

run : main
	$(LAUNCHER) mpiexec -n $(NP) ./main $(MESH)
