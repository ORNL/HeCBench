N       = 6
# must be greater than 1 (README)
NP      = 2

# define variables
VPATH   = ./
# the host code (src/*.c and include/) is shared by the CUDA, HIP, and SYCL
# versions and lives in miniDGS-cuda; only the kernels differ
REFDIR ?= .
HDRDIR  = $(REFDIR)/include
# the bundled ParMetis and the sample mesh also live in miniDGS-cuda
PARMETIS_DIR ?= $(REFDIR)/3rdParty/ParMetis-3.1
MESH ?= $(REFDIR)/Meshes/FS_K01022.neu

# adjust this for your system
OPENMPI_BINDIR ?= /usr/lib64/openmpi3/bin
CUDADIR ?= $(or $(patsubst %/bin/nvcc,%,$(shell which nvcc 2>/dev/null)),/usr/local/cuda)
LAUNCHER  ?=

# set options for this machine
# specify which compilers to use for c and linking
CC	= $(OPENMPI_BINDIR)/mpicc
LD	= $(OPENMPI_BINDIR)/mpicc
NVCC	= $(CUDADIR)/bin/nvcc
ARCH    = sm_60
#DEBUG   = -g -G -DDEBUG
FAST    = -O3 --use_fast_math

# compiler flags to be used (set to compile with debugging on)
CFLAGS = -Dp_N=$(N) -DNDG3d -I$(HDRDIR) -O3

# link flags to be used
LDFLAGS	= -I$(HDRDIR) -O3

# libraries to be linked in
LIBS	= -lm -L$(PARMETIS_DIR)/ -lparmetis -lmetis -L$(CUDADIR)/lib64 -lcudart -lstdc++

# types of files we are going to construct rules for
.SUFFIXES: .c .cu

# rule for .c files
.c.o:
	$(CC) $(CFLAGS) -o $*.o -c $*.c
.cu.o:
	$(NVCC) -std=c++17 -Xcompiler -Wall -arch=$(ARCH) $(CFLAGS) $(DEBUG) $(FAST) -o $*.o -c $*.cu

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
