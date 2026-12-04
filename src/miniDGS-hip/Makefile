N       = 6
# must be greater than 1 (README)
NP      = 2

# define variables
VPATH   = ./
HDRDIR  = ./include
# host reference that validates the GPU results is shared with miniDGS-cuda
REFDIR ?= ../miniDGS-cuda
# ParMetis is shared with miniDGS-cuda (src/miniDGS-cuda/3rdParty)
PARMETIS_DIR ?= ../miniDGS-cuda/3rdParty/ParMetis-3.1

# adjust this for your system
OPENMPI_BINDIR ?= /usr/lib64/openmpi3/bin
ROCM_PATH ?= $(or $(shell hipconfig --rocmpath 2>/dev/null),/opt/rocm)
LAUNCHER  ?=

# set options for this machine
# specify which compilers to use for c and linking
CC	= $(OPENMPI_BINDIR)/mpicc
LD	= $(OPENMPI_BINDIR)/mpicc
HIPCC	= $(ROCM_PATH)/bin/hipcc
#DEBUG   = -g -DDEBUG
FAST    = -O3 -ffast-math

# compiler flags to be used (set to compile with debugging on)
CFLAGS = -Dp_N=$(N) -DNDG3d -DHIP -I$(HDRDIR) -O3

# link flags to be used
LDFLAGS	= -I$(HDRDIR) -O3

# libraries to be linked in
LIBS	= -lm -L$(PARMETIS_DIR)/ -lparmetis -lmetis -L$(ROCM_PATH)/lib -lamdhip64 -lstdc++

# types of files we are going to construct rules for
.SUFFIXES: .c .cu

# rule for .c files
.c.o:
	$(CC) $(CFLAGS) -o $*.o -c $*.c
.cu.o:
	$(HIPCC) -std=c++17 -Wall $(CFLAGS) $(DEBUG) $(FAST) -o $*.o -c $*.cu

# host reference (CPU implementation of the same operator) used by Validate3d
REF_OBJS = src/InitCPU3d.o src/MaxwellsRHS3d.o src/Validate3d.o

# list of objects to be compiled
OBJS    = \
	src/Mesh3d.o\
	src/Utils.o\
	src/LoadBalance3d.o\
	src/FacePair3d.o\
	src/ParallelPairs.o\
	src/BuildMaps3d.o\
	src/StartUp3d.o\
	src/MaxwellsRun3d.o\
	src/MaxwellsMPI3d.o\
	src/MaxwellsKernel3d.o\
	src/MaxwellsDriver3d.o\
	$(REF_OBJS)

main:$(OBJS)
	$(LD) $(LDFLAGS) -o main $(OBJS) $(LIBS)

# shared sources are compiled here, next to the objects of this version
$(REF_OBJS): src/%.o: $(REFDIR)/src/%.c
	$(CC) $(CFLAGS) -o $@ -c $<

# what to do if user types "make clean"
clean :
	rm -rf $(OBJS) main

veryclean :
	make clean
	cd $(PARMETIS_DIR) && make clean

run : main
	$(LAUNCHER) mpiexec -n $(NP) ./main  Meshes/FS_K01022.neu
