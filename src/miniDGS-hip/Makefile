N       = 6
# must be greater than 1 (README)
NP      = 2

# define variables
VPATH   = ./
HDRDIR  = ./include

# adjust this for your system
OPENMPI_BINDIR ?= /usr/lib64/openmpi3/bin
HIPCC   ?= hipcc
ROCM_PATH ?= $(shell hipconfig --rocmpath 2>/dev/null)
LAUNCHER  ?=

# set options for this machine
# specify which compilers to use for c and linking
CC	= $(OPENMPI_BINDIR)/mpicc
LD	= $(OPENMPI_BINDIR)/mpicc
FAST    = -O3

# compiler flags to be used (set to compile with debugging on)
CFLAGS = -Dp_N=$(N) -DNDG3d -DHIP -I$(HDRDIR) -O3 -I$(ROCM_PATH)/include -D__HIP_PLATFORM_AMD__

# link flags to be used
LDFLAGS	= -I$(HDRDIR) -O3

# libraries to be linked in
LIBS	= -lm -L./3rdParty/ParMetis-3.1/ -lparmetis -lmetis -L$(ROCM_PATH)/lib -lamdhip64

# types of files we are going to construct rules for
.SUFFIXES: .c .cu

# rule for .c files
.c.o:
	$(CC) $(CFLAGS) -o $*.o -c $*.c
.cu.o:
	$(HIPCC) $(CFLAGS) $(FAST) -o $*.o -c $*.cu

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
	src/MaxwellsDriver3d.o

main:$(OBJS)
	$(LD) $(LDFLAGS) -o main $(OBJS) $(LIBS)

# what to do if user types "make clean"
clean :
	rm -rf $(OBJS) main

veryclean :
	make clean
	cd 3rdParty/ParMetis-3.1 && make clean

run :
	$(LAUNCHER) mpiexec -n $(NP) ./main  Meshes/FS_K01022.neu
