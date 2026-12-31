#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = hipcc
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

source = main.cu ../bsc-cuda/block_sparse_cholesky_analysis.cpp

obj = main.o block_sparse_cholesky_analysis.o

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../bsc-cuda

# Linker Flags
LDFLAGS =

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS  += -g
endif


# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

main.o: main.cu kernels.h ../bsc-cuda/reference.h ../bsc-cuda/utils.h \
        ../bsc-cuda/block_sparse_cholesky_analysis.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

block_sparse_cholesky_analysis.o: ../bsc-cuda/block_sparse_cholesky_analysis.cpp \
                                  ../bsc-cuda/block_sparse_cholesky_analysis.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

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
