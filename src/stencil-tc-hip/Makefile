#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = hipcc
OPTIMIZE  = yes
DEBUG     = no
# MIOPEN=yes also benchmarks the stencil as a MIOpen convolution
MIOPEN    = no
LAUNCHER  ?=

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

source = main.cu

obj = $(source:.cu=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../stencil-tc-cuda

# Linker Flags
LDFLAGS = 

# MIOpen comparison
ifeq ($(MIOPEN),yes)
  CFLAGS  += -DUSE_MIOPEN
  LDFLAGS += -lMIOpen
endif

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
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

%.o: %.cu ../stencil-tc-cuda/reference.h Makefile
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
