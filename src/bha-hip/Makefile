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

source = main.cu

obj = main.o

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../bha-cuda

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

# The assembly's float atomic adds go to the device allocations (coarse-grained memory), so they
# may lower to the hardware instructions instead of compare-and-swap loops.
CFLAGS += -munsafe-fp-atomics

#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

main.o: main.cu kernels.h ../bha-cuda/reference.h ../bha-cuda/utils.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

# Arguments: <poses> <landmarks> <observations per landmark> <repeat>.
#   10000 1000 2      pose-to-pose factors dominate
#   10000 50000 1     one observation per landmark
#   10000 50000 8     several observations per landmark
#   40000 200000 8    largest, several observations per landmark
run: $(program)
	$(LAUNCHER) ./$(program) 10000 1000 2 100
	$(LAUNCHER) ./$(program) 10000 50000 1 100
	$(LAUNCHER) ./$(program) 10000 50000 8 100
	$(LAUNCHER) ./$(program) 40000 200000 8 100
