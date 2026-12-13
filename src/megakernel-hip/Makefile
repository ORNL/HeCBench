#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = hipcc
OPTIMIZE  = yes
DEBUG     = no
TIMING    = no
LAUNCHER  =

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
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall -I../megakernel-cuda

# Linker Flags
LDFLAGS = 

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
  LDFLAGS  += -g
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

# Record per-instruction timings in the megakernel
ifeq ($(TIMING),yes)
  CFLAGS += -DTIMING_RECORD
endif
#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cu kernels.h ../megakernel-cuda/config.h ../megakernel-cuda/reference.h \
     ../megakernel-cuda/scheduler.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

# <number of layers> <position id> <attention partitions> <repeat>
run: $(program)
	$(LAUNCHER) ./$(program) 16 1023 1 1000
	$(LAUNCHER) ./$(program) 16 1023 2 1000
	$(LAUNCHER) ./$(program) 16 1023 4 1000
