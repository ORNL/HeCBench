#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = icpx
OPTIMIZE  = yes
DEBUG     = no
DEVICE    = gpu
LAUNCHER  ?=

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
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../gbdt-cuda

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

ifeq ($(DEVICE),gpu)
  CFLAGS +=-fiopenmp -fopenmp-targets=spir64 -D__STRICT_ANSI__
else
  CFLAGS +=-qopenmp
  LDFLAGS += -lomptarget
endif
#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernels.h ../gbdt-cuda/reference.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

# Sizes are taken from the experiment scripts and default configuration in
# https://github.com/NVlabs/gbrl_sb3 (tree depth 4, 250 quantile bins):
#   1. Atari RAM, A2C policy:         8 envs x 128 steps, 10M steps
#   2. Football simple115, PPO policy: minibatch 512, 10 epochs, 10M steps
#   3. Football simple115, AWR critic: minibatch 512, 100K-sample value sweep
run: $(program)
	$(LAUNCHER) ./$(program) 1024 128 18 250 4 100 9766 1024 100
	$(LAUNCHER) ./$(program) 512 115 19 250 4 100 195312 512 100
	$(LAUNCHER) ./$(program) 512 115 1 250 4 100 133330 100000 100
