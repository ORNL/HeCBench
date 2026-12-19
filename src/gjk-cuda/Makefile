#===============================================================================
# User Options
#===============================================================================

CC        = nvcc
OPTIMIZE  = yes
DEBUG     = no
ARCH      ?= sm_60
LAUNCHER ?=

#===============================================================================
# Program name & source code list
#===============================================================================

program = main
source  = main.cu
obj     = main.o

#===============================================================================
# Sets Flags
#===============================================================================

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Xcompiler -Wall -arch=$(ARCH)
LDFLAGS =

ifeq ($(DEBUG),yes)
  CFLAGS  += -g -lineinfo
  LDFLAGS += -g
endif

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

main.o: main.cu math_types.h gjk_epa.h scene.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

# Production RL/robotics scale (~4096 worlds x 64 convex pairs/world, MuJoCo default 50 CCD iters)
# Arguments: <num_pairs> <gjk_iterations> <epa_iterations> <repeat>
run: $(program)
	$(LAUNCHER) ./$(program) 65536 35 35 100
	$(LAUNCHER) ./$(program) 262144 50 50 100

.PHONY: clean run
