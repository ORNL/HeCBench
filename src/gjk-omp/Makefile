#===============================================================================
# User Options
#===============================================================================

CC        = icpx
OPTIMIZE  = yes
DEBUG     = no
DEVICE    = gpu
LAUNCHER ?=

#===============================================================================
# Program name & source code list
#===============================================================================

program = main
source  = main.cpp
obj     = main.o

#===============================================================================
# Sets Flags
#===============================================================================

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../gjk-cuda
LDFLAGS =

ifeq ($(DEBUG),yes)
  CFLAGS  += -g
  LDFLAGS += -g
endif

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

ifeq ($(DEVICE),gpu)
  CFLAGS += -fiopenmp -fopenmp-targets=spir64 -D__STRICT_ANSI__
else
  CFLAGS += -qopenmp
endif

#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

main.o: main.cpp ../gjk-cuda/math_types.h \
                 ../gjk-cuda/gjk_epa.h \
                 ../gjk-cuda/scene.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

# Production RL/robotics scale (~4096 worlds x 64 convex pairs/world, MuJoCo default 50 CCD iters)
# Arguments: <num_pairs> <gjk_iterations> <epa_iterations> <repeat>
run: $(program)
	$(LAUNCHER) ./$(program) 65536 35 35 100
	$(LAUNCHER) ./$(program) 262144 50 50 100

.PHONY: clean run
