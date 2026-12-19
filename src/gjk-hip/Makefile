#===============================================================================
# User Options
#===============================================================================

CC        = hipcc
OPTIMIZE  = yes
DEBUG     = no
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

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../gjk-cuda
LDFLAGS =

ifeq ($(DEBUG),yes)
  CFLAGS  += -g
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

main.o: main.cu ../gjk-cuda/math_types.h ../gjk-cuda/gjk_epa.h ../gjk-cuda/scene.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

# Production RL/robotics scale (~4096 worlds x 64 convex pairs/world, MuJoCo default 50 CCD iters)
# Arguments: <num_pairs> <gjk_iterations> <epa_iterations> <repeat>
run: $(program)
	$(LAUNCHER) ./$(program) 65536 35 35 100
	$(LAUNCHER) ./$(program) 262144 50 50 100

.PHONY: clean run
