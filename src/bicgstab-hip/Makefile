ROCM_PATH ?= /opt/rocm
#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = hipcc
OPTIMIZE  = yes
DEBUG     = no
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
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../bicgstab-cuda \
          -I$(ROCM_PATH)/include/hipblas -I$(ROCM_PATH)/include/hipsparse

# Linker Flags
LDFLAGS = -lhipblas -lhipsparse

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

%.o: %.cu ../bicgstab-cuda/utils.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

../data/bicgstab/TEM27623/TEM27623_M.mtx: ../data/bicgstab/TEM27623.tar.gz
	tar --no-same-owner -xzmf $< -C ../data/bicgstab

run: $(program) ../data/bicgstab/TEM27623/TEM27623_M.mtx
	$(LAUNCHER) ./$(program) ../data/bicgstab/TEM27623/TEM27623_M.mtx 100 0
