#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = nvcc
OPTIMIZE  = yes
DEBUG     = no
ARCH      = sm_60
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
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Xcompiler -Wall -arch=$(ARCH)

# Linker Flags
LDFLAGS =

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g -lineinfo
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

main.o: main.cu kernels.h reference.h utils.h Makefile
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
