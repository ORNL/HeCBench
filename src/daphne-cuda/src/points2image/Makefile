#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = nvcc
OPTIMIZE  = yes
DEBUG     = no
ARCH      = sm_60
LAUNCHER  ?=

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

SHARED_DATA_PATH = ../../../data/daphne

source = ../common/main.cpp kernel.cu

obj = main.o kernel.o

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Xcompiler -Wall -arch=$(ARCH) -I../include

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
#===============================================================================
# Targets to Build
#===============================================================================
all: $(program) checkdata

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

kernel.o: kernel.cu datatypes.h ../include/benchmark.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

main.o: ../common/main.cpp ../include/benchmark.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

checkdata:
ifeq ($(wildcard $(SHARED_DATA_PATH)/p2i_input.dat),)
	$(warning p2i_input.dat not found. `make run` or CMake downloads it (see ../../../data/daphne/DATA-NOTICE))
endif
ifeq ($(wildcard $(SHARED_DATA_PATH)/p2i_output.dat),)
	$(warning p2i_output.dat not found. `make run` or CMake downloads it (see ../../../data/daphne/DATA-NOTICE))
endif

$(SHARED_DATA_PATH)/p2i_input.dat $(SHARED_DATA_PATH)/p2i_output.dat:
	sh $(SHARED_DATA_PATH)/fetch.sh

clean:
	rm -rf $(program) $(obj)

# TODO: when p > 1, results mismatch
run: $(program) $(SHARED_DATA_PATH)/p2i_input.dat $(SHARED_DATA_PATH)/p2i_output.dat
	$(LAUNCHER) ./$(program) -p 1
