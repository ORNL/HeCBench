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

obj = main.o io.o process.o

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../cm-cuda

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

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

main.o: ../cm-cuda/main.cpp ../cm-cuda/utils.h Makefile
	$(CC) -x hip $(CFLAGS) -c $< -o $@

io.o: ../cm-cuda/io.cpp ../cm-cuda/utils.h Makefile
	$(CC) -x hip $(CFLAGS) -c $< -o $@

process.o: process.cu ../cm-cuda/kernels.h ../cm-cuda/utils.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

../data/cm/cudaMap/reffiles-tab:
	sh ../data/cm/fetch.sh

# the program changes directories, so it needs an absolute path
run: $(program) ../data/cm/cudaMap/reffiles-tab
	$(LAUNCHER) ./$(program) $(abspath ../data/cm/cudaMap)
