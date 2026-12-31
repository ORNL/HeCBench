#===============================================================================
# User Options
#===============================================================================

CC        = icpx
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  ?=

GPU       = yes

#===============================================================================
# Program name & source code list
#===============================================================================

program = main

source = main.cpp

obj = $(source:.cpp=.o)

#===============================================================================
# Sets Flags
#===============================================================================

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../dmrg-cuda -fsycl -qmkl=parallel

LDFLAGS = -qmkl=parallel

ifeq ($(GPU),yes)
  CFLAGS += -DUSE_GPU
endif

ifeq ($(DEBUG),yes)
  CFLAGS += -g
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

%.o: %.cpp ../dmrg-cuda/dmrg.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 1024 5
	$(LAUNCHER) ./$(program) 2048 5
	$(LAUNCHER) ./$(program) 4096 5
	$(LAUNCHER) ./$(program) 8192 5
