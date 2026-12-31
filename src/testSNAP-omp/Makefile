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
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -DREFDATA_TWOJ=14 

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
  CFLAGS +=-fiopenmp -fopenmp-targets=spir64 -D__STRICT_ANSI__ -DOPENMP_TARGET
else
  CFLAGS +=-qopenmp
endif
# SNAP reference headers are stored in this directory (DVC: refdata.tar.gz)
REFDATA_DIR := .
REFDATA_TGZ := $(REFDATA_DIR)/refdata.tar.gz
REFDATA_HDR := $(REFDATA_DIR)/refdata_2J2_W.h

#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp utils.cpp snap.h $(REFDATA_HDR)
	$(CC) $(CFLAGS) -c $< -o $@

$(REFDATA_HDR): $(wildcard $(REFDATA_TGZ))
	@test -f $(REFDATA_TGZ) || { \
	  echo "Missing $(REFDATA_TGZ). From the repository root run: dvc pull src/testSNAP-omp/refdata.tar.gz" >&2; \
	  exit 1; }
	tar --no-same-owner -xzf $(REFDATA_TGZ) -C $(REFDATA_DIR)
	touch $(REFDATA_HDR)

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) --nsteps 100 
