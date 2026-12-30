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

source = ../src/beyond.cu

obj = beyond.o

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 --extended-lambda -lstdc++fs \
          -I../3rd-party -Xcompiler -Wall -arch=$(ARCH)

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

$(obj): $(source) ../src/*.hpp ../src/reference.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj) *.txt

CIFAR_DIR = ../dataset/beyond/CIFAR-10
CIFAR_FILES = $(CIFAR_DIR)/cifar-input.txt $(CIFAR_DIR)/cifar-label.bin
CIFAR_URL = https://raw.githubusercontent.com/IDEA-CUHK/SNICIT/main/dataset/beyond/CIFAR-10

$(CIFAR_DIR)/%:
	mkdir -p $(CIFAR_DIR)
	curl -fsSL $(CIFAR_URL)/$* -o $@ || rm -f $@

run: $(program) $(CIFAR_FILES)
	$(LAUNCHER) ./run.sh
