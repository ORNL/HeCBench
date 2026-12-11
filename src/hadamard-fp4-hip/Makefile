#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = hipcc
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  ?=

# GPU architecture, for example ARCH=gfx908 or ARCH=gfx942
ARCH      ?=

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
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../hadamard-fp4-cuda

ifneq ($(ARCH),)
  CFLAGS += --offload-arch=$(ARCH)
endif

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

%.o: %.cu ../hadamard-fp4-cuda/reference.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

# DeepSeek-V4 indexer, the path that Hadamard-rotates and then MXFP4-quantizes.
# index_head_dim is 128 and index_n_heads is 64 on both Flash and Pro, so a Q
# launch has rows = tokens * 64. The indexer KV compressor uses compress_ratio
# 4 and one vector per compressed token, so its rows are tokens / 4.
run: $(program)
	@echo "Q, decode, 1 token"
	$(LAUNCHER) ./$(program) 64 128 100
	@echo "KV compressor, 16384 tokens at compress_ratio 4"
	$(LAUNCHER) ./$(program) 4096 128 100
	@echo "Q, decode, 512 sequences"
	$(LAUNCHER) ./$(program) 32768 128 100
	@echo "Q, prefill, 16384 tokens"
	$(LAUNCHER) ./$(program) 1048576 128 100
