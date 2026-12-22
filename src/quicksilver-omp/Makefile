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

source = \
    CollisionEvent.cu \
    CoralBenchmark.cu \
    CycleTracking.cu \
    DecompositionObject.cu \
    DirectionCosine.cu \
    EnergySpectrum.cu \
    GlobalFccGrid.cu \
    GridAssignmentObject.cu \
    InputBlock.cu \
    MCT.cu \
    MC_Adjacent_Facet.cu \
    MC_Base_Particle.cu \
    MC_Domain.cu \
    MC_Facet_Crossing_Event.cu \
    MC_Fast_Timer.cu \
    MC_Load_Particle.cu \
    MC_Location.cu \
    MC_Particle_Buffer.cu \
    MC_RNG_State.cu \
    MC_Segment_Outcome.cu \
    MC_SourceNow.cu \
    MacroscopicCrossSection.cu \
    MeshPartition.cu \
    MonteCarlo.cu \
    MpiCommObject.cu \
    NuclearData.cu \
    Parameters.cu \
    ParticleVault.cu \
    ParticleVaultContainer.cu \
    PopulationControl.cu \
    SendQueue.cu \
    SharedMemoryCommObject.cu \
    Tallies.cu \
    cmdLineParser.cu \
    cudaFunctions.cu \
    initMC.cu \
    main.cu \
    parseUtils.cu \
    utils.cu \
    utilsMpi.cu

obj = $(source:.cu=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -DHAVE_OPENMP -Wno-unused-result \
          -I../quicksilver-cuda

# Linker Flags
LDFLAGS =

ifeq ($(DEVICE),gpu)
  CFLAGS  += -DHAVE_OPENMP_TARGET
  CFLAGS  += -fiopenmp -fopenmp-targets=spir64 -D__STRICT_ANSI__
  LDFLAGS += -fiopenmp -fopenmp-targets=spir64
else
  CFLAGS  += -qopenmp
  LDFLAGS += -qopenmp
endif

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS  += -g -DDEBUG
  LDFLAGS += -g
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj)
	$(CC) $(LDFLAGS) $(obj) -o $@

# Rebuild when a header changes, or when the compiler or its flags change
$(obj): $(wildcard ../quicksilver-cuda/*.hh) .build_flags

.build_flags: FORCE
	@echo '$(CC) $(CFLAGS)' | cmp -s - $@ || echo '$(CC) $(CFLAGS)' > $@

%.o: ../quicksilver-cuda/%.cu
	$(CC) $(CFLAGS) -x c++ -c $< -o $@

clean:
	rm -rf $(program) $(obj) .build_flags

test: $(program)
	./$(program) -n 10000 -N 2

run: $(program)
	$(LAUNCHER) ./$(program)

.PHONY: clean test run FORCE
