#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
CC        = hipcc
OPTIMIZE  = yes
DEBUG     = no
HSA_XNACK ?= 1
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
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -DHAVE_HIP -fgpu-rdc -Wno-unused-result -I../quicksilver-cuda

# Linker Flags
LDFLAGS = -fgpu-rdc --hip-link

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
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

$(obj): $(wildcard ../quicksilver-cuda/*.hh)

%.o: ../quicksilver-cuda/%.cu
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

test: $(program)
	HSA_XNACK=$(HSA_XNACK) ./$(program) -n 10000 -N 2

run: $(program)
	HSA_XNACK=$(HSA_XNACK) $(LAUNCHER) ./$(program)
