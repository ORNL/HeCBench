# quicksilver-cuda/CMakeLists.txt

add_hecbench_benchmark(
    NAME quicksilver
    MODEL cuda
    SOURCES
        CollisionEvent.cu
        CoralBenchmark.cu
        CycleTracking.cu
        DecompositionObject.cu
        DirectionCosine.cu
        EnergySpectrum.cu
        GlobalFccGrid.cu
        GridAssignmentObject.cu
        InputBlock.cu
        MCT.cu
        MC_Adjacent_Facet.cu
        MC_Base_Particle.cu
        MC_Domain.cu
        MC_Facet_Crossing_Event.cu
        MC_Fast_Timer.cu
        MC_Load_Particle.cu
        MC_Location.cu
        MC_Particle_Buffer.cu
        MC_RNG_State.cu
        MC_Segment_Outcome.cu
        MC_SourceNow.cu
        MacroscopicCrossSection.cu
        MeshPartition.cu
        MonteCarlo.cu
        MpiCommObject.cu
        NuclearData.cu
        Parameters.cu
        ParticleVault.cu
        ParticleVaultContainer.cu
        PopulationControl.cu
        SendQueue.cu
        SharedMemoryCommObject.cu
        Tallies.cu
        cmdLineParser.cu
        cudaFunctions.cu
        initMC.cu
        main.cu
        parseUtils.cu
        utils.cu
        utilsMpi.cu
    COMPILE_OPTIONS -DHAVE_CUDA
    CATEGORIES simulation
    TEST_REGEX "(?:Figure Of Merit[ \\t]+)([0-9.eE+-]+)"
    TEST_ARGS -n 10000 -N 2
    TEST_TIMEOUT 300
)
