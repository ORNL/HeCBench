# quicksilver-hip/CMakeLists.txt

set(QS_CUDA_DIR "${CMAKE_SOURCE_DIR}/src/quicksilver-cuda")

add_hecbench_benchmark(
    NAME quicksilver
    MODEL hip
    SOURCES
        ${QS_CUDA_DIR}/CollisionEvent.cu
        ${QS_CUDA_DIR}/CoralBenchmark.cu
        ${QS_CUDA_DIR}/CycleTracking.cu
        ${QS_CUDA_DIR}/DecompositionObject.cu
        ${QS_CUDA_DIR}/DirectionCosine.cu
        ${QS_CUDA_DIR}/EnergySpectrum.cu
        ${QS_CUDA_DIR}/GlobalFccGrid.cu
        ${QS_CUDA_DIR}/GridAssignmentObject.cu
        ${QS_CUDA_DIR}/InputBlock.cu
        ${QS_CUDA_DIR}/MCT.cu
        ${QS_CUDA_DIR}/MC_Adjacent_Facet.cu
        ${QS_CUDA_DIR}/MC_Base_Particle.cu
        ${QS_CUDA_DIR}/MC_Domain.cu
        ${QS_CUDA_DIR}/MC_Facet_Crossing_Event.cu
        ${QS_CUDA_DIR}/MC_Fast_Timer.cu
        ${QS_CUDA_DIR}/MC_Load_Particle.cu
        ${QS_CUDA_DIR}/MC_Location.cu
        ${QS_CUDA_DIR}/MC_Particle_Buffer.cu
        ${QS_CUDA_DIR}/MC_RNG_State.cu
        ${QS_CUDA_DIR}/MC_Segment_Outcome.cu
        ${QS_CUDA_DIR}/MC_SourceNow.cu
        ${QS_CUDA_DIR}/MacroscopicCrossSection.cu
        ${QS_CUDA_DIR}/MeshPartition.cu
        ${QS_CUDA_DIR}/MonteCarlo.cu
        ${QS_CUDA_DIR}/MpiCommObject.cu
        ${QS_CUDA_DIR}/NuclearData.cu
        ${QS_CUDA_DIR}/Parameters.cu
        ${QS_CUDA_DIR}/ParticleVault.cu
        ${QS_CUDA_DIR}/ParticleVaultContainer.cu
        ${QS_CUDA_DIR}/PopulationControl.cu
        ${QS_CUDA_DIR}/SendQueue.cu
        ${QS_CUDA_DIR}/SharedMemoryCommObject.cu
        ${QS_CUDA_DIR}/Tallies.cu
        ${QS_CUDA_DIR}/cmdLineParser.cu
        ${QS_CUDA_DIR}/cudaFunctions.cu
        ${QS_CUDA_DIR}/initMC.cu
        ${QS_CUDA_DIR}/main.cu
        ${QS_CUDA_DIR}/parseUtils.cu
        ${QS_CUDA_DIR}/utils.cu
        ${QS_CUDA_DIR}/utilsMpi.cu
    COMPILE_OPTIONS -DHAVE_HIP -fgpu-rdc -Wno-unused-result
    LINK_LIBRARIES -fgpu-rdc --hip-link
    CATEGORIES simulation
    TEST_REGEX "(?:Figure Of Merit[ \\t]+)([0-9.eE+-]+)"
    TEST_ARGS -n 10000 -N 2
    TEST_TIMEOUT 300
)

if(HECBENCH_ENABLE_TESTING AND HECBENCH_ENABLE_HIP)
    set_tests_properties(quicksilver-hip PROPERTIES ENVIRONMENT "HSA_XNACK=1")
endif()
