# quicksilver-sycl/CMakeLists.txt

set(QS_CUDA_DIR "${CMAKE_SOURCE_DIR}/src/quicksilver-cuda")

set(QS_SHARED_SOURCES
    ${QS_CUDA_DIR}/CoralBenchmark.cu
    ${QS_CUDA_DIR}/CycleTracking.cu
    ${QS_CUDA_DIR}/DecompositionObject.cu
    ${QS_CUDA_DIR}/DirectionCosine.cu
    ${QS_CUDA_DIR}/EnergySpectrum.cu
    ${QS_CUDA_DIR}/GlobalFccGrid.cu
    ${QS_CUDA_DIR}/GridAssignmentObject.cu
    ${QS_CUDA_DIR}/InputBlock.cu
    ${QS_CUDA_DIR}/MC_Adjacent_Facet.cu
    ${QS_CUDA_DIR}/MC_Base_Particle.cu
    ${QS_CUDA_DIR}/MC_Domain.cu
    ${QS_CUDA_DIR}/MC_Facet_Crossing_Event.cu
    ${QS_CUDA_DIR}/MC_Fast_Timer.cu
    ${QS_CUDA_DIR}/MC_Load_Particle.cu
    ${QS_CUDA_DIR}/MC_Location.cu
    ${QS_CUDA_DIR}/MC_Particle_Buffer.cu
    ${QS_CUDA_DIR}/MC_SourceNow.cu
    ${QS_CUDA_DIR}/MacroscopicCrossSection.cu
    ${QS_CUDA_DIR}/MeshPartition.cu
    ${QS_CUDA_DIR}/MonteCarlo.cu
    ${QS_CUDA_DIR}/MpiCommObject.cu
    ${QS_CUDA_DIR}/Parameters.cu
    ${QS_CUDA_DIR}/ParticleVault.cu
    ${QS_CUDA_DIR}/ParticleVaultContainer.cu
    ${QS_CUDA_DIR}/PopulationControl.cu
    ${QS_CUDA_DIR}/SendQueue.cu
    ${QS_CUDA_DIR}/SharedMemoryCommObject.cu
    ${QS_CUDA_DIR}/Tallies.cu
    ${QS_CUDA_DIR}/cmdLineParser.cu
    ${QS_CUDA_DIR}/parseUtils.cu
    ${QS_CUDA_DIR}/utils.cu
    ${QS_CUDA_DIR}/utilsMpi.cu
)

set_source_files_properties(${QS_SHARED_SOURCES} PROPERTIES LANGUAGE CXX)

add_hecbench_benchmark(
    NAME quicksilver
    MODEL sycl
    SOURCES
        CollisionEvent.cc
        MCT.cc
        MC_RNG_State.cc
        MC_Segment_Outcome.cc
        NuclearData.cc
        cudaFunctions.cc
        initMC.cc
        main.cc
        ${QS_SHARED_SOURCES}
    COMPILE_OPTIONS -DHAVE_SYCL -Wno-unused-result
    CATEGORIES simulation
    TEST_REGEX "(?:Figure Of Merit[ \\t]+)([0-9.eE+-]+)"
    TEST_ARGS -n 10000 -N 2
    TEST_TIMEOUT 300
)

if(HECBENCH_ENABLE_TESTING AND HECBENCH_ENABLE_SYCL)
    set_tests_properties(quicksilver-sycl PROPERTIES ENVIRONMENT "HSA_XNACK=1")
endif()
