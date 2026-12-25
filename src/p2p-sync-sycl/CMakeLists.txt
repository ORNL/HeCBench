# p2p-sync-sycl/CMakeLists.txt

# On AMD targets HIP allocates the fine-grained memory (see main.cpp)
if(HECBENCH_SYCL_TARGET MATCHES "amdgcn")
    if(DEFINED ENV{ROCM_PATH})
        set(P2P_SYNC_ROCM_PATH $ENV{ROCM_PATH})
    else()
        set(P2P_SYNC_ROCM_PATH /opt/rocm)
    endif()
    set(P2P_SYNC_COMPILE_OPTIONS -DUSE_HIP -D__HIP_PLATFORM_AMD__)
    set(P2P_SYNC_INCLUDE_DIRS ${P2P_SYNC_ROCM_PATH}/include)
    set(P2P_SYNC_LINK_LIBRARIES
        -L${P2P_SYNC_ROCM_PATH}/lib -Wl,-rpath,${P2P_SYNC_ROCM_PATH}/lib
        -lamdhip64)
else()
    set(P2P_SYNC_COMPILE_OPTIONS "")
    set(P2P_SYNC_INCLUDE_DIRS "")
    set(P2P_SYNC_LINK_LIBRARIES "")
endif()

add_hecbench_benchmark(
    NAME p2p-sync
    MODEL sycl
    SOURCES main.cpp
    CATEGORIES bandwidth
    COMPILE_OPTIONS ${P2P_SYNC_COMPILE_OPTIONS}
    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/../p2p-sync-cuda
                 ${P2P_SYNC_INCLUDE_DIRS}
    LINK_LIBRARIES ${P2P_SYNC_LINK_LIBRARIES}
    TEST_ARGS 131072
    TEST_REGEX "(?:LL8,120,)([0-9.]+)"
    TEST_TIMEOUT 120
)
