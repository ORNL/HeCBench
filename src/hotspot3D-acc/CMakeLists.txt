# hotspot3D-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME hotspot3D
    MODEL acc
    SOURCES 3D.cpp 3D_helper.cpp
    CATEGORIES simulation
)
# Built as C++14, as Makefile.nvc does: with C++17, nvc++ 26.3 and 26.11
# generate a collapse(2) kernel that fails with an illegal address.
if(TARGET hotspot3D-acc)
    set_target_properties(hotspot3D-acc PROPERTIES CXX_STANDARD 14)
endif()
