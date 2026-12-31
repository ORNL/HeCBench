# ccsd-trpdrv-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME ccsd-trpdrv
    MODEL acc
    SOURCES ccsd_tengy.cpp ccsd_trpdrv.cpp main.cpp
    CATEGORIES simulation
)
