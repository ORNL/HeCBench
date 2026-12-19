# lsqt-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME lsqt
    MODEL acc
    SOURCES anderson.cpp charge.cpp hamiltonian.cpp lsqt.cpp main.cpp model.cpp model_general.cpp model_lattice.cpp sigma.cpp vector.cpp
    # as Makefile.nvc: DEBUG fixes the random seed
    COMPILE_OPTIONS -DDEBUG
    ENABLE_FASTMATH true
    CATEGORIES simulation
)
