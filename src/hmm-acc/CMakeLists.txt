# hmm-acc/CMakeLists.txt

add_hecbench_benchmark(
    NAME hmm
    MODEL acc
    SOURCES HiddenMarkovModel.cpp ViterbiCPU.cpp ViterbiGPU.cpp
    CATEGORIES math
)
