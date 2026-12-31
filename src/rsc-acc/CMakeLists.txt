# rsc-acc/CMakeLists.txt

set(INC_DIR "${CMAKE_CURRENT_LIST_DIR}/../rsc-cuda")

add_hecbench_benchmark(
    NAME rsc
    MODEL acc
    SOURCES main.cpp model_eval.cpp ${INC_DIR}/model_fitting.cpp
    CATEGORIES math
    LINK_LIBRARIES pthread
)
