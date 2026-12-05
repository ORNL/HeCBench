function(stencil_tc_add_tests model stride_library)
    set(target stencil-tc-${model})
    if(NOT HECBENCH_ENABLE_TESTING OR NOT TARGET ${target})
        return()
    endif()

    foreach(dims IN ITEMS 2 3)
        if(dims EQUAL 2)
            set(shape 0)
            set(radius 7)
        else()
            set(shape 1)
            set(radius 1)
        endif()
        add_test(NAME ${target}-${dims}d
            COMMAND "${Python3_EXECUTABLE}" "${HECBENCH_TEST_RUNNER}"
                --regex "(?m)^PASSED$" --timeout 120
                $<TARGET_FILE:${target}> ${shape} ${radius} ${dims} 64 1 1)
        set_tests_properties(${target}-${dims}d PROPERTIES
            TIMEOUT 120 LABELS "${model};imaging")
    endforeach()

    stencil_tc_add_rejection(${target} invalid-size 2 64junk "size must be a positive int multiple")
    stencil_tc_add_rejection(${target} size-out-of-range 2 4294967360 "size must be a positive int multiple")
    stencil_tc_add_rejection(${target} size-out-of-long-range 2 999999999999999999999 "size must be a positive int multiple")
    stencil_tc_add_rejection(${target} volume-overflow 3 4194304 "size overflows the stencil volume")
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        stencil_tc_add_rejection(${target} byte-overflow 3 2097152 "size overflows the stencil buffer size in bytes")
    endif()
    if(stride_library)
        stencil_tc_add_rejection(${target} stride-overflow-2d 2 65536 "size exceeds the ${stride_library} int tensor stride limit")
        stencil_tc_add_rejection(${target} stride-overflow-3d 3 1344 "size exceeds the ${stride_library} int tensor stride limit")
    endif()
endfunction()

function(stencil_tc_add_rejection target case dims size diagnostic)
    string(REPLACE "stencil-tc-" "" model "${target}")
    add_test(NAME ${target}-${case}
        COMMAND "${CMAKE_COMMAND}" "-DPROGRAM=$<TARGET_FILE:${target}>"
            "-DDIMS=${dims}" "-DSIZE=${size}" "-DDIAGNOSTIC=${diagnostic}"
            -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ExpectInvalidSize.cmake")
    set_tests_properties(${target}-${case} PROPERTIES
        TIMEOUT 10 LABELS "${model};imaging")
endfunction()
