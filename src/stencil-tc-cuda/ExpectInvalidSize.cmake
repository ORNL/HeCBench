execute_process(
    COMMAND "${PROGRAM}" 0 1 "${DIMS}" "${SIZE}" 1 1
    RESULT_VARIABLE status
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
    TIMEOUT 5)
if(NOT "${status}" STREQUAL "1" OR NOT stderr MATCHES "^${DIAGNOSTIC}")
    message(FATAL_ERROR "Expected exit 1 and '${DIAGNOSTIC}', got ${status}:\n${stdout}${stderr}")
endif()
