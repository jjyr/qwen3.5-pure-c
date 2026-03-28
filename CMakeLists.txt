cmake_minimum_required(VERSION 3.20)

project(qw35 LANGUAGES C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

include(CTest)

add_library(qw35 STATIC
    src/qw35.c
    src/backend/backend_ref.c
    src/core/math_ref.c
    src/model/model_config.c
    src/runtime/pack_reader.c
    src/runtime/tokenizer.c
)
target_include_directories(qw35 PUBLIC include)

add_executable(qw35_cli
    src/cli/main.c
)
target_link_libraries(qw35_cli PRIVATE qw35)

add_executable(test_public_api
    tests/unit/test_public_api.c
)
target_link_libraries(test_public_api PRIVATE qw35)

add_executable(test_model_config
    tests/unit/test_model_config.c
)
target_link_libraries(test_model_config PRIVATE qw35)

add_executable(test_pack_reader
    tests/unit/test_pack_reader.c
)
target_link_libraries(test_pack_reader PRIVATE qw35)

add_executable(test_tokenizer
    tests/unit/test_tokenizer.c
)
target_link_libraries(test_tokenizer PRIVATE qw35)

add_executable(test_math_ref
    tests/unit/test_math_ref.c
)
target_link_libraries(test_math_ref PRIVATE qw35)

add_test(NAME test_public_api COMMAND test_public_api)
add_test(NAME test_model_config COMMAND test_model_config)
add_test(NAME test_pack_reader COMMAND test_pack_reader)
add_test(NAME test_tokenizer COMMAND test_tokenizer)
add_test(NAME test_math_ref COMMAND test_math_ref)

set_tests_properties(
    test_public_api
    test_model_config
    test_pack_reader
    test_tokenizer
    test_math_ref
    PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
