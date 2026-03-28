cmake_minimum_required(VERSION 3.20)

project(qw35 LANGUAGES C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(QW35_ENABLE_ACCELERATE "Enable Apple Accelerate backend" ON)
option(QW35_ENABLE_METAL "Enable Metal backend bridge" OFF)

if(QW35_ENABLE_METAL AND APPLE)
    enable_language(OBJCXX)
endif()

include(CTest)

add_library(qw35 STATIC
    src/qw35.c
    src/backend/backend_ref.c
    src/core/math_ref.c
    src/model/causal_conv1d.c
    src/model/full_attention.c
    src/model/kv_cache.c
    src/model/linear_attention.c
    src/model/mlp.c
    src/model/model.c
    src/model/model_config.c
    src/model/rmsnorm.c
    src/model/rope.c
    src/runtime/pack_reader.c
    src/runtime/sampler.c
    src/runtime/session.c
    src/runtime/tokenizer.c
)
target_include_directories(qw35 PUBLIC include)

if(QW35_ENABLE_ACCELERATE AND APPLE)
    target_sources(qw35 PRIVATE src/backend/backend_accelerate.c)
    target_link_libraries(qw35 PRIVATE "-framework Accelerate")
endif()

if(QW35_ENABLE_METAL AND APPLE)
    target_sources(qw35 PRIVATE src/backend/backend_metal.mm)
    target_compile_definitions(qw35 PRIVATE QW35_BUILD_METAL=1)
    target_link_libraries(qw35 PRIVATE "-framework Metal")
endif()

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

add_executable(test_rmsnorm
    tests/unit/test_rmsnorm.c
)
target_link_libraries(test_rmsnorm PRIVATE qw35)

add_executable(test_rope
    tests/unit/test_rope.c
)
target_link_libraries(test_rope PRIVATE qw35)

add_executable(test_mlp
    tests/unit/test_mlp.c
)
target_link_libraries(test_mlp PRIVATE qw35)

add_executable(test_full_attention
    tests/unit/test_full_attention.c
)
target_link_libraries(test_full_attention PRIVATE qw35)

add_executable(test_linear_attention_prefill
    tests/unit/test_linear_attention_prefill.c
)
target_link_libraries(test_linear_attention_prefill PRIVATE qw35)

add_executable(test_linear_attention_decode
    tests/unit/test_linear_attention_decode.c
)
target_link_libraries(test_linear_attention_decode PRIVATE qw35)

add_executable(test_tiny_model_decode
    tests/unit/test_tiny_model_decode.c
)
target_link_libraries(test_tiny_model_decode PRIVATE qw35)

add_executable(test_packed_runtime_decode
    tests/unit/test_packed_runtime_decode.c
)
target_link_libraries(test_packed_runtime_decode PRIVATE qw35)

add_executable(test_packed_full_layer_decode
    tests/unit/test_packed_full_layer_decode.c
)
target_link_libraries(test_packed_full_layer_decode PRIVATE qw35)

add_executable(test_session_history
    tests/unit/test_session_history.c
)
target_link_libraries(test_session_history PRIVATE qw35)

add_executable(test_sampler
    tests/unit/test_sampler.c
)
target_link_libraries(test_sampler PRIVATE qw35)

add_executable(test_linear_attention_large_value_dim
    tests/unit/test_linear_attention_large_value_dim.c
)
target_link_libraries(test_linear_attention_large_value_dim PRIVATE qw35)

if(QW35_ENABLE_ACCELERATE AND APPLE)
    add_executable(test_backend_parity
        tests/unit/test_backend_parity.c
    )
    target_link_libraries(test_backend_parity PRIVATE qw35)
endif()

if(QW35_ENABLE_METAL AND APPLE)
    add_executable(test_metal_backend_smoke
        tests/unit/test_metal_backend_smoke.c
    )
    target_link_libraries(test_metal_backend_smoke PRIVATE qw35)
endif()

add_test(NAME test_public_api COMMAND test_public_api)
add_test(NAME test_model_config COMMAND test_model_config)
add_test(NAME test_pack_reader COMMAND test_pack_reader)
add_test(NAME test_tokenizer COMMAND test_tokenizer)
add_test(NAME test_math_ref COMMAND test_math_ref)
add_test(NAME test_rmsnorm COMMAND test_rmsnorm)
add_test(NAME test_rope COMMAND test_rope)
add_test(NAME test_mlp COMMAND test_mlp)
add_test(NAME test_full_attention COMMAND test_full_attention)
add_test(NAME test_linear_attention_prefill COMMAND test_linear_attention_prefill)
add_test(NAME test_linear_attention_decode COMMAND test_linear_attention_decode)
add_test(NAME test_tiny_model_decode COMMAND test_tiny_model_decode)
add_test(NAME test_packed_runtime_decode COMMAND test_packed_runtime_decode)
add_test(NAME test_packed_full_layer_decode COMMAND test_packed_full_layer_decode)
add_test(NAME test_session_history COMMAND test_session_history)
add_test(NAME test_sampler COMMAND test_sampler)
add_test(NAME test_linear_attention_large_value_dim COMMAND test_linear_attention_large_value_dim)
if(QW35_ENABLE_ACCELERATE AND APPLE)
    add_test(NAME test_backend_parity COMMAND test_backend_parity)
endif()
if(QW35_ENABLE_METAL AND APPLE)
    add_test(NAME test_metal_backend_smoke COMMAND test_metal_backend_smoke)
endif()

set_tests_properties(
    test_public_api
    test_model_config
    test_pack_reader
    test_tokenizer
    test_math_ref
    test_rmsnorm
    test_rope
    test_mlp
    test_full_attention
    test_linear_attention_prefill
    test_linear_attention_decode
    test_linear_attention_large_value_dim
    test_tiny_model_decode
    test_packed_runtime_decode
    test_packed_full_layer_decode
    test_session_history
    test_sampler
    PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

if(QW35_ENABLE_ACCELERATE AND APPLE)
    set_tests_properties(
        test_backend_parity
        PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()
if(QW35_ENABLE_METAL AND APPLE)
    set_tests_properties(
        test_metal_backend_smoke
        PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    )
endif()
