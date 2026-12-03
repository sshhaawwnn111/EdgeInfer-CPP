
cmake_minimum_required(VERSION 3.24)

project(EdgeInferCPP LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# RTX 4050 Laptop GPU: Ada, compute capability 8.9
set(CMAKE_CUDA_ARCHITECTURES 89)

add_library(edgeinfer STATIC
    src/kernels/rope.cu
    src/kernels/gqa_attention.cu
    src/kernels/linear.cu
    src/kernels/transformer_ops.cu

    src/model/attention_layer.cpp
    src/model/decoder_layer.cpp
    src/model/transformer_model.cpp

    src/io/tensor_loader.cpp
    src/runtime/kv_cache.cpp
    src/runtime/model_weights.cpp
    src/runtime/inference_engine.cpp
)

target_include_directories(edgeinfer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

find_package(CUDAToolkit REQUIRED)

target_link_libraries(edgeinfer
    PUBLIC CUDA::cublas
)

add_executable(operator_integration_test
    tests/operator_integration_test.cu
)

target_link_libraries(operator_integration_test
    PRIVATE edgeinfer
)

add_executable(linear_test
    tests/linear_test.cu
)

target_link_libraries(linear_test
    PRIVATE edgeinfer
)

# Full single-token attention layer test
add_executable(attention_layer_test
    tests/attention_layer_test.cu
)

target_link_libraries(attention_layer_test
    PRIVATE edgeinfer
)


add_executable(transformer_ops_test
    tests/transformer_ops_test.cu
)

target_link_libraries(transformer_ops_test
    PRIVATE edgeinfer
)

add_executable(decoder_layer_test
    tests/decoder_layer_test.cu
)

target_link_libraries(decoder_layer_test
    PRIVATE edgeinfer
)

add_executable(real_weights_test
    tests/real_weights_test.cu
)

target_link_libraries(real_weights_test
    PRIVATE edgeinfer
)

add_executable(qwen_layer0_compare_test
    tests/qwen_layer0_compare_test.cu
)

target_link_libraries(qwen_layer0_compare_test
    PRIVATE edgeinfer
)

add_executable(two_layer_test
    tests/two_layer_test.cu
)

target_link_libraries(two_layer_test
    PRIVATE edgeinfer
)

add_executable(transformer_model_test
    tests/transformer_model_test.cu
)

target_link_libraries(transformer_model_test
    PRIVATE edgeinfer
)

add_executable(qwen_multilayer_test
    tests/qwen_multilayer_test.cu
)

target_link_libraries(qwen_multilayer_test
    PRIVATE edgeinfer
)

add_executable(qwen_logits_test
    tests/qwen_logits_test.cu
)

target_link_libraries(qwen_logits_test
    PRIVATE edgeinfer
)

add_executable(qwen_generate_test
    tests/qwen_generate_test.cu
)

target_link_libraries(qwen_generate_test
    PRIVATE edgeinfer
)

add_executable(edgeinfer_generate
    apps/edgeinfer_generate.cpp
)

target_link_libraries(edgeinfer_generate
    PRIVATE edgeinfer
)

enable_testing()

add_test(
    NAME OperatorIntegration
    COMMAND operator_integration_test
)

add_test(
    NAME LinearCorrectness
    COMMAND linear_test
)

add_test(
    NAME AttentionLayerCorrectness
    COMMAND attention_layer_test
)

add_test(
    NAME TransformerOpsCorrectness
    COMMAND transformer_ops_test
)

add_test(
    NAME DecoderLayerCorrectness
    COMMAND decoder_layer_test
)

add_test(
    NAME RealWeightsRoundTrip
    COMMAND real_weights_test
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/layer0"
)

add_test(
    NAME QwenLayer0Comparison
    COMMAND qwen_layer0_compare_test
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/layer0"
)

add_test(
    NAME QwenTwoLayerComparison
    COMMAND two_layer_test
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/layer0"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/layer1"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/layer1/reference_official"
)

add_test(
    NAME TransformerModelRegression
    COMMAND transformer_model_test
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/layer0"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/layer1"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/layer1/reference_official"
)

foreach(N IN ITEMS 4 8 24)
    add_test(
        NAME Qwen${N}LayerComparison
        COMMAND qwen_multilayer_test
            ${N}
            "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endforeach()

add_test(
    NAME QwenFullLogits
    COMMAND qwen_logits_test
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/model_head_data"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/model_head_data/reference_official"
)

add_test(
    NAME QwenGreedyGeneration
    COMMAND qwen_generate_test
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/model_head_data"
        "${CMAKE_CURRENT_SOURCE_DIR}/data/qwen2.5-0.5b/greedy_reference"
)