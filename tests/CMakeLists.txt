add_executable(operator_integration_test
    operator_integration_test.cu
)

target_link_libraries(operator_integration_test
    PRIVATE edgeinfer
)

add_executable(kv_cache_runtime_test
    kv_cache_runtime_test.cu
)

target_link_libraries(kv_cache_runtime_test
    PRIVATE edgeinfer
)

add_executable(linear_test
    linear_test.cu
)

target_link_libraries(linear_test
    PRIVATE edgeinfer
)

add_executable(attention_layer_test
    attention_layer_test.cu
)

target_link_libraries(attention_layer_test
    PRIVATE edgeinfer
)

add_executable(gqa_causal_test
    gqa_causal_test.cu
)

target_link_libraries(gqa_causal_test
    PRIVATE edgeinfer
)

add_executable(transformer_ops_test
    transformer_ops_test.cu
)

target_link_libraries(transformer_ops_test
    PRIVATE edgeinfer
)

add_executable(decoder_layer_test
    decoder_layer_test.cu
)

target_link_libraries(decoder_layer_test
    PRIVATE edgeinfer
)

add_executable(safetensors_loader_test
    safetensors_loader_test.cpp
)

target_link_libraries(safetensors_loader_test
    PRIVATE edgeinfer
)

add_executable(qwen_generate_test
    qwen_generate_test.cu
)

target_link_libraries(qwen_generate_test
    PRIVATE edgeinfer
)

add_test(
    NAME OperatorIntegration
    COMMAND operator_integration_test
)

add_test(
    NAME KVCacheRuntime
    COMMAND kv_cache_runtime_test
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
    NAME CausalGQACorrectness
    COMMAND gqa_causal_test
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
    NAME SafetensorsLoader
    COMMAND safetensors_loader_test
)

add_test(
    NAME QwenGreedyGeneration
    COMMAND qwen_generate_test
        "${PROJECT_SOURCE_DIR}/models/qwen2.5-0.5b"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/greedy_reference"
)
