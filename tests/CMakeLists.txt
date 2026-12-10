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

add_executable(gqa_prefill_test
    gqa_prefill_test.cu
)

target_link_libraries(gqa_prefill_test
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

add_executable(real_weights_test
    real_weights_test.cu
)

target_link_libraries(real_weights_test
    PRIVATE edgeinfer
)

add_executable(qwen_layer0_compare_test
    qwen_layer0_compare_test.cu
)

target_link_libraries(qwen_layer0_compare_test
    PRIVATE edgeinfer
)

add_executable(two_layer_test
    two_layer_test.cu
)

target_link_libraries(two_layer_test
    PRIVATE edgeinfer
)

add_executable(transformer_model_test
    transformer_model_test.cu
)

target_link_libraries(transformer_model_test
    PRIVATE edgeinfer
)

add_executable(qwen_multilayer_test
    qwen_multilayer_test.cu
)

target_link_libraries(qwen_multilayer_test
    PRIVATE edgeinfer
)

add_executable(qwen_logits_test
    qwen_logits_test.cu
)

target_link_libraries(qwen_logits_test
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
    NAME BatchedGQACorrectness
    COMMAND gqa_prefill_test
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
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/layer0"
)

add_test(
    NAME QwenLayer0Comparison
    COMMAND qwen_layer0_compare_test
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/layer0"
)

add_test(
    NAME QwenTwoLayerComparison
    COMMAND two_layer_test
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/layer0"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/layer1"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/layer1/reference_official"
)

add_test(
    NAME TransformerModelRegression
    COMMAND transformer_model_test
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/layer0"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/layer1"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/layer1/reference_official"
)

foreach(N IN ITEMS 4 8 24)
    add_test(
        NAME Qwen${N}LayerComparison
        COMMAND qwen_multilayer_test
            ${N}
            "${PROJECT_SOURCE_DIR}"
    )
endforeach()

add_test(
    NAME QwenFullLogits
    COMMAND qwen_logits_test
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/model_head_data"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/model_head_data/reference_official"
)

add_test(
    NAME QwenGreedyGeneration
    COMMAND qwen_generate_test
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/model_head_data"
        "${PROJECT_SOURCE_DIR}/data/qwen2.5-0.5b/greedy_reference"
)
