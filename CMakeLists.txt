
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
    src/io/safetensors_loader.cpp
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

add_subdirectory(benchmarks)
add_subdirectory(apps)

enable_testing()
add_subdirectory(tests)