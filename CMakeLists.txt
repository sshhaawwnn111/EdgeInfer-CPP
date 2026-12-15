
cmake_minimum_required(VERSION 3.24)

project(EdgeInferCPP LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

option(EDGEINFER_BUILD_PYTHON "Build the pybind11 Python extension" ON)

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

if(EDGEINFER_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    set(Python3_FIND_VIRTUALENV FIRST)
    find_package(Python3 COMPONENTS Interpreter Development.Module QUIET)

    # 若找到 Python，自動透過 python -m pybind11 --cmakedir 取得虛擬環境內的 pybind11 路徑
    if(Python3_Interpreter_FOUND AND NOT pybind11_DIR)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            OUTPUT_VARIABLE pybind11_DIR
            ERROR_QUIET
        )
    endif()


    find_package(pybind11 CONFIG QUIET)

    if(Python3_FOUND AND pybind11_FOUND)
        set_target_properties(edgeinfer PROPERTIES
            POSITION_INDEPENDENT_CODE ON
        )

        pybind11_add_module(edgeinfer_python MODULE
            python/bindings.cpp
        )
        target_link_libraries(edgeinfer_python PRIVATE edgeinfer)
        set_target_properties(edgeinfer_python PROPERTIES
            OUTPUT_NAME edgeinfer
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
        )
        message(STATUS "EdgeInfer Python extension enabled (pybind11 found)")
    else()
        message(WARNING "EDGEINFER_BUILD_PYTHON is ON, but Python3 Development.Module or pybind11 was not found. Skipping Python bindings.")
    endif()
endif()

add_subdirectory(benchmarks)
add_subdirectory(apps)

enable_testing()
add_subdirectory(tests)