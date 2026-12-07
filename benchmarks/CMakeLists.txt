add_executable(benchmark_generate
    benchmark_generate.cu
)

option(EDGEINFER_NSYS_CAPTURE
    "Enable CUDA profiler capture markers" OFF)

if(EDGEINFER_NSYS_CAPTURE)
    target_compile_definitions(benchmark_generate
        PRIVATE EDGEINFER_NSYS_CAPTURE)
endif()

target_link_libraries(benchmark_generate
    PRIVATE
        edgeinfer
        CUDA::cudart
)
