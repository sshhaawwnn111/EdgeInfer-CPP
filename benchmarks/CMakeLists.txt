add_executable(benchmark_generate
    benchmark_generate.cu
)

target_link_libraries(benchmark_generate
    PRIVATE
        edgeinfer
        CUDA::cudart
)
