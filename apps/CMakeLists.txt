add_executable(edgeinfer_generate
    edgeinfer_generate.cpp
)

target_link_libraries(edgeinfer_generate
    PRIVATE edgeinfer
)
