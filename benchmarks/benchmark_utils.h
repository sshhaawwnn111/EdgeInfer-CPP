#pragma once

#include "edgeinfer/core/cuda_check.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <vector>

namespace edgeinfer::benchmark {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(
    Clock::time_point start,
    Clock::time_point end
) {
    return std::chrono::duration<double, std::milli>(
        end - start).count();
}

struct GpuMemory {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
};

inline GpuMemory get_gpu_memory() {
    GpuMemory memory;
    CUDA_CHECK(cudaMemGetInfo(
        &memory.free_bytes, &memory.total_bytes));
    return memory;
}

inline double percentile(
    const std::vector<double>& sorted,
    double p
) {
    const auto index = static_cast<size_t>(
        std::ceil(p * sorted.size()) - 1.0);

    return sorted.at(
        std::min(index, sorted.size() - 1));
}

}
