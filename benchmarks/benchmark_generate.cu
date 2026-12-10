
#include "benchmark_utils.h"
#include "edgeinfer/runtime/inference_engine.h"
#include "edgeinfer/io/tensor_loader.h"

#ifdef EDGEINFER_NSYS_CAPTURE
#include <cuda_profiler_api.h>
#endif

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using edgeinfer::benchmark::Clock;
using edgeinfer::benchmark::elapsed_ms;
using edgeinfer::benchmark::get_gpu_memory;
using edgeinfer::benchmark::percentile;

constexpr double MIB = 1024.0 * 1024.0;
constexpr int MAX_PREFILL_TOKENS = 16;

int main(int argc, char** argv) {
    try {
        if (argc < 4 || argc > 6) {
            std::cerr
                << "Usage: benchmark_generate "
                << "<model_root> <head_dir> "
                << "<reference_dir> [repeats] "
                << "[fp32|fp16]\n";
            return 1;
        }

        const fs::path model_root = argv[1];
        const fs::path head_dir = argv[2];
        const fs::path reference_dir = argv[3];

        int repeats = 5;
        edgeinfer::ModelWeightPrecision precision =
            edgeinfer::ModelWeightPrecision::FP32;

        if (argc >= 5) {
            const std::string arg = argv[4];
            size_t consumed = 0;
            // consumed will be set to the number of characters processed by std::stoi.
            repeats = std::stoi(arg, &consumed);
            
            // if consumed is not equal to the length of the string, it means there were invalid characters in the input.
            if (consumed != arg.size()) {
                throw std::invalid_argument(
                    "Invalid repeats argument");
            }
        }

        if (argc == 6) {
            const std::string arg = argv[5];
            if (arg == "fp32") {
                precision =
                    edgeinfer::ModelWeightPrecision::FP32;
            } else if (arg == "fp16") {
                precision =
                    edgeinfer::ModelWeightPrecision::FP16;
            } else {
                throw std::invalid_argument(
                    "precision must be fp32 or fp16");
            }
        }

        if (repeats < 1 || repeats > 100) {
            throw std::invalid_argument(
                "repeats must be 1..100");
        }

        using edgeinfer::InferenceEngine;
        using edgeinfer::io::TensorLoader;

        const auto prompt =
            TensorLoader::read_token_ids(
                reference_dir / "prompt_ids.txt",
                InferenceEngine::VOCAB_SIZE);

        const auto expected =
            TensorLoader::read_token_ids(
                reference_dir / "expected_ids.txt",
                InferenceEngine::VOCAB_SIZE);

        const int new_tokens =
            static_cast<int>(expected.size());

        if (prompt.size() + expected.size() >
            InferenceEngine::MAX_CONTEXT) {
            throw std::invalid_argument(
                "Sequence exceeds maximum context length");
        }

        // Initialize CUDA before the model-load timer.
        CUDA_CHECK(cudaFree(nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        const auto before = get_gpu_memory();

        auto load_start = Clock::now();

        InferenceEngine engine(
            model_root, head_dir, MAX_PREFILL_TOKENS,
            precision);

        CUDA_CHECK(cudaDeviceSynchronize());
        auto load_end = Clock::now();

        const auto after_load = get_gpu_memory();

        // One warm-up run, excluded from statistics.
        const auto warmup =
            engine.generate(prompt, new_tokens);

        if (warmup != expected) {
            throw std::runtime_error(
                "Warm-up result differs from HF");
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> prefill_timings;
        std::vector<double> decode_timings;
        std::vector<double> end_to_end_timings;
        prefill_timings.reserve(repeats);
        decode_timings.reserve(repeats);
        end_to_end_timings.reserve(repeats);

#ifdef EDGEINFER_NSYS_CAPTURE
        CUDA_CHECK(cudaProfilerStart());
#endif

        for (int trial = 0; trial < repeats; ++trial) {
            CUDA_CHECK(cudaDeviceSynchronize());

            auto start = Clock::now();

            const auto result =
                engine.generate_with_timing(
                    prompt, new_tokens);

            CUDA_CHECK(cudaDeviceSynchronize());
            auto end = Clock::now();

            if (result.tokens != expected) {
                throw std::runtime_error(
                    "Generation mismatch at trial " +
                    std::to_string(trial));
            }

            const double prefill_duration =
                result.timings.prefill_and_first_token_ms;
            const double decode_duration =
                result.timings.decode_ms;
            const double end_to_end_duration =
                elapsed_ms(start, end);

            prefill_timings.push_back(prefill_duration);
            decode_timings.push_back(decode_duration);
            end_to_end_timings.push_back(
                end_to_end_duration);

            std::cout << "Trial " << trial + 1
                      << ": " << std::fixed
                      << std::setprecision(3)
                      << prefill_duration
                      << " ms prefill + first token, "
                      << decode_duration
                      << " ms decode ("
                      << new_tokens - 1 << " tokens), "
                      << end_to_end_duration
                      << " ms end-to-end PASS\n";
        }

#ifdef EDGEINFER_NSYS_CAPTURE
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());
#endif

        const auto after_runs = get_gpu_memory();

        std::sort(prefill_timings.begin(), prefill_timings.end());
        std::sort(decode_timings.begin(), decode_timings.end());
        std::sort(
            end_to_end_timings.begin(),
            end_to_end_timings.end());

        const auto mean = [](const std::vector<double>& values) {
            return std::accumulate(
                values.begin(), values.end(), 0.0)
                / values.size();
        };

        const double median_prefill =
            percentile(prefill_timings, 0.5);
        const double median_decode =
            percentile(decode_timings, 0.5);
        const double mean_decode = mean(decode_timings);
        const double p95_decode =
            percentile(decode_timings, 0.95);
        const double mean_end_to_end =
            mean(end_to_end_timings);
        const double median_end_to_end =
            percentile(end_to_end_timings, 0.5);
        const double p95_end_to_end =
            percentile(end_to_end_timings, 0.95);

        const int decode_tokens = new_tokens - 1;
        const double end_to_end_tps =
            static_cast<double>(new_tokens) /
            (median_end_to_end / 1000.0);

        const double load_ms = elapsed_ms(load_start, load_end);

        const double memory_delta =
            (static_cast<double>(before.free_bytes) -
             static_cast<double>(after_load.free_bytes))
            / MIB;

        std::cout
            << "\n=== EdgeInfer "
            << (precision == edgeinfer::ModelWeightPrecision::FP16
                    ? "FP16" : "FP32")
            << " Benchmark ===\n"
            << "Prompt tokens: " << prompt.size() << "\n"
            << "Max prefill tokens per chunk: "
            << MAX_PREFILL_TOKENS << "\n"
            << "Generated tokens: " << new_tokens << "\n"
            << "Repeats: " << repeats << "\n"
            << "Model load: " << load_ms << " ms\n"
            << "Median prefill + first-token latency: "
            << median_prefill << " ms\n"
            << "Mean decode latency (" << decode_tokens
            << " tokens): " << mean_decode << " ms\n"
            << "Median decode latency: "
            << median_decode << " ms\n"
            << "P95 decode latency: "
            << p95_decode << " ms\n"
            << "Mean end-to-end generation: "
            << mean_end_to_end << " ms\n"
            << "Median end-to-end generation: "
            << median_end_to_end << " ms\n"
            << "P95 end-to-end generation: "
            << p95_end_to_end << " ms\n";

        if (decode_tokens > 0 && median_decode > 0.0) {
            std::cout
                << "Decode-only TPS: "
                << static_cast<double>(decode_tokens) /
                    (median_decode / 1000.0)
                << "\n";
        } else {
            std::cout
                << "Decode-only TPS: N/A "
                << "(no decode steps)\n";
        }

        std::cout
            << "End-to-end generated TPS: "
            << end_to_end_tps << "\n"
            << "GPU free before: "
            << before.free_bytes / MIB << " MiB\n"
            << "GPU free after load: "
            << after_load.free_bytes / MIB << " MiB\n"
            << "GPU free after runs: "
            << after_runs.free_bytes / MIB << " MiB\n"
            << "Free-memory decrease on load: "
            << memory_delta << " MiB\n"
            << "\nCorrectness: ALL PASS\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: "
                  << e.what() << "\n";
        return 1;
    }
}
