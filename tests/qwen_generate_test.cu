
#include "edgeinfer/transformer_model.h"
#include "edgeinfer/transformer_ops.h"
#include "edgeinfer/linear.h"
#include "edgeinfer/cuda_check.h"
#include "edgeinfer/io/tensor_loader.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using edgeinfer::io::TensorLoader;

constexpr int H = 896;
constexpr int V = 151936;
constexpr int LAYERS = 24;
constexpr int MAX_CONTEXT = 16;


CudaBuffer upload(const std::vector<float>& host) {
    CudaBuffer device(host.size() * sizeof(float));
    device.copy_from_host(
        host.data(), device.size_bytes());
    return device;
}


std::vector<fs::path> layer_directories(
    const fs::path& root
) {
    std::vector<fs::path> result;

    for (int i = 0; i < LAYERS; ++i) {
        std::string name = "layer" + std::to_string(i);

        fs::path a = root / (name + "_data");
        fs::path b = root / name;

        if (fs::is_directory(a))
            result.push_back(a);
        else if (fs::is_directory(b))
            result.push_back(b);
        else
            throw std::runtime_error(
                "Missing " + name);
    }

    return result;
}

class GreedyRuntime {
public:
    GreedyRuntime(
        const fs::path& layers_root,
        const fs::path& head_dir
    )
        : model_(layer_directories(layers_root), MAX_CONTEXT),
          final_norm_(upload(
              TensorLoader::read_fp32(head_dir / "final_norm.bin", H))),
          embedding_host_(TensorLoader::read_fp32(
              head_dir / "embedding.bin",
              static_cast<size_t>(V) * H)),
          embedding_gpu_(upload(embedding_host_)),
          input_(H * sizeof(float)),
          decoder_output_(H * sizeof(float)),
          normalized_(H * sizeof(float)),
          logits_gpu_(static_cast<size_t>(V) * sizeof(float)),
          logits_host_(V)
    {
        // Use the default stream, consistent with
        // the existing DecoderLayer implementation.
        head_handle_.set_stream(nullptr);
    }

    // Consume exactly one token at the current
    // KV-cache position and predict the next ID.
    int consume_token(int token_id) {
        if (token_id < 0 || token_id >= V) {
            throw std::out_of_range("Invalid token ID");
        }

        if (model_.cache_length() >= MAX_CONTEXT) {
            throw std::out_of_range("Context limit reached");
        }

        // Host-side embedding lookup:
        // embedding[token_id, :]
        const float* embedding =
            embedding_host_.data() +
            static_cast<size_t>(token_id) * H;

        input_.copy_from_host(
            embedding, H * sizeof(float));

        // Complete 24-layer Decoder.
        model_.forward(
            input_.as<float>(),
            decoder_output_.as<float>());

        // Final RMSNorm.
        edgeinfer::rmsnorm_fp32(
            decoder_output_.as<float>(),
            final_norm_.as<float>(),
            normalized_.as<float>(),
            H,
            1e-6f);

        // Tied LM Head: logits = embedding * hidden.
        edgeinfer::linear_fp32(
            head_handle_.get(),
            normalized_.as<float>(),
            embedding_gpu_.as<float>(),
            logits_gpu_.as<float>(),
            1, H, V);

        CUDA_CHECK(cudaDeviceSynchronize());

        logits_gpu_.copy_to_host(
            logits_host_.data(),
            static_cast<size_t>(V) * sizeof(float));

        // Check before argmax.
        for (float x : logits_host_) {
            if (!std::isfinite(x)) {
                throw std::runtime_error(
                    "Non-finite logits");
            }
        }

        return static_cast<int>(
            std::max_element(
                logits_host_.begin(),
                logits_host_.end()
            ) - logits_host_.begin());
    }

    int cache_length() const {
        return model_.cache_length();
    }

    void reset() {
        model_.reset();
    }

private:
    edgeinfer::TransformerModel model_;
    edgeinfer::CublasHandle head_handle_;

    CudaBuffer final_norm_;

    // Retain the original embedding on CPU for
    // token lookup, and on GPU as the LM Head.
    std::vector<float> embedding_host_;
    CudaBuffer embedding_gpu_;

    CudaBuffer input_;
    CudaBuffer decoder_output_;
    CudaBuffer normalized_;
    CudaBuffer logits_gpu_;

    std::vector<float> logits_host_;
};

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr
                << "Usage: qwen_generate_test "
                << "<layers_root> "
                << "<model_head_dir> "
                << "<greedy_reference_dir>\n";
            return 1;
        }

        fs::path layers_root(argv[1]);
        fs::path head_dir(argv[2]);
        fs::path reference_dir(argv[3]);

        const auto prompt = TensorLoader::read_token_ids(
            reference_dir / "prompt_ids.txt", V);

        const auto expected = TensorLoader::read_token_ids(
            reference_dir / "expected_ids.txt", V);

        if (prompt.size() + expected.size()
            > MAX_CONTEXT) {
            throw std::runtime_error(
                "Prompt + generation exceeds 16 tokens");
        }

        GreedyRuntime runtime(layers_root, head_dir);

        std::cout
            << "EdgeInfer-CPP Greedy Generation\n"
            << "Layers: " << LAYERS << "\n"
            << "Prompt tokens: " << prompt.size() << "\n"
            << "Generate tokens: " << expected.size()
            << "\n\n";

        // Prefill the prompt sequentially.
        // This is not parallel/batched prefill.
        int next_id = -1;

        for (size_t i = 0; i < prompt.size(); ++i) {
            next_id = runtime.consume_token(prompt[i]);

            std::cout
                << "Prompt token " << i
                << ": " << prompt[i]
                << " | cache_length="
                << runtime.cache_length()
                << "\n";
        }

        bool all_pass = true;
        std::vector<int> generated;

        // The output from the last prompt token is
        // the first generated token.
        for (size_t step = 0; step < expected.size(); ++step) {
            if (step > 0) {
                // Feed back the previous GPU prediction.
                next_id = runtime.consume_token(
                    generated.back());
            }

            generated.push_back(next_id);

            const bool matched =
                next_id == expected[step];

            const int expected_cache =
                static_cast<int>(
                    prompt.size() + step);

            const bool cache_ok =
                runtime.cache_length() == expected_cache;

            bool passed = matched && cache_ok;
            all_pass &= passed;

            std::cout
                << "Step " << step
                << " HF=" << expected[step]
                << " GPU=" << next_id
                << " cache_length="
                << runtime.cache_length()
                << (passed ? " PASS" : " FAIL")
                << "\n";
        }

        std::cout << "\nGenerated IDs:";
        for (int id : generated)
            std::cout << " " << id;
        std::cout << "\n";

        runtime.reset();
        const bool reset_ok =
            runtime.cache_length() == 0;

        all_pass &= reset_ok;

        std::cout
            << "Cache reset: "
            << (reset_ok ? "PASS" : "FAIL")
            << "\n";

        std::cout
            << "\nFinal result: "
            << (all_pass ? "ALL PASS" : "FAIL")
            << "\n";

        return all_pass ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr
            << "Error: " << e.what() << "\n";
        return 1;
    }
}
