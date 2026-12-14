
#include "edgeinfer/runtime/inference_engine.h"

#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int parse_int(const std::string& s) {
    std::size_t used = 0;
    long long value = std::stoll(s, &used);

    if (used != s.size() ||
        value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Invalid integer: " + s);
    }

    return static_cast<int>(value);
}

void print_usage(const char* program) {
    std::cout
        << "Usage: " << program << " [options]\n"
        << "  --model-root PATH (model directory or model.safetensors)\n"
        << "  --precision fp16|fp32 (default: fp32)\n"
        << "  --prompt-ids ID [ID ...]\n"
        << "  --max-new-tokens N\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_root =
            "models/qwen2.5-0.5b";

        std::vector<int> prompt_ids;
        int max_new_tokens = 5;
        edgeinfer::ModelWeightPrecision precision =
            edgeinfer::ModelWeightPrecision::FP32;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];

            if (arg == "--help") {
                print_usage(argv[0]);
                return 0;
            }

            if (arg == "--model-root" ||
                arg == "--max-new-tokens" ||
                arg == "--precision") {

                if (i + 1 >= argc)
                    throw std::invalid_argument(
                        "Missing value for " + arg);

                std::string value = argv[++i];

                if (arg == "--model-root")
                    model_root = value;
                else if (arg == "--precision") {
                    if (value == "fp16") {
                        precision =
                            edgeinfer::ModelWeightPrecision::FP16;
                    } else if (value == "fp32") {
                        precision =
                            edgeinfer::ModelWeightPrecision::FP32;
                    } else {
                        throw std::invalid_argument(
                            "Precision must be fp16 or fp32");
                    }
                } else {
                    max_new_tokens = parse_int(value);
                }

            } else if (arg == "--prompt-ids") {
                while (i + 1 < argc &&
                       argv[i + 1][0] != '-') {
                    prompt_ids.push_back(
                        parse_int(argv[++i]));
                }
            } else {
                throw std::invalid_argument(
                    "Unknown argument: " + arg);
            }
        }

        if (prompt_ids.empty()) {
            throw std::invalid_argument(
                "Provide at least one --prompt-ids value");
        }

        // Validate before allocating model weights.
        if (max_new_tokens <= 0 ||
            prompt_ids.size() + 
                static_cast<std::size_t>(max_new_tokens) >
                edgeinfer::InferenceEngine::MAX_CONTEXT) {
            throw std::invalid_argument(
                "Prompt + generated tokens must fit "
                "within 128 tokens");
        }

        for (int id : prompt_ids) {
            if (id < 0 ||
                id >= edgeinfer::InferenceEngine::VOCAB_SIZE)
                throw std::invalid_argument(
                    "Token ID out of range");
        }

        edgeinfer::InferenceEngine engine(model_root, precision);
        const auto generated = engine.generate(prompt_ids, max_new_tokens);

        std::cout << "Generated token IDs:";

        for (int id : generated)
            std::cout << ' ' << id;

        std::cout << '\n';
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
