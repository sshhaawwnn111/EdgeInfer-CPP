#include "edgeinfer/io/safetensors_loader.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void append_u16(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value & 0xff));
    bytes.push_back(static_cast<std::uint8_t>(value >> 8));
}

void append_f32(std::vector<std::uint8_t>& bytes, float value) {
    std::uint8_t raw[sizeof(value)];
    std::memcpy(raw, &value, sizeof(value));
    bytes.insert(bytes.end(), raw, raw + sizeof(value));
}

void write_fixture(
    const std::filesystem::path& path,
    const std::string& header,
    const std::vector<std::uint8_t>& payload
) {
    std::string padded_header = header;
    while (padded_header.size() % 8 != 0) {
        padded_header.push_back(' ');
    }

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot create safetensors test fixture");
    }
    const std::uint64_t header_size = padded_header.size();
    std::uint8_t length[8];
    for (unsigned i = 0; i < 8; ++i) {
        length[i] = static_cast<std::uint8_t>(header_size >> (8 * i));
    }
    file.write(reinterpret_cast<const char*>(length), sizeof(length));
    file.write(padded_header.data(),
               static_cast<std::streamsize>(padded_header.size()));
    file.write(reinterpret_cast<const char*>(payload.data()),
               static_cast<std::streamsize>(payload.size()));
    if (!file) {
        throw std::runtime_error("Cannot write safetensors test fixture");
    }
}

bool throws(const std::function<void()>& operation) {
    try {
        operation();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

} // namespace

int main() {
    const auto unique =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("edgeinfer-safetensors-" + std::to_string(unique));

    try {
        std::filesystem::create_directories(directory);
        std::vector<std::uint8_t> payload;
        append_u16(payload, 0x3f80);
        append_u16(payload, 0xc000);
        append_u16(payload, 0x3c00);
        append_u16(payload, 0xc000);
        append_f32(payload, 1.25f);
        append_f32(payload, -2.5f);

        const auto model_path = directory / "fixture.safetensors";
        write_fixture(
            model_path,
            "{\"bf\":{\"dtype\":\"BF16\",\"shape\":[2],"
            "\"data_offsets\":[0,4]},"
            "\"half\":{\"dtype\":\"F16\",\"shape\":[2],"
            "\"data_offsets\":[4,8]},"
            "\"single\":{\"dtype\":\"F32\",\"shape\":[2],"
            "\"data_offsets\":[8,16]},"
            "\"__metadata__\":{\"format\":\"test\"}}",
            payload);

        edgeinfer::io::SafetensorsLoader loader(model_path);
        const auto bf16 = loader.read_tensor(
            "bf", {2}, edgeinfer::io::TensorDType::FP32);
        float bf_values[2];
        std::memcpy(bf_values, bf16.data(), sizeof(bf_values));
        if (bf_values[0] != 1.0f || bf_values[1] != -2.0f) {
            throw std::runtime_error("BF16 to FP32 conversion failed");
        }
        const auto bf16_half = loader.read_tensor(
            "bf", {2}, edgeinfer::io::TensorDType::FP16);
        std::uint16_t converted_half[2];
        std::memcpy(converted_half, bf16_half.data(),
                    sizeof(converted_half));
        if (converted_half[0] != 0x3c00 ||
            converted_half[1] != 0xc000) {
            throw std::runtime_error("BF16 to FP16 conversion failed");
        }

        const auto half = loader.read_tensor(
            "half", {2}, edgeinfer::io::TensorDType::FP16);
        std::uint16_t half_values[2];
        std::memcpy(half_values, half.data(), sizeof(half_values));
        if (half_values[0] != 0x3c00 || half_values[1] != 0xc000) {
            throw std::runtime_error("FP16 zero-conversion read failed");
        }
        const auto half_fp32 = loader.read_tensor(
            "half", {2}, edgeinfer::io::TensorDType::FP32);
        float half_fp32_values[2];
        std::memcpy(half_fp32_values, half_fp32.data(),
                    sizeof(half_fp32_values));
        if (half_fp32_values[0] != 1.0f ||
            half_fp32_values[1] != -2.0f) {
            throw std::runtime_error("FP16 to FP32 conversion failed");
        }

        const auto single = loader.read_tensor(
            "single", {2}, edgeinfer::io::TensorDType::FP32);
        float single_values[2];
        std::memcpy(single_values, single.data(), sizeof(single_values));
        if (single_values[0] != 1.25f || single_values[1] != -2.5f) {
            throw std::runtime_error("FP32 zero-conversion read failed");
        }
        const auto single_fp16 = loader.read_tensor(
            "single", {2}, edgeinfer::io::TensorDType::FP16);
        std::memcpy(half_values, single_fp16.data(), sizeof(half_values));
        if (half_values[0] != 0x3d00 || half_values[1] != 0xc100) {
            throw std::runtime_error("FP32 to FP16 conversion failed");
        }

        if (!throws([&] {
                static_cast<void>(loader.read_tensor(
                    "bf", {1, 2}, edgeinfer::io::TensorDType::FP32));
            }) ||
            !throws([&] {
                static_cast<void>(loader.read_tensor(
                    "missing", {2}, edgeinfer::io::TensorDType::FP32));
            })) {
            throw std::runtime_error(
                "Shape or missing-tensor validation failed");
        }

        std::cout << "Safetensors BF16/F16/F32 loading: PASS\n";
        std::filesystem::remove_all(directory);
        return 0;
    } catch (const std::exception& error) {
        std::filesystem::remove_all(directory);
        std::cerr << "Safetensors loader test failed: "
                  << error.what() << '\n';
        return 1;
    }
}
