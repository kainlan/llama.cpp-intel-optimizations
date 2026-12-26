#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include "../vendor/hash/sha256/sha256.h"
}

namespace q4r {
// Keep the exact bytes we checked. A later pathname lookup is not a trust boundary.
inline std::string pinned(const std::filesystem::path & path, const char * expected, size_t limit) {
    const auto size = std::filesystem::file_size(path);
    if (!size || size > limit) {
        throw std::runtime_error("invalid Q4R artifact size");
    }
    std::ifstream file(path, std::ios::binary);
    std::string   bytes(size, '\0');
    if (!file.read(bytes.data(), size) || file.peek() != EOF) {
        throw std::runtime_error("short or changing Q4R artifact");
    }
    unsigned char hash[SHA256_DIGEST_SIZE];
    sha256_hash(hash, reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size());
    char hex[2 * SHA256_DIGEST_SIZE + 1];
    for (size_t i = 0; i < sizeof(hash); ++i) {
        std::snprintf(hex + 2 * i, 3, "%02x", unsigned(hash[i]));
    }
    if (std::strcmp(hex, expected)) {
        throw std::runtime_error("Q4R artifact digest mismatch: " + path.string());
    }
    return bytes;
}

struct history {
    history(const std::filesystem::path & ra16,
            const std::filesystem::path & wallref,
            const std::filesystem::path & prompt) :
        doc(nlohmann::json::parse(
            pinned(ra16, "9695f282b0cb0774f351e1c712e20fc40a4ad8af24bfcae20c281d79925af5ec", 10582))),
        rows(pinned(wallref, "7c63ba94f80744b3905b90f065caac117389527b7d4b8068a09f4818a0b01fdf", 127139840)) {
        pinned(prompt, "30a9430524da628c979d9a8d2b03d18625e420901af116ea89e630e040b606c6", 1024 * 1024);
        // Only these settings change from the plain ra16 capture. Wallref supplies bytes, not settings.
        doc["settings"].update({
            { "layers",  40   },
            { "width",   8192 },
            { "experts", 256  },
            { "used",    8    }
        });
    }

    void verify(size_t i, int id, const float * logits, size_t vocab) const {
        if (i >= 128 || !logits || vocab != 248320) {
            throw std::runtime_error("Q4R: invalid history row");
        }
        const int    expected = doc.at("targets").at(i).get<int>();
        const char * row      = rows.data() + i * vocab * sizeof(float);
        const bool   equal    = !std::memcmp(row, logits, vocab * sizeof(float));
        if (expected == id && equal) {
            return;
        }

        // Failed rows are never written. Preserve the first bitwise difference, including signed zero.
        const std::string error = "Q4R: history drift step=" + std::to_string(i) +
                                  " expected_id=" + std::to_string(expected) + " actual_id=" + std::to_string(id);
        for (size_t j = 0; !equal && j < vocab; ++j) {
            uint32_t before, after;
            static_assert(sizeof(float) == sizeof(before));
            std::memcpy(&before, row + j * sizeof(float), sizeof(before));
            std::memcpy(&after, logits + j, sizeof(after));
            if (before != after) {
                char bits[64];
                std::snprintf(bits, sizeof(bits), " expected_bits=0x%08x actual_bits=0x%08x", unsigned(before),
                              unsigned(after));
                throw std::runtime_error(error + " first_logit=" + std::to_string(j) + bits);
            }
        }
        throw std::runtime_error(error + " logits=equal");
    }

    nlohmann::json doc;
    std::string    rows;
};
}  // namespace q4r
