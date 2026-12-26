// Offline, never link or initialize a backend. Arguments are archived plain files, not a model.
#include "q4r-history.hpp"

static void expect_drift(const q4r::history & h,
                         size_t               step,
                         int                  id,
                         const float *        logits,
                         size_t               vocab,
                         const std::string &  expected) {
    try {
        h.verify(step, id, logits, vocab);
    } catch (const std::runtime_error & e) {
        if (std::string(e.what()).find(expected) != std::string::npos) {
            return;
        }
        throw;
    }
    throw std::runtime_error("accepted mismatched history");
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 2;
    }
    try {
        q4r::history       h(argv[1], argv[2], argv[3]);
        std::ifstream      rows(argv[2], std::ios::binary);
        std::vector<float> logits(248320);
        for (int i = 0; i < 128; ++i) {
            rows.read(reinterpret_cast<char *>(logits.data()), logits.size() * sizeof(float));
            const auto id = std::max_element(logits.begin(), logits.end()) - logits.begin();
            if (!rows) {
                return 1;
            }
            h.verify(i, id, logits.data(), logits.size());
            const std::string step = "step=" + std::to_string(i) + " expected_id=" + std::to_string(id);
            expect_drift(h, i, id + 1, logits.data(), logits.size(),
                         step + " actual_id=" + std::to_string(id + 1) + " logits=equal");
            expect_drift(h, i, id, logits.data(), 1, "invalid history row");
            reinterpret_cast<unsigned char *>(&logits[i])[0] ^= 1;
            expect_drift(h, i, id, logits.data(), logits.size(),
                         step + " actual_id=" + std::to_string(id) + " first_logit=" + std::to_string(i) + " ");
        }
        // Isolate a sign-bit-only mismatch at the last vocabulary element.
        const float zero = 0.0f;
        std::memcpy(&h.rows[h.rows.size() - sizeof(float)], &zero, sizeof(float));
        std::memcpy(logits.data(), h.rows.data() + h.rows.size() - logits.size() * sizeof(float),
                    logits.size() * sizeof(float));
        logits.back() = -0.0f;
        expect_drift(h, 127, h.doc.at("targets").at(127).get<int>(), logits.data(), logits.size(),
                     "first_logit=248319 expected_bits=0x00000000 actual_bits=0x80000000");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
