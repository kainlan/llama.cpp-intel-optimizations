// Offline, never link or initialize a backend. Arguments are archived plain files, not a model.
#include "q4r-history.hpp"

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
            if (!rows || !h.matches(i, id, logits.data(), logits.size()) ||
                h.matches(i, id + 1, logits.data(), logits.size()) || h.matches(i, id, logits.data(), 1)) {
                return 1;
            }
            reinterpret_cast<unsigned char *>(logits.data())[0] ^= 1;
            if (h.matches(i, id, logits.data(), logits.size())) {
                return 1;
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
