// Four decode slots: admitted host, its static card twin, evicted card, its static host twin.
// Twins have identical IQ4_NL bytes and activation rows. After migration each moved row must
// reproduce its destination twin's *pre-move* answer, not necessarily its own old answer.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace moe_iq4_migration {

constexpr int32_t ids[] = { 3, 2, 7, 4 };

struct differences {
    size_t arithmetic = 0;  // old host vs card
    size_t residual   = 0;  // moved vs destination, or control vs itself
    double max_abs    = 0;
    bool   finite     = true;
};

inline differences compare(const float * before, const float * after, size_t rows) {
    differences d;
    for (size_t slot = 0; slot < 4; ++slot) {
        for (size_t i = 0; i < rows; ++i) {
            const float old  = before[slot * rows + i];
            const float want = before[(slot | 1) * rows + i];
            const float got  = after[slot * rows + i];
            d.finite &= std::isfinite(old) && std::isfinite(got);
            d.arithmetic += old != want;
            d.max_abs = std::max(d.max_abs, std::abs(double(old) - want));
            d.residual += got != want;
        }
    }
    return d;
}

}  // namespace moe_iq4_migration
