#pragma once

// Diagnostic only: Stream-K reverse walk in K32 units for four B70 descriptors.
// The extra unit models the boundary between tiles (see Glimmer plan, section 36).
// Return K for a single linear reduction. Do not infer other oneDNN schedules.
constexpr int glimmer_split(int K, int N, int row, int col) {
    const int tiles = N / 128, length = K / 32 + 1;
    if (tiles == 32) {
        return K;
    }
    const int tail = 32 + (tiles % 32), span = (tail * length + 31) / 32;
    const int reverse = tiles - 1 - (col / 256 * 2 + row / 256);
    const int wave    = (reverse * length + span - 1) / span;
    const int offset  = wave * span - reverse * length;
    return wave > 0 && wave < 32 && offset > 0 && offset < length - 1 ? K - 32 * offset : K;
}
