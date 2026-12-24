// switches: the one parser of the Glimmer overlay switches (graph.patch, caller.hpp, glimmer-pp.cpp).
//
// GLIMMER_BEST=1 turns on every exact, faster hook: 128-row attention tiles, mask staged once, the fused norm and
// the 6-panel Q hint. A single switch that is set wins over GLIMMER_BEST, so `GLIMMER_BEST=1 GLIMMER_QHINT=0` is
// BEST without the Q hint. A flag is on only for the exact text "1"; GLIMMER_FA_TILE takes the row count (the
// backend still accepts only the tiles mask-tile.hpp names, any other value is off).
//
// The counters below live in libexperiment.so. Each hook that runs adds to its own counter, and the library prints
// the switches and every counter at exit, so an offline check can refuse a hook that was on and never ran.
#pragma once

#include <cstdlib>

inline bool glimmer_switch_best() {
    const char * v = std::getenv("GLIMMER_BEST");
    return v && v[0] == '1' && !v[1];
}

// GLIMMER_NORM, GLIMMER_MASK_ONCE, GLIMMER_QHINT.
inline bool glimmer_switch_on(const char * name) {
    const char * v = std::getenv(name);
    return v ? v[0] == '1' && !v[1] : glimmer_switch_best();
}

// Requested row tile: GLIMMER_FA_TILE when set, else 128 under GLIMMER_BEST, else 0.
inline int glimmer_switch_fa_tile() {
    const char * v = std::getenv("GLIMMER_FA_TILE");
    return v ? std::atoi(v) : glimmer_switch_best() ? 128 : 0;
}

// Defined in glimmer-pp.cpp. `glimmer_note_fa_tile` counts one attention op run in row tiles; `glimmer_note_mask`
// counts one mask staged (reused 0) or one staged copy reused by a later op of the same compute (reused 1).
extern "C" void glimmer_note_fa_tile();
extern "C" void glimmer_note_mask(int reused);
