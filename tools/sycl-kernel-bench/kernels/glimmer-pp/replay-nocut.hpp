// Negative control for replay: force-include it while compiling glimmer-pp.cpp to remove every K cut.
// split.hpp is pulled in first so its own definition is not rewritten; later calls become one linear reduction.
#pragma once

#include "split.hpp"

#define glimmer_split(K, N, row, col) (K)
