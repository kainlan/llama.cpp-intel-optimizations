#pragma once

// The reading of a switch that is on by default: only the exact value "0" turns it off. Unset, empty and any other
// value leave it on (llama.cpp-u1qn). Host only.

namespace ggml_sycl {

constexpr bool env_default_on(const char * value) {
    return !(value != nullptr && value[0] == '0' && value[1] == '\0');
}

static_assert(env_default_on(nullptr), "unset is on");
static_assert(!env_default_on("0"), "0 is off");
static_assert(env_default_on("1"), "1 is on");
static_assert(env_default_on(""), "empty is on");
static_assert(env_default_on("00"), "only the exact value 0 is off");

}  // namespace ggml_sycl
