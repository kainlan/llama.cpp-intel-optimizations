// Offline B70 G31 diagnostic: model-free replay of the 51 real Glimmer FFNs (plan sections 42 and 59).
// It never instantiates a model. See README.md for the build and the manual GPU procedure.
#include "experiment.hpp"
#include "int8-ffn.hpp"
#include "int8-ref.hpp"
#include "split.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace {

using H = uint16_t;  // IEEE binary16 bits

constexpr int      EXIT_FIXTURE_MISSING = 77;
constexpr int      EXIT_REFUSED         = 1;
constexpr int      EXIT_ERROR           = 2;
constexpr int      EXIT_MISMATCH        = 3;
constexpr int      EXIT_NO_DIFFERENCE   = 4;
constexpr int      EXIT_USAGE           = 5;
constexpr size_t   LAYERS               = 51;
constexpr size_t   ROWS                 = 512;
constexpr size_t   WIDTH                = 6656;
constexpr size_t   FFN                  = 19968;
constexpr size_t   A                    = ROWS * WIDTH;  // one norm or one down output
constexpr size_t   N                    = ROWS * FFN;    // one up, gate or SwiGLU tensor
constexpr size_t   GUARD                = 128;           // poison elements on each side
constexpr uint64_t PINNED_FIXTURE_BYTES = 7647264768ull;
constexpr char     PINNED_FIXTURE_SHA[] = "5b8bf064c501878dc2e77c18981e519d56b99cd5a57090939cc640c98b0ee4bf";
constexpr int      GGML_TYPE_Q4_K       = 12;
constexpr int      FREQ_MAX_MHZ         = 2800;
constexpr uint64_t MIN_EVENT_NS         = 500000;  // a real joint or down kernel of this train runs for ms
constexpr double   MAX_DEVIATION        = 0.05;    // gaps / span, and |device span - host span| / host span
constexpr uint64_t MIN_LAUNCH_NS        = 20000;   // one launch of a split down projection (a marker is ~0.1 us)
constexpr uint64_t MIN_QUANT_NS         = 2000;    // one quantiser launch of the int8 train (a marker is ~0.1 us)
constexpr int      CK_MARK              = 20;      // K256 panels in the prefix launch of the checkpointed down
constexpr int      CK_COUNT             = 32;      // tiles that are cut after those panels

// Absolute GGUF file offsets of blk.L.ffn_up, ffn_gate and ffn_down, in that order.
const uint64_t PINNED_OFFSETS[LAYERS][3] = {
#include "replay-offsets.inc"
};

struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Missing : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void require(bool ok, const std::string & why) {
    if (!ok) {
        throw Refused(why);
    }
}

// ---------------------------------------------------------------- SHA-256

const uint32_t SHA_K[64] = { 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
                             0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
                             0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
                             0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
                             0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
                             0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
                             0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
                             0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
                             0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
                             0xc67178f2 };

#if defined(__x86_64__)
// SHA-256 over whole blocks with the x86 SHA extensions (the software round loop reads 7.6 GB far too slowly).
__attribute__((target("sha,sse4.1,ssse3"))) void sha256_blocks_ni(uint32_t * h, const uint8_t * data, size_t n) {
    const __m128i mask = _mm_set_epi64x(0x0c0d0e0f08090a0bll, 0x0405060700010203ll);
    __m128i       tmp  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(h));
    __m128i       s1   = _mm_loadu_si128(reinterpret_cast<const __m128i *>(h + 4));
    tmp                = _mm_shuffle_epi32(tmp, 0xB1);
    s1                 = _mm_shuffle_epi32(s1, 0x1B);
    __m128i s0         = _mm_alignr_epi8(tmp, s1, 8);
    s1                 = _mm_blend_epi16(s1, tmp, 0xF0);
    for (; n; --n, data += 64) {
        const __m128i save0 = s0, save1 = s1;
        __m128i       m[4];
        for (int i = 0; i < 4; ++i) {
            m[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 16 * i)), mask);
        }
        for (int i = 0; i < 16; ++i) {
            if (i >= 4) {
                __m128i t = _mm_sha256msg1_epu32(m[i & 3], m[(i + 1) & 3]);
                t         = _mm_add_epi32(t, _mm_alignr_epi8(m[(i + 3) & 3], m[(i + 2) & 3], 4));
                m[i & 3]  = _mm_sha256msg2_epu32(t, m[(i + 3) & 3]);
            }
            __m128i msg = _mm_add_epi32(m[i & 3], _mm_loadu_si128(reinterpret_cast<const __m128i *>(SHA_K + 4 * i)));
            s1          = _mm_sha256rnds2_epu32(s1, s0, msg);
            msg         = _mm_shuffle_epi32(msg, 0x0E);
            s0          = _mm_sha256rnds2_epu32(s0, s1, msg);
        }
        s0 = _mm_add_epi32(s0, save0);
        s1 = _mm_add_epi32(s1, save1);
    }
    tmp = _mm_shuffle_epi32(s0, 0x1B);
    s1  = _mm_shuffle_epi32(s1, 0xB1);
    s0  = _mm_blend_epi16(tmp, s1, 0xF0);
    s1  = _mm_alignr_epi8(s1, tmp, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(h), s0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(h + 4), s1);
}

bool sha256_hw_available() {
    static const bool ok = __builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1");
    return ok;
}
#else
void sha256_blocks_ni(uint32_t *, const uint8_t *, size_t) {}

bool sha256_hw_available() {
    return false;
}
#endif

struct Sha256 {
    uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    uint8_t  buf[64];
    size_t   fill  = 0;
    uint64_t total = 0;
    bool     soft  = false;  // the self test forces the portable rounds

    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t * p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 | p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]        = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t v[8];
        std::memcpy(v, h, sizeof v);
        for (int i = 0; i < 64; ++i) {
            uint32_t s1  = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            uint32_t ch  = (v[4] & v[5]) ^ (~v[4] & v[6]);
            uint32_t t1  = v[7] + s1 + ch + SHA_K[i] + w[i];
            uint32_t s0  = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            uint32_t t2  = s0 + maj;
            v[7]         = v[6];
            v[6]         = v[5];
            v[5]         = v[4];
            v[4]         = v[3] + t1;
            v[3]         = v[2];
            v[2]         = v[1];
            v[1]         = v[0];
            v[0]         = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) {
            h[i] += v[i];
        }
    }

    void update(const void * data, size_t n) {
        auto * p = static_cast<const uint8_t *>(data);
        total += n;
        if (fill) {
            size_t take = std::min(n, 64 - fill);
            std::memcpy(buf + fill, p, take);
            fill += take;
            p += take;
            n -= take;
            if (fill == 64) {
                block(buf);
                fill = 0;
            }
        }
        if (n >= 64 && !soft && sha256_hw_available()) {
            sha256_blocks_ni(h, p, n / 64);
            p += n / 64 * 64;
            n %= 64;
        }
        for (; n >= 64; p += 64, n -= 64) {
            block(p);
        }
        if (n) {
            std::memcpy(buf, p, n);
            fill = n;
        }
    }

    std::string finish() {
        uint64_t bits = total * 8;
        uint8_t  pad  = 0x80;
        update(&pad, 1);
        pad = 0;
        while (fill != 56) {
            update(&pad, 1);
        }
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) {
            len[i] = uint8_t(bits >> (56 - 8 * i));
        }
        update(len, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + 8 * i, 9, "%08x", h[i]);
        }
        return out;
    }
};

// ---------------------------------------------------------------- GGUF metadata

struct Tensor {
    std::string           name;
    std::vector<uint64_t> dims;
    uint32_t              type;
    uint64_t              offset;  // absolute file offset
};

struct Reader {
    std::ifstream & f;
    uint64_t        size;

    template <class T> T get() {
        T v;
        f.read(reinterpret_cast<char *>(&v), sizeof v);
        require(bool(f), "GGUF metadata ends early");
        return v;
    }

    std::string str() {
        auto n = get<uint64_t>();
        require(n < (1u << 24), "GGUF string length out of range");
        std::string s(n, '\0');
        f.read(s.data(), std::streamsize(n));
        require(bool(f), "GGUF metadata ends early");
        return s;
    }

    // Returns the value as an integer for the scalar types the alignment key may use, else 0.
    uint64_t value(uint32_t type) {
        static const int width[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
        require(type <= 12, "GGUF value type unknown");
        if (type == 8) {
            str();
            return 0;
        }
        if (type == 9) {
            auto elem = get<uint32_t>();
            auto n    = get<uint64_t>();
            require(n < (1ull << 32), "GGUF array length out of range");
            for (uint64_t i = 0; i < n; ++i) {
                value(elem);
            }
            return 0;
        }
        uint64_t v = 0;
        f.read(reinterpret_cast<char *>(&v), width[type]);
        require(bool(f), "GGUF metadata ends early");
        return v;
    }
};

std::vector<Tensor> read_gguf(const std::string & path, uint64_t & file_size) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw Missing("cannot open " + path);
    }
    f.seekg(0, std::ios::end);
    file_size = uint64_t(f.tellg());
    f.seekg(0);
    Reader r{ f, file_size };
    char   magic[4];
    f.read(magic, 4);
    require(bool(f) && !std::memcmp(magic, "GGUF", 4), "not a GGUF file");
    require(r.get<uint32_t>() == 3, "GGUF version is not 3");
    auto count = r.get<uint64_t>();
    auto kvs   = r.get<uint64_t>();
    require(count < (1u << 20) && kvs < (1u << 20), "GGUF counts out of range");
    uint64_t align = 32;
    for (uint64_t i = 0; i < kvs; ++i) {
        auto key  = r.str();
        auto type = r.get<uint32_t>();
        auto v    = r.value(type);
        if (key == "general.alignment") {
            require(type == 4 && v > 0 && (v & (v - 1)) == 0, "GGUF alignment invalid");
            align = v;
        }
    }
    std::vector<Tensor>   tensors;
    std::vector<uint64_t> rel;
    for (uint64_t i = 0; i < count; ++i) {
        Tensor t;
        t.name  = r.str();
        auto nd = r.get<uint32_t>();
        require(nd >= 1 && nd <= 4, "GGUF tensor rank out of range");
        for (uint32_t d = 0; d < nd; ++d) {
            t.dims.push_back(r.get<uint64_t>());
        }
        t.type   = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        tensors.push_back(t);
    }
    uint64_t data = (uint64_t(f.tellg()) + align - 1) / align * align;
    for (auto & t : tensors) {
        require(t.offset % align == 0, "GGUF tensor offset not aligned: " + t.name);
        t.offset += data;
    }
    return tensors;
}

// ---------------------------------------------------------------- fixture check

struct Pins {
    size_t                               layers;
    uint64_t                             fixture_bytes;
    std::string                          fixture_sha;
    uint64_t                             k, f;  // up and gate are k by f; down is f by k
    std::vector<std::array<uint64_t, 3>> offsets;

    uint64_t tensor_bytes() const { return k * f / 256 * 144; }
};

Pins real_pins() {
    Pins p{ LAYERS, PINNED_FIXTURE_BYTES, PINNED_FIXTURE_SHA, WIDTH, FFN, {} };
    for (auto & o : PINNED_OFFSETS) {
        p.offsets.push_back({ o[0], o[1], o[2] });
    }
    return p;
}

// Size of the fixture file. Throws Missing for an absent file, Refused when it differs from the pin.
uint64_t checked_fixture_size(const std::string & fixture, const Pins & pins) {
    std::ifstream f(fixture, std::ios::binary);
    if (!f) {
        throw Missing("fixture missing: " + fixture);
    }
    f.seekg(0, std::ios::end);
    uint64_t size = uint64_t(f.tellg());
    require(size == pins.fixture_bytes,
            "fixture size " + std::to_string(size) + " != pinned " + std::to_string(pins.fixture_bytes));
    return size;
}

// The GGUF tensors named by the pins must agree with the pins and lie inside the file.
void check_gguf(const std::string & gguf, const Pins & pins, bool verbose) {
    uint64_t                  gsize    = 0;
    auto                      ts       = read_gguf(gguf, gsize);
    static const char * const kinds[3] = { "ffn_up", "ffn_gate", "ffn_down" };
    for (size_t l = 0; l < pins.layers; ++l) {
        for (int k = 0; k < 3; ++k) {
            std::string    name = "blk." + std::to_string(l) + "." + kinds[k] + ".weight";
            const Tensor * t    = nullptr;
            for (auto & c : ts) {
                if (c.name == name) {
                    require(!t, "GGUF has duplicate tensor " + name);
                    t = &c;
                }
            }
            require(t, "GGUF lacks tensor " + name);
            uint64_t d0 = k == 2 ? pins.f : pins.k, d1 = k == 2 ? pins.k : pins.f;
            require(t->dims.size() == 2 && t->dims[0] == d0 && t->dims[1] == d1, "GGUF shape differs for " + name);
            require(t->type == GGML_TYPE_Q4_K, "GGUF type is not Q4_K for " + name);
            require(t->offset == pins.offsets[l][k], "GGUF offset of " + name + " is " + std::to_string(t->offset) +
                                                         ", pinned " + std::to_string(pins.offsets[l][k]));
            require(t->offset <= gsize && pins.tensor_bytes() <= gsize - t->offset,
                    "GGUF tensor " + name + " lies beyond the end of the file");
        }
    }
    if (verbose) {
        std::printf("gguf %zu layers x 3 tensors: names, shapes, Q4_K, %llu-byte extents and offsets match pins\n",
                    pins.layers, (unsigned long long) pins.tensor_bytes());
    }
}

// Host-only gate: size, then one SHA256 pass over the file, then the GGUF pins. Device modes skip the pass here and
// hash the same bytes while loading them (stream_layers), refusing before any kernel runs.
void check_fixture(const std::string & fixture, const std::string & gguf, const Pins & pins, bool verbose) {
    uint64_t          size = checked_fixture_size(fixture, pins);
    std::ifstream     f(fixture, std::ios::binary);
    Sha256            sha;
    std::vector<char> chunk(16u << 20);
    for (uint64_t left = size; left;) {
        auto n = size_t(std::min<uint64_t>(left, chunk.size()));
        f.read(chunk.data(), std::streamsize(n));
        require(bool(f), "fixture read failed");
        sha.update(chunk.data(), n);
        left -= n;
    }
    auto digest = sha.finish();
    require(digest == pins.fixture_sha, "fixture SHA256 " + digest + " != pinned " + pins.fixture_sha);
    if (verbose) {
        std::printf("fixture size=%llu sha256=%s ok\n", (unsigned long long) size, digest.c_str());
    }
    check_gguf(gguf, pins, verbose);
}

// ---------------------------------------------------------------- half conversion audit

// Independent binary32 to binary16 round-to-nearest-even, to cross-check the compiler's _Float16 cast.
H soft_half(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u, mag = u & 0x7fffffffu;
    if (mag >= 0x7f800000u) {
        return H(sign | 0x7c00u | (mag > 0x7f800000u ? 0x200u | ((mag >> 13) & 0x3ffu) : 0u));
    }
    if (mag >= 0x477ff000u) {
        return H(sign | 0x7c00u);  // rounds to infinity
    }
    if (mag < 0x33000001u) {
        return H(sign);  // at most half of the smallest subnormal rounds to zero
    }
    int      e    = int(mag >> 23) - 127;
    uint32_t m    = (mag & 0x7fffffu) | 0x800000u;
    int      drop = e < -14 ? 13 + (-14 - e) : 13;
    uint32_t q = m >> drop, rem = m & ((1u << drop) - 1), half = 1u << (drop - 1);
    if (rem > half || (rem == half && (q & 1))) {
        ++q;
    }
    uint32_t out = e < -14 ? q : (uint32_t(e + 15) << 10) + (q - 0x400u);
    return H(sign | out);
}

H hw_half(float x) {
    _Float16 h = static_cast<_Float16>(x);
    H        b;
    std::memcpy(&b, &h, 2);
    return b;
}

struct Audit {
    uint64_t values = 0, inexact = 0;
};

// Every value must be finite, hw and soft conversions agree bit for bit. Inexact values are counted, not refused:
// the oracle of section 24 rounds to half, so the rounded value is the operand.
void audit_expansion(const float * src, size_t n, H * dst, Audit & a, const char * what) {
    for (size_t i = 0; i < n; ++i) {
        H hw = hw_half(src[i]);
        H sw = soft_half(src[i]);
        require(std::isfinite(src[i]), std::string(what) + " holds a non-finite float");
        require(hw == sw && (hw & 0x7c00u) != 0x7c00u, std::string(what) + " half expansion disagrees or overflows");
        dst[i] = hw;
        ++a.values;
        a.inexact += static_cast<float>(static_cast<_Float16>(src[i])) != src[i];
    }
}

// audit_expansion over up to 8 threads. Chunks are independent; the first failure (lowest chunk) is rethrown.
Audit audit_expansion_mt(const float * src, size_t n, H * dst, const char * what) {
    const size_t             threads = std::max<size_t>(1, std::min<size_t>(8, std::thread::hardware_concurrency()));
    const size_t             step    = (n + threads - 1) / threads;
    std::vector<Audit>       parts(threads);
    std::vector<std::string> errors(threads);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t) {
        size_t lo = std::min(n, t * step), hi = std::min(n, lo + step);
        pool.emplace_back([&, t, lo, hi] {
            try {
                audit_expansion(src + lo, hi - lo, dst + lo, parts[t], what);
            } catch (const std::exception & e) {
                errors[t] = e.what();
            }
        });
    }
    for (auto & th : pool) {
        th.join();
    }
    Audit total;
    for (size_t t = 0; t < threads; ++t) {
        require(errors[t].empty(), errors[t]);
        total.values += parts[t].values;
        total.inexact += parts[t].inexact;
    }
    return total;
}

// Q4_K blocks of one matrix: the half expansion d*sc*q - dmin*m must be finite in binary16.
uint64_t audit_q4k(const std::vector<uint8_t> & raw, const char * what) {
    require(raw.size() % 144 == 0, "Q4_K extent is not a block multiple");
    uint64_t values = 0;
    for (size_t b = 0; b < raw.size() / 144; ++b) {
        const uint8_t * p = raw.data() + b * 144;
        H               hd, hm;
        std::memcpy(&hd, p, 2);
        std::memcpy(&hm, p + 2, 2);
        _Float16 xd, xm;
        std::memcpy(&xd, &hd, 2);
        std::memcpy(&xm, &hm, 2);
        float d = float(xd), dmin = float(xm);
        require(std::isfinite(d) && std::isfinite(dmin), std::string(what) + " has a non-finite Q4_K scale");
        const uint8_t * s = p + 4;
        for (int j = 0; j < 8; ++j) {
            int   sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
            int   mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
            // The largest and smallest expanded value of this sub-block bound all 32 of them.
            float hi = d * sc * 15 - dmin * mn, lo = -dmin * mn;
            require(std::isfinite(float(static_cast<_Float16>(hi))) && std::isfinite(float(static_cast<_Float16>(lo))),
                    std::string(what) + " has an expanded half outside binary16");
            values += 32;
        }
    }
    return values;
}

// ---------------------------------------------------------------- fixture streaming

constexpr size_t LAYER_FLOATS = 11 * A;  // norm, up x3, gate x3, swiglu x3, out

struct Expected {
    std::vector<H>     half;  // LAYERS x N, half of the captured SwiGLU
    std::vector<float> down;  // LAYERS x A, the captured ffn_out
};

// Streams the fixture one layer at a time: norm halves and weights go to the device, expectations stay on the host.
// The caller supplies how a layer's operands are stored. The fixture is read once: its SHA256 is taken while the
// layers are loaded (on a second thread) and compared with the pin before this returns, so before any kernel runs.
// Returns the expansion audit.
Audit stream_layers(const std::string &                                                    fixture,
                    const std::string &                                                    gguf,
                    Expected &                                                             expected,
                    const std::function<void(size_t, const std::vector<H> &)> &            on_norm,
                    const std::function<void(size_t, int, const std::vector<uint8_t> &)> & on_weight) {
    const Pins pins = real_pins();
    checked_fixture_size(fixture, pins);
    std::ifstream f(fixture, std::ios::binary), w(gguf, std::ios::binary);
    require(bool(f) && bool(w), "cannot open fixture or GGUF");
    std::vector<float>   gold[2] = { std::vector<float>(LAYER_FLOATS), std::vector<float>(LAYER_FLOATS) };
    std::vector<H>       norm(A);
    std::vector<uint8_t> raw(size_t(pins.tensor_bytes()));
    expected.half.resize(LAYERS * N);
    expected.down.resize(LAYERS * A);
    Audit             audit;
    Sha256            sha;
    std::future<void> hashing;  // one layer behind the reader, in file order; declared after the buffers it reads
    auto              add = [&audit](const Audit & a) {
        audit.values += a.values;
        audit.inexact += a.inexact;
    };
    for (size_t l = 0; l < LAYERS; ++l) {
        float * g = gold[l & 1].data();
        f.read(reinterpret_cast<char *>(g), std::streamsize(LAYER_FLOATS * 4));
        require(bool(f), "fixture read failed");
        if (hashing.valid()) {
            hashing.get();  // the previous layer is hashed first, and its buffer is free again
        }
        hashing = std::async(std::launch::async, [&sha, g] { sha.update(g, LAYER_FLOATS * 4); });
        add(audit_expansion_mt(g, A, norm.data(), "norm"));
        add(audit_expansion_mt(g + 7 * A, N, expected.half.data() + l * N, "swiglu"));
        std::memcpy(expected.down.data() + l * A, g + 10 * A, A * 4);
        on_norm(l, norm);
        for (int k = 0; k < 3; ++k) {
            w.seekg(std::streamoff(PINNED_OFFSETS[l][k]));
            w.read(reinterpret_cast<char *>(raw.data()), std::streamsize(raw.size()));
            require(bool(w), "GGUF weight read failed");
            if (l == 0 && k != 1) {  // the first up and down weights, as in section 42
                uint64_t n = audit_q4k(raw, k == 0 ? "layer 0 up" : "layer 0 down");
                std::printf("audit: layer 0 %s Q4_K expansion: %llu half values finite\n", k == 0 ? "up" : "down",
                            (unsigned long long) n);
            }
            on_weight(l, k, raw);
        }
    }
    hashing.get();
    auto digest = sha.finish();
    require(digest == pins.fixture_sha, "fixture SHA256 " + digest + " != pinned " + pins.fixture_sha);
    std::printf("fixture size=%llu sha256=%s ok (hashed while loading, before any kernel)\n",
                (unsigned long long) pins.fixture_bytes, digest.c_str());
    return audit;
}

// ---------------------------------------------------------------- device side

using U     = uint32_t;
using Clock = std::chrono::steady_clock;

void must(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

struct Pool {
    sycl::queue &       q;
    std::vector<void *> owns;

    template <class T> T * get(size_t n) {
        T * p = sycl::aligned_alloc_device<T>(256, n + 2 * GUARD, q);
        if (!p) {
            throw std::bad_alloc();
        }
        owns.push_back(p);
        return p + GUARD;
    }

    ~Pool() {
        q.wait();
        for (auto p : owns) {
            sycl::free(p, q);
        }
    }
};

struct Job {
    U *        wu, *wg, *wd;
    H *        a, *half;
    float *    up, *gate, *mid, *down;
    // The checkpointed down projection's tile tables, shared by every job (the rig uploads them once).
    const int *prefix_tab = nullptr, *rest_tab = nullptr;

    explicit Job(Pool & p) :
        wu(p.get<U>(real_pins().tensor_bytes() / 4)),
        wg(p.get<U>(real_pins().tensor_bytes() / 4)),
        wd(p.get<U>(real_pins().tensor_bytes() / 4)),
        a(p.get<H>(A)),
        half(p.get<H>(N)),
        up(p.get<float>(N)),
        gate(p.get<float>(N)),
        mid(p.get<float>(N)),
        down(p.get<float>(A)) {}

    void poison(sycl::queue & q) {
        for (auto p : { up, gate, mid }) {
            q.memset(p - GUARD, 0xff, (N + 2 * GUARD) * 4);
        }
        q.memset(down - GUARD, 0xff, (A + 2 * GUARD) * 4);
        q.memset(half - GUARD, 0xff, (N + 2 * GUARD) * 2);
    }
};

// One FFN's events in submission order: the joint kernel, then the down projection. A split down projection is
// two launches (`mid` is the first, `last` the second), so `launches` is 3 for those arms and 2 for the rest.
struct Pair {
    sycl::event first, last;
    sycl::event mid;
    int         launches = 2;

    Pair(sycl::event f, sycl::event l) : first(f), last(l) {}

    Pair(sycl::event f, sycl::event m, sycl::event l) : first(f), last(l), mid(m), launches(3) {}
};

// A variant arm: submit one FFN (first event, then the down event) on the in-order queue. Arms must write the
// down input to b.half and the down output to b.down; p1vl adds its own beside the control.
// `negative_only` marks a control that must NOT match the capture (it is run by --parity-negative alone).
struct Arm {
    const char * name;
    Pair (*run)(sycl::queue &, Job &);
    int  launches;
    bool negative_only;
};

Pair run_joint(sycl::queue & q, Job & b) {
    // The joint kernel's own event: the last event of the queue after a submission can be a marker instead.
    auto first = glimmer_joint(&q, b.wg, b.wu, b.a, b.gate, b.up, b.half);
    auto end   = glimmer_project(q, b.wd, b.half, b.down, int(FFN), int(WIDTH));
    return { first, end };
}

// The checkpointed down projection: the joint kernel, a prefix launch that leaves the FP32 accumulator of
// CK_COUNT tiles after CK_MARK panels in `down`, and a rest launch that continues those tiles and reduces the
// others whole. `Restart` is the negative control (continuation from zero, the checkpoint added afterwards).
template <int Ahead, bool Restart> Pair run_ckpt(sycl::queue & q, Job & b) {
    auto first = glimmer_joint(&q, b.wg, b.wu, b.a, b.gate, b.up, b.half);
    auto mid   = glimmer_down_prefix(q, Ahead, b.wd, b.half, b.down, b.prefix_tab, CK_COUNT, CK_MARK);
    auto last  = glimmer_down_rest(q, Ahead, Restart, b.wd, b.half, b.down, b.rest_tab, int(WIDTH / 64), CK_MARK);
    return { first, mid, last };
}

#ifdef GLIMMER_HINTS
// The control's two projections with the compressed weights hinted `Ahead` K256 panels early: the joint kernel,
// the down projection, or both.
template <int Ahead, bool Joint, bool Down> Pair run_hint(sycl::queue & q, Job & b) {
    auto first = Joint ?
                     glimmer_project_hint(q, Ahead, true, b.wu, b.wg, b.a, b.up, b.gate, b.half, int(WIDTH), int(FFN)) :
                     glimmer_joint(&q, b.wg, b.wu, b.a, b.gate, b.up, b.half);
    auto last  = Down ? glimmer_project_hint(q, Ahead, false, nullptr, b.wd, b.half, nullptr, b.down, nullptr, int(FFN),
                                             int(WIDTH)) :
                        glimmer_project(q, b.wd, b.half, b.down, int(FFN), int(WIDTH));
    return { first, last };
}
#endif

const Arm ARMS[] = {
    { "joint", run_joint, 2, false },
    { "ckpt", run_ckpt<0, false>, 3, false },
    { "ckpt-restart", run_ckpt<0, true>, 3, true },
#ifdef GLIMMER_HINTS
    { "hint2", run_hint<2, true, true>, 2, false },
    { "hint4", run_hint<4, true, true>, 2, false },
    { "hint6", run_hint<6, true, true>, 2, false },
    { "hintj2", run_hint<2, true, false>, 2, false },
    { "hintj4", run_hint<4, true, false>, 2, false },
    { "hintj6", run_hint<6, true, false>, 2, false },
    { "hintd2", run_hint<2, false, true>, 2, false },
    { "hintd4", run_hint<4, false, true>, 2, false },
    { "hintd6", run_hint<6, false, true>, 2, false },
    { "ckpt2", run_ckpt<2, false>, 3, false },
    { "ckpt4", run_ckpt<4, false>, 3, false },
    { "ckpt6", run_ckpt<6, false>, 3, false },
#endif
};

const Arm & find_arm(const std::string & name) {
    for (auto & a : ARMS) {
        if (name == a.name) {
            return a;
        }
    }
    throw std::runtime_error("unknown arm " + name);
}

std::vector<const Arm *> parse_arms(const std::string & list) {
    std::vector<const Arm *> out;
    for (size_t at = 0; at <= list.size();) {
        size_t comma = list.find(',', at);
        if (comma == std::string::npos) {
            comma = list.size();
        }
        out.push_back(&find_arm(list.substr(at, comma - at)));
        at = comma + 1;
    }
    return out;
}

struct Counts {
    size_t half_wrong = 0, down_wrong = 0;
};

// Guards must be poison; the interior is compared when `expected` is given, else (only for `untouched`) must be poison.
template <class T>
size_t check_region(sycl::queue & q, const char * what, T * p, size_t n, const T * expected, bool untouched) {
    std::vector<T> got(n + 2 * GUARD);
    q.memcpy(got.data(), p - GUARD, got.size() * sizeof(T)).wait_and_throw();
    for (size_t i : { size_t(0), n + GUARD }) {
        for (size_t j = 0; j < GUARD * sizeof(T); ++j) {
            if (reinterpret_cast<unsigned char *>(&got[i])[j] != 255) {
                std::fprintf(stderr, "guard violated: %s\n", what);
                throw Refused("guard violated");
            }
        }
    }
    size_t wrong = 0;
    if (expected) {
        for (size_t i = 0; i < n; ++i) {
            wrong += std::memcmp(&got[GUARD + i], &expected[i], sizeof(T)) != 0;
        }
    } else if (untouched) {
        for (size_t i = 0; i < n * sizeof(T); ++i) {
            if (reinterpret_cast<unsigned char *>(&got[GUARD])[i] != 255) {
                std::fprintf(stderr, "untouched region written: %s\n", what);
                throw Refused("untouched region written");
            }
        }
    }
    return wrong;
}

struct Rig {
    sycl::queue      q;
    Pool             pool;
    std::vector<Job> jobs;
    Expected         expected;
    Audit            audit;

    static sycl::queue make_queue() {
        sycl::queue q(sycl::gpu_selector_v,
                      { sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{} });
        auto        d = q.get_device();
        must(d.get_info<sycl::info::device::name>().find("B70") != std::string::npos &&
                 d.get_backend() == sycl::backend::ext_oneapi_level_zero,
             "not a B70 on Level Zero");
        return q;
    }

    double load_seconds = 0;

    Rig(const std::string & fixture, const std::string & gguf) : q(make_queue()), pool{ q, {} } {
        auto t0 = Clock::now();
        jobs.reserve(LAYERS);
        for (size_t j = 0; j < LAYERS; ++j) {
            jobs.emplace_back(pool);
        }
        upload_tables();
        audit = stream_layers(
            fixture, gguf, expected,
            [&](size_t l, const std::vector<H> & norm) { q.memcpy(jobs[l].a, norm.data(), A * 2).wait_and_throw(); },
            [&](size_t l, int k, const std::vector<uint8_t> & raw) {
                U * dst = k == 0 ? jobs[l].wu : k == 1 ? jobs[l].wg : jobs[l].wd;
                q.memcpy(dst, raw.data(), raw.size()).wait_and_throw();
            });
        std::printf(
            "audit: %llu half expansions agree with the software conversion, %llu inexact (rounded as the oracle)\n",
            (unsigned long long) audit.values, (unsigned long long) audit.inexact);
        load_seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("load: %.1f s (one fixture read with hash and audit, 153 weights, upload)\n", load_seconds);
    }

    // The checkpointed down projection's two tile tables, built from the same plan the host checks verify.
    void upload_tables() {
        static const glimmer_down_plan plan(CK_MARK, CK_COUNT);
        must(plan.eligible >= CK_COUNT, "fewer checkpointable tiles than the prefix launch needs");
        int * prefix = pool.get<int>(glimmer_down_plan::tiles);
        int * rest   = pool.get<int>(glimmer_down_plan::tiles);
        q.memcpy(prefix, plan.prefix, sizeof plan.prefix).wait_and_throw();
        q.memcpy(rest, plan.rest, sizeof plan.rest).wait_and_throw();
        for (auto & b : jobs) {
            b.prefix_tab = prefix;
            b.rest_tab   = rest;
        }
    }

    void warm_and_poison(const Arm & arm) {
        for (size_t l = 0; l < 24; ++l) {  // section 59: 24 warm FFNs of the arm under test, then poison everything
            arm.run(q, jobs[l]);
        }
        q.wait_and_throw();
        for (auto & b : jobs) {
            b.poison(q);
        }
        q.wait_and_throw();
    }

    Counts verify() {
        Counts c;
        for (size_t l = 0; l < LAYERS; ++l) {
            auto & b = jobs[l];
            check_region<float>(q, "up", b.up, N, nullptr, false);
            check_region<float>(q, "gate", b.gate, N, nullptr, false);
            check_region<float>(q, "mid", b.mid, N, nullptr, true);
            size_t hw = check_region<H>(q, "half", b.half, N, expected.half.data() + l * N, false);
            size_t dw = check_region<float>(q, "down", b.down, A, expected.down.data() + l * A, false);
            if (hw || dw) {
                std::printf("layer %zu: half_wrong=%zu down_wrong=%zu\n", l, hw, dw);
            }
            c.half_wrong += hw;
            c.down_wrong += dw;
        }
        return c;
    }
};

struct Train {
    uint64_t ns = 0, joint = 0, down = 0, gaps = 0, inner = 0, quant = 0;
    long     host = 0;
};

struct Span {
    uint64_t start, end;  // device timestamps in ns
};

// The event arithmetic over plain (start, end) pairs: `per` launches for each FFN. per 2: the joint kernel and the
// down projection. per 3: the joint kernel and the two launches of the checkpointed down projection. per 4 (the int8
// train): quantiser, joint kernel, quantiser, down kernel, so the joint stage is the first two launches and the down
// stage the last two. The time of a stage runs from its first launch to its last, so the gap inside a stage belongs
// to it (and is also reported as `inner`); `gaps` holds the rest. Pure, so the self test can feed it recorded
// numbers. `host_ns` is the submit-to-wait wall time.
Train train_times(const std::vector<Span> & ev, long host_ns, size_t per = 2) {
    require(per >= 2 && per <= 4, "launches per FFN must be 2, 3 or 4");
    require(ev.size() == per * LAYERS, "expected " + std::to_string(per * LAYERS) + " events");
    const size_t head = per == 4 ? 2 : 1;  // launches in the joint stage
    Train        t;
    uint64_t     start = 0, last = 0;
    for (size_t i = 0; i < ev.size(); ++i) {
        require(ev[i].start >= last && ev[i].end > ev[i].start, "events overlap or are out of order");
        if (!start) {
            start = ev[i].start;
        }
        last = ev[i].end;
        if (per == 4 && i % per % 2 == 0) {
            t.quant += ev[i].end - ev[i].start;
        }
    }
    t.ns = last - start;
    for (size_t l = 0; l < LAYERS; ++l) {
        for (size_t lo : { size_t(0), head }) {
            const size_t hi   = lo == 0 ? head : per;
            const auto   span = ev[l * per + hi - 1].end - ev[l * per + lo].start;
            uint64_t     busy = 0;
            for (size_t k = lo; k < hi; ++k) {
                busy += ev[l * per + k].end - ev[l * per + k].start;
            }
            t.inner += span - busy;
            (lo == 0 ? t.joint : t.down) += span;  // the launch gap is part of the stage time
        }
    }
    t.gaps = t.ns - t.joint - t.down;
    t.host = host_ns;
    // A joint kernel counted as a gap (a marker event instead of the kernel) passes the order check above but shows
    // up as a very short event and as gaps that hold the real kernel time. One launch of a split down projection is
    // legitimately shorter than 0.5 ms, so there each launch has a lower floor and the whole down span the 0.5 ms one.
    // The int8 quantisers run for tens of us: their floor is 2 us, the two GEMM launches keep 0.5 ms.
    for (size_t i = 0; i < ev.size(); ++i) {
        const bool     quant      = per == 4 && i % per % 2 == 0;
        const bool     whole      = per == 2 || i % per == 0 || (per == 4 && !quant);
        const uint64_t min_ns     = quant ? MIN_QUANT_NS : whole ? MIN_EVENT_NS : MIN_LAUNCH_NS;
        const char *   floor_name = quant ? "2 us" : whole ? "0.5 ms" : "20 us";
        require(ev[i].end - ev[i].start >= min_ns, "event " + std::to_string(i) + " is " +
                                                       std::to_string(ev[i].end - ev[i].start) + " ns, below the " +
                                                       floor_name + " floor: not the kernel's own event");
    }
    for (size_t l = 0; l < LAYERS && per == 3; ++l) {
        require(ev[l * per + 2].end - ev[l * per + 1].start >= MIN_EVENT_NS,
                "down projection " + std::to_string(l) + " spans under 0.5 ms: not the kernels' own events");
    }
    require(double(t.gaps) <= MAX_DEVIATION * double(t.ns),
            "gaps hold " + std::to_string(t.gaps) + " of " + std::to_string(t.ns) + " ns: above 5% of the span");
    require(std::fabs(double(t.ns) - double(host_ns)) <= MAX_DEVIATION * double(host_ns),
            "device span " + std::to_string(t.ns) + " ns differs from host span " + std::to_string(host_ns) +
                " ns by more than 5%");
    return t;
}

Train summarize(const std::vector<Pair> & events, size_t per, Clock::time_point t0, Clock::time_point t1) {
    std::vector<Span> ev;
    auto              add = [&ev](const sycl::event & e) {
        ev.push_back({ e.get_profiling_info<sycl::info::event_profiling::command_start>(),
                       e.get_profiling_info<sycl::info::event_profiling::command_end>() });
    };
    for (auto & p : events) {
        require(size_t(p.launches) == per, "an arm submitted a different number of launches than it declares");
        add(p.first);
        if (per == 3) {
            add(p.mid);
        }
        add(p.last);
    }
    return train_times(ev, long(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()), per);
}

struct Sampler {
    struct Sample {
        Clock::time_point at;
        int               mhz, flag;
    };

    std::string         dir;
    std::vector<Sample> samples;
    std::atomic<bool>   stop{ false }, ready{ false };
    std::thread         thread;

    int read(const char * key) const {
        int v = -1;
        std::ifstream(dir + "/" + key) >> v;
        return v;
    }

    explicit Sampler(const char * path) : dir(path ? path : "") {
        must(path != nullptr, "GLIMMER_FREQ_DIR is not set");
        must(read("max_freq") == FREQ_MAX_MHZ && read("act_freq") >= 0 && read("throttle/status") >= 0,
             "frequency files unreadable or max_freq is not 2800");
    }

    void begin() {
        thread = std::thread([this] {
            ready = true;
            while (!stop) {
                samples.push_back({ Clock::now(), read("act_freq"), read("throttle/status") });
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        while (!ready) {
            std::this_thread::yield();
        }
    }

    void end() {
        stop = true;
        if (thread.joinable()) {
            thread.join();
        }
    }

    ~Sampler() { end(); }
};

Train run_train(Rig & rig, const Arm & arm, Sampler * sampler, unsigned & count, unsigned & sum, unsigned & flags) {
    rig.warm_and_poison(arm);
    std::vector<Pair> events;
    events.reserve(LAYERS);
    if (sampler) {
        sampler->begin();
    }
    auto t0 = Clock::now();
    try {
        for (auto & b : rig.jobs) {
            events.push_back(arm.run(rig.q, b));
        }
        events.back().last.wait_and_throw();
    } catch (...) {
        if (sampler) {
            sampler->end();
        }
        throw;
    }
    auto t1 = Clock::now();
    if (sampler) {
        sampler->end();
    }
    rig.q.wait_and_throw();
    count = sum = flags = 0;
    if (sampler) {
        for (auto & s : sampler->samples) {
            if (s.at >= t0 + std::chrono::milliseconds(10) && s.at < t1 - std::chrono::milliseconds(10)) {
                must(s.mhz > 0 && s.mhz <= FREQ_MAX_MHZ && (s.flag == 0 || s.flag == 1),
                     "frequency sample out of range");
                ++count;
                sum += unsigned(s.mhz);
                flags += unsigned(s.flag);
            }
        }
        must(count >= 32, "fewer than 32 interior frequency samples");
        sampler->samples.clear();
        sampler->stop  = false;
        sampler->ready = false;
    }
    return summarize(events, size_t(arm.launches), t0, t1);
}

// The device modes check the cheap pins (size, GGUF) first; the fixture hash is checked while loading.
void check_pins_before_load(const std::string & fixture, const std::string & gguf) {
    checked_fixture_size(fixture, real_pins());
    check_gguf(gguf, real_pins(), true);
}

// A negative-only arm is a control that must differ from the capture: it is neither a parity arm nor a timing arm.
void refuse_negative_only(const std::vector<const Arm *> & arms) {
    for (auto * arm : arms) {
        require(!arm->negative_only, std::string("arm ") + arm->name + " is a negative control: use --parity-negative");
    }
}

int parity_arms(Rig & rig, const std::vector<const Arm *> & arms, bool negative) {
    int rc = 0;
    for (auto * arm : arms) {
        unsigned c, s, f;
        run_train(rig, *arm, nullptr, c, s, f);
        auto counts = rig.verify();
        if (negative) {
            // The no-cuts library changes both outputs; a negative-only arm changes the down output alone.
            bool differs =
                counts.down_wrong > 0 && (arm->negative_only ? counts.half_wrong == 0 : counts.half_wrong > 0);
            std::printf("%s arm=%s half_wrong=%zu down_wrong=%zu\n", differs ? "PASS-NEGATIVE" : "FAIL-NEGATIVE",
                        arm->name, counts.half_wrong, counts.down_wrong);
            if (!differs) {
                rc = EXIT_NO_DIFFERENCE;
            }
        } else {
            bool exact = !counts.half_wrong && !counts.down_wrong;
            std::printf("%s arm=%s 51 dependent FFNs half_wrong=%zu down_wrong=%zu guards intact, mid untouched\n",
                        exact ? "PASS" : "FAIL", arm->name, counts.half_wrong, counts.down_wrong);
            if (!exact) {
                rc = EXIT_MISMATCH;
            }
        }
    }
    return rc;
}

int time_arms(Rig & rig, Sampler & sampler, const std::vector<const Arm *> & arms, int rounds) {
    // Control parity first: every arm must be bit-exact before any timing counts.
    for (auto * arm : arms) {
        unsigned c, s, f;
        run_train(rig, *arm, nullptr, c, s, f);
        auto counts = rig.verify();
        std::printf("control parity arm=%s half_wrong=%zu down_wrong=%zu\n", arm->name, counts.half_wrong,
                    counts.down_wrong);
        if (counts.half_wrong || counts.down_wrong) {
            return EXIT_MISMATCH;
        }
    }
    int rc = 0;
    for (int r = 0; r < rounds; ++r) {  // odd rounds run the arms reversed so position bias cancels
        for (size_t i = 0; i < arms.size(); ++i) {
            auto *   arm = arms[r % 2 ? arms.size() - 1 - i : i];
            unsigned count, sum, flags;
            auto     t  = run_train(rig, *arm, &sampler, count, sum, flags);
            auto     c  = rig.verify();
            bool     ok = !c.half_wrong && !c.down_wrong;
            std::printf(
                "%s round=%d arm=%s 51 dependent FFNs %d events ns=%llu joint=%llu down=%llu gap=%llu inner=%llu "
                "host=%ld samples=%u sum_mhz=%u mhz=%.0f flags=%u half_wrong=%zu down_wrong=%zu\n",
                ok ? "PASS" : "FAIL", r, arm->name, int(LAYERS) * arm->launches, (unsigned long long) t.ns,
                (unsigned long long) t.joint, (unsigned long long) t.down, (unsigned long long) t.gaps,
                (unsigned long long) t.inner, t.host, count, sum, count ? double(sum) / count : 0.0, flags,
                c.half_wrong, c.down_wrong);
            std::fflush(stdout);
            if (!ok) {
                rc = EXIT_MISMATCH;
            }
        }
    }
    return rc;
}

int run_parity(const std::string &              fixture,
               const std::string &              gguf,
               const std::vector<const Arm *> & arms,
               bool                             negative) {
    if (!negative) {
        refuse_negative_only(arms);
    }
    check_pins_before_load(fixture, gguf);
    Rig rig(fixture, gguf);
    return parity_arms(rig, arms, negative);
}

int run_time(const std::string & fixture, const std::string & gguf, const std::vector<const Arm *> & arms, int rounds) {
    refuse_negative_only(arms);
    check_pins_before_load(fixture, gguf);
    Sampler sampler(std::getenv("GLIMMER_FREQ_DIR"));
    Rig     rig(fixture, gguf);
    return time_arms(rig, sampler, arms, rounds);
}

// Parity, then (only when every arm is bit-exact) timing, on one load of the fixture.
int run_all(const std::string & fixture, const std::string & gguf, const std::vector<const Arm *> & arms, int rounds) {
    refuse_negative_only(arms);
    check_pins_before_load(fixture, gguf);
    Sampler sampler(std::getenv("GLIMMER_FREQ_DIR"));
    Rig     rig(fixture, gguf);
    int     rc = parity_arms(rig, arms, false);
    if (rc) {
        return rc;
    }
    return time_arms(rig, sampler, arms, rounds);
}

// ---------------------------------------------------------------- int8 trial (2sde)

// The isolated int8 kernel pair (int8-ffn.cpp) against the control, on the same 51 real FFNs. Four launches per
// FFN: quantiser, joint, quantiser, down. The accuracy checks run on three layers (first, middle, last) against the
// host reference of int8-ref.hpp; the whole-FFN difference from the FP16 control is taken on every layer of every
// full-kernel train. See README.md, section "Int8 trial".
namespace i8 = glimmer_int8;

constexpr int    I8_WARM        = 24;
constexpr size_t I8_CHECKED[3]  = { 0, 25, 50 };
constexpr int    I8_MIN_DETECT  = 20;    // detectable wrong-scale samples the negative control needs
constexpr double I8_SANITY_JOIN = 0.05;  // relative L2 of the SwiGLU half against the control
constexpr double I8_SANITY_DOWN = 0.10;  // relative L2 of the down output against the control

sycl::half * as_half(H * p) {
    return reinterpret_cast<sycl::half *>(p);
}

// Activation scratch shared by every FFN of the train (the queue is in order: an FFN is done with it before the
// next FFN's quantiser writes it) and the buffers of the isolated checks.
struct Work {
    i8::act a1, a2;  // the joint's input (K 6656) and the down projection's input (K 19968)
    H *     hin;     // one layer's captured SwiGLU: the input of the isolated down check
    H *     mid;     // isolated joint output
    float * out;     // isolated down output

    static i8::act make(Pool & p, int k) {
        return { p.get<int8_t>(i8::act_q_bytes(k)), p.get<float>(i8::act_d_bytes(k) / sizeof(float)) };
    }

    // Every buffer starts as poison, guards included, so a write past an end shows in the guard check.
    explicit Work(Pool & p) :
        a1(make(p, int(WIDTH))),
        a2(make(p, int(FFN))),
        hin(p.get<H>(N)),
        mid(p.get<H>(N)),
        out(p.get<float>(A)) {
        auto fill = [&p](auto * ptr, size_t n) {
            p.q.memset(ptr - GUARD, 0xff, (n + 2 * GUARD) * sizeof(*ptr));
        };
        for (const i8::act * a : { &a1, &a2 }) {
            const int k = a == &a1 ? int(WIDTH) : int(FFN);
            fill(a->q, i8::act_q_bytes(k));
            fill(a->d, i8::act_d_bytes(k) / sizeof(float));
        }
        fill(hin, N);
        fill(mid, N);
        fill(out, A);
        p.q.wait_and_throw();
    }
};

struct Quad {
    sycl::event e[4];
};

Quad run_int8(sycl::queue & q, Job & b, Work & w, int mode) {
    Quad r;
    r.e[0] = i8::quantize(q, as_half(b.a), int(WIDTH), w.a1);
    r.e[1] = i8::joint(q, mode, b.wg, b.wu, w.a1, as_half(b.half));
    r.e[2] = i8::quantize(q, as_half(b.half), int(FFN), w.a2);
    r.e[3] = i8::down(q, mode, b.wd, w.a2, b.down);
    return r;
}

// ---- host helpers

void parallel_for(size_t n, const std::function<void(size_t)> & fn) {
    const unsigned           nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::atomic<size_t>      next{ 0 };
    std::vector<std::thread> ts;
    for (unsigned t = 0; t < nt; ++t) {
        ts.emplace_back([&] {
            for (size_t i; (i = next++) < n;) {
                fn(i);
            }
        });
    }
    for (auto & t : ts) {
        t.join();
    }
}

const std::vector<float> & half_table() {
    static const std::vector<float> t = [] {
        std::vector<float> v(65536);
        for (uint32_t i = 0; i < 65536; ++i) {
            v[i] = int8_ref::half_to_float(uint16_t(i));
        }
        return v;
    }();
    return t;
}

// Copy n elements and verify both 128-element guards are still poison.
// An input buffer (`guards` false) was not poisoned by this mode, so only an output is checked for overruns.
template <class T>
std::vector<T> fetch_guarded(sycl::queue & q, const char * what, const T * p, size_t n, bool guards = true) {
    std::vector<T> got(n + 2 * GUARD);
    q.memcpy(got.data(), p - GUARD, got.size() * sizeof(T)).wait_and_throw();
    for (size_t i : { size_t(0), n + GUARD }) {
        for (size_t j = 0; j < GUARD * sizeof(T) && guards; ++j) {
            require(reinterpret_cast<const unsigned char *>(&got[i])[j] == 255, std::string("guard violated: ") + what);
        }
    }
    return std::vector<T>(got.begin() + GUARD, got.begin() + GUARD + n);
}

struct HostAct {
    std::vector<int8_t> q;
    std::vector<float>  d;
};

HostAct fetch_act(sycl::queue & q, const i8::act & a, int k) {
    HostAct h;
    h.q = fetch_guarded<int8_t>(q, "act q", a.q, i8::act_q_bytes(k));
    h.d = fetch_guarded<float>(q, "act d", a.d, size_t(k / 256) * ROWS);
    return h;
}

struct Diff {
    double rel_l2 = 0, max_abs = 0, rms_ref = 0;
    size_t nonfinite = 0;
};

// Difference of `got` from `want` (both indexable as double): relative L2, largest absolute difference, rms of want.
template <class G, class W> Diff compare_vectors(size_t n, G got, W want) {
    double num = 0, den = 0, mx = 0;
    Diff   r;
    for (size_t i = 0; i < n; ++i) {
        const double g = got(i), w = want(i);
        if (!std::isfinite(g)) {
            ++r.nonfinite;
            continue;
        }
        const double d = g - w;
        num += d * d;
        den += w * w;
        mx = std::max(mx, std::fabs(d));
    }
    r.rel_l2  = den > 0 ? std::sqrt(num / den) : 0;
    r.max_abs = mx;
    r.rms_ref = std::sqrt(den / double(n));
    return r;
}

// ---- the weight rule on the real weights (host only, no device, no fixture)

// Every Q4_K block of the up, gate and down tensors of the three checked layers goes through int8_ref::expand_block:
// the int8 weights must stay in -127..127, never be NaN (a zero block gives zeros), and n * dw must stand within
// 0.55 step of the true weight d * sc * q - dmin * mn. Then a sample of output columns per tensor is dotted with
// real-shaped quantised activations: the emulated chain must match ref_dot (the plain Q4_K dequantisation, double)
// within the rounding bound int8_ref::emulate states.
int check_int8_weights(const std::string & gguf) {
    const Pins pins = real_pins();
    check_gguf(gguf, pins, true);
    std::ifstream w(gguf, std::ios::binary);
    require(bool(w), "cannot open GGUF");
    static const char * const names[3] = { "up", "gate", "down" };
    std::vector<uint8_t>      raw(size_t(pins.tensor_bytes()));
    const size_t              nblk = raw.size() / int8_ref::BYTES;
    int                       rc   = 0;
    for (size_t l : I8_CHECKED) {
        for (int k = 0; k < 3; ++k) {
            w.seekg(std::streamoff(PINNED_OFFSETS[l][k]));
            w.read(reinterpret_cast<char *>(raw.data()), std::streamsize(raw.size()));
            require(bool(w), "GGUF weight read failed");
            constexpr size_t CHUNK  = 4096;
            const size_t     chunks = (nblk + CHUNK - 1) / CHUNK;

            struct Part {
                size_t out_of_range = 0, nonfinite = 0, off_step = 0, zero = 0, ambiguous = 0;
                double worst = 0, widest = 0;
            };

            std::vector<Part> parts(chunks);
            parallel_for(chunks, [&](size_t c) {
                Part &                  p = parts[c];
                int8_ref::block_weights bw;
                for (size_t b = c * CHUNK; b < std::min(nblk, (c + 1) * CHUNK); ++b) {
                    const uint8_t * blk = raw.data() + b * int8_ref::BYTES;
                    int8_ref::expand_block(blk, false, bw);
                    uint16_t hd, hm;
                    std::memcpy(&hd, blk, 2);
                    std::memcpy(&hm, blk + 2, 2);
                    const double d = int8_ref::half_to_float(hd), dmin = int8_ref::half_to_float(hm);
                    p.nonfinite += !std::isfinite(bw.dw);
                    p.zero += bw.dw == 0.f;
                    for (int e = 0; e < 256; ++e) {
                        int sc, mn;
                        int8_ref::scale_min(blk + 4, e / 32, sc, mn);
                        const double want = d * sc * int8_ref::nibble(blk, e) - dmin * mn;
                        const double got  = double(bw.n[e]) * double(bw.dw);
                        p.out_of_range += bw.n[e] < -127;
                        p.ambiguous += bw.amb[e];
                        if (bw.dw == 0.f) {
                            p.off_step += want != 0.0 || bw.n[e] != 0;
                        } else {
                            const double r = std::fabs(got - want) / double(bw.dw);
                            p.off_step += !(r <= 0.55);
                            p.worst = std::max(p.worst, r);
                        }
                    }
                }
            });
            Part sum;
            for (const Part & p : parts) {
                sum.out_of_range += p.out_of_range;
                sum.nonfinite += p.nonfinite;
                sum.off_step += p.off_step;
                sum.zero += p.zero;
                sum.ambiguous += p.ambiguous;
                sum.worst = std::max(sum.worst, p.worst);
            }
            const bool ok = sum.out_of_range == 0 && sum.nonfinite == 0 && sum.off_step == 0;
            std::printf(
                "%s int8 weights layer=%zu %s blocks=%zu out_of_range=%zu nonfinite=%zu off_step=%zu "
                "worst_error_steps=%.4f zero_blocks=%zu tie_ambiguous=%zu\n",
                ok ? "PASS" : "FAIL", l, names[k], nblk, sum.out_of_range, sum.nonfinite, sum.off_step, sum.worst,
                sum.zero, sum.ambiguous);
            if (!ok) {
                rc = EXIT_MISMATCH;
            }

            // The dot products: 96 columns, K 6656 for up and gate (column pitch 26 blocks), K 19968 for down.
            const int                       K       = k == 2 ? int(FFN) : int(WIDTH);
            const int                       ncols   = k == 2 ? int(WIDTH) : int(FFN);
            const size_t                    colbyte = size_t(K / 256) * int8_ref::BYTES;
            std::mt19937                    rng(uint32_t(l * 3 + size_t(k)));
            std::normal_distribution<float> nd(0.f, 1.f);
            double                          worst_dot = 0;
            size_t                          over      = 0;
            for (int t = 0; t < 96; ++t) {
                const int          c = t == 0 ? 0 : t == 1 ? ncols - 1 : int(rng() % uint32_t(ncols));
                std::vector<float> xs(static_cast<size_t>(K));
                for (auto & x : xs) {
                    x = nd(rng) * (rng() % 100 == 0 ? 30.f : 1.f);
                }
                std::vector<int8_t> qa(static_cast<size_t>(K));
                std::vector<float>  da(static_cast<size_t>(K / 256));
                for (int b = 0; b < K / 256; ++b) {
                    da[size_t(b)] = int8_ref::quantize_block(xs.data() + 256 * b, qa.data() + 256 * b);
                }
                const uint8_t * col = raw.data() + size_t(c) * colbyte;
                const double    ref = int8_ref::ref_dot(col, qa.data(), da.data(), K);
                const auto      emu = int8_ref::emulate(col, qa.data(), da.data(), K);
                const double    r   = std::fabs(emu.value - ref) / emu.bound;
                worst_dot           = std::max(worst_dot, r);
                over += !(r <= 1.0);
            }
            std::printf("%s int8 dot layer=%zu %s columns=96 over_rounding_bound=%zu worst_error/bound=%.3f\n",
                        over == 0 ? "PASS" : "FAIL", l, names[k], over, worst_dot);
            if (over) {
                rc = EXIT_MISMATCH;
            }
        }
    }
    return rc;
}

// ---- the quantiser against the host rule

struct QuantStats {
    std::atomic<size_t> values{ 0 }, ties{ 0 }, wrong_q{ 0 }, wrong_d{ 0 };
};

// Quantise `norm` (512 x k halves) on the device and compare with int8_ref::quantize_block. A value may differ by 1
// only where x * iscale lies within 1e-3 of a rounding tie (the device division is not required to match the host's
// last bit); d must agree to 5e-7 relative.
int check_quant(sycl::queue & q, const char * what, const H * norm, int k, const i8::act & a, QuantStats & s) {
    i8::quantize(q, as_half(const_cast<H *>(norm)), k, a).wait_and_throw();
    auto         x   = fetch_guarded<H>(q, what, norm, size_t(ROWS) * k, false);
    auto         ha  = fetch_act(q, a, k);
    const auto & lut = half_table();
    const int    nb  = k / 256;
    parallel_for(ROWS, [&](size_t r) {
        std::vector<float>  xs(256);
        std::vector<int8_t> hq(256);
        for (int b = 0; b < nb; ++b) {
            for (int i = 0; i < 256; ++i) {
                xs[size_t(i)] = lut[x[r * k + size_t(b) * 256 + size_t(i)]];
            }
            const float hd     = int8_ref::quantize_block(xs.data(), hq.data());
            const float iscale = hd != 0.f ? 1.f / hd : 0.f;
            const float dd     = ha.d[size_t(b) * ROWS + r];
            if (std::fabs(dd - hd) > 5e-7 * std::fabs(hd)) {
                ++s.wrong_d;
            }
            for (int i = 0; i < 256; ++i) {
                const int8_t dq = ha.q[r * k + size_t(b) * 256 + size_t(i)];
                if (dq != hq[size_t(i)]) {
                    const double v    = double(xs[size_t(i)]) * double(iscale);
                    const double frac = std::fabs(std::fabs(v - std::trunc(v)) - 0.5);
                    if (std::abs(int(dq) - int(hq[size_t(i)])) == 1 && frac < 1e-3) {
                        ++s.ties;
                    } else {
                        ++s.wrong_q;
                    }
                }
                ++s.values;
            }
        }
    });
    return int(s.wrong_q + s.wrong_d);
}

// ---- the kernels against the host reference

struct Sample {
    int r, c;

    bool operator<(const Sample & o) const { return r != o.r ? r < o.r : c < o.c; }

    bool operator==(const Sample & o) const { return r == o.r && c == o.c; }
};

// Columns: every tile edge (c % 16 is 0 or 15: the 16-output fragment and work-group edges of both kernels) is
// the "edge" set, plus a handful of positions around the ends and the middle and 48 fixed pseudo-random ones.
std::vector<int> edge_columns(int n) {
    std::vector<int> v;
    for (int c = 0; c < n; ++c) {
        if (c % 16 == 0 || c % 16 == 15) {
            v.push_back(c);
        }
    }
    return v;
}

std::vector<int> spot_columns(int n) {
    std::vector<int> v{ 0,  1,         15,    16,     17,     31,     32,     33,     63,   64,
                        65, n / 2 - 1, n / 2, n - 33, n - 32, n - 17, n - 16, n - 15, n - 1 };
    uint32_t         s = 12345;
    for (int i = 0; i < 48; ++i) {
        s = s * 1664525u + 1013904223u;
        v.push_back(int((s >> 8) % uint32_t(n)));
    }
    return v;
}

// Grid A: every row at a fragment edge (r % 8 is 0 or 7: the 8-row dpas and 16-row thread edges) by the spot
// columns. Grid B: six rows around the first and last fragments by every tile-edge column.
std::vector<Sample> sample_grid(int n) {
    std::vector<Sample> v;
    for (int r = 0; r < int(ROWS); ++r) {
        if (r % 8 == 0 || r % 8 == 7) {
            for (int c : spot_columns(n)) {
                v.push_back({ r, c });
            }
        }
    }
    for (int r : { 0, 7, 8, 15, 16, int(ROWS) - 1 }) {
        for (int c : edge_columns(n)) {
            v.push_back({ r, c });
        }
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// What the host says one output is: the true value and its device-error budget, the device algorithm emulated and
// the budget of the emulation (fp32 accumulation order only), and the emulation with the one wrong scale.
struct Pred {
    double exact, e_exact, emu, e_emu, neg, e_neg;
};

double silu(double g) {
    return g / (1.0 + std::exp(-g));
}

// SwiGLU error budget: first order in the gate and up errors (silu' <= 1.1), the half rounding of the result, and
// the fast exp2 / reciprocal of the kernel (2^-18 relative).
double mid_budget(double g, double u, double eg, double eu, double mid) {
    return 1.1 * eg * std::fabs(u) + std::fabs(silu(g)) * eu +
           (std::ldexp(1.0, -10) + std::ldexp(1.0, -18)) * std::fabs(mid) + std::ldexp(1.0, -24);
}

struct Verdict {
    size_t     n = 0, over_exact = 0, over_emu = 0, detectable = 0, detected = 0, neg_off = 0, nonfinite = 0;
    double     worst_exact = 0, worst_emu = 0;
    std::mutex m;
};

// Run the samples through `pred`; `full` and `neg` give the device outputs of the full kernel and of the
// wrong-scale kernel at a sample. The full kernel must stay inside the exact budget and inside the emulation
// budget; wherever the emulated wrong scale moves the value by more than four emulation budgets, the wrong-scale
// device output must leave the emulation budget, and it must stay within the budget of the wrong-scale emulation.
void judge(const std::vector<Sample> &                   samples,
           const std::function<Pred(const Sample &)> &   pred,
           const std::function<double(const Sample &)> & full,
           const std::function<double(const Sample &)> & neg,
           Verdict &                                     v) {
    parallel_for(samples.size(), [&](size_t i) {
        const Sample &              s = samples[i];
        const Pred                  p = pred(s);
        const double                f = full(s), w = neg(s);
        const double                rx = std::fabs(f - p.exact) / p.e_exact, re = std::fabs(f - p.emu) / p.e_emu;
        const bool                  finite = std::isfinite(f) && std::isfinite(w);
        const bool                  det    = std::fabs(p.neg - p.emu) > 4 * p.e_emu;
        std::lock_guard<std::mutex> lock(v.m);
        ++v.n;
        v.nonfinite += !finite;
        v.over_exact += !(rx <= 1.0);
        v.over_emu += !(re <= 1.0);
        v.worst_exact = std::max(v.worst_exact, std::isfinite(rx) ? rx : 1e30);
        v.worst_emu   = std::max(v.worst_emu, std::isfinite(re) ? re : 1e30);
        if (det) {
            ++v.detectable;
            v.detected += finite && std::fabs(w - p.emu) > p.e_emu;
        }
        v.neg_off += !(finite && std::fabs(w - p.neg) <= p.e_neg);
    });
}

bool report_verdict(const char * what, size_t layer, const Verdict & v) {
    const bool ok = v.nonfinite == 0 && v.over_exact == 0 && v.over_emu == 0 && v.detectable >= size_t(I8_MIN_DETECT) &&
                    v.detected == v.detectable && v.neg_off == 0;
    std::printf(
        "%s %s layer=%zu samples=%zu nonfinite=%zu over_exact_budget=%zu (worst %.3f) over_emulation_budget=%zu "
        "(worst %.3f) wrong_scale: detectable=%zu detected=%zu off_prediction=%zu\n",
        ok ? "PASS" : "FAIL", what, layer, v.n, v.nonfinite, v.over_exact, v.worst_exact, v.over_emu, v.worst_emu,
        v.detectable, v.detected, v.neg_off);
    return ok;
}

std::vector<uint8_t> fetch_columns(sycl::queue & q, const void * w, const std::vector<int> & cols, size_t colbytes) {
    std::vector<uint8_t> out(cols.size() * colbytes);
    for (size_t i = 0; i < cols.size(); ++i) {
        q.memcpy(out.data() + i * colbytes, static_cast<const uint8_t *>(w) + size_t(cols[i]) * colbytes, colbytes);
    }
    q.wait_and_throw();
    return out;
}

std::vector<int> columns_of(const std::vector<Sample> & s) {
    std::vector<int> c;
    for (auto & x : s) {
        c.push_back(x.c);
    }
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    return c;
}

// One row's block scales, gathered from the [blocks][ROWS] layout.
std::vector<float> row_scales(const HostAct & a, int k, size_t r) {
    std::vector<float> d(size_t(k / 256));
    for (size_t b = 0; b < d.size(); ++b) {
        d[b] = a.d[b * ROWS + r];
    }
    return d;
}

// The host's view of one projection: the quantised activations and the sampled weight columns of one layer.
struct HostView {
    HostAct              act;
    std::vector<int>     cols;
    std::vector<uint8_t> w[2];  // gate and up, or the down projection in w[0]
    size_t               colbytes = 0;
    int                  k        = 0;

    const uint8_t * column(int which, int c) const {
        const size_t ci = size_t(std::lower_bound(cols.begin(), cols.end(), c) - cols.begin());
        return w[which].data() + ci * colbytes;
    }

    const int8_t * row_q(int r) const { return act.q.data() + size_t(r) * k; }
};

using Grid = std::vector<Sample>;

HostView make_view(sycl::queue & q, const i8::act & a, int k, const Grid & samples, const void * w0, const void * w1) {
    HostView v;
    v.k        = k;
    v.colbytes = size_t(k / 256) * 144;
    v.act      = fetch_act(q, a, k);
    v.cols     = columns_of(samples);
    v.w[0]     = fetch_columns(q, w0, v.cols, v.colbytes);
    if (w1) {
        v.w[1] = fetch_columns(q, w1, v.cols, v.colbytes);
    }
    return v;
}

// Gate and up of layer `l` on the real operands: SwiGLU half against the host reference. `exact` is the kernel under
// test; the wrong-scale control is always the narrow kernel with its one wrong scale.
bool check_joint(Rig & rig, Work & w, size_t l, int exact, const char * what) {
    sycl::queue & q  = rig.q;
    Job &         j  = rig.jobs[l];
    const int     K  = int(WIDTH);
    const int     NN = int(FFN);

    i8::quantize(q, as_half(j.a), K, w.a1);
    q.wait_and_throw();
    const Grid     samples = sample_grid(NN);
    const HostView hv      = make_view(q, w.a1, K, samples, j.wg, j.wu);

    std::vector<std::vector<H>> mids;
    for (int mode : { exact, int(i8::MODE_NEG) }) {
        q.memset(w.mid - GUARD, 0xff, (N + 2 * GUARD) * 2).wait_and_throw();
        i8::joint(q, mode, j.wg, j.wu, w.a1, as_half(w.mid)).wait_and_throw();
        mids.push_back(fetch_guarded<H>(q, "isolated joint output", w.mid, N));
    }
    const auto & lut = half_table();

    auto pred = [&](const Sample & s) {
        const std::vector<float> da = row_scales(hv.act, K, size_t(s.r));
        const int8_t *           qa = hv.row_q(s.r);
        const uint8_t *          wg = hv.column(0, s.c);
        const uint8_t *          wu = hv.column(1, s.c);

        const double gx = int8_ref::ref_dot(wg, qa, da.data(), K);
        const double ux = int8_ref::ref_dot(wu, qa, da.data(), K);
        const auto   ge = int8_ref::emulate(wg, qa, da.data(), K);
        const auto   ue = int8_ref::emulate(wu, qa, da.data(), K);
        const auto   gn = int8_ref::emulate(wg, qa, da.data(), K, true);
        const auto   un = int8_ref::emulate(wu, qa, da.data(), K, true);

        Pred p;
        p.exact   = silu(gx) * ux;
        p.e_exact = mid_budget(gx, ux, ge.bound + 2 * ge.fp32, ue.bound + 2 * ue.fp32, p.exact);
        p.emu     = silu(ge.value) * ue.value;
        p.e_emu   = mid_budget(ge.value, ue.value, 2 * ge.fp32, 2 * ue.fp32, p.emu);
        p.neg     = silu(gn.value) * un.value;
        p.e_neg   = mid_budget(gn.value, un.value, 2 * gn.fp32, 2 * un.fp32, p.neg);
        return p;
    };
    auto full = [&](const Sample & s) {
        return double(lut[mids[0][size_t(s.r) * NN + size_t(s.c)]]);
    };
    auto neg = [&](const Sample & s) {
        return double(lut[mids[1][size_t(s.r) * NN + size_t(s.c)]]);
    };

    Verdict v;
    judge(samples, pred, full, neg, v);
    return report_verdict(what, l, v);
}

// The down projection of layer `l` on the control's captured SwiGLU (so only the down kernel is under test),
// against the host reference and against the control's captured output.
bool check_down(Rig & rig, Work & w, size_t l, int exact, const char * what) {
    sycl::queue & q  = rig.q;
    Job &         j  = rig.jobs[l];
    const int     K  = int(FFN);
    const int     NN = int(WIDTH);

    q.memcpy(w.hin, rig.expected.half.data() + l * N, N * 2).wait_and_throw();
    i8::quantize(q, as_half(w.hin), K, w.a2).wait_and_throw();
    const Grid     samples = sample_grid(NN);
    const HostView hv      = make_view(q, w.a2, K, samples, j.wd, nullptr);

    std::vector<std::vector<float>> outs;
    for (int mode : { exact, int(i8::MODE_NEG) }) {
        q.memset(w.out - GUARD, 0xff, (A + 2 * GUARD) * 4).wait_and_throw();
        i8::down(q, mode, j.wd, w.a2, w.out).wait_and_throw();
        outs.push_back(fetch_guarded<float>(q, "isolated down output", w.out, A));
    }

    auto pred = [&](const Sample & s) {
        const std::vector<float> da = row_scales(hv.act, K, size_t(s.r));
        const int8_t *           qa = hv.row_q(s.r);
        const uint8_t *          wr = hv.column(0, s.c);

        const double ex = int8_ref::ref_dot(wr, qa, da.data(), K);
        const auto   e  = int8_ref::emulate(wr, qa, da.data(), K);
        const auto   n  = int8_ref::emulate(wr, qa, da.data(), K, true);

        Pred p;
        p.exact   = ex;
        p.e_exact = e.bound + 2 * e.fp32 + 1e-30;
        p.emu     = e.value;
        p.e_emu   = 2 * e.fp32 + 1e-30;
        p.neg     = n.value;
        p.e_neg   = 2 * n.fp32 + 1e-30;
        return p;
    };
    auto full = [&](const Sample & s) {
        return double(outs[0][size_t(s.r) * NN + size_t(s.c)]);
    };
    auto neg = [&](const Sample & s) {
        return double(outs[1][size_t(s.r) * NN + size_t(s.c)]);
    };

    Verdict v;
    judge(samples, pred, full, neg, v);
    const bool ok = report_verdict(what, l, v);

    const float * want = rig.expected.down.data() + l * A;

    auto got = [&](size_t i) {
        return double(outs[0][i]);
    };
    auto ref = [&](size_t i) {
        return double(want[i]);
    };
    const Diff d = compare_vectors(A, got, ref);
    std::printf(
        "INFO %s on the captured SwiGLU, layer=%zu: relative L2 %.3e max |diff| %.3e rms(control) %.3e "
        "nonfinite=%zu\n",
        what, l, d.rel_l2, d.max_abs, d.rms_ref, d.nonfinite);
    return ok && d.nonfinite == 0 && d.rel_l2 < I8_SANITY_DOWN;
}

// Whole-FFN difference from the control after a train: the SwiGLU half and the down output of every layer.
bool diff_train(Rig & rig, const char * arm, double & half_l2, double & down_l2, size_t & nonfinite) {
    const auto & lut = half_table();
    double       hn = 0, hd = 0, dn = 0, dd = 0, hmax = 0, dmax = 0;
    nonfinite = 0;
    for (size_t l = 0; l < LAYERS; ++l) {
        Job &         b  = rig.jobs[l];
        const auto    h  = fetch_guarded<H>(rig.q, "int8 train half", b.half, N);
        const auto    o  = fetch_guarded<float>(rig.q, "int8 train down", b.down, A);
        const H *     hw = rig.expected.half.data() + l * N;
        const float * dw = rig.expected.down.data() + l * A;

        auto got_h = [&](size_t i) {
            return double(lut[h[i]]);
        };
        auto ref_h = [&](size_t i) {
            return double(lut[hw[i]]);
        };
        auto got_d = [&](size_t i) {
            return double(o[i]);
        };
        auto ref_d = [&](size_t i) {
            return double(dw[i]);
        };
        const Diff a = compare_vectors(N, got_h, ref_h);
        const Diff c = compare_vectors(A, got_d, ref_d);

        nonfinite += a.nonfinite + c.nonfinite;
        hn += a.rel_l2 * a.rel_l2 * a.rms_ref * a.rms_ref * double(N);
        hd += a.rms_ref * a.rms_ref * double(N);
        dn += c.rel_l2 * c.rel_l2 * c.rms_ref * c.rms_ref * double(A);
        dd += c.rms_ref * c.rms_ref * double(A);
        hmax = std::max(hmax, a.max_abs);
        dmax = std::max(dmax, c.max_abs);
    }
    half_l2 = hd > 0 ? std::sqrt(hn / hd) : 0;
    down_l2 = dd > 0 ? std::sqrt(dn / dd) : 0;
    std::printf(
        "INFO %s whole-FFN difference from the FP16 control over %zu layers: SwiGLU half relative L2 %.3e "
        "(max |diff| %.3e), down relative L2 %.3e (max |diff| %.3e), nonfinite=%zu\n",
        arm, LAYERS, half_l2, hmax, down_l2, dmax, nonfinite);
    return nonfinite == 0 && half_l2 < I8_SANITY_JOIN && down_l2 < I8_SANITY_DOWN;
}

// ---- the timed train

void sample_window(Sampler *         sampler,
                   Clock::time_point t0,
                   Clock::time_point t1,
                   unsigned &        count,
                   unsigned &        sum,
                   unsigned &        flags) {
    count = sum = flags = 0;
    if (!sampler) {
        return;
    }
    for (auto & s : sampler->samples) {
        if (s.at >= t0 + std::chrono::milliseconds(10) && s.at < t1 - std::chrono::milliseconds(10)) {
            must(s.mhz > 0 && s.mhz <= FREQ_MAX_MHZ && (s.flag == 0 || s.flag == 1), "frequency sample out of range");
            ++count;
            sum += unsigned(s.mhz);
            flags += unsigned(s.flag);
        }
    }
    must(count >= 32, "fewer than 32 interior frequency samples");
    sampler->samples.clear();
    sampler->stop  = false;
    sampler->ready = false;
}

Train run_train8(Rig & rig, Work & w, int mode, Sampler * sampler, unsigned & count, unsigned & sum, unsigned & flags) {
    for (size_t l = 0; l < size_t(I8_WARM); ++l) {
        run_int8(rig.q, rig.jobs[l], w, mode);
    }
    rig.q.wait_and_throw();
    for (auto & b : rig.jobs) {
        b.poison(rig.q);
    }
    rig.q.wait_and_throw();
    std::vector<Quad> events;
    events.reserve(LAYERS);
    if (sampler) {
        sampler->begin();
    }
    auto t0 = Clock::now();
    try {
        for (auto & b : rig.jobs) {
            events.push_back(run_int8(rig.q, b, w, mode));
        }
        events.back().e[3].wait_and_throw();
    } catch (...) {
        if (sampler) {
            sampler->end();
        }
        throw;
    }
    auto t1 = Clock::now();
    if (sampler) {
        sampler->end();
    }
    rig.q.wait_and_throw();
    sample_window(sampler, t0, t1, count, sum, flags);
    std::vector<Span> ev;
    for (auto & qd : events) {
        for (auto & e : qd.e) {
            ev.push_back({ e.get_profiling_info<sycl::info::event_profiling::command_start>(),
                           e.get_profiling_info<sycl::info::event_profiling::command_end>() });
        }
    }
    return train_times(ev, long(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()), 4);
}

int run_int8_mode(const std::string & fixture, const std::string & gguf, int rounds) {
    check_pins_before_load(fixture, gguf);
    Sampler sampler(std::getenv("GLIMMER_FREQ_DIR"));
    Rig     rig(fixture, gguf);
    Work    work(rig.pool);
    int     rc   = 0;
    auto    fail = [&rc](int code) {
        if (!rc) {
            rc = code;
        }
    };

    // 1. The control must be exact before anything is compared with it.
    {
        unsigned c, s, f;
        run_train(rig, find_arm("joint"), nullptr, c, s, f);
        auto counts = rig.verify();
        std::printf("control parity arm=joint half_wrong=%zu down_wrong=%zu\n", counts.half_wrong, counts.down_wrong);
        if (counts.half_wrong || counts.down_wrong) {
            return EXIT_MISMATCH;
        }
    }
    // 2. The quantiser, both shapes, three layers.
    for (size_t l : I8_CHECKED) {
        QuantStats s1, s2;
        check_quant(rig.q, "norm", rig.jobs[l].a, int(WIDTH), work.a1, s1);
        rig.q.memcpy(work.hin, rig.expected.half.data() + l * N, N * 2).wait_and_throw();
        check_quant(rig.q, "swiglu", work.hin, int(FFN), work.a2, s2);
        for (auto * s : { &s1, &s2 }) {
            const bool ok = s->wrong_q == 0 && s->wrong_d == 0;
            std::printf("%s quantiser %s layer=%zu values=%zu tie_flips=%zu wrong_q=%zu wrong_d=%zu\n",
                        ok ? "PASS" : "FAIL", s == &s1 ? "norm K=6656" : "swiglu K=19968", l, size_t(s->values),
                        size_t(s->ties), size_t(s->wrong_q), size_t(s->wrong_d));
            if (!ok) {
                fail(EXIT_MISMATCH);
            }
        }
    }
    // 3. The kernels against the host reference, with the wrong-scale control.
    for (size_t l : I8_CHECKED) {
        for (const int exact :
             { int(i8::MODE_FULL), int(i8::MODE_FULL_EARLY), int(i8::MODE_FULL_32R), int(i8::MODE_FULL_32R_EARLY) }) {
            const char *      tag = exact == i8::MODE_FULL       ? "" :
                                    exact == i8::MODE_FULL_EARLY ? " early" :
                                    exact == i8::MODE_FULL_32R   ? " 32r" :
                                                                   " 32r-early";
            const std::string jw = std::string("joint") + tag, dw = std::string("down") + tag;
            const bool        j = check_joint(rig, work, l, exact, jw.c_str());
            const bool        d = check_down(rig, work, l, exact, dw.c_str());
            if (!j || !d) {
                fail(EXIT_MISMATCH);
            }
        }
    }

    // 4. Timing, interleaved; the full kernel's outputs are compared with the control after every train.
    struct Row {
        const char * name;
        int          mode;  // -1: the control
    };

    const Row all_rows[] = {
        { "joint",               -1                      },
        { "int8",                i8::MODE_FULL           },
        { "int8-feed",           i8::MODE_FEED           },
        { "int8-reg",            i8::MODE_REG            },
        { "int8-feed-nobar",     i8::MODE_FEED_NOBAR     },
        { "int8-feed-32r",       i8::MODE_FEED_32R       },
        { "int8-feed-32r-nobar", i8::MODE_FEED_32R_NOBAR },
        { "int8-feed-256",       i8::MODE_FEED_256       },
        { "int8-noload",         i8::MODE_FULL_NOLOAD    },
        { "int8-noexp",          i8::MODE_FULL_NOEXP     },
        { "int8-nostage",        i8::MODE_FULL_NOSTAGE   },
        { "int8-early",          i8::MODE_FULL_EARLY     },
        { "int8-32r",            i8::MODE_FULL_32R       },
        { "int8-32r-early",      i8::MODE_FULL_32R_EARLY },
    };
    // GLIMMER_I8_ARMS=name,name,... times only those arms (the control and the full kernel are always in); the default
    // is every arm.
    std::vector<Row> rows;
    {
        const char *      env  = std::getenv("GLIMMER_I8_ARMS");
        const std::string want = env ? std::string(",") + env + "," : std::string();
        for (const Row & row : all_rows) {
            if (!env || row.mode == -1 || row.mode == i8::MODE_FULL ||
                want.find(std::string(",") + row.name + ",") != std::string::npos) {
                rows.push_back(row);
            }
        }
        if (env) {
            for (const char * e = env; *e;) {
                const char *      c     = std::strchr(e, ',');
                const std::string name  = c ? std::string(e, c) : std::string(e);
                bool              known = false;
                for (const Row & row : all_rows) {
                    known = known || name == row.name;
                }
                must(known, ("GLIMMER_I8_ARMS names an unknown arm: " + name).c_str());
                e = c ? c + 1 : e + name.size();
            }
        }
    }
    const size_t N_ROWS = rows.size();
    for (int r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < N_ROWS; ++i) {
            const Row & row = rows[r % 2 ? N_ROWS - 1 - i : i];
            unsigned    count, sum, flags;
            Train       t;
            if (row.mode < 0) {
                t      = run_train(rig, find_arm("joint"), &sampler, count, sum, flags);
                auto c = rig.verify();
                if (c.half_wrong || c.down_wrong) {
                    fail(EXIT_MISMATCH);
                }
            } else {
                t = run_train8(rig, work, row.mode, &sampler, count, sum, flags);
            }
            double h = 0, d = 0;
            size_t nf = 0;
            bool   ok = true;
            if (row.mode >= 0 && i8::mode_exact(row.mode)) {
                ok = diff_train(rig, row.name, h, d, nf);
                if (!ok) {
                    fail(EXIT_MISMATCH);
                }
            }
            std::printf(
                "%s round=%d arm=%s 51 dependent FFNs %d events ns=%llu joint=%llu down=%llu quant=%llu gap=%llu "
                "inner=%llu host=%ld samples=%u sum_mhz=%u mhz=%.0f flags=%u half_rel_l2=%.3e down_rel_l2=%.3e\n",
                ok ? "PASS" : "FAIL", r, row.name, int(LAYERS) * (row.mode < 0 ? 2 : 4), (unsigned long long) t.ns,
                (unsigned long long) t.joint, (unsigned long long) t.down, (unsigned long long) t.quant,
                (unsigned long long) t.gaps, (unsigned long long) t.inner, t.host, count, sum,
                count ? double(sum) / count : 0.0, flags, h, d);
            std::fflush(stdout);
        }
    }
    return rc;
}

// ---------------------------------------------------------------- other shapes against the control

// The projections that are not the 51 FFNs, run on layer 0's real weights and activations (prefixes of the FFN
// tensors where the shape is smaller; any whole Q4_K block is valid data). Compared with the control on the same
// inputs, bit for bit, and timed against it. There is no captured expectation for these shapes.
struct Shape {
    const char * name;
    int          k, n;
    bool         kv;
};

const Shape SHAPES[] = {
    { "q",    6656,  4096,  false },
    { "o",    4096,  6656,  false },
    { "up",   6656,  19968, false },
    { "down", 19968, 6656,  false },
    { "kv",   6656,  256,   true  },
};

constexpr int SHAPE_LAUNCHES = 33;  // timed launches per block: the first end time only anchors the differences
constexpr int SHAPE_BACKLOG  = 4;   // up-shape launches queued first so the timed launches never wait on the host

uint64_t median_of(std::vector<uint64_t> v) {
    require(!v.empty(), "median of nothing");
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Device time of each launch of a back-to-back train: the difference of consecutive end times, valid while the
// queue never ran dry (the caller checks that against the backlog). A launch ending before its predecessor is refused.
std::vector<uint64_t> end_gaps(const std::vector<uint64_t> & ends) {
    require(ends.size() >= 2, "need at least two launches");
    std::vector<uint64_t> out;
    for (size_t i = 1; i < ends.size(); ++i) {
        require(ends[i] > ends[i - 1], "launch end times are out of order");
        out.push_back(ends[i] - ends[i - 1]);
    }
    return out;
}

sycl::event shape_launch(sycl::queue & q,
                         const Shape & s,
                         int           ahead,
                         const void *  w,
                         const void *  a,
                         float *       out,
                         float *       scratch) {
    if (ahead == 0) {
        return s.kv ? glimmer_project_kv(q, w, a, scratch, out) : glimmer_project(q, w, a, out, s.k, s.n);
    }
#ifdef GLIMMER_HINTS
    return s.kv ? glimmer_project_kv_hint(q, ahead, w, a, scratch, out) :
                  glimmer_project_hint(q, ahead, false, nullptr, w, a, nullptr, out, nullptr, s.k, s.n);
#else
    throw Refused("this build has no hint kernels (build the library and replay with -DGLIMMER_HINTS)");
#endif
}

int run_shapes(Rig & rig, int rounds) {
    auto &           q = rig.q;
    auto &           j = rig.jobs[0];
    std::vector<int> aheads{ 0 };  // 0 against the control again is the determinism check of the comparison itself
#ifdef GLIMMER_HINTS
    aheads = { 0, 2, 4, 6 };
#endif
    float * ctl     = rig.pool.get<float>(ROWS * size_t(19968));
    float * arm     = rig.pool.get<float>(ROWS * size_t(19968));
    float * scratch = rig.pool.get<float>(8 * ROWS * 256);  // eight 512 x 256 leaves
    run_joint(q, j);  // layer 0's real SwiGLU output: the input of the k 19968 and 4096 shapes
    q.wait_and_throw();
    auto poison = [&](float * p, size_t n) {
        q.memset(p - GUARD, 0xff, (n + 2 * GUARD) * 4).wait_and_throw();
    };
    auto inputs = [&](const Shape & s, const void *& w, const void *& a) {
        w = s.k == 19968 ? static_cast<const void *>(j.wd) : static_cast<const void *>(j.wu);
        a = s.k == 6656 ? static_cast<const void *>(j.a) : static_cast<const void *>(j.half);
    };
    int rc = 0;
    for (auto & s : SHAPES) {
        const void *w, *a;
        inputs(s, w, a);
        const size_t       n = ROWS * size_t(s.n);
        std::vector<float> want(n);
        poison(ctl, n);
        shape_launch(q, s, 0, w, a, ctl, scratch).wait_and_throw();
        q.memcpy(want.data(), ctl, n * 4).wait_and_throw();
        size_t finite = 0, nonzero = 0;
        for (float v : want) {
            finite += std::isfinite(v);
            nonzero += v != 0.0f;
        }
        require(finite == n, std::string("the control output of shape ") + s.name + " holds a non-finite value");
        require(nonzero > n / 2, std::string("the control output of shape ") + s.name + " is mostly zero");
        check_region<float>(q, "control", ctl, n, want.data(), false);
        for (int ahead : aheads) {
            poison(arm, n);
            shape_launch(q, s, ahead, w, a, arm, scratch).wait_and_throw();
            size_t wrong = check_region<float>(q, "arm", arm, n, want.data(), false);
            std::printf("%s shape=%s k=%d n=%d ahead=%d values=%zu wrong=%zu control finite and written\n",
                        wrong ? "FAIL" : "PASS", s.name, s.k, s.n, ahead, n, wrong);
            if (wrong) {
                rc = EXIT_MISMATCH;
            }
        }
    }
    if (rc) {
        return rc;
    }
    std::vector<std::vector<std::vector<uint64_t>>> medians(std::size(SHAPES),
                                                            std::vector<std::vector<uint64_t>>(aheads.size()));
    for (int r = 0; r < rounds; ++r) {  // odd rounds run the variants reversed so position bias cancels
        for (size_t si = 0; si < std::size(SHAPES); ++si) {
            const Shape & s = SHAPES[si];
            const void *  w, *a;
            inputs(s, w, a);
            for (size_t i = 0; i < aheads.size(); ++i) {
                const size_t             vi = r % 2 ? aheads.size() - 1 - i : i;
                std::vector<sycl::event> backlog, launches;
                auto                     t0 = Clock::now();
                for (int b = 0; b < SHAPE_BACKLOG; ++b) {
                    backlog.push_back(glimmer_project(q, j.wu, j.a, j.up, 6656, 19968));
                }
                for (int l = 0; l < SHAPE_LAUNCHES; ++l) {
                    launches.push_back(shape_launch(q, s, aheads[vi], w, a, arm, scratch));
                }
                auto submit_ns =
                    uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
                q.wait_and_throw();
                auto stamp = [](const sycl::event & e, bool end) {
                    return end ? e.get_profiling_info<sycl::info::event_profiling::command_end>() :
                                 e.get_profiling_info<sycl::info::event_profiling::command_start>();
                };
                const uint64_t backlog_ns = stamp(backlog.back(), true) - stamp(backlog.front(), false);
                require(submit_ns * 2 < backlog_ns, std::string("the host needed ") + std::to_string(submit_ns) +
                                                        " ns to submit, over half of the " +
                                                        std::to_string(backlog_ns) + " ns backlog: the queue ran dry");
                std::vector<uint64_t> ends;
                for (auto & e : launches) {
                    ends.push_back(stamp(e, true));
                }
                auto     gaps = end_gaps(ends);
                uint64_t med  = median_of(gaps);
                medians[si][vi].push_back(med);
                std::printf(
                    "TIME shape=%s ahead=%d round=%d median_ns=%llu min_ns=%llu launches=%zu backlog_ns=%llu "
                    "submit_ns=%llu\n",
                    s.name, aheads[vi], r, (unsigned long long) med,
                    (unsigned long long) *std::min_element(gaps.begin(), gaps.end()), gaps.size(),
                    (unsigned long long) backlog_ns, (unsigned long long) submit_ns);
                std::fflush(stdout);
            }
        }
    }
    for (size_t si = 0; si < std::size(SHAPES); ++si) {
        const double control = double(median_of(medians[si][0]));
        for (size_t vi = 0; vi < aheads.size(); ++vi) {
            const double m = double(median_of(medians[si][vi]));
            std::printf("SUMMARY shape=%s ahead=%d median_of_medians_ns=%.0f control_ns=%.0f ratio=%.4f rounds=%d\n",
                        SHAPES[si].name, aheads[vi], m, control, m / control, rounds);
        }
    }
    return 0;
}

int run_shapes_mode(const std::string & fixture, const std::string & gguf, int rounds) {
    check_pins_before_load(fixture, gguf);
    Rig rig(fixture, gguf);
    return run_shapes(rig, rounds);
}

// ---------------------------------------------------------------- host-only self test

struct Out {
    std::ofstream f;

    void put(const void * p, size_t n) { f.write(static_cast<const char *>(p), std::streamsize(n)); }

    template <class T> void put(T v) { put(&v, sizeof v); }

    void str(const std::string & s) {
        put<uint64_t>(s.size());
        put(s.data(), s.size());
    }
};

int run_self_test(const std::string & dir) {
    int  failures = 0;
    auto expect   = [&](bool ok, const char * what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        failures += !ok;
    };
    {
        Sha256 s;
        s.update("abc", 3);
        expect(s.finish() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 of abc");
        Sha256 e;
        expect(e.finish() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 of nothing");
        // One million 'a' (NIST vector), fed in odd pieces, through the portable rounds and the hardware ones.
        std::string a(1000000, 'a');
        for (bool soft : { true, false }) {
            Sha256 m;
            m.soft = soft;
            for (size_t at = 0; at < a.size();) {
                size_t n = std::min<size_t>(a.size() - at, at % 3 ? 4097 : 61);
                m.update(a.data() + at, n);
                at += n;
            }
            expect(m.finish() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
                   soft ? "sha256 of a million a, portable rounds" : "sha256 of a million a, default rounds");
        }
    }
    {
        // The threaded expansion audit counts every value, and a non-finite value in a late chunk is refused.
        std::vector<float> v(1000003);
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = float(i % 1000) * 0.125f + 0.1f;
        }
        std::vector<H> out(v.size());
        auto           a    = audit_expansion_mt(v.data(), v.size(), out.data(), "test");
        bool           same = a.values == v.size();
        for (size_t i = 0; i < v.size(); i += 997) {
            same = same && out[i] == hw_half(v[i]);
        }
        expect(same, "threaded audit covers every value with the hardware conversion");
        v[v.size() - 2] = std::nanf("");
        bool refused    = false;
        try {
            audit_expansion_mt(v.data(), v.size(), out.data(), "test");
        } catch (const Refused &) {
            refused = true;
        }
        expect(refused, "threaded audit refuses a non-finite value in its last chunk");
    }
    for (float x : { 0.0f, 1.0f, -2.5f, 65504.0f, 65520.0f, 6.1e-5f, 5.96e-8f, 2.98e-8f, 1.0009766f, 0.1f, -1e-9f }) {
        if (soft_half(x) != hw_half(x)) {
            std::printf("FAIL half conversion %g: soft %04x hw %04x\n", x, soft_half(x), hw_half(x));
            ++failures;
        }
    }
    // A small synthetic world: 2 layers of 256 by 1 Q4_K tensors (one 144-byte block), one fixture of 5 words per layer.
    const std::string g = dir + "/self.gguf", f = dir + "/self.fixture";
    auto              build = [&](const std::string & name_suffix, uint32_t type, uint64_t rel_extra) {
        Out o{ std::ofstream(g, std::ios::binary) };
        o.put("GGUF", 4);
        o.put<uint32_t>(3);
        o.put<uint64_t>(6);  // tensors
        o.put<uint64_t>(2);  // kvs
        o.str("general.architecture");
        o.put<uint32_t>(8);
        o.str("self");
        o.str("tokenizer.tokens");
        o.put<uint32_t>(9);
        o.put<uint32_t>(8);
        o.put<uint64_t>(2);
        o.str("a");
        o.str("b");
        const char * kinds[3] = { "ffn_up", "ffn_gate", "ffn_down" };
        for (int l = 0; l < 2; ++l) {
            for (int k = 0; k < 3; ++k) {
                o.str("blk." + std::to_string(l) + "." + kinds[k] +
                                   (l == 1 && k == 2 ? name_suffix : std::string(".weight")));
                o.put<uint32_t>(2);
                o.put<uint64_t>(k == 2 ? 1 : 256);
                o.put<uint64_t>(k == 2 ? 256 : 1);
                o.put<uint32_t>(l == 1 && k == 2 ? type : uint32_t(GGML_TYPE_Q4_K));
                o.put<uint64_t>(uint64_t(l * 3 + k) * 160 + (l == 1 && k == 2 ? rel_extra : 0));
            }
        }
        auto at = uint64_t(o.f.tellp());
        for (uint64_t i = at; i < (at + 31) / 32 * 32; ++i) {
            o.put<uint8_t>(0);
        }
        std::vector<char> data(6 * 160, 7);
        o.put(data.data(), data.size());
    };
    build(".weight", GGML_TYPE_Q4_K, 0);
    {
        std::ofstream     o(f, std::ios::binary);
        std::vector<char> data(40, 3);
        o.write(data.data(), std::streamsize(data.size()));
    }
    // The layout above puts data at the first 32-byte boundary after the infos; find it to pin offsets.
    uint64_t gsize = 0, base = 0;
    {
        auto ts = read_gguf(g, gsize);
        base    = ts[0].offset;
    }
    Pins pins{ 2, 40, "", 256, 1, {} };
    pins.offsets = {
        { base,       base + 160, base + 320 },
        { base + 480, base + 640, base + 800 }
    };
    {
        std::ifstream     i(f, std::ios::binary);
        std::vector<char> d(40);
        i.read(d.data(), 40);
        Sha256 s;
        s.update(d.data(), 40);
        pins.fixture_sha = s.finish();
    }
    auto run = [&](const char * what, const std::string & fx, const Pins & p, int want) {
        int got = 0;
        try {
            check_fixture(fx, g, p, false);
        } catch (const Missing & e) {
            got = EXIT_FIXTURE_MISSING;
            std::printf("     (%s)\n", e.what());
        } catch (const Refused & e) {
            got = EXIT_REFUSED;
            std::printf("     (%s)\n", e.what());
        }
        expect(got == want, what);
    };
    run("good synthetic fixture passes", f, pins, 0);
    run("missing fixture is 77, not a pass", dir + "/absent", pins, EXIT_FIXTURE_MISSING);
    {
        std::ifstream     i(f, std::ios::binary);
        std::vector<char> d(40);
        i.read(d.data(), 40);
        auto copy = [&](const char * name, size_t n, int flip) {
            auto              p = dir + "/" + name;
            std::vector<char> c(d.begin(), d.begin() + long(n));
            if (flip >= 0) {
                c[size_t(flip)] ^= 1;
            }
            std::ofstream(p, std::ios::binary).write(c.data(), std::streamsize(c.size()));
            return p;
        };
        run("truncated fixture is refused", copy("short", 39, -1), pins, EXIT_REFUSED);
        run("flipped byte is refused", copy("flip", 40, 17), pins, EXIT_REFUSED);
    }
    {
        Pins p = pins;
        p.offsets[1][2] += 32;
        run("wrong pinned offset is refused", f, p, EXIT_REFUSED);
        p                = pins;
        p.fixture_sha[0] = p.fixture_sha[0] == '0' ? '1' : '0';
        run("wrong pinned hash is refused", f, p, EXIT_REFUSED);
        p   = pins;
        p.f = 512;
        run("wrong pinned shape is refused", f, p, EXIT_REFUSED);
    }
    {
        // Offset beyond the end of the file: the metadata and the pins agree, the data does not exist.
        build(".weight", GGML_TYPE_Q4_K, 4096);
        uint64_t s2     = 0;
        auto     ts     = read_gguf(g, s2);
        Pins     p      = pins;
        p.offsets[1][2] = ts[5].offset;
        run("out-of-range offset is refused", f, p, EXIT_REFUSED);
        build(".weight", 14, 0);
        run("wrong tensor type is refused", f, pins, EXIT_REFUSED);
        build(".wrong", GGML_TYPE_Q4_K, 0);
        run("wrong tensor name is refused", f, pins, EXIT_REFUSED);
    }
    {
        // Event arithmetic. Each FFN: joint of `jn` ns, `gap1` ns, down of `dn` ns, `gap2` ns before the next.
        auto train = [](uint64_t jn, uint64_t gap1, uint64_t dn, uint64_t gap2) {
            std::vector<Span> ev;
            uint64_t          at = 1000000;
            for (size_t l = 0; l < LAYERS; ++l) {
                ev.push_back({ at, at + jn });
                at += jn + gap1;
                ev.push_back({ at, at + dn });
                at += dn + gap2;
            }
            return ev;
        };
        auto verdict = [&](const std::vector<Span> & ev, long host_ns) {
            try {
                train_times(ev, host_ns);
                return 0;
            } catch (const Refused &) {
                return EXIT_REFUSED;
            }
        };
        auto span_of = [](const std::vector<Span> & ev) {
            return long(ev.back().end - ev.front().start);
        };
        // The measured run that was wrongly accepted: the joint recorded as a 116 ns marker, 2.1 ms of "gap" each.
        auto bad = train(116, 2109000, 1362302, 0);
        expect(verdict(bad, 179195408) == EXIT_REFUSED, "a train whose joint kernels are counted as gaps is refused");
        auto good = train(2000000, 5000, 1362302, 5000);
        expect(verdict(good, span_of(good) + span_of(good) / 100) == 0, "a plausible train is accepted");
        expect(verdict(train(400000, 5000, 1362302, 5000), 0 + span_of(train(400000, 5000, 1362302, 5000))) ==
                   EXIT_REFUSED,
               "one event shorter than 0.5 ms is refused");
        auto gappy = train(2000000, 150000, 1362302, 150000);
        expect(verdict(gappy, span_of(gappy)) == EXIT_REFUSED, "gaps above 5% of the span are refused");
        expect(verdict(good, span_of(good) * 12 / 10) == EXIT_REFUSED,
               "a device span 20% under the host span is refused");
        expect(verdict(good, span_of(good) * 8 / 10) == EXIT_REFUSED,
               "a device span 20% over the host span is refused");
        auto overlap     = good;
        overlap[7].start = overlap[6].end - 1;
        expect(verdict(overlap, span_of(good)) == EXIT_REFUSED, "overlapping events are refused");
        auto order = good;
        std::swap(order[10], order[12]);
        expect(verdict(order, span_of(good)) == EXIT_REFUSED, "events out of order are refused");
        auto few = good;
        few.pop_back();
        expect(verdict(few, span_of(good)) == EXIT_REFUSED, "fewer than 102 events are refused");
    }
    {
        // The split down projection: joint, prefix launch, rest launch for each FFN, 153 events.
        auto train3 = [](uint64_t jn, uint64_t gap1, uint64_t pn, uint64_t gap2, uint64_t rn, uint64_t gap3) {
            std::vector<Span> ev;
            uint64_t          at = 1000000;
            for (size_t l = 0; l < LAYERS; ++l) {
                ev.push_back({ at, at + jn });
                at += jn + gap1;
                ev.push_back({ at, at + pn });
                at += pn + gap2;
                ev.push_back({ at, at + rn });
                at += rn + gap3;
            }
            return ev;
        };
        auto verdict = [&](const std::vector<Span> & ev, long host_ns, size_t per) {
            try {
                train_times(ev, host_ns, per);
                return 0;
            } catch (const Refused &) {
                return EXIT_REFUSED;
            }
        };
        auto span_of = [](const std::vector<Span> & ev) {
            return long(ev.back().end - ev.front().start);
        };
        auto good3 = train3(2000000, 5000, 300000, 8000, 1200000, 5000);
        expect(verdict(good3, span_of(good3), 3) == 0, "a plausible split-down train is accepted");
        auto t3 = train_times(good3, span_of(good3), 3);
        expect(t3.joint == 51 * 2000000ull && t3.inner == 51 * 8000ull &&
                   t3.down == 51 * (300000ull + 8000 + 1200000) && t3.gaps == 50 * 5000ull + 51 * 5000ull,
               "the launch gap is in the down time, reported as inner, and not in the gaps");
        expect(verdict(good3, span_of(good3), 2) == EXIT_REFUSED, "153 events are refused as a two-launch train");
        auto marker = train3(2000000, 5000, 116, 8000, 1200000, 5000);
        expect(verdict(marker, span_of(marker), 3) == EXIT_REFUSED, "a prefix launch recorded as a marker is refused");
        auto short_down = train3(2000000, 5000, 100000, 8000, 300000, 5000);
        expect(verdict(short_down, span_of(short_down), 3) == EXIT_REFUSED, "a down span under 0.5 ms is refused");
        auto short_joint = train3(300000, 5000, 300000, 8000, 1200000, 5000);
        expect(verdict(short_joint, span_of(short_joint), 3) == EXIT_REFUSED, "a joint kernel under 0.5 ms is refused");
        auto gappy3 = train3(2000000, 5000, 300000, 8000, 1200000, 300000);
        expect(verdict(gappy3, span_of(gappy3), 3) == EXIT_REFUSED, "gaps above 5% of a split-down span are refused");
        expect(verdict(good3, span_of(good3), 4) == EXIT_REFUSED, "153 events are refused as a four-launch train");
        expect(verdict(good3, span_of(good3), 5) == EXIT_REFUSED, "five launches per FFN are refused");
        // The int8 train: quantiser, joint, quantiser, down, each with its own launch gap.
        auto train4 = [](uint64_t qn, uint64_t jn, uint64_t q2, uint64_t dn, uint64_t gap) {
            std::vector<Span> ev;
            uint64_t          at = 1000000;
            for (size_t l = 0; l < LAYERS; ++l) {
                for (uint64_t n : { qn, jn, q2, dn }) {
                    ev.push_back({ at, at + n });
                    at += n + gap;
                }
            }
            return ev;
        };
        auto good4 = train4(30000, 2000000, 40000, 1200000, 3000);
        expect(verdict(good4, span_of(good4), 4) == 0, "a plausible int8 train is accepted");
        auto t4 = train_times(good4, span_of(good4), 4);
        expect(t4.quant == 51 * 70000ull && t4.joint == 51 * (30000ull + 3000 + 2000000) &&
                   t4.down == 51 * (40000ull + 3000 + 1200000) && t4.inner == 51 * 6000ull &&
                   t4.gaps == 51 * 6000ull - 3000,
               "int8 stage time is first start to last end, inner gaps are reported and the rest are gaps");
        auto q_marker = train4(116, 2000000, 40000, 1200000, 3000);
        expect(verdict(q_marker, span_of(q_marker), 4) == EXIT_REFUSED, "a quantiser recorded as a marker is refused");
        auto short_gemm = train4(30000, 300000, 40000, 1200000, 3000);
        expect(verdict(short_gemm, span_of(short_gemm), 4) == EXIT_REFUSED, "an int8 joint under 0.5 ms is refused");
        auto gappy4 = train4(30000, 2000000, 40000, 1200000, 300000);
        expect(verdict(gappy4, span_of(gappy4), 4) == EXIT_REFUSED, "gaps above 5% of an int8 train are refused");
    }
    {
        // The arm table: names are unique, a split arm declares 3 launches and a negative control is split.
        bool unique = true, sane = true;
        for (auto & a : ARMS) {
            sane = sane && (a.launches == 2 || a.launches == 3) && (!a.negative_only || a.launches == 3);
            for (auto & b : ARMS) {
                unique = unique && (&a == &b || std::strcmp(a.name, b.name));
            }
        }
        expect(unique, "arm names are unique");
        expect(sane, "every arm declares 2 or 3 launches, and a negative control is a split one");
        expect(find_arm("ckpt-restart").negative_only && !find_arm("ckpt").negative_only,
               "only the restart arm is a negative control");
        bool refused = false;
        try {
            refuse_negative_only({ &find_arm("joint"), &find_arm("ckpt-restart") });
        } catch (const Refused &) {
            refused = true;
        }
        expect(refused, "a negative control cannot be timed or paired as a parity arm");
        const glimmer_down_plan plan(CK_MARK, CK_COUNT);
        bool                    ok = plan.eligible >= CK_COUNT;
        for (int i = 0; i < CK_COUNT; ++i) {
            ok = ok && glimmer_down_checkpointable(CK_MARK, plan.prefix[i]) &&
                 plan.rest[i] == (plan.prefix[i] | glimmer_down_plan::continued);
        }
        expect(ok, "the 32-tile checkpoint plan has enough checkpointable tiles and flags each continuation");
    }
    {
        expect(median_of({ 5, 1, 3 }) == 3 && median_of({ 7 }) == 7, "median of an odd count");
        auto g = end_gaps({ 100, 150, 220, 300 });
        expect(g.size() == 3 && g[0] == 50 && g[1] == 70 && g[2] == 80,
               "launch times are the differences of end times");
        bool refused = false;
        try {
            end_gaps({ 100, 150, 150 });
        } catch (const Refused &) {
            refused = true;
        }
        expect(refused, "end times that do not increase are refused");
    }
    std::printf("%s self-test (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? EXIT_REFUSED : 0;
}

int usage() {
    std::fprintf(
        stderr,
        "usage: replay --check-fixture F M\n"
        "       replay --parity F M [--arms a,b]\n"
        "       replay --parity-negative F M      (build against the no-cuts library)\n"
        "       replay --time F M [--arms a,b] [--rounds n]\n"
        "       replay --all F M [--arms a,b] [--rounds n]   (parity, then timing, one load)\n"
        "       replay --shapes F M [--rounds n]   (q, o, up, down, kv: the control against itself and the hints)\n"
        "       replay --int8 F M [--rounds n]   (isolated Q4_K x int8 kernels: accuracy checks, then timing)\n"
        "       replay --int8-weights M   (host only: the int8 weight rule on the real GGUF weights)\n"
        "       replay --self-test DIR\n"
        "arms: joint, ckpt, ckpt-restart (negative control, --parity-negative only); hint2/4/6, hintj*, hintd*,\n"
        "      ckpt2/4/6 when built with -DGLIMMER_HINTS\n"
        "exit: 0 pass, 77 fixture missing, 1 refused, 2 error, 3 mismatch, 4 negative control matched, 5 usage\n");
    return EXIT_USAGE;
}

}  // namespace

int main(int argc, char ** argv) try {
    if (argc < 2) {
        return usage();
    }
    std::string mode = argv[1];
    if (mode == "--self-test" && argc == 3) {
        return run_self_test(argv[2]);
    }
    if (mode == "--int8-weights" && argc == 3) {
        return check_int8_weights(argv[2]);
    }
    if (argc < 4) {
        return usage();
    }
    std::string fixture = argv[2], gguf = argv[3], arms = "joint";
    int         rounds = 0;
    for (int i = 4; i < argc; i += 2) {
        if (i + 1 >= argc) {
            return usage();
        }
        if (!std::strcmp(argv[i], "--arms") && mode != "--check-fixture" && mode != "--shapes" && mode != "--int8") {
            arms = argv[i + 1];
        } else if (!std::strcmp(argv[i], "--rounds") &&
                   (mode == "--time" || mode == "--all" || mode == "--shapes" || mode == "--int8")) {
            rounds = std::atoi(argv[i + 1]);
        } else {
            return usage();
        }
    }
    if (mode == "--check-fixture" && argc == 4) {
        check_fixture(fixture, gguf, real_pins(), true);
        std::printf("PASS fixture and GGUF pins\n");
        return 0;
    }
    if (mode == "--int8") {
        return run_int8_mode(fixture, gguf, rounds > 0 ? rounds : 3);
    }
    if (mode == "--shapes") {
        return run_shapes_mode(fixture, gguf, rounds > 0 ? rounds : 3);
    }
    auto list = parse_arms(arms);
    if (mode == "--parity") {
        return run_parity(fixture, gguf, list, false);
    }
    if (mode == "--parity-negative") {
        return run_parity(fixture, gguf, list, true);
    }
    if (mode == "--all") {
        return run_all(fixture, gguf, list, rounds > 0 ? rounds : (list.size() > 1 ? 2 : 1));
    }
    if (mode == "--time") {
        return run_time(fixture, gguf, list, rounds > 0 ? rounds : (list.size() > 1 ? 2 : 1));
    }
    return usage();
} catch (const Missing & e) {
    std::fprintf(stderr, "replay: %s\n", e.what());
    return EXIT_FIXTURE_MISSING;
} catch (const Refused & e) {
    std::fprintf(stderr, "replay: refused: %s\n", e.what());
    return EXIT_REFUSED;
} catch (const std::exception & e) {
    std::fprintf(stderr, "replay: %s\n", e.what());
    return EXIT_ERROR;
}
