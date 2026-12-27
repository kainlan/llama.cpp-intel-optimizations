// Host checks of the int4 few-row probe (no SYCL, no GPU). Build with build.sh.
//
//   int4-check-host                 the checks below
//   int4-check-host --gguf <file>   whether every Q4_K tensor of a file has one scale per 256 columns
//                                   (exit 0: all of them, 1: some block has not)
//
// Checks: the fp16 rounding of the activation scale against ggml's; the sub-block codes against ggml's decoding and
// the one-scale check with one sub-block broken; the integer form against ggml's dequantised product; the tile program
// of the device kernel (host Ops) bit for bit against the reference.
#include "gguf.h"
#include "int4-tile-host.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>

using namespace int4;

static int failures = 0;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            ++failures;                                     \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

static void check_fp16_round() {
    size_t tested = 0, bad = 0;
    auto   one = [&](float x) {
        const float want = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
        const float got  = fp16_round(x);
        ++tested;
        if (want != got) {
            if (++bad <= 3) {
                std::printf("  fp16_round(%a) = %a, ggml %a\n", x, got, want);
            }
        }
    };
    // Every positive finite fp16 value, the midpoint to the next one and the floats on either side of it.
    for (uint32_t h = 0; h < 0x7bff; ++h) {
        const float lo = ggml_fp16_to_fp32((ggml_fp16_t) h), hi = ggml_fp16_to_fp32((ggml_fp16_t) (h + 1));
        const float mid = lo + (hi - lo) / 2;
        one(lo);
        one(mid);
        one(std::nextafter(mid, 0.f));
        one(std::nextafter(mid, 1e9f));
    }
    for (float x = 1e-9f; x < 6e4f; x *= 1.00017f) {
        one(x);
    }
    CHECK(bad == 0, "fp16_round differs from ggml for %zu of %zu values", bad, tested);
    std::printf("fp16 rounding: %zu values, %zu differ from ggml_fp32_to_fp16\n", tested, bad);
}

// The codes of sub-block j alone.
static void set_sub_codes(block_q4_K & b, int j, int sc, int mn) {
    if (j < 4) {
        b.scales[j]     = (uint8_t) ((b.scales[j] & 0xC0) | sc);
        b.scales[j + 4] = (uint8_t) ((b.scales[j + 4] & 0xC0) | mn);
    } else {
        b.scales[j + 4] = (uint8_t) ((sc & 0xF) | ((mn & 0xF) << 4));
        b.scales[j - 4] = (uint8_t) ((b.scales[j - 4] & 0x3F) | ((sc >> 4) << 6));
        b.scales[j]     = (uint8_t) ((b.scales[j] & 0x3F) | ((mn >> 4) << 6));
    }
}

static void check_one_scale() {
    // set_codes writes what block_codes reads, for every pair of codes.
    size_t bad_codes = 0;
    for (int sc = 0; sc < 64; ++sc) {
        for (int mn = 0; mn < 64; ++mn) {
            block_q4_K b{};
            set_codes(b, sc, mn);
            for (int j = 0; j < 8; ++j) {
                int s, m;
                block_codes(b, j, s, m);
                bad_codes += s != sc || m != mn;
            }
        }
    }
    CHECK(bad_codes == 0, "set_codes and block_codes disagree %zu times", bad_codes);

    const int               K = 512, N = 4;
    std::vector<block_q4_K> w   = make_weights(K, N, 11);
    size_t                  bad = 0;
    CHECK(one_scale(w.data(), w.size()), "random one-scale weight refused");

    size_t cases = 0;
    for (size_t at : { (size_t) 0, w.size() / 2, w.size() - 1 }) {
        for (int j = 0; j < 8; ++j) {
            // Change one code of one sub-block: by 1, by 16 and by 32 (the last two live in other bytes for j >= 4).
            for (int delta : { 1, 16, 32 }) {
                for (int which = 0; which < 2; ++which) {
                    const block_q4_K saved = w[at];
                    block_q4_K &     b     = w[at];
                    set_codes(b, 21, 42);
                    float before[QK], after[QK];
                    dequantize_row_q4_K(&b, before, QK);
                    set_sub_codes(b, j, which == 0 ? 21 ^ delta : 21, which == 1 ? 42 ^ delta : 42);
                    dequantize_row_q4_K(&b, after, QK);
                    // ggml agrees that sub-block j, and only it, changed.
                    int inside = 0, outside = 0;
                    for (int k = 0; k < QK; ++k) {
                        (k >= 32 * j && k < 32 * (j + 1) ? inside : outside) += before[k] != after[k];
                    }
                    CHECK(inside > 0 && outside == 0, "j=%d delta=%d which=%d: ggml sees %d inside, %d outside", j,
                          delta, which, inside, outside);
                    bad = (size_t) -1;
                    CHECK(!one_scale(w.data(), w.size(), &bad) && bad == at, "missed: block %zu j=%d delta=%d %s", at,
                          j, delta, which ? "min" : "scale");
                    w[at] = saved;
                    ++cases;
                }
            }
        }
    }
    CHECK(one_scale(w.data(), w.size()), "restored weight refused");
    std::printf("one-scale check: %zu broken-sub-block cases (sub-block 7 included), all found\n", cases);
}

static void check_specials() {
    const int                M = 16, K = 512;
    const std::vector<float> x = make_activations(M, K, 3);
    const activations        a = quantize(x.data(), M, K);

    int zero = 0, clamped = 0, full = 0;
    for (int k = 0; k < K; ++k) {
        zero += a.q[k] == 0;
        clamped += std::fabs(x[K + k] / a.sa[1]) > 127.5f && std::abs((int) a.q[K + k]) == 127;
        full += a.q[(size_t) (M - 1) * K + k] == 127;
    }
    CHECK(zero == K && a.sa[0] == SCALE_MIN && a.sum[0] == 0.f, "all-zero row: %d zeros, sa %a", zero, a.sa[0]);
    CHECK(clamped > 0, "no value of row 1 needed the clamp");
    CHECK(full == K, "row M-1 is not all 127 (%d)", full);

    const std::vector<block_q4_K> w   = make_weights(K, 16, 5);
    const block_q4_K &            top = w[2 * (K / QK) + K / QK - 1];
    int                           dot = 0;
    for (int c = 0; c < 4; ++c) {
        for (int l = 0; l < 32; ++l) {
            dot += 127 * (top.qs[32 * c + l] & 0xF) + 127 * (top.qs[32 * c + l] >> 4);
        }
    }
    CHECK(dot == 256 * 127 * 15, "the saturating block gives %d", dot);
    std::printf("special data: zero row, clamp (%d values), largest block dot %d\n", clamped, dot);
}

// The integer form equals ggml's dequantised weight times the dequantised activations (sa q): only the float sums
// round. Against the F32 activations it differs by the activation rounding.
static void check_reference() {
    const int                     M = 16, K = 6656, N = 64;
    const std::vector<block_q4_K> w = make_weights(K, N, 7);
    const std::vector<float>      x = make_activations(M, K, 9);
    const activations             a = quantize(x.data(), M, K);
    std::vector<int>              all(N);
    for (int i = 0; i < N; ++i) {
        all[i] = i;
    }
    std::vector<float> y((size_t) M * N);
    ref_product(w.data(), a, 1, all, y.data());

    std::vector<float> xq((size_t) M * K);
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < K; ++k) {
            xq[(size_t) r * K + k] = a.sa[r] * (float) a.q[(size_t) r * K + k];
        }
    }
    std::vector<double> exact((size_t) M * N), f32((size_t) M * N);
    float_product(w.data(), xq.data(), M, K, all, exact.data());
    float_product(w.data(), x.data(), M, K, all, f32.data());

    const error_size form = relative_error(y.data(), exact.data(), M, N);
    CHECK(form.worst < 2e-5, "integer form against ggml dequantised x (sa q): %g", form.worst);

    // Rows 0 (zero) and 1 (clamped on purpose) are left out of the size of the rounding error.
    const error_size rounding = relative_error(y.data() + 2 * N, f32.data() + 2 * N, M - 2, N);
    CHECK(rounding.worst < 0.05, "activation rounding error %g", rounding.worst);
    std::printf("integer form vs ggml dequantised, same rounded activations: worst row %.2e\n", form.worst);
    std::printf("integer form vs ggml dequantised, F32 activations:          mean %.2e, worst row %.2e\n",
                rounding.mean, rounding.worst);
}

static void check_tile_program() {
    struct shape {
        int K, N;
    };

    const shape shapes[] = {
        { 256,  16 },
        { 512,  32 },
        { 1280, 48 },
        { 4096, 32 },
        { 6656, 48 }
    };
    const int rows[] = { 1, 2, 7, 8, 9, 16, 17, 24, 25, 32, 33, 40, 48, 56, 63, 64 };
    size_t    runs = 0, values = 0;
    for (const shape & s : shapes) {
        const int                     KB = s.K / QK;
        const std::vector<block_q4_K> w  = make_weights(s.K, s.N, 100 + (uint32_t) s.K);
        std::vector<int>              all(s.N);
        for (int i = 0; i < s.N; ++i) {
            all[i] = i;
        }
        for (int M : rows) {
            const std::vector<float> x = make_activations(M, s.K, 200 + (uint32_t) M);
            const activations        a = quantize(x.data(), M, s.K);
            for (int parts : { 1, 2, 3, std::min(KB, 16) }) {
                if (parts > KB) {
                    continue;
                }
                std::vector<float> got((size_t) M * s.N, NAN), ref((size_t) M * s.N);
                host_product(w.data(), a, s.N, parts, got.data());
                ref_product(w.data(), a, parts, all, ref.data());
                const compare c = compare_bits(got.data(), s.N, ref.data(), M, all);
                CHECK(c.differing == 0, "K=%d N=%d M=%d parts=%d: %zu of %zu differ (max %u ulp)", s.K, s.N, M, parts,
                      c.differing, c.values, c.max_ulp);
                ++runs;
                values += c.values;
            }
        }
    }
    std::printf("tile program (host Ops) vs reference: %zu products, %zu values compared bit for bit\n", runs, values);

    // The comparison sees a change of one weight nibble.
    const int                K = 1280, N = 48, M = 9;
    std::vector<block_q4_K>  w = make_weights(K, N, 4);
    const std::vector<float> x = make_activations(M, K, 4);
    const activations        a = quantize(x.data(), M, K);
    std::vector<int>         all(N);
    for (int i = 0; i < N; ++i) {
        all[i] = i;
    }
    std::vector<float> got((size_t) M * N), ref((size_t) M * N);
    ref_product(w.data(), a, 1, all, ref.data());
    w[(size_t) 37 * (K / QK) + 3].qs[77] ^= 0x10;
    host_product(w.data(), a, N, 1, got.data());
    const compare c = compare_bits(got.data(), N, ref.data(), M, all);
    CHECK(c.differing > 0 && c.differing <= (size_t) M, "control: one nibble changed, %zu values differ", c.differing);
    std::printf("control: one changed nibble gives %zu differing values (rows: %d)\n", c.differing, M);
}

static int check_gguf(const char * path) {
    struct ggml_context *  meta   = nullptr;
    const gguf_init_params params = { true, &meta };
    gguf_context *         g      = gguf_init_from_file(path, params);
    if (!g) {
        std::printf("cannot read %s\n", path);
        return 2;
    }
    const int   fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        std::printf("cannot open %s\n", path);
        return 2;
    }
    void * map = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        std::printf("cannot map %s\n", path);
        return 2;
    }
    size_t tensors = 0, refused = 0, blocks = 0, bad_blocks = 0, other = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char *        name = gguf_get_tensor_name(g, i);
        const ggml_tensor * t    = ggml_get_tensor(meta, name);
        if (t->type != GGML_TYPE_Q4_K) {
            ++other;
            continue;
        }
        const size_t n = ggml_nbytes(t) / sizeof(block_q4_K);
        const auto * x = reinterpret_cast<const block_q4_K *>(static_cast<const char *>(map) + gguf_get_data_offset(g) +
                                                              gguf_get_tensor_offset(g, i));
        const size_t chunk = 1 << 16;
        std::vector<size_t> count((n + chunk - 1) / chunk, 0);
        parallel_for(count.size(), [&](size_t c) {
            for (size_t b = c * chunk; b < std::min(n, (c + 1) * chunk); ++b) {
                count[c] += !one_scale(x + b, 1);
            }
        });
        size_t here = 0;
        for (size_t c : count) {
            here += c;
        }
        ++tensors;
        blocks += n;
        bad_blocks += here;
        if (here) {
            if (++refused <= 5) {
                std::printf("  %s: %zu of %zu blocks have more than one scale or min\n", name, here, n);
            }
        }
    }
    std::printf("%s: %zu Q4_K tensors, %zu blocks; %zu tensors refused, %zu blocks fail (%zu tensors of other types)\n",
                path, tensors, blocks, refused, bad_blocks, other);
    gguf_free(g);
    ggml_free(meta);
    munmap(map, st.st_size);
    close(fd);
    return tensors == 0 ? 2 : refused ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--gguf") {
        return check_gguf(argv[2]);
    }
    check_fp16_round();
    check_one_scale();
    check_specials();
    check_reference();
    check_tile_program();
    std::printf("%s: %d failures\n", failures ? "FAILED" : "PASS", failures);
    return failures ? 1 : 0;
}
