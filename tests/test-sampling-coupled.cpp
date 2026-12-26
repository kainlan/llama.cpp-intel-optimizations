// The draw of --spec-draft-sampling coupled: the Gumbel-max rule over the candidates that the sampler chain leaves. It
// has the distribution of the chain, and its noise is independent between output positions, seeds, tokens and draw
// attempts. No model, no GPU.
//
// Each histogram is compared with the expected one by Pearson's chi-square test at a significance of 1e-6. The seeds
// are fixed, so the test cannot flake: a correct generator passes it for all but about one choice of seeds in a
// million, and the two controls, which draw from another distribution and reuse the noise of a position, miss the
// bound by thousands.

#include "common.h"
#include "sampling.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            n_failed++;                                          \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
        }                                                        \
    } while (0)

static const int N_DRAWS = 200000;

// the value a chi-square variable with df degrees of freedom exceeds with probability 1e-6 (Wilson and Hilferty)
static double chi2_bound(int df) {
    const double z = 4.753424;
    const double a = 2.0 / (9.0 * df);
    return df * std::pow(1.0 - a + z * std::sqrt(a), 3.0);
}

static double chi2(const std::vector<int> & counts, const std::vector<double> & expected, int n) {
    double res = 0.0;
    for (size_t i = 0; i < counts.size(); ++i) {
        const double e = n * expected[i];
        res += (counts[i] - e) * (counts[i] - e) / e;
    }
    return res;
}

// the answers of Random123's kat_vectors for philox4x32 with 10 rounds
static void test_philox() {
    const struct {
        std::array<uint32_t, 4> ctr;
        std::array<uint32_t, 2> key;
        std::array<uint32_t, 4> want;
    } cases[] = {
        // clang-format off
        { { 0, 0, 0, 0 }, { 0, 0 }, { 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8 } },
        { { 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff }, { 0xffffffff, 0xffffffff },
          { 0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd } },
        { { 0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344 }, { 0xa4093822, 0x299f31d0 },
          { 0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1 } },
        // clang-format on
    };

    for (const auto & c : cases) {
        const auto got = common_philox4x32(c.ctr, c.key);
        CHECK(got == c.want, "philox: %08x %08x %08x %08x, want %08x %08x %08x %08x", got[0], got[1], got[2], got[3],
              c.want[0], c.want[1], c.want[2], c.want[3]);
    }
}

// u never reaches 0 or 1, so the noise is finite whatever the generator gives, and it is a standard Gumbel
static void test_gumbel() {
    const double lo = common_gumbel_from_bits(0);
    const double hi = common_gumbel_from_bits(~(uint64_t) 0);
    CHECK(std::isfinite(lo) && std::isfinite(hi) && lo < -3.0 && hi > 30.0, "extremes: %g and %g", lo, hi);

    double sum  = 0.0;
    double sum2 = 0.0;
    for (int i = 0; i < N_DRAWS; ++i) {
        const double g = common_sampler_gumbel(7, i / 16, i % 16, 0);
        sum += g;
        sum2 += g * g;
    }
    const double mean = sum / N_DRAWS;
    const double var  = sum2 / N_DRAWS - mean * mean;
    // Euler's constant and pi^2/6, at least five standard errors wide
    CHECK(std::fabs(mean - 0.577216) < 0.0144, "mean %f", mean);
    CHECK(std::fabs(var - 1.644934) < 0.06, "variance %f", var);
}

// a candidate array as the chain of a request leaves it, after top-k, top-p, min-p and temperature; p is filled
struct distribution {
    std::vector<llama_token_data> cand;
    std::vector<double>           p;

    llama_token_data_array array() { return { cand.data(), cand.size(), -1, false }; }

    // index of the candidate that the noise of one draw picks
    size_t pick(uint32_t seed, int32_t pos, uint32_t attempt = 0) {
        llama_token_data_array arr = array();
        common_sampler_gumbel_max(&arr, seed, pos, attempt);
        return arr.selected < 0 ? 0 : (size_t) arr.selected;
    }
};

static distribution make_distribution(float scale) {
    const llama_token ids[]    = { 3, 17, 4, 99, 12, 7, 250, 31, 8, 65 };
    const float       logits[] = { 2.0f, 1.6f, 1.3f, 0.9f, 0.5f, 0.0f, -0.5f, -1.0f, -2.0f, -3.0f };

    std::vector<llama_token_data> data;
    for (int i = 0; i < 10; ++i) {
        data.push_back({ ids[i], scale * logits[i], 0.0f });
    }
    llama_token_data_array arr = { data.data(), data.size(), -1, false };

    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(6));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(1));
    llama_sampler_apply(chain, &arr);
    llama_sampler_free(chain);

    distribution res;
    res.cand.assign(arr.data, arr.data + arr.size);
    for (const auto & c : res.cand) {
        res.p.push_back(c.p);
    }
    return res;
}

static void check_marginal(const char * what, const std::vector<int> & counts, const std::vector<double> & p) {
    const int    df    = (int) p.size() - 1;
    const double value = chi2(counts, p, N_DRAWS);
    CHECK(value < chi2_bound(df), "%s: chi2 %.1f, bound %.1f at %d degrees of freedom", what, value, chi2_bound(df),
          df);
    fprintf(stderr, "%-40s chi2 %8.1f (bound %.1f)\n", what, value, chi2_bound(df));
}

static void test_distribution() {
    distribution d = make_distribution(1.0f);
    // the chain has to leave more than one candidate, and fewer than it was given
    CHECK(d.cand.size() >= 3 && d.cand.size() < 10, "%zu candidates", d.cand.size());

    const size_t     n = d.cand.size();
    std::vector<int> by_pos(n), by_seed(n), by_attempt(n);
    for (int i = 0; i < N_DRAWS; ++i) {
        by_pos[d.pick(42, i)]++;
        by_seed[d.pick((uint32_t) i, 3)]++;
        by_attempt[d.pick(42, i, 1)]++;
    }
    check_marginal("positions of one seed", by_pos, d.p);
    check_marginal("seeds at one position", by_seed, d.p);
    check_marginal("the second draw of a position", by_attempt, d.p);
}

// the joint histogram of two draws against p x p, returns chi2
static double joint(distribution & d, const char * what, int kind) {
    const size_t        n = d.cand.size();
    std::vector<int>    counts(n * n);
    std::vector<double> expected(n * n);
    for (size_t a = 0; a < n; ++a) {
        for (size_t b = 0; b < n; ++b) {
            expected[a * n + b] = d.p[a] * d.p[b];
        }
    }
    for (int i = 0; i < N_DRAWS; ++i) {
        size_t a = 0;
        size_t b = 0;
        // clang-format off
        switch (kind) {
            case 0: a = d.pick(42, 2 * i);          b = d.pick(42, 2 * i + 1);       break;
            case 1: a = d.pick((uint32_t) (2 * i), 0); b = d.pick((uint32_t) (2 * i + 1), 0); break;
            case 2: a = d.pick(42, i);              b = d.pick(42, i, 1);            break;
            case 3: a = d.pick(42, i);              b = d.pick(43, i);               break;
            // the control: both draws read the noise of one position
            default: a = d.pick(42, (2 * i) / 2);   b = d.pick(42, (2 * i + 1) / 2); break;
        }
        // clang-format on
        counts[a * n + b]++;
    }
    const double value = chi2(counts, expected, N_DRAWS);
    fprintf(stderr, "%-40s chi2 %8.1f (bound %.1f)\n", what, value, chi2_bound((int) (n * n) - 1));
    return value;
}

static void test_independence() {
    distribution d  = make_distribution(1.0f);
    const int    df = (int) (d.cand.size() * d.cand.size()) - 1;

    CHECK(joint(d, "consecutive positions", 0) < chi2_bound(df), "consecutive positions share noise");
    CHECK(joint(d, "consecutive seeds", 1) < chi2_bound(df), "consecutive seeds share noise");
    CHECK(joint(d, "the two draws of a position", 2) < chi2_bound(df), "the two draws of a position share noise");
    CHECK(joint(d, "two seeds, position by position", 3) < chi2_bound(df), "two seeds share noise");
    CHECK(joint(d, "control: noise reused", 4) > 10 * chi2_bound(df), "the test does not see reused noise");
}

// the control of the distribution test: picks by the drafter's distribution are not picks from the target's
static void test_control_other_distribution() {
    distribution target  = make_distribution(1.0f);
    distribution drafter = make_distribution(1.0f);
    for (auto & c : drafter.cand) {
        c.logit *= 2.0f;  // an overconfident drafter
    }
    std::vector<int> counts(target.cand.size());
    for (int i = 0; i < N_DRAWS; ++i) {
        counts[drafter.pick(42, i)]++;
    }
    const int    df    = (int) target.p.size() - 1;
    const double value = chi2(counts, target.p, N_DRAWS);
    fprintf(stderr, "%-40s chi2 %8.1f (bound %.1f)\n", "control: the drafter's distribution", value, chi2_bound(df));
    CHECK(value > 10 * chi2_bound(df), "the test does not see the drafter's distribution");
}

int main() {
    test_philox();
    test_gumbel();
    test_distribution();
    test_independence();
    test_control_other_distribution();

    fprintf(stderr, "%s\n", n_failed ? "FAILED" : "OK");
    return n_failed ? 1 : 0;
}
