// Host-only: copy lookup drafting (--spec-type ngram-copy) on plain token lists, and how the
// n-gram types combine in common_speculative. Nothing here loads a model or opens a device.

#include "ngram-copy.h"
#include "speculative.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

static int n_failed = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            fprintf(stderr, "%s:%d: check failed: %s\n", __func__, __LINE__, #cond); \
            n_failed++;                                                              \
        }                                                                            \
    } while (0)

// n tokens that occur nowhere else: first, first + 1, ...
static llama_tokens range(llama_token first, int n) {
    llama_tokens res;
    for (int i = 0; i < n; i++) {
        res.push_back(first + i);
    }
    return res;
}

static llama_tokens slice(const llama_tokens & src, int beg, int n) {
    return llama_tokens(src.begin() + beg, src.begin() + beg + n);
}

static void append(llama_tokens & dst, const llama_tokens & src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

// the server's view of a generation: the committed tokens and the sampled one that is not yet in them
struct session {
    common_ngram_copy copy;
    llama_tokens      prompt;
    llama_token       sampled = 0;

    explicit session(const common_ngram_copy_config & config = {}) : copy(config) {}

    // tokens the model produced on its own, the last of them is the sampled one
    void say(const llama_tokens & tokens) {
        prompt.push_back(sampled);
        append(prompt, tokens);
        sampled = prompt.back();
        prompt.pop_back();
    }

    void start(const llama_tokens & tokens) {
        prompt  = tokens;
        sampled = prompt.back();
        prompt.pop_back();
    }

    llama_tokens draft(int32_t n_room = 1000) { return copy.draft(prompt, sampled, n_room); }

    // the target takes the first n_accepted tokens of the draft and then samples next
    void verify(const llama_tokens & draft, int n_accepted, llama_token next) {
        copy.accept(n_accepted);
        prompt.push_back(sampled);
        append(prompt, slice(draft, 0, std::min(n_accepted, (int) draft.size())));
        sampled = next;
    }
};

// a prompt that holds a file of distinct tokens, then the model starts to quote it at position 10
static const llama_tokens file = range(1000, 500);

static session quoting(int n_matched, const common_ngram_copy_config & config = {}) {
    session      s(config);
    llama_tokens start = file;
    append(start, { 1, 2, 3 });
    append(start, slice(file, 10, n_matched));
    s.start(start);
    return s;
}

static void test_cold_match() {
    session s = quoting(7);
    CHECK(s.draft().empty());  // 7 tokens are not enough outside a streak

    s = quoting(8);
    CHECK(s.draft() == slice(file, 18, 15));
}

static void test_no_match() {
    session s;
    s.start(range(5000, 300));
    CHECK(s.draft().empty());

    s.start({ 1, 2 });
    CHECK(s.draft().empty());
}

static void test_room() {
    session s = quoting(8);
    CHECK(s.draft(10) == slice(file, 18, 10));

    s = quoting(8);
    CHECK(s.draft(3) == slice(file, 18, 3));  // less room than the shortest copy: take the room

    s = quoting(8);
    CHECK(s.draft(0).empty());

    common_ngram_copy_config small;
    small.n_max = 8;
    s           = quoting(8, small);
    CHECK(s.draft() == slice(file, 18, 8));
}

static void test_ramp() {
    session s = quoting(8);

    int pos = 18;
    for (const int n : { 15, 31, 63, 63 }) {
        const llama_tokens draft = s.draft();
        CHECK(draft == slice(file, pos, n));
        if ((int) draft.size() != n) {
            return;
        }
        pos += n;
        s.verify(draft, n, file[pos]);
        pos += 1;
    }
    CHECK(s.copy.n_rebuild == 0);
}

// a partly accepted copy: the streak goes on with the shorter match, the length starts over
static void test_streak() {
    session      s;
    // a second region that follows the same three file tokens with another continuation
    llama_tokens other = slice(file, 41, 3);
    other.push_back(9999);
    append(other, range(7000, 100));

    llama_tokens start = other;
    append(start, file);
    append(start, { 1, 2, 3 });
    append(start, slice(file, 10, 8));
    s.start(start);

    llama_tokens draft = s.draft();
    CHECK(draft == slice(file, 18, 15));
    s.verify(draft, 15, file[33]);
    draft = s.draft();
    CHECK(draft == slice(file, 34, 31));
    if (draft.size() < 10) {
        return;
    }
    // 10 of 31: the model leaves the file after file[43] for the other region, 4 tokens match there
    s.verify(draft, 10, 9999);
    CHECK(s.draft() == range(7000, 15));
}

static void test_streak_ends() {
    // without a streak 4 matching tokens are not enough
    session      s;
    llama_tokens start = file;
    append(start, { 1, 2, 3 });
    append(start, slice(file, 100, 4));
    s.start(start);
    CHECK(s.draft().empty());

    // within one they are
    s                  = quoting(8);
    llama_tokens draft = s.draft();
    s.verify(draft, (int) draft.size(), 1);
    s.say(slice(file, 100, 4));
    CHECK(s.draft() == slice(file, 104, 31));

    // a round without a copy ends it
    s     = quoting(8);
    draft = s.draft();
    s.verify(draft, (int) draft.size(), 1);
    CHECK(s.draft().empty());
    s.say(slice(file, 100, 4));
    CHECK(s.draft().empty());

    // and so does a new request
    s     = quoting(8);
    draft = s.draft();
    s.verify(draft, (int) draft.size(), 1);
    s.copy.begin();
    s.say(slice(file, 100, 4));
    CHECK(s.draft().empty());
}

static void test_cooldown() {
    session      s     = quoting(8);
    llama_tokens draft = s.draft();
    CHECK(draft.size() == 15);
    s.verify(draft, 4, 1);

    // two rounds for the other drafter, whatever the history says
    for (int i = 0; i < 2; i++) {
        s.say(slice(file, 200, 20));
        CHECK(s.draft().empty());
    }
    s.say(slice(file, 300, 20));
    CHECK(s.draft() == slice(file, 320, 15));

    // five accepted tokens are not a bad round
    s     = quoting(8);
    draft = s.draft();
    s.verify(draft, 5, 1);
    s.say(slice(file, 200, 20));
    CHECK(s.draft() == slice(file, 220, 15));

    // nor is a short copy that was taken in full
    s     = quoting(8);
    draft = s.draft(3);
    s.verify(draft, 3, 1);
    s.say(slice(file, 200, 20));
    CHECK(s.draft().size() == 31);
}

static void test_removed_tokens() {
    // context shift: the file leaves the history
    session s = quoting(8);
    CHECK(!s.draft().empty());

    llama_tokens start = range(5000, 300);
    append(start, slice(file, 10, 8));
    s.start(start);
    CHECK(s.draft().empty());
    CHECK(s.copy.n_rebuild == 1);

    // a checkpoint restore or a new prompt that shares a prefix: shorter history
    s = quoting(8);
    CHECK(!s.draft().empty());
    s.start(slice(file, 0, 100));
    CHECK(s.draft().empty());
    CHECK(s.copy.n_rebuild == 1);

    // the same length with one token changed
    s = quoting(8);
    CHECK(!s.draft().empty());
    s.prompt[20]       = 4;
    llama_tokens draft = s.draft();
    CHECK(s.copy.n_rebuild == 1);
    CHECK(draft.size() == 15 && draft[2] == 4);

    // only the sampled token changed, as after a rollback
    s = quoting(8);
    CHECK(!s.draft().empty());
    s.sampled = 4;
    CHECK(s.draft().empty());
    CHECK(s.copy.n_rebuild == 1);

    // a repeated call on the same history is not a change
    s     = quoting(8);
    draft = s.draft();
    CHECK(s.draft() == draft);
    CHECK(s.copy.n_rebuild == 0);
}

static void test_repeated_ngrams() {
    const llama_tokens key   = range(10, 4);
    const llama_tokens long_ = range(100, 8);  // what precedes the first occurrence

    // three occurrences of the key, the oldest one has the longest match behind it
    llama_tokens start = long_;
    append(start, key);
    append(start, range(200, 20));
    append(start, key);
    append(start, range(300, 20));
    append(start, key);
    append(start, range(400, 20));
    append(start, long_);
    append(start, key);

    session s;
    s.start(start);
    CHECK(s.draft() == range(200, 15));

    // equal matches: the newest one
    start = key;
    append(start, range(200, 20));
    append(start, { 1 });
    append(start, key);
    append(start, range(300, 20));
    append(start, { 2, 3, 4, 5, 6, 7, 8, 9 });
    append(start, key);

    common_ngram_copy_config config;
    config.n_match_cold = 4;
    s                   = session(config);
    s.start(start);
    CHECK(s.draft() == range(300, 15));

    // many occurrences: only the newest few are kept
    start.clear();
    for (int i = 0; i < 10; i++) {
        append(start, key);
        append(start, range(1000 + 100 * i, 20));
    }
    append(start, key);
    s = session(config);
    s.start(start);
    CHECK(s.draft() == range(1900, 15));
}

// the copy goes on where it was, though newer places match as well
static void test_continuation() {
    const llama_tokens key = range(10, 4);

    llama_tokens source = range(100, 30);
    append(source, key);
    append(source, range(200, 40));

    llama_tokens start = source;
    for (int i = 0; i < 6; i++) {
        append(start, { 1, 2, 3, 4, 5, 6, 7, 8 });
        append(start, key);
        append(start, range(1000 + 100 * i, 10));
    }
    append(start, slice(source, 7, 8));

    session s;
    s.start(start);
    llama_tokens draft = s.draft();
    CHECK(draft == slice(source, 15, 15));
    if (draft.size() != 15) {
        return;
    }
    // the last four accepted tokens are the key, which the six newer places have too
    s.verify(draft, 15, source[30]);
    draft = s.draft();
    CHECK(draft.size() == 31 && draft[0] == source[31]);
}

static void test_match_at_the_end() {
    // the source of the copy is the end of the history: the copy stops there
    llama_tokens start = range(50, 8);
    append(start, range(50, 8));
    session s;
    s.start(start);
    CHECK(s.draft() == range(50, 8));

    // a run of one token: every source is too close to the end for a copy
    s = session();
    s.start(llama_tokens(40, 7));
    CHECK(s.draft().empty());

    // the newest source is too close to the end, an older one is not
    start = range(50, 8);
    append(start, range(70, 20));
    append(start, range(50, 8));
    append(start, range(50, 8));
    s = session();
    s.start(start);
    const llama_tokens draft = s.draft();
    CHECK(draft.size() == 8 && draft == range(50, 8));
}

static void test_cost() {
    session      s;
    llama_tokens history = range(0, 100000);
    s.start(history);

    const auto t0 = std::chrono::steady_clock::now();
    s.draft();
    const auto t1       = std::chrono::steady_clock::now();
    const int  n_rounds = 1000;
    for (int i = 0; i < n_rounds; i++) {
        s.say({ 200000 + i });
        s.draft();
    }
    const auto t2 = std::chrono::steady_clock::now();

    CHECK(s.copy.n_rebuild == 0);
    printf("100000 tokens: index built in %.1f ms, then %.1f us per round\n",
           std::chrono::duration<double, std::milli>(t1 - t0).count(),
           std::chrono::duration<double, std::micro>(t2 - t1).count() / n_rounds);
}

//
// through common_speculative, as the server drives it
//

static llama_tokens spec_draft(common_speculative * spec,
                               const llama_tokens & prompt,
                               llama_token          sampled,
                               int32_t              n_room) {
    llama_tokens result;
    common_speculative_get_draft_params(spec, 0) = {
        /* .drafting = */ true,
        /* .n_max    = */ n_room,
        /* .pos0     = */ (llama_pos) prompt.size(),
        /* .id_last  = */ sampled,
        /* .prompt   = */ &prompt,
        /* .result   = */ &result,
        /* .result_q = */ nullptr,
        /* .temp     = */ 0.0f,
        /* .seed     = */ 0,
    };
    common_speculative_draft(spec);
    return result;
}

// what the combination does with the n-gram types that were there before the copy lookup
static void test_combine_priority() {
    common_params_speculative params;
    // listed last to first: the order of the list does not set the priority
    params.types               = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    params.draft.n_max         = 7;
    params.ngram_simple.size_n = 3;
    params.ngram_simple.size_m = 12;
    params.ngram_mod.n_match   = 16;
    params.ngram_mod.n_min     = 0;
    params.ngram_mod.n_max     = 32;

    llama_tokens prompt = range(100, 40);
    append(prompt, slice(prompt, 0, 20));
    const llama_token sampled = prompt[20];

    // the same history, both types at once and then the second one alone
    const auto first_draft = [&](const common_params_speculative & p) {
        common_params_speculative copy = p;
        common_speculative_ptr    spec(common_speculative_init(copy, 1));
        CHECK(spec != nullptr);
        if (spec == nullptr) {
            return llama_tokens();
        }
        common_speculative_begin(spec.get(), 0, prompt);
        const llama_tokens draft = spec_draft(spec.get(), prompt, sampled, 1000);
        common_speculative_accept(spec.get(), 0, (uint16_t) draft.size());
        return draft;
    };

    // ngram-simple drafts first and its draft is not cut to the draft model's n_max
    CHECK(first_draft(params) == slice(prompt, 21, 12));

    common_params_speculative mod_only = params;
    mod_only.types                     = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
    const llama_tokens from_mod        = first_draft(mod_only);
    CHECK(from_mod.size() > 12);

    // a round the first type has nothing for goes to the next one
    params.ngram_simple.size_m = 100;
    CHECK(first_draft(params) == from_mod);
}

static void test_combine_copy() {
    common_params_speculative params;
    params.types            = { COMMON_SPECULATIVE_TYPE_NGRAM_COPY };
    params.draft.n_max      = 7;
    params.ngram_copy.n_max = 40;

    CHECK(common_speculative_n_max(&params) == 40);
    CHECK(common_speculative_type_from_name("ngram-copy") == COMMON_SPECULATIVE_TYPE_NGRAM_COPY);
    CHECK(common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_NGRAM_COPY) == "ngram-copy");

    common_speculative_ptr spec(common_speculative_init(params, 1));
    CHECK(spec != nullptr);
    if (spec == nullptr) {
        return;
    }
    CHECK(common_speculative_n_max(spec.get()) == 40);

    session s = quoting(8);
    common_speculative_begin(spec.get(), 0, s.prompt);

    int pos = 18;
    for (const int n : { 15, 31, 40 }) {
        const llama_tokens draft = spec_draft(spec.get(), s.prompt, s.sampled, 1000);
        CHECK(draft == slice(file, pos, n));
        if ((int) draft.size() != n) {
            return;
        }
        common_speculative_accept(spec.get(), 0, (uint16_t) n);
        s.prompt.push_back(s.sampled);
        append(s.prompt, draft);
        pos += n;
        s.sampled = file[pos];
        pos += 1;
    }
    common_speculative_print_stats(spec.get());
}

int main() {
    common_init();

    test_cold_match();
    test_no_match();
    test_room();
    test_ramp();
    test_streak();
    test_streak_ends();
    test_cooldown();
    test_removed_tokens();
    test_repeated_ngrams();
    test_continuation();
    test_match_at_the_end();
    test_cost();
    test_combine_priority();
    test_combine_copy();

    if (n_failed > 0) {
        fprintf(stderr, "%d checks failed\n", n_failed);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
