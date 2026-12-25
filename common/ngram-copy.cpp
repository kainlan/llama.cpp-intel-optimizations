#include "ngram-copy.h"

#include <algorithm>

// longest match behind a source that is still compared, longer ones count as equal
static constexpr int32_t NGRAM_COPY_MATCH_MAX = 32;

static uint64_t ngram_copy_hash(const llama_token * gram) {
    uint64_t res = 0xcbf29ce484222325ULL;
    for (int32_t i = 0; i < common_ngram_copy::N_GRAM; i++) {
        res = (res ^ (uint32_t) gram[i]) * 0x100000001b3ULL;
    }
    return res;
}

void common_ngram_copy::begin() {
    end_streak();
    n_wait    = 0;
    n_pending = 0;
}

void common_ngram_copy::end_streak() {
    in_streak = false;
    n_len     = 0;
    pos_next  = -1;
}

void common_ngram_copy::push(llama_token token) {
    const int32_t pos = (int32_t) tokens.size();

    if (pos >= N_GRAM) {
        entry & e = index[ngram_copy_hash(tokens.data() + pos - N_GRAM)];

        e.pos[e.next] = pos;
        e.next        = (e.next + 1) % entry::N_POS;
        e.n           = std::min<int32_t>(e.n + 1, entry::N_POS);
    }

    tokens.push_back(token);
}

// index what is new in the history; a history that lost or changed tokens is indexed from the start,
// so no position of the index ever points at a token that is gone
void common_ngram_copy::sync(const llama_tokens & prompt, llama_token sampled) {
    const size_t n_old = tokens.size();

    const bool extends = n_old <= prompt.size() + 1 &&
                         std::equal(tokens.begin(), tokens.begin() + std::min(n_old, prompt.size()), prompt.begin()) &&
                         (n_old <= prompt.size() || tokens.back() == sampled);

    if (!extends) {
        tokens.clear();
        index.clear();
        end_streak();
        n_rebuild++;
    }

    if (tokens.empty()) {
        tokens.reserve(prompt.size() + 1);
        index.reserve(prompt.size() + 1);
    }

    while (tokens.size() < prompt.size()) {
        push(prompt[tokens.size()]);
    }
    if (tokens.size() == prompt.size()) {
        push(sampled);
    }
}

// the position with the longest match behind it that still has n_span tokens after it, -1 if none has
// the match the streak asks for. Equal matches: where the last copy would go on, else the newest
int32_t common_ngram_copy::find_source(int32_t n_span) const {
    const int32_t n_tokens = (int32_t) tokens.size();
    if (n_tokens <= N_GRAM) {
        return -1;
    }

    int32_t best_pos = -1;
    int32_t best_len = (in_streak ? N_GRAM : std::max(N_GRAM, config.n_match_cold)) - 1;

    const auto consider = [&](int32_t pos) {
        if (pos < N_GRAM || n_tokens - pos < n_span) {
            return;
        }

        int32_t len = 0;
        while (len < NGRAM_COPY_MATCH_MAX && len < pos && tokens[pos - 1 - len] == tokens[n_tokens - 1 - len]) {
            len++;
        }

        const bool newer = len == best_len && best_pos >= 0 && best_pos != pos_next && pos > best_pos;
        if (len > best_len || newer) {
            best_pos = pos;
            best_len = len;
        }
    };

    if (pos_next >= 0 && pos_next < n_tokens) {
        consider(pos_next);
    }

    const auto it = index.find(ngram_copy_hash(tokens.data() + n_tokens - N_GRAM));
    if (it != index.end()) {
        for (int32_t i = 0; i < it->second.n; i++) {
            consider(it->second.pos[i]);
        }
    }

    return best_pos;
}

llama_tokens common_ngram_copy::draft(const llama_tokens & prompt, llama_token sampled, int32_t n_room) {
    sync(prompt, sampled);

    // a draft without a verdict was never verified
    n_pending = 0;

    if (n_wait > 0) {
        n_wait--;
        end_streak();
        return {};
    }

    const int32_t n_max = std::min(n_room, config.n_max);
    if (n_max <= 0) {
        return {};
    }

    if (n_len == 0) {
        n_len = config.n_first;
    }

    const int32_t n_span = std::min(config.n_min, n_max);
    const int32_t pos    = find_source(n_span);
    if (pos < 0) {
        end_streak();
        return {};
    }

    n_pending   = std::min({ n_len, n_max, (int32_t) tokens.size() - pos });
    pos_pending = pos;

    return llama_tokens(tokens.begin() + pos, tokens.begin() + pos + n_pending);
}

int32_t common_ngram_copy_fit(int32_t n_max, uint32_t n_ubatch, uint32_t n_seq) {
    const int64_t n_fit = (int64_t) (n_ubatch / std::max(n_seq, 1u)) - 1;
    return (int32_t) std::max<int64_t>(0, std::min<int64_t>(n_max, n_fit));
}

// n_accepted counts the tokens of the copy that the target took. It is one high after a checkpoint
// replay (a target that cannot take a long draft back): the replayed draft carries the target's own
// token, so a copy with all but one token taken reads as full (llama.cpp-4jzv)
void common_ngram_copy::accept(int32_t n_accepted) {
    if (n_pending == 0) {
        return;
    }

    const bool full = n_accepted >= n_pending;
    n_pending       = 0;

    if (!full && n_accepted < config.n_accept_min) {
        end_streak();
        n_wait = config.n_cooldown;
        return;
    }

    in_streak = true;
    // the target's own token follows the accepted ones into the history: the copy goes on one past it
    pos_next  = pos_pending + n_accepted + 1;
    n_len     = full ? std::min(2 * n_len + 1, config.n_max) : config.n_first;
}
