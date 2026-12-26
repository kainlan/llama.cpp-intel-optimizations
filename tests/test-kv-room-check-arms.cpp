// llama.cpp-1yvn: a rejected draft leaves no trace in a model whose decode steps run in the decode room (llama_kv_room)
//
// One text is decoded several times, each time by an arm with a context of its own. Every arm but one checks drafts:
// batches of 2 to 4 tokens whose first rows are the text and whose other rows are wrong tokens that it takes back.
// The kept rows' logits and the state at the end are compared byte for byte with those of the arm `reference`.
//
//   first             the reference's work, before anything is warm: differences are reported only
//   reference
//   repeat            the same work again. If it differs, the device does not repeat itself and the test says nothing
//   other wrong       other wrong tokens in the rejected rows
//   moves             the whole room goes to the host and back before every step, so also right after a rejection
//   never drafted     one token at a time. The rows of a batch can change the values of its other rows, so only the
//                     positions and the cells must be equal, and the differences of the bytes are reported
//   no recurrent      control: the recurrent state is not rolled back. Must differ
//   lost cell         control: the copy back to the host leaves out one cell of one layer. Must differ
//
// Without arguments it runs a tiny model on the CPU. With `-m MODEL` and the options of llama-speculative-simple it
// loads that model as the example would, which is GPU work, and fails if the context has no room. There `-n ROUNDS` asks
// for more rounds than the default. Each arm also reports the loss of its rows, that is how well they predict the text,
// and how many top choices it shares with the reference: `never drafted` is the arm to read them on.

#include "../src/llama-context.h"
#include "../src/llama-io.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-recurrent.h"
#include "arg.h"
#include "common.h"
#include "llama-cpp.h"
#include "speculative.h"
#include "test-tiny-model.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr int32_t MAX_ROWS = llama_kv_room_steps::MAX_ROWS;
static constexpr int     N_ROUNDS = 40;  // unless -n gives another count
static constexpr int32_t N_PROMPT = 48;

static int n_failed = 0;

#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            n_failed++;                                                       \
            fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                     \
            fprintf(stderr, "\n");                                            \
        }                                                                     \
    } while (0)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// The room's log lines, on their way to the callback that was set before.
struct room_log {
    ggml_log_callback next      = nullptr;
    void *            next_data = nullptr;
    std::string       text;

    room_log() {
        llama_log_get(&next, &next_data);
        llama_log_set(
            [](ggml_log_level level, const char * line, void * user_data) {
                auto * self = static_cast<room_log *>(user_data);
                if (strstr(line, "llama_kv_room")) {
                    self->text += line;
                }
                self->next(level, line, self->next_data);
            },
            this);
    }

    ~room_log() { llama_log_set(next, next_data); }

    int count(const char * what) const {
        int n = 0;
        for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) {
            n++;
        }
        return n;
    }
};

// What a memory saves, with the bytes of the tensors apart from the positions, cells and shapes.
struct state_record : llama_io_write_i {
    struct part {
        std::string          name;
        size_t               offset;
        std::vector<uint8_t> bytes;
    };

    std::vector<uint8_t> meta;
    std::vector<part>    parts;
    size_t               n_written = 0;

    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        meta.insert(meta.end(), bytes, bytes + size);
        n_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        part p = { tensor->name, offset, std::vector<uint8_t>(size) };
        ggml_backend_tensor_get(tensor, p.bytes.data(), offset, size);
        parts.push_back(std::move(p));
        n_written += size;
    }

    size_t n_bytes() override { return n_written; }
};

struct arm {
    const char * name;
    int          wrong          = 0;  // picks the wrong tokens
    bool         drafts         = true;
    bool         moves          = false;
    bool         skip_recurrent = false;
    bool         lose_cell      = false;

    // results
    bool               ok = false;
    std::vector<float>       logits;      // of the kept rows, in the order of the text
    std::vector<llama_token> best;        // the top choice of each of them
    double                   loss = 0.0;  // of all of them together, in nats
    state_record             state;
};

struct subject {
    llama_model *            model = nullptr;
    llama_context_params     cparams;
    bool                     tiny     = false;
    int                      n_rounds = N_ROUNDS;
    std::vector<llama_token> text;

    llama_token token(int32_t pos) const { return text[pos % text.size()]; }

    llama_context_ptr open() const {
        llama_context_ptr ctx(llama_init_from_model(model, cparams));
        auto *            mem = ctx ? dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get())) : nullptr;
        if (mem != nullptr && tiny && mem->room_create(ggml_backend_cpu_buffer_type(), 256)) {
            mem->get_room()->set_copy([](const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size) {
                std::vector<uint8_t> tmp(size);
                ggml_backend_tensor_get(src, tmp.data(), offset, size);
                ggml_backend_tensor_set(dst, tmp.data(), offset, size);
                return true;
            });
        }
        return ctx;
    }
};

// Decodes tokens from position pos on; all: the logits of every row, else of the last one.
static bool decode(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos, bool all) {
    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
    for (size_t t = 0; t < tokens.size(); ++t) {
        batch.token[t]     = tokens[t];
        batch.pos[t]       = pos + t;
        batch.n_seq_id[t]  = 1;
        batch.seq_id[t][0] = 0;
        batch.logits[t]    = all || t + 1 == tokens.size();
    }
    batch.n_tokens = tokens.size();
    const int ret  = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return ret == 0;
}

static bool run_arm(const subject & s, arm & a) {
    room_log log;

    set_env("GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY", a.moves ? "1" : nullptr);
    llama_context_ptr ctx = s.open();
    set_env("GGML_SYCL_KV_DECODE_ROOM_MOVE_EVERY", nullptr);

    auto * mem = ctx ? dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx.get())) : nullptr;
    if (mem == nullptr || mem->get_room() == nullptr) {
        CHECK(false, "%s: %s", a.name, mem == nullptr ? "no context with a hybrid memory" : "the context has no room");
        return false;
    }
    llama_kv_room * room    = mem->get_room();
    const int32_t   n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(s.model));

    llama_pos pos = 0;

    // A batch of n_tokens whose first n_keep rows are the text, and the rollback of the others.
    const auto step = [&](int32_t n_tokens, int32_t n_keep) {
        std::vector<llama_token> tokens;
        for (int32_t t = 0; t < n_tokens; ++t) {
            tokens.push_back(t < n_keep ? s.token(pos + t) : s.token(pos + t + 7 + 6 * a.wrong));
        }
        if (!decode(ctx.get(), tokens, pos, /* all */ true)) {
            CHECK(false, "%s: position %d: decode failed", a.name, pos);
            return false;
        }
        for (int32_t t = 0; t < n_keep; ++t) {
            const float * row = llama_get_logits_ith(ctx.get(), t);
            a.logits.insert(a.logits.end(), row, row + n_vocab);

            const float * best = std::max_element(row, row + n_vocab);
            double        sum  = 0.0;
            for (const float * x = row; x < row + n_vocab; ++x) {
                sum += std::exp((double) *x - *best);
            }
            a.best.push_back(best - row);
            a.loss += std::log(sum) + *best - row[s.token(pos + t + 1)];
        }
        pos += n_keep;
        if (n_keep == n_tokens) {
            return true;
        }
        bool removed;
        if (a.skip_recurrent) {
            // what llama_memory_hybrid_idx::seq_rm() does, without the recurrent state
            removed = mem->get_mem_attn()->seq_rm(0, pos, -1);
            if (mem->get_mem_idx() != nullptr) {
                removed = mem->get_mem_idx()->seq_rm(0, pos, -1) && removed;
            }
        } else {
            removed = llama_memory_seq_rm(mem, 0, pos, -1);
        }
        CHECK(removed, "%s: position %d: not rolled back", a.name, pos);
        return removed;
    };

    std::vector<llama_token> prompt;
    for (int32_t t = 0; t < N_PROMPT; ++t) {
        prompt.push_back(s.token(t));
    }
    if (!decode(ctx.get(), prompt, 0, /* all */ false)) {
        CHECK(false, "%s: the prompt failed", a.name);
        return false;
    }
    pos = N_PROMPT;

    // all row counts and all counts of kept rows take turns, with a one-token step after every second check
    uint32_t n_by_rows[MAX_ROWS] = {};
    int32_t  n_tokens            = 2;
    int32_t  n_keep              = 1;
    for (int i = 1; i <= s.n_rounds; ++i) {
        if (a.drafts) {
            n_by_rows[n_tokens - 1]++;
            if (!step(n_tokens, n_keep)) {
                return false;
            }
        } else {
            for (int32_t t = 0; t < n_keep; ++t) {
                n_by_rows[0]++;
                if (!step(1, 1)) {
                    return false;
                }
            }
        }
        if (i % 2 == 0) {
            n_by_rows[0]++;
            if (!step(1, 1)) {
                return false;
            }
        }
        if (++n_keep > n_tokens) {
            n_keep   = 1;
            n_tokens = n_tokens == MAX_ROWS ? 2 : n_tokens + 1;
        }
    }

    // The recurrent state keeps the inputs of the last batch, rejected rows included, and saves them. A batch of the
    // most rows, all kept, writes over every one of them.
    n_by_rows[MAX_ROWS - 1]++;
    if (!step(MAX_ROWS, MAX_ROWS)) {
        return false;
    }

    // the steps ran in the room, or the comparison is about something else
    const llama_kv_room_steps & in_room = room->get_steps(LLAMA_KV_FORM_ROOM);
    for (int32_t r = 0; r < MAX_ROWS; ++r) {
        CHECK(in_room.n_by_rows[r] == n_by_rows[r], "%s: %u of %u steps of %d rows ran in the room", a.name,
              in_room.n_by_rows[r], n_by_rows[r], r + 1);
    }
    CHECK(log.count("llama_kv_room: move in") == 1, "%s: %d moves in", a.name, log.count("llama_kv_room: move in"));
    CHECK(log.count("llama_kv_room: reserve again") == 0, "%s: the stay reserved its graph again", a.name);

    llama_synchronize(ctx.get());
    if (a.lose_cell) {
        CHECK(room->sync(), "%s: the room did not finish", a.name);
        bool lost = false;
        room->set_copy([&lost](const ggml_tensor * src, ggml_tensor * dst, size_t offset, size_t size) {
            // cells of the prompt go back as well, as the padding of the pooled keys, but with the values they had
            if (!lost && strstr(src->name, "_room_") && offset >= N_PROMPT * dst->nb[1]) {
                lost = true;
                size -= dst->nb[1];  // the last cell of the run
            }
            std::vector<uint8_t> tmp(size);
            if (size > 0) {
                ggml_backend_tensor_get(src, tmp.data(), offset, size);
                ggml_backend_tensor_set(dst, tmp.data(), offset, size);
            }
            return true;
        });
        mem->state_write(a.state);
        CHECK(lost, "%s: nothing was copied back", a.name);
    } else {
        mem->state_write(a.state);
    }

    ctx.reset();
    if (a.moves) {
        const size_t at = log.text.find("forced moves done: ");
        const int    n  = at == std::string::npos ? 0 : atoi(log.text.c_str() + at + strlen("forced moves done: "));
        CHECK(n >= s.n_rounds, "%s: %d forced moves", a.name, n);
    }

    a.ok = true;
    return true;
}

struct difference {
    size_t      n_rows  = 0;  // kept rows with other logits
    size_t      n_all   = 0;
    double      max     = 0.0;
    size_t      n_parts = 0;  // runs of a state tensor with other bytes
    bool        meta    = false;
    std::string names;        // the first few of those tensors
};

static difference compare(const arm & a, const arm & ref, size_t n_vocab) {
    difference d;
    d.n_all = ref.logits.size() / n_vocab;
    GGML_ASSERT(a.logits.size() == ref.logits.size());
    for (size_t r = 0; r < d.n_all; ++r) {
        const float * x = a.logits.data() + r * n_vocab;
        const float * y = ref.logits.data() + r * n_vocab;
        if (memcmp(x, y, n_vocab * sizeof(float)) != 0) {
            d.n_rows++;
            for (size_t t = 0; t < n_vocab; ++t) {
                d.max = std::max(d.max, (double) std::fabs(x[t] - y[t]));
            }
        }
    }

    d.meta = a.state.meta != ref.state.meta || a.state.parts.size() != ref.state.parts.size();
    for (size_t i = 0; !d.meta && i < ref.state.parts.size(); ++i) {
        const state_record::part & x = a.state.parts[i];
        const state_record::part & y = ref.state.parts[i];
        if (x.name != y.name || x.offset != y.offset || x.bytes.size() != y.bytes.size()) {
            d.meta = true;
        } else if (x.bytes != y.bytes) {
            if (d.n_parts++ < 4) {
                d.names += " " + x.name;
            }
        }
    }

    printf("arm %-14s logits: %zu of %zu rows differ, max %g; state: %s, %zu of %zu tensors differ%s\n", a.name,
           d.n_rows, d.n_all, d.max, d.meta ? "other positions or cells" : "same positions and cells", d.n_parts,
           ref.state.parts.size(), d.names.c_str());
    size_t n_best = 0;
    for (size_t r = 0; r < d.n_all; ++r) {
        n_best += a.best[r] == ref.best[r];
    }
    printf("arm %-14s loss: %.4f nats a row, the reference %.4f; top choices: %zu of %zu the same\n", a.name,
           a.loss / d.n_all, ref.loss / d.n_all, n_best, d.n_all);
    fflush(stdout);
    return d;
}

static void run_arms(const subject & s) {
    const size_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(s.model));

    arm first;
    first.name = "first";
    arm ref;
    ref.name = "reference";
    if (!run_arm(s, first) || !run_arm(s, ref)) {
        return;
    }
    CHECK(!ref.logits.empty() && !ref.state.parts.empty(), "the reference recorded nothing");
    compare(first, ref, n_vocab);

    arm repeat;
    repeat.name = "repeat";
    arm other;
    other.name  = "other wrong";
    other.wrong = 1;
    arm moves;
    moves.name  = "moves";
    moves.moves = true;
    for (arm * a : { &repeat, &other, &moves }) {
        if (run_arm(s, *a)) {
            const difference d = compare(*a, ref, n_vocab);
            CHECK(d.n_rows == 0 && d.n_parts == 0 && !d.meta, "%s: differs from the reference", a->name);
        }
        *a = {};  // frees its logits
    }

    arm never;
    never.name   = "never drafted";
    never.drafts = false;
    if (run_arm(s, never)) {
        CHECK(!compare(never, ref, n_vocab).meta, "never drafted: the drafts left other positions or cells");
    }

    arm no_recurrent;
    no_recurrent.name           = "no recurrent";
    no_recurrent.skip_recurrent = true;
    if (run_arm(s, no_recurrent)) {
        CHECK(compare(no_recurrent, ref, n_vocab).n_rows > 0, "a rollback left out does not show in the logits");
    }

    arm lost;
    lost.name      = "lost cell";
    lost.lose_cell = true;
    if (run_arm(s, lost)) {
        const difference d = compare(lost, ref, n_vocab);
        CHECK(d.n_rows == 0 && d.n_parts == 1, "one cell left out shows in %zu tensors and %zu rows", d.n_parts,
              d.n_rows);
    }
}

static void run_tiny() {
    llama_backend_init();

    gguf_context_ptr gguf = get_gguf_ctx(LLM_ARCH_QWEN4EXP, moe_mandatory(LLM_ARCH_QWEN4EXP));

    llama_model_params        mp            = llama_model_default_params();
    static ggml_backend_dev_t no_devices[1] = { nullptr };
    mp.progress_callback                    = silent_model_load_progress;
    mp.devices                              = no_devices;
    mp.n_gpu_layers                         = 0;
    mp.load_mode                            = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts                      = false;

    tensor_data_params tp = { 1234, 0.1f };
    llama_model_ptr    model(llama_model_init_from_user(gguf.get(), set_tensor_data, &tp, mp));
    CHECK(model != nullptr, "the model did not build");
    if (!model) {
        return;
    }

    subject s;
    s.model                   = model.get();
    s.tiny                    = true;
    s.cparams                 = llama_context_default_params();
    s.cparams.n_ctx           = 512;
    s.cparams.n_batch         = 64;
    s.cparams.n_ubatch        = 64;
    s.cparams.n_rs_seq        = MAX_ROWS - 1;
    s.cparams.n_threads       = 1;
    s.cparams.n_threads_batch = 1;
    s.cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (int32_t t = 1; t < n_vocab; ++t) {
        s.text.push_back(t);
    }

    run_arms(s);
}

static void run_model(int argc, char ** argv) {
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        CHECK(false, "bad arguments");
        return;
    }
    CHECK(params.speculative.need_n_rs_seq() >= (uint32_t) MAX_ROWS - 1,
          "a check batch of %d rows needs --spec-type draft-mtp --spec-draft-n-max %d", MAX_ROWS, MAX_ROWS - 1);
    if (n_failed > 0) {
        return;
    }

    // the load and the contexts of llama-speculative-simple, without its draft context
    const auto limits                   = common_speculative_get_output_limits(params.n_batch, params.n_parallel,
                                                                               common_speculative_n_max(&params.speculative));
    params.n_outputs_max                = limits.total;
    params.n_outputs_max_per_seq        = limits.per_seq;
    params.speculative.draft.ctx_paired = true;

    llama_backend_init();
    llama_numa_init(params.numa);

    common_init_result_ptr init = common_init_from_params(params, /* model_only */ true);

    subject s;
    s.model = init ? init->model() : nullptr;
    if (s.model == nullptr) {
        CHECK(false, "the model did not load");
        return;
    }
    s.cparams = common_context_params_to_llama(params);
    if (params.n_predict > 0) {
        s.n_rounds = params.n_predict;
    }
    s.text    = common_tokenize(llama_model_get_vocab(s.model), params.prompt, true, true);
    CHECK(s.text.size() >= 64, "a prompt of %zu tokens: name a text of 64 or more with -f", s.text.size());
    if (n_failed > 0) {
        return;
    }

    run_arms(s);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    if (argc > 1) {
        run_model(argc, argv);
    } else {
        run_tiny();
    }

    printf("test-kv-room-check-arms: %s\n", n_failed == 0 ? "passed" : "FAILED");
    return n_failed == 0 ? 0 : 1;
}
