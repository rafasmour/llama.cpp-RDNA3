#include "sampling.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include "../src/llama-ext.h"

#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <vector>

// Tests the two host round trips of the speculative loop that LLAMA_SPEC_NO_SINGLE_SYNC and LLAMA_SPEC_DEVICE_VERIFY change:
//  - the readers of the decode outputs wait for the backend once per batch, and read the same values either way
//  - a greedy request verified with a backend argmax accepts the same tokens as the host sampler

struct run_result {
    std::vector<llama_token> host;        // host greedy sampling of every output row
    std::vector<llama_token> dev;         // the same rows with the backend greedy sampler
    std::vector<llama_token> accept_host; // common_sampler_sample_and_accept_n with a draft that is right for a few rows
    std::vector<llama_token> accept_dev;
    std::vector<float>       logits;      // the logits of the host run, all rows
    uint64_t n_sync         = 0;
    uint64_t n_sync_skipped = 0;
};

static const int N_ROWS = 6;

static bool decode_rows(llama_context * ctx, const llama_tokens & toks) {
    llama_memory_clear(llama_get_memory(ctx), true);

    common_batch batch(ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.add(toks[i], (llama_pos) i, 0, true);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static common_params_sampling greedy_params() {
    common_params_sampling s;
    s.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TEMPERATURE };
    s.temp     = 0.0f;
    return s;
}

static int run(common_params & params, run_result & res) {
    params.sampling.backend_sampling = false;
    params.n_outputs_max_per_seq     = N_ROWS;

    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to initialize the model and context\n");
        return 1;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    const llama_tokens toks = { 1, 2, 3, 1, 2, 3 };
    GGML_ASSERT((int) toks.size() == N_ROWS);

    uint64_t n0 = 0, s0 = 0;
    llama_get_sync_stats(ctx, &n0, &s0, nullptr);

    // host sampler
    {
        if (!decode_rows(ctx, toks)) {
            LOG_ERR("decode failed\n");
            return 1;
        }

        common_params_sampling sp = greedy_params();
        common_sampler_ptr smpl(common_sampler_init(model, sp));
        if (!common_sampler_is_greedy(smpl.get(), model)) {
            LOG_ERR("a greedy request is not detected as greedy\n");
            return 1;
        }

        for (int i = 0; i < N_ROWS; ++i) {
            res.host.push_back(common_sampler_sample(smpl.get(), ctx, i));
            const float * l = llama_get_logits_ith(ctx, i);
            res.logits.insert(res.logits.end(), l, l + n_vocab);
        }

        // a draft that matches the first 3 rows
        llama_tokens draft(res.host.begin(), res.host.begin() + 3);
        draft.push_back((res.host[3] + 1) % n_vocab);
        draft.push_back(0);
        std::vector<int> idxs = { 0, 1, 2, 3, 4, 5 };
        res.accept_host = common_sampler_sample_and_accept_n(smpl.get(), ctx, idxs, draft);
    }

    uint64_t n1 = 0, s1 = 0;
    llama_get_sync_stats(ctx, &n1, &s1, nullptr);
    res.n_sync         = n1 - n0;
    res.n_sync_skipped = s1 - s0;

    // backend greedy sampler
    {
        llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
        if (!llama_set_sampler(ctx, 0, chain.get())) {
            LOG_ERR("the backend greedy sampler was not accepted\n");
            return 1;
        }

        if (!decode_rows(ctx, toks)) {
            LOG_ERR("decode with the backend sampler failed\n");
            return 1;
        }

        common_params_sampling sp = greedy_params();
        common_sampler_ptr smpl(common_sampler_init(model, sp));
        common_sampler_set_backend_greedy(smpl.get(), true);

        for (int i = 0; i < N_ROWS; ++i) {
            if (llama_get_sampled_token_ith(ctx, i) == LLAMA_TOKEN_NULL) {
                LOG_ERR("row %d has no backend token\n", i);
                return 1;
            }
            res.dev.push_back(common_sampler_sample(smpl.get(), ctx, i));
        }

        llama_tokens draft(res.host.begin(), res.host.begin() + 3);
        draft.push_back((res.host[3] + 1) % n_vocab);
        draft.push_back(0);
        std::vector<int> idxs = { 0, 1, 2, 3, 4, 5 };
        res.accept_dev = common_sampler_sample_and_accept_n(smpl.get(), ctx, idxs, draft);

        llama_set_sampler(ctx, 0, nullptr);
    }

    return 0;
}

static int test_is_greedy(common_params & params) {
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    if (!model) {
        return 1;
    }

    auto check = [&](const char * name, common_params_sampling sp, bool expect) {
        common_sampler_ptr smpl(common_sampler_init(model, sp));
        const bool got = common_sampler_is_greedy(smpl.get(), model);
        if (got != expect) {
            LOG_ERR("%s: common_sampler_is_greedy = %d, expected %d\n", name, (int) got, (int) expect);
            return false;
        }
        return true;
    };

    bool ok = true;

    // the default chain at temperature 0
    {
        common_params_sampling sp;
        sp.temp = 0.0f;
        ok = check("default chain, temp 0", sp, true) && ok;
        sp.temp = 0.8f;
        ok = check("default chain, temp 0.8", sp, false) && ok;
    }
    {
        common_params_sampling sp;
        sp.temp = 0.0f;
        sp.penalty_repeat = 1.1f;
        ok = check("repeat penalty", sp, false) && ok;
    }
    {
        common_params_sampling sp;
        sp.temp = 0.0f;
        sp.n_probs = 5;
        ok = check("n_probs", sp, false) && ok;
    }
    {
        common_params_sampling sp;
        sp.temp = 0.0f;
        sp.logit_bias.push_back({ 1, -10.0f });
        ok = check("logit bias", sp, false) && ok;
    }
    {
        common_params_sampling sp;
        sp.temp = 0.0f;
        sp.mirostat = 2;
        ok = check("mirostat", sp, false) && ok;
    }
    {
        common_params_sampling sp;
        sp.temp = 0.0f;
        sp.xtc_probability = 0.5f;
        ok = check("xtc", sp, false) && ok;
    }

    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();

    int rc = 0;

    rc |= test_is_greedy(params);

    run_result a, b;

    unsetenv("LLAMA_SPEC_NO_SINGLE_SYNC");
    rc |= run(params, a);

    setenv("LLAMA_SPEC_NO_SINGLE_SYNC", "1", 1);
    rc |= run(params, b);
    unsetenv("LLAMA_SPEC_NO_SINGLE_SYNC");

    if (rc == 0) {
        if (a.host != a.dev) {
            LOG_ERR("the backend greedy sampler picked other tokens than the host sampler\n");
            rc = 1;
        }
        if (a.accept_host != a.accept_dev) {
            LOG_ERR("the backend greedy sampler accepted other tokens than the host sampler\n");
            rc = 1;
        }
        // 3 right draft tokens, then the first wrong one is replaced by the target token
        if (a.accept_host.size() != 4) {
            LOG_ERR("unexpected accept length %zu\n", a.accept_host.size());
            rc = 1;
        }
        if (a.host != b.host || a.dev != b.dev || a.accept_host != b.accept_host || a.accept_dev != b.accept_dev) {
            LOG_ERR("the tokens depend on LLAMA_SPEC_NO_SINGLE_SYNC\n");
            rc = 1;
        }
        if (a.logits.size() != b.logits.size() || std::memcmp(a.logits.data(), b.logits.data(), a.logits.size()*sizeof(float)) != 0) {
            LOG_ERR("the logits depend on LLAMA_SPEC_NO_SINGLE_SYNC\n");
            rc = 1;
        }
        LOG("single sync: %" PRIu64 " waits, %" PRIu64 " reads skipped; per read: %" PRIu64 " waits, %" PRIu64 " reads skipped\n",
                a.n_sync, a.n_sync_skipped, b.n_sync, b.n_sync_skipped);
        if (a.n_sync > 2 || a.n_sync_skipped == 0) {
            LOG_ERR("the readers of one batch waited %" PRIu64 " times, %" PRIu64 " reads were skipped\n", a.n_sync, a.n_sync_skipped);
            rc = 1;
        }
        if (b.n_sync_skipped != 0 || b.n_sync <= a.n_sync) {
            LOG_ERR("LLAMA_SPEC_NO_SINGLE_SYNC=1 did not restore a wait per read\n");
            rc = 1;
        }
    }

    LOG(rc == 0 ? "\nAll tests passed.\n" : "\nSome tests failed.\n");

    llama_backend_free();
    return rc;
}
