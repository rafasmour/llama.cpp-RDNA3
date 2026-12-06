// A backend may fuse GET_ROWS (key cache) -> RESHAPE -> LIGHTNING_INDEXER into one kernel that reads the row indices
// while it writes the scores. The row indices are no source of the indexer node, so a graph allocator can free them after
// the GET_ROWS and give their memory to the scores (in ggml_backend_sched: the device copy of an input, an op-NONE tensor).
// test-backend-ops allocates every tensor apart, so this test places the tensors by hand with the scores over the indices.
// The result must match the unfused graph. Runs on the best device, not part of ctest.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

struct alias_case {
    const char * name;
    int64_t n_pool;     // pooled keys gathered (the indexer's n_kv)
    int64_t nb;         // tokens
    int64_t head;       // first cell of the cache view
    bool    alias;      // place the scores over the row indices
    int64_t shift_out;  // with alias: the scores start this many int32 after the row indices
    int64_t shift_rows; // with alias: the row indices start this many int32 after the scores
};

static size_t pad_to(size_t x, size_t a) {
    return (x + a - 1) / a * a;
}

static bool run_case(ggml_backend_t backend, const alias_case & c) {
    const int64_t n_embd  = 128;
    const int64_t n_head  = 4;
    const int64_t n_cells = c.n_pool + c.n_pool/4 + 1;

    ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    // cache rows: raw key | pooled key, the view is the pooled half of the cells [head, head + n_cells)
    ggml_tensor * cache  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2*n_embd, c.head + n_cells + 7);
    ggml_tensor * pooled = ggml_view_2d(ctx, cache, n_embd, n_cells, cache->nb[1], c.head*cache->nb[1] + ggml_row_size(GGML_TYPE_F16, n_embd));
    ggml_tensor * rows   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_pool);
    ggml_tensor * gr     = ggml_get_rows(ctx, pooled, rows);
    ggml_tensor * k      = ggml_reshape_3d(ctx, gr, n_embd, 1, c.n_pool);
    ggml_tensor * q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd, n_head, c.nb, 1);
    ggml_tensor * w      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_head, c.nb, 1, 1);
    ggml_tensor * m      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_pool, c.nb, 1, 1);
    ggml_tensor * out    = ggml_lightning_indexer(ctx, q, k, w, m);
    ggml_set_output(out);

    if (!ggml_backend_supports_op(backend, out) || !ggml_backend_supports_op(backend, gr)) {
        printf("%-28s: not supported, skipped\n", c.name);
        ggml_free(ctx);
        return true;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    // one buffer, the tensors at offsets chosen here
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t align = ggml_backend_buft_get_alignment(buft);

    const size_t sz_rows = ggml_nbytes(rows);
    const size_t sz_out  = ggml_nbytes(out);
    size_t sz_shared;
    size_t off_rows_rel = 0;
    size_t off_out_rel  = 0;
    if (c.alias) {
        off_out_rel  = c.shift_out*sizeof(int32_t);
        off_rows_rel = c.shift_rows*sizeof(int32_t);
        sz_shared    = std::max(off_out_rel + sz_out, off_rows_rel + sz_rows);
    } else {
        off_out_rel  = 0;
        off_rows_rel = pad_to(sz_out, align);
        sz_shared    = off_rows_rel + sz_rows;
    }

    size_t off = 0;
    const size_t off_cache  = off; off += pad_to(ggml_nbytes(cache), align);
    const size_t off_q      = off; off += pad_to(ggml_nbytes(q), align);
    const size_t off_w      = off; off += pad_to(ggml_nbytes(w), align);
    const size_t off_m      = off; off += pad_to(ggml_nbytes(m), align);
    const size_t off_gr     = off; off += pad_to(ggml_nbytes(gr), align);
    const size_t off_shared = off; off += pad_to(sz_shared, align);

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, off);
    if (!buf) {
        fprintf(stderr, "%s: failed to allocate %zu bytes\n", c.name, off);
        ggml_free(ctx);
        return false;
    }
    char * base = (char *) ggml_backend_buffer_get_base(buf);
    ggml_backend_tensor_alloc(buf, cache, base + off_cache);
    ggml_backend_tensor_alloc(buf, q,     base + off_q);
    ggml_backend_tensor_alloc(buf, w,     base + off_w);
    ggml_backend_tensor_alloc(buf, m,     base + off_m);
    ggml_backend_tensor_alloc(buf, gr,    base + off_gr);
    ggml_backend_tensor_alloc(buf, out,   base + off_shared + off_out_rel);
    ggml_backend_tensor_alloc(buf, rows,  base + off_shared + off_rows_rel);
    ggml_backend_view_init(pooled);
    ggml_backend_view_init(k);

    std::mt19937 rng(4321 + (uint32_t) (c.n_pool*7 + c.nb));
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<ggml_fp16_t> cache_data(ggml_nelements(cache));
    for (auto & x : cache_data) {
        x = ggml_fp32_to_fp16(dist(rng));
    }
    std::vector<float> q_data(ggml_nelements(q));
    for (auto & x : q_data) {
        x = dist(rng);
    }
    std::vector<float> w_data(ggml_nelements(w));
    for (auto & x : w_data) {
        x = 0.25f + 0.1f*std::fabs(dist(rng));
    }
    // a few masked pools, the rest visible
    std::vector<ggml_fp16_t> m_data(ggml_nelements(m));
    for (size_t i = 0; i < m_data.size(); i++) {
        m_data[i] = ggml_fp32_to_fp16(i % 13 == 5 ? -INFINITY : 0.0f);
    }
    // distinct cells of the view in random order
    std::vector<int32_t> cells(n_cells);
    std::iota(cells.begin(), cells.end(), 0);
    std::shuffle(cells.begin(), cells.end(), rng);
    cells.resize(c.n_pool);

    ggml_backend_tensor_set(cache, cache_data.data(), 0, ggml_nbytes(cache));
    ggml_backend_tensor_set(q,     q_data.data(),     0, ggml_nbytes(q));
    ggml_backend_tensor_set(w,     w_data.data(),     0, ggml_nbytes(w));
    ggml_backend_tensor_set(m,     m_data.data(),     0, ggml_nbytes(m));
    // with alias the scores are written over the rows, so the rows go in last
    if (c.alias) {
        std::vector<float> junk(ggml_nelements(out), 0.0f);
        ggml_backend_tensor_set(out, junk.data(), 0, ggml_nbytes(out));
    }
    ggml_backend_tensor_set(rows, cells.data(), 0, ggml_nbytes(rows));

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph compute failed (%d)\n", c.name, (int) st);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

    // reference on the host: sum over the heads of w * relu(q . k) + mask
    double max_err = 0.0;
    int64_t n_bad = 0;
    for (int64_t t = 0; t < c.nb; t++) {
        for (int64_t i = 0; i < c.n_pool; i++) {
            const ggml_fp16_t * krow = cache_data.data() + (c.head + cells[i])*2*n_embd + n_embd;
            double s = 0.0;
            for (int64_t h = 0; h < n_head; h++) {
                const float * qh = q_data.data() + (t*n_head + h)*n_embd;
                double dot = 0.0;
                for (int64_t e = 0; e < n_embd; e++) {
                    dot += (double) qh[e] * ggml_fp16_to_fp32(krow[e]);
                }
                s += w_data[t*n_head + h] * std::max(dot, 0.0);
            }
            const float mv  = ggml_fp16_to_fp32(m_data[t*c.n_pool + i]);
            const float got = res[t*c.n_pool + i];
            if (std::isinf(mv)) {
                if (!(std::isinf(got) && got < 0)) {
                    n_bad++;
                }
                continue;
            }
            const double err = std::fabs(got - s) / (std::fabs(s) + 1e-2);
            max_err = std::max(max_err, std::isfinite(err) ? err : 1e30);
            if (!(err < 1e-3)) {
                n_bad++;
            }
        }
    }

    const bool ok = n_bad == 0;
    printf("%-28s: n_pool=%6d nb=%d head=%d %s: %s (max rel err %.2e, %lld bad)\n", c.name, (int) c.n_pool, (int) c.nb,
        (int) c.head, c.alias ? "scores over the row indices" : "apart                      ", ok ? "OK" : "FAIL", max_err,
        (long long) n_bad);
    fflush(stdout);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);

    // the fusion is opt-in on the CUDA/HIP backend, this test is about the fused path
    setenv("GGML_CUDA_LI_GATHER_FUSION", "1", 1);
    unsetenv("GGML_CUDA_NO_LI_GATHER_FUSION");

    ggml_backend_load_all();

    ggml_backend_t backend = ggml_backend_init_best();
    if (!backend) {
        fprintf(stderr, "no backend\n");
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        printf("no GPU device: skipped\n");
        ggml_backend_free(backend);
        return 0;
    }
    printf("device: %s\n", ggml_backend_dev_description(dev));

    // the layouts a best-fit allocator can make when the freed row indices merge with a neighbouring free block:
    // - the scores of token 0 exactly over the row indices: the blocks of token 1 read the indices after token 0 wrote
    // - the scores start before the row indices: block x writes the indices of block x + 40 before it read them
    // - the scores start after the row indices
    const alias_case cases[] = {
        { "apart (control)",           5627, 1, 3001, false,    0,    0 },
        { "apart (control)",           5627, 2, 3001, false,    0,    0 },
        { "apart (control)",          24577, 41,   0, false,    0,    0 },
        { "token 0 over the indices",  5627, 2, 3001, true,     0,    0 },
        { "token 0 over the indices", 24577, 2,    0, true,     0,    0 },
        { "scores before the indices",24577, 1, 3001, true,     0, 2560 },
        { "scores after the indices", 24577, 1, 3001, true,    64,    0 },
        { "prompt tail over indices",  5627, 41, 3001, true,    0,    0 },
    };

    int n_fail = 0;
    for (const alias_case & c : cases) {
        if (!run_case(backend, c)) {
            n_fail++;
        }
    }

    ggml_backend_free(backend);

    printf("%s\n", n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}
