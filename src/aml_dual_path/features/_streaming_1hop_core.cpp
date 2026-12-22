#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {

constexpr int64_t W_SEC[4] = {3600, 21600, 86400, 604800};

// Build O(N) counting-sort CSR grouping of edge indices 0..n-1 by node_ids[i].
// Preserves chronological edge index order (i ascending) inside every node's slice.
void build_node_csr(
    int64_t n,
    int32_t num_nodes,
    const int32_t* node_ids,
    std::vector<int64_t>& indptr,
    std::vector<int32_t>& order
) {
    indptr.assign(static_cast<size_t>(num_nodes) + 1, 0);
    for (int64_t i = 0; i < n; ++i) {
        indptr[static_cast<size_t>(node_ids[i]) + 1] += 1;
    }
    for (int32_t u = 0; u < num_nodes; ++u) {
        indptr[static_cast<size_t>(u) + 1] += indptr[static_cast<size_t>(u)];
    }
    std::vector<int64_t> cursor(indptr.begin(), indptr.end());
    order.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        int32_t u = node_ids[i];
        order[static_cast<size_t>(cursor[static_cast<size_t>(u)]++)] = static_cast<int32_t>(i);
    }
}

} // namespace

extern "C" void compute_1hop_causal_core(
    int64_t n,
    int32_t num_nodes,
    const int64_t* ts,
    const int32_t* src,
    const int32_t* dst,
    const double* amt_recv,
    const double* amt_paid,
    float* out // shape [n, 47] matching STREAMING_1HOP_FEATURE_COLS
) {
    constexpr int64_t F = 47;
    if (n <= 0) return;

    std::vector<int64_t> src_indptr;
    std::vector<int32_t> src_order;
    build_node_csr(n, num_nodes, src, src_indptr, src_order);

    // Pass 1: Sender outgoing multi-window state (1 node at a time, L1-cache sequential!)
    {
        std::unordered_map<int32_t, int32_t> uniq[4];
        for (int32_t u = 0; u < num_nodes; ++u) {
            const int64_t beg = src_indptr[static_cast<size_t>(u)];
            const int64_t end = src_indptr[static_cast<size_t>(u) + 1];
            if (beg == end) continue;

            int64_t head[4] = {beg, beg, beg, beg};
            double amt_sum[4] = {0.0, 0.0, 0.0, 0.0};
            for (int w = 0; w < 4; ++w) uniq[w].clear();
            int64_t last_ts = -1;

            for (int64_t p = beg; p < end; ++p) {
                const int32_t idx = src_order[static_cast<size_t>(p)];
                const int64_t t = ts[idx];
                const int32_t v = dst[idx];
                const double ap = amt_paid[idx];
                float* row = out + static_cast<int64_t>(idx) * F;

                row[32] = (last_ts >= 0) ? static_cast<float>(t - last_ts) : -1.0f;

                for (int w = 0; w < 4; ++w) {
                    const int64_t min_ts = t - W_SEC[w];
                    while (head[w] < p) {
                        const int32_t old_idx = src_order[static_cast<size_t>(head[w])];
                        if (ts[old_idx] >= min_ts) break;
                        amt_sum[w] -= amt_paid[old_idx];
                        if (amt_sum[w] < 0.0 && amt_sum[w] > -1e-6) amt_sum[w] = 0.0;
                        auto it = uniq[w].find(dst[old_idx]);
                        if (it != uniq[w].end()) {
                            if (--(it->second) <= 0) uniq[w].erase(it);
                        }
                        ++head[w];
                    }
                    const int64_t cnt = p - head[w];
                    const double s = (cnt > 0) ? amt_sum[w] : 0.0;
                    row[w * 8 + 0] = static_cast<float>(cnt);
                    row[w * 8 + 1] = static_cast<float>(s);
                    row[w * 8 + 2] = static_cast<float>(uniq[w].size());
                    row[w * 8 + 3] = (cnt > 0)
                        ? static_cast<float>(ap / ((s / static_cast<double>(cnt)) + 1e-6))
                        : 1.0f;
                    amt_sum[w] += ap;
                    uniq[w][v] += 1;
                }
                last_ts = t;
            }
        }
    }

    std::vector<int64_t> dst_indptr;
    std::vector<int32_t> dst_order;
    build_node_csr(n, num_nodes, dst, dst_indptr, dst_order);

    // Pass 2: Receiver incoming multi-window state (1 node at a time, L1-cache sequential!)
    {
        std::unordered_map<int32_t, int32_t> uniq[4];
        for (int32_t v = 0; v < num_nodes; ++v) {
            const int64_t beg = dst_indptr[static_cast<size_t>(v)];
            const int64_t end = dst_indptr[static_cast<size_t>(v) + 1];
            if (beg == end) continue;

            int64_t head[4] = {beg, beg, beg, beg};
            double amt_sum[4] = {0.0, 0.0, 0.0, 0.0};
            for (int w = 0; w < 4; ++w) uniq[w].clear();
            int64_t last_ts = -1;

            for (int64_t p = beg; p < end; ++p) {
                const int32_t idx = dst_order[static_cast<size_t>(p)];
                const int64_t t = ts[idx];
                const int32_t u = src[idx];
                const double ar = amt_recv[idx];
                float* row = out + static_cast<int64_t>(idx) * F;

                row[33] = (last_ts >= 0) ? static_cast<float>(t - last_ts) : -1.0f;

                for (int w = 0; w < 4; ++w) {
                    const int64_t min_ts = t - W_SEC[w];
                    while (head[w] < p) {
                        const int32_t old_idx = dst_order[static_cast<size_t>(head[w])];
                        if (ts[old_idx] >= min_ts) break;
                        amt_sum[w] -= amt_recv[old_idx];
                        if (amt_sum[w] < 0.0 && amt_sum[w] > -1e-6) amt_sum[w] = 0.0;
                        auto it = uniq[w].find(src[old_idx]);
                        if (it != uniq[w].end()) {
                            if (--(it->second) <= 0) uniq[w].erase(it);
                        }
                        ++head[w];
                    }
                    const int64_t cnt = p - head[w];
                    const double s = (cnt > 0) ? amt_sum[w] : 0.0;
                    row[w * 8 + 4] = static_cast<float>(cnt);
                    row[w * 8 + 5] = static_cast<float>(s);
                    row[w * 8 + 6] = static_cast<float>(uniq[w].size());
                    row[w * 8 + 7] = (cnt > 0)
                        ? static_cast<float>(ar / ((s / static_cast<double>(cnt)) + 1e-6))
                        : 1.0f;
                    amt_sum[w] += ar;
                    uniq[w][u] += 1;
                }
                last_ts = t;
            }
        }
    }

    // Pass 3: Cross-role 24h inflow/outflow balance using already-built src/dst CSR slices!
    // For each node u:
    //   - For each outgoing edge idx in src_order[s_beg..s_end]: count incoming edges in dst_order[d_beg..d_end]
    //     with old_idx < idx and ts[old_idx] >= ts[idx] - 86400.
    //   - Symmetrically for each incoming edge idx in dst_order[d_beg..d_end]: count prior outgoing edges in src_order.
    for (int32_t u = 0; u < num_nodes; ++u) {
        const int64_t s_beg = src_indptr[static_cast<size_t>(u)];
        const int64_t s_end = src_indptr[static_cast<size_t>(u) + 1];
        const int64_t d_beg = dst_indptr[static_cast<size_t>(u)];
        const int64_t d_end = dst_indptr[static_cast<size_t>(u) + 1];

        // 3a. Sender prior 24h inflow (for each outgoing edge of u)
        if (s_beg < s_end) {
            int64_t in_lo = d_beg;
            int64_t in_hi = d_beg;
            double in_sum = 0.0;
            for (int64_t p = s_beg; p < s_end; ++p) {
                const int32_t idx = src_order[static_cast<size_t>(p)];
                const int64_t t = ts[idx];
                const int64_t min_ts = t - 86400;
                while (in_hi < d_end && dst_order[static_cast<size_t>(in_hi)] < idx) {
                    in_sum += amt_recv[dst_order[static_cast<size_t>(in_hi)]];
                    ++in_hi;
                }
                while (in_lo < in_hi && ts[dst_order[static_cast<size_t>(in_lo)]] < min_ts) {
                    in_sum -= amt_recv[dst_order[static_cast<size_t>(in_lo)]];
                    ++in_lo;
                }
                const int64_t cnt = in_hi - in_lo;
                const double s = (cnt > 0) ? in_sum : 0.0;
                float* row = out + static_cast<int64_t>(idx) * F;
                row[34] = static_cast<float>(cnt);
                row[35] = static_cast<float>(s);
                row[36] = static_cast<float>(s / (static_cast<double>(row[17]) + 1.0));
            }
        }

        // 3b. Receiver prior 24h outflow (for each incoming edge of u)
        if (d_beg < d_end) {
            int64_t out_lo = s_beg;
            int64_t out_hi = s_beg;
            double out_sum = 0.0;
            for (int64_t p = d_beg; p < d_end; ++p) {
                const int32_t idx = dst_order[static_cast<size_t>(p)];
                const int64_t t = ts[idx];
                const int64_t min_ts = t - 86400;
                while (out_hi < s_end && src_order[static_cast<size_t>(out_hi)] < idx) {
                    out_sum += amt_paid[src_order[static_cast<size_t>(out_hi)]];
                    ++out_hi;
                }
                while (out_lo < out_hi && ts[src_order[static_cast<size_t>(out_lo)]] < min_ts) {
                    out_sum -= amt_paid[src_order[static_cast<size_t>(out_lo)]];
                    ++out_lo;
                }
                const int64_t cnt = out_hi - out_lo;
                const double s = (cnt > 0) ? out_sum : 0.0;
                float* row = out + static_cast<int64_t>(idx) * F;
                row[37] = static_cast<float>(cnt);
                row[38] = static_cast<float>(s);
            }
        }
    }

    // Free CSR arrays before Pass 4
    {
        std::vector<int64_t>().swap(src_indptr);
        std::vector<int32_t>().swap(src_order);
        std::vector<int64_t>().swap(dst_indptr);
        std::vector<int32_t>().swap(dst_order);
    }

    // Pass 4: Unordered account-pair & reciprocal indicators via flat sort by (pair_key, idx)
    // Zero unordered_map, zero std::deque! Only 16 bytes * n (~500 MB for 32M edges)!
    {
        struct PairRec {
            uint64_t key;
            int32_t idx;
            int8_t dir; // +1 if src < dst, -1 if src > dst, 0 if self
        };
        std::vector<PairRec> recs(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const int32_t u = src[i];
            const int32_t v = dst[i];
            const uint32_t lo = static_cast<uint32_t>(std::min(u, v));
            const uint32_t hi = static_cast<uint32_t>(std::max(u, v));
            const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
            const int8_t dir = (u < v) ? 1 : ((u > v) ? -1 : 0);
            recs[static_cast<size_t>(i)] = PairRec{key, static_cast<int32_t>(i), dir};
        }
        std::sort(recs.begin(), recs.end(), [](const PairRec& a, const PairRec& b) {
            if (a.key != b.key) return a.key < b.key;
            return a.idx < b.idx;
        });

        int64_t beg = 0;
        while (beg < n) {
            const uint64_t cur_key = recs[static_cast<size_t>(beg)].key;
            int64_t end = beg + 1;
            while (end < n && recs[static_cast<size_t>(end)].key == cur_key) {
                ++end;
            }

            // Fast path for single-occurrence pairs (~70% of pairs!)
            if (end - beg == 1) {
                float* row = out + static_cast<int64_t>(recs[static_cast<size_t>(beg)].idx) * F;
                for (int c = 39; c <= 46; ++c) row[c] = 0.0f;
                beg = end;
                continue;
            }

            int64_t h24 = beg, h7d = beg;
            int32_t fwd24 = 0, rev24 = 0, self24 = 0;
            double fwd_amt24 = 0.0, rev_amt24 = 0.0, self_amt24 = 0.0;
            int32_t fwd7d = 0, rev7d = 0, self7d = 0;

            for (int64_t p = beg; p < end; ++p) {
                const int32_t idx = recs[static_cast<size_t>(p)].idx;
                const int8_t dir = recs[static_cast<size_t>(p)].dir;
                const int64_t t = ts[idx];
                const double ap = amt_paid[idx];

                const int64_t min24 = t - 86400;
                while (h24 < p) {
                    const auto& old = recs[static_cast<size_t>(h24)];
                    if (ts[old.idx] >= min24) break;
                    if (old.dir > 0) { --fwd24; fwd_amt24 -= amt_paid[old.idx]; }
                    else if (old.dir < 0) { --rev24; rev_amt24 -= amt_paid[old.idx]; }
                    else { --self24; self_amt24 -= amt_paid[old.idx]; }
                    ++h24;
                }
                if (fwd24 == 0) fwd_amt24 = 0.0;
                if (rev24 == 0) rev_amt24 = 0.0;
                if (self24 == 0) self_amt24 = 0.0;

                const int64_t min7d = t - 604800;
                while (h7d < p) {
                    const auto& old = recs[static_cast<size_t>(h7d)];
                    if (ts[old.idx] >= min7d) break;
                    if (old.dir > 0) --fwd7d;
                    else if (old.dir < 0) --rev7d;
                    else --self7d;
                    ++h7d;
                }

                int32_t same24 = 0, same7d = 0, recip24 = 0, recip7d = 0;
                double same_amt24 = 0.0, recip_amt24 = 0.0;
                if (dir > 0) {
                    same24 = fwd24; same_amt24 = fwd_amt24; same7d = fwd7d;
                    recip24 = rev24; recip_amt24 = rev_amt24; recip7d = rev7d;
                } else if (dir < 0) {
                    same24 = rev24; same_amt24 = rev_amt24; same7d = rev7d;
                    recip24 = fwd24; recip_amt24 = fwd_amt24; recip7d = fwd7d;
                } else {
                    same24 = self24; same_amt24 = self_amt24; same7d = self7d;
                }

                float* row = out + static_cast<int64_t>(idx) * F;
                row[39] = static_cast<float>(same24);
                row[40] = static_cast<float>(same_amt24);
                row[41] = static_cast<float>(same7d);
                row[42] = static_cast<float>(recip24);
                row[43] = static_cast<float>(recip_amt24);
                row[44] = static_cast<float>(recip7d);
                row[45] = (recip24 > 0) ? 1.0f : 0.0f;
                row[46] = (recip7d > 0) ? 1.0f : 0.0f;

                if (dir > 0) { ++fwd24; fwd_amt24 += ap; ++fwd7d; }
                else if (dir < 0) { ++rev24; rev_amt24 += ap; ++rev7d; }
                else { ++self24; self_amt24 += ap; ++self7d; }
            }
            beg = end;
        }
    }
}
