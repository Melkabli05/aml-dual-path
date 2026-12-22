#include <algorithm>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace {

constexpr int64_t W_SEC[4] = {3600, 21600, 86400, 604800};

struct DirEvt {
    int64_t ts;
    int32_t other;
    double amt;
};

struct MultiWindowDirState {
    // Single deque holding events within the largest window (7d)
    std::deque<DirEvt> q;
    int64_t base_idx = 0;         // global index of q.front()
    int64_t head[4] = {0, 0, 0, 0};
    double amt_sum[4] = {0.0, 0.0, 0.0, 0.0};
    std::unordered_map<int32_t, int32_t> uniq[4];
    int64_t last_ts = -1;

    inline void advance(int64_t cur_ts) {
        const int64_t total_pushed = base_idx + static_cast<int64_t>(q.size());
        for (int w = 0; w < 4; ++w) {
            const int64_t min_ts = cur_ts - W_SEC[w];
            while (head[w] < total_pushed) {
                const DirEvt& e = q[static_cast<size_t>(head[w] - base_idx)];
                if (e.ts >= min_ts) {
                    break;
                }
                amt_sum[w] -= e.amt;
                if (amt_sum[w] < 0.0 && amt_sum[w] > -1e-6) {
                    amt_sum[w] = 0.0;
                }
                auto it = uniq[w].find(e.other);
                if (it != uniq[w].end()) {
                    if (--(it->second) <= 0) {
                        uniq[w].erase(it);
                    }
                }
                ++head[w];
            }
        }
        // Evict events older than the largest window (w = 3, 7d)
        while (base_idx < head[3]) {
            q.pop_front();
            ++base_idx;
        }
    }

    inline void push(int64_t cur_ts, int32_t other, double amt) {
        q.push_back(DirEvt{cur_ts, other, amt});
        for (int w = 0; w < 4; ++w) {
            amt_sum[w] += amt;
            uniq[w][other] += 1;
        }
        last_ts = cur_ts;
    }

    inline int64_t count(int w) const {
        return (base_idx + static_cast<int64_t>(q.size())) - head[w];
    }
};

struct FlowEvt {
    int64_t ts;
    double amt;
};

struct FlowWindow24h {
    std::deque<FlowEvt> q;
    double sum = 0.0;

    inline void advance(int64_t cur_ts) {
        const int64_t min_ts = cur_ts - 86400;
        while (!q.empty() && q.front().ts < min_ts) {
            sum -= q.front().amt;
            q.pop_front();
        }
        if (q.empty()) {
            sum = 0.0;
        }
    }

    inline void push(int64_t cur_ts, double amt) {
        q.push_back(FlowEvt{cur_ts, amt});
        sum += amt;
    }
};

struct PairEvt {
    int64_t ts;
    double amt;
    int8_t dir; // +1 if src < dst, -1 if src > dst, 0 if self
};

struct PairState {
    std::deque<PairEvt> q;
    int64_t base_idx = 0;
    int64_t head24 = 0;
    int64_t head7d = 0;

    int32_t fwd_cnt24 = 0, rev_cnt24 = 0, self_cnt24 = 0;
    double fwd_amt24 = 0.0, rev_amt24 = 0.0, self_amt24 = 0.0;

    int32_t fwd_cnt7d = 0, rev_cnt7d = 0, self_cnt7d = 0;

    inline void advance(int64_t cur_ts) {
        const int64_t total = base_idx + static_cast<int64_t>(q.size());
        const int64_t min24 = cur_ts - 86400;
        while (head24 < total) {
            const PairEvt& e = q[static_cast<size_t>(head24 - base_idx)];
            if (e.ts >= min24) break;
            if (e.dir > 0) {
                --fwd_cnt24;
                fwd_amt24 -= e.amt;
            } else if (e.dir < 0) {
                --rev_cnt24;
                rev_amt24 -= e.amt;
            } else {
                --self_cnt24;
                self_amt24 -= e.amt;
            }
            ++head24;
        }
        if (fwd_cnt24 == 0) fwd_amt24 = 0.0;
        if (rev_cnt24 == 0) rev_amt24 = 0.0;
        if (self_cnt24 == 0) self_amt24 = 0.0;

        const int64_t min7d = cur_ts - 604800;
        while (head7d < total) {
            const PairEvt& e = q[static_cast<size_t>(head7d - base_idx)];
            if (e.ts >= min7d) break;
            if (e.dir > 0) --fwd_cnt7d;
            else if (e.dir < 0) --rev_cnt7d;
            else --self_cnt7d;
            ++head7d;
        }
        while (base_idx < head7d) {
            q.pop_front();
            ++base_idx;
        }
    }

    inline void push(int64_t cur_ts, double amt, int8_t dir) {
        q.push_back(PairEvt{cur_ts, amt, dir});
        if (dir > 0) {
            ++fwd_cnt24; fwd_amt24 += amt;
            ++fwd_cnt7d;
        } else if (dir < 0) {
            ++rev_cnt24; rev_amt24 += amt;
            ++rev_cnt7d;
        } else {
            ++self_cnt24; self_amt24 += amt;
            ++self_cnt7d;
        }
    }
};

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

    // Column offsets matching STREAMING_1HOP_FEATURE_COLS:
    // For w in 0..3 (1h, 6h, 24h, 7d), stride 8 per window:
    //   w*8 + 0: sender_out_tx_cnt_{w}
    //   w*8 + 1: sender_out_amt_sum_{w}
    //   w*8 + 2: sender_out_uniq_dst_{w}
    //   w*8 + 3: sender_amt_to_mean_ratio_{w}
    //   w*8 + 4: receiver_in_tx_cnt_{w}
    //   w*8 + 5: receiver_in_amt_sum_{w}
    //   w*8 + 6: receiver_in_uniq_src_{w}
    //   w*8 + 7: receiver_amt_to_mean_ratio_{w}
    // 32: sender_secs_since_prev_out
    // 33: receiver_secs_since_prev_in
    // 34: sender_in_tx_cnt_24h
    // 35: sender_in_amt_sum_24h
    // 36: sender_in_out_amt_ratio_24h
    // 37: receiver_out_tx_cnt_24h
    // 38: receiver_out_amt_sum_24h
    // 39: pair_tx_cnt_24h
    // 40: pair_amt_sum_24h
    // 41: pair_tx_cnt_7d
    // 42: recip_tx_cnt_24h
    // 43: recip_amt_sum_24h
    // 44: recip_tx_cnt_7d
    // 45: has_recip_24h
    // 46: has_recip_7d

    // Pass 1: Sender outgoing multi-window state
    {
        std::vector<MultiWindowDirState> state(static_cast<size_t>(num_nodes));
        for (int64_t i = 0; i < n; ++i) {
            const int32_t u = src[i];
            const int32_t v = dst[i];
            const int64_t t = ts[i];
            const double ap = amt_paid[i];
            float* row = out + i * F;

            auto& st = state[static_cast<size_t>(u)];
            st.advance(t);
            row[32] = (st.last_ts >= 0) ? static_cast<float>(t - st.last_ts) : -1.0f;
            for (int w = 0; w < 4; ++w) {
                const int64_t cnt = st.count(w);
                const double s = (cnt > 0) ? st.amt_sum[w] : 0.0;
                const size_t uniq = st.uniq[w].size();
                row[w * 8 + 0] = static_cast<float>(cnt);
                row[w * 8 + 1] = static_cast<float>(s);
                row[w * 8 + 2] = static_cast<float>(uniq);
                row[w * 8 + 3] = (cnt > 0)
                    ? static_cast<float>(ap / ((s / static_cast<double>(cnt)) + 1e-6))
                    : 1.0f;
            }
            st.push(t, v, ap);
        }
    }

    // Pass 2: Receiver incoming multi-window state
    {
        std::vector<MultiWindowDirState> state(static_cast<size_t>(num_nodes));
        for (int64_t i = 0; i < n; ++i) {
            const int32_t u = src[i];
            const int32_t v = dst[i];
            const int64_t t = ts[i];
            const double ar = amt_recv[i];
            float* row = out + i * F;

            auto& st = state[static_cast<size_t>(v)];
            st.advance(t);
            row[33] = (st.last_ts >= 0) ? static_cast<float>(t - st.last_ts) : -1.0f;
            for (int w = 0; w < 4; ++w) {
                const int64_t cnt = st.count(w);
                const double s = (cnt > 0) ? st.amt_sum[w] : 0.0;
                const size_t uniq = st.uniq[w].size();
                row[w * 8 + 4] = static_cast<float>(cnt);
                row[w * 8 + 5] = static_cast<float>(s);
                row[w * 8 + 6] = static_cast<float>(uniq);
                row[w * 8 + 7] = (cnt > 0)
                    ? static_cast<float>(ar / ((s / static_cast<double>(cnt)) + 1e-6))
                    : 1.0f;
            }
            st.push(t, u, ar);
        }
    }

    // Pass 3: Cross-role 24h inflow/outflow balance
    {
        std::vector<FlowWindow24h> in_flow(static_cast<size_t>(num_nodes));
        std::vector<FlowWindow24h> out_flow(static_cast<size_t>(num_nodes));
        for (int64_t i = 0; i < n; ++i) {
            const int32_t u = src[i];
            const int32_t v = dst[i];
            const int64_t t = ts[i];
            const double ar = amt_recv[i];
            const double ap = amt_paid[i];
            float* row = out + i * F;

            auto& u_in = in_flow[static_cast<size_t>(u)];
            u_in.advance(t);
            const double s_in_sum = u_in.sum;
            row[34] = static_cast<float>(u_in.q.size());
            row[35] = static_cast<float>(s_in_sum);
            // sender_out_amt_sum_24h is at col 2*8 + 1 = 17
            row[36] = static_cast<float>(s_in_sum / (static_cast<double>(row[17]) + 1.0));

            auto& v_out = out_flow[static_cast<size_t>(v)];
            v_out.advance(t);
            row[37] = static_cast<float>(v_out.q.size());
            row[38] = static_cast<float>(v_out.sum);

            // Strictly causal update AFTER reading features for current event i
            out_flow[static_cast<size_t>(u)].push(t, ap);
            in_flow[static_cast<size_t>(v)].push(t, ar);
        }
    }

    // Pass 4: Unordered account-pair & reciprocal pair-transfer indicators (24h, 7d)
    {
        std::unordered_map<uint64_t, PairState> pair_map;
        pair_map.reserve(static_cast<size_t>(std::min<int64_t>(n, 2000000)));
        for (int64_t i = 0; i < n; ++i) {
            const int32_t u = src[i];
            const int32_t v = dst[i];
            const int64_t t = ts[i];
            const double ap = amt_paid[i];
            float* row = out + i * F;

            const uint32_t lo = static_cast<uint32_t>(std::min(u, v));
            const uint32_t hi = static_cast<uint32_t>(std::max(u, v));
            const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
            const int8_t dir = (u < v) ? 1 : ((u > v) ? -1 : 0);

            auto& st = pair_map[key];
            st.advance(t);

            int32_t same24 = 0, same7d = 0, recip24 = 0, recip7d = 0;
            double same_amt24 = 0.0, recip_amt24 = 0.0;
            if (dir > 0) {
                same24 = st.fwd_cnt24;
                same_amt24 = st.fwd_amt24;
                same7d = st.fwd_cnt7d;
                recip24 = st.rev_cnt24;
                recip_amt24 = st.rev_amt24;
                recip7d = st.rev_cnt7d;
            } else if (dir < 0) {
                same24 = st.rev_cnt24;
                same_amt24 = st.rev_amt24;
                same7d = st.rev_cnt7d;
                recip24 = st.fwd_cnt24;
                recip_amt24 = st.fwd_amt24;
                recip7d = st.fwd_cnt7d;
            } else {
                same24 = st.self_cnt24;
                same_amt24 = st.self_amt24;
                same7d = st.self_cnt7d;
                recip24 = 0;
                recip_amt24 = 0.0;
                recip7d = 0;
            }

            row[39] = static_cast<float>(same24);
            row[40] = static_cast<float>(same_amt24);
            row[41] = static_cast<float>(same7d);
            row[42] = static_cast<float>(recip24);
            row[43] = static_cast<float>(recip_amt24);
            row[44] = static_cast<float>(recip7d);
            row[45] = (recip24 > 0) ? 1.0f : 0.0f;
            row[46] = (recip7d > 0) ? 1.0f : 0.0f;

            st.push(t, ap, dir);
        }
    }
}
