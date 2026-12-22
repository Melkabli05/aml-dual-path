#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct SampleResult {
    int32_t num_nodes;
    int32_t num_edges;
    int32_t* global_node_ids;   // [num_nodes]
    float* ego_ids;             // [num_nodes]
    int32_t* sampled_edge_ids;  // [num_edges]
    int64_t* local_src;         // [num_edges]
    int64_t* local_dst;         // [num_edges]
    int64_t* target_local_src;  // [num_targets]
    int64_t* target_local_dst;  // [num_targets]
};

extern "C" void free_sample_result(SampleResult* res) {
    if (!res) return;
    std::free(res->global_node_ids);
    std::free(res->ego_ids);
    std::free(res->sampled_edge_ids);
    std::free(res->local_src);
    std::free(res->local_dst);
    std::free(res->target_local_src);
    std::free(res->target_local_dst);
    std::free(res);
}

extern "C" SampleResult* sample_temporal_khop_cpp(
    const int32_t* g_src,
    const int32_t* g_dst,
    const int64_t* g_ts,
    const int64_t* out_indptr,
    const int32_t* out_edges,
    const int64_t* out_ts,
    const int64_t* in_indptr,
    const int32_t* in_edges,
    const int64_t* in_ts,
    const int32_t* target_edge_ids,
    int32_t num_targets,
    int64_t delta_t_seconds,
    int64_t max_allowed_ts,
    int64_t lookback_seconds,
    const int32_t* fanouts,
    int32_t num_hops,
    int32_t include_reverse
) {
    std::unordered_map<int32_t, int32_t> node_to_local;
    std::unordered_map<int32_t, int64_t> node_cutoff;
    node_to_local.reserve(static_cast<size_t>(num_targets) * 8);
    node_cutoff.reserve(static_cast<size_t>(num_targets) * 8);

    std::vector<int32_t> global_nodes;
    std::vector<float> ego_flags;
    global_nodes.reserve(static_cast<size_t>(num_targets) * 4);
    ego_flags.reserve(static_cast<size_t>(num_targets) * 4);

    auto register_seed = [&](int32_t nid, int64_t cutoff) -> int64_t {
        auto it = node_to_local.find(nid);
        if (it == node_to_local.end()) {
            int32_t lid = static_cast<int32_t>(global_nodes.size());
            node_to_local.emplace(nid, lid);
            global_nodes.push_back(nid);
            ego_flags.push_back(1.0f);
            node_cutoff.emplace(nid, cutoff);
            return static_cast<int64_t>(lid);
        }
        auto& cur_cut = node_cutoff[nid];
        if (cutoff < cur_cut) cur_cut = cutoff;
        return static_cast<int64_t>(it->second);
    };

    int64_t* target_local_src = static_cast<int64_t*>(std::malloc(sizeof(int64_t) * static_cast<size_t>(num_targets)));
    int64_t* target_local_dst = static_cast<int64_t*>(std::malloc(sizeof(int64_t) * static_cast<size_t>(num_targets)));

    std::vector<int32_t> sampled_edges;
    sampled_edges.reserve(static_cast<size_t>(num_targets) * 16);
    for (int32_t i = 0; i < num_targets; ++i) {
        int32_t eid = target_edge_ids[i];
        int64_t c = std::min<int64_t>(g_ts[eid] + delta_t_seconds, max_allowed_ts);
        target_local_src[i] = register_seed(g_src[eid], c);
        target_local_dst[i] = register_seed(g_dst[eid], c);
        sampled_edges.push_back(eid);
    }

    std::vector<int32_t> frontier = global_nodes;
    std::vector<int32_t> next_frontier;
    std::unordered_set<int32_t> seen_next;

    for (int32_t hop = 0; hop < num_hops; ++hop) {
        const int32_t fanout = fanouts[hop];
        next_frontier.clear();
        seen_next.clear();

        for (int32_t u : frontier) {
            const int64_t u_cut = node_cutoff[u];
            const int64_t u_min_ts = u_cut - lookback_seconds;

            // Incoming edges into u
            const int64_t s_in = in_indptr[u];
            const int64_t e_in = in_indptr[u + 1];
            if (e_in > s_in) {
                const int64_t* ts_begin = in_ts + s_in;
                const int64_t* ts_end = in_ts + e_in;
                const int64_t hi = s_in + static_cast<int64_t>(std::upper_bound(ts_begin, ts_end, u_cut) - ts_begin);
                if (hi > s_in) {
                    const int64_t lo = s_in + static_cast<int64_t>(std::lower_bound(ts_begin, in_ts + hi, u_min_ts) - ts_begin);
                    const int64_t start_pick = std::max<int64_t>(lo, hi - fanout);
                    for (int64_t pos = start_pick; pos < hi; ++pos) {
                        const int32_t eid = in_edges[pos];
                        sampled_edges.push_back(eid);
                        const int32_t nb = g_src[eid];
                        auto it = node_to_local.find(nb);
                        if (it == node_to_local.end()) {
                            int32_t lid = static_cast<int32_t>(global_nodes.size());
                            node_to_local.emplace(nb, lid);
                            global_nodes.push_back(nb);
                            ego_flags.push_back(0.0f);
                            node_cutoff.emplace(nb, u_cut);
                            if (seen_next.insert(nb).second) {
                                next_frontier.push_back(nb);
                            }
                        } else {
                            auto& nb_cut = node_cutoff[nb];
                            if (u_cut < nb_cut) nb_cut = u_cut;
                        }
                    }
                }
            }

            // Outgoing edges from u (for reverse message passing)
            if (include_reverse) {
                const int64_t s_out = out_indptr[u];
                const int64_t e_out = out_indptr[u + 1];
                if (e_out > s_out) {
                    const int64_t* ts_begin = out_ts + s_out;
                    const int64_t* ts_end = out_ts + e_out;
                    const int64_t hi = s_out + static_cast<int64_t>(std::upper_bound(ts_begin, ts_end, u_cut) - ts_begin);
                    if (hi > s_out) {
                        const int64_t lo = s_out + static_cast<int64_t>(std::lower_bound(ts_begin, out_ts + hi, u_min_ts) - ts_begin);
                        const int64_t start_pick = std::max<int64_t>(lo, hi - fanout);
                        for (int64_t pos = start_pick; pos < hi; ++pos) {
                            const int32_t eid = out_edges[pos];
                            sampled_edges.push_back(eid);
                            const int32_t nb = g_dst[eid];
                            auto it = node_to_local.find(nb);
                            if (it == node_to_local.end()) {
                                int32_t lid = static_cast<int32_t>(global_nodes.size());
                                node_to_local.emplace(nb, lid);
                                global_nodes.push_back(nb);
                                ego_flags.push_back(0.0f);
                                node_cutoff.emplace(nb, u_cut);
                                if (seen_next.insert(nb).second) {
                                    next_frontier.push_back(nb);
                                }
                            } else {
                                auto& nb_cut = node_cutoff[nb];
                                if (u_cut < nb_cut) nb_cut = u_cut;
                            }
                        }
                    }
                }
            }
        }

        frontier.swap(next_frontier);
        if (frontier.empty()) break;
    }

    // Deduplicate and sort sampled edges
    std::sort(sampled_edges.begin(), sampled_edges.end());
    sampled_edges.erase(std::unique(sampled_edges.begin(), sampled_edges.end()), sampled_edges.end());

    const int32_t n_nodes = static_cast<int32_t>(global_nodes.size());
    const int32_t n_edges = static_cast<int32_t>(sampled_edges.size());

    SampleResult* res = static_cast<SampleResult*>(std::malloc(sizeof(SampleResult)));
    res->num_nodes = n_nodes;
    res->num_edges = n_edges;
    res->global_node_ids = static_cast<int32_t*>(std::malloc(sizeof(int32_t) * static_cast<size_t>(n_nodes)));
    res->ego_ids = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(n_nodes)));
    res->sampled_edge_ids = static_cast<int32_t*>(std::malloc(sizeof(int32_t) * static_cast<size_t>(n_edges)));
    res->local_src = static_cast<int64_t*>(std::malloc(sizeof(int64_t) * static_cast<size_t>(n_edges)));
    res->local_dst = static_cast<int64_t*>(std::malloc(sizeof(int64_t) * static_cast<size_t>(n_edges)));
    res->target_local_src = target_local_src;
    res->target_local_dst = target_local_dst;

    std::memcpy(res->global_node_ids, global_nodes.data(), sizeof(int32_t) * static_cast<size_t>(n_nodes));
    std::memcpy(res->ego_ids, ego_flags.data(), sizeof(float) * static_cast<size_t>(n_nodes));
    std::memcpy(res->sampled_edge_ids, sampled_edges.data(), sizeof(int32_t) * static_cast<size_t>(n_edges));

    for (int32_t i = 0; i < n_edges; ++i) {
        const int32_t eid = sampled_edges[static_cast<size_t>(i)];
        res->local_src[i] = static_cast<int64_t>(node_to_local[g_src[eid]]);
        res->local_dst[i] = static_cast<int64_t>(node_to_local[g_dst[eid]]);
    }

    return res;
}

extern "C" void build_csr_and_ports_cpp(
    int32_t num_nodes,
    int64_t num_edges,
    const int32_t* node_ids,
    const int32_t* neighbor_ids,
    const int64_t* ts,
    int64_t* indptr_out,
    int32_t* edges_out,
    int64_t* ts_out,
    int32_t* ports_out
) {
    // 1. Degree counting
    std::memset(indptr_out, 0, sizeof(int64_t) * static_cast<size_t>(num_nodes + 1));
    for (int64_t e = 0; e < num_edges; ++e) {
        indptr_out[node_ids[e] + 1]++;
    }
    for (int32_t u = 0; u < num_nodes; ++u) {
        indptr_out[u + 1] += indptr_out[u];
    }

    // 2. Scatter edges in arrival (edge_id) order
    std::vector<int64_t> cursor(indptr_out, indptr_out + num_nodes);
    for (int64_t e = 0; e < num_edges; ++e) {
        int32_t u = node_ids[e];
        int64_t pos = cursor[u]++;
        edges_out[pos] = static_cast<int32_t>(e);
        ts_out[pos] = ts[e];
    }

    // 3. Ensure each node's slice is sorted by (ts, edge_id) and assign causal port IDs
    std::unordered_map<int32_t, int32_t> port_map;
    std::vector<int32_t> tmp_edges;
    for (int32_t u = 0; u < num_nodes; ++u) {
        const int64_t s = indptr_out[u];
        const int64_t e_end = indptr_out[u + 1];
        const int64_t deg = e_end - s;
        if (deg <= 0) continue;

        bool sorted = true;
        for (int64_t p = s + 1; p < e_end; ++p) {
            if (ts_out[p] < ts_out[p - 1]) {
                sorted = false;
                break;
            }
        }
        if (!sorted) {
            tmp_edges.assign(edges_out + s, edges_out + e_end);
            std::sort(tmp_edges.begin(), tmp_edges.end(), [&](int32_t a, int32_t b) {
                if (ts[a] != ts[b]) return ts[a] < ts[b];
                return a < b;
            });
            for (int64_t i = 0; i < deg; ++i) {
                int32_t eid = tmp_edges[static_cast<size_t>(i)];
                edges_out[s + i] = eid;
                ts_out[s + i] = ts[eid];
            }
        }

        // Assign causal port numbers in arrival (edge_id) order (for sorted streams, identical to CSR order)
        port_map.clear();
        if (deg > 16) port_map.reserve(static_cast<size_t>(deg));
        for (int64_t p = s; p < e_end; ++p) {
            int32_t eid = edges_out[p];
            int32_t nb = neighbor_ids[eid];
            auto it = port_map.find(nb);
            if (it == port_map.end()) {
                int32_t pid = static_cast<int32_t>(port_map.size());
                port_map.emplace(nb, pid);
                ports_out[eid] = pid;
            } else {
                ports_out[eid] = it->second;
            }
        }
    }
}

